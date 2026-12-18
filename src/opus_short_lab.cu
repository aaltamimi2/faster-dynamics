// [OPUS] LAB: short prune v2 candidates (byte-offset counters, raw-delta fast test, hoisted image shift, atom-0
// sphere batch skip) validated against the same host expectation as v1. Derived from opus_short_prune_bench.cu.
// [OPUS] Short (int16, T4 V1) prune validation + timing on the real B outer list (Astra's DeviceList, V10, unmodified)
//  1. DeviceList::rebuild on B (outer 1.841, inner 1.263, prune 8, Ci 4, full, AtomExact, 2 cells per rlist),
//     displace coordinates (|d| <= 0.04 nm, types kept), reference DeviceList::prune (list_impl::splitInner<4>)
//  2. host expectation from the reference list: per stored entry the circular delta (fail closed: 0 when
//     |d| > min(pad, 32767) or d == 0), start/end, descriptor, failure bits, pureWater per stripe group
//  3. gmx5x::launchShortPrune for cap 144 / 192 and pad 16384 / 33000 / 2048 / 300: compare every live entry
//  4. timing in CUDA graphs: splitInner, launchFastPrune (V3, c144) and launchShortPrune (c144, c192): warm,
//     L2-cold (64 MB read flush before each prune, minus the flush) and after an NB-like read of its own list
// Build (VM): nvcc -arch=sm_89 -std=c++17 -O3 -DGMX5X_LIST_V10 -I src src/opus_short_prune_bench.cu
//             src/astra_device_list.cu -o opus_build/prune/sbench
// Run: opus_build/prune/sbench build/list/B.cgl
#include "astra_device_list.cuh"
#include "astra_system.hpp"
#include "opus_fast_prune.cuh"
#include "opus_short_prune.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <type_traits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace gmx5x;
static void ck(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
    {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}
template<typename T>
static T* dalloc(size_t n)
{
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)), "malloc");
    return p;
}
template<typename T>
static std::vector<T> dread(const T* p, size_t n)
{
    std::vector<T> v(n);
    if (n) ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
    return v;
}
static unsigned fbits(float f)
{
    unsigned u;
    std::memcpy(&u, &f, 4);
    return u;
}
__global__ void scratchWrite(float4* p, size_t n, float s)
{
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    {
        p[i] = make_float4(s, s, s, s);
    }
}
__global__ void scratchRead(const float4* p, size_t n, float* sink)
{
    float acc = 0.0f;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    {
        acc += p[i].x;
    }
    if (acc == 1.2345e30f) sink[0] = acc;
}
// NB-like consumers: every live inner entry + its x[j] once (V10 u32 codes / int16 circular deltas)
__global__ void innerRead(const CgPairList* l, const float4* x, int n, float* sink)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31, i = tid / 4;
    float     acc = 0.0f;
    if (i < n)
    {
        const CgPairList v     = *l;
        const int        count = v.rowEnd[i] - i * v.capacity;
        const unsigned*  codes = v.entries + (tid / 32) * (v.capacity * 8) + lane;
        for (int k = lane % 4; k < count; k += 4, codes += 32)
        {
            acc += x[*codes & 0x1ffffU].x;
        }
    }
    if (acc == 1.2345e30f) sink[0] = acc;
}
__global__ void innerReadShort(const CgPairList* l, const float4* x, int n, float* sink)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31, i = tid / 4;
    float     acc = 0.0f;
    if (i < n)
    {
        const CgPairList v     = *l;
        const int        count = v.rowEnd[i] - i * v.capacity;
        const short*     codes = reinterpret_cast<const short*>(v.entries) + (tid / 32) * (v.capacity * 8) + lane;
        for (int k = lane % 4; k < count; k += 4, codes += 32)
        {
            int j = i + *codes;
            j += j < 0 ? n : 0;
            j -= j >= n ? n : 0;
            acc += x[j].x;
        }
    }
    if (acc == 1.2345e30f) sink[0] = acc;
}


namespace gmx5x
{
namespace opus_short_lab
{
using namespace gmx5x::opus_short;
// v2 candidate. Hoist: per-lane minimum-image shift from atom 0 in non-central batches when the row's spread from
// atom 0 is < L/2 - inner - 0.01 nm per dimension (a pair whose own shift differs is then farther than inner in
// both computations: never retained either way). Skip 2: skip a batch when every lane has mask 0 or atom-0 distance
// > inner + R0 + 1e-3 (R0 = max |x_a - x_0|; triangle inequality on atom 0's minimum image: never skips a
// retained pair).
template<int Cap, int Hoist, int Skip>
__global__ void __launch_bounds__(64, 16) shortPruneV2Kernel(const float4* __restrict__ x, const double* __restrict__ box,
                                                             CgListConfig cfg, const CgPairList* __restrict__ outer,
                                                             CgListTarget inner, int* failure, int padEff, int fastPad,
                                                             unsigned waterType, unsigned char* __restrict__ pureWater,
                                                             int groupBegin, int groupStride, int groupCount)
{
    constexpr int SL = Cap + 8;
    static_assert(SL % 16 == 8, "staging stride");
    __shared__ __align__(16) short s_out[8 * SL];
    __shared__ int                 s_used[8];
    __shared__ int                 s_impure[2];
    __shared__ ShortBox            s_bx;
    const int                      half   = threadIdx.x >> 5;
    const int                      lane   = threadIdx.x & 31;
    const int                      n      = cfg.nAtoms;
    const int                      b      = blockIdx.x;
    const bool                     active = b < groupCount;
    const int                      group  = groupBegin + groupStride * b;
    const int                      row    = 2 * group + half;
    const int                      i0     = 4 * row;
    const int                      rb     = 4 * half * SL;
    // byte offsets into s_out: atom a slot k at 2 * (rb + a * SL + k); w_a = 2 * (rb + retained count of atom a)
    int  w0 = 2 * rb, w1 = 2 * rb, w2 = 2 * rb, w3 = 2 * rb;
    bool impure = false;
    if (threadIdx.x == 0)
    {
        s_bx = shortBox(box);
    }
    __syncthreads();
    char* const sb = reinterpret_cast<char*>(s_out);
    if (active && i0 < n)
    {
        const float limit = cfg.inner * cfg.inner;
        unsigned    below = (1U << lane) - 1U;
        int         lim2  = 2 * (rb + Cap);
        asm volatile("" : "+r"(below), "+r"(lim2));
        const int                         nh  = n >> 1;
        const std::uint32_t* __restrict__ ent = outer->entries;
        const float  qnan = __int_as_float(0x7fffffff);
        const float4 xnan = make_float4(qnan, qnan, qnan, 0.0f);
        const float4 ix0  = x[i0];
        const float4 ix1 = i0 + 1 < n ? x[i0 + 1] : xnan, ix2 = i0 + 2 < n ? x[i0 + 2] : xnan,
                     ix3 = i0 + 3 < n ? x[i0 + 3] : xnan;
        impure = __float_as_uint(ix0.w) != waterType || (i0 + 1 < n && __float_as_uint(ix1.w) != waterType)
                 || (i0 + 2 < n && __float_as_uint(ix2.w) != waterType)
                 || (i0 + 3 < n && __float_as_uint(ix3.w) != waterType);
        bool  hoistOK = false;
        float farLim2 = __int_as_float(0x7f800000); // +inf: never skip
        {
            const ShortBox bx = s_bx;
            // fmaxf drops NaN (atoms past n)
            const float sx = fmaxf(fmaxf(fabsf(ix1.x - ix0.x), fabsf(ix2.x - ix0.x)), fabsf(ix3.x - ix0.x));
            const float sy = fmaxf(fmaxf(fabsf(ix1.y - ix0.y), fabsf(ix2.y - ix0.y)), fabsf(ix3.y - ix0.y));
            const float sz = fmaxf(fmaxf(fabsf(ix1.z - ix0.z), fabsf(ix2.z - ix0.z)), fabsf(ix3.z - ix0.z));
            if constexpr (Hoist != 0)
            {
                hoistOK = sx < 0.5f * bx.length.x - cfg.inner - 0.01f && sy < 0.5f * bx.length.y - cfg.inner - 0.01f
                          && sz < 0.5f * bx.length.z - cfg.inner - 0.01f;
            }
            if constexpr (Skip == 2)
            {
                const float r0  = sqrtf(fmaxf(fmaxf(shortDirect2(ix1, ix0), shortDirect2(ix2, ix0)), shortDirect2(ix3, ix0)));
                const float lim = cfg.inner + r0 + 1e-3f;
                farLim2         = lim * lim;
            }
        }
        const int begin = outer->rowStart[row];
        const int stop  = pairEnd(*outer, row);
        unsigned  eA    = begin + lane < stop ? __ldg(ent + begin + lane) : c_padEntry;
        unsigned  eB    = begin + 32 + lane < stop ? __ldg(ent + begin + 32 + lane) : c_padEntry;
        float4    xA    = __ldg(x + pairJ(eA));
        for (int p = begin; p < stop; p += 32)
        {
            const int      pc      = p + 64 + lane;
            const unsigned eC      = pc < stop ? __ldg(ent + pc) : c_padEntry;
            const float4   xB      = __ldg(x + pairJ(eB));
            const unsigned entry   = eA;
            const float4   xj      = xA;
            const bool     central = int(entry) < 0;
            float          d0, d1, d2, d3;
            bool           go = true;
            if (__all_sync(c_fullMask, central))
            {
                d0 = shortDirect2(ix0, xj);
                if constexpr (Skip == 2) go = !__all_sync(c_fullMask, d0 > farLim2 || (entry & 15U) == 0U);
                if (go)
                {
                    d1 = shortDirect2(ix1, xj);
                    d2 = shortDirect2(ix2, xj);
                    d3 = shortDirect2(ix3, xj);
                }
            }
            else if (Hoist != 0 && hoistOK)
            {
                const ShortBox bx = s_bx;
                const float    ax = ix0.x - xj.x, ay = ix0.y - xj.y, az = ix0.z - xj.z;
                const float    sx = central ? 0.0f : rintf(ax * bx.inv.x);
                const float    sy = central ? 0.0f : rintf(ay * bx.inv.y);
                const float    sz = central ? 0.0f : rintf(az * bx.inv.z);
                auto           img = [&](const float4& a, float dx, float dy, float dz) {
                    const float ex = fmaf(-sx, bx.length.x, dx), ey = fmaf(-sy, bx.length.y, dy),
                                ez = fmaf(-sz, bx.length.z, dz);
                    return fmaf(ex, ex, fmaf(ey, ey, ez * ez));
                };
                d0 = img(ix0, ax, ay, az);
                if constexpr (Skip == 2) go = !__all_sync(c_fullMask, d0 > farLim2 || (entry & 15U) == 0U);
                if (go)
                {
                    d1 = img(ix1, ix1.x - xj.x, ix1.y - xj.y, ix1.z - xj.z);
                    d2 = img(ix2, ix2.x - xj.x, ix2.y - xj.y, ix2.z - xj.z);
                    d3 = img(ix3, ix3.x - xj.x, ix3.y - xj.y, ix3.z - xj.z);
                }
            }
            else
            {
                const ShortBox bx = s_bx;
                d0                = shortImage2(bx, ix0, xj, central);
                if constexpr (Skip == 2) go = !__all_sync(c_fullMask, d0 > farLim2 || (entry & 15U) == 0U);
                if (go)
                {
                    d1 = shortImage2(bx, ix1, xj, central);
                    d2 = shortImage2(bx, ix2, xj, central);
                    d3 = shortImage2(bx, ix3, xj, central);
                }
            }
            if (go)
            {
                const bool     r0  = (entry & 1U) && d0 < limit;
                const bool     r1  = (entry & 2U) && d1 < limit;
                const bool     r2  = (entry & 4U) && d2 < limit;
                const bool     r3  = (entry & 8U) && d3 < limit;
                const unsigned v0  = __ballot_sync(c_fullMask, r0);
                const unsigned v1  = __ballot_sync(c_fullMask, r1);
                const unsigned v2  = __ballot_sync(c_fullMask, r2);
                const unsigned v3  = __ballot_sync(c_fullMask, r3);
                const int      k0  = w0 + 2 * __popc(v0 & below);
                const int      k1  = w1 + 2 * __popc(v1 & below);
                const int      k2  = w2 + 2 * __popc(v2 & below);
                const int      k3  = w3 + 2 * __popc(v3 & below);
                const int      raw = int(pairJ(entry)) - i0;
                const bool     any = r0 || r1 || r2 || r3;
                // raw - a is atom a's circular delta and valid for every a (no wrap needed)
                const bool fast = unsigned(raw + fastPad - 3) <= unsigned(2 * fastPad - 3) && unsigned(raw) > 3U;
                if (__any_sync(c_fullMask, any && !fast))
                {
                    const int j = raw + i0;
                    if (r0 && k0 < lim2) *reinterpret_cast<short*>(sb + k0) = exactShort(j, i0, n, nh, padEff, failure);
                    if (r1 && k1 < lim2)
                        *reinterpret_cast<short*>(sb + k1 + 2 * SL) = exactShort(j, i0 + 1, n, nh, padEff, failure);
                    if (r2 && k2 < lim2)
                        *reinterpret_cast<short*>(sb + k2 + 4 * SL) = exactShort(j, i0 + 2, n, nh, padEff, failure);
                    if (r3 && k3 < lim2)
                        *reinterpret_cast<short*>(sb + k3 + 6 * SL) = exactShort(j, i0 + 3, n, nh, padEff, failure);
                }
                else
                {
                    if (r0 && k0 < lim2) *reinterpret_cast<short*>(sb + k0) = static_cast<short>(raw);
                    if (r1 && k1 < lim2) *reinterpret_cast<short*>(sb + k1 + 2 * SL) = static_cast<short>(raw - 1);
                    if (r2 && k2 < lim2) *reinterpret_cast<short*>(sb + k2 + 4 * SL) = static_cast<short>(raw - 2);
                    if (r3 && k3 < lim2) *reinterpret_cast<short*>(sb + k3 + 6 * SL) = static_cast<short>(raw - 3);
                }
                impure = impure || (any && __float_as_uint(xj.w) != waterType);
                w0 += 2 * __popc(v0);
                w1 += 2 * __popc(v1);
                w2 += 2 * __popc(v2);
                w3 += 2 * __popc(v3);
            }
            eA = eB;
            xA = xB;
            eB = eC;
        }
    }
    const bool rowImpure = __any_sync(c_fullMask, impure);
    if (lane == 0)
    {
        s_used[4 * half + 0] = (w0 >> 1) - rb;
        s_used[4 * half + 1] = (w1 >> 1) - rb;
        s_used[4 * half + 2] = (w2 >> 1) - rb;
        s_used[4 * half + 3] = (w3 >> 1) - rb;
        s_impure[half]       = rowImpure ? 1 : 0;
    }
    __syncthreads();
    const int gi0 = 8 * group;
    if (active && gi0 < n)
    {
        int maxStored = 0;
#pragma unroll
        for (int a = 0; a < 8; a++)
        {
            maxStored = max(maxStored, min(s_used[a], Cap));
        }
        const int nQuads = ((maxStored + 3) >> 2) * 8;
        uint2*    dst = reinterpret_cast<uint2*>(reinterpret_cast<short*>(inner.entries) + static_cast<size_t>(group) * (8 * Cap));
        for (int u = threadIdx.x; u < nQuads; u += 64)
        {
            dst[u] = *reinterpret_cast<const uint2*>(s_out + (u & 7) * SL + (u >> 3) * 4);
        }
        const int t = threadIdx.x;
        if (t < 8)
        {
            const int i = gi0 + t;
            if (i < n)
            {
                const int used = s_used[t];
                int*      st   = inner.rowEnd;
                if (used > Cap)
                {
                    atomicOr(failure, RowOverflow);
                }
                st[i]         = i * Cap;
                st[n + 1 + i] = i * Cap + min(used, Cap);
            }
        }
        else if (t == 8)
        {
            pureWater[group] = (s_impure[0] | s_impure[1]) ? 0 : 1;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        int* st     = inner.rowEnd;
        st[n]       = n * Cap;
        *inner.list = CgPairList{ st, inner.entries, n, n * Cap, 1, cfg.inner, st + n + 1, Cap };
    }
}
template<int Cap, int Hoist, int Skip>
inline void launchV2(const float4* x, const double* box, CgListConfig cfg, const CgPairList* outer, CgListTarget inner,
                     int* failure, int pad, int waterType, unsigned char* pureWater, cudaStream_t stream)
{
    const int n       = cfg.nAtoms;
    const int padEff  = std::min(pad, 32767);
    const int fastPad = std::min(padEff, n / 2 - 4);
    const int nG8     = (n + 7) / 8;
    shortPruneV2Kernel<Cap, Hoist, Skip><<<nG8, 64, 0, stream>>>(x, box, cfg, outer, inner, failure, padEff, fastPad,
                                                                  unsigned(waterType), pureWater, 0, 1, nG8);
}
} // namespace opus_short_lab
} // namespace gmx5x

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s B.cgl\n", argv[0]);
        return 2;
    }
    try
    {
        const HostSystem h = HostSystem::load(argv[1]);
        const int        n = h.size();
        cudaStream_t     st;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
        std::vector<int> ids(n);
        std::iota(ids.begin(), ids.end(), 0);
        float4* x  = dalloc<float4>(n);
        float4* v  = dalloc<float4>(n);
        float4* f  = dalloc<float4>(n);
        int*    oo = dalloc<int>(n);
        int*    so = dalloc<int>(n);
        int*    es = dalloc<int>(h.exclStart.size());
        int*    ea = dalloc<int>(std::max<size_t>(1, h.exclAtoms.size()));
        double* bx = dalloc<double>(3);
        ck(cudaMemcpy(x, h.x.data(), n * 16, cudaMemcpyHostToDevice), "x");
        ck(cudaMemcpy(v, h.v.data(), n * 16, cudaMemcpyHostToDevice), "v");
        ck(cudaMemset(f, 0, n * 16), "f");
        ck(cudaMemcpy(oo, ids.data(), n * 4, cudaMemcpyHostToDevice), "o");
        ck(cudaMemcpy(so, ids.data(), n * 4, cudaMemcpyHostToDevice), "s");
        ck(cudaMemcpy(es, h.exclStart.data(), h.exclStart.size() * 4, cudaMemcpyHostToDevice), "es");
        if (!h.exclAtoms.empty())
            ck(cudaMemcpy(ea, h.exclAtoms.data(), h.exclAtoms.size() * 4, cudaMemcpyHostToDevice), "ea");
        ck(cudaMemcpy(bx, h.box.data(), 24, cudaMemcpyHostToDevice), "box");
        CgSlots            slots{ x, v, f, oo, so };
        CgExclusions       ex{ es, ea };
        // optional second configuration (Astra B20 f=.99 p10): outer 1.842, inner 1.266, prune 10
        const bool         alt = argc > 2 && std::string(argv[2]) == "alt";
        const CgListConfig cfg{ n, 4, alt ? 1.842f : 1.84100008f, alt ? 1.266f : 1.26300001f, alt ? 10 : 8,
                                CgMaskMode::AtomExact, true, 2 };
        std::printf("config: outer %.6f inner %.6f prune %d%s\n", cfg.outer, cfg.inner, cfg.pruneStride, alt ? " (alt)" : "");
        DeviceList         d(cfg, 1536);
        d.rebuild(slots, bx, ex, st);
        if (d.getError(st) != 0) throw std::runtime_error("rebuild error");
        // displace (sorted slots), keep type bits in w
        {
            std::vector<float4> hx = dread(x, n);
            std::mt19937        rng(11);
            std::uniform_real_distribution<float> u(-0.04f, 0.04f);
            for (auto& p : hx)
            {
                p.x += u(rng);
                p.y += u(rng);
                p.z += u(rng);
            }
            ck(cudaMemcpy(x, hx.data(), n * 16, cudaMemcpyHostToDevice), "x2");
        }
        // reference prune (splitInner<4>, V10 u32 codes)
        d.prune(x, bx, st);
        if (d.getError(st) != 0) throw std::runtime_error("reference prune error");
        const CgPairList rl        = dread(d.inner(), 1).front();
        const int        rcap      = rl.capacity;
        const size_t     nPad      = size_t((n + 7) / 8) * 8;
        const int        nG8       = (n + 7) / 8;
        const auto       rStartEnd = dread(rl.rowStart, 2 * size_t(n) + 1);
        const auto       rEntries  = dread(rl.entries, nPad * rcap);
        const auto       hx        = dread(x, n);
        const unsigned   W         = unsigned(h.waterType);
        // host reference: counts, pureWater (exact rule), max |delta|
        std::vector<int>           rc(n);
        std::vector<unsigned char> pwRef(nG8, 1);
        long long                  nInner = 0, nWater = 0;
        int                        maxIn = 0, maxAbsD = 0;
        auto                       wrapD = [&](int j, int i) {
            int dd = j - i;
            if (dd > n / 2) dd -= n;
            if (dd < -n / 2) dd += n;
            return dd;
        };
        for (int i = 0; i < n; i++)
        {
            rc[i] = rStartEnd[n + 1 + i] - rStartEnd[i];
            nInner += rc[i];
            maxIn = std::max(maxIn, rc[i]);
            bool pw = fbits(hx[i].w) == W;
            nWater += pw ? 1 : 0;
            for (int k = 0; k < rc[i]; k++)
            {
                const int j = int(rEntries[size_t(typedIndex(i, k, rcap, n))] & 0x1ffffU);
                pw          = pw && fbits(hx[j].w) == W;
                maxAbsD     = std::max(maxAbsD, std::abs(wrapD(j, i)));
            }
            if (!pw) pwRef[i / 8] = 0;
        }
        long long nPure = 0;
        for (int g = 0; g < nG8; g++) nPure += pwRef[g];
        std::printf("B: n %d, waterType %u (%lld water atoms, %.1f%%), reference inner %lld entries, max %d/%d per atom,"
                    " max |delta| %d, pure-water stripe groups %lld/%d (%.1f%%), reference failure %d\n",
                    n, W, nWater, 100.0 * nWater / n, nInner, maxIn, rcap, maxAbsD, nPure, nG8, 100.0 * nPure / nG8,
                    d.getError(st));

        // candidate buffers (int16 entries live in a u32 allocation, as the engine passes target.entries)
        CgPairList*    sList  = dalloc<CgPairList>(1);
        unsigned*      sEnt   = dalloc<unsigned>(nPad * 192 / 2);
        int*           sStart = dalloc<int>(2 * size_t(n) + 1);
        int*           sFail  = dalloc<int>(1);
        unsigned char* sPW    = dalloc<unsigned char>(nG8);
        const CgListTarget sTgt{ sList, sEnt, sStart };
        bool               allOk = true;
        auto               runCheck = [&](const char* name, int C, int pad,
                                    const std::function<void(int, int)>& launcher) {
            ck(cudaMemsetAsync(sEnt, 0x7f, nPad * 192 * 2, st), "e0");
            ck(cudaMemsetAsync(sStart, 0xff, (2 * size_t(n) + 1) * 4, st), "s0");
            ck(cudaMemsetAsync(sList, 0, sizeof(CgPairList), st), "l0");
            ck(cudaMemsetAsync(sFail, 0, 4, st), "f0");
            ck(cudaMemsetAsync(sPW, 0xee, nG8, st), "p0");
            launcher(C, pad);
            ck(cudaStreamSynchronize(st), "sync");
            const auto       se    = dread(sStart, 2 * size_t(n) + 1);
            const auto       sw    = dread(sEnt, nPad * size_t(C) / 2);
            const short*     sh    = reinterpret_cast<const short*>(sw.data());
            const auto       pw    = dread(sPW, nG8);
            const CgPairList sl    = dread(sList, 1).front();
            const int        fail  = dread(sFail, 1).front();
            const int        padEff = std::min(pad, 32767);
            long long        bad = 0, badMeta = 0, badPW = 0, nZeroed = 0;
            int              failExp = 0;
            for (int i = 0; i < n; i++)
            {
                const int cnt = std::min(rc[i], C);
                failExp |= rc[i] > C ? int(RowOverflow) : 0;
                badMeta += (se[i] != i * C || se[n + 1 + i] != i * C + cnt) ? 1 : 0;
                for (int k = 0; k < cnt; k++)
                {
                    const int  j     = int(rEntries[size_t(typedIndex(i, k, rcap, n))] & 0x1ffffU);
                    const int  dd    = wrapD(j, i);
                    const bool valid = dd != 0 && dd <= padEff && dd >= -padEff;
                    failExp |= valid ? 0 : int(DeltaOverflow);
                    nZeroed += valid ? 0 : 1;
                    bad += sh[size_t(typedIndex(i, k, C, n))] != short(valid ? dd : 0) ? 1 : 0;
                }
            }
            badMeta += se[n] != n * C ? 1 : 0;
            for (int g = 0; g < nG8; g++) badPW += pw[g] != pwRef[g] ? 1 : 0;
            const bool descOk = sl.nGroups == n && sl.nEntries == n * C && sl.Ci == 1 && sl.rlist == cfg.inner
                                && sl.capacity == C && sl.rowStart == sStart && sl.entries == sEnt
                                && sl.rowEnd == sStart + n + 1;
            const bool ok = bad == 0 && badMeta == 0 && badPW == 0 && descOk && fail == failExp;
            std::printf("  %-26s check c%d pad %5d: entry mismatches %lld (zeroed fail-closed %lld), start/end mismatches %lld,"
                        " pureWater mismatches %lld, descriptor %s, failure %d expected %d -> %s\n",
                        name, C, pad, bad, nZeroed, badMeta, badPW, descOk ? "OK" : "WRONG", fail, failExp, ok ? "PASS" : "FAIL");
            allOk = allOk && ok;
        };
        namespace L = gmx5x::opus_short_lab;
        auto v1 = [&](int C, int pad) { launchShortPrune(x, bx, cfg, d.outer(), sTgt, C, sFail, pad, h.waterType, sPW, st); };
        auto v2 = [&](auto hoistTag, auto skipTag) {
            return [&, hoistTag, skipTag](int C, int pad) {
                constexpr int Hs = decltype(hoistTag)::value, Sk = decltype(skipTag)::value;
                if (C == 144) L::launchV2<144, Hs, Sk>(x, bx, cfg, d.outer(), sTgt, sFail, pad, h.waterType, sPW, st);
                else L::launchV2<192, Hs, Sk>(x, bx, cfg, d.outer(), sTgt, sFail, pad, h.waterType, sPW, st);
            };
        };
        using I0 = std::integral_constant<int, 0>;
        using I1 = std::integral_constant<int, 1>;
        using I2 = std::integral_constant<int, 2>;
        const std::function<void(int, int)> v2h0s0 = v2(I0{}, I0{}), v2h1s0 = v2(I1{}, I0{}), v2h1s2 = v2(I1{}, I2{}),
                                            v2h0s2 = v2(I0{}, I2{});
        for (int pad : { 16384, 2048, 300 })
        {
            runCheck("v1 launchShortPrune", 144, pad, v1);
            runCheck("v2 noHoist noSkip", 144, pad, v2h0s0);
            runCheck("v2 hoist noSkip", 144, pad, v2h1s0);
            runCheck("v2 hoist skip0", 144, pad, v2h1s2);
            runCheck("v2 noHoist skip0", 144, pad, v2h0s2);
        }
        runCheck("v2 hoist skip0", 192, 16384, v2h1s2);

        // timing
        const size_t scratchN = (64u << 20) / 16;
        float4*      scratch  = dalloc<float4>(scratchN);
        float*       sink     = dalloc<float>(1);
        cudaEvent_t  e0, e1;
        ck(cudaEventCreate(&e0), "ev");
        ck(cudaEventCreate(&e1), "ev");
        auto graphUs = [&](auto&& enqueue, int reps) {
            cudaGraph_t     gr;
            cudaGraphExec_t ge;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "cap");
            enqueue();
            ck(cudaStreamEndCapture(st, &gr), "endcap");
            ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "inst");
            for (int w = 0; w < 5; w++) ck(cudaGraphLaunch(ge, st), "warm");
            std::vector<float> t;
            for (int round = 0; round < 3; round++)
            {
                ck(cudaEventRecord(e0, st), "r0");
                for (int k = 0; k < reps; k++) ck(cudaGraphLaunch(ge, st), "launch");
                ck(cudaEventRecord(e1, st), "r1");
                ck(cudaEventSynchronize(e1), "s1");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, e0, e1), "et");
                t.push_back(1000.0f * ms / reps);
            }
            ck(cudaGraphExecDestroy(ge), "d");
            ck(cudaGraphDestroy(gr), "d");
            std::sort(t.begin(), t.end());
            return double(t[1]);
        };
        scratchWrite<<<264, 256, 0, st>>>(scratch, scratchN, 1.0f);
        ck(cudaStreamSynchronize(st), "scratch");
        auto         flushR  = [&] { scratchRead<<<264, 256, 0, st>>>(scratch, scratchN, sink); };
        const double tFlushR = graphUs(flushR, 50);
        CgPairList*  uList   = dalloc<CgPairList>(1);
        unsigned*    uEnt    = dalloc<unsigned>(nPad * 144);
        int*         uStart  = dalloc<int>(2 * size_t(n) + 1);
        int*         uFail   = dalloc<int>(1);
        ck(cudaMemsetAsync(uFail, 0, 4, st), "uf");
        const CgListTarget uTgt{ uList, uEnt, uStart };
        ck(cudaMemsetAsync(sFail, 0, 4, st), "sf");
        struct T
        {
            const char*           name;
            std::function<void()> prune, read;
        };
        const int        rb   = (n * 4 + 127) / 128;
        const CgPairList* ref = d.inner();
        std::vector<T>   ts   = {
            { "splitInner (reference, V10 u32 c192)", [&] { d.prune(x, bx, st); },
              [&] { innerRead<<<rb, 128, 0, st>>>(ref, x, n, sink); } },
            { "launchFastPrune V3 c144 (57e30097)",
              [&] { launchFastPrune(x, bx, cfg, d.outer(), uTgt, 144, uFail, st); },
              [&] { innerRead<<<rb, 128, 0, st>>>(uList, x, n, sink); } },
            { "launchShortPrune c144 pad 16384",
              [&] { launchShortPrune(x, bx, cfg, d.outer(), sTgt, 144, sFail, 16384, h.waterType, sPW, st); },
              [&] { innerReadShort<<<rb, 128, 0, st>>>(sList, x, n, sink); } },
            { "v2 noHoist noSkip c144", [&] { v2h0s0(144, 16384); }, [&] { innerReadShort<<<rb, 128, 0, st>>>(sList, x, n, sink); } },
            { "v2 hoist noSkip c144", [&] { v2h1s0(144, 16384); }, [&] { innerReadShort<<<rb, 128, 0, st>>>(sList, x, n, sink); } },
            { "v2 hoist skip0 c144", [&] { v2h1s2(144, 16384); }, [&] { innerReadShort<<<rb, 128, 0, st>>>(sList, x, n, sink); } },
            { "v2 noHoist skip0 c144", [&] { v2h0s2(144, 16384); }, [&] { innerReadShort<<<rb, 128, 0, st>>>(sList, x, n, sink); } },
        };
        std::printf("timing us (graph, median of 3): warm | L2-cold (64 MB read flush, minus flush %.2f) | after an NB-like"
                    " read of its own list (minus that read)\n",
                    tFlushR);
        for (auto& t : ts)
        {
            t.prune(); // publish this variant's list before timing its reader
            ck(cudaStreamSynchronize(st), "pub");
            const double warm  = graphUs(t.prune, 100);
            const double cold  = graphUs([&] { flushR(); t.prune(); }, 50) - tFlushR;
            const double rd    = graphUs(t.read, 100);
            const double after = graphUs([&] { t.read(); t.prune(); }, 50) - rd;
            std::printf("  %-40s %8.2f | %8.2f | %8.2f   (NB read %.2f)\n", t.name, warm, cold, after, rd);
        }
        ck(cudaStreamSynchronize(st), "sync");
        const int fs = dread(sFail, 1).front(), fu = dread(uFail, 1).front();
        if (fs != 0 || fu != 0 || d.getError(st) != 0) throw std::runtime_error("failure during timing");
        std::printf("SHORT LAB %s\n", allOk ? "PASS (all checks)" : "FAIL");
        return allOk ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
