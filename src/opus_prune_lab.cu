// [OPUS] Fast-prune validation + timing on the real B outer list built by Astra's DeviceList (V10, unmodified).
//  1. DeviceList::rebuild on B (outer 1.841, inner 1.263, prune 8, Ci 4, full, AtomExact, 2 cells per rlist)
//  2. displace coordinates (|d| <= 0.04 nm, types kept) so the prune is not trivial
//  3. reference: DeviceList::prune (list_impl::splitInner<4>) -> inner list A
//     candidate: gmx5x::launchFastPrune into separate buffers -> inner list B
//     compare descriptor, start/end and every live entry bitwise, failure bits
//  4. timing in CUDA graphs: warm (prune alone), L2-cold (64 MB scratch write before each prune, minus the
//     scratch-only time) and engine-like (one NB-like read of the inner list + x per prune, minus that read)
// Build (VM): nvcc -arch=sm_89 -std=c++17 -O3 -DGMX5X_LIST_V10 -I src src/opus_fast_prune_bench.cu
//             src/astra_device_list.cu -o opus_build/prune/bench
// Run: opus_build/prune/bench build/list/B.cgl
#include "astra_device_list.cuh"
#include "astra_system.hpp"
#include "opus_fast_prune.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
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
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}
template<typename T>
static std::vector<T> dread(const T* p, size_t n)
{
    std::vector<T> v(n);
    if (n) ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
    return v;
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
// NB-like consumer: every live inner entry + its x[j] once, as compact::lj<4> touches them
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

// slot-7 production kernel (opus_fast_prune.cuh 9f000658), kept for same-run comparison
namespace gmx5x
{
namespace v2ref
{
constexpr unsigned c_fullMask = 0xffffffffU;
constexpr unsigned c_padEntry = 0x80000000U; // central, mask 0, j 0: never retained, keeps the batch central

// Exactly list_impl::Box (float box, 1/length, fmaf order)
struct PruneBox
{
    float3 length, inv;
};
__device__ __forceinline__ PruneBox pruneBox(const double* box)
{
    PruneBox b;
    b.length = make_float3(box[0], box[1], box[2]);
    b.inv    = make_float3(1.0f / b.length.x, 1.0f / b.length.y, 1.0f / b.length.z);
    return b;
}
__device__ __forceinline__ float pruneDirect2(const float4& a, const float4& b)
{
    const float x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
    return fmaf(x, x, fmaf(y, y, z * z));
}
// list_impl::Box::distance2 (minimum image per component)
__device__ __forceinline__ float pruneDistance2(const PruneBox& bx, const float4& a, const float4& b)
{
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    const float x  = fmaf(-rintf(dx * bx.inv.x), bx.length.x, dx);
    const float y  = fmaf(-rintf(dy * bx.inv.y), bx.length.y, dy);
    const float z  = fmaf(-rintf(dz * bx.inv.z), bx.length.z, dz);
    return fmaf(x, x, fmaf(y, y, z * z));
}
// central ? direct2 : distance2, bitwise: fmaf(-0, L, d) == d for every d (incl. -0)
__device__ __forceinline__ float pruneImage2(const PruneBox& bx, const float4& a, const float4& b, bool central)
{
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    const float sx = central ? 0.0f : rintf(dx * bx.inv.x);
    const float sy = central ? 0.0f : rintf(dy * bx.inv.y);
    const float sz = central ? 0.0f : rintf(dz * bx.inv.z);
    const float x  = fmaf(-sx, bx.length.x, dx);
    const float y  = fmaf(-sy, bx.length.y, dy);
    const float z  = fmaf(-sz, bx.length.z, dz);
    return fmaf(x, x, fmaf(y, y, z * z));
}

template<int Cap, int SCap>
__device__ __forceinline__ void storeChecked(bool r, int k, unsigned c, int i, unsigned* sAtom, unsigned* entries, int n)
{
    if (r && k < Cap)
    {
        if (k < SCap)
        {
            sAtom[k] = c; // sAtom: this atom's staging row
        }
        else
        {
            entries[typedIndex(i, k, Cap, n)] = c;
        }
    }
}

// One block: G stripe groups at a time (two warps = two Ci=4 outer rows per group) and R consecutive group sets in
// sequence (neighbouring groups share most j atoms: L1 reuse). Probe = 1 (benchmarks only): no list output, the
// compaction result feeds a checksum.
template<int Cap, int SCap, int G, int R, int Probe = 0>
__global__ void __launch_bounds__(64 * G, 16 / G) fastPruneV10Kernel(const float4* __restrict__ x, const double* __restrict__ box,
                                                              CgListConfig cfg, const CgPairList* __restrict__ outer,
                                                              CgListTarget inner, int* failure, unsigned* probeSink)
{
    static_assert(SCap % 4 == 0 && SCap >= 32 && SCap <= Cap, "staging capacity");
    constexpr int       SL = SCap + 4; // staging row stride: conflict-free transposed reads
    __shared__ unsigned s_out[Probe ? 1 : G * 8 * SL];
    __shared__ int      s_used[G][8];
    __shared__ PruneBox s_bx;
    const int           warp = threadIdx.x >> 5;
    const int           lane = threadIdx.x & 31;
    const int           g    = warp >> 1; // stripe group within the block
    const int           half = warp & 1;  // outer row within the stripe group
    const int           n    = cfg.nAtoms;
    const int           rb   = Probe ? 0 : (8 * g + 4 * half) * SL; // staging row of atom 0 of this outer row
    const float         limit = cfg.inner * cfg.inner;
    const unsigned      below = (1U << lane) - 1U;
    const std::uint32_t* __restrict__ ent = outer->entries;
    unsigned            chk  = 0;
    if (threadIdx.x == 0)
    {
        s_bx = pruneBox(box);
    }
    __syncthreads();
    for (int rep = 0; rep < R; rep++)
    {
        const int group = (blockIdx.x * R + rep) * G + g;
        const int row   = 2 * group + half;
        const int i0    = 4 * row;
        int       u0 = 0, u1 = 0, u2 = 0, u3 = 0; // retained per atom (may exceed Cap: overflow)
        if (i0 < n)
        {
            const float4   ix0 = x[min(i0, n - 1)], ix1 = x[min(i0 + 1, n - 1)], ix2 = x[min(i0 + 2, n - 1)],
                         ix3 = x[min(i0 + 3, n - 1)];
            const unsigned t0 = __float_as_uint(ix0.w), t1 = __float_as_uint(ix1.w), t2 = __float_as_uint(ix2.w),
                           t3 = __float_as_uint(ix3.w);
            const unsigned tc0 = (t0 & 15U) << 21, tc1 = (t1 & 15U) << 21, tc2 = (t2 & 15U) << 21, tc3 = (t3 & 15U) << 21;
            const unsigned tiOr  = t0 | t1 | t2 | t3;
            const int      begin = outer->rowStart[row];
            const int      stop  = pairEnd(*outer, row);
            unsigned       eA    = begin + lane < stop ? __ldg(ent + begin + lane) : c_padEntry;
            unsigned       eB    = begin + 32 + lane < stop ? __ldg(ent + begin + 32 + lane) : c_padEntry;
            float4         xA    = __ldg(x + pairJ(eA));
            for (int p = begin; p < stop; p += 32)
            {
                const int      pc      = p + 64 + lane;
                const unsigned eC      = pc < stop ? __ldg(ent + pc) : c_padEntry;
                const float4   xB      = __ldg(x + pairJ(eB));
                const unsigned entry   = eA;
                const float4   xj      = xA;
                const bool     central = pairCentral(entry);
                float          d0, d1, d2, d3;
                if (__ballot_sync(c_fullMask, central) == c_fullMask)
                {
                    d0 = pruneDirect2(ix0, xj);
                    d1 = pruneDirect2(ix1, xj);
                    d2 = pruneDirect2(ix2, xj);
                    d3 = pruneDirect2(ix3, xj);
                }
                else
                {
                    const PruneBox bx = s_bx;
                    d0 = pruneImage2(bx, ix0, xj, central);
                    d1 = pruneImage2(bx, ix1, xj, central);
                    d2 = pruneImage2(bx, ix2, xj, central);
                    d3 = pruneImage2(bx, ix3, xj, central);
                }
                const unsigned tj   = __float_as_uint(xj.w);
                const unsigned code = unsigned(pairJ(entry)) | ((tj & 15U) << 17) | (central ? 0U : 0x80000000U);
                // mask bit a selects limit or -1 (d >= 0 is never < -1): one compare per atom
                const bool     r0   = d0 < ((entry & 1U) ? limit : -1.0f);
                const bool     r1   = d1 < ((entry & 2U) ? limit : -1.0f);
                const bool     r2   = d2 < ((entry & 4U) ? limit : -1.0f);
                const bool     r3   = d3 < ((entry & 8U) ? limit : -1.0f);
                const unsigned v0   = __ballot_sync(c_fullMask, r0);
                const unsigned v1   = __ballot_sync(c_fullMask, r1);
                const unsigned v2   = __ballot_sync(c_fullMask, r2);
                const unsigned v3   = __ballot_sync(c_fullMask, r3);
                const int      k0   = u0 + __popc(v0 & below);
                const int      k1   = u1 + __popc(v1 & below);
                const int      k2   = u2 + __popc(v2 & below);
                const int      k3   = u3 + __popc(v3 & below);
                if constexpr (Probe != 0)
                {
                    chk += (r0 ? code + k0 : 0U) ^ (r1 ? code + k1 : 0U) ^ (r2 ? code + k2 : 0U) ^ (r3 ? code + k3 : 0U);
                }
                else if (max(max(u0, u1), max(u2, u3)) <= SCap - 32) // warp-uniform: every k < SCap <= Cap
                {
                    if (r0) s_out[rb + k0] = code | tc0;
                    if (r1) s_out[rb + SL + k1] = code | tc1;
                    if (r2) s_out[rb + 2 * SL + k2] = code | tc2;
                    if (r3) s_out[rb + 3 * SL + k3] = code | tc3;
                }
                else
                {
                    storeChecked<Cap, SCap>(r0, k0, code | tc0, i0, s_out + rb, inner.entries, n);
                    storeChecked<Cap, SCap>(r1, k1, code | tc1, i0 + 1, s_out + rb + SL, inner.entries, n);
                    storeChecked<Cap, SCap>(r2, k2, code | tc2, i0 + 2, s_out + rb + 2 * SL, inner.entries, n);
                    storeChecked<Cap, SCap>(r3, k3, code | tc3, i0 + 3, s_out + rb + 3 * SL, inner.entries, n);
                }
                if ((tj | tiOr) >= 16U) // splitInner's DeltaOverflow test on stored entries; never taken for B
                {
                    const bool bad = (r0 && k0 < Cap && (t0 | tj) >= 16U) || (r1 && k1 < Cap && (t1 | tj) >= 16U)
                                     || (r2 && k2 < Cap && (t2 | tj) >= 16U) || (r3 && k3 < Cap && (t3 | tj) >= 16U);
                    if (bad)
                    {
                        atomicOr(failure, DeltaOverflow);
                    }
                }
                u0 += __popc(v0);
                u1 += __popc(v1);
                u2 += __popc(v2);
                u3 += __popc(v3);
                eA = eB;
                xA = xB;
                eB = eC;
            }
        }
        if constexpr (Probe != 0)
        {
            chk += unsigned(u0 + u1 + u2 + u3);
            continue;
        }
        if (lane == 0)
        {
            s_used[g][4 * half + 0] = u0;
            s_used[g][4 * half + 1] = u1;
            s_used[g][4 * half + 2] = u2;
            s_used[g][4 * half + 3] = u3;
        }
        __syncthreads();
        // Coalesced write-out of the staged part of each stripe group block and per-atom metadata
        const int gi0 = 8 * group;
        if (gi0 < n)
        {
            int maxStaged = 0;
#pragma unroll
            for (int a = 0; a < 8; a++)
            {
                maxStaged = max(maxStaged, min(s_used[g][a], SCap));
            }
            const int       nWords = ((maxStaged + 3) >> 2) * 32;
            unsigned*       dst    = inner.entries + static_cast<size_t>(group) * (8 * Cap);
            const unsigned* src    = s_out + g * 8 * SL;
            for (int q = threadIdx.x & 63; q < nWords; q += 64)
            {
                dst[q] = src[((q >> 2) & 7) * SL + (q >> 5) * 4 + (q & 3)];
            }
            const int t64 = threadIdx.x & 63;
            if (t64 < 8)
            {
                const int i = gi0 + t64;
                if (i < n)
                {
                    const int used = s_used[g][t64];
                    int*      st   = inner.rowEnd; // list_impl::Target::start, 2n+1 ints
                    if (used > Cap)
                    {
                        atomicOr(failure, RowOverflow);
                    }
                    st[i]         = i * Cap;
                    st[n + 1 + i] = i * Cap + min(used, Cap);
                }
            }
        }
        if (rep + 1 < R)
        {
            __syncthreads(); // staging rows and s_used are reused by the next group set
        }
    } // rep
    if constexpr (Probe != 0)
    {
        if (chk == 0x9e3779b9U)
        {
            probeSink[0] = chk;
        }
        return;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        int* st     = inner.rowEnd;
        st[n]       = n * Cap;
        *inner.list = CgPairList{ st, inner.entries, n, n * Cap, 1, cfg.inner, st + n + 1, Cap };
    }
}

template<int Cap, int SCap, int G, int R, int Probe = 0>
inline void launchFastPruneT(const float4* x, const double* box, CgListConfig cfg, const CgPairList* outer,
                             CgListTarget inner, int* failure, cudaStream_t stream, unsigned* probeSink = nullptr)
{
    const int nGroups8 = (cfg.nAtoms + 7) / 8;
    fastPruneV10Kernel<Cap, SCap, G, R, Probe>
            <<<(nGroups8 + G * R - 1) / (G * R), 64 * G, 0, stream>>>(x, box, cfg, outer, inner, failure, probeSink);
}
} // namespace v2ref
} // namespace gmx5x

// [OPUS] experimental: batch skip by cluster bounding sphere (derived from opus_fast_prune.cuh 57e30097)
namespace gmx5x
{
namespace lab
{
using namespace gmx5x::opus_prune;
// One block = G stripe groups (8 atoms each; two warps = the group's two Ci=4 outer rows). A launch covers stripe
// groups groupBegin + groupStride * j, j < groupCount (rolling parts: groupBegin = part, groupStride = parts).
// Pipe 2: outer entries two batches and x[j] one batch ahead; Pipe 1: entries one batch ahead, x[j] in-batch
// (fewer live registers). Probe = 1 (benchmarks only): no list output, the compaction result feeds a checksum.
// Skip 1: skip a batch when every j is farther than inner + R + 1e-3 from the i-cluster centre (R = cluster
// radius); Skip 2: the same around atom 0. Minimum-image triangle inequality: never skips a retained pair.
template<int Cap, int G, int Pipe = 2, int Probe = 0, int Skip = 1>
__global__ void __launch_bounds__(64 * G, 16 / G) labPruneKernel(const float4* __restrict__ x, const double* __restrict__ box,
                                                                     CgListConfig cfg, const CgPairList* __restrict__ outer,
                                                                     CgListTarget inner, int* failure, unsigned* probeSink,
                                                                     int groupBegin, int groupStride, int groupCount)
{
    static_assert(Cap % 16 == 0 && Cap >= 32, "capacity: multiple of 16");
    constexpr int SL = Cap + 4; // staging row stride (words); SL % 8 == 4: conflict-free transposed reads
    static_assert(SL % 8 == 4, "staging stride");
    __shared__ unsigned s_out[Probe ? 1 : G * 8 * SL];
    __shared__ int      s_used[G][8];
    __shared__ PruneBox s_bx;
    const int           warp  = threadIdx.x >> 5;
    const int           lane  = threadIdx.x & 31;
    const int           g     = warp >> 1; // stripe group within the block
    const int           half  = warp & 1;  // outer row within the stripe group
    const int           n     = cfg.nAtoms;
    const int           j     = blockIdx.x * G + g;
    const bool          active = j < groupCount;
    const int           group = groupBegin + groupStride * j;
    const int           row   = 2 * group + half;
    const int           i0    = 4 * row;
    // staging word index of this row's atom 0 (atom a adds a * SL); pinned in a register (no per-store remat)
    int                 rb    = Probe ? 0 : (8 * g + 4 * half) * SL;
    asm volatile("" : "+r"(rb));
    int                 u0 = 0, u1 = 0, u2 = 0, u3 = 0; // retained per atom (may exceed Cap: overflow)
    unsigned            chk = 0;
    if (threadIdx.x == 0)
    {
        s_bx = pruneBox(box);
    }
    __syncthreads();
    if (active && i0 < n)
    {
        const float    limit = cfg.inner * cfg.inner;
        unsigned       below = (1U << lane) - 1U;
        asm volatile("" : "+r"(below));
        const std::uint32_t* __restrict__ ent = outer->entries;
        const float4   ix0 = x[min(i0, n - 1)], ix1 = x[min(i0 + 1, n - 1)], ix2 = x[min(i0 + 2, n - 1)],
                     ix3 = x[min(i0 + 3, n - 1)];
        const unsigned t0 = __float_as_uint(ix0.w), t1 = __float_as_uint(ix1.w), t2 = __float_as_uint(ix2.w),
                       t3 = __float_as_uint(ix3.w);
        unsigned       tc0 = (t0 & 15U) << 21, tc1 = (t1 & 15U) << 21, tc2 = (t2 & 15U) << 21, tc3 = (t3 & 15U) << 21;
        asm volatile("" : "+r"(tc0), "+r"(tc1), "+r"(tc2), "+r"(tc3));
        const unsigned tiOr  = t0 | t1 | t2 | t3;
        float          cx, cy, cz, farLim2;
        {
            if constexpr (Skip == 1)
            {
                cx = 0.25f * ((ix0.x + ix1.x) + (ix2.x + ix3.x));
                cy = 0.25f * ((ix0.y + ix1.y) + (ix2.y + ix3.y));
                cz = 0.25f * ((ix0.z + ix1.z) + (ix2.z + ix3.z));
            }
            else
            {
                cx = ix0.x;
                cy = ix0.y;
                cz = ix0.z;
            }
            const float4 c4 = make_float4(cx, cy, cz, 0.0f);
            const float  r2 = fmaxf(fmaxf(pruneDirect2(ix0, c4), pruneDirect2(ix1, c4)),
                                   fmaxf(pruneDirect2(ix2, c4), pruneDirect2(ix3, c4)));
            const float  lim = cfg.inner + sqrtf(r2) + 1e-3f;
            farLim2          = lim * lim;
        }
        const int      begin = outer->rowStart[row];
        const int      stop  = pairEnd(*outer, row);
        unsigned       eA    = begin + lane < stop ? __ldg(ent + begin + lane) : c_padEntry;
        unsigned       eB    = Pipe == 2 && begin + 32 + lane < stop ? __ldg(ent + begin + 32 + lane) : c_padEntry;
        float4         xA    = Pipe == 2 ? __ldg(x + pairJ(eA)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int p = begin; p < stop; p += 32)
        {
            const int      pc      = p + (Pipe == 2 ? 64 : 32) + lane;
            const unsigned eC      = pc < stop ? __ldg(ent + pc) : c_padEntry;
            const float4   xB      = Pipe == 2 ? __ldg(x + pairJ(eB)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const unsigned entry   = eA;
            const float4   xj      = Pipe == 2 ? xA : __ldg(x + pairJ(eA));
            const bool     central = pairCentral(entry);
            const bool     allCentral = __ballot_sync(c_fullMask, central) == c_fullMask;
            float          dc2;
            if (allCentral)
            {
                const float dx = xj.x - cx, dy = xj.y - cy, dz = xj.z - cz;
                dc2            = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            }
            else
            {
                const PruneBox bxc = s_bx;
                float          dx  = xj.x - cx, dy = xj.y - cy, dz = xj.z - cz;
                dx                 = fmaf(-rintf(dx * bxc.inv.x), bxc.length.x, dx);
                dy                 = fmaf(-rintf(dy * bxc.inv.y), bxc.length.y, dy);
                dz                 = fmaf(-rintf(dz * bxc.inv.z), bxc.length.z, dz);
                dc2                = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            }
            const bool far = dc2 > farLim2 || (entry & 15U) == 0U;
            if (!__all_sync(c_fullMask, far))
            {
            float          d0, d1, d2, d3;
            if (allCentral)
            {
                d0 = pruneDirect2(ix0, xj);
                d1 = pruneDirect2(ix1, xj);
                d2 = pruneDirect2(ix2, xj);
                d3 = pruneDirect2(ix3, xj);
            }
            else
            {
                const PruneBox bx = s_bx;
                d0 = pruneImage2(bx, ix0, xj, central);
                d1 = pruneImage2(bx, ix1, xj, central);
                d2 = pruneImage2(bx, ix2, xj, central);
                d3 = pruneImage2(bx, ix3, xj, central);
            }
            const unsigned tj   = __float_as_uint(xj.w);
            const unsigned code = unsigned(pairJ(entry)) | ((tj & 15U) << 17) | (central ? 0U : 0x80000000U);
            // mask bit a selects limit or -1 (d >= 0 is never < -1): one compare per atom
            const bool     r0   = d0 < ((entry & 1U) ? limit : -1.0f);
            const bool     r1   = d1 < ((entry & 2U) ? limit : -1.0f);
            const bool     r2   = d2 < ((entry & 4U) ? limit : -1.0f);
            const bool     r3   = d3 < ((entry & 8U) ? limit : -1.0f);
            const unsigned v0   = __ballot_sync(c_fullMask, r0);
            const unsigned v1   = __ballot_sync(c_fullMask, r1);
            const unsigned v2   = __ballot_sync(c_fullMask, r2);
            const unsigned v3   = __ballot_sync(c_fullMask, r3);
            const int      k0   = u0 + __popc(v0 & below);
            const int      k1   = u1 + __popc(v1 & below);
            const int      k2   = u2 + __popc(v2 & below);
            const int      k3   = u3 + __popc(v3 & below);
            if constexpr (Probe != 0)
            {
                chk += (r0 ? code + k0 : 0U) ^ (r1 ? code + k1 : 0U) ^ (r2 ? code + k2 : 0U) ^ (r3 ? code + k3 : 0U);
            }
            else
            {
                // stored = retained and k < Cap (as splitInner); the whole row is staged in shared memory
                if (r0 && k0 < Cap) s_out[rb + k0] = code | tc0;
                if (r1 && k1 < Cap) s_out[rb + SL + k1] = code | tc1;
                if (r2 && k2 < Cap) s_out[rb + 2 * SL + k2] = code | tc2;
                if (r3 && k3 < Cap) s_out[rb + 3 * SL + k3] = code | tc3;
            }
            if ((tj | tiOr) >= 16U) // splitInner's DeltaOverflow test on stored entries; never taken for B
            {
                const bool bad = (r0 && k0 < Cap && (t0 | tj) >= 16U) || (r1 && k1 < Cap && (t1 | tj) >= 16U)
                                 || (r2 && k2 < Cap && (t2 | tj) >= 16U) || (r3 && k3 < Cap && (t3 | tj) >= 16U);
                if (bad)
                {
                    atomicOr(failure, DeltaOverflow);
                }
            }
            u0 += __popc(v0);
            u1 += __popc(v1);
            u2 += __popc(v2);
            u3 += __popc(v3);
            } // not all far
            if constexpr (Pipe == 2)
            {
                eA = eB;
                xA = xB;
                eB = eC;
            }
            else
            {
                eA = eC;
            }
        }
    }
    if constexpr (Probe != 0)
    {
        chk += unsigned(u0 + u1 + u2 + u3);
        if (chk == 0x9e3779b9U)
        {
            probeSink[0] = chk;
        }
        return;
    }
    if (lane == 0)
    {
        s_used[g][4 * half + 0] = u0;
        s_used[g][4 * half + 1] = u1;
        s_used[g][4 * half + 2] = u2;
        s_used[g][4 * half + 3] = u3;
    }
    __syncthreads();
    // Coalesced write-out of each stripe group block [0, ceil(max stored / 4) * 32) and per-atom metadata
    const int gi0 = 8 * group;
    if (active && gi0 < n)
    {
        int maxStored = 0;
#pragma unroll
        for (int a = 0; a < 8; a++)
        {
            maxStored = max(maxStored, min(s_used[g][a], Cap));
        }
        const int       nWords = ((maxStored + 3) >> 2) * 32;
        unsigned*       dst    = inner.entries + static_cast<size_t>(group) * (8 * Cap);
        const unsigned* src    = s_out + g * 8 * SL;
        for (int q = threadIdx.x & 63; q < nWords; q += 64)
        {
            dst[q] = src[((q >> 2) & 7) * SL + (q >> 5) * 4 + (q & 3)];
        }
        const int t64 = threadIdx.x & 63;
        if (t64 < 8)
        {
            const int i = gi0 + t64;
            if (i < n)
            {
                const int used = s_used[g][t64];
                int*      st   = inner.rowEnd; // list_impl::Target::start, 2n+1 ints
                if (used > Cap)
                {
                    atomicOr(failure, RowOverflow);
                }
                st[i]         = i * Cap;
                st[n + 1 + i] = i * Cap + min(used, Cap);
            }
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        int* st     = inner.rowEnd;
        st[n]       = n * Cap;
        *inner.list = CgPairList{ st, inner.entries, n, n * Cap, 1, cfg.inner, st + n + 1, Cap };
    }
}

template<int Cap, int Skip>
inline void launchLab(const float4* x, const double* box, CgListConfig cfg, const CgPairList* outer, CgListTarget inner,
                      int* failure, cudaStream_t stream)
{
    const int nGroups8 = (cfg.nAtoms + 7) / 8;
    labPruneKernel<Cap, 1, 2, 0, Skip><<<nGroups8, 64, 0, stream>>>(x, box, cfg, outer, inner, failure, nullptr, 0, 1, nGroups8);
}
} // namespace lab
} // namespace gmx5x

namespace variants
{
using namespace gmx5x::opus_prune;
// Mode 0 staged stripe (= production) | 1 direct global stores | 2 no stores (all compute, checksum) |
// 3 loads only (entries + x[j]) | 4 entries only | 5 staged per-atom rows (stride Cap+4) + transposed copy-out
template<int Cap, int Mode, int GroupsPerBlock>
__global__ void __launch_bounds__(64 * GroupsPerBlock) pruneVariant(const float4* __restrict__ x, const double* box,
                                                                     CgListConfig cfg, const CgPairList* outer,
                                                                     CgListTarget inner, int* failure, unsigned* sink)
{
    constexpr int       SL = Cap + 4;
    __shared__ unsigned s_out[GroupsPerBlock][Mode == 0 ? 8 * Cap : (Mode == 5 ? 8 * SL : 1)];
    __shared__ int      s_used[GroupsPerBlock][8];
    const int           warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int           g = warp >> 1, half = warp & 1;
    const int           group = blockIdx.x * GroupsPerBlock + g;
    const int           n = cfg.nAtoms, row = 2 * group + half, i0 = 4 * row;
    int                 u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    unsigned            chk = 0;
    if (i0 < n)
    {
        const PruneBox bx    = pruneBox(box);
        const float    limit = cfg.inner * cfg.inner;
        const float4   ix0 = x[min(i0, n - 1)], ix1 = x[min(i0 + 1, n - 1)], ix2 = x[min(i0 + 2, n - 1)],
                     ix3 = x[min(i0 + 3, n - 1)];
        const unsigned t0 = __float_as_uint(ix0.w), t1 = __float_as_uint(ix1.w), t2 = __float_as_uint(ix2.w),
                       t3 = __float_as_uint(ix3.w);
        const std::uint32_t* __restrict__ entries = outer->entries;
        const int begin = outer->rowStart[row], stop = pairEnd(*outer, row);
        unsigned  eA = begin + lane < stop ? entries[begin + lane] : 0U;
        unsigned  eB = begin + 32 + lane < stop ? entries[begin + 32 + lane] : 0U;
        float4    xA = Mode == 4 ? make_float4(0, 0, 0, 0) : x[pairJ(eA)];
        const int sOff = 16 * half;
        unsigned* gdst = inner.entries + static_cast<size_t>(group) * (8 * Cap);
        for (int p = begin; p < stop; p += 32)
        {
            const int      pc = p + 64 + lane;
            const unsigned eC = pc < stop ? entries[pc] : 0U;
            const float4   xB = Mode == 4 ? make_float4(0, 0, 0, 0) : x[pairJ(eB)];
            const unsigned entry = eA;
            const float4   xj    = xA;
            if constexpr (Mode == 3 || Mode == 4)
            {
                chk += entry + __float_as_uint(xj.x);
            }
            else
            {
                const int  j       = pairJ(entry);
                const bool central = pairCentral(entry);
                unsigned   near;
                if (central)
                {
                    near = (pruneDirect2(ix0, xj) < limit ? 1U : 0U) | (pruneDirect2(ix1, xj) < limit ? 2U : 0U)
                           | (pruneDirect2(ix2, xj) < limit ? 4U : 0U) | (pruneDirect2(ix3, xj) < limit ? 8U : 0U);
                }
                else
                {
                    near = (pruneDistance2(bx, ix0, xj) < limit ? 1U : 0U)
                           | (pruneDistance2(bx, ix1, xj) < limit ? 2U : 0U)
                           | (pruneDistance2(bx, ix2, xj) < limit ? 4U : 0U)
                           | (pruneDistance2(bx, ix3, xj) < limit ? 8U : 0U);
                }
                const unsigned keep  = near & pairMask(entry);
                const unsigned tj    = __float_as_uint(xj.w);
                const unsigned code  = unsigned(j) | ((tj & 15U) << 17) | (unsigned(!central) << 31);
                const unsigned below = (1U << lane) - 1U;
#define OPUS_V_ATOM(a, ua, ta)                                                                                 \
    {                                                                                                         \
        const bool     retained = ((keep >> (a)) & 1U) != 0U;                                                 \
        const unsigned votes    = __ballot_sync(c_fullMask, retained);                                        \
        const int      idx      = ua + __popc(votes & below);                                                 \
        if (retained && idx < Cap)                                                                            \
        {                                                                                                     \
            if ((ta | tj) >= 16U) atomicOr(failure, DeltaOverflow);                                           \
            const unsigned c   = code | ((ta & 15U) << 21);                                                   \
            const int      off = (idx >> 2) * 32 + sOff + 4 * (a) + (idx & 3);                                \
            if constexpr (Mode == 0) s_out[g][off] = c;                                                       \
            else if constexpr (Mode == 5) s_out[g][(4 * half + (a)) * SL + idx] = c;                          \
            else if constexpr (Mode == 1) gdst[off] = c;                                                      \
            else chk += c;                                                                                    \
        }                                                                                                     \
        ua += __popc(votes);                                                                                  \
    }
                OPUS_V_ATOM(0, u0, t0)
                OPUS_V_ATOM(1, u1, t1)
                OPUS_V_ATOM(2, u2, t2)
                OPUS_V_ATOM(3, u3, t3)
#undef OPUS_V_ATOM
            }
            eA = eB;
            xA = xB;
            eB = eC;
        }
    }
    if (lane == 0)
    {
        s_used[g][4 * half + 0] = u0;
        s_used[g][4 * half + 1] = u1;
        s_used[g][4 * half + 2] = u2;
        s_used[g][4 * half + 3] = u3;
    }
    if constexpr (Mode >= 2 && Mode <= 4)
    {
        if (chk == 0x9e3779b9U) sink[0] = chk;
        return;
    }
    __syncthreads();
    const int gi0 = 8 * group;
    if (gi0 < n)
    {
        if constexpr (Mode == 0 || Mode == 5)
        {
            int maxUsed = 0;
#pragma unroll
            for (int a = 0; a < 8; a++) maxUsed = max(maxUsed, min(s_used[g][a], Cap));
            const int nWords = ((maxUsed + 3) >> 2) * 32;
            unsigned* dst    = inner.entries + static_cast<size_t>(group) * (8 * Cap);
            for (int q = threadIdx.x & 63; q < nWords; q += 64)
            {
                if constexpr (Mode == 0) dst[q] = s_out[g][q];
                else dst[q] = s_out[g][((q >> 2) & 7) * SL + (q >> 5) * 4 + (q & 3)];
            }
        }
        const int t64 = threadIdx.x & 63;
        if (t64 < 8)
        {
            const int i = gi0 + t64;
            if (i < n)
            {
                const int used = s_used[g][t64];
                int*      st   = inner.rowEnd;
                if (used > Cap) atomicOr(failure, RowOverflow);
                st[i]         = i * Cap;
                st[n + 1 + i] = i * Cap + min(used, Cap);
            }
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        int* st     = inner.rowEnd;
        st[n]       = n * Cap;
        *inner.list = CgPairList{ st, inner.entries, n, n * Cap, 1, cfg.inner, st + n + 1, Cap };
    }
}
template<int Cap, int Mode, int G>
void launchVariant(const float4* x, const double* box, CgListConfig cfg, const CgPairList* outer, CgListTarget t,
                   int* failure, unsigned* sink, cudaStream_t st)
{
    const int groups = (cfg.nAtoms + 7) / 8;
    pruneVariant<Cap, Mode, G><<<(groups + G - 1) / G, 64 * G, 0, st>>>(x, box, cfg, outer, t, failure, sink);
}
} // namespace variants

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
        CgSlots      slots{ x, v, f, oo, so };
        CgExclusions ex{ es, ea };
        const CgListConfig cfg{ n, 4, 1.84100008f, 1.26300001f, 8, CgMaskMode::AtomExact, true, 2 };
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
        // outer statistics
        const CgPairList   ol     = dread(d.outer(), 1).front();
        const auto         oStart = dread(ol.rowStart, ol.nGroups + 1);
        const auto         oEnd   = dread(ol.rowEnd, ol.nGroups);
        long long          live   = 0;
        int                maxRow = 0;
        for (int r = 0; r < ol.nGroups; r++)
        {
            live += oEnd[r] - oStart[r];
            maxRow = std::max(maxRow, oEnd[r] - oStart[r]);
        }
        std::printf("B outer: %d rows, %lld live entries (%.1f MB live, span %.1f MB), mean %.1f max %d per row\n",
                    ol.nGroups, live, live * 4e-6, double(oStart[ol.nGroups]) * 4e-6, double(live) / ol.nGroups, maxRow);
        // reference prune
        d.prune(x, bx, st);
        if (d.getError(st) != 0) throw std::runtime_error("reference prune error");
        const CgPairList rl = dread(d.inner(), 1).front();
        const int        cap = rl.capacity;
        const size_t     nPad = size_t((n + 7) / 8) * 8;
        const auto       rStartEnd = dread(rl.rowStart, 2 * size_t(n) + 1);
        const auto       rEntries  = dread(rl.entries, nPad * cap);
        // candidate
        CgPairList* myList  = dalloc<CgPairList>(1);
        unsigned*   myEnt   = dalloc<unsigned>(nPad * cap);
        int*        myStart = dalloc<int>(2 * size_t(n) + 1);
        int*        myFail  = dalloc<int>(1);
        ck(cudaMemsetAsync(myFail, 0, 4, st), "f0");
        ck(cudaMemsetAsync(myEnt, 0xff, nPad * cap * 4, st), "e0");
        const CgListTarget tgt{ myList, myEnt, myStart };
        launchFastPrune(x, bx, cfg, d.outer(), tgt, cap, myFail, st);
        ck(cudaStreamSynchronize(st), "sync");
        const CgPairList ml       = dread(myList, 1).front();
        const auto       mStartEnd = dread(myStart, 2 * size_t(n) + 1);
        const auto       mEntries  = dread(myEnt, nPad * cap);
        const int        mFail     = dread(myFail, 1).front();
        long long        nInner = 0, bad = 0, badMeta = 0;
        int              maxIn  = 0;
        for (int i = 0; i < n; i++)
        {
            const int rc = rStartEnd[n + 1 + i] - rStartEnd[i], mc = mStartEnd[n + 1 + i] - mStartEnd[i];
            badMeta += (rStartEnd[i] != mStartEnd[i] || rStartEnd[n + 1 + i] != mStartEnd[n + 1 + i]) ? 1 : 0;
            nInner += rc;
            maxIn = std::max(maxIn, rc);
            for (int k = 0; k < std::min(rc, mc); k++)
            {
                const size_t at = size_t(typedIndex(i, k, cap, n));
                bad += rEntries[at] != mEntries[at] ? 1 : 0;
            }
        }
        badMeta += rStartEnd[n] != mStartEnd[n] ? 1 : 0;
        const bool descOk = ml.nGroups == rl.nGroups && ml.nEntries == rl.nEntries && ml.Ci == rl.Ci
                            && ml.rlist == rl.rlist && ml.capacity == rl.capacity && ml.rowStart == myStart
                            && ml.entries == myEnt && ml.rowEnd == myStart + n + 1;
        std::printf("inner: %lld entries (%.1f MB), max %d/%d per atom | entry mismatches %lld, start/end mismatches %lld, "
                    "descriptor %s, failure ref %d cand %d\n",
                    nInner, nInner * 4e-6, maxIn, cap, bad, badMeta, descOk ? "OK" : "WRONG", d.getError(st), mFail);
        const bool pass = bad == 0 && badMeta == 0 && descOk && mFail == 0;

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
        auto ref    = [&] { d.prune(x, bx, st); };
        auto cand   = [&] { launchFastPrune(x, bx, cfg, d.outer(), tgt, cap, myFail, st); };
        auto flushR = [&] { scratchRead<<<264, 256, 0, st>>>(scratch, scratchN, sink); };
        auto nbOf   = [&](const CgPairList* l) { innerRead<<<(n * 4 + 127) / 128, 128, 0, st>>>(l, x, n, sink); };
        // fill the scratch once so the read flush is well defined
        scratchWrite<<<264, 256, 0, st>>>(scratch, scratchN, 1.0f);
        ck(cudaStreamSynchronize(st), "scratch");
        const double tFlushR = graphUs(flushR, 50);
        const CgPairList* oOrig = d.outer();
        {
            const std::vector<unsigned> oEnt = dread(ol.entries, size_t(oStart[ol.nGroups]));
            long long nb = 0, allC = 0, noneC = 0;
            for (int r = 0; r < ol.nGroups; r++)
            {
                for (int p0 = oStart[r]; p0 < oEnd[r]; p0 += 32)
                {
                    int c = 0, m = 0;
                    for (int q = p0; q < std::min(p0 + 32, oEnd[r]); q++, m++) c += (oEnt[q] >> 31) & 1U;
                    nb++;
                    allC += c == m ? 1 : 0;
                    noneC += c == 0 ? 1 : 0;
                }
            }
            std::printf("outer batches of 32: %lld (all central %.1f%%, none central %.1f%%, mixed %.1f%%)\n", nb,
                        100.0 * allC / nb, 100.0 * noneC / nb, 100.0 * (nb - allC - noneC) / nb);
            // skippable batches: none retained (exact, double precision), and the bounding-sphere tests
            const std::vector<float4> hx = dread(x, n);
            double                    L[3] = { h.box[0], h.box[1], h.box[2] };
            auto mi = [&](double d, int c) { return d - L[c] * std::nearbyint(d / L[c]); };
            long long noneRet = 0, skipC = 0, skipA0 = 0, entriesFarC = 0, entriesTot = 0;
            double    sumR = 0, sumR0 = 0;
            const double rin = 1.26300001;
            for (int r = 0; r < ol.nGroups; r++)
            {
                double xi[4][3];
                for (int a = 0; a < 4; a++)
                {
                    const float4 p = hx[std::min(4 * r + a, n - 1)];
                    xi[a][0] = p.x; xi[a][1] = p.y; xi[a][2] = p.z;
                }
                double c[3], R = 0, R0 = 0;
                for (int d = 0; d < 3; d++) c[d] = 0.25 * (xi[0][d] + xi[1][d] + xi[2][d] + xi[3][d]);
                for (int a = 0; a < 4; a++)
                {
                    double q = 0, q0 = 0;
                    for (int d = 0; d < 3; d++) { q += (xi[a][d] - c[d]) * (xi[a][d] - c[d]); q0 += (xi[a][d] - xi[0][d]) * (xi[a][d] - xi[0][d]); }
                    R = std::max(R, std::sqrt(q)); R0 = std::max(R0, std::sqrt(q0));
                }
                sumR += R; sumR0 += R0;
                for (int p0 = oStart[r]; p0 < oEnd[r]; p0 += 32)
                {
                    bool any = false, allFarC = true, allFarA = true;
                    for (int q = p0; q < std::min(p0 + 32, oEnd[r]); q++)
                    {
                        const unsigned e = oEnt[q];
                        const int      j = int((e >> 8) & 0x1ffffU);
                        const float4   pj = hx[j];
                        double dc = 0, da = 0;
                        for (int d = 0; d < 3; d++)
                        {
                            const double pv = d == 0 ? pj.x : d == 1 ? pj.y : pj.z;
                            const double u = mi(pv - c[d], d), w = mi(pv - xi[0][d], d);
                            dc += u * u; da += w * w;
                        }
                        dc = std::sqrt(dc); da = std::sqrt(da);
                        const bool farC = dc > rin + R + 1e-3, farA = da > rin + R0 + 1e-3;
                        entriesFarC += farC ? 1 : 0; entriesTot++;
                        allFarC = allFarC && farC; allFarA = allFarA && farA;
                        for (int a = 0; a < 4; a++)
                        {
                            if (!((e >> a) & 1U)) continue;
                            double q2 = 0;
                            for (int d = 0; d < 3; d++)
                            {
                                const double pv = d == 0 ? pj.x : d == 1 ? pj.y : pj.z;
                                const double u = mi(xi[a][d] - pv, d);
                                q2 += u * u;
                            }
                            any = any || q2 < rin * rin;
                        }
                    }
                    noneRet += any ? 0 : 1; skipC += allFarC ? 1 : 0; skipA0 += allFarA ? 1 : 0;
                }
            }
            std::printf("batches with no retained pair %.1f%% | skippable: centre sphere %.1f%%, atom-0 sphere %.1f%% | entries far"
                        " (centre) %.1f%% | mean cluster R %.3f nm, R0 %.3f nm\n",
                        100.0 * noneRet / nb, 100.0 * skipC / nb, 100.0 * skipA0 / nb, 100.0 * entriesFarC / entriesTot,
                        sumR / ol.nGroups, sumR0 / ol.nGroups);
        }
        unsigned*         vsink = dalloc<unsigned>(1);
        auto vcheck = [&](const std::function<void()>& launch, int C, const char* name) {
            ck(cudaMemsetAsync(myEnt, 0xff, nPad * cap * 4, st), "e0");
            ck(cudaMemsetAsync(myStart, 0xff, (2 * size_t(n) + 1) * 4, st), "s0");
            ck(cudaMemsetAsync(myList, 0, sizeof(CgPairList), st), "l0");
            launch();
            ck(cudaStreamSynchronize(st), "vs");
            const auto       se = dread(myStart, 2 * size_t(n) + 1);
            const auto       me = dread(myEnt, nPad * size_t(C));
            const CgPairList vl = dread(myList, 1).front();
            long long        b2 = 0;
            for (int i = 0; i < n; i++)
            {
                const int rc = rStartEnd[n + 1 + i] - rStartEnd[i];
                b2 += (se[i] != i * C || se[n + 1 + i] != i * C + rc) ? 1 : 0;
                for (int k = 0; k < rc; k++)
                {
                    b2 += me[size_t(typedIndex(i, k, C, n))] != rEntries[size_t(typedIndex(i, k, cap, n))] ? 1 : 0;
                }
            }
            b2 += se[n] != n * C ? 1 : 0;
            b2 += (vl.capacity != C || vl.nEntries != n * C || vl.nGroups != n || vl.rowStart != myStart
                   || vl.rowEnd != myStart + n + 1 || vl.entries != myEnt || vl.Ci != 1 || vl.rlist != rl.rlist)
                          ? 1
                          : 0;
            b2 += dread(myFail, 1).front() != 0 ? 1 : 0;
            std::printf("  check %-40s mismatches %lld\n", name, b2);
            return b2 == 0;
        };
        struct V
        {
            std::string           name;
            int                   capV;
            bool                  writes;
            std::function<void()> f;
            const void*           func  = nullptr; // for carveout variants
            int                   carve = -1;
        };
        using namespace variants;
        namespace op = gmx5x::opus_prune;
#define OPUS_V(NAME, C, M, G, O) \
    V { NAME, C, M == 0 || M == 1 || M == 5, [&] { launchVariant<C, M, G>(x, bx, cfg, O, tgt, myFail, vsink, st); } }
#define OPUS_N(NAME, C, G, P) \
    V { NAME, C, true, [&] { op::launchFastPruneT<C, G, P>(x, bx, cfg, oOrig, tgt, myFail, st); } }
#define OPUS_P(NAME, C, G, P) \
    V { NAME, C, false, [&] { op::launchFastPruneT<C, G, P, 1>(x, bx, cfg, oOrig, tgt, myFail, st, 0, 1, vsink); } }
        std::vector<V> vs = {
            { "fast = launchFastPrune (c192)", 192, true, cand },
            { "launchRollingPrune c144 part 0/1", 144, true,
              [&] { launchRollingPrune(x, bx, cfg, oOrig, tgt, 144, myFail, 0, 1, st); } },
            OPUS_N("v3 c144 G1 pipe2", 144, 1, 2),
            OPUS_N("v3 c144 G1 pipe1", 144, 1, 1),
            OPUS_N("v3 c144 G2 pipe2", 144, 2, 2),
            OPUS_N("v3 c144 G2 pipe1", 144, 2, 1),
            OPUS_N("v3 c192 G1 pipe1", 192, 1, 1),
            OPUS_N("v3 c128 G1 pipe1", 128, 1, 1),
            OPUS_P("v3 probe c144 G1 pipe2", 144, 1, 2),
            OPUS_P("v3 probe c144 G1 pipe1", 144, 1, 1),
            { "slot7 kernel c192 (9f000658)", 192, true,
              [&] { gmx5x::v2ref::launchFastPruneT<192, 128, 1, 1>(x, bx, cfg, oOrig, tgt, myFail, st); } },
            { "slot7 kernel c144 (9f000658)", 144, true,
              [&] { gmx5x::v2ref::launchFastPruneT<144, 128, 1, 1>(x, bx, cfg, oOrig, tgt, myFail, st); } },
            OPUS_V("slot6 loads only G2", 192, 3, 2, oOrig),
            { "lab skip centre c144", 144, true, [&] { gmx5x::lab::launchLab<144, 1>(x, bx, cfg, oOrig, tgt, myFail, st); } },
            { "lab skip atom0 c144", 144, true, [&] { gmx5x::lab::launchLab<144, 2>(x, bx, cfg, oOrig, tgt, myFail, st); } },
            { "lab skip centre c192", 192, true, [&] { gmx5x::lab::launchLab<192, 1>(x, bx, cfg, oOrig, tgt, myFail, st); } },
        };
#undef OPUS_V
#undef OPUS_N
#undef OPUS_P
        bool vok = true;
        for (auto& q : vs)
        {
            if (q.writes)
            {
                vok = vcheck(q.f, q.capV, q.name.c_str()) && vok;
            }
        }
        std::printf("timing us (graph, median of 3): warm | L2-cold (64 MB read flush, minus flush %.2f) | after an NB-like"
                    " read of its own inner list (minus that read)\n",
                    tFlushR);
        auto timeOne = [&](const std::string& name, const std::function<void()>& f, const CgPairList* own) {
            const double w  = graphUs(f, 100);
            const double c  = graphUs([&] { flushR(); f(); }, 50) - tFlushR;
            const double tn = graphUs([&] { nbOf(own); }, 100);
            const double e  = graphUs([&] { nbOf(own); f(); }, 100) - tn;
            std::printf("  %-40s %8.2f | %8.2f | %8.2f   (NB read %.2f)\n", name.c_str(), w, c, e, tn);
        };
        timeOne("splitInner (reference)", ref, d.inner());
        for (auto& q : vs)
        {
            if (q.func)
            {
                ck(cudaFuncSetAttribute(q.func, cudaFuncAttributePreferredSharedMemoryCarveout, q.carve), "carve");
            }
            q.f();
            timeOne(q.name, q.f, myList);
            if (q.func)
            {
                ck(cudaFuncSetAttribute(q.func, cudaFuncAttributePreferredSharedMemoryCarveout, -1), "carve0");
            }
        }
        // ---- rolling parts (cap 144): union of all parts == full prune; one part touches only its groups ----
        const int nG8 = (n + 7) / 8;
        auto      rollCheck = [&](int parts, int only) {
            ck(cudaMemsetAsync(myEnt, 0xff, nPad * cap * 4, st), "e0");
            ck(cudaMemsetAsync(myStart, 0xff, (2 * size_t(n) + 1) * 4, st), "s0");
            ck(cudaMemsetAsync(myList, 0, sizeof(CgPairList), st), "l0");
            for (int part = 0; part < parts; part++)
            {
                if (only < 0 || part == only) launchRollingPrune(x, bx, cfg, oOrig, tgt, 144, myFail, part, parts, st);
            }
            ck(cudaStreamSynchronize(st), "rs");
            const auto se = dread(myStart, 2 * size_t(n) + 1);
            const auto me = dread(myEnt, nPad * size_t(144));
            long long  bad = 0, touched = 0;
            for (int i = 0; i < n; i++)
            {
                const int  g  = i / 8;
                const bool in = only < 0 || g % parts == only;
                const int  rc = rStartEnd[n + 1 + i] - rStartEnd[i];
                if (in)
                {
                    bad += (se[i] != i * 144 || se[n + 1 + i] != i * 144 + rc) ? 1 : 0;
                    for (int k = 0; k < rc; k++)
                        bad += me[size_t(typedIndex(i, k, 144, n))] != rEntries[size_t(typedIndex(i, k, cap, n))] ? 1 : 0;
                }
                else
                {
                    touched += (se[i] != -1 || se[n + 1 + i] != -1) ? 1 : 0;
                    for (int k = 0; k < 144; k++) touched += me[size_t(typedIndex(i, k, 144, n))] != 0xffffffffU ? 1 : 0;
                }
            }
            bad += se[n] != n * 144 ? 1 : 0;
            bad += dread(myFail, 1).front() != 0 ? 1 : 0;
            std::printf("  rolling c144 parts %d %s: mismatches %lld, writes outside the part %lld\n", parts,
                        only < 0 ? "all parts in sequence" : ("only part " + std::to_string(only)).c_str(), bad, touched);
            return bad == 0 && touched == 0;
        };
        const bool r1 = rollCheck(4, -1), r2 = rollCheck(8, -1), r3 = rollCheck(4, 1), r4 = rollCheck(8, 7);
        const bool rok = r1 && r2 && r3 && r4;
        for (int parts : { 4, 8 })
        {
            std::printf("rolling c144 parts %d (%d stripe groups): per-part warm us:", parts, nG8);
            double sum = 0;
            for (int part = 0; part < parts; part++)
            {
                const double t = graphUs([&] { launchRollingPrune(x, bx, cfg, oOrig, tgt, 144, myFail, part, parts, st); }, 100);
                sum += t;
                std::printf(" %.2f", t);
            }
            const double all = graphUs(
                    [&] {
                        for (int part = 0; part < parts; part++)
                            launchRollingPrune(x, bx, cfg, oOrig, tgt, 144, myFail, part, parts, st);
                    },
                    50);
            std::printf(" | sum %.2f | all parts back-to-back %.2f\n", sum, all);
        }
        ck(cudaStreamSynchronize(st), "sync");
        if (dread(myFail, 1).front() != 0 || d.getError(st) != 0) throw std::runtime_error("failure during timing");
        std::printf("rolling %s\n", rok ? "PASS" : "FAIL");
        std::printf("variants %s\n", vok ? "PASS" : "FAIL");
        std::printf("FAST PRUNE %s\n", pass ? "PASS (bitwise identical inner list)" : "FAIL");
        return pass && vok && rok ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 3;
    }
}
