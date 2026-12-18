// [OPUS] Short prune v3 LAB validation + timing on the real B outer list (Astra's DeviceList, V10).
//  1. DeviceList::rebuild on B, displace coordinates (|d| <= 0.04 nm, types kept), reference splitInner<4>
//  2. host analysis: batches where v2 takes its exact path (row-internal j, raw delta outside the fast range)
//  3. v2 (published launchShortPrune) and v3 variants must equal the host expectation (circular deltas of the
//     splitInner list, fail closed, start/end, descriptor, failure, pureWater) in T4 V1 or T4 V2 order
//  4. timing in CUDA graphs (warm, L2-cold, after an NB-like read)
// Build (VM): cd opus_build/stage && nvcc -arch=sm_89 -std=c++17 -O3 -DGMX5X_LIST_V10 -I . -I ../../src
//             opus_short_v3_bench.cu ../../src/astra_device_list.cu -o ../prune/v3bench
// Run: opus_build/prune/v3bench build/list/B.cgl [alt]   (alt: outer 1.842, inner 1.266, prune 10)
#include "astra_device_list.cuh"
#include "astra_system.hpp"
#include "opus_fast_prune.cuh"
#include "opus_short_v3_lab.cuh"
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
        auto               runCheck = [&](const char* name, int C, int pad, int V,
                                    const std::function<void(int, int)>& launcher) {
            auto outIdx = [&](int i, int k) -> size_t {
                return V == 1 ? size_t(typedIndex(i, k, C, n))
                              : size_t(i / 8) * 8 * C + size_t(k / 8) * 64 + size_t(i % 8) * 8 + size_t(k % 8);
            };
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
                    bad += sh[outIdx(i, k)] != short(valid ? dd : 0) ? 1 : 0;
                }
            }
            badMeta += se[n] != n * C ? 1 : 0;
            for (int g = 0; g < nG8; g++) badPW += pw[g] != pwRef[g] ? 1 : 0;
            const bool descOk = sl.nGroups == n && sl.nEntries == n * C && sl.Ci == 1 && sl.rlist == cfg.inner
                                && sl.capacity == C && sl.rowStart == sStart && sl.entries == sEnt
                                && sl.rowEnd == sStart + n + 1;
            const bool ok = bad == 0 && badMeta == 0 && badPW == 0 && descOk && fail == failExp;
            std::printf("  %-30s V%d c%d pad %5d: entry mismatches %lld (zeroed fail-closed %lld), start/end mismatches %lld,"
                        " pureWater mismatches %lld, descriptor %s, failure %d expected %d -> %s\n",
                        name, V, C, pad, bad, nZeroed, badMeta, badPW, descOk ? "OK" : "WRONG", fail, failExp, ok ? "PASS" : "FAIL");
            allOk = allOk && ok;
        };
        // host analysis of the outer list against the reference inner list (same order)
        const CgPairList ol     = dread(d.outer(), 1).front();
        const auto       oStart = dread(ol.rowStart, ol.nGroups + 1);
        const auto       oEnd   = dread(ol.rowEnd, ol.nGroups);
        const auto       oEnt   = dread(ol.entries, size_t(oStart[ol.nGroups]));
        {
            const int fastPad = std::min(16384, n / 2 - 4);
            long long nb = 0, nbInternal = 0, nbRange = 0, nbRangeWrapOK = 0, nbAllC = 0, nbNoneC = 0, live = 0;
            long long rowsBadNoWrap = 0, rowsBadWrap = 0, maxAbsOuterRaw = 0, maxAbsOuterWrapped = 0;
            for (int r = 0; r < ol.nGroups; r++)
            {
                const int i0 = 4 * r;
                int       ptr[4] = { 0, 0, 0, 0 };
                bool      rowBadNoWrap = false, rowBadWrap = false;
                for (int q0 = oStart[r]; q0 < oEnd[r]; q0 += 32)
                {
                    bool internal = false, range = false, rangeW = false, allC = true, noneC = true;
                    for (int q = q0; q < std::min(q0 + 32, oEnd[r]); q++)
                    {
                        const unsigned e = oEnt[q];
                        const int      j = int((e >> 8) & 0x1ffffU);
                        live++;
                        allC  = allC && int(e) < 0;
                        noneC = noneC && int(e) >= 0;
                        bool any = false;
                        for (int a = 0; a < 4; a++)
                        {
                            const int i = i0 + a;
                            if (i < n && ptr[a] < rc[i]
                                && int(rEntries[size_t(typedIndex(i, ptr[a], rcap, n))] & 0x1ffffU) == j)
                            {
                                ptr[a]++;
                                any = true;
                            }
                        }
                        const int raw  = j - i0;
                        const int rawW = wrapD(j, i0);
                        maxAbsOuterRaw     = std::max<long long>(maxAbsOuterRaw, std::abs(raw));
                        maxAbsOuterWrapped = std::max<long long>(maxAbsOuterWrapped, std::abs(rawW));
                        const bool out  = raw < 3 - fastPad || raw > fastPad;
                        const bool outW = rawW < 3 - fastPad || rawW > fastPad;
                        internal        = internal || (any && raw >= 0 && raw <= 3);
                        range           = range || (any && out);
                        rangeW          = rangeW || (any && outW);
                        rowBadNoWrap    = rowBadNoWrap || out;
                        rowBadWrap      = rowBadWrap || outW;
                    }
                    nb++;
                    nbInternal += internal ? 1 : 0;
                    nbRange += range ? 1 : 0;
                    nbRangeWrapOK += (range && !rangeW) ? 1 : 0;
                    nbAllC += allC ? 1 : 0;
                    nbNoneC += noneC ? 1 : 0;
                }
                rowsBadNoWrap += rowBadNoWrap ? 1 : 0;
                rowsBadWrap += rowBadWrap ? 1 : 0;
            }
            std::printf("outer: %d rows, %lld live entries, %lld batches (all-central %.1f%%, none-central %.1f%%);"
                        " v2 exact-path batches: row-internal %.1f%%, raw out of fast range %.1f%% (of which a"
                        " circular wrap fixes %.1f%%); rows with any |raw| > fast range: %lld without wrap, %lld with"
                        " wrap; max |raw| %lld, max |wrapped| %lld (fastPad %d)\n",
                        ol.nGroups, live, nb, 100.0 * nbAllC / nb, 100.0 * nbNoneC / nb, 100.0 * nbInternal / nb,
                        100.0 * nbRange / nb, nbRange ? 100.0 * nbRangeWrapOK / nbRange : 0.0, rowsBadNoWrap,
                        rowsBadWrap, maxAbsOuterRaw, maxAbsOuterWrapped, fastPad);
        }
        auto shortV2 = [&](int C, int pad) {
            launchShortPrune(x, bx, cfg, d.outer(), sTgt, C, sFail, pad, h.waterType, sPW, st);
        };
        using LFn = void (*)(const float4*, const double*, CgListConfig, const CgPairList*, CgListTarget, int*, int,
                             int, unsigned char*, cudaStream_t);
        auto v3 = [&](LFn f144, LFn f192) {
            return [=, &cfg, &d, &h](int C, int pad) {
                (C == 192 ? f192 : f144)(x, bx, cfg, d.outer(), sTgt, sFail, pad, h.waterType, sPW, st);
            };
        };
        namespace s3 = opus_short_v3;
        auto u2w1v1 = v3(s3::launchV3<144, 2, 1, 1>, s3::launchV3<192, 2, 1, 1>);
        auto u2w1v2 = v3(s3::launchV3<144, 2, 1, 2>, s3::launchV3<192, 2, 1, 2>);
        auto u1w1v1 = v3(s3::launchV3<144, 1, 1, 1>, s3::launchV3<192, 1, 1, 1>);
        auto u2w0v1 = v3(s3::launchV3<144, 2, 0, 1>, s3::launchV3<192, 2, 0, 1>);
        auto u2w1v1m12 = v3(s3::launchV3<144, 2, 1, 1, 12>, s3::launchV3<192, 2, 1, 1, 12>);
        auto u1w1v1m12 = v3(s3::launchV3<144, 1, 1, 1, 12>, s3::launchV3<192, 1, 1, 1, 12>);
        runCheck("launchShortPrune v2 (5417ade1)", 144, 16384, 1, shortV2);
        for (int C : { 144, 192 })
        {
            for (int pad : { 16384, 2048, 300 })
            {
                runCheck("v3 unroll2 wrap", C, pad, 1, u2w1v1);
                runCheck("v3 unroll2 wrap", C, pad, 2, u2w1v2);
            }
        }
        for (int pad : { 16384, 300 })
        {
            runCheck("v3 unroll1 wrap", 144, pad, 1, u1w1v1);
            runCheck("v3 unroll2 nowrap", 144, pad, 1, u2w0v1);
            runCheck("v3 unroll2 wrap minBlocks12", 144, pad, 1, u2w1v1m12);
            runCheck("v3 unroll1 wrap minBlocks12", 144, pad, 1, u1w1v1m12);
        }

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
        auto             rdS  = [&] { innerReadShort<<<rb, 128, 0, st>>>(sList, x, n, sink); };
        std::vector<T>   ts   = {
            { "launchShortPrune v2 c144 (5417ade1)", [&] { shortV2(144, 16384); }, rdS },
            { "v3 c144 unroll2 wrap V1", [&] { u2w1v1(144, 16384); }, rdS },
            { "v3 c144 unroll2 wrap V2", [&] { u2w1v2(144, 16384); }, rdS },
            { "v3 c144 unroll1 wrap V1", [&] { u1w1v1(144, 16384); }, rdS },
            { "v3 c144 unroll2 nowrap V1", [&] { u2w0v1(144, 16384); }, rdS },
            { "v3 c144 unroll2 wrap V1 minBlocks12", [&] { u2w1v1m12(144, 16384); }, rdS },
            { "v3 c144 unroll1 wrap V1 minBlocks12", [&] { u1w1v1m12(144, 16384); }, rdS },
            { "v3 c192 unroll2 wrap V1", [&] { u2w1v1(192, 16384); }, rdS },
            { "launchShortPrune v2 c144 (again)", [&] { shortV2(144, 16384); }, rdS },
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
        std::printf("SHORT V3 LAB %s\n", allOk ? "PASS (all checks)" : "FAIL");
        return allOk ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
