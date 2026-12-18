// [OPUS] Initial (NS-step) short prune validation + timing on the real B outer list (Astra's DeviceList, V10).
//  1. DeviceList::rebuild on B, displace coordinates (|d| <= 0.04 nm, types kept), reference splitInner<4>
//  2. annotate a copy of the outer list: bit 25+a = launchShortPrune's retention test for row atom a (exact float
//     expressions), bit 29 = type(j) == waterType (what the search will write)
//  3. launchInitialShortPrune on the annotated list must equal the host expectation (circular deltas of the
//     splitInner list, fail closed, start/end, descriptor, failure, pureWater) that launchShortPrune v2 matches;
//     launchShortPrune v2 on the annotated list must be unchanged (extra bits invisible)
//  4. timing in CUDA graphs: launchShortPrune v2 vs launchInitialShortPrune (warm, L2-cold, after an NB-like read)
// Build (VM): nvcc -arch=sm_89 -std=c++17 -O3 -DGMX5X_LIST_V10 -I src src/opus_initial_prune_bench.cu
//             src/astra_device_list.cu -o opus_build/prune/ibench
// Run: opus_build/prune/ibench build/list/B.cgl [alt]   (alt: outer 1.842, inner 1.266, prune 10)
#include "astra_device_list.cuh"
#include "astra_system.hpp"
#include "opus_fast_prune.cuh"
#include "opus_initial_prune.cuh"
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

// bits 25+a (inner retention, launchShortPrune's test) and 29 (jWater) on a copy of the outer entries
__global__ void annotateOuter(const float4* x, const double* box, CgListConfig cfg, const CgPairList* outer,
                              unsigned* annotated, unsigned waterType)
{
    const int        row  = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int        lane = threadIdx.x & 31;
    const CgPairList o    = *outer;
    if (row >= o.nGroups) return;
    const int                  n     = cfg.nAtoms;
    const opus_short::ShortBox bxs   = opus_short::shortBox(box);
    const float                limit = cfg.inner * cfg.inner;
    const int                  i0    = 4 * row;
    const int                  stop  = pairEnd(o, row);
    for (int p = o.rowStart[row] + lane; p < stop; p += 32)
    {
        const unsigned e       = o.entries[p];
        const float4   xj      = x[pairJ(e)];
        const bool     central = int(e) < 0;
        unsigned       bits    = 0;
        for (int a = 0; a < 4; a++)
        {
            const int i = i0 + a;
            if (i < n && ((e >> a) & 1U))
            {
                const float d2 = central ? opus_short::shortDirect2(x[i], xj) : opus_short::shortImage2(bxs, x[i], xj, false);
                bits |= d2 < limit ? 1U << a : 0U;
            }
        }
        annotated[p] = (e & ~(0x1fU << 25)) | (bits << 25) | (__float_as_uint(xj.w) == waterType ? 1U << 29 : 0U);
    }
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
            std::printf("  %-34s c%d pad %5d: entry mismatches %lld (zeroed fail-closed %lld), start/end mismatches %lld,"
                        " pureWater mismatches %lld, descriptor %s, failure %d expected %d -> %s\n",
                        name, C, pad, bad, nZeroed, badMeta, badPW, descOk ? "OK" : "WRONG", fail, failExp, ok ? "PASS" : "FAIL");
            allOk = allOk && ok;
        };
        // annotated copy of the outer list (what the search will write)
        const CgPairList ol     = dread(d.outer(), 1).front();
        const auto       oStart = dread(ol.rowStart, ol.nGroups + 1);
        const auto       oEnd   = dread(ol.rowEnd, ol.nGroups);
        const size_t     span   = size_t(oStart[ol.nGroups]);
        unsigned*        annEnt = dalloc<unsigned>(span);
        ck(cudaMemcpy(annEnt, ol.entries, span * 4, cudaMemcpyDeviceToDevice), "ann copy");
        annotateOuter<<<(ol.nGroups + 3) / 4, 128, 0, st>>>(x, bx, cfg, d.outer(), annEnt, W);
        ck(cudaStreamSynchronize(st), "ann");
        CgPairList annDesc = ol;
        annDesc.entries    = annEnt;
        CgPairList* annOuter = dalloc<CgPairList>(1);
        ck(cudaMemcpy(annOuter, &annDesc, sizeof(CgPairList), cudaMemcpyHostToDevice), "ann desc");
        {
            const auto ae = dread(annEnt, span);
            long long  innerBits = 0, live = 0, jw = 0;
            for (int r = 0; r < ol.nGroups; r++)
            {
                for (int q = oStart[r]; q < oEnd[r]; q++)
                {
                    innerBits += __builtin_popcount((ae[q] >> 25) & ae[q] & 0xfU);
                    jw += (ae[q] >> 29) & 1U;
                    live++;
                }
            }
            std::printf("annotated outer: %lld live entries, inner bits %lld (reference inner entries %lld), jWater bits "
                        "%.1f%%\n",
                        live, innerBits, nInner, 100.0 * jw / live);
            allOk = allOk && innerBits == nInner;
        }
        auto initialL = [&](int C, int pad) {
            launchInitialShortPrune(x, cfg, annOuter, sTgt, C, sFail, pad, h.waterType, sPW, st);
        };
        auto shortPlain = [&](int C, int pad) {
            launchShortPrune(x, bx, cfg, d.outer(), sTgt, C, sFail, pad, h.waterType, sPW, st);
        };
        auto shortAnn = [&](int C, int pad) {
            launchShortPrune(x, bx, cfg, annOuter, sTgt, C, sFail, pad, h.waterType, sPW, st);
        };
        runCheck("launchShortPrune v2 (plain outer)", 144, 16384, shortPlain);
        runCheck("launchShortPrune v2 (annotated outer)", 144, 16384, shortAnn);
        runCheck("launchShortPrune v2 (annotated outer)", 192, 300, shortAnn);
        runCheck("initial minBlocks 24 (lab)", 144, 16384, [&](int C, int pad) {
            opus_initial::launchInitialShortPruneT<144, 24>(x, cfg, annOuter, sTgt, sFail, pad, h.waterType, sPW, st);
        });
        for (int C : { 144, 192 })
        {
            for (int pad : { 16384, 2048, 300 })
            {
                runCheck("launchInitialShortPrune", C, pad, initialL);
            }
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
        const CgPairList* ref = d.inner();
        std::vector<T>   ts   = {
            { "splitInner (reference, V10 u32 c192)", [&] { d.prune(x, bx, st); },
              [&] { innerRead<<<rb, 128, 0, st>>>(ref, x, n, sink); } },
            { "launchShortPrune v2 c144", [&] { shortPlain(144, 16384); },
              [&] { innerReadShort<<<rb, 128, 0, st>>>(sList, x, n, sink); } },
            { "launchInitialShortPrune c144", [&] { initialL(144, 16384); },
              [&] { innerReadShort<<<rb, 128, 0, st>>>(sList, x, n, sink); } },
            { "launchInitialShortPrune c192", [&] { initialL(192, 16384); },
              [&] { innerReadShort<<<rb, 128, 0, st>>>(sList, x, n, sink); } },
            { "initial c144 minBlocks 24 (lab)",
              [&] {
                  opus_initial::launchInitialShortPruneT<144, 24>(x, cfg, annOuter, sTgt, sFail, 16384, h.waterType, sPW, st);
              },
              [&] { innerReadShort<<<rb, 128, 0, st>>>(sList, x, n, sink); } },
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
        std::printf("INITIAL SHORT PRUNE %s\n", allOk ? "PASS (all checks)" : "FAIL");
        return allOk ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
