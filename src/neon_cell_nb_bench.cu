// Standalone parity & CUDA-graph microbenchmark for src/neon_cell_nb.cuh.
// Verifies all 3 variants (Warp16x2Half, Warp8x4Half, Warp16x2Full), all VirModes
// (None, Trace1, Full6), and Ener against exact FP64-accumulated CPU reference with
// GROMACS c_pbcShiftBackward FP32 displacement on:
//   1. Synthetic 600-atom periodic system with PBC crossings, dense cell (>32 atoms),
//      mixed water + multi-bead excluded molecules + 1 oversized (>32-bead) CSR molecule.
//   2. Real .cgl fixtures (build/list/B.cgl, build/list/A.cgl) passed on argv, plus
//      displaced-atom multi-step no-rebuild safety check (0 missed pairs).
//   3. CUDA-graph benchmark: rebuild, plain/Trace1/Full6+Ener NB, and amortized us/step
//      across 16^3 (prune=5), 17^3 (prune=4), 18^3 (prune=1) on B and 5x5x9 / 6x6x9 on A.
//
// Build on RTX 4070 Ti SUPER (sm_89):
//   nvcc -std=c++17 -O3 -arch=sm_89 --ptxas-options=-v -Xcompiler -Wall,-Wextra,-Werror -Isrc src/neon_cell_nb_bench.cu -o neon_cell_nb_bench
//
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#include "neon_cell_nb.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace gmx5x;
using namespace gmx5x::cell_nb;

#define CUDA_CHECK(call)                                                                           \
    do                                                                                             \
    {                                                                                              \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess)                                                                  \
        {                                                                                          \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(err__));                                               \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#if CUDART_VERSION >= 12000
#    define GMX5X_GRAPH_INST(exec, graph) cudaGraphInstantiate((exec), (graph), 0)
#else
#    define GMX5X_GRAPH_INST(exec, graph) cudaGraphInstantiate((exec), (graph), nullptr, nullptr, 0)
#endif

static int g_fail = 0;

struct CpuRef
{
    std::vector<double> fx, fy, fz;
    double              vir[6] = { 0 };
    double              epot   = 0.0;
};

static inline void nbnxmDispHost(float ax, float ay, float az, float bx, float by, float bz,
                                 const float box[3], const float inv[3],
                                 float& dx, float& dy, float& dz)
{
    const float qx = std::rintf((ax - bx) * inv[0]);
    const float qy = std::rintf((ay - by) * inv[1]);
    const float qz = std::rintf((az - bz) * inv[2]);
    const float o  = (qz != 0.0f) ? qz : ((qy != 0.0f) ? qy : qx);
    const float tx = qx * box[0], ty = qy * box[1], tz = qz * box[2];
    if (o >= 0.0f) { dx = (ax - tx) - bx; dy = (ay - ty) - by; dz = (az - tz) - bz; }
    else           { dx = ax - (bx + tx); dy = ay - (by + ty); dz = az - (bz + tz); }
}

static bool hostExcluded(const HostSystem& h, int i, int j)
{
    auto beg = h.exclAtoms.begin() + h.exclStart[static_cast<size_t>(i)];
    auto end = h.exclAtoms.begin() + h.exclStart[static_cast<size_t>(i + 1)];
    return std::binary_search(beg, end, j);
}

// Exact O(N) CPU cell-list reference (or O(N^2) brute force when brute == true) in FP64.
static CpuRef computeCpuRef(const HostSystem& h, const std::vector<float>& px,
                            const std::vector<float>& py, const std::vector<float>& pz,
                            bool brute)
{
    const int   n      = h.size();
    const float box[3] = { static_cast<float>(h.box[0]), static_cast<float>(h.box[1]), static_cast<float>(h.box[2]) };
    const float inv[3] = { 1.0f / box[0], 1.0f / box[1], 1.0f / box[2] };
    const float rc     = h.rvdw;
    const float rc2    = rc * rc;
    CpuRef      ref;
    ref.fx.assign(static_cast<size_t>(n), 0.0);
    ref.fy.assign(static_cast<size_t>(n), 0.0);
    ref.fz.assign(static_cast<size_t>(n), 0.0);

    auto accumPair = [&](int i, int j) {
        if (j <= i) return;
        if (hostExcluded(h, i, j)) return;
        float dx, dy, dz;
        nbnxmDispHost(px[i], py[i], pz[i], px[j], py[j], pz[j], box, inv, dx, dy, dz);
        const float rr = dx * dx + dy * dy + dz * dz;
        if (rr < rc2)
        {
            const auto&  p   = h.lj[static_cast<size_t>(h.x[i].type * h.nTypes + h.x[j].type)];
            const double r2  = 1.0 / (static_cast<double>(dx) * dx + static_cast<double>(dy) * dy + static_cast<double>(dz) * dz);
            const double r6  = r2 * r2 * r2;
            const double fac = (static_cast<double>(p.c12x12) * r6 - static_cast<double>(p.c6x6)) * r6 * r2;
            const double fx  = dx * fac, fy = dy * fac, fz = dz * fac;
            ref.fx[i] += fx; ref.fy[i] += fy; ref.fz[i] += fz;
            ref.fx[j] -= fx; ref.fy[j] -= fy; ref.fz[j] -= fz;
            ref.vir[0] -= 0.5 * dx * fx;
            ref.vir[1] -= 0.5 * dy * fy;
            ref.vir[2] -= 0.5 * dz * fz;
            ref.vir[3] -= 0.5 * dx * fy;
            ref.vir[4] -= 0.5 * dx * fz;
            ref.vir[5] -= 0.5 * dy * fz;
            ref.epot += static_cast<double>(p.c12x12) * (r6 * r6 + static_cast<double>(h.repShift)) / 12.0
                        - static_cast<double>(p.c6x6) * (r6 + static_cast<double>(h.dispShift)) / 6.0;
        }
    };

    if (brute)
    {
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) accumPair(i, j);
        return ref;
    }
    const int gx = std::max(3, static_cast<int>(box[0] / (rc + 0.05f)));
    const int gy = std::max(3, static_cast<int>(box[1] / (rc + 0.05f)));
    const int gz = std::max(3, static_cast<int>(box[2] / (rc + 0.05f)));
    std::vector<std::vector<int>> cells(static_cast<size_t>(gx * gy * gz));
    for (int i = 0; i < n; ++i)
    {
        auto wrapIdx = [](float x, float b, int g) {
            float w = x - std::floor(x / b) * b;
            int   k = static_cast<int>(w / b * g);
            return std::min(g - 1, std::max(0, k));
        };
        const int c = (wrapIdx(px[i], box[0], gx) * gy + wrapIdx(py[i], box[1], gy)) * gz + wrapIdx(pz[i], box[2], gz);
        cells[static_cast<size_t>(c)].push_back(i);
    }
    for (int ix = 0; ix < gx; ++ix)
        for (int iy = 0; iy < gy; ++iy)
            for (int iz = 0; iz < gz; ++iz)
            {
                const auto& ci = cells[static_cast<size_t>((ix * gy + iy) * gz + iz)];
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dz = -1; dz <= 1; ++dz)
                        {
                            const int jx = (ix + dx + gx) % gx;
                            const int jy = (iy + dy + gy) % gy;
                            const int jz = (iz + dz + gz) % gz;
                            const auto& cj = cells[static_cast<size_t>((jx * gy + jy) * gz + jz)];
                            for (int i : ci)
                                for (int j : cj) accumPair(i, j);
                        }
            }
    return ref;
}

static HostSystem makeSyntheticSystem()
{
    HostSystem h;
    h.nTypes    = 4;
    h.waterType = 3;
    h.qAllZero  = true;
    h.rvdw      = 1.1f;
    const float r6 = 1.0f / (1.1f * 1.1f * 1.1f * 1.1f * 1.1f * 1.1f);
    h.dispShift = -r6;
    h.repShift  = -r6 * r6;
    h.box       = { 6.0, 6.0, 6.0 };
    h.lj.resize(16);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            h.lj[static_cast<size_t>(i * 4 + j)] = { 6.0f * (0.15f + 0.02f * (i + j)),
                                                     12.0f * (0.0012f + 0.0002f * (i + j)) };

    const int n = 600;
    h.x.resize(n);
    h.v.resize(n);
    h.tcGroup.assign(n, 0);
    h.mass.assign(n, 72.0f);
    uint64_t rng = 0x123456789ABCDEFULL;
    auto nxt = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<float>((rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < n; ++i)
    {
        float x, y, z;
        if (i < 40)
        {
            // Force a dense cell (>32 atoms) on a non-overlapping mini-lattice (spacing 0.42 nm)
            x = 0.2f + (i % 4) * 0.35f;
            y = 0.2f + ((i / 4) % 4) * 0.35f;
            z = 0.2f + (i / 16) * 0.45f;
        }
        else
        {
            // Place on coarse jittered lattice to avoid unphysical r -> 0 explosions, incl. out-of-box shifts
            int k = i - 40;
            x = ((k % 8) + 0.15f + 0.65f * nxt()) * 0.75f + ((k % 17 == 0) ? 6.0f : 0.0f);
            y = (((k / 8) % 9) + 0.15f + 0.65f * nxt()) * 0.66f - ((k % 19 == 0) ? 6.0f : 0.0f);
            z = ((k / 72) + 0.15f + 0.65f * nxt()) * 0.75f;
        }
        int typ = (i < 40) ? (i % 3) : ((i < 120) ? (i % 3) : 3);
        h.x[i]  = { x, y, z, typ };
        h.v[i]  = { 0.1f * (nxt() - 0.5f), 0.1f * (nxt() - 0.5f), 0.1f * (nxt() - 0.5f), 1.0f / 72.0f };
    }
    // Exclusions: 1 oversized 40-bead chain (0..39 -> tests CSR fallback!) + 8 small 10-bead chains (40..119)
    std::vector<std::vector<int>> adj(n);
    for (int i = 0; i < 39; ++i) { adj[i].push_back(i + 1); adj[i + 1].push_back(i); }
    for (int i = 0; i < 38; ++i) { adj[i].push_back(i + 2); adj[i + 2].push_back(i); }
    for (int m = 0; m < 8; ++m)
        for (int a = 0; a < 9; ++a)
        {
            int u = 40 + m * 10 + a, v = u + 1;
            adj[u].push_back(v); adj[v].push_back(u);
        }
    h.exclStart.push_back(0);
    for (int i = 0; i < n; ++i)
    {
        std::sort(adj[i].begin(), adj[i].end());
        adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
        for (int v : adj[i]) h.exclAtoms.push_back(v);
        h.exclStart.push_back(static_cast<int>(h.exclAtoms.size()));
    }
    return h;
}

static uint32_t fbits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static float    ubits(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }

template<NbVariant Var>
static void runVariantParity(const char* label, const HostSystem& h, const CgStep& s, const CellGrid& g,
                             const CpuRef& ref, bool checkTrace, bool isFull)
{
    const int n = h.size();
    // 1) Full6 + Ener
    if (!isFull) CUDA_CHECK(cudaMemset(s.slots.f, 0, n * sizeof(float4)));
    else         CUDA_CHECK(cudaMemset(s.slots.f, 0x5A, n * sizeof(float4))); // verify overwrite!
    CUDA_CHECK(cudaMemset(s.forceVir6, 0, 6 * sizeof(double)));
    CUDA_CHECK(cudaMemset(s.potTerms6, 0, 6 * sizeof(double)));
    CUDA_CHECK(cudaMemset(s.failure, 0, sizeof(int)));
    launchForceT<Var, VirMode::Full6, true>(s, g, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float4> hF(n), hX(n), hV(n);
    std::vector<int>    hOrig(n), hSlot(n);
    double              hVir[6] = { 0 }, hPot[6] = { 0 };
    int                 hFail = 0;
    CUDA_CHECK(cudaMemcpy(hF.data(), s.slots.f, n * sizeof(float4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hX.data(), s.slots.x, n * sizeof(float4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hV.data(), s.slots.v, n * sizeof(float4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hOrig.data(), s.slots.origOfSlot, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hSlot.data(), s.slots.slotOfOrig, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hVir, s.forceVir6, 6 * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hPot, s.potTerms6, 6 * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hFail, s.failure, sizeof(int), cudaMemcpyDeviceToHost));

    double maxDf = 0.0, sumDf2 = 0.0, sumF2 = 0.0;
    int    bijectBad = 0, metaBad = 0;
    for (int sl = 0; sl < n; ++sl)
    {
        const int orig = hOrig[sl];
        if (orig < 0 || orig >= n || hSlot[orig] != sl) { ++bijectBad; continue; }
        if (fbits(hX[sl].w) != static_cast<uint32_t>(h.x[orig].type)
            || fbits(hV[sl].x) != fbits(h.v[orig].x) || fbits(hV[sl].y) != fbits(h.v[orig].y)
            || fbits(hV[sl].z) != fbits(h.v[orig].z) || fbits(hV[sl].w) != fbits(h.v[orig].invMass))
        {
            ++metaBad;
        }
        const double dfx = hF[sl].x - ref.fx[orig];
        const double dfy = hF[sl].y - ref.fy[orig];
        const double dfz = hF[sl].z - ref.fz[orig];
        const double df  = std::sqrt(dfx * dfx + dfy * dfy + dfz * dfz);
        if (df > maxDf) maxDf = df;
        sumDf2 += dfx * dfx + dfy * dfy + dfz * dfz;
        sumF2 += ref.fx[orig] * ref.fx[orig] + ref.fy[orig] * ref.fy[orig] + ref.fz[orig] * ref.fz[orig];
    }
    const double relF   = std::sqrt(sumDf2 / std::max(sumF2, 1.0));
    double       vD2 = 0.0, vR2 = 0.0;
    for (int k = 0; k < 6; ++k)
    {
        const double w = (k < 3) ? 1.0 : 2.0;
        vD2 += w * (hVir[k] - ref.vir[k]) * (hVir[k] - ref.vir[k]);
        vR2 += w * ref.vir[k] * ref.vir[k];
    }
    const double relVir = std::sqrt(vD2 / std::max(vR2, 1.0));
    const double relE   = std::fabs(hPot[0] - ref.epot) / std::max(std::fabs(ref.epot), 1.0);

    double relTr = 0.0;
    if (checkTrace)
    {
        if (!isFull) CUDA_CHECK(cudaMemset(s.slots.f, 0, n * sizeof(float4)));
        CUDA_CHECK(cudaMemset(s.forceVir6, 0, 6 * sizeof(double)));
        launchForceT<Var, VirMode::Trace1, false>(s, g, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        double tv[6] = { 0 };
        CUDA_CHECK(cudaMemcpy(tv, s.forceVir6, 6 * sizeof(double), cudaMemcpyDeviceToHost));
        const double refTr = ref.vir[0] + ref.vir[1] + ref.vir[2];
        relTr = std::fabs((tv[0] + tv[1] + tv[2]) - refTr) / std::max(std::fabs(refTr), 1.0);
    }

    const bool ok = (hFail == 0 && bijectBad == 0 && metaBad == 0 && relF < 2e-5 && relVir < 2e-5
                     && relE < 2e-5 && relTr < 2e-5);
    if (!ok) ++g_fail;
    std::printf("  %-14s: %s fail=%d bij=%d meta=%d maxDF=%.2e relF=%.2e relVir=%.2e relTr=%.2e relE=%.2e\n",
                label, ok ? "PASS" : "FAIL", hFail, bijectBad, metaBad, maxDf, relF, relVir, relTr, relE);
}

template<NbVariant Var>
static void benchGridVariant(const char* vName, const CgStep& s, const CellGrid& g,
                             int epochLen, int pruneStride, bool isoB, cudaStream_t stream,
                             cudaEvent_t t0, cudaEvent_t t1)
{
    auto timeOp = [&](auto fn, int nIter) -> double {
        cudaGraph_t     gr = nullptr;
        cudaGraphExec_t ex = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
        CUDA_CHECK(GMX5X_GRAPH_INST(&ex, gr));
        for (int w = 0; w < 20; ++w) CUDA_CHECK(cudaGraphLaunch(ex, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(t0, stream));
        for (int i = 0; i < nIter; ++i) CUDA_CHECK(cudaGraphLaunch(ex, stream));
        CUDA_CHECK(cudaEventRecord(t1, stream));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaGraphExecDestroy(ex));
        CUDA_CHECK(cudaGraphDestroy(gr));
        return (ms * 1000.0) / nIter;
    };
    const int    nRep   = (s.nAtoms >= 32768) ? 200 : 500;
    CUDA_CHECK(cudaMemsetAsync(s.slots.f, 0, static_cast<size_t>(s.nAtoms) * sizeof(float4), stream));
    CUDA_CHECK(cudaMemsetAsync(s.forceVir6, 0, 6 * sizeof(double), stream));
    CUDA_CHECK(cudaMemsetAsync(s.potTerms6, 0, 6 * sizeof(double), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double usReb  = timeOp([&]() { launchRebuild(s, g, stream); }, nRep);
    const double usPln  = timeOp([&]() { launchForceT<Var, VirMode::None, false>(s, g, stream); }, nRep);
    const double usVir  = isoB ? timeOp([&]() { launchForceT<Var, VirMode::Trace1, false>(s, g, stream); }, nRep)
                               : timeOp([&]() { launchForceT<Var, VirMode::Full6, false>(s, g, stream); }, nRep);
    // 1 real epoch graph (rebuild every pruneStride; virial every 5 on B, every 10 on A; zeroF only for half)
    const double usEp = timeOp([&]() {
        for (int off = 0; off < epochLen; ++off)
        {
            if ((off % pruneStride) == 0) launchRebuild(s, g, stream);
            if constexpr (Var != NbVariant::Warp16x2Full && Var != NbVariant::Warp8x4Full
                          && Var != NbVariant::Warp16x2FullAabb && Var != NbVariant::Warp8x4FullAabb)
                CUDA_CHECK(cudaMemsetAsync(s.slots.f, 0, static_cast<size_t>(s.nAtoms) * sizeof(float4), stream));
            const bool doVir = isoB ? ((off % 5) == 0) : ((off % 10) == 0);
            if (doVir && isoB) launchForceT<Var, VirMode::Trace1, false>(s, g, stream);
            else if (doVir)    launchForceT<Var, VirMode::Full6, false>(s, g, stream);
            else               launchForceT<Var, VirMode::None, false>(s, g, stream);
        }
    }, (s.nAtoms >= 32768) ? 50 : 100);
    const double virFrac  = isoB ? 0.20 : 0.10;
    const double usNbAm   = (1.0 - virFrac) * usPln + virFrac * usVir;
    const double usTotAm  = usNbAm + usReb / static_cast<double>(pruneStride);
    std::printf("  %-14s: reb=%6.2f us | pln=%6.2f | vir=%6.2f | nb_avg=%6.2f | reb/p+nb=%6.2f us/step | graph_ep=%6.2f us/step\n",
                vName, usReb, usPln, usVir, usNbAm, usTotAm, usEp / epochLen);
}

static void testSystem(const char* name, const HostSystem& h, int gx, int gy, int gz,
                       float minSide, int epochLen, int pruneStride, bool isoB, bool brute, bool doBench)
{
    const int n = h.size();
    std::printf("\n=== %s (N=%d, nTypes=%d, W=%d, box=%.3fx%.3fx%.3f, grid=%dx%dx%d) ===\n",
                name, n, h.nTypes, h.waterType, h.box[0], h.box[1], h.box[2], gx, gy, gz);

    CgSlots slots{};
    CUDA_CHECK(cudaMalloc(&slots.x, n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&slots.v, n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&slots.f, n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&slots.origOfSlot, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&slots.slotOfOrig, n * sizeof(int)));

    std::vector<float4> hx(n), hv(n);
    std::vector<int>    id(n);
    std::vector<float>  px(n), py(n), pz(n);
    for (int i = 0; i < n; ++i)
    {
        hx[i] = make_float4(h.x[i].x, h.x[i].y, h.x[i].z, ubits(static_cast<uint32_t>(h.x[i].type)));
        hv[i] = make_float4(h.v[i].x, h.v[i].y, h.v[i].z, h.v[i].invMass);
        id[i] = i;
        px[i] = h.x[i].x; py[i] = h.x[i].y; pz[i] = h.x[i].z;
    }
    double *dBox, *dVir, *dPot;
    float2* dLj;
    int *dExS, *dExA, *dFail;
    CUDA_CHECK(cudaMalloc(&dBox, 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dVir, 6 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dPot, 6 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dLj, h.lj.size() * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&dExS, h.exclStart.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dExA, std::max<size_t>(1, h.exclAtoms.size()) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dFail, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dBox, h.box.data(), 3 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dLj, h.lj.data(), h.lj.size() * sizeof(float2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dExS, h.exclStart.data(), h.exclStart.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (!h.exclAtoms.empty())
        CUDA_CHECK(cudaMemcpy(dExA, h.exclAtoms.data(), h.exclAtoms.size() * sizeof(int), cudaMemcpyHostToDevice));

    CgStep s{};
    s.nAtoms    = n;
    s.nTypes    = h.nTypes;
    s.waterType = h.waterType;
    s.slots     = slots;
    s.box       = dBox;
    s.lj        = dLj;
    s.forceVir6 = dVir;
    s.potTerms6 = dPot;
    s.failure   = dFail;
    s.cutoff2   = h.rvdw * h.rvdw;
    s.dispShift = h.dispShift;
    s.repShift  = h.repShift;

    CellGrid g{};
    CUDA_CHECK(g.allocate(h, gx, gy, gz, minSide, CgExclusions{ dExS, dExA }));
    CUDA_CHECK(cudaMemcpy(slots.x, hx.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slots.v, hv.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slots.origOfSlot, id.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slots.slotOfOrig, id.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dFail, 0, sizeof(int)));

    launchRebuild(s, g, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const CpuRef ref0 = computeCpuRef(h, px, py, pz, brute);
    std::printf("  [step 0 after rebuild, ref epot=%.2f, virTr=%.2f]\n",
                ref0.epot, ref0.vir[0] + ref0.vir[1] + ref0.vir[2]);
    runVariantParity<NbVariant::Warp16x2Half>("Warp16x2Half", h, s, g, ref0, true, false);
    runVariantParity<NbVariant::Warp8x4Half>("Warp8x4Half", h, s, g, ref0, true, false);
    runVariantParity<NbVariant::Warp16x2Full>("Warp16x2Full", h, s, g, ref0, true, true);
    runVariantParity<NbVariant::Warp8x4Full>("Warp8x4Full", h, s, g, ref0, true, true);
    runVariantParity<NbVariant::Warp16x2HalfAabb>("W16x2HalfAabb", h, s, g, ref0, true, false);
    runVariantParity<NbVariant::Warp8x4HalfAabb>("W8x4HalfAabb", h, s, g, ref0, true, false);
    runVariantParity<NbVariant::Warp16x2FullAabb>("W16x2FullAabb", h, s, g, ref0, true, true);
    runVariantParity<NbVariant::Warp8x4FullAabb>("W8x4FullAabb", h, s, g, ref0, true, true);

    if (brute)
    {
        CUDA_CHECK(cudaMemset(s.forceVir6, 0, 6 * sizeof(double)));
        CUDA_CHECK(cudaMemset(s.potTerms6, 0, 6 * sizeof(double)));
        launchForceT<NbVariant::Warp16x2Full, VirMode::None, true>(s, g, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        double tv[6] = { 0 }, tp[6] = { 0 };
        CUDA_CHECK(cudaMemcpy(tv, s.forceVir6, 6 * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tp, s.potTerms6, 6 * sizeof(double), cudaMemcpyDeviceToHost));
        const double relENone = std::fabs(tp[0] - ref0.epot) / std::max(std::fabs(ref0.epot), 1.0);
        const bool   okNone   = (tv[0] == 0.0 && tv[1] == 0.0 && relENone < 2e-5);
        if (!okNone) ++g_fail;
        std::printf("  %-14s: %s vir0=%.2e relE=%.2e\n", "None+Ener", okNone ? "PASS" : "FAIL", tv[0], relENone);

        CUDA_CHECK(cudaMemset(s.forceVir6, 0, 6 * sizeof(double)));
        CUDA_CHECK(cudaMemset(s.potTerms6, 0, 6 * sizeof(double)));
        launchForceT<NbVariant::Warp16x2Half, VirMode::Trace1, true>(s, g, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(tv, s.forceVir6, 6 * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tp, s.potTerms6, 6 * sizeof(double), cudaMemcpyDeviceToHost));
        const double refTr  = ref0.vir[0] + ref0.vir[1] + ref0.vir[2];
        const double relTrE = std::fabs(tv[0] - refTr) / std::max(std::fabs(refTr), 1.0);
        const double relEE  = std::fabs(tp[0] - ref0.epot) / std::max(std::fabs(ref0.epot), 1.0);
        const bool   okTrE  = (relTrE < 2e-5 && relEE < 2e-5);
        if (!okTrE) ++g_fail;
        std::printf("  %-14s: %s relTr=%.2e relE=%.2e\n", "Trace1+Ener", okTrE ? "PASS" : "FAIL", relTrE, relEE);
    }

    // Displaced-atom check (no rebuild! halfRange = 0.25 * (actualMinSide - rvdw) -> max closure 0.5*buf < buf)
    {
        const float actualMinSide = std::min({ static_cast<float>(h.box[0]) / gx,
                                               static_cast<float>(h.box[1]) / gy,
                                               static_cast<float>(h.box[2]) / gz });
        const float halfRange = std::max(0.0005f, 0.25f * (actualMinSide - h.rvdw));
        std::vector<float4> curX(n);
        std::vector<int>    curOrig(n);
        CUDA_CHECK(cudaMemcpy(curX.data(), slots.x, n * sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(curOrig.data(), slots.origOfSlot, n * sizeof(int), cudaMemcpyDeviceToHost));
        uint64_t rng = 0xCAFEBABE12345678ULL;
        auto dr = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return (static_cast<float>((rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f) - 0.5f)
                   * (2.0f * halfRange);
        };
        std::vector<float> px2(n), py2(n), pz2(n);
        for (int sl = 0; sl < n; ++sl)
        {
            curX[sl].x += dr(); curX[sl].y += dr(); curX[sl].z += dr();
            const int o = curOrig[sl];
            px2[o] = curX[sl].x; py2[o] = curX[sl].y; pz2[o] = curX[sl].z;
        }
        CUDA_CHECK(cudaMemcpy(slots.x, curX.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
        const CpuRef ref2 = computeCpuRef(h, px2, py2, pz2, brute);
        std::printf("  [displaced +/-%.4f nm (buf=%.4f), NO rebuild (checks unwrapped cross-boundary shifts)]\n",
                    halfRange, actualMinSide - h.rvdw);
        runVariantParity<NbVariant::Warp16x2HalfAabb>("W16x2HalfAabb", h, s, g, ref2, false, false);
        runVariantParity<NbVariant::Warp8x4HalfAabb>("W8x4HalfAabb", h, s, g, ref2, false, false);
        runVariantParity<NbVariant::Warp16x2FullAabb>("W16x2FullAabb", h, s, g, ref2, false, true);
        runVariantParity<NbVariant::Warp8x4FullAabb>("W8x4FullAabb", h, s, g, ref2, false, true);
        // Restore original unwrapped coords for benchmarking
        CUDA_CHECK(cudaMemcpy(slots.x, hx.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(slots.origOfSlot, id.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(slots.slotOfOrig, id.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        launchRebuild(s, g, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    if (doBench)
    {
        cudaStream_t stream = nullptr;
        cudaEvent_t  t0 = nullptr, t1 = nullptr;
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        std::printf("  [bench: epoch=%d, prune=%d, isoB=%d (note: graph_ep for Half includes cudaMemset f=0)]\n",
                    epochLen, pruneStride, isoB ? 1 : 0);
        benchGridVariant<NbVariant::Warp16x2Half>("Warp16x2Half", s, g, epochLen, pruneStride, isoB, stream, t0, t1);
        benchGridVariant<NbVariant::Warp8x4Half>("Warp8x4Half", s, g, epochLen, pruneStride, isoB, stream, t0, t1);
        benchGridVariant<NbVariant::Warp16x2Full>("Warp16x2Full", s, g, epochLen, pruneStride, isoB, stream, t0, t1);
        benchGridVariant<NbVariant::Warp8x4Full>("Warp8x4Full", s, g, epochLen, pruneStride, isoB, stream, t0, t1);
        benchGridVariant<NbVariant::Warp16x2HalfAabb>("W16x2HalfAabb", s, g, epochLen, pruneStride, isoB, stream, t0, t1);
        benchGridVariant<NbVariant::Warp8x4HalfAabb>("W8x4HalfAabb", s, g, epochLen, pruneStride, isoB, stream, t0, t1);
        benchGridVariant<NbVariant::Warp16x2FullAabb>("W16x2FullAabb", s, g, epochLen, pruneStride, isoB, stream, t0, t1);
        benchGridVariant<NbVariant::Warp8x4FullAabb>("W8x4FullAabb", s, g, epochLen, pruneStride, isoB, stream, t0, t1);
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    if (brute)
    {
        const double smallBox[3] = { h.box[0] * 0.65, h.box[1], h.box[2] };
        CUDA_CHECK(cudaMemcpy(dBox, smallBox, 3 * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dFail, 0, sizeof(int)));
        launchRebuild(s, g, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        int hFail = 0;
        CUDA_CHECK(cudaMemcpy(&hFail, dFail, sizeof(int), cudaMemcpyDeviceToHost));
        const bool okShrink = ((hFail & 4) != 0);
        if (!okShrink) ++g_fail;
        std::printf("  %-14s: %s failMask=%d (expect bit 2 / 4)\n", "ShrinkGuard", okShrink ? "PASS" : "FAIL", hFail);
    }

    g.release();
    CUDA_CHECK(cudaFree(slots.x)); CUDA_CHECK(cudaFree(slots.v)); CUDA_CHECK(cudaFree(slots.f));
    CUDA_CHECK(cudaFree(slots.origOfSlot)); CUDA_CHECK(cudaFree(slots.slotOfOrig));
    CUDA_CHECK(cudaFree(dBox)); CUDA_CHECK(cudaFree(dVir)); CUDA_CHECK(cudaFree(dPot));
    CUDA_CHECK(cudaFree(dLj)); CUDA_CHECK(cudaFree(dExS)); CUDA_CHECK(cudaFree(dExA)); CUDA_CHECK(cudaFree(dFail));
    (void)&fbits;
}

int main(int argc, char** argv)
{
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // 1. Synthetic dense-cell + CSR-fallback (>32 bead) + out-of-box test (brute-force O(N^2) ref)
    const HostSystem syn = makeSyntheticSystem();
    testSystem("SYNTH-600 (dense>32 + CSR>32)", syn, 4, 4, 4, 1.40f, 10, 4, true, true, false);

    // 2. Real .cgl fixtures passed on command line
    for (int a = 1; a < argc; ++a)
    {
        const std::string path = argv[a];
        const HostSystem  h    = HostSystem::load(path);
        if (h.size() >= 32768)
        {
            testSystem("B-15x15x15 (prune=10, side=1.337)", h, 15, 15, 15, 1.316f, 50, 10, true, false, true);
            testSystem("B-16x16x16 (prune=5, side=1.254)", h, 16, 16, 16, 1.195f, 50, 5, true, false, true);
            testSystem("B-17x17x17 (prune=4, side=1.180)", h, 17, 17, 17, 1.170f, 50, 4, true, false, true);
            testSystem("B-18x18x18 (prune=1, side=1.114)", h, 18, 18, 18, 1.104f, 50, 1, true, false, true);
        }
        else
        {
            testSystem("A-5x5x9 (prune=6, side=1.38/1.25)", h, 5, 5, 9, 1.193f, 25, 6, false, true, true);
            testSystem("A-6x6x9 (prune=3, side=1.15/1.25)", h, 6, 6, 9, 1.140f, 25, 3, false, true, true);
        }
    }

    if (g_fail == 0)
    {
        std::printf("\nALL CELL-NB PARITY CHECKS PASSED (0 failures).\n");
        return 0;
    }
    std::fprintf(stderr, "\nFAILED (%d failures).\n", g_fail);
    return 1;
}
