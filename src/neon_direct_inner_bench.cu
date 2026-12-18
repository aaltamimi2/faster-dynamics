// Standalone parity, end-to-end compact::lj<4>, and CUDA-graph benchmark for src/neon_direct_inner.cuh.
// Compile on sm_89:
//   nvcc -std=c++17 -O3 -arch=sm_89 --ptxas-options=-v -Xcompiler -Wall,-Wextra,-Werror -Isrc -DGMX5X_LIST_V15 src/neon_direct_inner_bench.cu -o neon_direct_inner_bench
//
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#include "neon_direct_inner.cuh"
#include "astra_compact_nb.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace gmx5x;
using namespace gmx5x::direct_inner;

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

static float ubits(uint32_t u)
{
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

static bool hostExcluded(const HostSystem& h, int i, int j)
{
    auto beg = h.exclAtoms.begin() + h.exclStart[static_cast<size_t>(i)];
    auto end = h.exclAtoms.begin() + h.exclStart[static_cast<size_t>(i + 1)];
    return std::binary_search(beg, end, j);
}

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

struct CpuForceRef
{
    std::vector<double> fx, fy, fz;
    double              vir[6] = { 0 };
    double              epot   = 0.0;
};

static CpuForceRef computeCpuForce(const HostSystem& h, const std::vector<float4>& slotX,
                                   const std::vector<int>& origOfSlot)
{
    const int   n      = h.size();
    const float box[3] = { static_cast<float>(h.box[0]), static_cast<float>(h.box[1]), static_cast<float>(h.box[2]) };
    const float inv[3] = { 1.0f / box[0], 1.0f / box[1], 1.0f / box[2] };
    const float rc2    = h.rvdw * h.rvdw;
    CpuForceRef ref;
    ref.fx.assign(static_cast<size_t>(n), 0.0);
    ref.fy.assign(static_cast<size_t>(n), 0.0);
    ref.fz.assign(static_cast<size_t>(n), 0.0);

    const int gx = std::max(3, static_cast<int>(box[0] / (h.rvdw + 0.05f)));
    const int gy = std::max(3, static_cast<int>(box[1] / (h.rvdw + 0.05f)));
    const int gz = std::max(3, static_cast<int>(box[2] / (h.rvdw + 0.05f)));
    std::vector<std::vector<int>> cells(static_cast<size_t>(gx * gy * gz));
    for (int sl = 0; sl < n; ++sl)
    {
        auto wi = [](float x, float b, int g) {
            float w = x - std::floor(x / b) * b;
            return std::min(g - 1, std::max(0, static_cast<int>(w / b * g)));
        };
        cells[static_cast<size_t>((wi(slotX[sl].x, box[0], gx) * gy + wi(slotX[sl].y, box[1], gy)) * gz
                                  + wi(slotX[sl].z, box[2], gz))]
                .push_back(sl);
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
                            const auto& cj = cells[static_cast<size_t>((((ix + dx + gx) % gx) * gy
                                                                        + ((iy + dy + gy) % gy))
                                                                               * gz
                                                                       + ((iz + dz + gz) % gz))];
                            for (int i : ci)
                                for (int j : cj)
                                {
                                    if (j <= i) continue;
                                    const int oi = origOfSlot[i], oj = origOfSlot[j];
                                    if (hostExcluded(h, oi, oj)) continue;
                                    float rx, ry, rz;
                                    nbnxmDispHost(slotX[i].x, slotX[i].y, slotX[i].z,
                                                  slotX[j].x, slotX[j].y, slotX[j].z,
                                                  box, inv, rx, ry, rz);
                                    const float rr = rx * rx + ry * ry + rz * rz;
                                    if (rr < rc2)
                                    {
                                        uint32_t ti, tj;
                                        std::memcpy(&ti, &slotX[i].w, 4);
                                        std::memcpy(&tj, &slotX[j].w, 4);
                                        const auto&  p  = h.lj[static_cast<size_t>(ti * h.nTypes + tj)];
                                        const double r2 = 1.0 / (double(rx) * rx + double(ry) * ry + double(rz) * rz);
                                        const double r6 = r2 * r2 * r2;
                                        const double fac = (double(p.c12x12) * r6 - double(p.c6x6)) * r6 * r2;
                                        const double fx = rx * fac, fy = ry * fac, fz = rz * fac;
                                        ref.fx[i] += fx; ref.fy[i] += fy; ref.fz[i] += fz;
                                        ref.fx[j] -= fx; ref.fy[j] -= fy; ref.fz[j] -= fz;
                                        ref.vir[0] -= 0.5 * rx * fx; ref.vir[1] -= 0.5 * ry * fy; ref.vir[2] -= 0.5 * rz * fz;
                                        ref.vir[3] -= 0.5 * rx * fy; ref.vir[4] -= 0.5 * rx * fz; ref.vir[5] -= 0.5 * ry * fz;
                                        ref.epot += double(p.c12x12) * (r6 * r6 + double(h.repShift)) / 12.0
                                                    - double(p.c6x6) * (r6 + double(h.dispShift)) / 6.0;
                                    }
                                }
                        }
            }
    return ref;
}

static HostSystem makeSynthetic()
{
    HostSystem h;
    h.nTypes    = 5;
    h.waterType = 4;
    h.qAllZero  = true;
    h.rvdw      = 1.1f;
    const float r6 = 1.0f / (1.1f * 1.1f * 1.1f * 1.1f * 1.1f * 1.1f);
    h.dispShift = -r6;
    h.repShift  = -r6 * r6;
    h.box       = { 6.0, 6.0, 6.0 };
    h.lj.resize(25);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
            h.lj[static_cast<size_t>(i * 5 + j)] = { 6.0f * (0.14f + 0.01f * (i + j)),
                                                     12.0f * (0.0011f + 0.0001f * (i + j)) };
    const int n = 605; // deliberately not a multiple of 8!
    h.x.resize(n); h.v.resize(n); h.tcGroup.assign(n, 0); h.mass.assign(n, 72.0f);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto nxt = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return float((rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < n; ++i)
    {
        float x, y, z;
        if (i < 40)
        {
            // Dense cell (>32) + oversized 40-bead CSR chain
            x = 0.2f + (i % 4) * 0.35f;
            y = 0.2f + ((i / 4) % 4) * 0.35f;
            z = 0.2f + (i / 16) * 0.45f;
        }
        else
        {
            int k = i - 40;
            x = ((k % 8) + 0.15f + 0.65f * nxt()) * 0.75f + ((k % 17 == 0) ? 6.0f : 0.0f);
            y = (((k / 8) % 9) + 0.15f + 0.65f * nxt()) * 0.66f - ((k % 19 == 0) ? 6.0f : 0.0f);
            z = ((k / 72) + 0.15f + 0.65f * nxt()) * 0.75f;
        }
        h.x[i] = { x, y, z, (i < 120) ? (i % 4) : 4 };
        h.v[i] = { 0.1f * (nxt() - 0.5f), 0.1f * (nxt() - 0.5f), 0.1f * (nxt() - 0.5f), 1.0f / 72.0f };
    }
    std::vector<std::vector<int>> adj(n);
    for (int i = 0; i < 39; ++i) { adj[i].push_back(i + 1); adj[i + 1].push_back(i); }
    for (int m = 0; m < 8; ++m)
        for (int a = 0; a < 9; ++a)
        {
            int u = 40 + m * 10 + a;
            adj[u].push_back(u + 1); adj[u + 1].push_back(u);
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

template<BuildVariant Var>
static void checkVariantParity(const char* vName, const HostSystem& h, CgSlots slots,
                               const double* dBox, const cell_nb::CellGrid& g, float rInner,
                               CgListTarget inner, int cap, int* dFail,
                               const std::vector<float4>& slotX, const std::vector<int>& origOfSlot,
                               bool checkListExact, const CgStep& stepForLj, const CpuForceRef& fRef,
                               bool runLjCheck)
{
    const int n      = h.size();
    const int padN   = (n >= 32768) ? ((n + 7) & ~7) : n;
    CUDA_CHECK(cudaMemset(dFail, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(inner.entries, 0xCC, static_cast<size_t>(padN) * cap * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(inner.rowEnd, 0, static_cast<size_t>(2 * n + 1) * sizeof(int)));
    launchBuildInner<Var>(slots.x, slots.origOfSlot, dBox, n, h.waterType, rInner, g, inner, cap, dFail, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    int hFail = 0;
    CUDA_CHECK(cudaMemcpy(&hFail, dFail, sizeof(int), cudaMemcpyDeviceToHost));
    CgPairList desc{};
    CUDA_CHECK(cudaMemcpy(&desc, inner.list, sizeof(CgPairList), cudaMemcpyDeviceToHost));
    std::vector<int> hSE(static_cast<size_t>(2 * n + 1));
    CUDA_CHECK(cudaMemcpy(hSE.data(), inner.rowEnd, hSE.size() * sizeof(int), cudaMemcpyDeviceToHost));

    int descBad = 0;
    if (desc.rowStart != inner.rowEnd || desc.entries != inner.entries || desc.nGroups != n
        || desc.nEntries != n * cap || desc.Ci != 1 || desc.rlist != rInner
        || desc.rowEnd != inner.rowEnd + n + 1 || desc.capacity != cap || hSE[n] != n * cap)
    {
        descBad = 1;
    }
    int maxRow = 0;
    int64_t totEntries = 0;
    for (int i = 0; i < n; ++i)
    {
        if (hSE[i] != i * cap) descBad = 1;
        int len = hSE[n + 1 + i] - i * cap;
        if (len < 0 || len > cap) descBad = 1;
        if (len > maxRow) maxRow = len;
        totEntries += len;
    }

    int missing = 0, extra = 0, dup = 0, badCode = 0;
    if (checkListExact && hFail == 0 && descBad == 0)
    {
        std::vector<uint32_t> hEnt(static_cast<size_t>(padN) * cap);
        CUDA_CHECK(cudaMemcpy(hEnt.data(), inner.entries, hEnt.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        const float bx = float(h.box[0]), by = float(h.box[1]), bz = float(h.box[2]);
        const float r2Lo = (rInner - 1e-4f) * (rInner - 1e-4f);
        const float r2Hi = (rInner + 1e-4f) * (rInner + 1e-4f);
        // Check a subset of rows on B (first 500 + boundary + last 500 + straddling) or ALL rows when n <= 1000
        std::vector<int> rows;
        if (n <= 1000)
        {
            for (int i = 0; i < n; ++i) rows.push_back(i);
        }
        else
        {
            for (int i = 0; i < 400; ++i) rows.push_back(i);
            for (int i = n - 400; i < n; ++i) rows.push_back(i);
            for (int i = 400; i < n - 400; i += 257) rows.push_back(i);
        }
        // Build CPU cell list on slotX for exact O(1) neighbor check
        const int cgx = std::max(3, int(bx / (rInner + 0.05f)));
        const int cgy = std::max(3, int(by / (rInner + 0.05f)));
        const int cgz = std::max(3, int(bz / (rInner + 0.05f)));
        std::vector<std::vector<int>> cells(static_cast<size_t>(cgx * cgy * cgz));
        auto cOf = [&](float4 p) {
            auto w = [](float x, float b, int g) {
                float v = x - std::floor(x / b) * b;
                return std::min(g - 1, std::max(0, int(v / b * g)));
            };
            return std::array<int, 3>{ w(p.x, bx, cgx), w(p.y, by, cgy), w(p.z, bz, cgz) };
        };
        for (int j = 0; j < n; ++j)
        {
            auto c = cOf(slotX[j]);
            cells[static_cast<size_t>((c[0] * cgy + c[1]) * cgz + c[2])].push_back(j);
        }
        std::vector<int> gotJ;
        std::vector<uint32_t> gotC;
        for (int i : rows)
        {
            const int len = hSE[n + 1 + i] - i * cap;
            gotJ.resize(len); gotC.resize(len);
            for (int k = 0; k < len; ++k)
            {
                const uint32_t c = hEnt[static_cast<size_t>(typedIndex(i, k, cap, n))];
                gotC[k] = c;
                gotJ[k] = int(c & 0x1ffffU);
            }
            std::vector<std::pair<int, uint32_t>> sorted(len);
            for (int k = 0; k < len; ++k) sorted[k] = { gotJ[k], gotC[k] };
            std::sort(sorted.begin(), sorted.end());
            for (int k = 1; k < len; ++k) if (sorted[k].first == sorted[k - 1].first) ++dup;
            uint32_t ti; std::memcpy(&ti, &slotX[i].w, 4);
            const auto ci = cOf(slotX[i]);
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dz = -1; dz <= 1; ++dz)
                    {
                        int jx = ci[0] + dx, jy = ci[1] + dy, jz = ci[2] + dz;
                        int qx = (jx < 0) ? -1 : ((jx >= cgx) ? 1 : 0);
                        int qy = (jy < 0) ? -1 : ((jy >= cgy) ? 1 : 0);
                        int qz = (jz < 0) ? -1 : ((jz >= cgz) ? 1 : 0);
                        jx = (jx + cgx) % cgx; jy = (jy + cgy) % cgy; jz = (jz + cgz) % cgz;
                        for (int j : cells[static_cast<size_t>((jx * cgy + jy) * cgz + jz)])
                        {
                            if (j == i) continue;
                            if (hostExcluded(h, origOfSlot[i], origOfSlot[j])) continue;
                            const float rx = slotX[i].x - (slotX[j].x + qx * bx);
                            const float ry = slotX[i].y - (slotX[j].y + qy * by);
                            const float rz = slotX[i].z - (slotX[j].z + qz * bz);
                            const float rr = rx * rx + ry * ry + rz * rz;
                            auto it = std::lower_bound(sorted.begin(), sorted.end(), std::make_pair(j, 0U));
                            const bool found = (it != sorted.end() && it->first == j);
                            if (rr < r2Lo && !found) ++missing;
                            if (rr > r2Hi && found) ++extra;
                            if (found)
                            {
                                uint32_t tj; std::memcpy(&tj, &slotX[j].w, 4);
                                const uint32_t expTypes = ((ti & 15U) << 4U) | (tj & 15U);
                                const uint32_t expNC    = ((qx | qy | qz) != 0) ? 1U : 0U;
                                if (((it->second >> 17U) & 255U) != expTypes) ++badCode;
                                // Note: noncentral bit may be conservatively 1 if equal to qx/qy/qz of cell grid
                                if ((it->second >> 31U) != expNC) ++badCode;
                            }
                        }
                    }
            // Also verify no garbage j >= n or self or excluded was emitted
            for (const auto& kv : sorted)
            {
                const int j = kv.first;
                if (j < 0 || j >= n || j == i || hostExcluded(h, origOfSlot[i], origOfSlot[j])) ++extra;
            }
        }
    }

    double relF = 0.0, relVir = 0.0, relE = 0.0;
    if (runLjCheck && hFail == 0 && descBad == 0)
    {
        CUDA_CHECK(cudaMemset(stepForLj.slots.f, 0, n * sizeof(float4)));
        CUDA_CHECK(cudaMemset(stepForLj.forceVir6, 0, 6 * sizeof(double)));
        CUDA_CHECK(cudaMemset(stepForLj.potTerms6, 0, 6 * sizeof(double)));
        const int blocks = (n * 4 + 127) / 128;
        gmx5x::compact::lj<4, true, true, false><<<blocks, 128>>>(stepForLj);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float4> hF(n);
        double hV[6] = { 0 }, hP[6] = { 0 };
        CUDA_CHECK(cudaMemcpy(hF.data(), stepForLj.slots.f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hV, stepForLj.forceVir6, 6 * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hP, stepForLj.potTerms6, 6 * sizeof(double), cudaMemcpyDeviceToHost));
        double d2 = 0, r2 = 0;
        for (int i = 0; i < n; ++i)
        {
            const double fx = hF[i].x - fRef.fx[i], fy = hF[i].y - fRef.fy[i], fz = hF[i].z - fRef.fz[i];
            d2 += fx * fx + fy * fy + fz * fz;
            r2 += fRef.fx[i] * fRef.fx[i] + fRef.fy[i] * fRef.fy[i] + fRef.fz[i] * fRef.fz[i];
        }
        relF = std::sqrt(d2 / std::max(r2, 1.0));
        double vd = 0, vr = 0;
        for (int k = 0; k < 6; ++k)
        {
            const double w = (k < 3) ? 1.0 : 2.0;
            vd += w * (hV[k] - fRef.vir[k]) * (hV[k] - fRef.vir[k]);
            vr += w * fRef.vir[k] * fRef.vir[k];
        }
        relVir = std::sqrt(vd / std::max(vr, 1.0));
        relE   = std::fabs(hP[0] - fRef.epot) / std::max(std::fabs(fRef.epot), 1.0);
    }

    const bool ok = (hFail == 0 && descBad == 0 && missing == 0 && extra == 0 && dup == 0
                     && badCode == 0 && relF < 2e-5 && relVir < 2e-5 && relE < 2e-5);
    if (!ok) ++g_fail;
    std::printf("  %-14s: %s fail=%d desc=%d miss=%d ext=%d dup=%d code=%d maxRow=%3d/%d mean=%.1f relF=%.2e relV=%.2e relE=%.2e\n",
                vName, ok ? "PASS" : "FAIL", hFail, descBad, missing, extra, dup, badCode,
                maxRow, cap, double(totEntries) / n, relF, relVir, relE);
}

template<BuildVariant Var>
static void benchVariant(const char* vName, const HostSystem& h, CgSlots slots, const double* dBox,
                         const cell_nb::CellGrid& g, float rInner, int stride, CgListTarget inner,
                         int cap, int* dFail, const CgStep& stepForLj, cudaStream_t stream,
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
    const int n      = h.size();
    const int ljBlk  = (n * 4 + 127) / 128;
    const double reb = timeOp([&]() {
        cell_nb::launchRebuild(slots, dBox, n, h.waterType, rInner * rInner, g, dFail, stream,
                               rInner, ListFailure::BadBox, ListFailure::RowOverflow);
    }, 300);
    const double bld = timeOp([&]() {
        launchBuildInner<Var>(slots.x, slots.origOfSlot, dBox, n, h.waterType, rInner, g, inner,
                              cap, dFail, stream);
    }, 300);
    const double both = timeOp([&]() {
        launchRebuildAndBuildInner<Var>(slots, dBox, n, h.waterType, rInner, g, inner, cap, dFail, stream);
    }, 300);
    const double ljP = timeOp([&]() {
        gmx5x::compact::lj<4, false, false, false><<<ljBlk, 128, 0, stream>>>(stepForLj);
    }, 300);
    const double ljV = timeOp([&]() {
        gmx5x::compact::lj<4, true, false, true><<<ljBlk, 128, 0, stream>>>(stepForLj);
    }, 300);
    // Real 50-step epoch (rebuild+build every stride starting at off=0, lj<4> Trace1 every 5 steps)
    const double ep = timeOp([&]() {
        for (int off = 0; off < 50; ++off)
        {
            if ((off % stride) == 0)
            {
                launchRebuildAndBuildInner<Var>(slots, dBox, n, h.waterType, rInner, g, inner,
                                                cap, dFail, stream);
            }
            if ((off % 5) == 0)
                gmx5x::compact::lj<4, true, false, true><<<ljBlk, 128, 0, stream>>>(stepForLj);
            else
                gmx5x::compact::lj<4, false, false, false><<<ljBlk, 128, 0, stream>>>(stepForLj);
        }
    }, 60);
    const int    nPrunes = (50 + stride - 1) / stride;
    const double amList  = both * nPrunes / 50.0;
    std::printf("  %-14s: reb=%5.1f | bld=%5.1f | reb+bld=%5.1f | list/st=%5.2f (%d/50) | ljP=%5.2f ljV=%5.2f | ep50=%5.2f us/step\n",
                vName, reb, bld, both, amList, nPrunes, ljP, ljV, ep / 50.0);
}

static void runCase(const char* name, const HostSystem& h, int gx, int gy, int gz,
                    float rInner, int stride, int cap, bool doBench, bool runLj)
{
    const int n    = h.size();
    const int padN = (n >= 32768) ? ((n + 7) & ~7) : n;
    std::printf("\n=== %s (N=%d, grid=%dx%dx%d, side=%.4f, rIn=%.3f, stride=%d, cap=%d) ===\n",
                name, n, gx, gy, gz, h.box[0] / gx, rInner, stride, cap);

    CgSlots slots{};
    CUDA_CHECK(cudaMalloc(&slots.x, n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&slots.v, n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&slots.f, n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&slots.origOfSlot, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&slots.slotOfOrig, n * sizeof(int)));
    std::vector<float4> hx(n), hv(n);
    std::vector<int>    id(n);
    for (int i = 0; i < n; ++i)
    {
        hx[i] = make_float4(h.x[i].x, h.x[i].y, h.x[i].z, ubits(uint32_t(h.x[i].type)));
        hv[i] = make_float4(h.v[i].x, h.v[i].y, h.v[i].z, h.v[i].invMass);
        id[i] = i;
    }
    CUDA_CHECK(cudaMemcpy(slots.x, hx.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slots.v, hv.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slots.origOfSlot, id.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slots.slotOfOrig, id.data(), n * sizeof(int), cudaMemcpyHostToDevice));

    double *dBox, *dVir, *dPot;
    float2 *dLj, *dTypedLj;
    int *dExS, *dExA, *dFail, *dSE;
    uint32_t* dEnt;
    CgPairList* dDesc;
    CUDA_CHECK(cudaMalloc(&dBox, 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dVir, 6 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dPot, 6 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dLj, h.lj.size() * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&dTypedLj, 256 * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&dExS, h.exclStart.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dExA, std::max<size_t>(1, h.exclAtoms.size()) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dFail, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dSE, static_cast<size_t>(2 * n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dEnt, static_cast<size_t>(padN) * cap * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&dDesc, sizeof(CgPairList)));

    std::vector<float2> hTyped(256, make_float2(0, 0));
    for (int i = 0; i < h.nTypes; ++i)
        for (int j = 0; j < h.nTypes; ++j)
            hTyped[i * 16 + j] = make_float2(h.lj[i * h.nTypes + j].c6x6, h.lj[i * h.nTypes + j].c12x12);
    CUDA_CHECK(cudaMemcpy(dBox, h.box.data(), 3 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dLj, h.lj.data(), h.lj.size() * sizeof(float2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTypedLj, hTyped.data(), 256 * sizeof(float2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dExS, h.exclStart.data(), h.exclStart.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (!h.exclAtoms.empty())
        CUDA_CHECK(cudaMemcpy(dExA, h.exclAtoms.data(), h.exclAtoms.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dFail, 0, sizeof(int)));

    DirectInnerEngine eng{};
    CUDA_CHECK(eng.allocate(h, gx, gy, gz, CgExclusions{ dExS, dExA }, rInner));
    CgListTarget inner{ dDesc, dEnt, dSE };

    CgStep step{};
    step.nAtoms    = n;
    step.nTypes    = h.nTypes;
    step.waterType = h.waterType;
    step.slots     = slots;
    step.list      = dDesc;
    step.box       = dBox;
    step.lj        = dLj;
    step.typedLj   = dTypedLj;
    step.forceVir6 = dVir;
    step.potTerms6 = dPot;
    step.failure   = dFail;
    step.cutoff2   = h.rvdw * h.rvdw;
    step.dispShift = h.dispShift;
    step.repShift  = h.repShift;

    cell_nb::launchRebuild(slots, dBox, n, h.waterType, rInner * rInner, eng.grid, dFail, nullptr,
                           rInner, ListFailure::BadBox, ListFailure::RowOverflow, ListFailure::DeltaOverflow);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float4> slotX(n);
    std::vector<int>    origOfSlot(n);
    CUDA_CHECK(cudaMemcpy(slotX.data(), slots.x, n * sizeof(float4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(origOfSlot.data(), slots.origOfSlot, n * sizeof(int), cudaMemcpyDeviceToHost));
    CpuForceRef fRef;
    if (runLj) fRef = computeCpuForce(h, slotX, origOfSlot);

    checkVariantParity<BuildVariant::Split8iDir>("Split8iDir", h, slots, dBox, eng.grid, rInner, inner, cap, dFail, slotX, origOfSlot, true, step, fRef, runLj);
    checkVariantParity<BuildVariant::Split8iStg>("Split8iStg", h, slots, dBox, eng.grid, rInner, inner, cap, dFail, slotX, origOfSlot, true, step, fRef, runLj);
    checkVariantParity<BuildVariant::Split4iDir>("Split4iDir", h, slots, dBox, eng.grid, rInner, inner, cap, dFail, slotX, origOfSlot, true, step, fRef, runLj);
    checkVariantParity<BuildVariant::Split4iStg>("Split4iStg", h, slots, dBox, eng.grid, rInner, inner, cap, dFail, slotX, origOfSlot, true, step, fRef, runLj);
    checkVariantParity<BuildVariant::Split8iPar>("Split8iPar", h, slots, dBox, eng.grid, rInner, inner, cap, dFail, slotX, origOfSlot, true, step, fRef, runLj);
    checkVariantParity<BuildVariant::Split8iParStg>("Split8iParStg", h, slots, dBox, eng.grid, rInner, inner, cap, dFail, slotX, origOfSlot, true, step, fRef, runLj);

    // Displaced unwrapped check on compact::lj<4> consuming the already-built list (verifies !central bit!)
    if (runLj)
    {
        const float hr = std::max(0.002f, 0.25f * (rInner - h.rvdw));
        uint64_t rng = 0xDEADBEEFCAFEBABEULL;
        auto dr = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return (float((rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f) - 0.5f) * 2.0f * hr;
        };
        std::vector<float4> dispX = slotX;
        for (int i = 0; i < n; ++i) { dispX[i].x += dr(); dispX[i].y += dr(); dispX[i].z += dr(); }
        CUDA_CHECK(cudaMemcpy(slots.x, dispX.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
        const CpuForceRef fRefD = computeCpuForce(h, dispX, origOfSlot);
        CUDA_CHECK(cudaMemset(slots.f, 0, n * sizeof(float4)));
        CUDA_CHECK(cudaMemset(dVir, 0, 6 * sizeof(double)));
        CUDA_CHECK(cudaMemset(dPot, 0, 6 * sizeof(double)));
        gmx5x::compact::lj<4, true, true, false><<<(n * 4 + 127) / 128, 128>>>(step);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float4> hF(n);
        double hV[6], hP[6];
        CUDA_CHECK(cudaMemcpy(hF.data(), slots.f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hV, dVir, 6 * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hP, dPot, 6 * sizeof(double), cudaMemcpyDeviceToHost));
        double d2 = 0, r2 = 0, vd = 0, vr = 0;
        for (int i = 0; i < n; ++i)
        {
            double fx = hF[i].x - fRefD.fx[i], fy = hF[i].y - fRefD.fy[i], fz = hF[i].z - fRefD.fz[i];
            d2 += fx * fx + fy * fy + fz * fz;
            r2 += fRefD.fx[i] * fRefD.fx[i] + fRefD.fy[i] * fRefD.fy[i] + fRefD.fz[i] * fRefD.fz[i];
        }
        for (int k = 0; k < 6; ++k)
        {
            double w = (k < 3) ? 1.0 : 2.0;
            vd += w * (hV[k] - fRefD.vir[k]) * (hV[k] - fRefD.vir[k]);
            vr += w * fRefD.vir[k] * fRefD.vir[k];
        }
        const double rf = std::sqrt(d2 / std::max(r2, 1.0));
        const double rv = std::sqrt(vd / std::max(vr, 1.0));
        const double re = std::fabs(hP[0] - fRefD.epot) / std::max(std::fabs(fRefD.epot), 1.0);
        const bool ok = (rf < 2e-5 && rv < 2e-5 && re < 2e-5);
        if (!ok) ++g_fail;
        std::printf("  %-14s: %s (dr=+/-%.4f nm, NO rebuild) relF=%.2e relV=%.2e relE=%.2e\n",
                    "Disp-lj<4>", ok ? "PASS" : "FAIL", hr, rf, rv, re);
        CUDA_CHECK(cudaMemcpy(slots.x, slotX.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    }

    if (doBench)
    {
        cudaStream_t st = nullptr;
        cudaEvent_t  t0 = nullptr, t1 = nullptr;
        CUDA_CHECK(cudaStreamCreate(&st));
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        benchVariant<BuildVariant::Split8iDir>("Split8iDir", h, slots, dBox, eng.grid, rInner, stride, inner, cap, dFail, step, st, t0, t1);
        benchVariant<BuildVariant::Split8iStg>("Split8iStg", h, slots, dBox, eng.grid, rInner, stride, inner, cap, dFail, step, st, t0, t1);
        benchVariant<BuildVariant::Split4iDir>("Split4iDir", h, slots, dBox, eng.grid, rInner, stride, inner, cap, dFail, step, st, t0, t1);
        benchVariant<BuildVariant::Split4iStg>("Split4iStg", h, slots, dBox, eng.grid, rInner, stride, inner, cap, dFail, step, st, t0, t1);
        benchVariant<BuildVariant::Split8iPar>("Split8iPar", h, slots, dBox, eng.grid, rInner, stride, inner, cap, dFail, step, st, t0, t1);
        benchVariant<BuildVariant::Split8iParStg>("Split8iParStg", h, slots, dBox, eng.grid, rInner, stride, inner, cap, dFail, step, st, t0, t1);
        // Quick 3-kernel stage breakdown on 15^3 r=1.263 cap=144
        if (gx == 15 && stride == 8 && cap == 144)
        {
            auto tK = [&](auto fn) -> double {
                for (int w = 0; w < 30; ++w) fn();
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaEventRecord(t0, st));
                for (int i = 0; i < 300; ++i) fn();
                CUDA_CHECK(cudaEventRecord(t1, st));
                CUDA_CHECK(cudaEventSynchronize(t1));
                float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
                return ms * 1000.0 / 300.0;
            };
            const int bl8 = ((n + 7) / 8 + 3) / 4, bl4 = ((n + 3) / 4 + 3) / 4;
            const auto gv = cell_nb::CellGridView::from(eng.grid, h.waterType);
            const double k0d = tK([&]{ detail::buildFastInteriorKernel<8,false><<<bl8,128,0,st>>>(slots.x, n, gx, gy, gz, rInner*rInner, eng.grid.cellStart, eng.grid.cellOfSlot, eng.grid.molTagSlot, inner.entries, inner.rowEnd, cap, dFail); });
            const double k1d = tK([&]{ detail::buildFastBoundaryKernel<8,false,false><<<bl8,128,0,st>>>(slots.x, dBox, n, gx, gy, gz, rInner*rInner, eng.grid.cellStart, eng.grid.cellOfSlot, eng.grid.molTagSlot, inner.entries, inner.rowEnd, cap, dFail); });
            const double k0s = tK([&]{ detail::buildFastInteriorKernel<8,true><<<bl8,128,0,st>>>(slots.x, n, gx, gy, gz, rInner*rInner, eng.grid.cellStart, eng.grid.cellOfSlot, eng.grid.molTagSlot, inner.entries, inner.rowEnd, cap, dFail); });
            const double k1s = tK([&]{ detail::buildFastBoundaryKernel<8,true,false><<<bl8,128,0,st>>>(slots.x, dBox, n, gx, gy, gz, rInner*rInner, eng.grid.cellStart, eng.grid.cellOfSlot, eng.grid.molTagSlot, inner.entries, inner.rowEnd, cap, dFail); });
            const double k2  = tK([&]{ detail::buildFallbackKernel<8,true><<<bl4,128,0,st>>>(slots.x, slots.origOfSlot, dBox, n, rInner, gv, inner, cap, dFail); });
            std::printf("  [breakdown 8i Dir] int=%.1f + bnd=%.1f + fb=%.1f = %.1f us | [Stg] int=%.1f + bnd=%.1f + fb=%.1f = %.1f us\n",
                        k0d, k1d, k2, k0d+k1d+k2, k0s, k1s, k2, k0s+k1s+k2);
        }
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
        CUDA_CHECK(cudaStreamDestroy(st));
    }

    if (!doBench && !runLj)
    {
        // Test RowOverflow fail-closed guard (cap=16 < ~90 dense neighbors) & BadBox shrink guard
        CUDA_CHECK(cudaMemset(dFail, 0, sizeof(int)));
        launchBuildInner<BuildVariant::Split8iStg>(
                slots.x, slots.origOfSlot, dBox, n, h.waterType, rInner, eng.grid, inner, 16, dFail, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        int fOv = 0;
        CUDA_CHECK(cudaMemcpy(&fOv, dFail, sizeof(int), cudaMemcpyDeviceToHost));
        const bool okOv = (fOv & ListFailure::RowOverflow) != 0;
        if (!okOv) ++g_fail;
        std::printf("  %-14s: %s fail=%d (expect RowOverflow=%d)\n", "RowOverflow", okOv ? "PASS" : "FAIL", fOv, int(ListFailure::RowOverflow));

        const double badBox[3] = { h.box[0] * 0.5, h.box[1], h.box[2] };
        CUDA_CHECK(cudaMemcpy(dBox, badBox, 3 * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dFail, 0, sizeof(int)));
        cell_nb::launchRebuild(slots, dBox, n, h.waterType, rInner * rInner, eng.grid, dFail, nullptr,
                               rInner, ListFailure::BadBox, ListFailure::RowOverflow);
        CUDA_CHECK(cudaDeviceSynchronize());
        int fBb = 0;
        CUDA_CHECK(cudaMemcpy(&fBb, dFail, sizeof(int), cudaMemcpyDeviceToHost));
        const bool okBb = (fBb & ListFailure::BadBox) != 0;
        if (!okBb) ++g_fail;
        std::printf("  %-14s: %s fail=%d (expect BadBox=%d)\n", "BadBoxGuard", okBb ? "PASS" : "FAIL", fBb, int(ListFailure::BadBox));
    }

    eng.release();
    CUDA_CHECK(cudaFree(slots.x)); CUDA_CHECK(cudaFree(slots.v)); CUDA_CHECK(cudaFree(slots.f));
    CUDA_CHECK(cudaFree(slots.origOfSlot)); CUDA_CHECK(cudaFree(slots.slotOfOrig));
    CUDA_CHECK(cudaFree(dBox)); CUDA_CHECK(cudaFree(dVir)); CUDA_CHECK(cudaFree(dPot));
    CUDA_CHECK(cudaFree(dLj)); CUDA_CHECK(cudaFree(dTypedLj));
    CUDA_CHECK(cudaFree(dExS)); CUDA_CHECK(cudaFree(dExA)); CUDA_CHECK(cudaFree(dFail));
    CUDA_CHECK(cudaFree(dSE)); CUDA_CHECK(cudaFree(dEnt)); CUDA_CHECK(cudaFree(dDesc));
}

int main(int argc, char** argv)
{
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const HostSystem syn = makeSynthetic();
    runCase("SYNTH-605 (4^3, dense+CSR+nonmult8)", syn, 4, 4, 4, 1.35f, 8, 256, false, false);
    runCase("SYNTH-605 (3^3, gz==3 wrap guard)", syn, 3, 3, 3, 1.35f, 8, 256, false, false);

    for (int a = 1; a < argc; ++a)
    {
        const HostSystem h = HostSystem::load(argv[a]);
        if (h.size() >= 32768)
        {
            runCase("B-15^3 r=1.263 s=8 cap=144",  h, 15, 15, 15, 1.263f, 8,  144, true, true);
            runCase("B-15^3 r=1.263 s=8 cap=192",  h, 15, 15, 15, 1.263f, 8,  192, true, false);
            runCase("B-15^3 r=1.316 s=10 cap=192", h, 15, 15, 15, 1.316f, 10, 192, true, true);
            runCase("B-16^3 r=1.195 s=5 cap=144",  h, 16, 16, 16, 1.195f, 5,  144, true, true);
            runCase("B-16^3 r=1.220 s=6 cap=144",  h, 16, 16, 16, 1.220f, 6,  144, true, false);
            runCase("B-17^3 r=1.170 s=4 cap=144",  h, 17, 17, 17, 1.170f, 4,  144, true, true);
        }
    }

    if (g_fail == 0)
    {
        std::printf("\nALL DIRECT-INNER PARITY CHECKS PASSED (0 failures).\n");
        return 0;
    }
    std::fprintf(stderr, "\nFAILED (%d failures).\n", g_fail);
    return 1;
}
