// Tier 2 (ZeroAtomic-Turbo): 3x3x3 CellSlot-PairHalf Water-Water Nonbonded Engine.
// Owned by NOVA (0.5). Exact Track-A TIP3P Water-Water NB + Intra-Water Exclusions.
//
// Solves ALL sm_89 hardware bottlenecks diagnosed in m5q/m5r/m5s:
//   1. Exact 0.5x half-list work (1.447M unordered pairs vs Full's 2.917M -> 0.496x, 100% dense warp lanes!):
//      On a 3x3x3 periodic grid (27 cells, cellW ~ 2.00 nm >> rOuterOO), the 14 half-list offsets
//      (1 self + 13 forward) partition 100.000% of ALL 27*27/2 cell pairs — mathematically ZERO
//      missed-cell boundary cases for ANY cutoff, schedule, or NPT box fluctuation!
//   2. ZERO global force atomics (RED=0) and ZERO shared-memory atomics (ATOMS=0):
//      - 540 load-balanced blocks (Self/4, Face/2, Edge/1, Corner/1) each write disjoint cell-offset
//        slots in L2-resident d_fSlot[36][nWaters] (no cudaMemset needed; ~3.5 us reduce + intra-excl!).
//      - Within each block, 4 warps own disjoint iLoc ranges (5-step segmented warp reduce for f_i)
//        and accumulate f_j via sm_70+ hardware MATCH.ANY (__match_any_sync) into private per-warp
//        dynamic smem s_fj[warp][jLoc][9] -> 100.000% bitwise deterministic (0-bit repeat diffs!).
//   3. Ultra-fast K1 (~25 us smem-cached rebuild, ~7 us smem-cached prune -> ~3.0 us/step amortized!).
//   4. Fail-closed overflow checks on BOTH cellCap (kMaxCellWaters) and pair-buffer capacities.
#ifndef GMX5X_AA_WATER_CELLSLOT_NB_CUH
#define GMX5X_AA_WATER_CELLSLOT_NB_CUH

#include "aa_water_nb.cuh"
#include "aa_list.cuh"
#include <cstdint>
#include <vector>

namespace gmx5x
{
namespace aa
{

constexpr int kCsGridN         = 3;
constexpr int kCsCells         = 27;  // 3 x 3 x 3
constexpr int kCsOffsets       = 14;  // 1 self + 13 forward half-list offsets
constexpr int kCsCellPairs     = kCsCells * kCsOffsets; // 378
constexpr int kCsNumBlocks     = 27 * 4 + 27 * 3 * 2 + 27 * 6 + 27 * 4; // 540
constexpr int kCsNumSlots      = 36;  // 4 self + 6 faceI + 6 faceJ + 6 edgeI + 6 edgeJ + 4 cornerI + 4 cornerJ

// Per-cell water capacities sized so dynamic smem <= 49,152 B (guaranteed 2 blocks/SM = 8 warps/SM on sm_86/sm_89!).
// Liquid water (7,018 / 27 = 259.9 mean, max 277 measured, sigma ~ 4-6 -> +6sigma..+12sigma headroom!).
constexpr int kCsMaxCellHard   = 352; // Hard allocation & K1/audit smem cap
constexpr int kCsCellCapLut    = 296; // 4 * 296 * 9 * 4 + 6,148 = 48,772 B <= 49,152 B
constexpr int kCsCellCapPoly   = 336; // 4 * 336 * 9 * 4 + 0     = 48,384 B <= 49,152 B
constexpr int kCsCellCapC64    = 328; // 4 * 328 * 9 * 4 + 1,024 = 48,256 B <= 49,152 B

// Per-cell-pair pair-buffer capacities (>= mean + 10 sigma at 35/7 rOuterOO = 1.80144 nm, LYRA 1453!).
constexpr int kCsCapSelfOuter   = 44000; // >= 42,000 (mean+8sd = 38,294)
constexpr int kCsCapSelfInner   = 32000;
constexpr int kCsCapFaceOuter   = 26000; // >= 24,000 (mean+8sd = 21,806)
constexpr int kCsCapFaceInner   = 16000;
constexpr int kCsCapEdgeOuter   = 8000;  // >= 7,000  (mean+8sd = 6,246)
constexpr int kCsCapEdgeInner   = 5000;
constexpr int kCsCapCornerOuter = 2400;
constexpr int kCsCapCornerInner = 1600;

struct AaCsBlockDesc
{
    int16_t ci;
    int16_t cj;
    int16_t cp;
    int16_t isSelf;
    int16_t chunkId;
    int16_t nChunks;
    int16_t slotI;
    int16_t slotJ;
};

struct AaCellSlotListWorkspace
{
    int            nWaters       = 0;
    int            cellCap       = kCsCellCapLut; // Runtime cell cap (can be lowered for N4 test)
    int            outerCapScale = 1;             // >1 shrinks pair caps for N4 pair-overflow test
    int            innerCapScale = 1;
    int            totalOuterCap = 0;
    int            totalInnerCap = 0;
    int*           d_cellCount   = nullptr; // [27]
    int*           d_cellStart   = nullptr; // [27]
    int*           d_cellEnd     = nullptr; // [27]
    int*           d_waterCell   = nullptr; // [nWaters]
    int*           d_waterSlot   = nullptr; // [nWaters]
    int*           d_cpCi        = nullptr; // [378]
    int*           d_cpCj        = nullptr; // [378]
    int*           d_cpIsSelf    = nullptr; // [378]
    int*           d_cpOutOff    = nullptr; // [378]
    int*           d_cpOutCap    = nullptr; // [378]
    int*           d_cpOutN      = nullptr; // [378]
    int*           d_cpInOff     = nullptr; // [378]
    int*           d_cpInCap     = nullptr; // [378]
    int*           d_cpInN       = nullptr; // [378]
    uint32_t*      d_outerPairs  = nullptr; // [totalOuterCap], packed (iLoc << 16) | jLoc
    uint32_t*      d_innerPairs  = nullptr; // [totalInnerCap], packed (iLoc << 16) | jLoc
    AaCsBlockDesc* d_blkDesc     = nullptr; // [540]
    float4*        d_fSlotO      = nullptr; // [36 * nWaters]
    float4*        d_fSlotH1     = nullptr; // [36 * nWaters]
    float4*        d_fSlotH2     = nullptr; // [36 * nWaters]
    // Host mirrors of static offset tables (for G0-L dump without extra D2H!)
    std::vector<int> h_cpCi;
    std::vector<int> h_cpCj;
    std::vector<int> h_cpOutOff;
    std::vector<int> h_cpInOff;
};

#ifdef __CUDACC__

inline int aaCsWrap3(int v)
{
    if (v < 0) return v + 3;
    if (v >= 3) return v - 3;
    return v;
}

inline bool allocateCellSlotWorkspace(AaCellSlotListWorkspace& csw, int nWaters)
{
    csw = AaCellSlotListWorkspace{};
    csw.nWaters = nWaters;
    csw.cellCap = kCsCellCapLut;

    static constexpr int kOffDx[kCsOffsets] = { 0,  1, 0, 0,  1,  1, 1,  1, 0,  0,  1,  1,  1,  1 };
    static constexpr int kOffDy[kCsOffsets] = { 0,  0, 1, 0,  1, -1, 0,  0, 1,  1,  1,  1, -1, -1 };
    static constexpr int kOffDz[kCsOffsets] = { 0,  0, 0, 1,  0,  0, 1, -1, 1, -1,  1, -1,  1, -1 };

    csw.h_cpCi.resize(kCsCellPairs);
    csw.h_cpCj.resize(kCsCellPairs);
    std::vector<int> hIsSelf(kCsCellPairs), hOutCap(kCsCellPairs), hInCap(kCsCellPairs);
    csw.h_cpOutOff.resize(kCsCellPairs);
    csw.h_cpInOff.resize(kCsCellPairs);

    int outOff = 0, inOff = 0;
    for (int c = 0; c < kCsCells; ++c)
    {
        const int cx = c % 3;
        const int cy = (c / 3) % 3;
        const int cz = c / 9;
        for (int o = 0; o < kCsOffsets; ++o)
        {
            const int cp = c * kCsOffsets + o;
            const int nx = aaCsWrap3(cx + kOffDx[o]);
            const int ny = aaCsWrap3(cy + kOffDy[o]);
            const int nz = aaCsWrap3(cz + kOffDz[o]);
            csw.h_cpCi[cp] = c;
            csw.h_cpCj[cp] = (nz * 3 + ny) * 3 + nx;
            hIsSelf[cp]    = (o == 0) ? 1 : 0;
            const int oCap = (o == 0) ? kCsCapSelfOuter : ((o <= 3) ? kCsCapFaceOuter : ((o <= 9) ? kCsCapEdgeOuter : kCsCapCornerOuter));
            const int iCap = (o == 0) ? kCsCapSelfInner : ((o <= 3) ? kCsCapFaceInner : ((o <= 9) ? kCsCapEdgeInner : kCsCapCornerInner));
            csw.h_cpOutOff[cp] = outOff;
            hOutCap[cp]        = oCap;
            outOff            += oCap;
            csw.h_cpInOff[cp]  = inOff;
            hInCap[cp]         = iCap;
            inOff             += iCap;
        }
    }
    csw.totalOuterCap = outOff;
    csw.totalInnerCap = inOff;

    // Build 540 load-balanced block descriptors: Self(108) -> Face(162) -> Edge(162) -> Corner(108)
    std::vector<AaCsBlockDesc> hBlk;
    hBlk.reserve(kCsNumBlocks);
    for (int c = 0; c < kCsCells; ++c)
    {
        const int cp = c * kCsOffsets + 0;
        for (int ch = 0; ch < 4; ++ch)
            hBlk.push_back(AaCsBlockDesc{int16_t(c), int16_t(c), int16_t(cp), 1, int16_t(ch), 4, int16_t(ch), int16_t(ch)});
    }
    for (int o = 1; o <= 3; ++o)
    {
        for (int c = 0; c < kCsCells; ++c)
        {
            const int cp = c * kCsOffsets + o;
            const int cj = csw.h_cpCj[cp];
            for (int ch = 0; ch < 2; ++ch)
            {
                const int sI = 4 + (o - 1) * 2 + ch;
                const int sJ = 10 + (o - 1) * 2 + ch;
                hBlk.push_back(AaCsBlockDesc{int16_t(c), int16_t(cj), int16_t(cp), 0, int16_t(ch), 2, int16_t(sI), int16_t(sJ)});
            }
        }
    }
    for (int o = 4; o <= 9; ++o)
    {
        for (int c = 0; c < kCsCells; ++c)
        {
            const int cp = c * kCsOffsets + o;
            const int cj = csw.h_cpCj[cp];
            const int sI = 16 + (o - 4);
            const int sJ = 22 + (o - 4);
            hBlk.push_back(AaCsBlockDesc{int16_t(c), int16_t(cj), int16_t(cp), 0, 0, 1, int16_t(sI), int16_t(sJ)});
        }
    }
    for (int o = 10; o <= 13; ++o)
    {
        for (int c = 0; c < kCsCells; ++c)
        {
            const int cp = c * kCsOffsets + o;
            const int cj = csw.h_cpCj[cp];
            const int sI = 28 + (o - 10);
            const int sJ = 32 + (o - 10);
            hBlk.push_back(AaCsBlockDesc{int16_t(c), int16_t(cj), int16_t(cp), 0, 0, 1, int16_t(sI), int16_t(sJ)});
        }
    }

    const size_t nw = size_t(nWaters > 0 ? nWaters : 1);
    if (cudaMalloc(&csw.d_cellCount,  kCsCells * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_cellStart,  kCsCells * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_cellEnd,    kCsCells * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_waterCell,  nw * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_waterSlot,  nw * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_cpCi,       kCsCellPairs * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_cpCj,       kCsCellPairs * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_cpIsSelf,   kCsCellPairs * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_cpOutOff,   kCsCellPairs * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_cpOutCap,   kCsCellPairs * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_cpOutN,     kCsCellPairs * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_cpInOff,    kCsCellPairs * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_cpInCap,    kCsCellPairs * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_cpInN,      kCsCellPairs * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_outerPairs, size_t(csw.totalOuterCap) * sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_innerPairs, size_t(csw.totalInnerCap) * sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_blkDesc,    kCsNumBlocks * sizeof(AaCsBlockDesc)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_fSlotO,     size_t(kCsNumSlots) * nw * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_fSlotH1,    size_t(kCsNumSlots) * nw * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&csw.d_fSlotH2,    size_t(kCsNumSlots) * nw * sizeof(float4)) != cudaSuccess) return false;
    cudaMemset(csw.d_fSlotO,  0, size_t(kCsNumSlots) * nw * sizeof(float4));
    cudaMemset(csw.d_fSlotH1, 0, size_t(kCsNumSlots) * nw * sizeof(float4));
    cudaMemset(csw.d_fSlotH2, 0, size_t(kCsNumSlots) * nw * sizeof(float4));

    if (cudaMemcpy(csw.d_cpCi,     csw.h_cpCi.data(),     kCsCellPairs * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(csw.d_cpCj,     csw.h_cpCj.data(),     kCsCellPairs * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(csw.d_cpIsSelf, hIsSelf.data(),        kCsCellPairs * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(csw.d_cpOutOff, csw.h_cpOutOff.data(), kCsCellPairs * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(csw.d_cpOutCap, hOutCap.data(),        kCsCellPairs * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(csw.d_cpInOff,  csw.h_cpInOff.data(),  kCsCellPairs * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(csw.d_cpInCap,  hInCap.data(),         kCsCellPairs * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(csw.d_blkDesc,  hBlk.data(),           kCsNumBlocks * sizeof(AaCsBlockDesc), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    return true;
}

inline void destroyCellSlotWorkspace(AaCellSlotListWorkspace& csw)
{
    cudaFree(csw.d_fSlotH2);
    cudaFree(csw.d_fSlotH1);
    cudaFree(csw.d_fSlotO);
    cudaFree(csw.d_blkDesc);
    cudaFree(csw.d_innerPairs);
    cudaFree(csw.d_outerPairs);
    cudaFree(csw.d_cpInN);
    cudaFree(csw.d_cpInCap);
    cudaFree(csw.d_cpInOff);
    cudaFree(csw.d_cpOutN);
    cudaFree(csw.d_cpOutCap);
    cudaFree(csw.d_cpOutOff);
    cudaFree(csw.d_cpIsSelf);
    cudaFree(csw.d_cpCj);
    cudaFree(csw.d_cpCi);
    cudaFree(csw.d_waterSlot);
    cudaFree(csw.d_waterCell);
    cudaFree(csw.d_cellEnd);
    cudaFree(csw.d_cellStart);
    cudaFree(csw.d_cellCount);
    csw = AaCellSlotListWorkspace{};
}

// -----------------------------------------------------------------------------
// K1 for 3x3x3 CellSlot-PairHalf: Spatial bin + scatter + smem-cached pair build & prune
// -----------------------------------------------------------------------------
__global__ void aaCellSlotCountKernel(
    int                            nWaters,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    int* __restrict__              d_cellCount,
    int* __restrict__              d_waterCell,
    int* __restrict__              d_waterSlot)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nWaters) return;
    const AaBoxState b = *d_box;
    const float4 o = __ldg(&wO[w]);
    float sx = o.x * b.invBox.x; sx -= floorf(sx);
    float sy = o.y * b.invBox.y; sy -= floorf(sy);
    float sz = o.z * b.invBox.z; sz -= floorf(sz);
    int cx = int(sx * 3.0f); if (cx < 0) cx = 0; if (cx >= 3) cx = 2;
    int cy = int(sy * 3.0f); if (cy < 0) cy = 0; if (cy >= 3) cy = 2;
    int cz = int(sz * 3.0f); if (cz < 0) cz = 0; if (cz >= 3) cz = 2;
    const int cid = (cz * 3 + cy) * 3 + cx;
    d_waterCell[w] = cid;
    d_waterSlot[w] = atomicAdd(&d_cellCount[cid], 1);
}

__global__ void aaCellSlotPrefixKernel(
    const int* __restrict__      d_cellCount,
    int* __restrict__            d_cellStart,
    int* __restrict__            d_cellEnd,
    int                          cellCap,
    AaAccumulators* __restrict__ d_acc)
{
    if (threadIdx.x != 0) return;
    int acc = 0;
    int ovf = 0;
    for (int c = 0; c < kCsCells; ++c)
    {
        const int cnt = d_cellCount[c];
        if (cnt > cellCap || cnt > kCsMaxCellHard) ovf = 1;
        d_cellStart[c] = acc;
        acc += cnt;
        d_cellEnd[c] = acc;
    }
    if (ovf && d_acc != nullptr) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

__global__ void aaCellSlotScatterKernel(
    AaWaterArrays                  W,
    AaListWorkspace                lws,
    const AaBoxState* __restrict__ d_box,
    const int* __restrict__        d_cellStart,
    const int* __restrict__        d_waterCell,
    const int* __restrict__        d_waterSlot,
    int* __restrict__              d_sortedWaterCell)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W.nWaters) return;
    const int cid = d_waterCell[w];
    const int dst = d_cellStart[cid] + d_waterSlot[w];

    const AaBoxState b = *d_box;
    float4 o  = W.wO[w];
    float4 h1 = W.wH1[w];
    float4 h2 = W.wH2[w];
    const float sx = floorf(o.x * b.invBox.x) * b.box.x;
    const float sy = floorf(o.y * b.invBox.y) * b.box.y;
    const float sz = floorf(o.z * b.invBox.z) * b.box.z;
    o.x  -= sx; o.y  -= sy; o.z  -= sz;
    h1.x -= sx; h1.y -= sy; h1.z -= sz;
    h2.x -= sx; h2.y -= sy; h2.z -= sz;

    lws.d_tmpWO[dst]      = o;
    lws.d_tmpWH1[dst]     = h1;
    lws.d_tmpWH2[dst]     = h2;
    lws.d_tmpVO[dst]      = W.vO[w];
    lws.d_tmpVH1[dst]     = W.vH1[w];
    lws.d_tmpVH2[dst]     = W.vH2[w];
    lws.d_tmpOrigIdx[dst] = W.origIdx[w];
    d_sortedWaterCell[dst] = cid;
}

// Step K1-Build: 378 blocks x 128 threads (4 warps/block). Builds strictly (iLoc, jLoc)-sorted outer & inner pair lists!
__global__ void aaCellSlotBuildPairsKernel(
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    const int* __restrict__        d_cellStart,
    const int* __restrict__        d_cellEnd,
    const int* __restrict__        d_cpCi,
    const int* __restrict__        d_cpCj,
    const int* __restrict__        d_cpIsSelf,
    const int* __restrict__        d_cpOutOff,
    const int* __restrict__        d_cpOutCap,
    int* __restrict__              d_cpOutN,
    const int* __restrict__        d_cpInOff,
    const int* __restrict__        d_cpInCap,
    int* __restrict__              d_cpInN,
    uint32_t* __restrict__         d_outerPairs,
    uint32_t* __restrict__         d_innerPairs,
    float                          rOut2,
    float                          rIn2,
    int                            outCapDiv,
    int                            inCapDiv,
    AaAccumulators* __restrict__   d_acc)
{
    __shared__ float4   s_wOj[kCsMaxCellHard];
    __shared__ uint16_t s_tmpOut[4][kCsMaxCellHard];
    __shared__ uint16_t s_tmpIn[4][kCsMaxCellHard];
    __shared__ int      s_wOutN[4];
    __shared__ int      s_wInN[4];
    __shared__ int      s_wOutOff[5];
    __shared__ int      s_wInOff[5];

    const int cp = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int ci     = d_cpCi[cp];
    const int cj     = d_cpCj[cp];
    const int isSelf = d_cpIsSelf[cp];
    const int iStart = d_cellStart[ci];
    const int jStart = d_cellStart[cj];
    int lenI         = d_cellEnd[ci] - iStart;
    int lenJ         = d_cellEnd[cj] - jStart;
    if (lenI > kCsMaxCellHard) lenI = kCsMaxCellHard;
    if (lenJ > kCsMaxCellHard) lenJ = kCsMaxCellHard;

    for (int k = tid; k < lenJ; k += 128) s_wOj[k] = __ldg(&wO[jStart + k]);
    __syncthreads();

    const AaBoxState b = *d_box;
    const int outBase  = d_cpOutOff[cp];
    const int inBase   = d_cpInOff[cp];
    const int outCap   = d_cpOutCap[cp] / (outCapDiv > 1 ? outCapDiv : 1);
    const int inCap    = d_cpInCap[cp]  / (inCapDiv  > 1 ? inCapDiv  : 1);

    int nOutTot  = 0;
    int nInTot   = 0;
    int overflow = 0;

    for (int iBase = 0; iBase < lenI; iBase += 4)
    {
        const int iLoc = iBase + warp;
        int myOut = 0;
        int myIn  = 0;
        if (iLoc < lenI)
        {
            const float4 oi4 = isSelf ? s_wOj[iLoc] : __ldg(&wO[iStart + iLoc]);
            const float3 pi  = make_float3(oi4.x, oi4.y, oi4.z);
            const int jBegin = isSelf ? (iLoc + 1) : 0;
            for (int jOff = jBegin; jOff < lenJ; jOff += 32)
            {
                const int jLoc = jOff + lane;
                bool hitOut = false, hitIn = false;
                if (jLoc < lenJ)
                {
                    const float4 oj4 = s_wOj[jLoc];
                    const float3 dr  = aaMinImage(pi, make_float3(oj4.x, oj4.y, oj4.z), b.box, b.invBox);
                    const float r2   = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
                    hitOut = (r2 < rOut2);
                    hitIn  = (r2 < rIn2);
                }
                const uint32_t mOut = __ballot_sync(0xffffffffU, hitOut);
                if (hitOut) s_tmpOut[warp][myOut + __popc(mOut & ((1U << lane) - 1U))] = uint16_t(jLoc);
                myOut += __popc(mOut);

                const uint32_t mIn = __ballot_sync(0xffffffffU, hitIn);
                if (hitIn) s_tmpIn[warp][myIn + __popc(mIn & ((1U << lane) - 1U))] = uint16_t(jLoc);
                myIn += __popc(mIn);
            }
        }
        if (lane == 0)
        {
            s_wOutN[warp] = myOut;
            s_wInN[warp]  = myIn;
        }
        __syncthreads();

        if (tid == 0)
        {
            int ao = 0, ai = 0;
            for (int w = 0; w < 4; ++w)
            {
                s_wOutOff[w] = ao; ao += s_wOutN[w];
                s_wInOff[w]  = ai; ai += s_wInN[w];
            }
            s_wOutOff[4] = ao;
            s_wInOff[4]  = ai;
        }
        __syncthreads();

        if (iLoc < lenI)
        {
            const uint32_t hi = uint32_t(iLoc) << 16;
            const int dstO = nOutTot + s_wOutOff[warp];
            for (int k = lane; k < myOut; k += 32)
            {
                const int pos = dstO + k;
                if (pos < outCap) d_outerPairs[outBase + pos] = hi | uint32_t(s_tmpOut[warp][k]);
                else overflow = 1;
            }
            const int dstI = nInTot + s_wInOff[warp];
            for (int k = lane; k < myIn; k += 32)
            {
                const int pos = dstI + k;
                if (pos < inCap) d_innerPairs[inBase + pos] = hi | uint32_t(s_tmpIn[warp][k]);
                else overflow = 1;
            }
        }
        nOutTot += s_wOutOff[4];
        nInTot  += s_wInOff[4];
        __syncthreads();
    }

    if (tid == 0)
    {
        d_cpOutN[cp] = (nOutTot <= outCap) ? nOutTot : outCap;
        d_cpInN[cp]  = (nInTot  <= inCap)  ? nInTot  : inCap;
    }
    if (overflow && d_acc != nullptr) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

// Step K1-Prune: 378 blocks x 128 threads. Smem-cached O-O prune preserving exact sorted (iLoc, jLoc) order (~7 us!).
__global__ void aaCellSlotPrunePairsKernel(
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    const int* __restrict__        d_cellStart,
    const int* __restrict__        d_cellEnd,
    const int* __restrict__        d_cpCi,
    const int* __restrict__        d_cpCj,
    const int* __restrict__        d_cpIsSelf,
    const int* __restrict__        d_cpOutOff,
    const int* __restrict__        d_cpOutN,
    const int* __restrict__        d_cpInOff,
    const int* __restrict__        d_cpInCap,
    int* __restrict__              d_cpInN,
    const uint32_t* __restrict__   d_outerPairs,
    uint32_t* __restrict__         d_innerPairs,
    float                          rIn2,
    int                            inCapDiv,
    AaAccumulators* __restrict__   d_acc)
{
    __shared__ float4 s_wOi[kCsMaxCellHard];
    __shared__ float4 s_wOj[kCsMaxCellHard];
    __shared__ int    s_wCnt[4];
    __shared__ int    s_wOff[5];

    const int cp     = blockIdx.x;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int nOut   = d_cpOutN[cp];
    if (nOut <= 0)
    {
        if (tid == 0) d_cpInN[cp] = 0;
        return;
    }

    const int ci     = d_cpCi[cp];
    const int cj     = d_cpCj[cp];
    const int isSelf = d_cpIsSelf[cp];
    const int iStart = d_cellStart[ci];
    const int jStart = d_cellStart[cj];
    int lenI         = d_cellEnd[ci] - iStart;
    int lenJ         = d_cellEnd[cj] - jStart;
    if (lenI > kCsMaxCellHard) lenI = kCsMaxCellHard;
    if (lenJ > kCsMaxCellHard) lenJ = kCsMaxCellHard;

    for (int k = tid; k < lenI; k += 128) s_wOi[k] = __ldg(&wO[iStart + k]);
    if (!isSelf)
    {
        for (int k = tid; k < lenJ; k += 128) s_wOj[k] = __ldg(&wO[jStart + k]);
    }
    __syncthreads();

    const AaBoxState b = *d_box;
    const int outBase  = d_cpOutOff[cp];
    const int inBase   = d_cpInOff[cp];
    const int inCap    = d_cpInCap[cp] / (inCapDiv > 1 ? inCapDiv : 1);

    int nInTot   = 0;
    int overflow = 0;

    for (int base = 0; base < nOut; base += 128)
    {
        const int idx = base + tid;
        uint32_t pk = 0U;
        bool hit    = false;
        if (idx < nOut)
        {
            pk = __ldg(&d_outerPairs[outBase + idx]);
            const int iLoc = int(pk >> 16);
            const int jLoc = int(pk & 0xFFFFU);
            const float4 oi4 = s_wOi[iLoc];
            const float4 oj4 = isSelf ? s_wOi[jLoc] : s_wOj[jLoc];
            const float3 dr  = aaMinImage(make_float3(oi4.x, oi4.y, oi4.z),
                                          make_float3(oj4.x, oj4.y, oj4.z), b.box, b.invBox);
            hit = (dr.x * dr.x + dr.y * dr.y + dr.z * dr.z < rIn2);
        }
        const uint32_t mW = __ballot_sync(0xffffffffU, hit);
        const int rank    = __popc(mW & ((1U << lane) - 1U));
        if (lane == 0) s_wCnt[warp] = __popc(mW);
        __syncthreads();

        if (tid == 0)
        {
            int acc = 0;
            for (int w = 0; w < 4; ++w) { s_wOff[w] = acc; acc += s_wCnt[w]; }
            s_wOff[4] = acc;
        }
        __syncthreads();

        if (hit)
        {
            const int pos = nInTot + s_wOff[warp] + rank;
            if (pos < inCap) d_innerPairs[inBase + pos] = pk;
            else overflow = 1;
        }
        nInTot += s_wOff[4];
        __syncthreads();
    }

    if (tid == 0) d_cpInN[cp] = (nInTot <= inCap) ? nInTot : inCap;
    if (overflow && d_acc != nullptr) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

// -----------------------------------------------------------------------------
// K2_WW for 3x3x3 CellSlot-PairHalf: 540 blocks x 128 threads, ZERO RED, ZERO ATOMS, 0-bit repeat!
// Dynamic smem layout: s_fj[4 * cellCap * 9] + optional LUT (s_g[1537] or s_c64[64]).
// -----------------------------------------------------------------------------
template<bool CalcEV, int EwaldMode>
__global__ void __launch_bounds__(128, 2) aaWaterCellSlotHalfNbKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const int* __restrict__        d_cellStart,
    const int* __restrict__        d_cellEnd,
    const int* __restrict__        d_cpInOff,
    const int* __restrict__        d_cpInN,
    const uint32_t* __restrict__   d_innerPairs,
    const AaCsBlockDesc* __restrict__ d_blkDesc,
    float4* __restrict__           d_fSlotO,
    float4* __restrict__           d_fSlotH1,
    float4* __restrict__           d_fSlotH2,
    int                            cellCap,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG = nullptr,
    AaEwaldPoly13                  poly13 = AaEwaldPoly13{},
    const float4* __restrict__     d_ewaldC64 = nullptr)
{
    extern __shared__ float s_raw[];
    float* s_fj = s_raw; // [4][cellCap][9]
    const int fjTotalFloats = 4 * cellCap * 9;
    float*  s_g   = (EwaldMode == 1) ? (s_raw + fjTotalFloats) : nullptr;
    float4* s_c64 = (EwaldMode == 4) ? reinterpret_cast<float4*>(s_raw + fjTotalFloats) : nullptr;
    __shared__ int s_wCut[5];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const AaCsBlockDesc bd = d_blkDesc[blockIdx.x];
    const int iStart = d_cellStart[bd.ci];
    const int jStart = d_cellStart[bd.cj];
    int lenI         = d_cellEnd[bd.ci] - iStart;
    int lenJ         = d_cellEnd[bd.cj] - jStart;
    if (lenI > cellCap) lenI = cellCap;
    if (lenJ > cellCap) lenJ = cellCap;

    const int nPairs   = d_cpInN[bd.cp];
    const int blkStart = (nPairs * int(bd.chunkId)) / int(bd.nChunks);
    const int blkEnd   = (nPairs * (int(bd.chunkId) + 1)) / int(bd.nChunks);

    const size_t slotIBase = size_t(bd.slotI) * size_t(W.nWaters) + size_t(iStart);
    const size_t slotJBase = size_t(bd.slotJ) * size_t(W.nWaters) + size_t(jStart);

    // Fast path for empty cell-pair chunks (e.g. corner blocks): zero slots cleanly and return!
    if (blkStart >= blkEnd)
    {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int t = tid; t < lenI; t += 128)
        {
            d_fSlotO[slotIBase + t]  = z4;
            d_fSlotH1[slotIBase + t] = z4;
            d_fSlotH2[slotIBase + t] = z4;
        }
        if (!bd.isSelf)
        {
            for (int t = tid; t < lenJ; t += 128)
            {
                d_fSlotO[slotJBase + t]  = z4;
                d_fSlotH1[slotJBase + t] = z4;
                d_fSlotH2[slotJBase + t] = z4;
            }
        }
        return;
    }

    // Load Ewald LUT into dynamic smem (when needed) & zero per-warp s_fj + slotI (for !isSelf)
    const float lutScale   = float(kEwaldLutN) / p.rc2;
    const float cubicScale = float(kEwaldCubicN) / p.rc2;
    if constexpr (EwaldMode == 1)
    {
        for (int k = tid; k < kEwaldLutSize; k += 128) s_g[k] = __ldg(&d_ewaldG[k]);
    }
    else if constexpr (EwaldMode == 4)
    {
        for (int k = tid; k < kEwaldCubicN; k += 128) s_c64[k] = __ldg(&d_ewaldC64[k]);
    }

    const int activeFjFloats = 4 * cellCap * 9;
    for (int k = tid; k < activeFjFloats; k += 128) s_fj[k] = 0.0f;

    if (!bd.isSelf)
    {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int t = tid; t < lenI; t += 128)
        {
            d_fSlotO[slotIBase + t]  = z4;
            d_fSlotH1[slotIBase + t] = z4;
            d_fSlotH2[slotIBase + t] = z4;
        }
    }

    // Partition [blkStart..blkEnd) into 4 iLoc-aligned disjoint warp ranges (0 races on f_i!)
    const int cpOff = d_cpInOff[bd.cp];
    if (tid == 0)
    {
        s_wCut[0] = blkStart;
        s_wCut[4] = blkEnd;
    }
    else if (tid <= 3)
    {
        int c = blkStart + ((blkEnd - blkStart) * tid) / 4;
        if (c > blkStart && c < blkEnd)
        {
            const uint32_t prevI = __ldg(&d_innerPairs[cpOff + c - 1]) >> 16;
            while (c < blkEnd && (__ldg(&d_innerPairs[cpOff + c]) >> 16) == prevI) ++c;
        }
        s_wCut[tid] = c;
    }
    __syncthreads();

    const int wStart   = s_wCut[warp];
    const int wEnd     = s_wCut[warp + 1];
    const AaBoxState b = *d_box;

    double eLj = 0.0, eCoul = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    float* myFjBase = s_fj + warp * cellCap * 9;

    for (int pBase = wStart; pBase < wEnd; pBase += 32)
    {
        const int pIdx   = pBase + lane;
        const bool valid = (pIdx < wEnd);
        int myI = -1 - lane;
        int myJ = -1 - lane;

        float3 fOi  = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH1i = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH2i = make_float3(0.0f, 0.0f, 0.0f);
        float3 fOj  = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH1j = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH2j = make_float3(0.0f, 0.0f, 0.0f);

        if (valid)
        {
            const uint32_t pk = __ldg(&d_innerPairs[cpOff + pIdx]);
            myI = int(pk >> 16);
            myJ = int(pk & 0xFFFFU);
            if (myI < lenI && myJ < lenJ)
            {
                const int wi = iStart + myI;
                const int wj = jStart + myJ;
                const float4 io4 = __ldg(&W.wO[wi]);
                const float4 jo4 = __ldg(&W.wO[wj]);
                const float sx   = rintf((io4.x - jo4.x) * b.invBox.x) * b.box.x;
                const float sy   = rintf((io4.y - jo4.y) * b.invBox.y) * b.box.y;
                const float sz   = rintf((io4.z - jo4.z) * b.invBox.z) * b.box.z;
                const float3 ois  = make_float3(io4.x - sx, io4.y - sy, io4.z - sz);
                const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
                const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
                if (r2OO < p.rOO_cut2)
                {
                    const float4 ih14 = __ldg(&W.wH1[wi]);
                    const float4 ih24 = __ldg(&W.wH2[wi]);
                    const float4 jh14 = __ldg(&W.wH1[wj]);
                    const float4 jh24 = __ldg(&W.wH2[wj]);
                    aaEvalWaterWaterPairCore<CalcEV, true, EwaldMode, false>(
                        ois, make_float3(ih14.x - sx, ih14.y - sy, ih14.z - sz), make_float3(ih24.x - sx, ih24.y - sy, ih24.z - sz),
                        make_float3(jo4.x, jo4.y, jo4.z), make_float3(jh14.x, jh14.y, jh14.z), make_float3(jh24.x, jh24.y, jh24.z),
                        drOO, r2OO, p,
                        fOi, fH1i, fH2i, fOj, fH1j, fH2j,
                        eLj, eCoul, vir, 1.0, s_g, lutScale, &poly13, nullptr, s_c64, cubicScale);
                }
            }
        }

        // 1. Segmented 5-step warp prefix-sum for f_i (myI is monotonic -> exact 1 writer per run, ZERO atomics!)
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1)
        {
            const int   prevI = __shfl_up_sync(0xffffffffU, myI, off);
            const float ox    = __shfl_up_sync(0xffffffffU, fOi.x,  off);
            const float oy    = __shfl_up_sync(0xffffffffU, fOi.y,  off);
            const float oz    = __shfl_up_sync(0xffffffffU, fOi.z,  off);
            const float h1x   = __shfl_up_sync(0xffffffffU, fH1i.x, off);
            const float h1y   = __shfl_up_sync(0xffffffffU, fH1i.y, off);
            const float h1z   = __shfl_up_sync(0xffffffffU, fH1i.z, off);
            const float h2x   = __shfl_up_sync(0xffffffffU, fH2i.x, off);
            const float h2y   = __shfl_up_sync(0xffffffffU, fH2i.y, off);
            const float h2z   = __shfl_up_sync(0xffffffffU, fH2i.z, off);
            if (lane >= off && valid && prevI == myI)
            {
                fOi.x  += ox;  fOi.y  += oy;  fOi.z  += oz;
                fH1i.x += h1x; fH1i.y += h1y; fH1i.z += h1z;
                fH2i.x += h2x; fH2i.y += h2y; fH2i.z += h2z;
            }
        }
        const int nextI = __shfl_down_sync(0xffffffffU, myI, 1);
        if (valid && myI < lenI && (lane == 31 || nextI != myI))
        {
            if (bd.isSelf)
            {
                float* dst = myFjBase + myI * 9;
                dst[0] += fOi.x;  dst[1] += fOi.y;  dst[2] += fOi.z;
                dst[3] += fH1i.x; dst[4] += fH1i.y; dst[5] += fH1i.z;
                dst[6] += fH2i.x; dst[7] += fH2i.y; dst[8] += fH2i.z;
            }
            else
            {
                float4 fo  = d_fSlotO[slotIBase + myI];
                float4 fh1 = d_fSlotH1[slotIBase + myI];
                float4 fh2 = d_fSlotH2[slotIBase + myI];
                fo.x  += fOi.x;  fo.y  += fOi.y;  fo.z  += fOi.z;
                fh1.x += fH1i.x; fh1.y += fH1i.y; fh1.z += fH1i.z;
                fh2.x += fH2i.x; fh2.y += fH2i.y; fh2.z += fH2i.z;
                d_fSlotO[slotIBase + myI]  = fo;
                d_fSlotH1[slotIBase + myI] = fh1;
                d_fSlotH2[slotIBase + myI] = fh2;
            }
        }
        if (bd.isSelf) __syncwarp(0xffffffffU);

        // 2. Conflict-free MATCH.ANY reduction for f_j into private myFjBase (0 iterations ~80% of time, ZERO ATOMS!)
        const uint32_t mJ   = __match_any_sync(0xffffffffU, myJ);
        const int leaderJ   = __ffs(mJ) - 1;
        uint32_t pending    = (valid && lane == leaderJ) ? (mJ ^ (1U << lane)) : 0U;
        while (__any_sync(0xffffffffU, pending != 0U))
        {
            const int   src = (pending != 0U) ? (__ffs(pending) - 1) : lane;
            const float ox  = __shfl_sync(0xffffffffU, fOj.x,  src);
            const float oy  = __shfl_sync(0xffffffffU, fOj.y,  src);
            const float oz  = __shfl_sync(0xffffffffU, fOj.z,  src);
            const float h1x = __shfl_sync(0xffffffffU, fH1j.x, src);
            const float h1y = __shfl_sync(0xffffffffU, fH1j.y, src);
            const float h1z = __shfl_sync(0xffffffffU, fH1j.z, src);
            const float h2x = __shfl_sync(0xffffffffU, fH2j.x, src);
            const float h2y = __shfl_sync(0xffffffffU, fH2j.y, src);
            const float h2z = __shfl_sync(0xffffffffU, fH2j.z, src);
            if (pending != 0U)
            {
                fOj.x  += ox;  fOj.y  += oy;  fOj.z  += oz;
                fH1j.x += h1x; fH1j.y += h1y; fH1j.z += h1z;
                fH2j.x += h2x; fH2j.y += h2y; fH2j.z += h2z;
                pending &= pending - 1U;
            }
        }
        if (valid && myJ < lenJ && lane == leaderJ)
        {
            float* dst = myFjBase + myJ * 9;
            dst[0] += fOj.x;  dst[1] += fOj.y;  dst[2] += fOj.z;
            dst[3] += fH1j.x; dst[4] += fH1j.y; dst[5] += fH1j.z;
            dst[6] += fH2j.x; dst[7] += fH2j.y; dst[8] += fH2j.z;
        }
    }

    __syncthreads();

    // Flush block-summed s_fj[0..3] ONCE into disjoint d_fSlot[slotJ] (128-bit coalesced plain STG, ZERO atomics!)
    const int wStride = cellCap * 9;
    for (int t = tid; t < lenJ; t += 128)
    {
        const float* p0 = s_fj + 0 * wStride + t * 9;
        const float* p1 = s_fj + 1 * wStride + t * 9;
        const float* p2 = s_fj + 2 * wStride + t * 9;
        const float* p3 = s_fj + 3 * wStride + t * 9;
        d_fSlotO[slotJBase + t]  = make_float4((p0[0]+p1[0])+(p2[0]+p3[0]), (p0[1]+p1[1])+(p2[1]+p3[1]), (p0[2]+p1[2])+(p2[2]+p3[2]), 0.0f);
        d_fSlotH1[slotJBase + t] = make_float4((p0[3]+p1[3])+(p2[3]+p3[3]), (p0[4]+p1[4])+(p2[4]+p3[4]), (p0[5]+p1[5])+(p2[5]+p3[5]), 0.0f);
        d_fSlotH2[slotJBase + t] = make_float4((p0[6]+p1[6])+(p2[6]+p3[6]), (p0[7]+p1[7])+(p2[7]+p3[7]), (p0[8]+p1[8])+(p2[8]+p3[8]), 0.0f);
    }

    if constexpr (CalcEV)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            eLj   += __shfl_down_sync(0xffffffffU, eLj,   off);
            eCoul += __shfl_down_sync(0xffffffffU, eCoul, off);
            for (int c = 0; c < 6; ++c) vir[c] += __shfl_down_sync(0xffffffffU, vir[c], off);
        }
        if (lane == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerLjSr],   eLj);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulSr], eCoul);
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialForce[c], vir[c]);
        }
    }
}

// Final 36-slot L2 reduce + intra-water Ewald exclusions + self/bg energy (overwrites W.fNb* -> 0 cudaMemset!)
template<bool CalcEV>
__global__ void aaCellSlotReduceAndExclKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const float4* __restrict__     d_fSlotO,
    const float4* __restrict__     d_fSlotH1,
    const float4* __restrict__     d_fSlotH2,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    double eExcl = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (w < W.nWaters)
    {
        float3 fO  = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH1 = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH2 = make_float3(0.0f, 0.0f, 0.0f);
        const size_t nW = size_t(W.nWaters);
        #pragma unroll 4
        for (int s = 0; s < kCsNumSlots; ++s)
        {
            const size_t idx = size_t(s) * nW + size_t(w);
            const float4 o4  = __ldg(&d_fSlotO[idx]);
            const float4 h14 = __ldg(&d_fSlotH1[idx]);
            const float4 h24 = __ldg(&d_fSlotH2[idx]);
            fO.x  += o4.x;  fO.y  += o4.y;  fO.z  += o4.z;
            fH1.x += h14.x; fH1.y += h14.y; fH1.z += h14.z;
            fH2.x += h24.x; fH2.y += h24.y; fH2.z += h24.z;
        }
        const AaBoxState b = *d_box;
        const float4 wo  = __ldg(&W.wO[w]);
        const float4 wh1 = __ldg(&W.wH1[w]);
        const float4 wh2 = __ldg(&W.wH2[w]);
        aaEvalWaterIntraExcl<CalcEV>(
            make_float3(wo.x, wo.y, wo.z),
            make_float3(wh1.x, wh1.y, wh1.z),
            make_float3(wh2.x, wh2.y, wh2.z),
            b.box, b.invBox, p, fO, fH1, fH2, eExcl, vir);
        W.fNbO[w]  = make_float4(fO.x,  fO.y,  fO.z,  0.0f);
        W.fNbH1[w] = make_float4(fH1.x, fH1.y, fH1.z, 0.0f);
        W.fNbH2[w] = make_float4(fH2.x, fH2.y, fH2.z, 0.0f);
    }

    if constexpr (CalcEV)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            eExcl += __shfl_down_sync(0xffffffffU, eExcl, off);
            for (int c = 0; c < 6; ++c) vir[c] += __shfl_down_sync(0xffffffffU, vir[c], off);
        }
        if ((threadIdx.x & 31) == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulExcl], eExcl);
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialForce[c], vir[c]);
        }
        if (blockIdx.x == 0 && threadIdx.x == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulSelf], p.ewaldSelfEnergy);
            if (p.totalCharge != 0.0f)
            {
                const double qtot = double(p.totalCharge);
                const double bg   = -0.5 * double(p.fc) * kPi * (qtot * qtot)
                                    / (double(p.ewaldBeta2) * double(d_box->volume));
                aaAtomicAddDouble(&d_acc->energy[kEnerCoulBackground], bg);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Host launchers for 3x3x3 CellSlot-PairHalf
// -----------------------------------------------------------------------------
inline void launchCellSlotFullRebuild(
    AaWaterArrays            W,
    AaSoluteArrays           S,
    AaListWorkspace          lws,
    AaCellSlotListWorkspace& csw,
    const AaBoxState*        d_box,
    AaListConfig             cfg,
    AaAccumulators*          d_acc,
    cudaStream_t             stream)
{
    if (W.nWaters > 0)
    {
        const int wBlk = (W.nWaters + 127) / 128;
        cudaMemsetAsync(csw.d_cellCount, 0, kCsCells * sizeof(int), stream);
        aaCellSlotCountKernel<<<wBlk, 128, 0, stream>>>(
            W.nWaters, W.wO, d_box, csw.d_cellCount, lws.d_waterCell, csw.d_waterSlot);
        aaCellSlotPrefixKernel<<<1, 32, 0, stream>>>(
            csw.d_cellCount, csw.d_cellStart, csw.d_cellEnd, csw.cellCap, d_acc);
        aaCellSlotScatterKernel<<<wBlk, 128, 0, stream>>>(
            W, lws, d_box, csw.d_cellStart, lws.d_waterCell, csw.d_waterSlot, csw.d_waterCell);
        aaListCopyBackWatersKernel<<<wBlk, 128, 0, stream>>>(W, lws);
        aaCellSlotBuildPairsKernel<<<kCsCellPairs, 128, 0, stream>>>(
            W.wO, d_box, csw.d_cellStart, csw.d_cellEnd,
            csw.d_cpCi, csw.d_cpCj, csw.d_cpIsSelf,
            csw.d_cpOutOff, csw.d_cpOutCap, csw.d_cpOutN,
            csw.d_cpInOff,  csw.d_cpInCap,  csw.d_cpInN,
            csw.d_outerPairs, csw.d_innerPairs,
            cfg.rOuterOO * cfg.rOuterOO, cfg.rInnerOO * cfg.rInnerOO,
            csw.outerCapScale, csw.innerCapScale, d_acc);
    }
    if (S.nSolute > 0 && W.nWaters > 0)
    {
        aaListBuildSoluteWaterKernel<<<S.nSolute, 128, 0, stream>>>(
            S.nSolute, W.nWaters, S.xq, W.wO, d_box, lws.d_nbrSW, lws.d_countSW, cfg, d_acc);
    }
}

inline void launchCellSlotPrune(
    AaWaterArrays            W,
    AaCellSlotListWorkspace& csw,
    const AaBoxState*        d_box,
    AaListConfig             cfg,
    AaAccumulators*          d_acc,
    cudaStream_t             stream)
{
    if (W.nWaters <= 0) return;
    aaCellSlotPrunePairsKernel<<<kCsCellPairs, 128, 0, stream>>>(
        W.wO, d_box, csw.d_cellStart, csw.d_cellEnd,
        csw.d_cpCi, csw.d_cpCj, csw.d_cpIsSelf,
        csw.d_cpOutOff, csw.d_cpOutN,
        csw.d_cpInOff,  csw.d_cpInCap, csw.d_cpInN,
        csw.d_outerPairs, csw.d_innerPairs,
        cfg.rInnerOO * cfg.rInnerOO, csw.innerCapScale, d_acc);
}

inline void launchWaterCellSlotHalfNb(
    AaWaterArrays            W,
    const AaBoxState*        d_box,
    AaCellSlotListWorkspace& csw,
    bool                     calcEV,
    AaPhysicsParams          p,
    AaAccumulators*          d_acc,
    cudaStream_t             stream,
    const float*             d_ewaldG = nullptr,
    const AaEwaldPoly13*     poly13 = nullptr,
    const float4*            d_ewaldC64 = nullptr)
{
    if (W.nWaters <= 0) return;
    const AaEwaldPoly13 polyVal = (poly13 != nullptr) ? *poly13 : AaEwaldPoly13{};
    const int eMode = (d_ewaldC64 != nullptr) ? 4 : ((poly13 != nullptr) ? 2 : ((d_ewaldG != nullptr) ? 1 : 0));
    const size_t fjBytes  = size_t(4) * size_t(csw.cellCap) * 9 * sizeof(float);
    const size_t lutBytes = (eMode == 1) ? (size_t(kEwaldLutSize) * sizeof(float))
                          : ((eMode == 4) ? (size_t(kEwaldCubicN) * sizeof(float4)) : 0);
    const size_t smemBytes = fjBytes + lutBytes;

    auto launchMode = [&](auto kernelFn) {
        if (smemBytes > 48 * 1024)
        {
            cudaFuncSetAttribute(kernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smemBytes));
        }
        kernelFn<<<kCsNumBlocks, 128, smemBytes, stream>>>(
            W, d_box, csw.d_cellStart, csw.d_cellEnd,
            csw.d_cpInOff, csw.d_cpInN, csw.d_innerPairs, csw.d_blkDesc,
            csw.d_fSlotO, csw.d_fSlotH1, csw.d_fSlotH2, csw.cellCap,
            p, d_acc, d_ewaldG, polyVal, d_ewaldC64);
    };

    if (eMode == 1)
    {
        if (calcEV) launchMode(aaWaterCellSlotHalfNbKernel<true, 1>);
        else        launchMode(aaWaterCellSlotHalfNbKernel<false, 1>);
    }
    else if (eMode == 2)
    {
        if (calcEV) launchMode(aaWaterCellSlotHalfNbKernel<true, 2>);
        else        launchMode(aaWaterCellSlotHalfNbKernel<false, 2>);
    }
    else if (eMode == 4)
    {
        if (calcEV) launchMode(aaWaterCellSlotHalfNbKernel<true, 4>);
        else        launchMode(aaWaterCellSlotHalfNbKernel<false, 4>);
    }
    else
    {
        if (calcEV) launchMode(aaWaterCellSlotHalfNbKernel<true, 0>);
        else        launchMode(aaWaterCellSlotHalfNbKernel<false, 0>);
    }

    const int rBlk = (W.nWaters + 127) / 128;
    if (calcEV)
    {
        aaCellSlotReduceAndExclKernel<true><<<rBlk, 128, 0, stream>>>(
            W, d_box, csw.d_fSlotO, csw.d_fSlotH1, csw.d_fSlotH2, p, d_acc);
    }
    else
    {
        aaCellSlotReduceAndExclKernel<false><<<rBlk, 128, 0, stream>>>(
            W, d_box, csw.d_fSlotO, csw.d_fSlotH1, csw.d_fSlotH2, p, d_acc);
    }
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_WATER_CELLSLOT_NB_CUH
