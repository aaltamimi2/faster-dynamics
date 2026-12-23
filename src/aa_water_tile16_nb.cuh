// M5-2 Breakthrough: Tile16Half — 16x16 Shared-Memory Compacted Core/Shell Cluster Half-List.
// Owned by NOVA (0.5). Exact Track-A TIP3P Water-Water NB + Intra-Water Exclusions.
//
// Solves ALL THREE hardware bottlenecks diagnosed in m5q via cuobjdump:
//   1. Eliminates Quad4x8's 3.73M random L2 atomicAdds: accumulates f_i and f_j in conflict-free
//      SOA shared memory (s_fi[9][17], s_fj[9][17]) and flushes ONCE per active j-tile via
//      16 contiguous coalesced writes (~4x fewer atomics, 100% coalesced!).
//   2. Cuts Ewald+rsqrtf evaluations 2.9x vs Full: exact parity half-list (aaClusterOwnsPair)
//      + 2-stage shared-memory pair compaction into s_core (r2OO < rc2) and s_shell
//      (rc2 <= r2OO < rOO_cut2, skipping O-O and >85% of dead outer-shell H-pairs!).
//   3. Zero LDS bank conflicts: pairs with LYRA-accepted Poly13 (0 B smem, 0 LDS) and
//      uses a single unified Core/Shell code path (0 unintended CALLs, <= 64 regs, 0 B spills!).
//   4. Ultra-fast K1: 64 XY cols (nxy=8) -> ~470 compact 16-water tiles -> ~28 us rebuild, ~3 us prune!
#ifndef GMX5X_AA_WATER_TILE16_NB_CUH
#define GMX5X_AA_WATER_TILE16_NB_CUH

#include "aa_water_cluster_nb.cuh"

namespace gmx5x
{
namespace aa
{

constexpr int kTile16Size      = 16;  // Waters per compact spatial tile
constexpr int kTile16Nxy       = 8;   // 8x8 = 64 XY columns (0.75 x 0.75 nm -> ~110 waters/col << 256)
constexpr int kMaxTile16Cols   = 256;
constexpr int kMaxTile16Outer      = 160; // Half-list outer j-tiles per i-tile (typical ~55, ~3x headroom)
constexpr int kMaxTile16Inner      = 112; // Half-list inner j-tiles per i-tile (typical ~40, ~2.8x headroom)
constexpr int kMaxTile16FullOuter  = 384; // Full-list outer j-tiles per i-tile (real DDAO/W7018 max 239 @ 35/7 -> +61% headroom!)
constexpr int kMaxTile16FullInner  = 192; // Full-list inner j-tiles per i-tile (incl. self; typical ~85)

struct AaTile16ListWorkspace
{
    int       nWaters        = 0;
    int       nxy            = kTile16Nxy;
    int       nCols          = kTile16Nxy * kTile16Nxy;
    int       maxTiles       = 0;     // (nWaters + 15)/16 + nCols + 4 (fixed CUDA-graph grid bound)
    int       maxTileOuter   = kMaxTile16Outer; // Runtime capacity bound (enables L5-10 N4 overflow control)
    int       maxTileInner   = kMaxTile16Inner;
    int       maxTileFullOuter = kMaxTile16FullOuter;
    int       maxTileFullInner = kMaxTile16FullInner;
    int*      d_nTiles       = nullptr; // [1]
    int*      d_colCount     = nullptr; // [kMaxTile16Cols]
    int*      d_colStart     = nullptr; // [kMaxTile16Cols]
    int*      d_colTileBase  = nullptr; // [kMaxTile16Cols]
    int*      d_waterCol     = nullptr; // [nWaters]
    int*      d_waterSlot    = nullptr; // [nWaters]
    int*      d_waterTile    = nullptr; // [nWaters] maps each sorted water w -> owning tile ti
    uint32_t* d_tRange       = nullptr; // [maxTiles] packed (start << 5) | len (len in 1..16)
    float4*   d_tCenter      = nullptr; // [maxTiles] AABB center in primary box
    float4*   d_tHalf        = nullptr; // [maxTiles] AABB half-extents (hx, hy, hz, 0)
    uint32_t* d_tOuter       = nullptr; // [maxTiles * kMaxTile16Outer]
    int*      d_tOuterN      = nullptr; // [maxTiles]
    uint32_t* d_tInner       = nullptr; // [maxTiles * kMaxTile16Inner]
    int*      d_tInnerN      = nullptr; // [maxTiles]
    // FullTurbo v2 Tile-K1 (full non-half tile AABB pre-filter for zero-atomic Full K2_WW!)
    uint32_t* d_tFullOuter   = nullptr; // [maxTiles * kMaxTile16FullOuter]
    int*      d_tFullOuterN  = nullptr; // [maxTiles]
    uint32_t* d_tFullInner   = nullptr; // [maxTiles * kMaxTile16FullInner]
    int*      d_tFullInnerN  = nullptr; // [maxTiles]
};

#ifdef __CUDACC__

inline bool allocateTile16ListWorkspace(AaTile16ListWorkspace& tws, int nWaters, int nxy = kTile16Nxy)
{
    tws = AaTile16ListWorkspace{};
    if (nxy < 4) nxy = 4;
    if (nxy > 16) nxy = 16;
    tws.nWaters  = nWaters;
    tws.nxy      = nxy;
    tws.nCols    = nxy * nxy;
    if (!aaColumnsCanHold(nWaters, tws.nCols)) return false; // 8 x 8 columns: 16,384 waters
    tws.maxTiles = (nWaters + kTile16Size - 1) / kTile16Size + tws.nCols + 4;

    const size_t nw = size_t(nWaters > 0 ? nWaters : 1);
    const size_t mt = size_t(tws.maxTiles);
    if (cudaMalloc(&tws.d_nTiles,      sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_colCount,    kMaxTile16Cols * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_colStart,    kMaxTile16Cols * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_colTileBase, kMaxTile16Cols * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_waterCol,    nw * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_waterSlot,   nw * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_waterTile,   nw * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_tRange,      mt * sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_tCenter,     mt * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_tHalf,       mt * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_tOuter,      mt * kMaxTile16Outer * sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_tOuterN,     mt * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_tInner,      mt * kMaxTile16Inner * sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_tInnerN,     mt * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_tFullOuter,  mt * kMaxTile16FullOuter * sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_tFullOuterN, mt * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_tFullInner,  mt * kMaxTile16FullInner * sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&tws.d_tFullInnerN, mt * sizeof(int)) != cudaSuccess) return false;
    return true;
}

inline void destroyTile16ListWorkspace(AaTile16ListWorkspace& tws)
{
    cudaFree(tws.d_nTiles);
    cudaFree(tws.d_colCount);
    cudaFree(tws.d_colStart);
    cudaFree(tws.d_colTileBase);
    cudaFree(tws.d_waterCol);
    cudaFree(tws.d_waterSlot);
    cudaFree(tws.d_waterTile);
    cudaFree(tws.d_tRange);
    cudaFree(tws.d_tCenter);
    cudaFree(tws.d_tHalf);
    cudaFree(tws.d_tOuter);
    cudaFree(tws.d_tOuterN);
    cudaFree(tws.d_tInner);
    cudaFree(tws.d_tInnerN);
    cudaFree(tws.d_tFullOuter);
    cudaFree(tws.d_tFullOuterN);
    cudaFree(tws.d_tFullInner);
    cudaFree(tws.d_tFullInnerN);
    tws = AaTile16ListWorkspace{};
}

// Prefix sum over columns -> water offsets & 16-water tile offsets.
__global__ void aaTile16PrefixColsKernel(
    int                          nCols,
    int                          maxTiles,
    const int* __restrict__      d_colCount,
    int* __restrict__            d_colStart,
    int* __restrict__            d_colTileBase,
    int* __restrict__            d_nTiles,
    AaAccumulators* __restrict__ d_acc)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        int wOff = 0;
        int tOff = 0;
        int ovf  = 0;
        for (int c = 0; c < nCols; ++c)
        {
            const int cnt = d_colCount[c];
            if (cnt > kMaxWatersPerCol) ovf = 1;
            d_colStart[c]    = wOff;
            d_colTileBase[c] = tOff;
            wOff += cnt;
            tOff += (cnt + (kTile16Size - 1)) >> 4;
        }
        if (tOff > maxTiles)
        {
            ovf  = 1;
            tOff = maxTiles;
        }
        *d_nTiles = tOff;
        if (ovf) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
    }
}

// Scatter waters into column-contiguous staging buffers (healing & wrapping whole molecules).
__global__ void aaTile16ScatterToColsKernel(
    AaWaterArrays                  W,
    AaListWorkspace                ws,
    AaTile16ListWorkspace          tws,
    const AaBoxState* __restrict__ d_box)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W.nWaters) return;
    const int col = tws.d_waterCol[w];
    const int dst = tws.d_colStart[col] + tws.d_waterSlot[w];
    if (dst < 0 || dst >= W.nWaters) return;
    const AaBoxState b = *d_box;

    float4 o  = W.wO[w];
    float4 h1 = W.wH1[w];
    float4 h2 = W.wH2[w];
    h1.x -= rintf((h1.x - o.x) * b.invBox.x) * b.box.x;
    h1.y -= rintf((h1.y - o.y) * b.invBox.y) * b.box.y;
    h1.z -= rintf((h1.z - o.z) * b.invBox.z) * b.box.z;
    h2.x -= rintf((h2.x - o.x) * b.invBox.x) * b.box.x;
    h2.y -= rintf((h2.y - o.y) * b.invBox.y) * b.box.y;
    h2.z -= rintf((h2.z - o.z) * b.invBox.z) * b.box.z;
    const float sx = floorf(o.x * b.invBox.x) * b.box.x;
    const float sy = floorf(o.y * b.invBox.y) * b.box.y;
    const float sz = floorf(o.z * b.invBox.z) * b.box.z;
    o.x  -= sx; o.y  -= sy; o.z  -= sz;
    h1.x -= sx; h1.y -= sy; h1.z -= sz;
    h2.x -= sx; h2.y -= sy; h2.z -= sz;

    ws.d_tmpWO[dst]      = o;
    ws.d_tmpWH1[dst]     = h1;
    ws.d_tmpWH2[dst]     = h2;
    ws.d_tmpVO[dst]      = W.vO[w];
    ws.d_tmpVH1[dst]     = W.vH1[w];
    ws.d_tmpVH2[dst]     = W.vH2[w];
    ws.d_tmpOrigIdx[dst] = W.origIdx[w];
}

// Per-column 256-thread shared-memory bitonic Z-sort -> writes Z-sorted waters back to W,
// stamps d_waterTile[w] = ti, and emits exact 16-water tile ranges + AABBs!
__global__ void aaTile16SortColsZAndEmitKernel(
    AaWaterArrays                  W,
    AaListWorkspace                ws,
    AaTile16ListWorkspace          tws,
    const AaBoxState* __restrict__ d_box)
{
    __shared__ float s_z[kMaxWatersPerCol];
    __shared__ int   s_idx[kMaxWatersPerCol];
    __shared__ float4 s_o[kMaxWatersPerCol];

    const int col = blockIdx.x;
    if (col >= tws.nCols) return;
    const int tid   = threadIdx.x; // 0..255
    const int start = tws.d_colStart[col];
    int cnt         = tws.d_colCount[col];
    if (cnt > kMaxWatersPerCol) cnt = kMaxWatersPerCol;
    const int tBase = tws.d_colTileBase[col];

    if (tid < cnt)
    {
        s_z[tid]   = ws.d_tmpWO[start + tid].z;
        s_idx[tid] = start + tid;
    }
    else
    {
        s_z[tid]   = 1.0e30f;
        s_idx[tid] = -1;
    }
    __syncthreads();

    for (int k = 2; k <= kMaxWatersPerCol; k <<= 1)
    {
        for (int j = k >> 1; j > 0; j >>= 1)
        {
            const int ixj = tid ^ j;
            if (ixj > tid)
            {
                const bool asc = ((tid & k) == 0);
                const float za = s_z[tid];
                const float zb = s_z[ixj];
                if (asc ? (za > zb) : (za < zb))
                {
                    s_z[tid]   = zb;
                    s_z[ixj]   = za;
                    const int ta = s_idx[tid];
                    s_idx[tid] = s_idx[ixj];
                    s_idx[ixj] = ta;
                }
            }
            __syncthreads();
        }
    }

    if (tid < cnt)
    {
        const int src = s_idx[tid];
        const int dst = start + tid;
        const float4 o = ws.d_tmpWO[src];
        W.wO[dst]      = o;
        W.wH1[dst]     = ws.d_tmpWH1[src];
        W.wH2[dst]     = ws.d_tmpWH2[src];
        W.vO[dst]      = ws.d_tmpVO[src];
        W.vH1[dst]     = ws.d_tmpVH1[src];
        W.vH2[dst]     = ws.d_tmpVH2[src];
        W.origIdx[dst] = ws.d_tmpOrigIdx[src];
        s_o[tid]       = o;
        tws.d_waterTile[dst] = tBase + (tid >> 4);
    }
    __syncthreads();

    // Emit 16-water tiles (one thread per tile in this column, up to 16 tiles/col)
    const int nColTiles = (cnt + (kTile16Size - 1)) >> 4;
    if (tid < nColTiles)
    {
        const int localStart = tid << 4;
        int len = cnt - localStart;
        if (len > kTile16Size) len = kTile16Size;
        const int ti = tBase + tid;
        const float4 o0 = s_o[localStart];
        float minX = o0.x, maxX = o0.x;
        float minY = o0.y, maxY = o0.y;
        float minZ = o0.z, maxZ = o0.z;
        for (int m = 1; m < len; ++m)
        {
            const float4 om = s_o[localStart + m];
            if (om.x < minX) minX = om.x;
            if (om.x > maxX) maxX = om.x;
            if (om.y < minY) minY = om.y;
            if (om.y > maxY) maxY = om.y;
            if (om.z < minZ) minZ = om.z;
            if (om.z > maxZ) maxZ = om.z;
        }
        tws.d_tRange[ti]  = (uint32_t(start + localStart) << 5) | uint32_t(len);
        tws.d_tCenter[ti] = make_float4(0.5f * (minX + maxX), 0.5f * (minY + maxY), 0.5f * (minZ + maxZ), 0.0f);
        tws.d_tHalf[ti]   = make_float4(0.5f * (maxX - minX), 0.5f * (maxY - minY), 0.5f * (maxZ - minZ), 0.0f);
    }
}

// Refresh exact periodic AABBs before prune (handles waters that drifted across PBC since rebuild!).
// 16 lanes per tile (2 tiles per warp -> 8 tiles per 128-thread block!).
__global__ void aaTile16UpdateAabbKernel(
    const float4* __restrict__     wO,
    AaTile16ListWorkspace          tws,
    const AaBoxState* __restrict__ d_box)
{
    const int nT   = *tws.d_nTiles;
    const int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    const int ti   = tid >> 4;
    const int lane = tid & 15;
    if (ti >= nT) return;

    const AaBoxState b  = *d_box;
    const uint32_t rng  = tws.d_tRange[ti];
    const int start     = int(rng >> 5);
    const int len       = int(rng & 31U);
    const float4 o0     = __ldg(&wO[start]);
    float3 rel = make_float3(0.0f, 0.0f, 0.0f);
    if (lane < len)
    {
        const float4 om = __ldg(&wO[start + lane]);
        rel = aaMinImage(make_float3(om.x, om.y, om.z), make_float3(o0.x, o0.y, o0.z), b.box, b.invBox);
    }
    const unsigned mask16 = ((tid & 16) == 0) ? 0x0000ffffU : 0xffff0000U;
    float minX = rel.x, maxX = rel.x;
    float minY = rel.y, maxY = rel.y;
    float minZ = rel.z, maxZ = rel.z;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
    {
        minX = fminf(minX, __shfl_down_sync(mask16, minX, off, 16));
        maxX = fmaxf(maxX, __shfl_down_sync(mask16, maxX, off, 16));
        minY = fminf(minY, __shfl_down_sync(mask16, minY, off, 16));
        maxY = fmaxf(maxY, __shfl_down_sync(mask16, maxY, off, 16));
        minZ = fminf(minZ, __shfl_down_sync(mask16, minZ, off, 16));
        maxZ = fmaxf(maxZ, __shfl_down_sync(mask16, maxZ, off, 16));
    }
    if (lane == 0)
    {
        float cx = o0.x + 0.5f * (minX + maxX);
        float cy = o0.y + 0.5f * (minY + maxY);
        float cz = o0.z + 0.5f * (minZ + maxZ);
        cx -= floorf(cx * b.invBox.x) * b.box.x;
        cy -= floorf(cy * b.invBox.y) * b.box.y;
        cz -= floorf(cz * b.invBox.z) * b.box.z;
        tws.d_tCenter[ti] = make_float4(cx, cy, cz, 0.0f);
        tws.d_tHalf[ti]   = make_float4(0.5f * (maxX - minX), 0.5f * (maxY - minY), 0.5f * (maxZ - minZ), 0.0f);
    }
}

// Build exact parity half-list of 16-water j-tiles per i-tile (1 warp per i-tile, ~15 iters -> ~8 us!).
__global__ void aaBuildTile16HalfListKernel(
    AaTile16ListWorkspace          tws,
    const AaBoxState* __restrict__ d_box,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int nT   = *tws.d_nTiles;
    const int ti   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (ti >= nT) return;

    const AaBoxState b = *d_box;
    if (ti == 0 && lane == 0 && d_acc != nullptr)
    {
        if (b.box.x <= 2.0f * cfg.rOuterOO || b.box.y <= 2.0f * cfg.rOuterOO || b.box.z <= 2.0f * cfg.rOuterOO)
        {
            atomicOr(&d_acc->overflowFlags, kFlagBoxTooSmall);
        }
    }
    const float4 ci    = tws.d_tCenter[ti];
    const float4 hi    = tws.d_tHalf[ti];
    const float rOut2  = cfg.rOuterOO * cfg.rOuterOO;
    const float rIn2   = cfg.rInnerOO * cfg.rInnerOO;
    const size_t outBase  = size_t(ti) * kMaxTile16Outer;
    const size_t inBase   = size_t(ti) * kMaxTile16Inner;
    int nOut = 0, nIn = 0, overflow = 0;

    for (int tjBase = 0; tjBase < nT; tjBase += 32)
    {
        const int tj = tjBase + lane;
        bool inOut = false, inIn = false;
        if (tj < nT && tj != ti && aaClusterOwnsPair(ti, tj))
        {
            const float4 cj = __ldg(&tws.d_tCenter[tj]);
            const float4 hj = __ldg(&tws.d_tHalf[tj]);
            const float d2  = aaAabbDist2Pbc(ci, hi, cj, hj, b);
            inOut = (d2 < rOut2);
            inIn  = (d2 < rIn2);
        }
        const uint32_t outMask = __ballot_sync(0xffffffffU, inOut);
        if (inOut)
        {
            const int pos = nOut + __popc(outMask & ((1U << lane) - 1U));
            if (pos < tws.maxTileOuter) tws.d_tOuter[outBase + pos] = uint32_t(tj);
            else overflow = 1;
        }
        nOut += __popc(outMask);

        const uint32_t inMask = __ballot_sync(0xffffffffU, inIn);
        if (inIn)
        {
            const int pos = nIn + __popc(inMask & ((1U << lane) - 1U));
            if (pos < tws.maxTileInner) tws.d_tInner[inBase + pos] = uint32_t(tj);
            else overflow = 1;
        }
        nIn += __popc(inMask);
    }

    if (lane == 0)
    {
        tws.d_tOuterN[ti] = (nOut <= tws.maxTileOuter) ? nOut : tws.maxTileOuter;
        tws.d_tInnerN[ti] = (nIn  <= tws.maxTileInner) ? nIn  : tws.maxTileInner;
    }
    if (overflow) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

// Fast 1-warp/tile inner prune (~55 outer j-tiles -> 2 warp iterations -> ~2 us!).
__global__ void aaPruneTile16InnerKernel(
    AaTile16ListWorkspace          tws,
    const AaBoxState* __restrict__ d_box,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int nT   = *tws.d_nTiles;
    const int ti   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (ti >= nT) return;

    const AaBoxState b = *d_box;
    if (ti == 0 && lane == 0 && d_acc != nullptr)
    {
        if (b.box.x <= 2.0f * cfg.rOuterOO || b.box.y <= 2.0f * cfg.rOuterOO || b.box.z <= 2.0f * cfg.rOuterOO)
        {
            atomicOr(&d_acc->overflowFlags, kFlagBoxTooSmall);
        }
    }
    const float4 ci    = tws.d_tCenter[ti];
    const float4 hi    = tws.d_tHalf[ti];
    const int nOut     = tws.d_tOuterN[ti];
    const size_t outBase  = size_t(ti) * kMaxTile16Outer;
    const size_t inBase   = size_t(ti) * kMaxTile16Inner;
    const float rIn2   = cfg.rInnerOO * cfg.rInnerOO;
    int nIn = 0, overflow = 0;

    for (int kBase = 0; kBase < nOut; kBase += 32)
    {
        const int k = kBase + lane;
        int tj = -1;
        bool keep = false;
        if (k < nOut)
        {
            tj = int(__ldg(&tws.d_tOuter[outBase + k]));
            const float4 cj = __ldg(&tws.d_tCenter[tj]);
            const float4 hj = __ldg(&tws.d_tHalf[tj]);
            keep = (aaAabbDist2Pbc(ci, hi, cj, hj, b) < rIn2);
        }
        const uint32_t m = __ballot_sync(0xffffffffU, keep);
        if (keep)
        {
            const int pos = nIn + __popc(m & ((1U << lane) - 1U));
            if (pos < tws.maxTileInner) tws.d_tInner[inBase + pos] = uint32_t(tj);
            else overflow = 1;
        }
        nIn += __popc(m);
    }

    if (lane == 0) tws.d_tInnerN[ti] = (nIn <= tws.maxTileInner) ? nIn : tws.maxTileInner;
    if (overflow)  atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

// -----------------------------------------------------------------------------
// FullTurbo v2 Tile-K1: Uses 2D-XY+Z-Sort + 16-water FULL AABB tile pre-filter (~35 us)
// + 1-block/tile shared-memory jO broadcast (~18 us) to build per-water [Core | Shell] d_innerWW
// with ZERO 18 MB d_outerWW traffic!
// -----------------------------------------------------------------------------
// BuildInner = false skips writing unused d_tFullInner on the M5v Hybrid FastK1 path (eliminates LYRA 1701 z=7.7 cap!),
// while BuildInner = true preserves legacy ft2 launchTile16FullListRebuild with zero dangling reads (LYRA 1754 §7.5).
template<bool BuildInner = true>
__global__ void aaBuildTile16FullListKernel(
    AaTile16ListWorkspace          tws,
    const AaBoxState* __restrict__ d_box,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int nT   = *tws.d_nTiles;
    const int ti   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (ti >= nT) return;

    const AaBoxState b = *d_box;
    if (ti == 0 && lane == 0 && d_acc != nullptr)
    {
        if (b.box.x <= 2.0f * cfg.rOuterOO || b.box.y <= 2.0f * cfg.rOuterOO || b.box.z <= 2.0f * cfg.rOuterOO)
        {
            atomicOr(&d_acc->overflowFlags, kFlagBoxTooSmall);
        }
    }
    const float4 ci    = tws.d_tCenter[ti];
    const float4 hi    = tws.d_tHalf[ti];
    const float rOut2  = cfg.rOuterOO * cfg.rOuterOO;
    [[maybe_unused]] const float rIn2   = cfg.rInnerOO * cfg.rInnerOO;
    const size_t outBase  = size_t(ti) * kMaxTile16FullOuter;
    [[maybe_unused]] const size_t inBase   = size_t(ti) * kMaxTile16FullInner;
    int nOut = 0, overflow = 0;
    [[maybe_unused]] int nIn = 0;

    for (int tjBase = 0; tjBase < nT; tjBase += 32)
    {
        const int tj = tjBase + lane;
        bool inOut = false;
        [[maybe_unused]] bool inIn = false;
        if (tj < nT)
        {
            if (tj == ti)
            {
                inOut = true;
                if constexpr (BuildInner) inIn = true;
            }
            else
            {
                const float4 cj = __ldg(&tws.d_tCenter[tj]);
                const float4 hj = __ldg(&tws.d_tHalf[tj]);
                const float d2  = aaAabbDist2Pbc(ci, hi, cj, hj, b);
                inOut = (d2 < rOut2);
                if constexpr (BuildInner) inIn = (d2 < rIn2);
            }
        }
        const uint32_t outMask = __ballot_sync(0xffffffffU, inOut);
        if (inOut)
        {
            const int pos = nOut + __popc(outMask & ((1U << lane) - 1U));
            if (pos < tws.maxTileFullOuter) tws.d_tFullOuter[outBase + pos] = uint32_t(tj);
            else overflow = 1;
        }
        nOut += __popc(outMask);

        if constexpr (BuildInner)
        {
            const uint32_t inMask = __ballot_sync(0xffffffffU, inIn);
            if (inIn)
            {
                const int pos = nIn + __popc(inMask & ((1U << lane) - 1U));
                if (pos < tws.maxTileFullInner) tws.d_tFullInner[inBase + pos] = uint32_t(tj);
                else overflow = 1;
            }
            nIn += __popc(inMask);
        }
    }

    if (lane == 0)
    {
        tws.d_tFullOuterN[ti] = (nOut <= tws.maxTileFullOuter) ? nOut : tws.maxTileFullOuter;
        if constexpr (BuildInner)
            tws.d_tFullInnerN[ti] = (nIn <= tws.maxTileFullInner) ? nIn : tws.maxTileFullInner;
    }
    if (overflow && d_acc != nullptr) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

__global__ void aaPruneTile16FullInnerKernel(
    AaTile16ListWorkspace          tws,
    const AaBoxState* __restrict__ d_box,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int nT   = *tws.d_nTiles;
    const int ti   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (ti >= nT) return;

    const AaBoxState b = *d_box;
    if (ti == 0 && lane == 0 && d_acc != nullptr)
    {
        if (b.box.x <= 2.0f * cfg.rOuterOO || b.box.y <= 2.0f * cfg.rOuterOO || b.box.z <= 2.0f * cfg.rOuterOO)
        {
            atomicOr(&d_acc->overflowFlags, kFlagBoxTooSmall);
        }
    }
    const float4 ci    = tws.d_tCenter[ti];
    const float4 hi    = tws.d_tHalf[ti];
    const int nOut     = tws.d_tFullOuterN[ti];
    const size_t outBase  = size_t(ti) * kMaxTile16FullOuter;
    const size_t inBase   = size_t(ti) * kMaxTile16FullInner;
    const float rIn2   = cfg.rInnerOO * cfg.rInnerOO;
    int nIn = 0, overflow = 0;

    for (int kBase = 0; kBase < nOut; kBase += 32)
    {
        const int k = kBase + lane;
        int tj = -1;
        bool keep = false;
        if (k < nOut)
        {
            tj = int(__ldg(&tws.d_tFullOuter[outBase + k]));
            if (tj == ti)
            {
                keep = true;
            }
            else
            {
                const float4 cj = __ldg(&tws.d_tCenter[tj]);
                const float4 hj = __ldg(&tws.d_tHalf[tj]);
                keep = (aaAabbDist2Pbc(ci, hi, cj, hj, b) < rIn2);
            }
        }
        const uint32_t m = __ballot_sync(0xffffffffU, keep);
        if (keep)
        {
            const int pos = nIn + __popc(m & ((1U << lane) - 1U));
            if (pos < tws.maxTileFullInner) tws.d_tFullInner[inBase + pos] = uint32_t(tj);
            else overflow = 1;
        }
        nIn += __popc(m);
    }

    if (lane == 0) tws.d_tFullInnerN[ti] = (nIn <= tws.maxTileFullInner) ? nIn : tws.maxTileFullInner;
    if (overflow)  atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

// 1 block of 128 threads per 16-water i-tile (8 lanes per i-water): loads each j-tile's 16 wO into smem ONCE
// (16x DRAM reduction!) and writes exact per-water [Core | Shell] d_innerWW + d_coreCountWW + d_innerCountWW!
__global__ void aaBuildPerWaterInnerFromTilesKernel(
    const float4* __restrict__     wO,
    AaTile16ListWorkspace          tws,
    const AaBoxState* __restrict__ d_box,
    uint32_t* __restrict__         d_innerWW,
    int* __restrict__              d_innerCountWW,
    int* __restrict__              d_coreCountWW,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    __shared__ float4   s_jO[kTile16Size];
    __shared__ uint32_t s_shell[kTile16Size][kPruneMaxShellSmem]; // 16 * 320 * 4 B = 20 KB smem (retired mode)

    const int nT = *tws.d_nTiles;
    const int ti = blockIdx.x;
    if (ti >= nT) return; // block-uniform exit

    const int tid    = threadIdx.x;        // 0..127
    const int ii     = tid >> 3;           // 0..15 i-water within tile ti
    const int lane8  = tid & 7;            // 0..7
    const int subId  = (tid & 31) >> 3;    // 0..3 within warp

    const AaBoxState b  = *d_box;
    const uint32_t iRng = tws.d_tRange[ti];
    const int iStart    = int(iRng >> 5);
    const int iLen      = int(iRng & 31U);
    const int wi        = iStart + ii;
    const bool iValid   = (ii < iLen);

    float3 pi = make_float3(0.0f, 0.0f, 0.0f);
    size_t inBase = 0;
    if (iValid)
    {
        const float4 oi = __ldg(&wO[wi]);
        pi     = make_float3(oi.x, oi.y, oi.z);
        inBase = size_t(wi) * size_t(cfg.maxInnerWW);
    }

    const int nTIn         = tws.d_tFullInnerN[ti];
    const size_t tInBase      = size_t(ti) * kMaxTile16FullInner;
    const float rIn2       = cfg.rInnerOO * cfg.rInnerOO;
    const float rCorePrune = fmaxf(0.5f, cfg.rInnerOO - 0.190f);
    const float rCore2     = rCorePrune * rCorePrune;
    int nCore              = 0;
    int nShell             = 0;
    int overflow           = 0;

    for (int k = 0; k < nTIn; ++k)
    {
        const int tj        = int(__ldg(&tws.d_tFullInner[tInBase + k]));
        const uint32_t jRng = __ldg(&tws.d_tRange[tj]);
        const int jStart    = int(jRng >> 5);
        const int jLen      = int(jRng & 31U);
        if (tid < jLen)
        {
            s_jO[tid] = __ldg(&wO[jStart + tid]);
        }
        __syncthreads();

#pragma unroll
        for (int half = 0; half < 2; ++half)
        {
            const int jLoc = (half << 3) + lane8;
            const int wj   = jStart + jLoc;
            bool isCore    = false;
            bool isShell   = false;
            if (iValid && jLoc < jLen && wj != wi)
            {
                const float4 jo = s_jO[jLoc];
                const float3 dr = aaMinImage(pi, make_float3(jo.x, jo.y, jo.z), b.box, b.invBox);
                const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
                if (r2 < rIn2)
                {
                    if (r2 < rCore2 || nShell >= kPruneMaxShellSmem - 8) isCore = true;
                    else isShell = true;
                }
            }
            const uint32_t cWarp = __ballot_sync(0xffffffffU, isCore);
            const uint32_t cSub  = (cWarp >> (subId * 8)) & 0xFFU;
            if (isCore)
            {
                const int pos = nCore + __popc(cSub & ((1U << lane8) - 1U));
                if (pos < cfg.maxInnerWW) d_innerWW[inBase + pos] = uint32_t(wj);
                else overflow = 1;
            }
            nCore += __popc(cSub);

            const uint32_t sWarp = __ballot_sync(0xffffffffU, isShell);
            const uint32_t sSub  = (sWarp >> (subId * 8)) & 0xFFU;
            if (isShell)
            {
                const int pos = nShell + __popc(sSub & ((1U << lane8) - 1U));
                s_shell[ii][pos] = uint32_t(wj);
            }
            nShell += __popc(sSub);
        }
        __syncthreads();
    }

    // Append buffered Shell immediately after Core in d_innerWW
    if (iValid)
    {
        for (int s = lane8; s < nShell; s += 8)
        {
            const int pos = nCore + s;
            if (pos < cfg.maxInnerWW) d_innerWW[inBase + pos] = s_shell[ii][s];
            else overflow = 1;
        }
        if (lane8 == 0)
        {
            const int nTot = nCore + nShell;
            d_innerCountWW[wi] = (nTot  <= cfg.maxInnerWW) ? nTot  : cfg.maxInnerWW;
            if (d_coreCountWW != nullptr)
                d_coreCountWW[wi] = (nCore <= cfg.maxInnerWW) ? nCore : cfg.maxInnerWW;
        }
    }
    if (overflow) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

// M5v Pillar 3: FastK1 v2 — 256 thr/block (16 lanes/water x 16 waters/tile, 8 j-tiles/barrier = 1 pass/j-tile!).
//   ZoneMode = 0: Flat d_outerWW + d_innerWW (ONLY 2 KB smem, 0 B partition buffer, 100% occupancy!)
//   ZoneMode = 1: Legacy 2-Zone [Core | Shell] (22 KB smem, m5u backward compat)
//   ZoneMode = 2: M5v 3-Zone [Core | Mid | Far] (26 KB smem, dual-frame/dual-cadence sized caps, fail-safe spill to Core!)
template<int ZoneMode = 1>
__global__ void aaBuildPerWaterOuterInnerFromTilesKernel(
    const float4* __restrict__     wO,
    AaTile16ListWorkspace          tws,
    const AaBoxState* __restrict__ d_box,
    uint32_t* __restrict__         d_outerWW,
    int* __restrict__              d_outerCountWW,
    uint32_t* __restrict__         d_innerWW,
    int* __restrict__              d_innerCountWW,
    int* __restrict__              d_coreCountWW,
    int* __restrict__              d_midCountWW,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    __shared__ float4   s_jO[8 * kTile16Size]; // 128 * 16 B = 2 KB (8 j-tiles per barrier!)
    __shared__ int      s_jStart[8];
    __shared__ int      s_jLen[8];
    [[maybe_unused]] __shared__ uint32_t s_shell[(ZoneMode == 1) ? kTile16Size : 1][(ZoneMode == 1) ? kPruneMaxShellSmem : 1];
    [[maybe_unused]] __shared__ uint32_t s_mid[(ZoneMode == 2) ? kTile16Size : 1][(ZoneMode == 2) ? kPruneMaxMidSmem : 1];
    [[maybe_unused]] __shared__ uint32_t s_far[(ZoneMode == 2) ? kTile16Size : 1][(ZoneMode == 2) ? kPruneMaxFarSmem : 1];

    const int nT = *tws.d_nTiles;
    const int ti = blockIdx.x;
    if (ti >= nT) return;

    const int tid    = threadIdx.x;        // 0..255
    const int ii     = tid >> 4;           // 0..15 i-water within tile ti
    const int lane16 = tid & 15;           // 0..15 j-water within j-tile
    const int halfW  = (tid & 31) >> 4;    // 0..1 within warp

    const AaBoxState b  = *d_box;
    const uint32_t iRng = tws.d_tRange[ti];
    const int iStart    = int(iRng >> 5);
    const int iLen      = int(iRng & 31U);
    const int wi        = iStart + ii;
    const bool iValid   = (ii < iLen);

    float3 pi   = make_float3(0.0f, 0.0f, 0.0f);
    size_t outBase = 0;
    size_t inBase  = 0;
    if (iValid)
    {
        const float4 oi = __ldg(&wO[wi]);
        pi      = make_float3(oi.x, oi.y, oi.z);
        outBase = size_t(wi) * size_t(cfg.maxOuterWW);
        inBase  = size_t(wi) * size_t(cfg.maxInnerWW);
    }

    const int nTOut        = tws.d_tFullOuterN[ti];
    const size_t tOutBase     = size_t(ti) * kMaxTile16FullOuter;
    const float rOut2      = cfg.rOuterOO * cfg.rOuterOO;
    const float rIn2       = cfg.rInnerOO * cfg.rInnerOO;
    [[maybe_unused]] const float rCorePrune = (ZoneMode == 2) ? kThreeZoneZ1 : fmaxf(0.5f, cfg.rInnerOO - 0.230f);
    [[maybe_unused]] const float rMidPrune  = kThreeZoneZ2;
    [[maybe_unused]] const float rCore2     = rCorePrune * rCorePrune;
    [[maybe_unused]] const float rMid2      = rMidPrune * rMidPrune;
    int nOut                                = 0;
    int nCore                               = 0;
    [[maybe_unused]] int nShell             = 0;
    [[maybe_unused]] int nMid               = 0;
    [[maybe_unused]] int nFar               = 0;
    int overflow                            = 0;

    for (int kBase = 0; kBase < nTOut; kBase += 8)
    {
        const int batch = ((nTOut - kBase) < 8) ? (nTOut - kBase) : 8;
        if (tid < batch)
        {
            const int tj        = int(__ldg(&tws.d_tFullOuter[tOutBase + kBase + tid]));
            const uint32_t jRng = __ldg(&tws.d_tRange[tj]);
            s_jStart[tid]       = int(jRng >> 5);
            s_jLen[tid]         = int(jRng & 31U);
        }
        __syncthreads();

        if (tid < batch * kTile16Size)
        {
            const int bt   = tid >> 4;
            const int jLoc = tid & 15;
            if (jLoc < s_jLen[bt]) s_jO[tid] = __ldg(&wO[s_jStart[bt] + jLoc]);
        }
        __syncthreads();

        for (int bt = 0; bt < batch; ++bt)
        {
            const int jStart = s_jStart[bt];
            const int jLen   = s_jLen[bt];
            const int jOff   = bt * kTile16Size;
            const int wj     = jStart + lane16;
            bool isOut       = false;
            bool isCore      = false;
            [[maybe_unused]] bool isShell = false;
            [[maybe_unused]] bool isMid   = false;
            [[maybe_unused]] bool isFar   = false;
            if (iValid && lane16 < jLen && wj != wi)
            {
                const float4 jo = s_jO[jOff + lane16];
                const float3 dr = aaMinImage(pi, make_float3(jo.x, jo.y, jo.z), b.box, b.invBox);
                const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
                if (r2 < rOut2)
                {
                    isOut = true;
                    if (r2 < rIn2)
                    {
                        if constexpr (ZoneMode == 0)
                        {
                            isCore = true;
                        }
                        else if constexpr (ZoneMode == 1)
                        {
                            if (r2 < rCore2 || nShell >= kPruneMaxShellSmem - 16) isCore = true;
                            else isShell = true;
                        }
                        else
                        {
                            if (r2 < rCore2) isCore = true;
                            else if (r2 < rMid2)
                            {
                                if (nMid < kPruneMaxMidSmem - 16) isMid = true;
                                else isCore = true;
                            }
                            else
                            {
                                if (nFar < kPruneMaxFarSmem - 16) isFar = true;
                                else isCore = true;
                            }
                        }
                    }
                }
            }
            const uint32_t oWarp = __ballot_sync(0xffffffffU, isOut);
            const uint32_t oSub  = (oWarp >> (halfW * 16)) & 0xFFFFU;
            if (isOut)
            {
                const int pos = nOut + __popc(oSub & ((1U << lane16) - 1U));
                if (pos < cfg.maxOuterWW) d_outerWW[outBase + pos] = uint32_t(wj);
                else overflow = 1;
            }
            nOut += __popc(oSub);

            const uint32_t cWarp = __ballot_sync(0xffffffffU, isCore);
            const uint32_t cSub  = (cWarp >> (halfW * 16)) & 0xFFFFU;
            if (isCore)
            {
                const int pos = nCore + __popc(cSub & ((1U << lane16) - 1U));
                if (pos < cfg.maxInnerWW) d_innerWW[inBase + pos] = uint32_t(wj);
                else overflow = 1;
            }
            nCore += __popc(cSub);

            if constexpr (ZoneMode == 1)
            {
                const uint32_t sWarp = __ballot_sync(0xffffffffU, isShell);
                const uint32_t sSub  = (sWarp >> (halfW * 16)) & 0xFFFFU;
                if (isShell)
                {
                    const int pos = nShell + __popc(sSub & ((1U << lane16) - 1U));
                    s_shell[ii][pos] = uint32_t(wj);
                }
                nShell += __popc(sSub);
            }
            else if constexpr (ZoneMode == 2)
            {
                const uint32_t mWarp = __ballot_sync(0xffffffffU, isMid);
                const uint32_t mSub  = (mWarp >> (halfW * 16)) & 0xFFFFU;
                if (isMid)
                {
                    const int pos = nMid + __popc(mSub & ((1U << lane16) - 1U));
                    s_mid[ii][pos] = uint32_t(wj);
                }
                nMid += __popc(mSub);

                const uint32_t fWarp = __ballot_sync(0xffffffffU, isFar);
                const uint32_t fSub  = (fWarp >> (halfW * 16)) & 0xFFFFU;
                if (isFar)
                {
                    const int pos = nFar + __popc(fSub & ((1U << lane16) - 1U));
                    s_far[ii][pos] = uint32_t(wj);
                }
                nFar += __popc(fSub);
            }
        }
        __syncthreads();
    }

    if (iValid)
    {
        if constexpr (ZoneMode == 0)
        {
            if (lane16 == 0)
            {
                const int nTotCl = (nCore <= cfg.maxInnerWW) ? nCore : cfg.maxInnerWW;
                d_outerCountWW[wi] = (nOut <= cfg.maxOuterWW) ? nOut : cfg.maxOuterWW;
                d_innerCountWW[wi] = nTotCl;
                if (d_coreCountWW != nullptr) d_coreCountWW[wi] = nTotCl;
                if (d_midCountWW  != nullptr) d_midCountWW[wi]  = nTotCl;
            }
        }
        else if constexpr (ZoneMode == 1)
        {
            for (int s = lane16; s < nShell; s += 16)
            {
                const int pos = nCore + s;
                if (pos < cfg.maxInnerWW) d_innerWW[inBase + pos] = s_shell[ii][s];
                else overflow = 1;
            }
            if (lane16 == 0)
            {
                const int nTot   = nCore + nShell;
                const int nTotCl = (nTot <= cfg.maxInnerWW) ? nTot : cfg.maxInnerWW;
                d_outerCountWW[wi] = (nOut <= cfg.maxOuterWW) ? nOut : cfg.maxOuterWW;
                d_innerCountWW[wi] = nTotCl;
                if (d_coreCountWW != nullptr) d_coreCountWW[wi] = (nCore <= cfg.maxInnerWW) ? nCore : cfg.maxInnerWW;
                if (d_midCountWW  != nullptr) d_midCountWW[wi]  = nTotCl;
            }
        }
        else
        {
            for (int m = lane16; m < nMid; m += 16)
            {
                const int pos = nCore + m;
                if (pos < cfg.maxInnerWW) d_innerWW[inBase + pos] = s_mid[ii][m];
                else overflow = 1;
            }
            const int nMidEnd = nCore + nMid;
            for (int f = lane16; f < nFar; f += 16)
            {
                const int pos = nMidEnd + f;
                if (pos < cfg.maxInnerWW) d_innerWW[inBase + pos] = s_far[ii][f];
                else overflow = 1;
            }
            if (lane16 == 0)
            {
                const int nTot = nMidEnd + nFar;
                d_outerCountWW[wi] = (nOut    <= cfg.maxOuterWW) ? nOut    : cfg.maxOuterWW;
                d_innerCountWW[wi] = (nTot    <= cfg.maxInnerWW) ? nTot    : cfg.maxInnerWW;
                if (d_coreCountWW != nullptr) d_coreCountWW[wi] = (nCore   <= cfg.maxInnerWW) ? nCore   : cfg.maxInnerWW;
                if (d_midCountWW  != nullptr) d_midCountWW[wi]  = (nMidEnd <= cfg.maxInnerWW) ? nMidEnd : cfg.maxInnerWW;
            }
        }
    }
    if (overflow && d_acc != nullptr) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

inline void launchHybridFullRebuild(
    AaWaterArrays          W,
    AaSoluteArrays         S,
    AaListWorkspace&       ws,
    AaTile16ListWorkspace& tws,
    const AaBoxState*      d_box,
    const AaListConfig&    cfg,
    AaAccumulators*        d_acc,
    cudaStream_t           stream,
    int                    zoneMode = 1)
{
    if (W.nWaters <= 0) return;
    aaClusterZeroColsKernel<<<1, 256, 0, stream>>>(tws.nCols, tws.d_colCount);
    const int wBlocks = (W.nWaters + 127) / 128;
    aaClusterCountColsKernel<<<wBlocks, 128, 0, stream>>>(
        W.nWaters, tws.nxy, W.wO, d_box, tws.d_colCount, tws.d_waterCol, tws.d_waterSlot);
    aaTile16PrefixColsKernel<<<1, 1, 0, stream>>>(
        tws.nCols, tws.maxTiles, tws.d_colCount, tws.d_colStart, tws.d_colTileBase, tws.d_nTiles, d_acc);
    aaTile16ScatterToColsKernel<<<wBlocks, 128, 0, stream>>>(W, ws, tws, d_box);
    aaTile16SortColsZAndEmitKernel<<<tws.nCols, kMaxWatersPerCol, 0, stream>>>(W, ws, tws, d_box);

    const int tWarpBlocks = (tws.maxTiles + 3) / 4;
    // BuildInner=false skips unused d_tFullInner write on hybrid path (LYRA 1754 §7.5!)
    aaBuildTile16FullListKernel<false><<<tWarpBlocks, 128, 0, stream>>>(tws, d_box, cfg, d_acc);
    if (zoneMode == 0)
    {
        aaBuildPerWaterOuterInnerFromTilesKernel<0><<<tws.maxTiles, 256, 0, stream>>>(
            W.wO, tws, d_box, ws.d_outerWW, ws.d_outerCountWW, ws.d_innerWW, ws.d_innerCountWW, ws.d_coreCountWW, ws.d_midCountWW, cfg, d_acc);
    }
    else if (zoneMode == 2)
    {
        aaBuildPerWaterOuterInnerFromTilesKernel<2><<<tws.maxTiles, 256, 0, stream>>>(
            W.wO, tws, d_box, ws.d_outerWW, ws.d_outerCountWW, ws.d_innerWW, ws.d_innerCountWW, ws.d_coreCountWW, ws.d_midCountWW, cfg, d_acc);
    }
    else
    {
        aaBuildPerWaterOuterInnerFromTilesKernel<1><<<tws.maxTiles, 256, 0, stream>>>(
            W.wO, tws, d_box, ws.d_outerWW, ws.d_outerCountWW, ws.d_innerWW, ws.d_innerCountWW, ws.d_coreCountWW, ws.d_midCountWW, cfg, d_acc);
    }

    if (S.nSolute > 0)
    {
        aaListBuildSoluteWaterKernel<<<S.nSolute, 128, 0, stream>>>(
            S.nSolute, W.nWaters, S.xq, W.wO, d_box, ws.d_nbrSW, ws.d_countSW, cfg, d_acc);
    }
}

inline void launchHybridFullPrune(
    AaWaterArrays       W,
    AaListWorkspace&    ws,
    const AaBoxState*   d_box,
    const AaListConfig& cfg,
    AaAccumulators*     d_acc,
    cudaStream_t        stream,
    int                 zoneMode = 1)
{
    launchListPrune32(W, ws, d_box, cfg, d_acc, stream, -1, zoneMode);
}

inline void launchTile16FullListRebuild(
    AaWaterArrays          W,
    AaSoluteArrays         S,
    AaListWorkspace&       ws,
    AaTile16ListWorkspace& tws,
    const AaBoxState*      d_box,
    const AaListConfig&    cfg,
    AaAccumulators*        d_acc,
    cudaStream_t           stream)
{
    if (W.nWaters <= 0) return;
    aaClusterZeroColsKernel<<<1, 256, 0, stream>>>(tws.nCols, tws.d_colCount);
    const int wBlocks = (W.nWaters + 127) / 128;
    aaClusterCountColsKernel<<<wBlocks, 128, 0, stream>>>(
        W.nWaters, tws.nxy, W.wO, d_box, tws.d_colCount, tws.d_waterCol, tws.d_waterSlot);
    aaTile16PrefixColsKernel<<<1, 1, 0, stream>>>(
        tws.nCols, tws.maxTiles, tws.d_colCount, tws.d_colStart, tws.d_colTileBase, tws.d_nTiles, d_acc);
    aaTile16ScatterToColsKernel<<<wBlocks, 128, 0, stream>>>(W, ws, tws, d_box);
    aaTile16SortColsZAndEmitKernel<<<tws.nCols, kMaxWatersPerCol, 0, stream>>>(W, ws, tws, d_box);

    const int tWarpBlocks = (tws.maxTiles + 3) / 4;
    aaBuildTile16FullListKernel<true><<<tWarpBlocks, 128, 0, stream>>>(tws, d_box, cfg, d_acc);
    aaBuildPerWaterInnerFromTilesKernel<<<tws.maxTiles, 128, 0, stream>>>(
        W.wO, tws, d_box, ws.d_innerWW, ws.d_innerCountWW, ws.d_coreCountWW, cfg, d_acc);

    if (S.nSolute > 0)
    {
        aaListBuildSoluteWaterKernel<<<S.nSolute, 128, 0, stream>>>(
            S.nSolute, W.nWaters, S.xq, W.wO, d_box, ws.d_nbrSW, ws.d_countSW, cfg, d_acc);
    }
}

inline void launchTile16FullListPrune(
    AaWaterArrays          W,
    AaListWorkspace&       ws,
    AaTile16ListWorkspace& tws,
    const AaBoxState*      d_box,
    const AaListConfig&    cfg,
    AaAccumulators*        d_acc,
    cudaStream_t           stream)
{
    if (W.nWaters <= 0) return;
    const int aabbBlocks  = (tws.maxTiles + 7) / 8;
    aaTile16UpdateAabbKernel<<<aabbBlocks, 128, 0, stream>>>(W.wO, tws, d_box);
    const int tWarpBlocks = (tws.maxTiles + 3) / 4;
    aaPruneTile16FullInnerKernel<<<tWarpBlocks, 128, 0, stream>>>(tws, d_box, cfg, d_acc);
    aaBuildPerWaterInnerFromTilesKernel<<<tws.maxTiles, 128, 0, stream>>>(
        W.wO, tws, d_box, ws.d_innerWW, ws.d_innerCountWW, ws.d_coreCountWW, cfg, d_acc);
}

// Fast exact outer-shell evaluator for pairs with rc^2 <= r2OO < rOO_cut^2:
//   - Guaranteed ZERO O-O LJ or O-O Coulomb!
//   - Checks each H-involving pair's r2 < rc^2 BEFORE rsqrtf + Ewald -> skips >85% of dead H-pairs!
//   - Also skips all 4 O-H pairs when r2OO >= (rc + dOH_safe)^2 (geometrically impossible)!
template<bool CalcEV, int EwaldMode>
__device__ __forceinline__ void aaEvalWaterWaterShellOnly(
    float3 ois, float3 h1is, float3 h2is,
    float3 oj,  float3 h1j,  float3 h2j,
    float  r2OO,
    const AaPhysicsParams& p,
    float3& fOi, float3& fH1i, float3& fH2i,
    float3& fOj, float3& fH1j, float3& fH2j,
    double& eCoul,
    double  vir[6],
    const float* __restrict__  s_g,
    float                      lutScale,
    const AaEwaldPoly13&       poly13)
{
    auto addShellCoul = [&](float3 a, float3 b, float fcQ, float3& fa, float3& fb) {
        const float3 dr = make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
        const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
        if (r2 < p.rc2)
        {
            const float invR = aaRsqrtf(r2);
            float fScalar;
            if constexpr (EwaldMode == 2)
            {
                if constexpr (CalcEV)
                {
                    float vFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(
                        r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                    eCoul += double(fcQ * vFac);
                }
                fScalar = aaEwaldDirectForcePoly13(r2, invR, poly13);
            }
            else if constexpr (EwaldMode == 1)
            {
                if constexpr (CalcEV)
                {
                    float vFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(
                        r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                    eCoul += double(fcQ * vFac);
                }
                fScalar = aaEwaldDirectForceLut1536(r2, invR, lutScale, s_g);
            }
            else
            {
                float vFac = 0.0f;
                fScalar = aaEwaldDirectKernel<CalcEV>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                if constexpr (CalcEV) eCoul += double(fcQ * vFac);
            }
            const float fC = fcQ * fScalar;
            const float fx = fC * dr.x;
            const float fy = fC * dr.y;
            const float fz = fC * dr.z;
            fa.x += fx; fa.y += fy; fa.z += fz;
            fb.x -= fx; fb.y -= fy; fb.z -= fz;
            if constexpr (CalcEV)
            {
                vir[0] += -0.5 * double(dr.x * fx);
                vir[1] += -0.5 * double(dr.y * fy);
                vir[2] += -0.5 * double(dr.z * fz);
                vir[3] += -0.5 * double(dr.x * fy);
                vir[4] += -0.5 * double(dr.x * fz);
                vir[5] += -0.5 * double(dr.y * fz);
            }
        }
    };

    // O-H pairs can only be < rc if rOO < 0.5*(rc + rOO_cut) (since rOO_cut = rc + 2*dOH_safe + 0.005)
    const float rOH_max  = 0.5f * (p.rc + p.rOO_cut);
    const float rOH_max2 = rOH_max * rOH_max;
    if (r2OO < rOH_max2)
    {
        addShellCoul(ois,  h1j, p.fcQOH, fOi,  fH1j);
        addShellCoul(ois,  h2j, p.fcQOH, fOi,  fH2j);
        addShellCoul(h1is, oj,  p.fcQOH, fH1i, fOj);
        addShellCoul(h2is, oj,  p.fcQOH, fH2i, fOj);
    }
    addShellCoul(h1is, h1j, p.fcQHH, fH1i, fH1j);
    addShellCoul(h1is, h2j, p.fcQHH, fH1i, fH2j);
    addShellCoul(h2is, h1j, p.fcQHH, fH2i, fH1j);
    addShellCoul(h2is, h2j, p.fcQHH, fH2i, fH2j);
}

// -----------------------------------------------------------------------------
// M5-2 Tile16Half Water-Water NB Kernel:
//   - 2 blocks of 64 threads per 16-water i-tile (~940 blocks on 66 SMs = 14.2 blk/SM!)
//   - Conflict-free SOA shared-memory force accumulators s_fi[9][17], s_fj[9][17]
//   - Unified Core (r2OO < rc2) + Shell (rc2 <= r2OO < rOO_cut2) compacted pair pipeline
//     (handles both inter-tile tj and intra-tile ii < jj through the exact same code path!)
//   - 0 global atomics inside the pair loop; 16 contiguous coalesced writes per active j-tile!
// -----------------------------------------------------------------------------
template<bool CalcEV, int EwaldMode = 2, int MinBlocks = CalcEV ? 2 : (EwaldMode == 2 ? 16 : 8)>
__global__ void __launch_bounds__(64, MinBlocks) aaWaterTile16HalfKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    AaTile16ListWorkspace          tws,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG = nullptr,
    AaEwaldPoly13                  poly13 = AaEwaldPoly13{})
{
    __shared__ float   s_g[(EwaldMode == 1) ? kEwaldLutSize : 1];
    __shared__ float4  s_iO[16], s_iH1[16], s_iH2[16];
    __shared__ float4  s_jO[16], s_jH1[16], s_jH2[16];
    __shared__ float   s_fi[9][17];
    __shared__ float   s_fj[9][17];
    __shared__ uint8_t s_core[256];
    __shared__ uint8_t s_shell[256];
    __shared__ int     s_nCore;
    __shared__ int     s_nShell;

    const int tid = threadIdx.x; // 0..63
    const float lutScale = float(kEwaldLutN) / p.rc2;
    if constexpr (EwaldMode == 1)
    {
        for (int k = tid; k < kEwaldLutSize; k += 64) s_g[k] = __ldg(&d_ewaldG[k]);
    }

    const int nT   = *tws.d_nTiles;
    const int ti   = blockIdx.x >> 1;
    const int part = blockIdx.x & 1;

    double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (ti < nT)
    {
        const AaBoxState b  = *d_box;
        const uint32_t iRng = tws.d_tRange[ti];
        const int iStart    = int(iRng >> 5);
        const int iLen      = int(iRng & 31U);

        // Load i-tile waters & zero s_fi[9][17]
        if (tid < iLen)
        {
            s_iO[tid]  = __ldg(&W.wO[iStart + tid]);
            s_iH1[tid] = __ldg(&W.wH1[iStart + tid]);
            s_iH2[tid] = __ldg(&W.wH2[iStart + tid]);
        }
        for (int idx = tid; idx < 9 * 17; idx += 64)
        {
            s_fi[idx / 17][idx % 17] = 0.0f;
        }
        __syncthreads();

        const int cnt  = tws.d_tInnerN[ti];
        const int base = ti * kMaxTile16Inner; // fits 32 bits: tile modes refuse more than 65,536 waters

        // Loop over assigned half of j-tiles (k = 0,2,4.. for part=0; k = 1,3,5.. for part=1),
        // PLUS 1 final self-tile pass on part == 0 (handles both even and odd cnt cleanly!).
        const int nJThisPart = (part == 0) ? ((cnt + 1) >> 1) : (cnt >> 1);
        const int iterMax    = nJThisPart + (part == 0 ? 1 : 0);
        for (int iter = 0; iter < iterMax; ++iter)
        {
            const bool isSelf = (part == 0 && iter == nJThisPart);
            const int  k      = (iter << 1) + part;
            int jStart = iStart;
            int jLen   = iLen;
            if (!isSelf)
            {
                const int tj        = int(__ldg(&tws.d_tInner[base + k]));
                const uint32_t jRng = __ldg(&tws.d_tRange[tj]);
                jStart              = int(jRng >> 5);
                jLen                = int(jRng & 31U);
                if (tid < jLen)
                {
                    s_jO[tid]  = __ldg(&W.wO[jStart + tid]);
                    s_jH1[tid] = __ldg(&W.wH1[jStart + tid]);
                    s_jH2[tid] = __ldg(&W.wH2[jStart + tid]);
                }
                for (int idx = tid; idx < 9 * 17; idx += 64)
                {
                    s_fj[idx / 17][idx % 17] = 0.0f;
                }
            }
            if (tid == 0)
            {
                s_nCore  = 0;
                s_nShell = 0;
            }
            __syncthreads();

            // Stage 1: All 64 threads screen all 16x16 = 256 (ii, jj) pairs in smem (0 global loads!)
            const float4* __restrict__ jOArr  = isSelf ? s_iO  : s_jO;
            const float4* __restrict__ jH1Arr = isSelf ? s_iH1 : s_jH1;
            const float4* __restrict__ jH2Arr = isSelf ? s_iH2 : s_jH2;
            const int lane = tid & 31;

#pragma unroll
            for (int pSlot = 0; pSlot < 4; ++pSlot)
            {
                const int pid = (pSlot << 6) + tid; // 0..255
                const int ii  = pid >> 4;
                const int jj  = pid & 15;
                bool isCore  = false;
                bool isShell = false;
                if (ii < iLen && jj < jLen && (!isSelf || ii < jj))
                {
                    const float4 io4 = s_iO[ii];
                    const float4 jo4 = jOArr[jj];
                    const float3 dr  = aaMinImage(
                        make_float3(io4.x, io4.y, io4.z),
                        make_float3(jo4.x, jo4.y, jo4.z),
                        b.box, b.invBox);
                    const float r2 = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
                    isCore  = (r2 < p.rc2);
                    isShell = (!isCore) && (r2 < p.rOO_cut2);
                }
                const uint32_t cMask = __ballot_sync(0xffffffffU, isCore);
                int cBase = 0;
                if (lane == 0 && cMask != 0U) cBase = atomicAdd(&s_nCore, __popc(cMask));
                cBase = __shfl_sync(0xffffffffU, cBase, 0);
                if (isCore) s_core[cBase + __popc(cMask & ((1U << lane) - 1U))] = uint8_t(pid);

                const uint32_t sMask = __ballot_sync(0xffffffffU, isShell);
                int sBase = 0;
                if (lane == 0 && sMask != 0U) sBase = atomicAdd(&s_nShell, __popc(sMask));
                sBase = __shfl_sync(0xffffffffU, sBase, 0);
                if (isShell) s_shell[sBase + __popc(sMask & ((1U << lane) - 1U))] = uint8_t(pid);
            }
            __syncthreads();

            const int nCore  = s_nCore;
            const int nShell = s_nShell;

            // Stage 2a: Evaluate compacted Core pairs (r2OO < rc2 -> 100% active lanes, full 9-pair kernel!)
            for (int c = tid; c < nCore; c += 64)
            {
                const int pid = int(s_core[c]);
                const int ii  = pid >> 4;
                const int jj  = pid & 15;
                const float4 io4  = s_iO[ii];
                const float4 ih14 = s_iH1[ii];
                const float4 ih24 = s_iH2[ii];
                const float4 jo4  = jOArr[jj];
                const float4 jh14 = jH1Arr[jj];
                const float4 jh24 = jH2Arr[jj];

                const float sx = rintf((io4.x - jo4.x) * b.invBox.x) * b.box.x;
                const float sy = rintf((io4.y - jo4.y) * b.invBox.y) * b.box.y;
                const float sz = rintf((io4.z - jo4.z) * b.invBox.z) * b.box.z;
                const float3 ois  = make_float3(io4.x - sx, io4.y - sy, io4.z - sz);
                const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
                const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;

                float3 fOi = make_float3(0.0f, 0.0f, 0.0f), fH1i = make_float3(0.0f, 0.0f, 0.0f), fH2i = make_float3(0.0f, 0.0f, 0.0f);
                float3 fOj = make_float3(0.0f, 0.0f, 0.0f), fH1j = make_float3(0.0f, 0.0f, 0.0f), fH2j = make_float3(0.0f, 0.0f, 0.0f);
                aaEvalWaterWaterPairCore<CalcEV, true, EwaldMode, false>(
                    ois, make_float3(ih14.x - sx, ih14.y - sy, ih14.z - sz), make_float3(ih24.x - sx, ih24.y - sy, ih24.z - sz),
                    make_float3(jo4.x, jo4.y, jo4.z), make_float3(jh14.x, jh14.y, jh14.z), make_float3(jh24.x, jh24.y, jh24.z),
                    drOO, r2OO, p,
                    fOi, fH1i, fH2i, fOj, fH1j, fH2j,
                    eLj, eCoul, vir, 1.0, s_g, lutScale, &poly13);

                atomicAdd(&s_fi[0][ii], fOi.x);  atomicAdd(&s_fi[1][ii], fOi.y);  atomicAdd(&s_fi[2][ii], fOi.z);
                atomicAdd(&s_fi[3][ii], fH1i.x); atomicAdd(&s_fi[4][ii], fH1i.y); atomicAdd(&s_fi[5][ii], fH1i.z);
                atomicAdd(&s_fi[6][ii], fH2i.x); atomicAdd(&s_fi[7][ii], fH2i.y); atomicAdd(&s_fi[8][ii], fH2i.z);
                if (isSelf)
                {
                    atomicAdd(&s_fi[0][jj], fOj.x);  atomicAdd(&s_fi[1][jj], fOj.y);  atomicAdd(&s_fi[2][jj], fOj.z);
                    atomicAdd(&s_fi[3][jj], fH1j.x); atomicAdd(&s_fi[4][jj], fH1j.y); atomicAdd(&s_fi[5][jj], fH1j.z);
                    atomicAdd(&s_fi[6][jj], fH2j.x); atomicAdd(&s_fi[7][jj], fH2j.y); atomicAdd(&s_fi[8][jj], fH2j.z);
                }
                else
                {
                    atomicAdd(&s_fj[0][jj], fOj.x);  atomicAdd(&s_fj[1][jj], fOj.y);  atomicAdd(&s_fj[2][jj], fOj.z);
                    atomicAdd(&s_fj[3][jj], fH1j.x); atomicAdd(&s_fj[4][jj], fH1j.y); atomicAdd(&s_fj[5][jj], fH1j.z);
                    atomicAdd(&s_fj[6][jj], fH2j.x); atomicAdd(&s_fj[7][jj], fH2j.y); atomicAdd(&s_fj[8][jj], fH2j.z);
                }
            }

            // Stage 2b: Evaluate compacted Shell pairs (rc2 <= r2OO < rOO_cut2 -> ZERO O-O, skip dead H-pairs!)
            for (int s = tid; s < nShell; s += 64)
            {
                const int pid = int(s_shell[s]);
                const int ii  = pid >> 4;
                const int jj  = pid & 15;
                const float4 io4  = s_iO[ii];
                const float4 ih14 = s_iH1[ii];
                const float4 ih24 = s_iH2[ii];
                const float4 jo4  = jOArr[jj];
                const float4 jh14 = jH1Arr[jj];
                const float4 jh24 = jH2Arr[jj];

                const float sx = rintf((io4.x - jo4.x) * b.invBox.x) * b.box.x;
                const float sy = rintf((io4.y - jo4.y) * b.invBox.y) * b.box.y;
                const float sz = rintf((io4.z - jo4.z) * b.invBox.z) * b.box.z;
                const float3 ois  = make_float3(io4.x - sx, io4.y - sy, io4.z - sz);
                const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
                const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;

                float3 fOi = make_float3(0.0f, 0.0f, 0.0f), fH1i = make_float3(0.0f, 0.0f, 0.0f), fH2i = make_float3(0.0f, 0.0f, 0.0f);
                float3 fOj = make_float3(0.0f, 0.0f, 0.0f), fH1j = make_float3(0.0f, 0.0f, 0.0f), fH2j = make_float3(0.0f, 0.0f, 0.0f);
                aaEvalWaterWaterShellOnly<CalcEV, EwaldMode>(
                    ois, make_float3(ih14.x - sx, ih14.y - sy, ih14.z - sz), make_float3(ih24.x - sx, ih24.y - sy, ih24.z - sz),
                    make_float3(jo4.x, jo4.y, jo4.z), make_float3(jh14.x, jh14.y, jh14.z), make_float3(jh24.x, jh24.y, jh24.z),
                    r2OO, p,
                    fOi, fH1i, fH2i, fOj, fH1j, fH2j,
                    eCoul, vir, s_g, lutScale, poly13);

                if (fOi.x != 0.0f || fOi.y != 0.0f || fOi.z != 0.0f)
                {
                    atomicAdd(&s_fi[0][ii], fOi.x); atomicAdd(&s_fi[1][ii], fOi.y); atomicAdd(&s_fi[2][ii], fOi.z);
                }
                if (fH1i.x != 0.0f || fH1i.y != 0.0f || fH1i.z != 0.0f)
                {
                    atomicAdd(&s_fi[3][ii], fH1i.x); atomicAdd(&s_fi[4][ii], fH1i.y); atomicAdd(&s_fi[5][ii], fH1i.z);
                }
                if (fH2i.x != 0.0f || fH2i.y != 0.0f || fH2i.z != 0.0f)
                {
                    atomicAdd(&s_fi[6][ii], fH2i.x); atomicAdd(&s_fi[7][ii], fH2i.y); atomicAdd(&s_fi[8][ii], fH2i.z);
                }
                if (isSelf)
                {
                    if (fOj.x != 0.0f || fOj.y != 0.0f || fOj.z != 0.0f)
                    {
                        atomicAdd(&s_fi[0][jj], fOj.x); atomicAdd(&s_fi[1][jj], fOj.y); atomicAdd(&s_fi[2][jj], fOj.z);
                    }
                    if (fH1j.x != 0.0f || fH1j.y != 0.0f || fH1j.z != 0.0f)
                    {
                        atomicAdd(&s_fi[3][jj], fH1j.x); atomicAdd(&s_fi[4][jj], fH1j.y); atomicAdd(&s_fi[5][jj], fH1j.z);
                    }
                    if (fH2j.x != 0.0f || fH2j.y != 0.0f || fH2j.z != 0.0f)
                    {
                        atomicAdd(&s_fi[6][jj], fH2j.x); atomicAdd(&s_fi[7][jj], fH2j.y); atomicAdd(&s_fi[8][jj], fH2j.z);
                    }
                }
                else
                {
                    if (fOj.x != 0.0f || fOj.y != 0.0f || fOj.z != 0.0f)
                    {
                        atomicAdd(&s_fj[0][jj], fOj.x); atomicAdd(&s_fj[1][jj], fOj.y); atomicAdd(&s_fj[2][jj], fOj.z);
                    }
                    if (fH1j.x != 0.0f || fH1j.y != 0.0f || fH1j.z != 0.0f)
                    {
                        atomicAdd(&s_fj[3][jj], fH1j.x); atomicAdd(&s_fj[4][jj], fH1j.y); atomicAdd(&s_fj[5][jj], fH1j.z);
                    }
                    if (fH2j.x != 0.0f || fH2j.y != 0.0f || fH2j.z != 0.0f)
                    {
                        atomicAdd(&s_fj[6][jj], fH2j.x); atomicAdd(&s_fj[7][jj], fH2j.y); atomicAdd(&s_fj[8][jj], fH2j.z);
                    }
                }
            }
            __syncthreads();

            // Stage 3: Coalesced 16-water global writeback for j-tile (ONLY if any pair was active!)
            if (!isSelf && (nCore + nShell > 0) && tid < jLen)
            {
                const int wj = jStart + tid;
                const float ox = s_fj[0][tid], oy = s_fj[1][tid], oz = s_fj[2][tid];
                const float hx = s_fj[3][tid], hy = s_fj[4][tid], hz = s_fj[5][tid];
                const float kx = s_fj[6][tid], ky = s_fj[7][tid], kz = s_fj[8][tid];
                if (ox != 0.0f || oy != 0.0f || oz != 0.0f)
                {
                    atomicAdd(&W.fNbO[wj].x, ox); atomicAdd(&W.fNbO[wj].y, oy); atomicAdd(&W.fNbO[wj].z, oz);
                }
                if (hx != 0.0f || hy != 0.0f || hz != 0.0f)
                {
                    atomicAdd(&W.fNbH1[wj].x, hx); atomicAdd(&W.fNbH1[wj].y, hy); atomicAdd(&W.fNbH1[wj].z, hz);
                }
                if (kx != 0.0f || ky != 0.0f || kz != 0.0f)
                {
                    atomicAdd(&W.fNbH2[wj].x, kx); atomicAdd(&W.fNbH2[wj].y, ky); atomicAdd(&W.fNbH2[wj].z, kz);
                }
            }
            __syncthreads();
        }

        // Intra-water Ewald exclusions (evaluated once per i-water on part == 0) + final coalesced i-tile writeback!
        if (tid < iLen)
        {
            float3 fOi  = make_float3(s_fi[0][tid], s_fi[1][tid], s_fi[2][tid]);
            float3 fH1i = make_float3(s_fi[3][tid], s_fi[4][tid], s_fi[5][tid]);
            float3 fH2i = make_float3(s_fi[6][tid], s_fi[7][tid], s_fi[8][tid]);
            if (part == 0)
            {
                const float4 io4  = s_iO[tid];
                const float4 ih14 = s_iH1[tid];
                const float4 ih24 = s_iH2[tid];
                aaEvalWaterIntraExcl<CalcEV>(
                    make_float3(io4.x, io4.y, io4.z),
                    make_float3(ih14.x, ih14.y, ih14.z),
                    make_float3(ih24.x, ih24.y, ih24.z),
                    b.box, b.invBox, p, fOi, fH1i, fH2i, eExcl, vir);
            }
            const int wi = iStart + tid;
            if (fOi.x != 0.0f || fOi.y != 0.0f || fOi.z != 0.0f)
            {
                atomicAdd(&W.fNbO[wi].x, fOi.x); atomicAdd(&W.fNbO[wi].y, fOi.y); atomicAdd(&W.fNbO[wi].z, fOi.z);
            }
            if (fH1i.x != 0.0f || fH1i.y != 0.0f || fH1i.z != 0.0f)
            {
                atomicAdd(&W.fNbH1[wi].x, fH1i.x); atomicAdd(&W.fNbH1[wi].y, fH1i.y); atomicAdd(&W.fNbH1[wi].z, fH1i.z);
            }
            if (fH2i.x != 0.0f || fH2i.y != 0.0f || fH2i.z != 0.0f)
            {
                atomicAdd(&W.fNbH2[wi].x, fH2i.x); atomicAdd(&W.fNbH2[wi].y, fH2i.y); atomicAdd(&W.fNbH2[wi].z, fH2i.z);
            }
        }
    }

    if constexpr (CalcEV)
    {
        __shared__ double s_buf[64 * 9];
        s_buf[tid * 9 + 0] = eLj;
        s_buf[tid * 9 + 1] = eCoul;
        s_buf[tid * 9 + 2] = eExcl;
        for (int c = 0; c < 6; ++c) s_buf[tid * 9 + 3 + c] = vir[c];
        __syncthreads();
        for (int off = 32; off > 0; off >>= 1)
        {
            if (tid < off)
            {
                for (int c = 0; c < 9; ++c) s_buf[tid * 9 + c] += s_buf[(tid + off) * 9 + c];
            }
            __syncthreads();
        }
        if (tid == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerLjSr],     s_buf[0]);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulSr],   s_buf[1]);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulExcl], s_buf[2]);
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialForce[c], s_buf[3 + c]);
            if (blockIdx.x == 0)
            {
                aaAtomicAddDouble(&d_acc->energy[kEnerCoulSelf], p.ewaldSelfEnergy);
                if (fabsf(p.totalCharge) > 1.0e-4f)
                {
                    const AaBoxState b0 = *d_box;
                    const double qTot = double(p.totalCharge);
                    const double eBg  = -0.5 * double(p.fc) * kPi * qTot * qTot
                                        / (double(b0.volume) * double(p.ewaldBeta2));
                    aaAtomicAddDouble(&d_acc->energy[kEnerCoulBackground], eBg);
                    const double vc = -eBg / double(b0.volume);
                    aaAtomicAddDouble(&d_acc->virialPme[0], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[1], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[2], vc);
                }
            }
        }
    }
}

inline void launchTile16FullRebuild(
    AaWaterArrays          W,
    AaSoluteArrays         S,
    AaListWorkspace&       ws,
    AaTile16ListWorkspace& tws,
    const AaBoxState*      d_box,
    const AaListConfig&    cfg,
    AaAccumulators*        d_acc,
    cudaStream_t           stream)
{
    if (W.nWaters <= 0) return;
    aaClusterZeroColsKernel<<<1, 256, 0, stream>>>(tws.nCols, tws.d_colCount);
    const int wBlocks = (W.nWaters + 127) / 128;
    aaClusterCountColsKernel<<<wBlocks, 128, 0, stream>>>(
        W.nWaters, tws.nxy, W.wO, d_box, tws.d_colCount, tws.d_waterCol, tws.d_waterSlot);
    aaTile16PrefixColsKernel<<<1, 1, 0, stream>>>(
        tws.nCols, tws.maxTiles, tws.d_colCount, tws.d_colStart, tws.d_colTileBase, tws.d_nTiles, d_acc);
    aaTile16ScatterToColsKernel<<<wBlocks, 128, 0, stream>>>(W, ws, tws, d_box);
    aaTile16SortColsZAndEmitKernel<<<tws.nCols, kMaxWatersPerCol, 0, stream>>>(W, ws, tws, d_box);

    const int tWarpBlocks = (tws.maxTiles + 3) / 4; // 4 warps = 128 threads/block
    aaBuildTile16HalfListKernel<<<tWarpBlocks, 128, 0, stream>>>(tws, d_box, cfg, d_acc);

    if (S.nSolute > 0)
    {
        aaListBuildSoluteWaterKernel<<<S.nSolute, 128, 0, stream>>>(
            S.nSolute, W.nWaters, S.xq, W.wO, d_box, ws.d_nbrSW, ws.d_countSW, cfg, d_acc);
    }
}

inline void launchTile16Prune(
    AaWaterArrays          W,
    AaTile16ListWorkspace& tws,
    const AaBoxState*      d_box,
    const AaListConfig&    cfg,
    AaAccumulators*        d_acc,
    cudaStream_t           stream)
{
    if (W.nWaters <= 0) return;
    const int aabbBlocks  = (tws.maxTiles + 7) / 8; // 8 tiles x 16 lanes = 128 threads/block
    aaTile16UpdateAabbKernel<<<aabbBlocks, 128, 0, stream>>>(W.wO, tws, d_box);
    const int tWarpBlocks = (tws.maxTiles + 3) / 4;
    aaPruneTile16InnerKernel<<<tWarpBlocks, 128, 0, stream>>>(tws, d_box, cfg, d_acc);
}

inline void launchWaterTile16HalfNb(
    AaWaterArrays          W,
    const AaBoxState*      d_box,
    AaTile16ListWorkspace& tws,
    bool                   calcEV,
    AaPhysicsParams        p,
    AaAccumulators*        d_acc,
    cudaStream_t           stream,
    bool                   zeroForceBuffers = true,
    const float*           d_ewaldG = nullptr,
    const AaEwaldPoly13*   poly13 = nullptr)
{
#ifdef GMX5X_AA_LEGACY_M5_MODES
    if (W.nWaters <= 0) return;
    if (zeroForceBuffers)
    {
        cudaMemsetAsync(W.fNbO,  0, size_t(W.nWaters) * sizeof(float4), stream);
        cudaMemsetAsync(W.fNbH1, 0, size_t(W.nWaters) * sizeof(float4), stream);
        cudaMemsetAsync(W.fNbH2, 0, size_t(W.nWaters) * sizeof(float4), stream);
    }
    const int blocks = 2 * tws.maxTiles;
    if (poly13 != nullptr)
    {
        if (calcEV) aaWaterTile16HalfKernel<true,  2><<<blocks, 64, 0, stream>>>(W, d_box, tws, p, d_acc, nullptr, *poly13);
        else        aaWaterTile16HalfKernel<false, 2><<<blocks, 64, 0, stream>>>(W, d_box, tws, p, d_acc, nullptr, *poly13);
    }
    else if (d_ewaldG != nullptr)
    {
        if (calcEV) aaWaterTile16HalfKernel<true,  1><<<blocks, 64, 0, stream>>>(W, d_box, tws, p, d_acc, d_ewaldG);
        else        aaWaterTile16HalfKernel<false, 1><<<blocks, 64, 0, stream>>>(W, d_box, tws, p, d_acc, d_ewaldG);
    }
    else
    {
        if (calcEV) aaWaterTile16HalfKernel<true,  0><<<blocks, 64, 0, stream>>>(W, d_box, tws, p, d_acc);
        else        aaWaterTile16HalfKernel<false, 0><<<blocks, 64, 0, stream>>>(W, d_box, tws, p, d_acc);
    }
#else
    (void)W; (void)d_box; (void)tws; (void)calcEV; (void)p; (void)d_acc; (void)stream;
    (void)zeroForceBuffers; (void)d_ewaldG; (void)poly13;
#endif
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_WATER_TILE16_NB_CUH
