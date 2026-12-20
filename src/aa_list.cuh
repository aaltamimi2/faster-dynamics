// K1: GPU-resident spatial cell sort and dual neighbor list for water molecules & solute atoms.
// Owned by NOVA (0.5). Zero CPU pair search; 100% CUDA-graph capture compatible.
//
// Water molecules (nWaters) are sorted as rigid (O, H1, H2) triples into contiguous orthorhombic
// spatial cells by Oxygen coordinate. Because max |r_H - r_O| = dOH = 0.09572 nm, any atom-atom
// pair inside rc = 1.20 nm satisfies r_OO <= rc + 2*dOH = 1.3915 nm.
//
// Completeness invariant (audited by G0):
//   Every pair (i, j) with r_OO < rInnerOO is guaranteed to appear in innerNbrs[i*maxInner + k]
//   for 0 <= k < innerCount[i]. Capacity overflow sets kFlagListOverflow fail-closed.
#ifndef GMX5X_AA_LIST_CUH
#define GMX5X_AA_LIST_CUH

#include "aa_types.cuh"
#include <cstdint>

namespace gmx5x
{
namespace aa
{

constexpr int kMaxGridCells      = 4096;
constexpr int kDefaultMaxOuterWW = 768;  // Full list per water (~450-550 at rOuterOO=1.53 nm)
constexpr int kDefaultMaxInnerWW = 512;  // Full list per water (~380-430 at rInnerOO=1.44 nm)
constexpr int kDefaultMaxHalfOut = 416;  // Half list per water (j > i)
constexpr int kDefaultMaxHalfIn  = 288;  // Half list per water (j > i)
constexpr int kDefaultMaxSW      = 1024; // Waters within rOuterSW of one solute atom

struct AaListConfig
{
    float rOuterOO;      // e.g. rc + 2*dOH + 0.14 = 1.532 nm
    float rInnerOO;      // e.g. rc + 2*dOH + 0.05 = 1.442 nm
    float rOuterSW;      // e.g. rc + dOH + 0.14   = 1.436 nm
    float bufOuterOO;    // Exact margin above rc + 2*dOH (for K6 staleness guard: 2*d_max < bufOuterOO)
    float bufInnerOO;    // Exact margin above rc + 2*dOH (for K6 staleness guard: 2*d_max < bufInnerOO)
    float bufOuterSW;    // Exact margin above rc + dOH   (for K6 solute-water staleness guard)
    int   cellsPerRlist; // 2 -> ~7x7x7 = 343 cells on 6.0 nm box; scan [-2, +2]^3
    int   maxOuterWW;
    int   maxInnerWW;
    int   maxSolWater;
    int   useHalfList;   // 0 = full list (zero-atomic M1), 1 = half list (j > i, M3)
};

inline AaListConfig makeDefaultListConfig(float rc = 1.20f, float dOH = 0.09572f, bool useHalfList = false)
{
    AaListConfig cfg{};
    cfg.bufOuterOO    = 0.14f;
    cfg.bufInnerOO    = 0.05f;
    cfg.bufOuterSW    = 0.14f;
    cfg.rOuterOO      = rc + 2.0f * dOH + cfg.bufOuterOO;
    cfg.rInnerOO      = rc + 2.0f * dOH + cfg.bufInnerOO;
    cfg.rOuterSW      = rc + dOH + cfg.bufOuterSW;
    cfg.cellsPerRlist = 2;
    cfg.maxOuterWW    = useHalfList ? kDefaultMaxHalfOut : kDefaultMaxOuterWW;
    cfg.maxInnerWW    = useHalfList ? kDefaultMaxHalfIn  : kDefaultMaxInnerWW;
    cfg.maxSolWater   = kDefaultMaxSW;
    cfg.useHalfList   = useHalfList ? 1 : 0;
    return cfg;
}

// Device-resident mutable cell grid dimensions (computed on GPU from live AaBoxState)
struct AaCellGrid
{
    int   nx, ny, nz, nCells;
    float invCellX, invCellY, invCellZ;
    int   reach; // cell search radius = cellsPerRlist (1 or 2)
};

// Device workspace for K1 spatial sort & neighbor lists (allocated once before graph capture)
struct AaListWorkspace
{
    AaCellGrid* d_grid;          // [1] live cell dims
    int*        d_cellCount;     // [kMaxGridCells]
    int*        d_cellStart;     // [kMaxGridCells]
    int*        d_cellEnd;       // [kMaxGridCells]
    int*        d_waterCell;     // [nWaters]
    int*        d_waterSlot;     // [nWaters]
    // Ping-pong staging buffers for in-place GPU water spatial sort
    float4*     d_tmpWO;
    float4*     d_tmpWH1;
    float4*     d_tmpWH2;
    float4*     d_tmpVO;
    float4*     d_tmpVH1;
    float4*     d_tmpVH2;
    int*        d_tmpOrigIdx;
    // Water-Water dual list (uint16_t supports up to 65,535 water molecules = 196,605 water atoms)
    uint16_t*   d_outerWW;       // [nWaters * maxOuterWW]
    int*        d_outerCountWW;  // [nWaters]
    uint16_t*   d_innerWW;       // [nWaters * maxInnerWW]
    int*        d_innerCountWW;  // [nWaters]
    // Solute-Water list
    uint16_t*   d_nbrSW;         // [nSolute * maxSolWater]
    int*        d_countSW;       // [nSolute]
    // Device-side staleness-audit step stamps (optional; non-null -> updated inside graph by K1)
    int64_t*    d_lastBuildStep; // [1] step index of last outer rebuild
    int64_t*    d_lastPruneStep; // [1] step index of last inner prune
};

#ifdef __CUDACC__

// Step 1: Compute live cell dimensions from device box and zero cell counts.
__global__ void aaListInitGridKernel(
    const AaBoxState* __restrict__ d_box,
    AaCellGrid* __restrict__       d_grid,
    int* __restrict__              d_cellCount,
    float                          rOuterOO,
    int                            cellsPerRlist,
    AaAccumulators* __restrict__   d_acc)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        const AaBoxState b = *d_box;
        if (b.box.x <= 2.0f * rOuterOO || b.box.y <= 2.0f * rOuterOO || b.box.z <= 2.0f * rOuterOO)
        {
            atomicOr(&d_acc->overflowFlags, kFlagBoxTooSmall);
        }
        const float targetW = rOuterOO / float(cellsPerRlist);
        int nx = int(floorf(b.box.x / targetW));
        int ny = int(floorf(b.box.y / targetW));
        int nz = int(floorf(b.box.z / targetW));
        const int minDim = 2 * cellsPerRlist + 1;
        if (nx < minDim) nx = minDim;
        if (ny < minDim) ny = minDim;
        if (nz < minDim) nz = minDim;
        // Guard total cells <= kMaxGridCells
        while (nx * ny * nz > kMaxGridCells && (nx > minDim || ny > minDim || nz > minDim))
        {
            if (nx >= ny && nx >= nz && nx > minDim) --nx;
            else if (ny >= nz && ny > minDim) --ny;
            else if (nz > minDim) --nz;
            else break;
        }
        AaCellGrid g{};
        g.nx       = nx;
        g.ny       = ny;
        g.nz       = nz;
        g.nCells   = nx * ny * nz;
        g.invCellX = float(nx) * b.invBox.x;
        g.invCellY = float(ny) * b.invBox.y;
        g.invCellZ = float(nz) * b.invBox.z;
        g.reach    = cellsPerRlist;
        *d_grid    = g;
    }
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < kMaxGridCells)
    {
        d_cellCount[tid] = 0;
    }
}

AA_D int aaWrapCell(int c, int n)
{
    if (c < 0) c += n;
    else if (c >= n) c -= n;
    return c;
}

AA_D int aaCoordToCellIdx(float3 pos, const AaBoxState& b, const AaCellGrid& g)
{
    float fx = pos.x * b.invBox.x;
    float fy = pos.y * b.invBox.y;
    float fz = pos.z * b.invBox.z;
    fx -= floorf(fx);
    fy -= floorf(fy);
    fz -= floorf(fz);
    int cx = int(fx * float(g.nx));
    int cy = int(fy * float(g.ny));
    int cz = int(fz * float(g.nz));
    if (cx >= g.nx) cx = g.nx - 1;
    if (cy >= g.ny) cy = g.ny - 1;
    if (cz >= g.nz) cz = g.nz - 1;
    if (cx < 0) cx = 0;
    if (cy < 0) cy = 0;
    if (cz < 0) cz = 0;
    return (cz * g.ny + cy) * g.nx + cx;
}

// Step 2: Assign each water molecule to its Oxygen spatial cell & record slot offset.
__global__ void aaListCountWatersKernel(
    int                            nWaters,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    const AaCellGrid* __restrict__ d_grid,
    int* __restrict__              d_cellCount,
    int* __restrict__              d_waterCell,
    int* __restrict__              d_waterSlot)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nWaters) return;
    const AaBoxState b = *d_box;
    const AaCellGrid g = *d_grid;
    const float4 o     = wO[w];
    const int c        = aaCoordToCellIdx(make_float3(o.x, o.y, o.z), b, g);
    d_waterCell[w]     = c;
    d_waterSlot[w]     = atomicAdd(&d_cellCount[c], 1);
}

// Step 3: Single-block exclusive prefix sum over d_cellCount[0..nCells-1] (nCells <= 4096).
__global__ void aaListPrefixSumCellsKernel(
    const AaCellGrid* __restrict__ d_grid,
    const int* __restrict__        d_cellCount,
    int* __restrict__              d_cellStart,
    int* __restrict__              d_cellEnd)
{
    __shared__ int s_chunk[256];
    const int nCells = d_grid->nCells;
    const int tid    = threadIdx.x; // launch 256 threads, 1 block
    const int stride = (nCells + blockDim.x - 1) / blockDim.x;
    const int lo     = tid * stride;
    const int hi     = (lo + stride < nCells) ? (lo + stride) : nCells;

    int localSum = 0;
    for (int c = lo; c < hi; ++c) localSum += d_cellCount[c];
    s_chunk[tid] = localSum;
    __syncthreads();

    // Hillis-Steele inclusive scan on 256 chunk sums
    for (int off = 1; off < 256; off <<= 1)
    {
        int add = (tid >= off) ? s_chunk[tid - off] : 0;
        __syncthreads();
        s_chunk[tid] += add;
        __syncthreads();
    }
    int base = (tid > 0) ? s_chunk[tid - 1] : 0;
    for (int c = lo; c < hi; ++c)
    {
        const int cnt  = d_cellCount[c];
        d_cellStart[c] = base;
        base          += cnt;
        d_cellEnd[c]   = base;
    }
}

// Step 4a: Scatter waters into spatially sorted staging buffers (rigid O, H1, H2, v, origIdx).
// Also wraps O into primary box [0, L) shifting H1, H2 by the EXACT same integer box vector!
__global__ void aaListScatterWatersKernel(
    AaWaterArrays                  W,
    AaListWorkspace                ws,
    const AaBoxState* __restrict__ d_box)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W.nWaters) return;
    const int dst = ws.d_cellStart[ws.d_waterCell[w]] + ws.d_waterSlot[w];
    const AaBoxState b = *d_box;

    float4 o  = W.wO[w];
    float4 h1 = W.wH1[w];
    float4 h2 = W.wH2[w];
    // First ensure H1, H2 are in the same periodic image as O (heals any PBC-split input water!)
    h1.x -= rintf((h1.x - o.x) * b.invBox.x) * b.box.x;
    h1.y -= rintf((h1.y - o.y) * b.invBox.y) * b.box.y;
    h1.z -= rintf((h1.z - o.z) * b.invBox.z) * b.box.z;
    h2.x -= rintf((h2.x - o.x) * b.invBox.x) * b.box.x;
    h2.y -= rintf((h2.y - o.y) * b.invBox.y) * b.box.y;
    h2.z -= rintf((h2.z - o.z) * b.invBox.z) * b.box.z;
    // Wrap molecule rigidly by Oxygen shift so intramolecular bonds stay unbroken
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

// Step 4b: Copy spatially sorted staging buffers back into canonical AaWaterArrays.
__global__ void aaListCopyBackWatersKernel(AaWaterArrays W, AaListWorkspace ws)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W.nWaters) return;
    W.wO[w]      = ws.d_tmpWO[w];
    W.wH1[w]     = ws.d_tmpWH1[w];
    W.wH2[w]     = ws.d_tmpWH2[w];
    W.vO[w]      = ws.d_tmpVO[w];
    W.vH1[w]     = ws.d_tmpVH1[w];
    W.vH2[w]     = ws.d_tmpVH2[w];
    W.origIdx[w] = ws.d_tmpOrigIdx[w];
}

// Step 5: Build Water-Water outer AND initial inner neighbor lists in one pass (1 thread / water).
template<bool HalfList>
__global__ void aaListBuildWaterPairsKernel(
    int                            nWaters,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    const AaCellGrid* __restrict__ d_grid,
    const int* __restrict__        d_cellStart,
    const int* __restrict__        d_cellEnd,
    uint16_t* __restrict__         d_outerWW,
    int* __restrict__              d_outerCountWW,
    uint16_t* __restrict__         d_innerWW,
    int* __restrict__              d_innerCountWW,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nWaters) return;

    const AaBoxState b  = *d_box;
    const AaCellGrid g  = *d_grid;
    const float4 oi     = wO[i];
    const float3 pi     = make_float3(oi.x, oi.y, oi.z);
    const float rOut2   = cfg.rOuterOO * cfg.rOuterOO;
    const float rIn2    = cfg.rInnerOO * cfg.rInnerOO;

    const int myCell = aaCoordToCellIdx(pi, b, g);
    const int cx0    = myCell % g.nx;
    const int cy0    = (myCell / g.nx) % g.ny;
    const int cz0    = myCell / (g.nx * g.ny);
    const int reach  = g.reach;

    int nOut = 0;
    int nIn  = 0;
    const int outBase = i * cfg.maxOuterWW;
    const int inBase  = i * cfg.maxInnerWW;
    int overflow      = 0;

    for (int dz = -reach; dz <= reach; ++dz)
    {
        const int cz = aaWrapCell(cz0 + dz, g.nz);
        for (int dy = -reach; dy <= reach; ++dy)
        {
            const int cy = aaWrapCell(cy0 + dy, g.ny);
            for (int dx = -reach; dx <= reach; ++dx)
            {
                const int cx   = aaWrapCell(cx0 + dx, g.nx);
                const int cell = (cz * g.ny + cy) * g.nx + cx;
                const int beg  = d_cellStart[cell];
                const int end  = d_cellEnd[cell];
                for (int j = beg; j < end; ++j)
                {
                    if (HalfList)
                    {
                        if (j <= i) continue;
                    }
                    else
                    {
                        if (j == i) continue;
                    }
                    const float4 oj = __ldg(&wO[j]);
                    const float3 dr = aaMinImage(pi, make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
                    const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
                    if (r2 < rOut2)
                    {
                        if (nOut < cfg.maxOuterWW)
                        {
                            d_outerWW[outBase + nOut] = uint16_t(j);
                            ++nOut;
                        }
                        else
                        {
                            overflow = 1;
                        }
                        if (r2 < rIn2)
                        {
                            if (nIn < cfg.maxInnerWW)
                            {
                                d_innerWW[inBase + nIn] = uint16_t(j);
                                ++nIn;
                            }
                            else
                            {
                                overflow = 1;
                            }
                        }
                    }
                }
            }
        }
    }
    d_outerCountWW[i] = nOut;
    d_innerCountWW[i] = nIn;
    if (overflow)
    {
        atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
    }
}

// Fast mid-epoch prune: filter outerWW -> innerWW using live O positions (~8 us on RTX 4090).
__global__ void aaListPruneWaterInnerKernel(
    int                            nWaters,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    const uint16_t* __restrict__   d_outerWW,
    const int* __restrict__        d_outerCountWW,
    uint16_t* __restrict__         d_innerWW,
    int* __restrict__              d_innerCountWW,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nWaters) return;

    const AaBoxState b = *d_box;
    const float4 oi    = wO[i];
    const float3 pi    = make_float3(oi.x, oi.y, oi.z);
    const float rIn2   = cfg.rInnerOO * cfg.rInnerOO;
    const int nOut     = d_outerCountWW[i];
    const int outBase  = i * cfg.maxOuterWW;
    const int inBase   = i * cfg.maxInnerWW;

    int nIn      = 0;
    int overflow = 0;
    for (int k = 0; k < nOut; ++k)
    {
        const int j     = int(d_outerWW[outBase + k]);
        const float4 oj = __ldg(&wO[j]);
        const float3 dr = aaMinImage(pi, make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
        const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
        if (r2 < rIn2)
        {
            if (nIn < cfg.maxInnerWW)
            {
                d_innerWW[inBase + nIn] = uint16_t(j);
                ++nIn;
            }
            else
            {
                overflow = 1;
            }
        }
    }
    d_innerCountWW[i] = nIn;
    if (overflow)
    {
        atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
    }
}

// Step 6: Build Solute-Water neighbor list directly from the sorted water cells (1 thread / solute).
__global__ void aaListBuildSoluteWaterKernel(
    int                            nSolute,
    const float4* __restrict__     xSol,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    const AaCellGrid* __restrict__ d_grid,
    const int* __restrict__        d_cellStart,
    const int* __restrict__        d_cellEnd,
    uint16_t* __restrict__         d_nbrSW,
    int* __restrict__              d_countSW,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nSolute) return;

    const AaBoxState b = *d_box;
    const AaCellGrid g = *d_grid;
    const float4 xs    = xSol[s];
    const float3 ps    = make_float3(xs.x, xs.y, xs.z);
    const float rOut2  = cfg.rOuterSW * cfg.rOuterSW;

    const int myCell = aaCoordToCellIdx(ps, b, g);
    const int cx0    = myCell % g.nx;
    const int cy0    = (myCell / g.nx) % g.ny;
    const int cz0    = myCell / (g.nx * g.ny);
    const int reach  = g.reach;

    const int base = s * cfg.maxSolWater;
    int cnt        = 0;
    int overflow   = 0;

    for (int dz = -reach; dz <= reach; ++dz)
    {
        const int cz = aaWrapCell(cz0 + dz, g.nz);
        for (int dy = -reach; dy <= reach; ++dy)
        {
            const int cy = aaWrapCell(cy0 + dy, g.ny);
            for (int dx = -reach; dx <= reach; ++dx)
            {
                const int cx   = aaWrapCell(cx0 + dx, g.nx);
                const int cell = (cz * g.ny + cy) * g.nx + cx;
                const int beg  = d_cellStart[cell];
                const int end  = d_cellEnd[cell];
                for (int w = beg; w < end; ++w)
                {
                    const float4 ow = __ldg(&wO[w]);
                    const float3 dr = aaMinImage(ps, make_float3(ow.x, ow.y, ow.z), b.box, b.invBox);
                    const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
                    if (r2 < rOut2)
                    {
                        if (cnt < cfg.maxSolWater)
                        {
                            d_nbrSW[base + cnt] = uint16_t(w);
                            ++cnt;
                        }
                        else
                        {
                            overflow = 1;
                        }
                    }
                }
            }
        }
    }
    d_countSW[s] = cnt;
    if (overflow)
    {
        atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
    }
}

__global__ void aaListStampStepKernel(int64_t* __restrict__ d_dst, int64_t stepVal)
{
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_dst != nullptr)
    {
        *d_dst = stepVal;
    }
}

// Host launch wrapper: Phase 1 (spatial cell sort ONLY; coordinates finalize here so K6 can snapshot
// displacement reference arrays immediately after launchListSortWaters or after launchListRebuild!).
inline void launchListSortWaters(
    AaWaterArrays     W,
    AaListWorkspace   ws,
    const AaBoxState* d_box,
    AaListConfig      cfg,
    AaAccumulators*   d_acc,
    cudaStream_t      stream)
{
    const int gridBlocks = (kMaxGridCells + 255) / 256;
    aaListInitGridKernel<<<gridBlocks, 256, 0, stream>>>(
        d_box, ws.d_grid, ws.d_cellCount, cfg.rOuterOO, cfg.cellsPerRlist, d_acc);

    if (W.nWaters > 0)
    {
        const int wBlocks = (W.nWaters + 127) / 128;
        aaListCountWatersKernel<<<wBlocks, 128, 0, stream>>>(
            W.nWaters, W.wO, d_box, ws.d_grid, ws.d_cellCount, ws.d_waterCell, ws.d_waterSlot);
        aaListPrefixSumCellsKernel<<<1, 256, 0, stream>>>(
            ws.d_grid, ws.d_cellCount, ws.d_cellStart, ws.d_cellEnd);
        aaListScatterWatersKernel<<<wBlocks, 128, 0, stream>>>(W, ws, d_box);
        aaListCopyBackWatersKernel<<<wBlocks, 128, 0, stream>>>(W, ws);
    }
}

// Host launch wrapper: Phase 2 (build outerWW, innerWW, and nbrSW from already-sorted waters).
inline void launchListBuildPairs(
    AaWaterArrays     W,
    AaSoluteArrays    S,
    AaListWorkspace   ws,
    const AaBoxState* d_box,
    AaListConfig      cfg,
    AaAccumulators*   d_acc,
    cudaStream_t      stream,
    int64_t           step = -1)
{
    if (W.nWaters > 0)
    {
        const int wBlocks = (W.nWaters + 127) / 128;
        if (cfg.useHalfList)
        {
            aaListBuildWaterPairsKernel<true><<<wBlocks, 128, 0, stream>>>(
                W.nWaters, W.wO, d_box, ws.d_grid, ws.d_cellStart, ws.d_cellEnd,
                ws.d_outerWW, ws.d_outerCountWW, ws.d_innerWW, ws.d_innerCountWW, cfg, d_acc);
        }
        else
        {
            aaListBuildWaterPairsKernel<false><<<wBlocks, 128, 0, stream>>>(
                W.nWaters, W.wO, d_box, ws.d_grid, ws.d_cellStart, ws.d_cellEnd,
                ws.d_outerWW, ws.d_outerCountWW, ws.d_innerWW, ws.d_innerCountWW, cfg, d_acc);
        }
    }

    if (S.nSolute > 0 && W.nWaters > 0)
    {
        const int sBlocks = (S.nSolute + 63) / 64;
        aaListBuildSoluteWaterKernel<<<sBlocks, 64, 0, stream>>>(
            S.nSolute, S.xq, W.wO, d_box, ws.d_grid, ws.d_cellStart, ws.d_cellEnd,
            ws.d_nbrSW, ws.d_countSW, cfg, d_acc);
    }

    if (step >= 0 && ws.d_lastBuildStep != nullptr)
    {
        aaListStampStepKernel<<<1, 1, 0, stream>>>(ws.d_lastBuildStep, step);
        if (ws.d_lastPruneStep != nullptr)
        {
            aaListStampStepKernel<<<1, 1, 0, stream>>>(ws.d_lastPruneStep, step);
        }
    }
}

// Host launch wrapper: full GPU spatial sort + outer/inner list build (100% graph-capturable).
inline void launchListRebuild(
    AaWaterArrays     W,
    AaSoluteArrays    S,
    AaListWorkspace   ws,
    const AaBoxState* d_box,
    AaListConfig      cfg,
    AaAccumulators*   d_acc,
    cudaStream_t      stream,
    int64_t           step = -1)
{
    launchListSortWaters(W, ws, d_box, cfg, d_acc, stream);
    launchListBuildPairs(W, S, ws, d_box, cfg, d_acc, stream, step);
}

inline void launchListPrune(
    AaWaterArrays     W,
    AaListWorkspace   ws,
    const AaBoxState* d_box,
    AaListConfig      cfg,
    AaAccumulators*   d_acc,
    cudaStream_t      stream,
    int64_t           step = -1)
{
    if (W.nWaters <= 0) return;
    const int wBlocks = (W.nWaters + 127) / 128;
    aaListPruneWaterInnerKernel<<<wBlocks, 128, 0, stream>>>(
        W.nWaters, W.wO, d_box, ws.d_outerWW, ws.d_outerCountWW,
        ws.d_innerWW, ws.d_innerCountWW, cfg, d_acc);
    if (step >= 0 && ws.d_lastPruneStep != nullptr)
    {
        aaListStampStepKernel<<<1, 1, 0, stream>>>(ws.d_lastPruneStep, step);
    }
}

// Host allocation / free helpers for AaListWorkspace (allocated once before graph capture).
inline bool allocateListWorkspace(AaListWorkspace& ws, int nWaters, int nSolute, const AaListConfig& cfg, bool allocPerWaterLists = true)
{
    ws = AaListWorkspace{};
    const size_t nw  = size_t(nWaters > 0 ? nWaters : 1);
    const size_t ns  = size_t(nSolute > 0 ? nSolute : 1);
    if (cudaMalloc(&ws.d_grid,          sizeof(AaCellGrid)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_cellCount,     kMaxGridCells * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_cellStart,     kMaxGridCells * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_cellEnd,       kMaxGridCells * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_waterCell,     nw * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_waterSlot,     nw * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_tmpWO,         nw * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_tmpWH1,        nw * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_tmpWH2,        nw * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_tmpVO,         nw * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_tmpVH1,        nw * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_tmpVH2,        nw * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_tmpOrigIdx,    nw * sizeof(int)) != cudaSuccess) return false;
    if (allocPerWaterLists)
    {
        if (cudaMalloc(&ws.d_outerWW,      nw * size_t(cfg.maxOuterWW) * sizeof(uint16_t)) != cudaSuccess) return false;
        if (cudaMalloc(&ws.d_outerCountWW, nw * sizeof(int)) != cudaSuccess) return false;
        if (cudaMalloc(&ws.d_innerWW,      nw * size_t(cfg.maxInnerWW) * sizeof(uint16_t)) != cudaSuccess) return false;
        if (cudaMalloc(&ws.d_innerCountWW, nw * sizeof(int)) != cudaSuccess) return false;
    }
    if (cudaMalloc(&ws.d_nbrSW,         ns * size_t(cfg.maxSolWater) * sizeof(uint16_t)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_countSW,       ns * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_lastBuildStep, sizeof(int64_t)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_lastPruneStep, sizeof(int64_t)) != cudaSuccess) return false;
    return true;
}

inline void freeListWorkspace(AaListWorkspace& ws)
{
    cudaFree(ws.d_grid);
    cudaFree(ws.d_cellCount);
    cudaFree(ws.d_cellStart);
    cudaFree(ws.d_cellEnd);
    cudaFree(ws.d_waterCell);
    cudaFree(ws.d_waterSlot);
    cudaFree(ws.d_tmpWO);
    cudaFree(ws.d_tmpWH1);
    cudaFree(ws.d_tmpWH2);
    cudaFree(ws.d_tmpVO);
    cudaFree(ws.d_tmpVH1);
    cudaFree(ws.d_tmpVH2);
    cudaFree(ws.d_tmpOrigIdx);
    cudaFree(ws.d_outerWW);
    cudaFree(ws.d_outerCountWW);
    cudaFree(ws.d_innerWW);
    cudaFree(ws.d_innerCountWW);
    cudaFree(ws.d_nbrSW);
    cudaFree(ws.d_countSW);
    cudaFree(ws.d_lastBuildStep);
    cudaFree(ws.d_lastPruneStep);
    ws = AaListWorkspace{};
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_LIST_CUH
