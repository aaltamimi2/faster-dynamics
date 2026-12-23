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

constexpr int kListCellCapMin    = 4096;    // Smallest cell table (the fixed size up to M5: same memory & launch grid)
constexpr int kListCellCapMax    = 1 << 22; // Largest cell table (4,194,304 cells, 50 MB)
constexpr int kDefaultMaxOuterWW = 1280; // Full list per water (safe up to rOuterOO=1.75 nm at nstlist=50!)
constexpr int kDefaultMaxInnerWW = 640;  // Full list per water (~412 at rInnerOO=1.446 nm, rho=33.4/nm^3)
constexpr int kDefaultMaxHalfOut = 640;  // Parity-balanced half list per water (safe up to nstlist=50!)
constexpr int kDefaultMaxHalfIn  = 320;  // Parity-balanced half list per water (~206 +/- 12)
constexpr int kDefaultMaxSW      = 1280; // Waters within rOuterSW of one solute atom (safe up to nstlist=50!)

// Exact symmetric torus-parity half-list ownership:
// For every unordered pair {i, j} (i != j), EXACTLY ONE of (i, j) or (j, i) is owned,
// AND every water i in [0, nWaters-1] owns ~50% of its neighbors (eliminates j>i load imbalance!).
AA_HD bool aaHalfOwnsWaterPair(int i, int j)
{
    return (i != j) && (((i ^ j) & 1) ? (i < j) : (i > j));
}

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
    // Hard-zero G0-L/H4 Verlet margins calibrated from real m1c (62k W7018 audits) & m2 (10k DDAO audits):
    //   - Water-Water outer (nstlist=25): d_max_O = 0.1094 nm -> 2*d_max_O = 0.219 nm < 0.260 nm (+19% margin)
    //   - Water-Water inner (prune=5):    d_max_in = 0.0198 nm -> 2*d_max_in = 0.040 nm < 0.055 nm (+39% margin)
    //   - Solute-Water outer (nstlist=25): light solute H d_max_S = 0.1513 nm -> d_S + d_O = 0.261 (2*d_S = 0.303) < 0.360 nm!
    cfg.bufOuterOO    = 0.26f;
    cfg.bufInnerOO    = 0.055f;
    cfg.bufOuterSW    = 0.36f;
    cfg.rOuterOO      = rc + 2.0f * dOH + cfg.bufOuterOO;
    cfg.rInnerOO      = rc + 2.0f * dOH + cfg.bufInnerOO;
    cfg.rOuterSW      = rc + dOH + cfg.bufOuterSW;
    cfg.cellsPerRlist = 2; // Proven fastest 3D-cell reach on 6 nm box (154 us vs 205 us at 3)
    cfg.maxOuterWW    = useHalfList ? kDefaultMaxHalfOut : kDefaultMaxOuterWW;
    cfg.maxInnerWW    = useHalfList ? kDefaultMaxHalfIn  : kDefaultMaxInnerWW;
    cfg.maxSolWater   = kDefaultMaxSW;
    cfg.useHalfList   = useHalfList ? 1 : 0;
    return cfg;
}

// Size of the cell table: four times the cells of pure water (33.4 molecules/nm^3), so up to 3/4 of the box may be
// solute, lipids or vacuum before aaListInitGridKernel has to widen the cells (lists stay exact, the scan gets slower).
// 7,018 waters -> 4,096 | 166,667 waters (500k atoms) -> 65,536 | 333,333 waters (1M atoms) -> 131,072.
inline int aaListCellCap(int nWaters, const AaListConfig& cfg)
{
    const int64_t minDim = 2 * int64_t(cfg.cellsPerRlist) + 1; // smallest grid of aaListInitGridKernel always fits
    const double  width  = double(cfg.rOuterOO) / double(cfg.cellsPerRlist);
    const double  cells  = 4.0 * double(nWaters) / (33.4 * width * width * width);
    int cap = kListCellCapMin;
    while ((double(cap) < cells || int64_t(cap) < minDim * minDim * minDim) && cap < kListCellCapMax) cap *= 2;
    return cap;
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
    int         cellCap;         // Entries of the three cell arrays (fixed at allocation -> fixed launch grid)
    int*        d_cellCount;     // [cellCap]
    int*        d_cellStart;     // [cellCap]
    int*        d_cellEnd;       // [cellCap]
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
    // Water-Water dual list: 32-bit water ids, row i starts at element size_t(i) * maxOuterWW (or maxInnerWW)
    uint32_t*   d_outerWW;       // [nWaters * maxOuterWW]
    int*        d_outerCountWW;  // [nWaters]
    uint32_t*   d_innerWW;       // [nWaters * maxInnerWW] (Two-Zone: contiguous [core..., shell...])
    int*        d_innerCountWW;  // [nWaters] total inner count (nCore + nMid + nFar)
    int*        d_coreCountWW;   // [nWaters] Core prefix count (rOO < rCorePrune)
    int*        d_midCountWW;    // [nWaters] Core+Mid prefix count (rOO < rMidPrune) for M5v 3-Zone!
    // Solute-Water list
    uint32_t*   d_nbrSW;         // [nSolute * maxSolWater] 32-bit water ids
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
    int                            cellCap,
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
        // Guard total cells <= cellCap (aaListCellCap() >= minDim^3, so the loop always gets there)
        while (int64_t(nx) * ny * nz > cellCap && (nx > minDim || ny > minDim || nz > minDim))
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
    if (tid < cellCap)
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

// Step 3: Single-block exclusive prefix sum over d_cellCount[0..nCells-1] (any nCells: each of 256 threads sums nCells/256 cells).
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

// Step 5: 8-lane sub-warp parallel Water-Water outer & inner pair list build (coalesced wO[j] loads + warp ballot!).
// All warp shuffles/ballots are strictly warp-uniform across all 32 lanes (safe for partial tail warps on sm_70+!).
template<bool HalfList>
__global__ void aaListBuildWaterPairsKernel(
    int                            nWaters,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    const AaCellGrid* __restrict__ d_grid,
    const int* __restrict__        d_cellStart,
    const int* __restrict__        d_cellEnd,
    uint32_t* __restrict__         d_outerWW,
    int* __restrict__              d_outerCountWW,
    uint32_t* __restrict__         d_innerWW,
    int* __restrict__              d_innerCountWW,
    int* __restrict__              d_coreCountWW,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int i      = tid >> 3;                  // 4 waters per warp, 8 lanes per water
    const int lane8  = tid & 7;                   // 0..7 within water i
    const int subId  = (threadIdx.x & 31) >> 3;   // 0..3 within warp
    const bool valid = (i < nWaters);

    const AaBoxState b = *d_box;
    const AaCellGrid g = *d_grid;
    const float rOut2  = cfg.rOuterOO * cfg.rOuterOO;
    const float rIn2   = cfg.rInnerOO * cfg.rInnerOO;
    const int reach    = g.reach;

    float3 pi = make_float3(0.0f, 0.0f, 0.0f);
    int cx0 = 0, cy0 = 0, cz0 = 0;
    uint32_t* rowOut = d_outerWW;
    uint32_t* rowIn  = d_innerWW;
    if (valid)
    {
        const float4 oi = __ldg(&wO[i]);
        pi = make_float3(oi.x, oi.y, oi.z);
        const int myCell = aaCoordToCellIdx(pi, b, g);
        cx0 = myCell % g.nx;
        cy0 = (myCell / g.nx) % g.ny;
        cz0 = myCell / (g.nx * g.ny);
        rowOut += size_t(i) * size_t(cfg.maxOuterWW);
        rowIn  += size_t(i) * size_t(cfg.maxInnerWW);
    }

    const float cellWx = b.box.x / float(g.nx);
    const float cellWy = b.box.y / float(g.ny);
    const float cellWz = b.box.z / float(g.nz);
    const float cellEps = 1.0e-4f;

    int nOut     = 0;
    int nIn      = 0;
    int overflow = 0;

    for (int dz = -reach; dz <= reach; ++dz)
    {
        const int adz = (dz < 0) ? -dz : dz;
        const float minDz = (adz > 1) ? fmaxf(0.0f, float(adz - 1) * cellWz - cellEps) : 0.0f;
        const float minDz2 = minDz * minDz;
        if (minDz2 >= rOut2) continue;
        const int cz = aaWrapCell(cz0 + dz, g.nz);
        for (int dy = -reach; dy <= reach; ++dy)
        {
            const int ady = (dy < 0) ? -dy : dy;
            const float minDy = (ady > 1) ? fmaxf(0.0f, float(ady - 1) * cellWy - cellEps) : 0.0f;
            const float minDyz2 = minDz2 + minDy * minDy;
            if (minDyz2 >= rOut2) continue;
            const int cy = aaWrapCell(cy0 + dy, g.ny);
            for (int dx = -reach; dx <= reach; ++dx)
            {
                const int adx = (dx < 0) ? -dx : dx;
                const float minDx = (adx > 1) ? fmaxf(0.0f, float(adx - 1) * cellWx - cellEps) : 0.0f;
                if (minDyz2 + minDx * minDx >= rOut2) continue;
                const int cx   = aaWrapCell(cx0 + dx, g.nx);
                const int cell = (cz * g.ny + cy) * g.nx + cx;
                const int beg  = valid ? d_cellStart[cell] : 0;
                const int end  = valid ? d_cellEnd[cell]   : 0;
                const int len  = end - beg;

                int maxLen = len;
                maxLen = max(maxLen, __shfl_xor_sync(0xffffffffU, maxLen, 16));
                maxLen = max(maxLen, __shfl_xor_sync(0xffffffffU, maxLen, 8));

                for (int off = 0; off < maxLen; off += 8)
                {
                    const int j = beg + off + lane8;
                    bool inOut  = false;
                    bool inIn   = false;
                    if (off + lane8 < len)
                    {
                        const bool pairOk = HalfList ? aaHalfOwnsWaterPair(i, j) : (j != i);
                        if (pairOk)
                        {
                            const float4 oj = __ldg(&wO[j]);
                            const float3 dr = aaMinImage(pi, make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
                            const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
                            inOut = (r2 < rOut2);
                            inIn  = (r2 < rIn2);
                        }
                    }
                    const uint32_t outWarp = __ballot_sync(0xffffffffU, inOut);
                    const uint32_t outSub  = (outWarp >> (subId * 8)) & 0xFFU;
                    if (inOut)
                    {
                        const int pos = nOut + __popc(outSub & ((1U << lane8) - 1U));
                        if (pos < cfg.maxOuterWW) rowOut[pos] = uint32_t(j);
                        else overflow = 1;
                    }
                    nOut += __popc(outSub);

                    const uint32_t inWarp = __ballot_sync(0xffffffffU, inIn);
                    const uint32_t inSub  = (inWarp >> (subId * 8)) & 0xFFU;
                    if (inIn)
                    {
                        const int pos = nIn + __popc(inSub & ((1U << lane8) - 1U));
                        if (pos < cfg.maxInnerWW) rowIn[pos] = uint32_t(j);
                        else overflow = 1;
                    }
                    nIn += __popc(inSub);
                }
            }
        }
    }

    if (valid && lane8 == 0)
    {
        const int nInClamped = (nIn <= cfg.maxInnerWW) ? nIn : cfg.maxInnerWW;
        d_outerCountWW[i] = (nOut <= cfg.maxOuterWW) ? nOut : cfg.maxOuterWW;
        d_innerCountWW[i] = nInClamped;
        if (d_coreCountWW != nullptr) d_coreCountWW[i] = nInClamped;
    }
    if (overflow)
    {
        atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
    }
}

// Step 5b (FullTurbo v2): Single-pass 16-lane sub-warp inner-list prune with shared-memory [Core | Shell] partition!
// Writes Core (rOO < rCorePrune) directly to d_innerWW[0..nCore) and buffers Outer-Shell (rCorePrune <= rOO < rInnerOO)
// in 4 KB smem (ZERO DRAM scratch!), appending Shell right after Core so d_innerWW[0..nTot) stays 100% standard!
constexpr int kPruneMaxShellSmem = 320; // Sized on real DDAO & W7018 frames (max 206 @ 35/7 -> +55% headroom)
// M5v 3-Zone pinned absolute float32 boundaries & dual-frame/dual-cadence sized caps (LYRA 2006 §2 exact match!):
//   - Z1 = 1.21644f nm (B25 rCorePrune = rInnerOO - 0.230), Z2 = 1.31000f nm (rOH_max = rc + max(dOH,0.105) + 0.005).
//   - start.trr @ B25: Core = 1,718,730 directed pairs; Mid mean 61.16 / sd 6.22 / max 85 (z = 15.9 sigma @ 160);
//                      Far mean 106.35 / sd 7.06 / max 132 (z = 16.7 sigma @ 224).
//   - Worst frame/cadence (pre_em.gro @ B35): Mid max 87 (z = 15.7 sigma @ 160), Far max 152 (z = 13.5 sigma @ 224).
//   - Z2 - bufInnerOO >= rc holds at BOTH B25 (1.255 >= 1.20) AND B35 (1.232 >= 1.20), AND Far fallback restores all 9 pairs!
//   - Any hypothetical excess spills fail-safely to Core (CoreGuaranteed=false -> exact 9-pair evaluation!).
// The shell/mid/far buffers of the prune kernels hold positions k in the outer row, not water ids: 16 bits, same smem.
constexpr int   kMaxRowPosition  = 65535;
static_assert(kDefaultMaxOuterWW <= kMaxRowPosition, "outer row position must fit 16 bits");
constexpr float kThreeZoneZ1     = 1.21644f;
constexpr float kThreeZoneZ2     = 1.31000f;
constexpr int   kPruneMaxMidSmem = 160;
constexpr int   kPruneMaxFarSmem = 224;

__global__ void aaListPruneWaterInnerKernel(
    int                            nWaters,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    const uint32_t* __restrict__   d_outerWW,
    const int* __restrict__        d_outerCountWW,
    uint32_t* __restrict__         d_innerWW,
    int* __restrict__              d_innerCountWW,
    int* __restrict__              d_coreCountWW,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    __shared__ uint16_t s_shell[8][kPruneMaxShellSmem]; // outer-row positions: 8 waters/block * 320 * 2 B = 5 KB smem
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int i      = tid >> 4;                  // 2 waters per warp, 16 lanes per water
    const int lane16 = tid & 15;                  // 0..15 within water i
    const int subId  = (threadIdx.x & 31) >> 4;   // 0..1 within warp
    const int wLoc   = threadIdx.x >> 4;          // 0..7 within 128-thread block
    const bool valid = (i < nWaters);

    const AaBoxState b = *d_box;
    float3 pi          = make_float3(0.0f, 0.0f, 0.0f);
    int nOut           = 0;
    const uint32_t* rowOut = d_outerWW;
    uint32_t*       rowIn  = d_innerWW;
    if (valid)
    {
        const float4 oi = __ldg(&wO[i]);
        pi      = make_float3(oi.x, oi.y, oi.z);
        nOut    = d_outerCountWW[i];
        rowOut += size_t(i) * size_t(cfg.maxOuterWW);
        rowIn  += size_t(i) * size_t(cfg.maxInnerWW);
    }

    int maxOut = nOut;
    maxOut = max(maxOut, __shfl_xor_sync(0xffffffffU, maxOut, 16));

    const float rIn2       = cfg.rInnerOO * cfg.rInnerOO;
    const float rCorePrune = fmaxf(0.5f, cfg.rInnerOO - 0.230f); // ~1.216 nm @ 25/5, 1.239 nm @ 35/7 (exact fallback in Shell!)
    const float rCore2     = rCorePrune * rCorePrune;
    int nCore              = 0;
    int nShell             = 0;
    int overflow           = 0;

    for (int kBase = 0; kBase < maxOut; kBase += 16)
    {
        const int k  = kBase + lane16;
        int j        = 0;
        bool isCore  = false;
        bool isShell = false;
        if (k < nOut)
        {
            j = int(__ldg(&rowOut[k]));
            const float4 oj = __ldg(&wO[j]);
            const float3 dr = aaMinImage(pi, make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
            const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
            if (r2 < rIn2)
            {
                if (r2 < rCore2 || nShell >= kPruneMaxShellSmem - 16) isCore = true;
                else isShell = true;
            }
        }
        const uint32_t coreWarp = __ballot_sync(0xffffffffU, isCore);
        const uint32_t coreSub  = (coreWarp >> (subId * 16)) & 0xFFFFU;
        if (isCore)
        {
            const int pos = nCore + __popc(coreSub & ((1U << lane16) - 1U));
            if (pos < cfg.maxInnerWW) rowIn[pos] = uint32_t(j);
            else overflow = 1;
        }
        nCore += __popc(coreSub);

        const uint32_t shWarp = __ballot_sync(0xffffffffU, isShell);
        const uint32_t shSub  = (shWarp >> (subId * 16)) & 0xFFFFU;
        if (isShell)
        {
            const int pos = nShell + __popc(shSub & ((1U << lane16) - 1U));
            s_shell[wLoc][pos] = uint16_t(k);
        }
        nShell += __popc(shSub);
    }

    // The lanes below read what other lanes of the warp wrote in the last pass (aaListPruneWaterInner32Kernel does the same)
    __syncwarp(0xffffffffU);
    // Append buffered Shell pairs immediately after Core in rowIn[nCore ..] (ids looked up in the outer row)
    if (valid)
    {
        for (int s = lane16; s < nShell; s += 16)
        {
            const int pos = nCore + s;
            if (pos < cfg.maxInnerWW) rowIn[pos] = __ldg(&rowOut[s_shell[wLoc][s]]);
            else overflow = 1;
        }
        if (lane16 == 0)
        {
            const int nTot = nCore + nShell;
            d_innerCountWW[i] = (nTot  <= cfg.maxInnerWW) ? nTot  : cfg.maxInnerWW;
            if (d_coreCountWW != nullptr)
                d_coreCountWW[i] = (nCore <= cfg.maxInnerWW) ? nCore : cfg.maxInnerWW;
        }
    }
    if (overflow)
    {
        atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
    }
}

// Step 6: Block-parallel Solute-Water neighbor list build (1 block of 128 threads per solute atom -> 35 blocks on DDAO!).
// Directly scans coalesced wO[0..nWaters-1] (~55 waters/thread on 7018 waters -> ~12 us vs 484 us serial, 40x faster!)
// and works for arbitrary bufOuterSW (e.g. 0.36 nm for fast solute H) with zero cell-reach truncation!
__global__ void aaListBuildSoluteWaterKernel(
    int                            nSolute,
    int                            nWaters,
    const float4* __restrict__     xSol,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    uint32_t* __restrict__         d_nbrSW,
    int* __restrict__              d_countSW,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int s = blockIdx.x;
    if (s >= nSolute) return;

    __shared__ int s_cnt;
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();

    const AaBoxState b = *d_box;
    const float4 xs    = xSol[s];
    const float3 ps    = make_float3(xs.x, xs.y, xs.z);
    const float rOut2  = cfg.rOuterSW * cfg.rOuterSW;
    uint32_t* const nbrRow = d_nbrSW + size_t(s) * size_t(cfg.maxSolWater);
    const int lane     = threadIdx.x & 31;
    int overflow       = 0;

    const int nBlocksW = (nWaters + blockDim.x - 1) / blockDim.x;
    for (int iter = 0; iter < nBlocksW; ++iter)
    {
        const int w = iter * blockDim.x + threadIdx.x;
        bool hit = false;
        if (w < nWaters)
        {
            const float4 ow = __ldg(&wO[w]);
            const float3 dr = aaMinImage(ps, make_float3(ow.x, ow.y, ow.z), b.box, b.invBox);
            const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
            hit = (r2 < rOut2);
        }
        const uint32_t mask = __ballot_sync(0xffffffffU, hit);
        if (mask != 0U)
        {
            int warpBase = 0;
            if (lane == 0) warpBase = atomicAdd(&s_cnt, __popc(mask));
            warpBase = __shfl_sync(0xffffffffU, warpBase, 0);
            if (hit)
            {
                const int pos = warpBase + __popc(mask & ((1U << lane) - 1U));
                if (pos < cfg.maxSolWater) nbrRow[pos] = uint32_t(w);
                else overflow = 1;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        d_countSW[s] = (s_cnt <= cfg.maxSolWater) ? s_cnt : cfg.maxSolWater;
    }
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
    const int gridBlocks = (ws.cellCap + 255) / 256;
    aaListInitGridKernel<<<gridBlocks, 256, 0, stream>>>(
        d_box, ws.d_grid, ws.d_cellCount, cfg.rOuterOO, cfg.cellsPerRlist, ws.cellCap, d_acc);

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
        const int wBlocks = (W.nWaters * 8 + 127) / 128;
        if (cfg.useHalfList)
        {
            aaListBuildWaterPairsKernel<true><<<wBlocks, 128, 0, stream>>>(
                W.nWaters, W.wO, d_box, ws.d_grid, ws.d_cellStart, ws.d_cellEnd,
                ws.d_outerWW, ws.d_outerCountWW, ws.d_innerWW, ws.d_innerCountWW, ws.d_coreCountWW, cfg, d_acc);
        }
        else
        {
            aaListBuildWaterPairsKernel<false><<<wBlocks, 128, 0, stream>>>(
                W.nWaters, W.wO, d_box, ws.d_grid, ws.d_cellStart, ws.d_cellEnd,
                ws.d_outerWW, ws.d_outerCountWW, ws.d_innerWW, ws.d_innerCountWW, ws.d_coreCountWW, cfg, d_acc);
        }
    }

    if (S.nSolute > 0 && W.nWaters > 0)
    {
        aaListBuildSoluteWaterKernel<<<S.nSolute, 128, 0, stream>>>(
            S.nSolute, W.nWaters, S.xq, W.wO, d_box,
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

// Step 5c (M5u/M5v): 32-lane full-warp coalesced inner-list prune directly on d_outerWW!
//   ZoneMode = 0: Flat inner list (0 B smem, single pass, ZERO writeback — FastK1 v2!)
//   ZoneMode = 1: Legacy 2-Zone [Core | Shell] (2.5 KB smem, m5u backward compat)
//   ZoneMode = 2: M5v 3-Zone [Core | Mid | Far] (3.0 KB smem, rCore = rIn-0.210, rMid = rIn-0.110, fail-safe spill to Core!)
template<int ZoneMode = 1>
__global__ void aaListPruneWaterInner32Kernel(
    int                            nWaters,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    const uint32_t* __restrict__   d_outerWW,
    const int* __restrict__        d_outerCountWW,
    uint32_t* __restrict__         d_innerWW,
    int* __restrict__              d_innerCountWW,
    int* __restrict__              d_coreCountWW,
    int* __restrict__              d_midCountWW,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    [[maybe_unused]] __shared__ uint16_t s_shell[(ZoneMode == 1) ? 4 : 1][(ZoneMode == 1) ? kPruneMaxShellSmem : 1];
    [[maybe_unused]] __shared__ uint16_t s_mid[(ZoneMode == 2) ? 4 : 1][(ZoneMode == 2) ? kPruneMaxMidSmem : 1];
    [[maybe_unused]] __shared__ uint16_t s_far[(ZoneMode == 2) ? 4 : 1][(ZoneMode == 2) ? kPruneMaxFarSmem : 1];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i    = (blockIdx.x << 2) + warp;
    if (i >= nWaters) return; // warp-uniform exit!

    const AaBoxState b = *d_box;
    const float4 oi    = __ldg(&wO[i]);
    const float3 pi    = make_float3(oi.x, oi.y, oi.z);
    const int nOut     = d_outerCountWW[i];
    const uint32_t* const rowOut = d_outerWW + size_t(i) * size_t(cfg.maxOuterWW);
    uint32_t* const       rowIn  = d_innerWW + size_t(i) * size_t(cfg.maxInnerWW);

    const float rIn2       = cfg.rInnerOO * cfg.rInnerOO;
    [[maybe_unused]] const float rCorePrune = (ZoneMode == 2) ? kThreeZoneZ1 : fmaxf(0.5f, cfg.rInnerOO - 0.230f);
    [[maybe_unused]] const float rMidPrune  = kThreeZoneZ2;
    [[maybe_unused]] const float rCore2     = rCorePrune * rCorePrune;
    [[maybe_unused]] const float rMid2      = rMidPrune * rMidPrune;
    int nCore                               = 0;
    [[maybe_unused]] int nShell             = 0;
    [[maybe_unused]] int nMid               = 0;
    [[maybe_unused]] int nFar               = 0;
    int overflow                            = 0;

    for (int kBase = 0; kBase < nOut; kBase += 32)
    {
        const int k  = kBase + lane;
        int j        = 0;
        bool isCore  = false;
        [[maybe_unused]] bool isShell = false;
        [[maybe_unused]] bool isMid   = false;
        [[maybe_unused]] bool isFar   = false;
        if (k < nOut)
        {
            j = int(__ldg(&rowOut[k]));
            const float4 oj = __ldg(&wO[j]);
            const float3 dr = aaMinImage(pi, make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
            const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
            if (r2 < rIn2)
            {
                if constexpr (ZoneMode == 0)
                {
                    isCore = true;
                }
                else if constexpr (ZoneMode == 1)
                {
                    if (r2 < rCore2 || nShell >= kPruneMaxShellSmem - 32) isCore = true;
                    else isShell = true;
                }
                else
                {
                    if (r2 < rCore2) isCore = true;
                    else if (r2 < rMid2)
                    {
                        if (nMid < kPruneMaxMidSmem - 32) isMid = true;
                        else isCore = true;
                    }
                    else
                    {
                        if (nFar < kPruneMaxFarSmem - 32) isFar = true;
                        else isCore = true;
                    }
                }
            }
        }
        const uint32_t cMask = __ballot_sync(0xffffffffU, isCore);
        if (cMask != 0U)
        {
            if (isCore)
            {
                const int pos = nCore + __popc(cMask & ((1U << lane) - 1U));
                if (pos < cfg.maxInnerWW) rowIn[pos] = uint32_t(j);
                else overflow = 1;
            }
            nCore += __popc(cMask);
        }
        if constexpr (ZoneMode == 1)
        {
            const uint32_t sMask = __ballot_sync(0xffffffffU, isShell);
            if (sMask != 0U)
            {
                if (isShell)
                {
                    const int pos = nShell + __popc(sMask & ((1U << lane) - 1U));
                    s_shell[warp][pos] = uint16_t(k);
                }
                nShell += __popc(sMask);
            }
        }
        else if constexpr (ZoneMode == 2)
        {
            const uint32_t mMask = __ballot_sync(0xffffffffU, isMid);
            if (mMask != 0U)
            {
                if (isMid)
                {
                    const int pos = nMid + __popc(mMask & ((1U << lane) - 1U));
                    s_mid[warp][pos] = uint16_t(k);
                }
                nMid += __popc(mMask);
            }
            const uint32_t fMask = __ballot_sync(0xffffffffU, isFar);
            if (fMask != 0U)
            {
                if (isFar)
                {
                    const int pos = nFar + __popc(fMask & ((1U << lane) - 1U));
                    s_far[warp][pos] = uint16_t(k);
                }
                nFar += __popc(fMask);
            }
        }
    }

    if constexpr (ZoneMode == 0)
    {
        if (lane == 0)
        {
            const int nTot = (nCore <= cfg.maxInnerWW) ? nCore : cfg.maxInnerWW;
            d_innerCountWW[i] = nTot;
            if (d_coreCountWW != nullptr) d_coreCountWW[i] = nTot;
            if (d_midCountWW  != nullptr) d_midCountWW[i]  = nTot;
        }
    }
    else if constexpr (ZoneMode == 1)
    {
        __syncwarp(0xffffffffU);
        for (int s = lane; s < nShell; s += 32)
        {
            const int pos = nCore + s;
            if (pos < cfg.maxInnerWW) rowIn[pos] = __ldg(&rowOut[s_shell[warp][s]]);
            else overflow = 1;
        }
        if (lane == 0)
        {
            const int nTot = nCore + nShell;
            const int nTotCl = (nTot <= cfg.maxInnerWW) ? nTot : cfg.maxInnerWW;
            d_innerCountWW[i] = nTotCl;
            if (d_coreCountWW != nullptr) d_coreCountWW[i] = (nCore <= cfg.maxInnerWW) ? nCore : cfg.maxInnerWW;
            if (d_midCountWW  != nullptr) d_midCountWW[i]  = nTotCl;
        }
    }
    else
    {
        __syncwarp(0xffffffffU);
        for (int m = lane; m < nMid; m += 32)
        {
            const int pos = nCore + m;
            if (pos < cfg.maxInnerWW) rowIn[pos] = __ldg(&rowOut[s_mid[warp][m]]);
            else overflow = 1;
        }
        const int nMidEnd = nCore + nMid;
        for (int f = lane; f < nFar; f += 32)
        {
            const int pos = nMidEnd + f;
            if (pos < cfg.maxInnerWW) rowIn[pos] = __ldg(&rowOut[s_far[warp][f]]);
            else overflow = 1;
        }
        if (lane == 0)
        {
            const int nTot = nMidEnd + nFar;
            d_innerCountWW[i] = (nTot    <= cfg.maxInnerWW) ? nTot    : cfg.maxInnerWW;
            if (d_coreCountWW != nullptr) d_coreCountWW[i] = (nCore   <= cfg.maxInnerWW) ? nCore   : cfg.maxInnerWW;
            if (d_midCountWW  != nullptr) d_midCountWW[i]  = (nMidEnd <= cfg.maxInnerWW) ? nMidEnd : cfg.maxInnerWW;
        }
    }
    if (overflow && d_acc != nullptr) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

inline void launchListPrune32(
    AaWaterArrays     W,
    AaListWorkspace   ws,
    const AaBoxState* d_box,
    AaListConfig      cfg,
    AaAccumulators*   d_acc,
    cudaStream_t      stream,
    int64_t           step = -1,
    int               zoneMode = 1)
{
    if (W.nWaters <= 0) return;
    const int wBlocks = (W.nWaters + 3) / 4; // 4 waters (4 warps = 128 threads) per block!
    if (zoneMode == 0)
    {
        aaListPruneWaterInner32Kernel<0><<<wBlocks, 128, 0, stream>>>(
            W.nWaters, W.wO, d_box, ws.d_outerWW, ws.d_outerCountWW,
            ws.d_innerWW, ws.d_innerCountWW, ws.d_coreCountWW, ws.d_midCountWW, cfg, d_acc);
    }
    else if (zoneMode == 2)
    {
        aaListPruneWaterInner32Kernel<2><<<wBlocks, 128, 0, stream>>>(
            W.nWaters, W.wO, d_box, ws.d_outerWW, ws.d_outerCountWW,
            ws.d_innerWW, ws.d_innerCountWW, ws.d_coreCountWW, ws.d_midCountWW, cfg, d_acc);
    }
    else
    {
        aaListPruneWaterInner32Kernel<1><<<wBlocks, 128, 0, stream>>>(
            W.nWaters, W.wO, d_box, ws.d_outerWW, ws.d_outerCountWW,
            ws.d_innerWW, ws.d_innerCountWW, ws.d_coreCountWW, ws.d_midCountWW, cfg, d_acc);
    }
    if (step >= 0 && ws.d_lastPruneStep != nullptr)
    {
        aaListStampStepKernel<<<1, 1, 0, stream>>>(ws.d_lastPruneStep, step);
    }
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
    const int wBlocks = (W.nWaters * 16 + 127) / 128;
    aaListPruneWaterInnerKernel<<<wBlocks, 128, 0, stream>>>(
        W.nWaters, W.wO, d_box, ws.d_outerWW, ws.d_outerCountWW,
        ws.d_innerWW, ws.d_innerCountWW, ws.d_coreCountWW, cfg, d_acc);
    if (step >= 0 && ws.d_lastPruneStep != nullptr)
    {
        aaListStampStepKernel<<<1, 1, 0, stream>>>(ws.d_lastPruneStep, step);
    }
}

// Host allocation / free helpers for AaListWorkspace (allocated once before graph capture).
inline bool allocateListWorkspace(AaListWorkspace& ws, int nWaters, int nSolute, const AaListConfig& cfg, bool allocPerWaterLists = true)
{
    ws = AaListWorkspace{};
    if (cfg.maxOuterWW > kMaxRowPosition) return false; // prune kernels keep 16-bit row positions in smem
    ws.cellCap       = aaListCellCap(nWaters, cfg);
    const size_t nc  = size_t(ws.cellCap);
    const size_t nw  = size_t(nWaters > 0 ? nWaters : 1);
    const size_t ns  = size_t(nSolute > 0 ? nSolute : 1);
    if (cudaMalloc(&ws.d_grid,          sizeof(AaCellGrid)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_cellCount,     nc * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_cellStart,     nc * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&ws.d_cellEnd,       nc * sizeof(int)) != cudaSuccess) return false;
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
        if (cudaMalloc(&ws.d_outerWW,      nw * size_t(cfg.maxOuterWW) * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&ws.d_outerCountWW, nw * sizeof(int)) != cudaSuccess) return false;
        if (cudaMalloc(&ws.d_innerWW,      nw * size_t(cfg.maxInnerWW) * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&ws.d_innerCountWW, nw * sizeof(int)) != cudaSuccess) return false;
        if (cudaMalloc(&ws.d_coreCountWW,  nw * sizeof(int)) != cudaSuccess) return false;
        if (cudaMalloc(&ws.d_midCountWW,   nw * sizeof(int)) != cudaSuccess) return false;
    }
    if (cudaMalloc(&ws.d_nbrSW,         ns * size_t(cfg.maxSolWater) * sizeof(uint32_t)) != cudaSuccess) return false;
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
    cudaFree(ws.d_coreCountWW);
    cudaFree(ws.d_midCountWW);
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
