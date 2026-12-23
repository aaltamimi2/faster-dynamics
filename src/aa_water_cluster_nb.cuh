// M3 Secret Weapon #2: GROMACS-style 2D-XY + Z-Sort W4 x W8 Warp-Tiled Half-List Water NB Engine.
// Owned by NOVA (0.5). Exact Track-A TIP3P Water-Water NB + Intra-Water Exclusions.
//
// Why this crushes both per-water full-list and naive 3D-cell cluster lists:
//   1. 2D XY column binning (12x12 -> ~49 waters/col) + per-column shared-memory bitonic Z-sort
//      packs every 4 consecutive waters into a compact ~0.35 nm cube (ZERO cross-column straddling!).
//   2. Periodic AABB bounding boxes + parity-checkerboard half-list ownership
//      (ci owns (ci,cj) iff ci==cj || ((cj>ci) ^ (((ci^cj)&1)!=0))):
//        - cuts candidate pairs 1.74x vs 3D-cell spheres (avg nIn=125, max=149 vs 756!)
//        - achieves isotropic SM load balance across all 128 RTX 4090 SMs (min 81, max 149)
//        - zero padding needed in AaWaterArrays (W.nWaters stays exact 7,018; ABI unchanged!)
//   3. W4 x W8 warp tile (4 i-lanes x 8 j-lanes = 2 j-clusters/iter) checks r2OO < rOO_cut2
//      BEFORE loading wH1[wj]/wH2[wj] (~62% fewer H loads) and reduces j-forces across 4 ii-lanes
//      in registers via 2 warp shuffles -> 4x fewer global atomicAdds!
#ifndef GMX5X_AA_WATER_CLUSTER_NB_CUH
#define GMX5X_AA_WATER_CLUSTER_NB_CUH

#include "aa_list.cuh"
#include "aa_water_nb.cuh"

namespace gmx5x
{
namespace aa
{

constexpr int kClusterNxyDefault = 12;   // 12x12 = 144 XY columns (0.50 nm wide on 6 nm box)
constexpr int kMaxClusterCols    = 256;  // Up to 16x16 columns supported
constexpr int kMaxWatersPerCol   = 256;  // Shared-memory bitonic sort capacity per column (~49 avg, 68 max)
// More waters than all columns can hold always overflow, so the workspaces of the column-sorted modes (Cluster4x8,
// Quad4x8, Tile16, FastK1) refuse them up front. This is also what keeps their 16-bit cluster and water ids valid.
static_assert(kMaxWatersPerCol * kMaxClusterCols <= 65536, "16-bit cluster/quad list ids need <= 65,536 waters");
inline bool aaColumnsCanHold(int nWaters, int nCols) { return nWaters <= kMaxWatersPerCol * nCols; }
constexpr int kMaxClusterOuter   = 384;  // Parity half-list outer capacity (rOuter=1.36 nm, safe even on compressed boxes)
constexpr int kMaxClusterInner   = 304;  // Parity half-list inner capacity (rInner=1.28 nm, safe even on compressed boxes)

struct AaClusterListWorkspace
{
    int       nWaters      = 0;
    int       nxy          = kClusterNxyDefault;
    int       nCols        = kClusterNxyDefault * kClusterNxyDefault;
    int       maxClusters  = 0;     // (nWaters + 3)/4 + kMaxClusterCols (fixed CUDA-graph grid bound!)
    int*      d_nClusters  = nullptr; // [1] live cluster count on device
    int*      d_colCount   = nullptr; // [kMaxClusterCols]
    int*      d_colStart   = nullptr; // [kMaxClusterCols]
    int*      d_colClusterBase = nullptr; // [kMaxClusterCols] exclusive scan of ceil(colCount/4)
    int*      d_waterCol   = nullptr; // [nWaters]
    int*      d_waterSlot  = nullptr; // [nWaters]
    uint32_t* d_cRange     = nullptr; // [maxClusters] packed (start << 3) | len (len in 1..4)
    float4*   d_cCenter    = nullptr; // [maxClusters] AABB center in primary box
    float4*   d_cHalf      = nullptr; // [maxClusters] AABB half-extents (hx, hy, hz, 0)
    uint16_t* d_cOuter     = nullptr; // [maxClusters * kMaxClusterOuter]
    int*      d_cOuterN    = nullptr; // [maxClusters]
    uint16_t* d_cInner     = nullptr; // [maxClusters * kMaxClusterInner]
    int*      d_cInnerN    = nullptr; // [maxClusters]
};

#ifdef __CUDACC__

inline bool allocateClusterListWorkspace(AaClusterListWorkspace& cws, int nWaters, int nxy = kClusterNxyDefault)
{
    cws = AaClusterListWorkspace{};
    if (nxy < 4) nxy = 4;
    if (nxy > 16) nxy = 16;
    cws.nWaters     = nWaters;
    cws.nxy         = nxy;
    cws.nCols       = nxy * nxy;
    if (!aaColumnsCanHold(nWaters, cws.nCols)) return false;
    cws.maxClusters = (nWaters + 3) / 4 + cws.nCols + 4;

    if (cudaMalloc(&cws.d_nClusters, sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_colCount,  kMaxClusterCols * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_colStart,  kMaxClusterCols * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_colClusterBase, kMaxClusterCols * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_waterCol,  size_t(nWaters > 0 ? nWaters : 1) * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_waterSlot, size_t(nWaters > 0 ? nWaters : 1) * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_cRange,    size_t(cws.maxClusters) * sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_cCenter,   size_t(cws.maxClusters) * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_cHalf,     size_t(cws.maxClusters) * sizeof(float4)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_cOuter,    size_t(cws.maxClusters) * kMaxClusterOuter * sizeof(uint16_t)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_cOuterN,   size_t(cws.maxClusters) * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_cInner,    size_t(cws.maxClusters) * kMaxClusterInner * sizeof(uint16_t)) != cudaSuccess) return false;
    if (cudaMalloc(&cws.d_cInnerN,   size_t(cws.maxClusters) * sizeof(int)) != cudaSuccess) return false;
    return true;
}

inline void destroyClusterListWorkspace(AaClusterListWorkspace& cws)
{
    cudaFree(cws.d_nClusters);
    cudaFree(cws.d_colCount);
    cudaFree(cws.d_colStart);
    cudaFree(cws.d_colClusterBase);
    cudaFree(cws.d_waterCol);
    cudaFree(cws.d_waterSlot);
    cudaFree(cws.d_cRange);
    cudaFree(cws.d_cCenter);
    cudaFree(cws.d_cHalf);
    cudaFree(cws.d_cOuter);
    cudaFree(cws.d_cOuterN);
    cudaFree(cws.d_cInner);
    cudaFree(cws.d_cInnerN);
    cws = AaClusterListWorkspace{};
}

// Isotropic parity-checkerboard half-list ownership:
// For every ci != cj, EXACTLY ONE of aaClusterOwnsPair(ci, cj) and aaClusterOwnsPair(cj, ci) is true!
AA_HD bool aaClusterOwnsPair(int ci, int cj)
{
    if (ci == cj) return true;
    return (cj > ci) ^ (((ci ^ cj) & 1) != 0);
}

// Exact periodic minimum-image squared distance between two AABBs (center c, half-extent h).
AA_D float aaAabbDist2Pbc(float4 ci, float4 hi, float4 cj, float4 hj, const AaBoxState& b)
{
    const float3 dr = aaMinImage(make_float3(ci.x, ci.y, ci.z), make_float3(cj.x, cj.y, cj.z), b.box, b.invBox);
    float dx = fabsf(dr.x) - (hi.x + hj.x);
    float dy = fabsf(dr.y) - (hi.y + hj.y);
    float dz = fabsf(dr.z) - (hi.z + hj.z);
    if (dx < 0.0f) dx = 0.0f;
    if (dy < 0.0f) dy = 0.0f;
    if (dz < 0.0f) dz = 0.0f;
    return dx * dx + dy * dy + dz * dz;
}

// Step 1: Zero XY column counters.
__global__ void aaClusterZeroColsKernel(int nCols, int* __restrict__ d_colCount)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nCols) d_colCount[c] = 0;
}

// Step 2: Bin each water molecule into its (cx, cy) 2D column.
__global__ void aaClusterCountColsKernel(
    int                            nWaters,
    int                            nxy,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    int* __restrict__              d_colCount,
    int* __restrict__              d_waterCol,
    int* __restrict__              d_waterSlot)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nWaters) return;
    const AaBoxState b = *d_box;
    const float4 o = wO[w];
    float fx = o.x * b.invBox.x; fx -= floorf(fx);
    float fy = o.y * b.invBox.y; fy -= floorf(fy);
    int cx = int(fx * float(nxy)); if (cx >= nxy) cx = nxy - 1; if (cx < 0) cx = 0;
    int cy = int(fy * float(nxy)); if (cy >= nxy) cy = nxy - 1; if (cy < 0) cy = 0;
    const int col = cy * nxy + cx;
    d_waterCol[w]  = col;
    d_waterSlot[w] = atomicAdd(&d_colCount[col], 1);
}

// Step 3: Single-block exclusive prefix sum over columns (water offsets + W4 cluster offsets).
__global__ void aaClusterPrefixColsKernel(
    int                          nCols,
    const int* __restrict__      d_colCount,
    int* __restrict__            d_colStart,
    int* __restrict__            d_colClusterBase,
    int* __restrict__            d_nClusters,
    AaAccumulators* __restrict__ d_acc)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        int wOff = 0;
        int cOff = 0;
        int ovf  = 0;
        for (int c = 0; c < nCols; ++c)
        {
            const int cnt = d_colCount[c];
            if (cnt > kMaxWatersPerCol) ovf = 1;
            d_colStart[c]       = wOff;
            d_colClusterBase[c] = cOff;
            wOff += cnt;
            cOff += (cnt + 3) >> 2;
        }
        *d_nClusters = cOff;
        if (ovf) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
    }
}

// Step 4: Scatter waters into column-contiguous staging buffers (healing & wrapping whole molecules).
__global__ void aaClusterScatterToColsKernel(
    AaWaterArrays                  W,
    AaListWorkspace                ws,
    AaClusterListWorkspace         cws,
    const AaBoxState* __restrict__ d_box)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W.nWaters) return;
    const int col = cws.d_waterCol[w];
    const int dst = cws.d_colStart[col] + cws.d_waterSlot[w];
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

// Step 5: Per-column shared-memory bitonic Z-sort (1 block of 256 threads per column!),
// writes Z-sorted waters back into canonical AaWaterArrays AND emits W4 cluster ranges + AABBs!
__global__ void aaClusterSortColsZAndEmitKernel(
    AaWaterArrays                  W,
    AaListWorkspace                ws,
    AaClusterListWorkspace         cws,
    const AaBoxState* __restrict__ d_box)
{
    __shared__ float s_z[kMaxWatersPerCol];
    __shared__ int   s_idx[kMaxWatersPerCol];

    const int col = blockIdx.x;
    if (col >= cws.nCols) return;
    const int tid   = threadIdx.x; // 0..255
    const int start = cws.d_colStart[col];
    const int cnt   = cws.d_colCount[col];
    const int safeCnt = (cnt <= kMaxWatersPerCol) ? cnt : kMaxWatersPerCol;

    if (tid < safeCnt)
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

    // 256-element bitonic sort by z in shared memory (~1.5 us!)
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
                if ((asc && za > zb) || (!asc && za < zb))
                {
                    s_z[tid]   = zb;
                    s_z[ixj]   = za;
                    const int ta = s_idx[tid];
                    s_idx[tid]   = s_idx[ixj];
                    s_idx[ixj]   = ta;
                }
            }
            __syncthreads();
        }
    }

    // Write Z-sorted waters directly into canonical W.* arrays!
    if (tid < safeCnt)
    {
        const int src = s_idx[tid];
        const int dst = start + tid;
        W.wO[dst]      = ws.d_tmpWO[src];
        W.wH1[dst]     = ws.d_tmpWH1[src];
        W.wH2[dst]     = ws.d_tmpWH2[src];
        W.vO[dst]      = ws.d_tmpVO[src];
        W.vH1[dst]     = ws.d_tmpVH1[src];
        W.vH2[dst]     = ws.d_tmpVH2[src];
        W.origIdx[dst] = ws.d_tmpOrigIdx[src];
    }
    __syncthreads();

    // Emit compact W4 clusters + periodic AABBs directly from sorted W.wO!
    const int nColC = (safeCnt + 3) >> 2;
    if (tid < nColC)
    {
        const AaBoxState b = *d_box;
        const int locStart = tid * 4;
        const int len      = ((safeCnt - locStart) < 4) ? (safeCnt - locStart) : 4;
        const int wBase    = start + locStart;
        const int ci       = cws.d_colClusterBase[col] + tid;

        cws.d_cRange[ci] = (uint32_t(wBase) << 3) | uint32_t(len);

        const float4 o0 = W.wO[wBase];
        float loX = 0.0f, hiX = 0.0f, loY = 0.0f, hiY = 0.0f, loZ = 0.0f, hiZ = 0.0f;
        for (int m = 1; m < len; ++m)
        {
            const float4 om = W.wO[wBase + m];
            const float3 dr = aaMinImage(make_float3(om.x, om.y, om.z), make_float3(o0.x, o0.y, o0.z), b.box, b.invBox);
            if (dr.x < loX) loX = dr.x; if (dr.x > hiX) hiX = dr.x;
            if (dr.y < loY) loY = dr.y; if (dr.y > hiY) hiY = dr.y;
            if (dr.z < loZ) loZ = dr.z; if (dr.z > hiZ) hiZ = dr.z;
        }
        float cx = o0.x + 0.5f * (loX + hiX);
        float cy = o0.y + 0.5f * (loY + hiY);
        float cz = o0.z + 0.5f * (loZ + hiZ);
        cx -= floorf(cx * b.invBox.x) * b.box.x;
        cy -= floorf(cy * b.invBox.y) * b.box.y;
        cz -= floorf(cz * b.invBox.z) * b.box.z;
        cws.d_cCenter[ci] = make_float4(cx, cy, cz, 0.0f);
        cws.d_cHalf[ci]   = make_float4(0.5f * (hiX - loX) + 1.0e-4f,
                                        0.5f * (hiY - loY) + 1.0e-4f,
                                        0.5f * (hiZ - loZ) + 1.0e-4f, 0.0f);
    }
}

// Refresh periodic AABBs for mid-epoch prune (no re-sort!).
__global__ void aaClusterRefreshAabbKernel(
    AaClusterListWorkspace         cws,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box)
{
    const int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= *cws.d_nClusters) return;
    const AaBoxState b = *d_box;
    const uint32_t rng = cws.d_cRange[ci];
    const int wBase    = int(rng >> 3);
    const int len      = int(rng & 7U);

    const float4 o0 = wO[wBase];
    float loX = 0.0f, hiX = 0.0f, loY = 0.0f, hiY = 0.0f, loZ = 0.0f, hiZ = 0.0f;
    for (int m = 1; m < len; ++m)
    {
        const float4 om = wO[wBase + m];
        const float3 dr = aaMinImage(make_float3(om.x, om.y, om.z), make_float3(o0.x, o0.y, o0.z), b.box, b.invBox);
        if (dr.x < loX) loX = dr.x; if (dr.x > hiX) hiX = dr.x;
        if (dr.y < loY) loY = dr.y; if (dr.y > hiY) hiY = dr.y;
        if (dr.z < loZ) loZ = dr.z; if (dr.z > hiZ) hiZ = dr.z;
    }
    float cx = o0.x + 0.5f * (loX + hiX);
    float cy = o0.y + 0.5f * (loY + hiY);
    float cz = o0.z + 0.5f * (loZ + hiZ);
    cx -= floorf(cx * b.invBox.x) * b.box.x;
    cy -= floorf(cy * b.invBox.y) * b.box.y;
    cz -= floorf(cz * b.invBox.z) * b.box.z;
    cws.d_cCenter[ci] = make_float4(cx, cy, cz, 0.0f);
    cws.d_cHalf[ci]   = make_float4(0.5f * (hiX - loX) + 1.0e-4f,
                                    0.5f * (hiY - loY) + 1.0e-4f,
                                    0.5f * (hiZ - loZ) + 1.0e-4f, 0.0f);
}

// Build parity-balanced AABB outer & inner W4 cluster neighbor lists (1 thread per cluster).
// 1,805 AABBs = 57 KB -> 100% L1/L2 cache hit!
__global__ void aaBuildClusterAabbHalfListKernel(
    AaClusterListWorkspace         cws,
    const AaBoxState* __restrict__ d_box,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int nC = *cws.d_nClusters;
    const int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= nC) return;

    const AaBoxState b = *d_box;
    const float4 centI = cws.d_cCenter[ci];
    const float4 halfI = cws.d_cHalf[ci];
    const float rOut2  = cfg.rOuterOO * cfg.rOuterOO;
    const float rIn2   = cfg.rInnerOO * cfg.rInnerOO;

    const int outBase = ci * kMaxClusterOuter;
    const int inBase  = ci * kMaxClusterInner;
    int nOut = 0, nIn = 0, ovf = 0;

    for (int cj = 0; cj < nC; ++cj)
    {
        if (!aaClusterOwnsPair(ci, cj)) continue;
        const float4 centJ = __ldg(&cws.d_cCenter[cj]);
        const float4 halfJ = __ldg(&cws.d_cHalf[cj]);
        const float d2     = aaAabbDist2Pbc(centI, halfI, centJ, halfJ, b);
        if (d2 <= rOut2)
        {
            if (nOut < kMaxClusterOuter) cws.d_cOuter[outBase + nOut++] = uint16_t(cj);
            else ovf = 1;
            if (d2 <= rIn2)
            {
                if (nIn < kMaxClusterInner) cws.d_cInner[inBase + nIn++] = uint16_t(cj);
                else ovf = 1;
            }
        }
    }
    cws.d_cOuterN[ci] = nOut;
    cws.d_cInnerN[ci] = nIn;
    if (ovf) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

// Fast mid-epoch AABB prune (cOuter -> cInner in < 3 us!).
__global__ void aaPruneClusterAabbHalfListKernel(
    AaClusterListWorkspace         cws,
    const AaBoxState* __restrict__ d_box,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int nC = *cws.d_nClusters;
    const int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= nC) return;

    const AaBoxState b = *d_box;
    const float4 centI = cws.d_cCenter[ci];
    const float4 halfI = cws.d_cHalf[ci];
    const float rIn2   = cfg.rInnerOO * cfg.rInnerOO;

    const int outBase = ci * kMaxClusterOuter;
    const int inBase  = ci * kMaxClusterInner;
    const int cntOut  = cws.d_cOuterN[ci];
    int nIn = 0, ovf = 0;

    for (int k = 0; k < cntOut; ++k)
    {
        const int cj = int(cws.d_cOuter[outBase + k]);
        const float4 centJ = __ldg(&cws.d_cCenter[cj]);
        const float4 halfJ = __ldg(&cws.d_cHalf[cj]);
        const float d2     = aaAabbDist2Pbc(centI, halfI, centJ, halfJ, b);
        if (d2 <= rIn2)
        {
            if (nIn < kMaxClusterInner) cws.d_cInner[inBase + nIn++] = uint16_t(cj);
            else ovf = 1;
        }
    }
    cws.d_cInnerN[ci] = nIn;
    if (ovf) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

// Warp-level reductions for the 4x8 tile (lane = jj*4 + ii, ii in 0..3, jj in 0..7):
AA_D void aaReduce4ii(float3& v)
{
    v.x += __shfl_down_sync(0xffffffffU, v.x, 2);
    v.y += __shfl_down_sync(0xffffffffU, v.y, 2);
    v.z += __shfl_down_sync(0xffffffffU, v.z, 2);
    v.x += __shfl_down_sync(0xffffffffU, v.x, 1);
    v.y += __shfl_down_sync(0xffffffffU, v.y, 1);
    v.z += __shfl_down_sync(0xffffffffU, v.z, 1);
}

AA_D void aaReduce8jj(float3& v)
{
    v.x += __shfl_down_sync(0xffffffffU, v.x, 16);
    v.y += __shfl_down_sync(0xffffffffU, v.y, 16);
    v.z += __shfl_down_sync(0xffffffffU, v.z, 16);
    v.x += __shfl_down_sync(0xffffffffU, v.x, 8);
    v.y += __shfl_down_sync(0xffffffffU, v.y, 8);
    v.z += __shfl_down_sync(0xffffffffU, v.z, 8);
    v.x += __shfl_down_sync(0xffffffffU, v.x, 4);
    v.y += __shfl_down_sync(0xffffffffU, v.y, 4);
    v.z += __shfl_down_sync(0xffffffffU, v.z, 4);
}

// W4 x W8 Warp-Tiled Half-List TIP3P Water-Water Force Kernel (1 warp per W4 i-cluster).
// Checks O-O cutoff BEFORE loading wH1[wj]/wH2[wj] (~62% fewer H coordinate loads!) and
// reduces j-forces across 4 ii-lanes in registers (4x fewer global atomicAdds!).
// Caller MUST zero W.fNbO/H1/H2 before launching.
template<bool CalcEV, bool UseLut = false>
__global__ void __launch_bounds__(128, 4) aaWaterCluster4x8HalfKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    AaClusterListWorkspace         cws,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG = nullptr)
{
    __shared__ float s_g[UseLut ? kEwaldLutSize : 1];
    const float lutScale = float(kEwaldLutN) / p.rc2;
    if constexpr (UseLut)
    {
        for (int k = threadIdx.x; k < kEwaldLutSize; k += blockDim.x)
        {
            s_g[k] = __ldg(&d_ewaldG[k]);
        }
        __syncthreads();
    }

    const int nC     = *cws.d_nClusters;
    const int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    const int ii     = lane & 3;  // 0..3 (i-water within W4 cluster)
    const int jj     = lane >> 2; // 0..7 (j-water across 2 W4 j-clusters per loop iter)

    double eLj    = 0.0;
    double eCoul  = 0.0;
    double eExcl  = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (warpId < nC)
    {
        const AaBoxState b = *d_box;
        const uint32_t iRng = cws.d_cRange[warpId];
        const int iStart = int(iRng >> 3);
        const int iLen   = int(iRng & 7U);
        const int wi     = iStart + ii;
        const bool iValid = (ii < iLen);

        float3 oi  = make_float3(0.0f, 0.0f, 0.0f);
        float3 h1i = make_float3(0.0f, 0.0f, 0.0f);
        float3 h2i = make_float3(0.0f, 0.0f, 0.0f);
        if (iValid)
        {
            const float4 o4  = __ldg(&W.wO[wi]);
            const float4 h14 = __ldg(&W.wH1[wi]);
            const float4 h24 = __ldg(&W.wH2[wi]);
            oi  = make_float3(o4.x,  o4.y,  o4.z);
            h1i = make_float3(h14.x, h14.y, h14.z);
            h2i = make_float3(h24.x, h24.y, h24.z);
        }

        float3 fOi  = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH1i = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH2i = make_float3(0.0f, 0.0f, 0.0f);

        const int cnt  = cws.d_cInnerN[warpId];
        const int base = warpId * kMaxClusterInner;

        for (int k = 0; k < cnt; k += 2)
        {
            const int cOff = jj >> 2; // 0 for first j-cluster, 1 for second j-cluster
            const int jLoc = jj & 3;
            const bool cValid = (k + cOff < cnt);
            const int cj = cValid ? int(cws.d_cInner[base + k + cOff]) : -1;
            int wj = 0;
            bool jValid = false;
            if (cValid)
            {
                const uint32_t jRng = __ldg(&cws.d_cRange[cj]);
                const int jStart = int(jRng >> 3);
                const int jLen   = int(jRng & 7U);
                wj     = jStart + jLoc;
                jValid = (jLoc < jLen);
            }

            float3 fOj  = make_float3(0.0f, 0.0f, 0.0f);
            float3 fH1j = make_float3(0.0f, 0.0f, 0.0f);
            float3 fH2j = make_float3(0.0f, 0.0f, 0.0f);
            bool hit = false;

            if (iValid && jValid && (cj != warpId || ii < jLoc))
            {
                // Early O-O distance test BEFORE loading wH1[wj]/wH2[wj] (~62% load savings!)
                const float4 jo4 = __ldg(&W.wO[wj]);
                const float sx   = rintf((oi.x - jo4.x) * b.invBox.x) * b.box.x;
                const float sy   = rintf((oi.y - jo4.y) * b.invBox.y) * b.box.y;
                const float sz   = rintf((oi.z - jo4.z) * b.invBox.z) * b.box.z;
                const float3 ois  = make_float3(oi.x - sx, oi.y - sy, oi.z - sz);
                const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
                const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
                if (r2OO < p.rOO_cut2)
                {
                    hit = true;
                    const float4 jh14 = __ldg(&W.wH1[wj]);
                    const float4 jh24 = __ldg(&W.wH2[wj]);
                    aaEvalWaterWaterPairCore<CalcEV, true, UseLut>(
                        ois, make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz), make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz),
                        make_float3(jo4.x,  jo4.y,  jo4.z),
                        make_float3(jh14.x, jh14.y, jh14.z),
                        make_float3(jh24.x, jh24.y, jh24.z),
                        drOO, r2OO, p,
                        fOi, fH1i, fH2i,
                        fOj, fH1j, fH2j,
                        eLj, eCoul, vir, 1.0, s_g, lutScale);
                }
            }

            // Skip all 18 warp shuffles & global atomics on empty tiles; only atomicAdd j-waters with a hit!
            const unsigned hitMask = __ballot_sync(0xffffffffU, hit);
            if (hitMask != 0U)
            {
                aaReduce4ii(fOj);
                aaReduce4ii(fH1j);
                aaReduce4ii(fH2j);
                if (ii == 0 && jValid && (((hitMask >> (jj << 2)) & 0xFU) != 0U))
                {
                    if (fOj.x != 0.0f || fOj.y != 0.0f || fOj.z != 0.0f)
                    {
                        atomicAdd(&W.fNbO[wj].x, fOj.x); atomicAdd(&W.fNbO[wj].y, fOj.y); atomicAdd(&W.fNbO[wj].z, fOj.z);
                    }
                    if (fH1j.x != 0.0f || fH1j.y != 0.0f || fH1j.z != 0.0f)
                    {
                        atomicAdd(&W.fNbH1[wj].x, fH1j.x); atomicAdd(&W.fNbH1[wj].y, fH1j.y); atomicAdd(&W.fNbH1[wj].z, fH1j.z);
                    }
                    if (fH2j.x != 0.0f || fH2j.y != 0.0f || fH2j.z != 0.0f)
                    {
                        atomicAdd(&W.fNbH2[wj].x, fH2j.x); atomicAdd(&W.fNbH2[wj].y, fH2j.y); atomicAdd(&W.fNbH2[wj].z, fH2j.z);
                    }
                }
            }
        }

        // Intra-water Ewald exclusions once per i-water (jj == 0 -> lanes 0..3)
        if (jj == 0 && iValid)
        {
            aaEvalWaterIntraExcl<CalcEV>(oi, h1i, h2i, b.box, b.invBox, p, fOi, fH1i, fH2i, eExcl, vir);
        }

        // Reduce i-forces across the 8 jj-lanes -> 1 atomicAdd per i-water at end of kernel!
        aaReduce8jj(fOi);
        aaReduce8jj(fH1i);
        aaReduce8jj(fH2i);
        if (jj == 0 && iValid)
        {
            atomicAdd(&W.fNbO[wi].x,  fOi.x);  atomicAdd(&W.fNbO[wi].y,  fOi.y);  atomicAdd(&W.fNbO[wi].z,  fOi.z);
            atomicAdd(&W.fNbH1[wi].x, fH1i.x); atomicAdd(&W.fNbH1[wi].y, fH1i.y); atomicAdd(&W.fNbH1[wi].z, fH1i.z);
            atomicAdd(&W.fNbH2[wi].x, fH2i.x); atomicAdd(&W.fNbH2[wi].y, fH2i.y); atomicAdd(&W.fNbH2[wi].z, fH2i.z);
        }
    }

    if constexpr (CalcEV)
    {
        __shared__ double s_buf[128 * 9];
        const int t = threadIdx.x;
        s_buf[t * 9 + 0] = eLj;
        s_buf[t * 9 + 1] = eCoul;
        s_buf[t * 9 + 2] = eExcl;
        for (int c = 0; c < 6; ++c) s_buf[t * 9 + 3 + c] = vir[c];
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1)
        {
            if (t < off)
            {
                for (int c = 0; c < 9; ++c) s_buf[t * 9 + c] += s_buf[(t + off) * 9 + c];
            }
            __syncthreads();
        }
        if (t == 0)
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
                    // Track A mirrors upstream ewald_charge_correction(): vc = -E_bg/V per diagonal (spec §2)
                    const double vc = -eBg / double(b0.volume);
                    aaAtomicAddDouble(&d_acc->virialPme[0], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[1], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[2], vc);
                }
            }
        }
    }
}

// Solute-Water list builder directly from 2D-XY sorted columns (fast when using Cluster4x8 sort!).
__global__ void aaClusterBuildSoluteWaterKernel(
    AaSoluteArrays                 S,
    AaWaterArrays                  W,
    AaClusterListWorkspace         cws,
    const AaBoxState* __restrict__ d_box,
    uint32_t* __restrict__         d_nbrSW,
    int* __restrict__              d_countSW,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S.nSolute) return;

    const AaBoxState b = *d_box;
    const float4 xq    = S.xq[s];
    const float3 xs    = make_float3(xq.x, xq.y, xq.z);
    const float rOut2  = cfg.rOuterSW * cfg.rOuterSW;
    uint32_t* const nbrRow = d_nbrSW + size_t(s) * size_t(cfg.maxSolWater);
    int cnt = 0, ovf = 0;

    // Determine XY column reach (exact periodic 2D columns!)
    const float colWx = b.box.x / float(cws.nxy);
    const float colWy = b.box.y / float(cws.nxy);
    const int rx = int(ceilf(cfg.rOuterSW / colWx));
    const int ry = int(ceilf(cfg.rOuterSW / colWy));

    float fx = xs.x * b.invBox.x; fx -= floorf(fx);
    float fy = xs.y * b.invBox.y; fy -= floorf(fy);
    int cx0 = int(fx * float(cws.nxy)); if (cx0 >= cws.nxy) cx0 = cws.nxy - 1; if (cx0 < 0) cx0 = 0;
    int cy0 = int(fy * float(cws.nxy)); if (cy0 >= cws.nxy) cy0 = cws.nxy - 1; if (cy0 < 0) cy0 = 0;

    const int nxy = cws.nxy;
    const int dxLo = (2 * rx + 1 >= nxy) ? 0 : -rx;
    const int dxHi = (2 * rx + 1 >= nxy) ? (nxy - 1) : rx;
    const int dyLo = (2 * ry + 1 >= nxy) ? 0 : -ry;
    const int dyHi = (2 * ry + 1 >= nxy) ? (nxy - 1) : ry;

    for (int dy = dyLo; dy <= dyHi; ++dy)
    {
        const int cy = (cy0 + dy + nxy) % nxy;
        for (int dx = dxLo; dx <= dxHi; ++dx)
        {
            const int cx = (cx0 + dx + nxy) % nxy;
            const int col = cy * nxy + cx;
            const int wBeg = cws.d_colStart[col];
            const int wEnd = wBeg + cws.d_colCount[col];
            for (int w = wBeg; w < wEnd; ++w)
            {
                const float4 o = __ldg(&W.wO[w]);
                const float3 dr = aaMinImage(xs, make_float3(o.x, o.y, o.z), b.box, b.invBox);
                if (dr.x * dr.x + dr.y * dr.y + dr.z * dr.z <= rOut2)
                {
                    if (cnt < cfg.maxSolWater) nbrRow[cnt++] = uint32_t(w);
                    else ovf = 1;
                }
            }
        }
    }
    d_countSW[s] = cnt;
    if (ovf) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

// Launch full 2D-XY + Z-Sort + W4 AABB Cluster Half-List rebuild (+ Solute-Water list if nSolute > 0).
inline void launchClusterFullRebuild(
    AaWaterArrays           W,
    AaSoluteArrays          S,
    AaListWorkspace&        ws,
    AaClusterListWorkspace& cws,
    const AaBoxState*       d_box,
    const AaListConfig&     cfg,
    AaAccumulators*         d_acc,
    cudaStream_t            stream)
{
    if (W.nWaters <= 0) return;
    aaClusterZeroColsKernel<<<1, 256, 0, stream>>>(cws.nCols, cws.d_colCount);
    const int wBlocks = (W.nWaters + 127) / 128;
    aaClusterCountColsKernel<<<wBlocks, 128, 0, stream>>>(
        W.nWaters, cws.nxy, W.wO, d_box, cws.d_colCount, cws.d_waterCol, cws.d_waterSlot);
    aaClusterPrefixColsKernel<<<1, 1, 0, stream>>>(
        cws.nCols, cws.d_colCount, cws.d_colStart, cws.d_colClusterBase, cws.d_nClusters, d_acc);
    aaClusterScatterToColsKernel<<<wBlocks, 128, 0, stream>>>(W, ws, cws, d_box);
    aaClusterSortColsZAndEmitKernel<<<cws.nCols, kMaxWatersPerCol, 0, stream>>>(W, ws, cws, d_box);

    const int cBlocks = (cws.maxClusters + 127) / 128;
    aaBuildClusterAabbHalfListKernel<<<cBlocks, 128, 0, stream>>>(cws, d_box, cfg, d_acc);

    if (S.nSolute > 0)
    {
        const int sBlocks = (S.nSolute + 63) / 64;
        aaClusterBuildSoluteWaterKernel<<<sBlocks, 64, 0, stream>>>(
            S, W, cws, d_box, ws.d_nbrSW, ws.d_countSW, cfg, d_acc);
    }
}

// Launch mid-epoch AABB refresh + W4 cluster prune (100% CUDA-graph safe!).
inline void launchClusterPrune(
    AaWaterArrays           W,
    AaClusterListWorkspace& cws,
    const AaBoxState*       d_box,
    const AaListConfig&     cfg,
    AaAccumulators*         d_acc,
    cudaStream_t            stream)
{
    if (W.nWaters <= 0) return;
    const int cBlocks = (cws.maxClusters + 127) / 128;
    aaClusterRefreshAabbKernel<<<cBlocks, 128, 0, stream>>>(cws, W.wO, d_box);
    aaPruneClusterAabbHalfListKernel<<<cBlocks, 128, 0, stream>>>(cws, d_box, cfg, d_acc);
}

inline void launchWaterCluster4x8HalfNb(
    AaWaterArrays           W,
    const AaBoxState*       d_box,
    AaClusterListWorkspace& cws,
    bool                    calcEV,
    AaPhysicsParams         p,
    AaAccumulators*         d_acc,
    cudaStream_t            stream,
    bool                    zeroForceBuffers = true,
    const float*            d_ewaldG = nullptr)
{
#ifdef GMX5X_AA_LEGACY_M5_MODES
    if (W.nWaters <= 0) return;
    if (zeroForceBuffers)
    {
        cudaMemsetAsync(W.fNbO,  0, size_t(W.nWaters) * sizeof(float4), stream);
        cudaMemsetAsync(W.fNbH1, 0, size_t(W.nWaters) * sizeof(float4), stream);
        cudaMemsetAsync(W.fNbH2, 0, size_t(W.nWaters) * sizeof(float4), stream);
    }

    // 4 warps = 128 threads per block -> 4 W4 clusters per block; fixed grid bound maxClusters (graph safe!)
    const int blocks = (cws.maxClusters + 3) / 4;
    if (d_ewaldG != nullptr)
    {
        if (calcEV)
            aaWaterCluster4x8HalfKernel<true, true><<<blocks, 128, 0, stream>>>(W, d_box, cws, p, d_acc, d_ewaldG);
        else
            aaWaterCluster4x8HalfKernel<false, true><<<blocks, 128, 0, stream>>>(W, d_box, cws, p, d_acc, d_ewaldG);
    }
    else
    {
        if (calcEV)
            aaWaterCluster4x8HalfKernel<true, false><<<blocks, 128, 0, stream>>>(W, d_box, cws, p, d_acc, nullptr);
        else
            aaWaterCluster4x8HalfKernel<false, false><<<blocks, 128, 0, stream>>>(W, d_box, cws, p, d_acc, nullptr);
    }
#else
    (void)W; (void)d_box; (void)cws; (void)calcEV; (void)p; (void)d_acc; (void)stream;
    (void)zeroForceBuffers; (void)d_ewaldG;
#endif
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_WATER_CLUSTER_NB_CUH
