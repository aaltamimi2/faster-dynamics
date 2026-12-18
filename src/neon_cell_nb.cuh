// Direct orthorhombic cell-list nonbonded LJ engine (q == 0, Potential-shift-Verlet)
// with zero pairlist buffer, zero findNeighbors/splitInner kernels, 94.7% pure-water
// fast path, warp-shuffle j-atom reuse, and exact c_pbcShiftBackward FP32 PBC.
//
// CgStep-compatible (src/astra_step.cuh, src/astra_pairlist.cuh, src/astra_system.hpp).
// Explicitly targets System B (17^3 side=1.180 nm > 1.170 nm prune=4; 16^3 side=1.254 nm
// > 1.195 nm prune=5) and System A (6x6x9 / 5x5x9), while remaining 100% general for any
// orthorhombic q == 0 periodic system (gx, gy, gz >= 3, any cell occupancy, any molecule
// size via 32-bit connected-component exclusion mask + CSR fallback for size > 32).
//
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).
// References: DIRECTIVE.md §1 ("domain/cell-list layout"), notes/neon_B_roofline_and_cell_list.md.

#ifndef GMX5X_NEON_CELL_NB_CUH
#define GMX5X_NEON_CELL_NB_CUH

#include "astra_pairlist.cuh"
#include "astra_step.cuh"
#include "astra_system.hpp"

#include <cstdint>
#include <queue>
#include <stdexcept>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#    include <cuda_runtime.h>
#endif

namespace gmx5x::cell_nb
{

constexpr std::uint32_t kTagWater = 0xFFFFFFC0U; // no exclusions (mask = 0); xor kTagCsr == 32 (disjoint)
constexpr std::uint32_t kTagCsr   = 0xFFFFFFE0U; // connected exclusion component > 32 atoms -> CSR fallback
constexpr int           kMaxShLj  = 16;          // fast shared-memory LJ table for nTypes <= 16

enum class VirMode : int
{
    None   = 0,
    Trace1 = 1, // isotropic C-rescale on !bCalcEner: adds -0.5 * sum(r.F) into forceVir6[0]
    Full6  = 2  // full symmetric 6-component virial (xx, yy, zz, xy, xz, yz)
};

enum class NbVariant : int
{
    Warp16x2Half     = 0, // half-cell (13+1), 16 i x 2 j/warp, atomicAdd on fSlot (requires zeroed f)
    Warp8x4Half      = 1, // half-cell (13+1), 8 i x 4 j/warp,  atomicAdd on fSlot (requires zeroed f)
    Warp16x2Full     = 2, // full-cell (27),   16 i x 2 j/warp, overwrites fSlot (ZeroForce=false safe!)
    Warp8x4Full      = 3, // full-cell (27),   8 i x 4 j/warp,  overwrites fSlot (ZeroForce=false safe!)
    Warp16x2HalfAabb = 4, // Warp16x2Half + exact per-tile AABB j-compaction (drops ~50-60% far j-atoms)
    Warp8x4HalfAabb  = 5, // Warp8x4Half  + exact per-tile AABB j-compaction
    Warp16x2FullAabb = 6, // Warp16x2Full + exact AABB j-compaction + interior pure-W cross-cell batching
    Warp8x4FullAabb  = 7  // Warp8x4Full  + exact AABB j-compaction + interior pure-W cross-cell batching
};

struct HostExclusionTags
{
    std::vector<std::uint32_t> molTagOrig;   // [nAtoms]
    std::vector<std::uint32_t> exclMaskOrig; // [nAtoms], bit k = excluded with localIdx k in same component
    int                        maxCompSize = 0;
    int                        nComponents = 0;
};

// Builds general 32-bit connected-component exclusion tags from HostSystem's symmetric CSR.
// Zero-exclusion atoms (all waters) get kTagWater (mask=0). Components with > 32 atoms get kTagCsr.
inline HostExclusionTags buildExclusionTags(const HostSystem& h)
{
    const int         n = h.size();
    HostExclusionTags out;
    out.molTagOrig.assign(static_cast<size_t>(n), kTagWater);
    out.exclMaskOrig.assign(static_cast<size_t>(n), 0U);
    std::vector<int> localOf(static_cast<size_t>(n), -1);
    std::vector<int> compAtoms;
    std::queue<int>  q;
    std::uint32_t    compId = 0U;

    for (int i = 0; i < n; ++i)
    {
        if (localOf[static_cast<size_t>(i)] != -1) continue;
        if (h.exclStart[static_cast<size_t>(i)] == h.exclStart[static_cast<size_t>(i + 1)])
        {
            localOf[static_cast<size_t>(i)] = 0;
            continue; // isolated atom (e.g. water)
        }
        compAtoms.clear();
        q.push(i);
        localOf[static_cast<size_t>(i)] = 0;
        compAtoms.push_back(i);
        while (!q.empty())
        {
            const int u = q.front();
            q.pop();
            for (int e = h.exclStart[static_cast<size_t>(u)]; e < h.exclStart[static_cast<size_t>(u + 1)]; ++e)
            {
                const int v = h.exclAtoms[static_cast<size_t>(e)];
                if (v == u) continue;
                if (localOf[static_cast<size_t>(v)] == -1)
                {
                    localOf[static_cast<size_t>(v)] = static_cast<int>(compAtoms.size());
                    compAtoms.push_back(v);
                    q.push(v);
                }
            }
        }
        const int sz = static_cast<int>(compAtoms.size());
        if (sz > out.maxCompSize) out.maxCompSize = sz;
        ++out.nComponents;
        if (sz <= 32 && compId < 0x07FFFFF0U)
        {
            for (int loc = 0; loc < sz; ++loc)
            {
                const int     u    = compAtoms[static_cast<size_t>(loc)];
                std::uint32_t mask = (1U << static_cast<unsigned>(loc)); // include self
                for (int e = h.exclStart[static_cast<size_t>(u)]; e < h.exclStart[static_cast<size_t>(u + 1)]; ++e)
                {
                    const int v = h.exclAtoms[static_cast<size_t>(e)];
                    if (v >= 0 && v < n) mask |= (1U << static_cast<unsigned>(localOf[static_cast<size_t>(v)]));
                }
                out.molTagOrig[static_cast<size_t>(u)]   = (compId << 5U) | static_cast<std::uint32_t>(loc);
                out.exclMaskOrig[static_cast<size_t>(u)] = mask;
            }
            ++compId;
        }
        else
        {
            for (int u : compAtoms)
            {
                out.molTagOrig[static_cast<size_t>(u)]   = kTagCsr;
                out.exclMaskOrig[static_cast<size_t>(u)] = 0U;
            }
        }
    }
    return out;
}

#ifdef __CUDACC__

struct CellGrid
{
    int gx = 0, gy = 0, gz = 0;
    int nCells = 0;
    float minCellSide = 0.0f; // fail-closed guard (box[d] / g[d] >= minCellSide, sets failure |= 4)

    // Self-zeroed per-cell arrays [nCells] (cellMixedBits is 1-bit/cell, updated via race-free atomicOr)
    int*           cellCount     = nullptr;
    int2*          cellSpan      = nullptr; // (start, count)
    int*           cellStart     = nullptr; // [nCells + 1] CSR cell offsets (sentinel = nAtoms)
    unsigned int*  cellMixedBits = nullptr; // [(nCells + 31) / 32]
    unsigned char* cellIsPureW   = nullptr;

    // Scratch buffers [nAtoms] (keeps CgSlots pointers invariant across CUDA graph replays)
    std::uint32_t* atomKey      = nullptr; // (cid << 16) | rank
    std::uint16_t* cellOfSlot   = nullptr; // [nAtoms] cell id for each sorted slot
    float4*        xTmp         = nullptr;
    float4*        vTmp         = nullptr;
    int*           origTmp      = nullptr;
    std::uint32_t* molTagOrig   = nullptr;
    std::uint32_t* exclMaskOrig = nullptr;
    std::uint32_t* molTagSlot   = nullptr;
    std::uint32_t* exclMaskSlot = nullptr;
    CgExclusions   excl{};
    bool           hasCsrFallback = false;
    bool           hasPureWater   = false;
    float          c6x6Water      = 0.0f;
    float          c12x12Water    = 0.0f;

    cudaError_t allocate(const HostSystem& h, int ix, int iy, int iz, float minSide, CgExclusions dExcl, bool moveVel = true)
    {
        (void)moveVel;
        gx          = ix;
        gy          = iy;
        gz          = iz;
        nCells      = ix * iy * iz;
        minCellSide = minSide;
        excl        = dExcl;
        if (gx < 3 || gy < 3 || gz < 3 || nCells > 65535) return cudaErrorInvalidValue;
        const auto tags = buildExclusionTags(h);
        hasCsrFallback  = (tags.maxCompSize > 32);
        hasPureWater    = (h.waterType >= 0 && h.waterType < h.nTypes);
        if (hasPureWater)
        {
            const auto& w = h.lj[static_cast<size_t>(h.waterType * h.nTypes + h.waterType)];
            c6x6Water     = w.c6x6;
            c12x12Water   = w.c12x12;
        }
        const size_t n   = static_cast<size_t>(h.size());
        const size_t nc  = static_cast<size_t>(nCells);
        const size_t nmw = (nc + 31U) >> 5U;
        cudaError_t  e;
#    define GMX5X_CN_TRY(call) do { e = (call); if (e != cudaSuccess) { release(); return e; } } while (0)
        GMX5X_CN_TRY(cudaMalloc(&cellCount, nc * sizeof(int)));
        GMX5X_CN_TRY(cudaMalloc(&cellSpan, nc * sizeof(int2)));
        GMX5X_CN_TRY(cudaMalloc(&cellStart, (nc + 1U) * sizeof(int)));
        GMX5X_CN_TRY(cudaMalloc(&cellMixedBits, nmw * sizeof(unsigned int)));
        GMX5X_CN_TRY(cudaMalloc(&cellIsPureW, nc * sizeof(unsigned char)));
        GMX5X_CN_TRY(cudaMemset(cellCount, 0, nc * sizeof(int)));
        GMX5X_CN_TRY(cudaMemset(cellMixedBits, 0, nmw * sizeof(unsigned int)));
        GMX5X_CN_TRY(cudaMalloc(&atomKey, n * sizeof(std::uint32_t)));
        GMX5X_CN_TRY(cudaMalloc(&cellOfSlot, n * sizeof(std::uint16_t)));
        GMX5X_CN_TRY(cudaMalloc(&xTmp, n * sizeof(float4)));
        GMX5X_CN_TRY(cudaMalloc(&vTmp, n * sizeof(float4)));
        GMX5X_CN_TRY(cudaMalloc(&origTmp, n * sizeof(int)));
        GMX5X_CN_TRY(cudaMalloc(&molTagOrig, n * sizeof(std::uint32_t)));
        GMX5X_CN_TRY(cudaMalloc(&exclMaskOrig, n * sizeof(std::uint32_t)));
        GMX5X_CN_TRY(cudaMalloc(&molTagSlot, n * sizeof(std::uint32_t)));
        GMX5X_CN_TRY(cudaMalloc(&exclMaskSlot, n * sizeof(std::uint32_t)));
        GMX5X_CN_TRY(cudaMemcpy(molTagOrig, tags.molTagOrig.data(), n * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
        GMX5X_CN_TRY(cudaMemcpy(exclMaskOrig, tags.exclMaskOrig.data(), n * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
#    undef GMX5X_CN_TRY
        return cudaSuccess;
    }

    void release()
    {
        cudaFree(cellCount); cellCount = nullptr;
        cudaFree(cellSpan); cellSpan = nullptr;
        cudaFree(cellStart); cellStart = nullptr;
        cudaFree(cellMixedBits); cellMixedBits = nullptr;
        cudaFree(cellIsPureW); cellIsPureW = nullptr;
        cudaFree(atomKey); atomKey = nullptr;
        cudaFree(cellOfSlot); cellOfSlot = nullptr;
        cudaFree(xTmp); xTmp = nullptr;
        cudaFree(vTmp); vTmp = nullptr;
        cudaFree(origTmp); origTmp = nullptr;
        cudaFree(molTagOrig); molTagOrig = nullptr;
        cudaFree(exclMaskOrig); exclMaskOrig = nullptr;
        cudaFree(molTagSlot); molTagSlot = nullptr;
        cudaFree(exclMaskSlot); exclMaskSlot = nullptr;
    }
};

struct CellGridView
{
    int                  gx, gy, gz, nCells;
    float                minCellSide;
    int*                 cellCount;
    int2*                cellSpan;
    int*                 cellStart;
    unsigned int*        cellMixedBits;
    unsigned char*       cellIsPureW;
    std::uint32_t*       atomKey;
    std::uint16_t*       cellOfSlot;
    float4*              xTmp;
    float4*              vTmp;
    int*                 origTmp;
    const std::uint32_t* molTagOrig;
    const std::uint32_t* exclMaskOrig;
    std::uint32_t*       molTagSlot;
    std::uint32_t*       exclMaskSlot;
    CgExclusions         excl;
    int                  waterType;
    bool                 hasPureWater;
    float                c6x6Water;
    float                c12x12Water;

    static CellGridView from(const CellGrid& g, int wType)
    {
        return CellGridView{ g.gx, g.gy, g.gz, g.nCells, g.minCellSide, g.cellCount, g.cellSpan,
                             g.cellStart, g.cellMixedBits, g.cellIsPureW, g.atomKey, g.cellOfSlot,
                             g.xTmp, g.vTmp, g.origTmp, g.molTagOrig, g.exclMaskOrig, g.molTagSlot,
                             g.exclMaskSlot, g.excl, wType, g.hasPureWater, g.c6x6Water, g.c12x12Water };
    }
};

namespace detail
{

__device__ __forceinline__ int csrExcluded(const CgExclusions& ex, int origI, int origJ)
{
    int lo = ex.start[origI];
    int hi = ex.start[origI + 1] - 1;
    while (lo <= hi)
    {
        const int mid = (lo + hi) >> 1;
        const int v   = ex.atoms[mid];
        if (v == origJ) return 1;
        if (v < origJ) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0;
}

__device__ __forceinline__ bool isExcludedPair(std::uint32_t       tagI,
                                               std::uint32_t       maskI,
                                               std::uint32_t       tagJ,
                                               const CgExclusions& ex,
                                               const int*          origOfSlot,
                                               int                 slotI,
                                               int                 slotJ)
{
    if ((tagI ^ tagJ) < 32U)
    {
        if (tagI != kTagCsr)
        {
            return ((maskI >> (tagJ & 31U)) & 1U) != 0U;
        }
        return csrExcluded(ex, origOfSlot[slotI], origOfSlot[slotJ]) != 0;
    }
    return false;
}

// Kernel 1: wrap x into [0, box), copy x/v/orig to scratch, assign cell id + intra-cell rank.
__launch_bounds__(256) __global__
        void cellWrapCountRankKernel(int           nAtoms,
                                     CgSlots       slots,
                                     const double* box,
                                     CellGridView  gv,
                                     int*          failure,
                                     int           rankFailBit,
                                     int           typeFailBit)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nAtoms) return;
    const float  bx    = static_cast<float>(box[0]);
    const float  by    = static_cast<float>(box[1]);
    const float  bz    = static_cast<float>(box[2]);
    const float  invBx = __frcp_rn(bx);
    const float  invBy = __frcp_rn(by);
    const float  invBz = __frcp_rn(bz);
    float4       xi    = slots.x[i];
    float        wx    = xi.x - floorf(xi.x * invBx) * bx;
    float        wy    = xi.y - floorf(xi.y * invBy) * by;
    float        wz    = xi.z - floorf(xi.z * invBz) * bz;
    if (wx < 0.0f) wx += bx;
    if (wy < 0.0f) wy += by;
    if (wz < 0.0f) wz += bz;
    if (wx >= bx) wx -= bx;
    if (wy >= by) wy -= by;
    if (wz >= bz) wz -= bz;
    if (wx >= bx) wx = 0.0f;
    if (wy >= by) wy = 0.0f;
    if (wz >= bz) wz = 0.0f;
    int ix = static_cast<int>(wx * (static_cast<float>(gv.gx) * invBx));
    int iy = static_cast<int>(wy * (static_cast<float>(gv.gy) * invBy));
    int iz = static_cast<int>(wz * (static_cast<float>(gv.gz) * invBz));
    if (ix < 0) ix = 0; else if (ix >= gv.gx) ix = gv.gx - 1;
    if (iy < 0) iy = 0; else if (iy >= gv.gy) iy = gv.gy - 1;
    if (iz < 0) iz = 0; else if (iz >= gv.gz) iz = gv.gz - 1;
    const int cid  = (ix * gv.gy + iy) * gv.gz + iz;
    const int rank = atomicAdd(&gv.cellCount[cid], 1);
    if (rank >= 65535 && failure != nullptr) atomicOr(failure, rankFailBit);
    gv.atomKey[i] = (static_cast<std::uint32_t>(cid) << 16U) | (static_cast<std::uint32_t>(rank) & 0xFFFFU);
    gv.xTmp[i]    = make_float4(wx, wy, wz, xi.w);
    gv.vTmp[i]    = slots.v[i];
    const int orig = slots.origOfSlot[i];
    gv.origTmp[i]  = orig;
    const int typ  = __float_as_int(xi.w);
    if (typeFailBit != 0 && static_cast<unsigned>(typ) >= 16U && failure != nullptr)
    {
        atomicOr(failure, typeFailBit);
    }
    if (!gv.hasPureWater || typ != gv.waterType || __ldg(&gv.molTagOrig[orig]) != kTagWater)
    {
        // Strictly race-free under CUDA C++ memory model (no concurrent non-atomic read).
        atomicOr(&gv.cellMixedBits[cid >> 5], 1U << (cid & 31));
    }
}

// Kernel 2: single-block self-zeroing exclusive prefix sum over nCells (<= 65535) + box-size guard.
__launch_bounds__(1024) __global__
        void cellPrefixSumKernel(const double* box, float cutoff2, float minSideReq,
                                 CellGridView gv, int* failure, int boxFailBit)
{
    if (threadIdx.x == 0 && failure != nullptr)
    {
        const float sx  = static_cast<float>(box[0]) / static_cast<float>(gv.gx);
        const float sy  = static_cast<float>(box[1]) / static_cast<float>(gv.gy);
        const float sz  = static_cast<float>(box[2]) / static_cast<float>(gv.gz);
        const float req = (minSideReq > 0.0f) ? minSideReq : gv.minCellSide;
        if (!(isfinite(sx) && isfinite(sy) && isfinite(sz)) || sx < req || sy < req || sz < req
            || sx * sx < cutoff2 || sy * sy < cutoff2 || sz * sz < cutoff2)
        {
            atomicOr(failure, boxFailBit);
        }
    }
    const int tid   = threadIdx.x;
    const int chunk = (gv.nCells + 1023) >> 10;
    const int lo    = tid * chunk;
    const int hi    = (lo + chunk < gv.nCells) ? (lo + chunk) : gv.nCells;

    int localSum = 0;
    for (int c = lo; c < hi; ++c) localSum += gv.cellCount[c];

    const unsigned mask = 0xffffffffU;
    const int      lane = tid & 31;
    const int      warp = tid >> 5;
    int            val  = localSum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1)
    {
        const int up = __shfl_up_sync(mask, val, off);
        if (lane >= off) val += up;
    }
    __shared__ int shWarp[32];
    if (lane == 31) shWarp[warp] = val;
    __syncthreads();
    if (warp == 0)
    {
        int wv = shWarp[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1)
        {
            const int up = __shfl_up_sync(mask, wv, off);
            if (lane >= off) wv += up;
        }
        shWarp[lane] = wv;
    }
    __syncthreads();
    int base = (val - localSum) + ((warp > 0) ? shWarp[warp - 1] : 0);
    for (int c = lo; c < hi; ++c)
    {
        const int  cnt   = gv.cellCount[c];
        const bool mixed = ((gv.cellMixedBits[c >> 5] >> (c & 31)) & 1U) != 0U;
        gv.cellSpan[c]   = make_int2(base, cnt);
        gv.cellStart[c]  = base;
        gv.cellIsPureW[c] = mixed ? 0 : 1;
        gv.cellCount[c]  = 0;
        base += cnt;
    }
    if (tid == 0) gv.cellStart[gv.nCells] = shWarp[31];
    __syncthreads();
    const int nMixedWords = (gv.nCells + 31) >> 5;
    for (int w = tid; w < nMixedWords; w += 1024) gv.cellMixedBits[w] = 0U;
}

// Kernel 3: scatter x, v, origOfSlot, slotOfOrig, molTagSlot, exclMaskSlot into contiguous cell order.
__launch_bounds__(256) __global__
        void cellScatterKernel(int nAtoms, CgSlots slots, CellGridView gv)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nAtoms) return;
    const std::uint32_t key  = gv.atomKey[i];
    const int           cid  = static_cast<int>(key >> 16U);
    const int           rank = static_cast<int>(key & 0xFFFFU);
    const int           dst  = gv.cellSpan[cid].x + rank;
    const int           orig = gv.origTmp[i];
    slots.x[dst]             = gv.xTmp[i];
    slots.v[dst]             = gv.vTmp[i];
    slots.origOfSlot[dst]    = orig;
    slots.slotOfOrig[orig]   = dst;
    gv.cellOfSlot[dst]       = static_cast<std::uint16_t>(cid);
    gv.molTagSlot[dst]       = __ldg(&gv.molTagOrig[orig]);
    gv.exclMaskSlot[dst]     = __ldg(&gv.exclMaskOrig[orig]);
}

__device__ __forceinline__ int warpCellNeighborCoord(int i, int d, int g, int& q)
{
    int v = i + d;
    q     = 0;
    if (v < 0) { v += g; q = -1; }
    else if (v >= g) { v -= g; q = +1; }
    return v;
}

template<VirMode VMode, bool Ener, bool Half>
__device__ __forceinline__ void flushVirEnerBlock(const float  acc[7],
                                                  int          lane,
                                                  int          warp,
                                                  int          nWarps,
                                                  double*      forceVir6,
                                                  double*      potTerms6)
{
    if constexpr (VMode == VirMode::None && !Ener)
    {
        (void)acc; (void)lane; (void)warp; (void)nWarps; (void)forceVir6; (void)potTerms6;
        return;
    }
    else
    {
        [[maybe_unused]] constexpr double kVFac = Half ? -0.5 : -0.25;
        [[maybe_unused]] constexpr double kEFac = Half ? 1.0 : 0.5;
        (void)kVFac;
        (void)kEFac;
        __shared__ double shVE[4][8]; // supports up to 4 warps/block
        const unsigned    mask = 0xffffffffU;
        if constexpr (VMode == VirMode::Trace1 && !Ener)
        {
            float v = acc[0];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o);
            if (lane == 0) shVE[warp][0] = static_cast<double>(v);
            __syncthreads();
            if (threadIdx.x == 0 && forceVir6 != nullptr)
            {
                double s = 0.0;
                for (int w = 0; w < nWarps; ++w) s += shVE[w][0];
                atomicAdd(&forceVir6[0], kVFac * s);
            }
        }
        else if constexpr (VMode == VirMode::None && Ener)
        {
            float v = acc[6];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o);
            if (lane == 0) shVE[warp][0] = static_cast<double>(v);
            __syncthreads();
            if (threadIdx.x == 0 && potTerms6 != nullptr)
            {
                double s = 0.0;
                for (int w = 0; w < nWarps; ++w) s += shVE[w][0];
                atomicAdd(&potTerms6[0], kEFac * s);
            }
        }
        else if constexpr (VMode == VirMode::Trace1 && Ener)
        {
            float v0 = acc[0], v1 = acc[6];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                v0 += __shfl_xor_sync(mask, v0, o);
                v1 += __shfl_xor_sync(mask, v1, o);
            }
            if (lane == 0)
            {
                shVE[warp][0] = static_cast<double>(v0);
                shVE[warp][1] = static_cast<double>(v1);
            }
            __syncthreads();
            if (threadIdx.x == 0 && forceVir6 != nullptr)
            {
                double s = 0.0;
                for (int w = 0; w < nWarps; ++w) s += shVE[w][0];
                atomicAdd(&forceVir6[0], kVFac * s);
            }
            if (threadIdx.x == 1 && potTerms6 != nullptr)
            {
                double s = 0.0;
                for (int w = 0; w < nWarps; ++w) s += shVE[w][1];
                atomicAdd(&potTerms6[0], kEFac * s);
            }
        }
        else
        {
            constexpr int kCnt = Ener ? 7 : 6;
#pragma unroll
            for (int k = 0; k < kCnt; ++k)
            {
                float v = acc[k];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o);
                if (lane == 0) shVE[warp][k] = static_cast<double>(v);
            }
            __syncthreads();
            if (threadIdx.x < kCnt)
            {
                const int k = threadIdx.x;
                double    s = 0.0;
                for (int w = 0; w < nWarps; ++w) s += shVE[w][k];
                if (k < 6 && forceVir6 != nullptr) atomicAdd(&forceVir6[k], kVFac * s);
                else if (k == 6 && potTerms6 != nullptr) atomicAdd(&potTerms6[0], kEFac * s);
            }
        }
    }
}

// 13 forward neighbor offsets (dx, dy, dz) > (0, 0, 0) in lexicographic order.
__constant__ signed char kFwdDx[13] = { 0,  0, 0, 0,  1,  1, 1,  1, 1, 1,  1, 1, 1 };
__constant__ signed char kFwdDy[13] = { 0,  1, 1, 1, -1, -1,-1,  0, 0, 0,  1, 1, 1 };
__constant__ signed char kFwdDz[13] = { 1, -1, 0, 1, -1,  0, 1, -1, 0, 1, -1, 0, 1 };

// Half-cell (13+1) warp-per-cell NB kernel parameterized by IWidth in {8, 16}
// (JWidth = 32 / IWidth in {4, 2}). Each warp holds IWidth i-atoms in registers and
// loads each j-cell coalesced into 32-element shared-memory staging, evaluating
// JWidth j-atoms simultaneously and emitting 1 atomicAdd per active j-atom.
// Requires zeroed s.slots.f on entry!
template<int IWidth, VirMode VMode, bool Ener, bool UseAabb = false>
__launch_bounds__(128) __global__
        void cellNbHalfKernel(CgStep s, CellGridView gv)
{
    static_assert(IWidth == 8 || IWidth == 16, "IWidth must be 8 or 16");
    constexpr int      kWarps   = 4;
    constexpr int      kJWidth  = 32 / IWidth;
    constexpr unsigned kAll     = 0xffffffffU;
    constexpr unsigned kSubMask = (IWidth == 16) ? 0xffffU : 0xffU;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int ci   = blockIdx.x * kWarps + warp;
    const int li   = lane & (IWidth - 1);
    const int lj   = lane / IWidth; // 0..kJWidth-1

    __shared__ float2        shLj[kMaxShLj * kMaxShLj];
    __shared__ float4        shX[kWarps][32];
    __shared__ std::uint32_t shTag[kWarps][32];
    __shared__ int           shSlot[UseAabb ? kWarps : 1][UseAabb ? 32 : 1];
    __shared__ float         shAabb[UseAabb ? kWarps : 1][UseAabb ? 6 : 1];

    const bool useShLj = (s.nTypes <= kMaxShLj);
    if (useShLj)
    {
        const int nn = s.nTypes * s.nTypes;
        for (int t = threadIdx.x; t < nn; t += 128) shLj[t] = s.lj[t];
    }
    __syncthreads();

    float acc[7] = { 0, 0, 0, 0, 0, 0, 0 };
    if (ci < gv.nCells)
    {
        const int2 spanI  = gv.cellSpan[ci];
        const int  iStart = spanI.x;
        const int  ni     = spanI.y;
        if (ni > 0)
        {
            const int   iz0     = ci % gv.gz;
            const int   tmp0    = ci / gv.gz;
            const int   iy0     = tmp0 % gv.gy;
            const int   ix0     = tmp0 / gv.gy;
            const float bx      = static_cast<float>(s.box[0]);
            const float by      = static_cast<float>(s.box[1]);
            const float bz      = static_cast<float>(s.box[2]);
            const float rc2     = s.cutoff2;
            const float c6W     = gv.c6x6Water;
            const float c12W    = gv.c12x12Water;
            const bool  iPureW  = (gv.cellIsPureW[ci] != 0);
            const int   nTypes  = s.nTypes;
            const float4* __restrict__ xPtr = s.slots.x;
            float4* __restrict__       fPtr = s.slots.f;

            for (int ib = 0; ib < ni; ib += IWidth)
            {
                const int  iLoc   = ib + li;
                const bool validI = (iLoc < ni);
                const int  iSlot  = iStart + iLoc;
                float4     ai     = validI ? xPtr[iSlot] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int  ti     = validI ? __float_as_int(ai.w) : 0;
                const std::uint32_t tagI  = (validI && !iPureW) ? gv.molTagSlot[iSlot] : kTagWater;
                const std::uint32_t maskI = (validI && !iPureW) ? gv.exclMaskSlot[iSlot] : 0U;
                float      fix = 0.0f, fiy = 0.0f, fiz = 0.0f;

                // Helper lambda for 1 j-atom chunk stored in shX[warp][0..nChunk-1].
                // Pure-W and IsSelf are compile-time specialized (C++17 bool_constant) so the
                // 90.1% pure-water forward-neighbor loop has zero tag/LJ/isSelf overhead.
                auto evalChunk = [&](auto pureTag, auto selfTag, float ax0, float ay0, float az0,
                                     int jChunkBase, int jStart, int nChunk) {
                    constexpr bool kPureW = decltype(pureTag)::value;
                    constexpr bool kSelf  = decltype(selfTag)::value;
                    const int      jLo =
                            (kSelf && ib > jChunkBase) ? ((ib - jChunkBase) & ~(kJWidth - 1)) : 0;
                    for (int jc = jLo; jc < nChunk; jc += kJWidth)
                    {
                        const int  jl   = jc + lj;
                        const int  jLoc = jChunkBase + jl;
                        const bool validJ =
                                (jl < nChunk) && (!kSelf || jLoc > iLoc);
                        float fjx = 0.0f, fjy = 0.0f, fjz = 0.0f;
                        int   hit = 0;
                        if (validI && validJ)
                        {
                            const float4 bj = shX[warp][jl];
                            const float  dx = ax0 - bj.x;
                            const float  dy = ay0 - bj.y;
                            const float  dz = az0 - bj.z;
                            const float  rr = dx * dx + dy * dy + dz * dz;
                            if (rr < rc2)
                            {
                                if constexpr (kPureW)
                                {
                                    hit              = 1;
                                    const float r2   = __frcp_rn(rr);
                                    const float r6   = r2 * r2 * r2;
                                    const float fvir = (c12W * r6 - c6W) * r6;
                                    const float fac  = fvir * r2;
                                    fjx              = dx * fac;
                                    fjy              = dy * fac;
                                    fjz              = dz * fac;
                                    fix += fjx;
                                    fiy += fjy;
                                    fiz += fjz;
                                    if constexpr (VMode == VirMode::Trace1)
                                    {
                                        acc[0] += fvir;
                                    }
                                    else if constexpr (VMode == VirMode::Full6)
                                    {
                                        acc[0] += dx * fjx;
                                        acc[1] += dy * fjy;
                                        acc[2] += dz * fjz;
                                        acc[3] += dx * fjy;
                                        acc[4] += dx * fjz;
                                        acc[5] += dy * fjz;
                                    }
                                    if constexpr (Ener)
                                    {
                                        acc[6] += c12W * (r6 * r6 + s.repShift) * (1.0f / 12.0f)
                                                  - c6W * (r6 + s.dispShift) * (1.0f / 6.0f);
                                    }
                                }
                                else
                                {
                                    const std::uint32_t tagJ = shTag[warp][jl];
                                    const int           jSl  = (UseAabb && !kSelf) ? shSlot[warp][jl] : (jStart + jLoc);
                                    if (!isExcludedPair(tagI, maskI, tagJ, gv.excl,
                                                        s.slots.origOfSlot, iSlot, jSl))
                                    {
                                        const int    tj   = __float_as_int(bj.w);
                                        const int    idx  = ti * nTypes + tj;
                                        const float2 p    = useShLj ? shLj[idx] : __ldg(&s.lj[idx]);
                                        hit               = 1;
                                        const float r2    = __frcp_rn(rr);
                                        const float r6    = r2 * r2 * r2;
                                        const float fvir  = (p.y * r6 - p.x) * r6;
                                        const float fac   = fvir * r2;
                                        fjx               = dx * fac;
                                        fjy               = dy * fac;
                                        fjz               = dz * fac;
                                        fix += fjx;
                                        fiy += fjy;
                                        fiz += fjz;
                                        if constexpr (VMode == VirMode::Trace1)
                                        {
                                            acc[0] += fvir;
                                        }
                                        else if constexpr (VMode == VirMode::Full6)
                                        {
                                            acc[0] += dx * fjx;
                                            acc[1] += dy * fjy;
                                            acc[2] += dz * fjz;
                                            acc[3] += dx * fjy;
                                            acc[4] += dx * fjz;
                                            acc[5] += dy * fjz;
                                        }
                                        if constexpr (Ener)
                                        {
                                            acc[6] += p.y * (r6 * r6 + s.repShift) * (1.0f / 12.0f)
                                                      - p.x * (r6 + s.dispShift) * (1.0f / 6.0f);
                                        }
                                    }
                                }
                            }
                        }
                        const unsigned hitMask = __ballot_sync(kAll, hit);
                        if (hitMask != 0U)
                        {
#pragma unroll
                            for (int o = IWidth / 2; o > 0; o >>= 1)
                            {
                                fjx += __shfl_xor_sync(kAll, fjx, o);
                                fjy += __shfl_xor_sync(kAll, fjy, o);
                                fjz += __shfl_xor_sync(kAll, fjz, o);
                            }
                            if (li == 0 && ((hitMask >> (lj * IWidth)) & kSubMask) != 0U)
                            {
                                const int jSlot = (UseAabb && !kSelf) ? shSlot[warp][jl] : (jStart + jLoc);
                                atomicAdd(&fPtr[jSlot].x, -fjx);
                                atomicAdd(&fPtr[jSlot].y, -fjy);
                                atomicAdd(&fPtr[jSlot].z, -fjz);
                            }
                        }
                    }
                };

                // Optional exact per-tile AABB stored in shAabb[warp][0..5] (frees 6 vector regs/thread)
                if constexpr (UseAabb)
                {
                    float mnX = validI ? ai.x : 1e30f, mxX = validI ? ai.x : -1e30f;
                    float mnY = validI ? ai.y : 1e30f, mxY = validI ? ai.y : -1e30f;
                    float mnZ = validI ? ai.z : 1e30f, mxZ = validI ? ai.z : -1e30f;
#pragma unroll
                    for (int o = IWidth / 2; o > 0; o >>= 1)
                    {
                        mnX = fminf(mnX, __shfl_xor_sync(kAll, mnX, o));
                        mxX = fmaxf(mxX, __shfl_xor_sync(kAll, mxX, o));
                        mnY = fminf(mnY, __shfl_xor_sync(kAll, mnY, o));
                        mxY = fmaxf(mxY, __shfl_xor_sync(kAll, mxY, o));
                        mnZ = fminf(mnZ, __shfl_xor_sync(kAll, mnZ, o));
                        mxZ = fmaxf(mxZ, __shfl_xor_sync(kAll, mxZ, o));
                    }
                    if (lane == 0)
                    {
                        shAabb[warp][0] = mnX; shAabb[warp][1] = mxX;
                        shAabb[warp][2] = mnY; shAabb[warp][3] = mxY;
                        shAabb[warp][4] = mnZ; shAabb[warp][5] = mxZ;
                    }
                    __syncwarp(kAll);
                }
                else
                {
                    (void)shSlot;
                    const float unusedAabb = UseAabb ? shAabb[0][0] : 0.0f;
                    (void)unusedAabb;
                }

                // 1) Self-cell (jLoc > iLoc)
                for (int jBase = ib & ~31; jBase < ni; jBase += 32)
                {
                    const int nChunk = (ni - jBase < 32) ? (ni - jBase) : 32;
                    if (lane < nChunk)
                    {
                        const int jSlot = iStart + jBase + lane;
                        shX[warp][lane] = xPtr[jSlot];
                        if (!iPureW) shTag[warp][lane] = gv.molTagSlot[jSlot];
                    }
                    __syncwarp(kAll);
                    if (iPureW) evalChunk(std::true_type{}, std::true_type{}, ai.x, ai.y, ai.z, jBase, iStart, nChunk);
                    else        evalChunk(std::false_type{}, std::true_type{}, ai.x, ai.y, ai.z, jBase, iStart, nChunk);
                    __syncwarp(kAll);
                }

                // 2) 13 forward neighbor cells (shift applied once per j-cell, exact c_pbcShiftBackward)
                for (int nb = 0; nb < 13; ++nb)
                {
                    int       qx = 0, qy = 0, qz = 0;
                    const int jx     = warpCellNeighborCoord(ix0, kFwdDx[nb], gv.gx, qx);
                    const int jy     = warpCellNeighborCoord(iy0, kFwdDy[nb], gv.gy, qy);
                    const int jz     = warpCellNeighborCoord(iz0, kFwdDz[nb], gv.gz, qz);
                    const int cj     = (jx * gv.gy + jy) * gv.gz + jz;
                    const int2 spanJ = gv.cellSpan[cj];
                    const int  nj    = spanJ.y;
                    if (nj == 0) continue;
                    const int  jStart    = spanJ.x;
                    const bool bothPureW = iPureW && (gv.cellIsPureW[cj] != 0);
                    const int  orient    = (qz != 0) ? qz : ((qy != 0) ? qy : qx);
                    const float tx       = static_cast<float>(qx) * bx;
                    const float ty       = static_cast<float>(qy) * by;
                    const float tz       = static_cast<float>(qz) * bz;
                    const float ax0      = (orient >= 0) ? (ai.x - tx) : ai.x;
                    const float ay0      = (orient >= 0) ? (ai.y - ty) : ai.y;
                    const float az0      = (orient >= 0) ? (ai.z - tz) : ai.z;
                    const float sxj      = (orient < 0) ? tx : 0.0f;
                    const float syj      = (orient < 0) ? ty : 0.0f;
                    const float szj      = (orient < 0) ? tz : 0.0f;

                    for (int jBase = 0; jBase < nj; jBase += 32)
                    {
                        const int nChunk = (nj - jBase < 32) ? (nj - jBase) : 32;
                        if constexpr (UseAabb)
                        {
                            bool      jKeep = false;
                            int       jSlot = 0;
                            float4    bj    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (lane < nChunk)
                            {
                                jSlot = jStart + jBase + lane;
                                bj    = xPtr[jSlot];
                                bj.x += sxj;
                                bj.y += syj;
                                bj.z += szj;
                                const float sxi = (orient >= 0) ? tx : 0.0f;
                                const float syi = (orient >= 0) ? ty : 0.0f;
                                const float szi = (orient >= 0) ? tz : 0.0f;
                                const float ex  = fmaxf(0.0f, fmaxf((shAabb[warp][0] - sxi) - bj.x, bj.x - (shAabb[warp][1] - sxi)));
                                const float ey  = fmaxf(0.0f, fmaxf((shAabb[warp][2] - syi) - bj.y, bj.y - (shAabb[warp][3] - syi)));
                                const float ez  = fmaxf(0.0f, fmaxf((shAabb[warp][4] - szi) - bj.z, bj.z - (shAabb[warp][5] - szi)));
                                jKeep           = (ex * ex + ey * ey + ez * ez < rc2 * 1.001f + 1e-7f);
                            }
                            const unsigned keepMask = __ballot_sync(kAll, jKeep);
                            const int      nKeep    = __popc(keepMask);
                            if (nKeep == 0) continue;
                            if (jKeep)
                            {
                                const int dst      = __popc(keepMask & ((1U << lane) - 1U));
                                shX[warp][dst]     = bj;
                                shSlot[warp][dst]  = jSlot;
                                if (!bothPureW) shTag[warp][dst] = gv.molTagSlot[jSlot];
                            }
                            __syncwarp(kAll);
                            if (bothPureW) evalChunk(std::true_type{}, std::false_type{}, ax0, ay0, az0, 0, jStart, nKeep);
                            else           evalChunk(std::false_type{}, std::false_type{}, ax0, ay0, az0, 0, jStart, nKeep);
                            __syncwarp(kAll);
                        }
                        else
                        {
                            if (lane < nChunk)
                            {
                                const int jSlot = jStart + jBase + lane;
                                float4    bj    = xPtr[jSlot];
                                bj.x += sxj;
                                bj.y += syj;
                                bj.z += szj;
                                shX[warp][lane] = bj;
                                if (!bothPureW) shTag[warp][lane] = gv.molTagSlot[jSlot];
                            }
                            __syncwarp(kAll);
                            if (bothPureW) evalChunk(std::true_type{}, std::false_type{}, ax0, ay0, az0, jBase, jStart, nChunk);
                            else           evalChunk(std::false_type{}, std::false_type{}, ax0, ay0, az0, jBase, jStart, nChunk);
                            __syncwarp(kAll);
                        }
                    }
                }

                // Reduce i-atom force across kJWidth sub-warps & commit once per i-atom
#pragma unroll
                for (int o = 16; o >= IWidth; o >>= 1)
                {
                    fix += __shfl_xor_sync(kAll, fix, o);
                    fiy += __shfl_xor_sync(kAll, fiy, o);
                    fiz += __shfl_xor_sync(kAll, fiz, o);
                }
                if (lj == 0 && validI)
                {
                    if (!(isfinite(fix) && isfinite(fiy) && isfinite(fiz)) && s.failure != nullptr)
                    {
                        atomicOr(s.failure, 2);
                    }
                    atomicAdd(&fPtr[iSlot].x, fix);
                    atomicAdd(&fPtr[iSlot].y, fiy);
                    atomicAdd(&fPtr[iSlot].z, fiz);
                }
            }
        }
    }
    flushVirEnerBlock<VMode, Ener, true>(acc, lane, warp, kWarps, s.forceVir6, s.potTerms6);
}

// Full-cell (27) warp-per-cell NB kernel parameterized by IWidth in {8, 16}
// (JWidth = 32 / IWidth in {4, 2}). ZERO atomicAdd on fSlot, ZERO j-force shuffle
// reductions, overwrites fSlot (ZeroForce=false safe!), self-cell peeled out.
template<int IWidth, VirMode VMode, bool Ener, bool UseAabb = false>
__launch_bounds__(128) __global__
        void cellNbFullKernel(CgStep s, CellGridView gv)
{
    static_assert(IWidth == 8 || IWidth == 16, "IWidth must be 8 or 16");
    constexpr int      kWarps  = 4;
    constexpr int      kJWidth = 32 / IWidth;
    constexpr unsigned kAll    = 0xffffffffU;
    const int          lane    = threadIdx.x & 31;
    const int          warp    = threadIdx.x >> 5;
    const int          ci      = blockIdx.x * kWarps + warp;
    const int          li      = lane & (IWidth - 1);
    const int          lj      = lane / IWidth;

    __shared__ float2        shLj[kMaxShLj * kMaxShLj];
    __shared__ float4        shX[kWarps][32];
    __shared__ std::uint32_t shTag[kWarps][32];
    __shared__ int           shSlot[UseAabb ? kWarps : 1][UseAabb ? 32 : 1];
    __shared__ float         shAabb[UseAabb ? kWarps : 1][UseAabb ? 6 : 1];

    const bool useShLj = (s.nTypes <= kMaxShLj);
    if (useShLj)
    {
        const int nn = s.nTypes * s.nTypes;
        for (int t = threadIdx.x; t < nn; t += 128) shLj[t] = s.lj[t];
    }
    __syncthreads();

    float acc[7] = { 0, 0, 0, 0, 0, 0, 0 };
    if (ci < gv.nCells)
    {
        const int2 spanI  = gv.cellSpan[ci];
        const int  iStart = spanI.x;
        const int  ni     = spanI.y;
        if (ni > 0)
        {
            const int   iz0     = ci % gv.gz;
            const int   tmp0    = ci / gv.gz;
            const int   iy0     = tmp0 % gv.gy;
            const int   ix0     = tmp0 / gv.gy;
            const float bx      = static_cast<float>(s.box[0]);
            const float by      = static_cast<float>(s.box[1]);
            const float bz      = static_cast<float>(s.box[2]);
            const float rc2     = s.cutoff2;
            const float c6W     = gv.c6x6Water;
            const float c12W    = gv.c12x12Water;
            const bool  iPureW  = (gv.cellIsPureW[ci] != 0);
            const int   nTypes  = s.nTypes;
            const float4* __restrict__ xPtr = s.slots.x;
            float4* __restrict__       fPtr = s.slots.f;

            for (int ib = 0; ib < ni; ib += IWidth)
            {
                const int  iLoc   = ib + li;
                const bool validI = (iLoc < ni);
                const int  iSlot  = iStart + iLoc;
                const float4 ai   = validI ? xPtr[iSlot] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int    ti   = validI ? __float_as_int(ai.w) : 0;
                const std::uint32_t tagI  = (validI && !iPureW) ? gv.molTagSlot[iSlot] : kTagWater;
                const std::uint32_t maskI = (validI && !iPureW) ? gv.exclMaskSlot[iSlot] : 0U;
                float fix = 0.0f, fiy = 0.0f, fiz = 0.0f;

                auto evalFullChunk = [&](auto pureTag, auto selfTag, float ax0, float ay0, float az0,
                                         int jBase, int jStart, int nChunk) {
                    constexpr bool kPureW = decltype(pureTag)::value;
                    constexpr bool kSelf  = decltype(selfTag)::value;
                    for (int jc = lj; jc < nChunk; jc += kJWidth)
                    {
                        const float4 bj = shX[warp][jc];
                        const float  rx = ax0 - bj.x;
                        const float  ry = ay0 - bj.y;
                        const float  rz = az0 - bj.z;
                        const float  rr = rx * rx + ry * ry + rz * rz;
                        if (validI && rr < rc2 && (!kSelf || (jBase + jc) != iLoc))
                        {
                            if constexpr (kPureW)
                            {
                                const float r2   = __frcp_rn(rr);
                                const float r6   = r2 * r2 * r2;
                                const float fvir = (c12W * r6 - c6W) * r6;
                                const float fac  = fvir * r2;
                                const float fx   = rx * fac;
                                const float fy   = ry * fac;
                                const float fz   = rz * fac;
                                fix += fx; fiy += fy; fiz += fz;
                                if constexpr (VMode == VirMode::Trace1) acc[0] += fvir;
                                else if constexpr (VMode == VirMode::Full6)
                                {
                                    acc[0] += rx * fx; acc[1] += ry * fy; acc[2] += rz * fz;
                                    acc[3] += rx * fy; acc[4] += rx * fz; acc[5] += ry * fz;
                                }
                                if constexpr (Ener)
                                {
                                    acc[6] += c12W * (r6 * r6 + s.repShift) * (1.0f / 12.0f)
                                              - c6W * (r6 + s.dispShift) * (1.0f / 6.0f);
                                }
                            }
                            else
                            {
                                const int jSl = (UseAabb && !kSelf) ? shSlot[warp][jc] : (jStart + jBase + jc);
                                if (!isExcludedPair(tagI, maskI, shTag[warp][jc], gv.excl,
                                                    s.slots.origOfSlot, iSlot, jSl))
                                {
                                    const int    idx  = ti * nTypes + __float_as_int(bj.w);
                                    const float2 p    = useShLj ? shLj[idx] : __ldg(&s.lj[idx]);
                                    const float  r2   = __frcp_rn(rr);
                                    const float  r6   = r2 * r2 * r2;
                                    const float  fvir = (p.y * r6 - p.x) * r6;
                                    const float  fac  = fvir * r2;
                                    const float  fx   = rx * fac;
                                    const float  fy   = ry * fac;
                                    const float  fz   = rz * fac;
                                    fix += fx; fiy += fy; fiz += fz;
                                    if constexpr (VMode == VirMode::Trace1) acc[0] += fvir;
                                    else if constexpr (VMode == VirMode::Full6)
                                    {
                                        acc[0] += rx * fx; acc[1] += ry * fy; acc[2] += rz * fz;
                                        acc[3] += rx * fy; acc[4] += rx * fz; acc[5] += ry * fz;
                                    }
                                    if constexpr (Ener)
                                    {
                                        acc[6] += p.y * (r6 * r6 + s.repShift) * (1.0f / 12.0f)
                                                  - p.x * (r6 + s.dispShift) * (1.0f / 6.0f);
                                    }
                                }
                            }
                        }
                    }
                };

                if constexpr (UseAabb)
                {
                    float mnX = validI ? ai.x : 1e30f, mxX = validI ? ai.x : -1e30f;
                    float mnY = validI ? ai.y : 1e30f, mxY = validI ? ai.y : -1e30f;
                    float mnZ = validI ? ai.z : 1e30f, mxZ = validI ? ai.z : -1e30f;
#pragma unroll
                    for (int o = IWidth / 2; o > 0; o >>= 1)
                    {
                        mnX = fminf(mnX, __shfl_xor_sync(kAll, mnX, o));
                        mxX = fmaxf(mxX, __shfl_xor_sync(kAll, mxX, o));
                        mnY = fminf(mnY, __shfl_xor_sync(kAll, mnY, o));
                        mxY = fmaxf(mxY, __shfl_xor_sync(kAll, mxY, o));
                        mnZ = fminf(mnZ, __shfl_xor_sync(kAll, mnZ, o));
                        mxZ = fmaxf(mxZ, __shfl_xor_sync(kAll, mxZ, o));
                    }
                    if (lane == 0)
                    {
                        shAabb[warp][0] = mnX; shAabb[warp][1] = mxX;
                        shAabb[warp][2] = mnY; shAabb[warp][3] = mxY;
                        shAabb[warp][4] = mnZ; shAabb[warp][5] = mxZ;
                    }
                    __syncwarp(kAll);
                }
                else
                {
                    (void)shSlot;
                    const float unusedAabb = UseAabb ? shAabb[0][0] : 0.0f;
                    (void)unusedAabb;
                }

                // 1) Self-cell (j != i)
                for (int jBase = 0; jBase < ni; jBase += 32)
                {
                    const int nChunk = (ni - jBase < 32) ? (ni - jBase) : 32;
                    if (lane < nChunk)
                    {
                        const int jSlot = iStart + jBase + lane;
                        shX[warp][lane] = xPtr[jSlot];
                        if (!iPureW) shTag[warp][lane] = gv.molTagSlot[jSlot];
                    }
                    __syncwarp(kAll);
                    if (iPureW) evalFullChunk(std::true_type{}, std::true_type{}, ai.x, ai.y, ai.z, jBase, iStart, nChunk);
                    else        evalFullChunk(std::false_type{}, std::true_type{}, ai.x, ai.y, ai.z, jBase, iStart, nChunk);
                    __syncwarp(kAll);
                }

                // 2) 26 distinct neighbor cells (reuses kFwdDx/Dy/Dz via sign flip, avoids 3-nested-loop register pressure)
                // With UseAabb, central-image (q==0) pure-W survivors batch across neighbor cells up to 32 atoms.
                int bufLen = 0;
                auto flushBuf = [&]() {
                    if constexpr (UseAabb)
                    {
                        if (bufLen > 0)
                        {
                            __syncwarp(kAll);
                            evalFullChunk(std::true_type{}, std::false_type{}, ai.x, ai.y, ai.z, 0, 0, bufLen);
                            __syncwarp(kAll);
                            bufLen = 0;
                        }
                    }
                    else
                    {
                        (void)bufLen;
                    }
                };
                for (int nb = 0; nb < 26; ++nb)
                {
                    const int sgn = (nb < 13) ? 1 : -1;
                    const int k   = (nb < 13) ? nb : (nb - 13);
                    int       qx = 0, qy = 0, qz = 0;
                    const int jx     = warpCellNeighborCoord(ix0, sgn * static_cast<int>(kFwdDx[k]), gv.gx, qx);
                    const int jy     = warpCellNeighborCoord(iy0, sgn * static_cast<int>(kFwdDy[k]), gv.gy, qy);
                    const int jz     = warpCellNeighborCoord(iz0, sgn * static_cast<int>(kFwdDz[k]), gv.gz, qz);
                    const int cj     = (jx * gv.gy + jy) * gv.gz + jz;
                    const int2 spanJ = gv.cellSpan[cj];
                    const int  nj    = spanJ.y;
                    if (nj == 0) continue;
                    const int   jStart    = spanJ.x;
                    const bool  bothPureW = iPureW && (gv.cellIsPureW[cj] != 0);
                    const bool  isCentral = ((qx | qy | qz) == 0);
                    const int   orient    = (qz != 0) ? qz : ((qy != 0) ? qy : qx);
                    const float tx        = static_cast<float>(qx) * bx;
                    const float ty        = static_cast<float>(qy) * by;
                    const float tz        = static_cast<float>(qz) * bz;
                    const float ax0       = (orient >= 0) ? (ai.x - tx) : ai.x;
                    const float ay0       = (orient >= 0) ? (ai.y - ty) : ai.y;
                    const float az0       = (orient >= 0) ? (ai.z - tz) : ai.z;
                    const float sxj       = (orient < 0) ? tx : 0.0f;
                    const float syj       = (orient < 0) ? ty : 0.0f;
                    const float szj       = (orient < 0) ? tz : 0.0f;

                    for (int jBase = 0; jBase < nj; jBase += 32)
                    {
                        const int nChunk = (nj - jBase < 32) ? (nj - jBase) : 32;
                        if constexpr (UseAabb)
                        {
                            bool   jKeep = false;
                            int    jSlot = 0;
                            float4 bj    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (lane < nChunk)
                            {
                                jSlot = jStart + jBase + lane;
                                bj    = xPtr[jSlot];
                                bj.x += sxj;
                                bj.y += syj;
                                bj.z += szj;
                                const float sxi = (orient >= 0) ? tx : 0.0f;
                                const float syi = (orient >= 0) ? ty : 0.0f;
                                const float szi = (orient >= 0) ? tz : 0.0f;
                                const float ex  = fmaxf(0.0f, fmaxf((shAabb[warp][0] - sxi) - bj.x, bj.x - (shAabb[warp][1] - sxi)));
                                const float ey  = fmaxf(0.0f, fmaxf((shAabb[warp][2] - syi) - bj.y, bj.y - (shAabb[warp][3] - syi)));
                                const float ez  = fmaxf(0.0f, fmaxf((shAabb[warp][4] - szi) - bj.z, bj.z - (shAabb[warp][5] - szi)));
                                jKeep           = (ex * ex + ey * ey + ez * ez < rc2 * 1.001f + 1e-7f);
                            }
                            const unsigned keepMask = __ballot_sync(kAll, jKeep);
                            const int      nKeep    = __popc(keepMask);
                            if (nKeep == 0) continue;
                            const int dst = __popc(keepMask & ((1U << lane) - 1U));
                            if (bothPureW && isCentral)
                            {
                                if (bufLen + nKeep > 32) flushBuf();
                                if (jKeep) shX[warp][bufLen + dst] = bj;
                                bufLen += nKeep;
                            }
                            else
                            {
                                flushBuf();
                                if (jKeep)
                                {
                                    shX[warp][dst] = bj;
                                    if (!bothPureW)
                                    {
                                        shTag[warp][dst]  = gv.molTagSlot[jSlot];
                                        shSlot[warp][dst] = jSlot;
                                    }
                                }
                                __syncwarp(kAll);
                                if (bothPureW) evalFullChunk(std::true_type{}, std::false_type{}, ax0, ay0, az0, 0, jStart, nKeep);
                                else           evalFullChunk(std::false_type{}, std::false_type{}, ax0, ay0, az0, 0, jStart, nKeep);
                                __syncwarp(kAll);
                            }
                        }
                        else
                        {
                            (void)isCentral;
                            if (lane < nChunk)
                            {
                                const int jSlot = jStart + jBase + lane;
                                float4    bj    = xPtr[jSlot];
                                bj.x += sxj;
                                bj.y += syj;
                                bj.z += szj;
                                shX[warp][lane] = bj;
                                if (!bothPureW) shTag[warp][lane] = gv.molTagSlot[jSlot];
                            }
                            __syncwarp(kAll);
                            if (bothPureW) evalFullChunk(std::true_type{}, std::false_type{}, ax0, ay0, az0, jBase, jStart, nChunk);
                            else           evalFullChunk(std::false_type{}, std::false_type{}, ax0, ay0, az0, jBase, jStart, nChunk);
                            __syncwarp(kAll);
                        }
                    }
                }
                flushBuf();
#pragma unroll
                for (int o = 16; o >= IWidth; o >>= 1)
                {
                    fix += __shfl_xor_sync(kAll, fix, o);
                    fiy += __shfl_xor_sync(kAll, fiy, o);
                    fiz += __shfl_xor_sync(kAll, fiz, o);
                }
                if (lj == 0 && validI)
                {
                    if (!(isfinite(fix) && isfinite(fiy) && isfinite(fiz)) && s.failure != nullptr)
                    {
                        atomicOr(s.failure, 2);
                    }
                    fPtr[iSlot] = make_float4(fix, fiy, fiz, 0.0f);
                }
            }
        }
    }
    flushVirEnerBlock<VMode, Ener, false>(acc, lane, warp, kWarps, s.forceVir6, s.potTerms6);
}

} // namespace detail

// Graph-safe, zero-memset, 3-kernel counting-sort rebuild into contiguous cell order.
// Updates s.slots.{x,v,origOfSlot,slotOfOrig} in place (preserving device addresses),
// and populates g.cellSpan, g.cellStart[0..nCells], g.cellOfSlot, and race-free g.cellIsPureW.
inline void launchRebuild(CgSlots slots, const double* box, int nAtoms, int waterType,
                          float cutoff2, const CellGrid& g, int* failure, cudaStream_t stream,
                          float minSideReq = -1.0f, int boxFailBit = 4, int rankFailBit = 8,
                          int typeFailBit = 0)
{
    const CellGridView gv     = CellGridView::from(g, waterType);
    const int          blocks = (nAtoms + 255) / 256;
    detail::cellWrapCountRankKernel<<<blocks, 256, 0, stream>>>(
            nAtoms, slots, box, gv, failure, rankFailBit, typeFailBit);
    detail::cellPrefixSumKernel<<<1, 1024, 0, stream>>>(box, cutoff2, minSideReq, gv, failure, boxFailBit);
    detail::cellScatterKernel<<<blocks, 256, 0, stream>>>(nAtoms, slots, gv);
}

inline void launchRebuild(const CgStep& s, const CellGrid& g, cudaStream_t stream)
{
    launchRebuild(s.slots, s.box, s.nAtoms, s.waterType, s.cutoff2, g, s.failure, stream);
}

template<NbVariant Var, VirMode VMode, bool Ener>
inline void launchForceT(const CgStep& s, const CellGrid& g, cudaStream_t stream)
{
    const CellGridView gv     = CellGridView::from(g, s.waterType);
    const int          blocks = (g.nCells + 3) / 4; // 4 warps = 4 cells per 128-thread block
    if constexpr (Var == NbVariant::Warp16x2Half)
        detail::cellNbHalfKernel<16, VMode, Ener, false><<<blocks, 128, 0, stream>>>(s, gv);
    else if constexpr (Var == NbVariant::Warp8x4Half)
        detail::cellNbHalfKernel<8, VMode, Ener, false><<<blocks, 128, 0, stream>>>(s, gv);
    else if constexpr (Var == NbVariant::Warp16x2Full)
        detail::cellNbFullKernel<16, VMode, Ener, false><<<blocks, 128, 0, stream>>>(s, gv);
    else if constexpr (Var == NbVariant::Warp8x4Full)
        detail::cellNbFullKernel<8, VMode, Ener, false><<<blocks, 128, 0, stream>>>(s, gv);
    else if constexpr (Var == NbVariant::Warp16x2HalfAabb)
        detail::cellNbHalfKernel<16, VMode, Ener, true><<<blocks, 128, 0, stream>>>(s, gv);
    else if constexpr (Var == NbVariant::Warp8x4HalfAabb)
        detail::cellNbHalfKernel<8, VMode, Ener, true><<<blocks, 128, 0, stream>>>(s, gv);
    else if constexpr (Var == NbVariant::Warp16x2FullAabb)
        detail::cellNbFullKernel<16, VMode, Ener, true><<<blocks, 128, 0, stream>>>(s, gv);
    else
        detail::cellNbFullKernel<8, VMode, Ener, true><<<blocks, 128, 0, stream>>>(s, gv);
}

// CgStep-compatible dispatcher. Set isotropicVirTraceOnly = true on isotropic systems (Sys B)
// when only scalar pressure is needed on !flags.bCalcEner steps (matches L2 v2 Trace1).
template<NbVariant Var = NbVariant::Warp16x2Half>
inline void launchNonbonded(const CgStep&    s,
                            const StepFlags& flags,
                            const CellGrid&  g,
                            cudaStream_t     stream,
                            bool             isotropicVirTraceOnly = false)
{
    if (flags.bCalcEner)
        launchForceT<Var, VirMode::Full6, true>(s, g, stream);
    else if (flags.bCalcVir && isotropicVirTraceOnly && !flags.needFullEkinTensor)
        launchForceT<Var, VirMode::Trace1, false>(s, g, stream);
    else if (flags.bCalcVir)
        launchForceT<Var, VirMode::Full6, false>(s, g, stream);
    else
        launchForceT<Var, VirMode::None, false>(s, g, stream);
}

#endif // __CUDACC__

} // namespace gmx5x::cell_nb

#endif // GMX5X_NEON_CELL_NB_CUH
