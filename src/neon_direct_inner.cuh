// Direct orthorhombic cell-list -> typed V10 atom-exact inner neighbor list engine (v2).
//
// Replaces both findNeighbors and splitInner on System B (no materialized outer list;
// 50-step NS/energy epoch intact) by reusing gmx5x::cell_nb::launchRebuild (20.9 us,
// race-free 1-bit/cell atomicOr) on every prune step and dispatching warps across 3
// strictly disjoint, register-lean kernels (cls 0/1/2 via classifyWarp):
//   - cls 0 (buildFastInterior, ~54% of B 15^3 warps): zero PBC shifts, zero zr loop,
//     zero exclusions, zero activeMask, zero shTagI/shMaskI (~48-64 regs on sm_89!).
//   - cls 1 (buildFastBoundary, ~33% of B 15^3 warps): zero exclusions, exact wrapped
//     z-ranges & shared (qx,qy,qz) shift.
//   - cls 2 (buildFallback, ~13% of B 15^3 warps): full exclusions (32-bit mask + CSR),
//     arbitrary cell-row/plane crossings, gz==3, and tail i0+IAtoms > nAtoms.
//
// Contract (matches list_impl::splitInner & opus_fast_prune.cuh):
//   - inner = CgListTarget{ inner.list, inner.entries, inner.start } (2*nAtoms + 1 int span)
//   - entry = j17 | (types8 << 17) | (!central << 31) at typedIndex(i, k, cap, nAtoms)
//   - Failure bits match ListFailure (BadBox=1, BadCoordinate=2, RowOverflow=4, DeltaOverflow=8).
//   - Requires box[d] / g[d] >= rInner (checked fail-closed by launchRebuild).
//   - Caller MUST run bonded remapKernel after launchRebuild since slots are permuted.
//   - Between rebuilds, atoms are NOT wrapped, so !central = ((qx|qy|qz) != 0) stays exact.
//
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#ifndef GMX5X_NEON_DIRECT_INNER_CUH
#define GMX5X_NEON_DIRECT_INNER_CUH

#include "astra_device_list.cuh"
#include "neon_cell_nb.cuh"

#include <cstdint>

#if defined(__CUDACC__) && defined(GMX5X_LIST_V10)
namespace gmx5x::direct_inner
{

enum class BuildVariant : int
{
    Split8iDir = 0, // 8i interior + 8i boundary + 4i fallback, direct typedIndex stores (0 smem)
    Split8iStg = 1, // 8i interior + 8i boundary + 4i fallback, conflict-free shBuf[4][8][68] staging
    Split4iDir = 2, // 4i interior + 4i boundary + 4i fallback, direct typedIndex stores (48 regs)
    Split4iStg = 3, // 4i interior + 4i boundary + 4i fallback, shBuf[4][4][68] staging
    Split8iPar    = 4, // 2-kernel: NoExcl8i (interior+boundary) + Fallback4i, direct stores
    Split8iParStg = 5  // 2-kernel: NoExcl8i (interior+boundary) + Fallback4i, staged stores
};

namespace detail
{

constexpr int      kWarps    = 4;
constexpr int      kShStride = 68; // 68 % 32 == 4 -> conflict-free 8x4 coalesced 128-B reads
constexpr unsigned kAll      = 0xffffffffU;

__device__ __forceinline__ void decodeCell(int c, int gy, int gz, int& ix, int& iy, int& iz)
{
    iz          = c % gz;
    const int t = c / gz;
    iy          = t % gy;
    ix          = t / gy;
}

// Pure, deterministic partition of warpId into {0=fastInterior, 1=fastBoundary, 2=fallback}.
// Note: every warp returns the exact same class across all 3 kernels -> strictly disjoint!
template<int IAtoms>
__device__ __forceinline__ int classifyWarp(int                          i0,
                                            int                          nAtoms,
                                            int                          gx,
                                            int                          gy,
                                            int                          gz,
                                            const std::uint16_t* __restrict__ cellOfSlot,
                                            const std::uint32_t* __restrict__ molTagSlot,
                                            int&                         ix0,
                                            int&                         iy0,
                                            int&                         izLo,
                                            int&                         izHi)
{
    if (i0 + IAtoms > nAtoms) return 2;
    const int c0    = static_cast<int>(__ldg(&cellOfSlot[i0]));
    const int cLast = static_cast<int>(__ldg(&cellOfSlot[i0 + IAtoms - 1]));
    if (cLast != c0 && cLast != c0 + 1) return 2;
    decodeCell(c0, gy, gz, ix0, iy0, izLo);
    izHi = izLo;
    if (cLast == c0 + 1)
    {
        if (izLo + 1 >= gz || gz < 4) return 2;
        izHi = izLo + 1;
    }
    bool hasExcl = false;
#pragma unroll
    for (int a = 0; a < IAtoms; ++a)
    {
        hasExcl |= (__ldg(&molTagSlot[i0 + a]) != cell_nb::kTagWater);
    }
    if (hasExcl) return 2;
    if (ix0 >= 1 && ix0 <= gx - 2 && iy0 >= 1 && iy0 <= gy - 2 && izLo >= 1 && izHi <= gz - 2)
    {
        return 0;
    }
    return 1;
}

// Shared-memory coalesced 128-B stripe flush helper (conflict-free stride 68).
template<int IAtoms>
__device__ __forceinline__ void flushStagedStriped(
        std::uint32_t (&shBuf)[kWarps][IAtoms][kShStride],
        int (&shFlushed)[kWarps][IAtoms],
        int (&shBufCnt)[kWarps][IAtoms],
        int (&cntA)[IAtoms],
        int warp,
        int lane,
        int i0,
        int nAtoms,
        int cap,
        std::uint32_t* __restrict__ outEntries,
        bool drainAll)
{
    if (lane == 0)
    {
#pragma unroll
        for (int a = 0; a < IAtoms; ++a) shBufCnt[warp][a] = cntA[a];
    }
    __syncwarp(kAll);
    const int grpBase = (i0 >> 3) * (8 * cap);
    const int grpSub  = i0 & 7;
    const int a       = lane >> 2;
    const int s       = lane & 3;
    int       f = 0, bc = 0, nWrite = 0;
    if (a < IAtoms && (i0 + a) < nAtoms)
    {
        f      = shFlushed[warp][a];
        bc     = shBufCnt[warp][a];
        nWrite = drainAll ? ((bc + 3) >> 2) : (bc >> 2);
    }
    for (int blk = 0; blk < 16; ++blk)
    {
        if (!__any_sync(kAll, blk < nWrite)) break;
        const int pos = (blk << 2) + s;
        if (blk < nWrite && (!drainAll || pos < bc))
        {
            const int k = f + pos;
            if (k < cap)
            {
                outEntries[grpBase + (k >> 2) * 32 + (grpSub + a) * 4 + s] = shBuf[warp][a][pos];
            }
        }
    }
    __syncwarp(kAll);
    if (!drainAll)
    {
        if (lane < IAtoms)
        {
            const int bcL   = shBufCnt[warp][lane];
            const int nEmit = bcL & ~3;
            const int rem   = bcL & 3;
            for (int t = 0; t < rem; ++t) shBuf[warp][lane][t] = shBuf[warp][lane][nEmit + t];
            shFlushed[warp][lane] += nEmit;
        }
        __syncwarp(kAll);
#pragma unroll
        for (int k = 0; k < IAtoms; ++k) cntA[k] &= 3;
    }
}

template<int IAtoms>
__device__ __forceinline__ void publishRows(int i0, int nAtoms, int cap, const int used[IAtoms],
                                            int* __restrict__ startBuf, int* failure)
{
    int* const endBuf = startBuf + nAtoms + 1;
#pragma unroll
    for (int a = 0; a < IAtoms; ++a)
    {
        const int i = i0 + a;
        if (i < nAtoms)
        {
            const int u = used[a];
            if (u > cap && failure != nullptr) atomicOr(failure, ListFailure::RowOverflow);
            startBuf[i] = i * cap;
            endBuf[i]   = i * cap + ((u < cap) ? u : cap);
        }
    }
}

// Kernel 0: strictly interior, zero-exclusion, single-or-z-adjacent-cell fast path (Striped V10).
// Matches bare pKernel register footprint (~48-64 regs on sm_89).
template<int IAtoms, bool UseStage>
__launch_bounds__(128) __global__
        void buildFastInteriorKernel(const float4* __restrict__ xPtr,
                                     int nAtoms,
                                     int gx,
                                     int gy,
                                     int gz,
                                     float rIn2,
                                     const int* __restrict__ cellStart,
                                     const std::uint16_t* __restrict__ cellOfSlot,
                                     const std::uint32_t* __restrict__ molTagSlot,
                                     std::uint32_t* __restrict__ outEntries,
                                     int* __restrict__ startBuf,
                                     int cap,
                                     int* failure)
{
    const int warpId = (blockIdx.x * 128 + threadIdx.x) >> 5;
    const int i0     = warpId * IAtoms;
    int       ix0, iy0, izLo, izHi;
    if (classifyWarp<IAtoms>(i0, nAtoms, gx, gy, gz, cellOfSlot, molTagSlot, ix0, iy0, izLo, izHi) != 0)
    {
        return;
    }
    const int      lane   = threadIdx.x & 31;
    const int      warp   = threadIdx.x >> 5;
    const unsigned ltMask = (1U << lane) - 1U;

    __shared__ std::uint32_t shBuf[UseStage ? kWarps : 1][UseStage ? IAtoms : 1][UseStage ? kShStride : 1];
    __shared__ int           shFlushed[UseStage ? kWarps : 1][UseStage ? IAtoms : 1];
    __shared__ int           shBufCnt[UseStage ? kWarps : 1][UseStage ? IAtoms : 1];

    float         ix[IAtoms], iy[IAtoms], iz[IAtoms];
    int           cntA[IAtoms];
    std::uint32_t tiPack = 0U;
#pragma unroll
    for (int a = 0; a < IAtoms; ++a)
    {
        const float4 p = __ldg(&xPtr[i0 + a]);
        ix[a]          = p.x;
        iy[a]          = p.y;
        iz[a]          = p.z;
        tiPack |= (__float_as_uint(p.w) & 15U) << (a * 4);
        cntA[a] = 0;
        if constexpr (UseStage)
        {
            if (lane == 0) shFlushed[warp][a] = 0;
        }
    }
    if constexpr (UseStage) __syncwarp(kAll);
    else
    {
        const int u = UseStage ? (static_cast<int>(shBuf[0][0][0]) + shFlushed[0][0] + shBufCnt[0][0]) : 0;
        (void)u;
        (void)warp;
    }

    const int zLo = izLo - 1;
    const int zHi = izHi + 2;
    const int grpBase = (i0 >> 3) * (8 * cap);
    const int grpSub  = i0 & 7;
    (void)grpBase; (void)grpSub;
    int sinceFlush;
    if constexpr (UseStage) sinceFlush = 0;

#pragma unroll 1
    for (int dxy = 0; dxy < 9; ++dxy)
    {
        const int dx  = (dxy >= 6) ? 1 : ((dxy >= 3) ? 0 : -1);
        const int dy  = dxy - (dx + 1) * 3 - 1;
        const int rb  = ((ix0 + dx) * gy + (iy0 + dy)) * gz;
        const int jLo = __ldg(&cellStart[rb + zLo]);
        const int jHi = __ldg(&cellStart[rb + zHi]);
        for (int off = jLo; off < jHi; off += 32)
        {
            const int    j    = off + lane;
            const float4 bj   = (j < jHi) ? __ldg(&xPtr[j]) : make_float4(1e9f, 1e9f, 1e9f, 0.0f);
            unsigned     near = 0U;
#pragma unroll
            for (int a = 0; a < IAtoms; ++a)
            {
                const float rx = ix[a] - bj.x;
                const float ry = iy[a] - bj.y;
                const float rz = iz[a] - bj.z;
                near |= static_cast<unsigned>(fmaf(rx, rx, fmaf(ry, ry, rz * rz)) < rIn2) << a;
            }
            if (dxy == 4 && static_cast<unsigned>(j - i0) < static_cast<unsigned>(IAtoms))
            {
                near &= ~(1U << static_cast<unsigned>(j - i0));
            }
            if (!__any_sync(kAll, near != 0U)) continue;
            const unsigned tj = __float_as_uint(bj.w) & 15U;
            if constexpr (UseStage)
            {
                int maxCnt = 0;
#pragma unroll
                for (int a = 0; a < IAtoms; ++a)
                {
                    const unsigned v = __ballot_sync(kAll, (near >> a) & 1U);
                    if (v != 0U)
                    {
                        const int c = __popc(v);
                        if ((near >> a) & 1U)
                        {
                            shBuf[warp][a][cntA[a] + __popc(v & ltMask)] =
                                    static_cast<unsigned>(j) | (((tiPack >> (a * 4)) & 15U) << 21U)
                                    | (tj << 17U);
                        }
                        cntA[a] += c;
                        if (c > maxCnt) maxCnt = c;
                    }
                }
                sinceFlush += maxCnt;
                if (sinceFlush >= 32)
                {
                    flushStagedStriped<IAtoms>(shBuf, shFlushed, shBufCnt, cntA, warp, lane, i0,
                                               nAtoms, cap, outEntries, false);
                    sinceFlush = 3;
                }
            }
            else
            {
#pragma unroll
                for (int a = 0; a < IAtoms; ++a)
                {
                    const unsigned v = __ballot_sync(kAll, (near >> a) & 1U);
                    if (v != 0U)
                    {
                        if ((near >> a) & 1U)
                        {
                            const int k = cntA[a] + __popc(v & ltMask);
                            if (k < cap)
                            {
                                outEntries[grpBase + (k >> 2) * 32 + (grpSub + a) * 4 + (k & 3)] =
                                        static_cast<unsigned>(j)
                                        | (((tiPack >> (a * 4)) & 15U) << 21U) | (tj << 17U);
                            }
                        }
                        cntA[a] += __popc(v);
                    }
                }
            }
        }
    }
    if constexpr (UseStage)
    {
        flushStagedStriped<IAtoms>(shBuf, shFlushed, shBufCnt, cntA, warp, lane, i0, nAtoms, cap,
                                   outEntries, true);
        if (lane == 0)
        {
            int used[IAtoms];
#pragma unroll
            for (int a = 0; a < IAtoms; ++a) used[a] = shFlushed[warp][a] + cntA[a];
            publishRows<IAtoms>(i0, nAtoms, cap, used, startBuf, failure);
        }
    }
    else
    {
        if (lane == 0) publishRows<IAtoms>(i0, nAtoms, cap, cntA, startBuf, failure);
    }
}

// Kernel 1: zero-exclusion periodic boundary (or all zero-excl if IncludeInterior=true) fast path.
template<int IAtoms, bool UseStage, bool IncludeInterior>
__launch_bounds__(128) __global__
        void buildFastBoundaryKernel(const float4* __restrict__ xPtr,
                                     const double* __restrict__ box,
                                     int nAtoms,
                                     int gx,
                                     int gy,
                                     int gz,
                                     float rIn2,
                                     const int* __restrict__ cellStart,
                                     const std::uint16_t* __restrict__ cellOfSlot,
                                     const std::uint32_t* __restrict__ molTagSlot,
                                     std::uint32_t* __restrict__ outEntries,
                                     int* __restrict__ startBuf,
                                     int cap,
                                     int* failure)
{
    const int warpId = (blockIdx.x * 128 + threadIdx.x) >> 5;
    const int i0     = warpId * IAtoms;
    int       ix0, iy0, izLo, izHi;
    const int cls = classifyWarp<IAtoms>(i0, nAtoms, gx, gy, gz, cellOfSlot, molTagSlot, ix0, iy0, izLo, izHi);
    if constexpr (IncludeInterior)
    {
        if (cls == 2) return;
    }
    else
    {
        if (cls != 1) return;
    }
    const int      lane   = threadIdx.x & 31;
    const int      warp   = threadIdx.x >> 5;
    const unsigned ltMask = (1U << lane) - 1U;

    __shared__ std::uint32_t shBuf[UseStage ? kWarps : 1][UseStage ? IAtoms : 1][UseStage ? kShStride : 1];
    __shared__ int           shFlushed[UseStage ? kWarps : 1][UseStage ? IAtoms : 1];
    __shared__ int           shBufCnt[UseStage ? kWarps : 1][UseStage ? IAtoms : 1];

    float         ix[IAtoms], iy[IAtoms], iz[IAtoms];
    int           cntA[IAtoms];
    std::uint32_t tiPack = 0U;
#pragma unroll
    for (int a = 0; a < IAtoms; ++a)
    {
        const float4 p = __ldg(&xPtr[i0 + a]);
        ix[a]          = p.x;
        iy[a]          = p.y;
        iz[a]          = p.z;
        tiPack |= (__float_as_uint(p.w) & 15U) << (a * 4);
        cntA[a] = 0;
        if constexpr (UseStage)
        {
            if (lane == 0) shFlushed[warp][a] = 0;
        }
    }
    if constexpr (UseStage) __syncwarp(kAll);
    else
    {
        const int u = UseStage ? (static_cast<int>(shBuf[0][0][0]) + shFlushed[0][0] + shBufCnt[0][0]) : 0;
        (void)u;
        (void)warp;
    }

    const float bx      = static_cast<float>(box[0]);
    const float by      = static_cast<float>(box[1]);
    const float bz      = static_cast<float>(box[2]);
    const int   za      = izLo - 1;
    const int   zb      = izHi + 1;
    const int   grpBase = (i0 >> 3) * (8 * cap);
    const int   grpSub  = i0 & 7;
    (void)grpBase; (void)grpSub;
    int sinceFlush;
    if constexpr (UseStage) sinceFlush = 0;

    for (int dxy = 0; dxy < 9; ++dxy)
    {
        const int dx = (dxy >= 6) ? 1 : ((dxy >= 3) ? 0 : -1);
        const int dy = dxy - (dx + 1) * 3 - 1;
        int       qx = 0, qy = 0;
        const int jx = cell_nb::detail::warpCellNeighborCoord(ix0, dx, gx, qx);
        const int jy = cell_nb::detail::warpCellNeighborCoord(iy0, dy, gy, qy);
        const int rb = (jx * gy + jy) * gz;
        for (int zr = 0; zr < 3; ++zr)
        {
            int zs = 0, ze = 0, qz = 0;
            if (zr == 0)
            {
                if (za >= 0) continue;
                zs = gz + za; ze = gz; qz = -1;
            }
            else if (zr == 1)
            {
                zs = (za > 0) ? za : 0;
                ze = (zb + 1 < gz) ? (zb + 1) : gz;
                qz = 0;
            }
            else
            {
                if (zb < gz) continue;
                zs = 0; ze = zb - gz + 1; qz = +1;
            }
            const int jLo = __ldg(&cellStart[rb + zs]);
            const int jHi = __ldg(&cellStart[rb + ze]);
            if (jLo >= jHi) continue;
            const float    tx    = static_cast<float>(qx) * bx;
            const float    ty    = static_cast<float>(qy) * by;
            const float    tz    = static_cast<float>(qz) * bz;
            const unsigned ncBit = ((qx | qy | qz) == 0) ? 0U : 0x80000000U;
            const bool     isSelfStrip = (dxy == 4 && zr == 1);

            for (int off = jLo; off < jHi; off += 32)
            {
                const int    j  = off + lane;
                const float4 bj = (j < jHi) ? __ldg(&xPtr[j]) : make_float4(1e9f, 1e9f, 1e9f, 0.0f);
                const float  px = bj.x + tx;
                const float  py = bj.y + ty;
                const float  pz = bj.z + tz;
                unsigned     near = 0U;
#pragma unroll
                for (int a = 0; a < IAtoms; ++a)
                {
                    const float rx = ix[a] - px;
                    const float ry = iy[a] - py;
                    const float rz = iz[a] - pz;
                    near |= static_cast<unsigned>(fmaf(rx, rx, fmaf(ry, ry, rz * rz)) < rIn2) << a;
                }
                if (isSelfStrip && static_cast<unsigned>(j - i0) < static_cast<unsigned>(IAtoms))
                {
                    near &= ~(1U << static_cast<unsigned>(j - i0));
                }
                if (!__any_sync(kAll, near != 0U)) continue;
                const unsigned tj = __float_as_uint(bj.w) & 15U;
                if constexpr (UseStage)
                {
                    int maxCnt = 0;
#pragma unroll
                    for (int a = 0; a < IAtoms; ++a)
                    {
                        const unsigned v = __ballot_sync(kAll, (near >> a) & 1U);
                        if (v != 0U)
                        {
                            const int c = __popc(v);
                            if ((near >> a) & 1U)
                            {
                                shBuf[warp][a][cntA[a] + __popc(v & ltMask)] =
                                        static_cast<unsigned>(j)
                                        | (((tiPack >> (a * 4)) & 15U) << 21U) | (tj << 17U) | ncBit;
                            }
                            cntA[a] += c;
                            if (c > maxCnt) maxCnt = c;
                        }
                    }
                    sinceFlush += maxCnt;
                    if (sinceFlush >= 32)
                    {
                        flushStagedStriped<IAtoms>(shBuf, shFlushed, shBufCnt, cntA, warp, lane, i0,
                                                   nAtoms, cap, outEntries, false);
                        sinceFlush = 3;
                    }
                }
                else
                {
#pragma unroll
                    for (int a = 0; a < IAtoms; ++a)
                    {
                        const unsigned v = __ballot_sync(kAll, (near >> a) & 1U);
                        if (v != 0U)
                        {
                            if ((near >> a) & 1U)
                            {
                                const int k = cntA[a] + __popc(v & ltMask);
                                if (k < cap)
                                {
                                    outEntries[grpBase + (k >> 2) * 32 + (grpSub + a) * 4 + (k & 3)] =
                                            static_cast<unsigned>(j)
                                            | (((tiPack >> (a * 4)) & 15U) << 21U) | (tj << 17U)
                                            | ncBit;
                                }
                            }
                            cntA[a] += __popc(v);
                        }
                    }
                }
            }
        }
    }
    if constexpr (UseStage)
    {
        flushStagedStriped<IAtoms>(shBuf, shFlushed, shBufCnt, cntA, warp, lane, i0, nAtoms, cap,
                                   outEntries, true);
        if (lane == 0)
        {
            int used[IAtoms];
#pragma unroll
            for (int a = 0; a < IAtoms; ++a) used[a] = shFlushed[warp][a] + cntA[a];
            publishRows<IAtoms>(i0, nAtoms, cap, used, startBuf, failure);
        }
    }
    else
    {
        if (lane == 0) publishRows<IAtoms>(i0, nAtoms, cap, cntA, startBuf, failure);
    }
}

// Kernel 2: general fallback (exclusions, cell-row/plane crossings, gz==3, tail i0+IAtoms>nAtoms,
// and ALL warps when Striped==false for nAtoms < 32768). Always publishes *inner.list on warpId==0.
template<int ParentI, bool Striped>
__launch_bounds__(128) __global__
        void buildFallbackKernel(const float4* __restrict__ xPtr,
                                 const int* __restrict__ origOfSlot,
                                 const double* __restrict__ box,
                                 int                   nAtoms,
                                 float                 rInner,
                                 cell_nb::CellGridView gv,
                                 CgListTarget          inner,
                                 int                   cap,
                                 int*                  failure)
{
    constexpr int  kI     = 4; // low-register 4i fallback (1 or 2 warps per ParentI warp)
    const int      warpId = (blockIdx.x * 128 + threadIdx.x) >> 5;
    const int      lane   = threadIdx.x & 31;
    const int      warp   = threadIdx.x >> 5;
    const int      i0     = warpId * kI;
    int* const     start  = inner.rowEnd;
    int* const     end    = start + nAtoms + 1;

    if (warpId == 0 && lane == 0)
    {
        if (nAtoms > kMaxListAtoms || (Striped && (cap & 3) != 0) || cap <= 0)
        {
            if (failure != nullptr) atomicOr(failure, ListFailure::RowOverflow);
        }
        start[nAtoms] = nAtoms * cap;
        *inner.list   = CgPairList{ start, inner.entries, nAtoms, nAtoms * cap, 1, rInner, end, cap
#    ifdef GMX5X_LIST_V5
                                  ,
                                  nullptr, 0, cap
#    endif
        };
    }
    if (i0 >= nAtoms) return;

    if constexpr (Striped)
    {
        // Skip iff our enclosing ParentI warp was handled by cls 0 or cls 1.
        const int pI0 = (i0 / ParentI) * ParentI;
        int       dx, dy, dz0, dz1;
        if (classifyWarp<ParentI>(pI0, nAtoms, gv.gx, gv.gy, gv.gz, gv.cellOfSlot, gv.molTagSlot,
                                  dx, dy, dz0, dz1)
            != 2)
        {
            return;
        }
    }

    const int      count  = (nAtoms - i0 < kI) ? (nAtoms - i0) : kI;
    const unsigned ltMask = (1U << lane) - 1U;
    __shared__ std::uint32_t shTagI[kWarps][kI];
    __shared__ std::uint32_t shMaskI[kWarps][kI];
    __shared__ std::uint16_t shCellA[kWarps][kI];

    float         ix[kI], iy[kI], iz[kI];
    int           used[kI];
    std::uint32_t tiPack       = 0U;
    bool          groupHasExcl = false;
#pragma unroll
    for (int a = 0; a < kI; ++a)
    {
        const int      is = (a < count) ? (i0 + a) : (i0 + count - 1);
        const float4   p  = __ldg(&xPtr[is]);
        ix[a]             = p.x;
        iy[a]             = p.y;
        iz[a]             = p.z;
        const unsigned t  = __float_as_uint(p.w);
        if (a < count && t >= 16U && lane == 0 && failure != nullptr)
        {
            atomicOr(failure, ListFailure::DeltaOverflow);
        }
        tiPack |= (t & 15U) << (a * 4);
        used[a]                 = 0;
        const std::uint32_t tag = __ldg(&gv.molTagSlot[is]);
        if (a < count && tag != cell_nb::kTagWater) groupHasExcl = true;
        if (lane == 0)
        {
            shCellA[warp][a] = __ldg(&gv.cellOfSlot[is]);
            shTagI[warp][a]  = tag;
            shMaskI[warp][a] = __ldg(&gv.exclMaskSlot[is]);
        }
    }
    __syncwarp(kAll);

    const float                 bx         = static_cast<float>(box[0]);
    const float                 by         = static_cast<float>(box[1]);
    const float                 bz         = static_cast<float>(box[2]);
    const float                 rIn2       = rInner * rInner;
    std::uint32_t* __restrict__ outEntries = inner.entries;
    const int                   grpBase    = (i0 >> 3) * (8 * cap);
    const int                   grpSub     = i0 & 7;
    (void)grpBase; (void)grpSub;

    int cur = 0;
    while (cur < count)
    {
        const int c0 = static_cast<int>(shCellA[warp][cur]);
        unsigned  activeMask = 0U;
        while (cur < count && static_cast<int>(shCellA[warp][cur]) == c0)
        {
            activeMask |= (1U << static_cast<unsigned>(cur));
            ++cur;
        }
        int cx, cy, cz;
        decodeCell(c0, gv.gy, gv.gz, cx, cy, cz);
        const int za = cz - 1;
        const int zb = cz + 1;
        for (int dxy = 0; dxy < 9; ++dxy)
        {
            const int dx = (dxy >= 6) ? 1 : ((dxy >= 3) ? 0 : -1);
            const int dy = dxy - (dx + 1) * 3 - 1;
            int       qx = 0, qy = 0;
            const int jx = cell_nb::detail::warpCellNeighborCoord(cx, dx, gv.gx, qx);
            const int jy = cell_nb::detail::warpCellNeighborCoord(cy, dy, gv.gy, qy);
            const int rb = (jx * gv.gy + jy) * gv.gz;
            for (int zr = 0; zr < 3; ++zr)
            {
                int zs = 0, ze = 0, qz = 0;
                if (zr == 0)
                {
                    if (za >= 0) continue;
                    zs = gv.gz + za; ze = gv.gz; qz = -1;
                }
                else if (zr == 1)
                {
                    zs = (za > 0) ? za : 0;
                    ze = (zb + 1 < gv.gz) ? (zb + 1) : gv.gz;
                    qz = 0;
                }
                else
                {
                    if (zb < gv.gz) continue;
                    zs = 0; ze = zb - gv.gz + 1; qz = +1;
                }
                const int jLo = __ldg(&gv.cellStart[rb + zs]);
                const int jHi = __ldg(&gv.cellStart[rb + ze]);
                if (jLo >= jHi) continue;
                const float    tx        = static_cast<float>(qx) * bx;
                const float    ty        = static_cast<float>(qy) * by;
                const float    tz        = static_cast<float>(qz) * bz;
                const bool     isCentral = ((qx | qy | qz) == 0);
                const unsigned ncBit     = isCentral ? 0U : 0x80000000U;
                for (int off = jLo; off < jHi; off += 32)
                {
                    const int j    = off + lane;
                    unsigned  near = 0U;
                    unsigned  tj   = 0U;
                    if (j < jHi)
                    {
                        const float4 bj = __ldg(&xPtr[j]);
                        const float  px = bj.x + tx;
                        const float  py = bj.y + ty;
                        const float  pz = bj.z + tz;
#pragma unroll
                        for (int a = 0; a < kI; ++a)
                        {
                            const float rx = ix[a] - px;
                            const float ry = iy[a] - py;
                            const float rz = iz[a] - pz;
                            near |= static_cast<unsigned>(
                                            fmaf(rx, rx, fmaf(ry, ry, rz * rz)) < rIn2)
                                    << a;
                        }
                        near &= activeMask;
                        if (isCentral && static_cast<unsigned>(j - i0) < static_cast<unsigned>(kI))
                        {
                            near &= ~(1U << static_cast<unsigned>(j - i0));
                        }
                        if (groupHasExcl && near != 0U)
                        {
                            const std::uint32_t tagJ = __ldg(&gv.molTagSlot[j]);
                            if (tagJ != cell_nb::kTagWater)
                            {
#pragma unroll
                                for (int a = 0; a < kI; ++a)
                                {
                                    if ((near >> a) & 1U)
                                    {
                                        if (cell_nb::detail::isExcludedPair(
                                                    shTagI[warp][a], shMaskI[warp][a], tagJ,
                                                    gv.excl, origOfSlot, i0 + a, j))
                                        {
                                            near &= ~(1U << a);
                                        }
                                    }
                                }
                            }
                        }
                        if (near != 0U)
                        {
                            tj = __float_as_uint(bj.w);
                            if (tj >= 16U)
                            {
                                if (failure != nullptr) atomicOr(failure, ListFailure::DeltaOverflow);
                                tj = 0U;
                            }
                        }
                    }
                    if (!__any_sync(kAll, near != 0U)) continue;
#pragma unroll
                    for (int a = 0; a < kI; ++a)
                    {
                        const unsigned v = __ballot_sync(kAll, (near >> a) & 1U);
                        if (v != 0U)
                        {
                            if ((near >> a) & 1U)
                            {
                                const int k = used[a] + __popc(v & ltMask);
                                if (k < cap)
                                {
                                    const std::uint32_t code =
                                            static_cast<unsigned>(j)
                                            | (((tiPack >> (a * 4)) & 15U) << 21U) | (tj << 17U)
                                            | ncBit;
                                    if constexpr (Striped)
                                        outEntries[grpBase + (k >> 2) * 32 + (grpSub + a) * 4 + (k & 3)] = code;
                                    else
                                        outEntries[(i0 + a) * cap + k] = code;
                                }
                            }
                            used[a] += __popc(v);
                        }
                    }
                }
            }
        }
    }
    if (lane == 0) publishRows<kI>(i0, nAtoms, cap, used, start, failure);
}

} // namespace detail

struct DirectInnerEngine
{
    cell_nb::CellGrid grid{};
    int               nAtoms    = 0;
    int               waterType = -1;

    cudaError_t allocate(const HostSystem& h, int gx, int gy, int gz, CgExclusions dExcl, float minSide = 0.0f)
    {
        nAtoms    = h.size();
        waterType = h.waterType;
        // Configure Ada/Ampere SMEM carveout outside CUDA graph capture for 8i staged kernels.
        cudaFuncSetAttribute(detail::buildFastInteriorKernel<8, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(detail::buildFastBoundaryKernel<8, true, false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(detail::buildFastBoundaryKernel<8, true, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        return grid.allocate(h, gx, gy, gz, minSide, dExcl);
    }

    void release()
    {
        grid.release();
        nAtoms    = 0;
        waterType = -1;
    }

    std::size_t bytes() const
    {
        const std::size_t n   = static_cast<std::size_t>(nAtoms);
        const std::size_t nc  = static_cast<std::size_t>(grid.nCells);
        const std::size_t nmw = (nc + 31U) >> 5U;
        return nc * (sizeof(int) + sizeof(int2) + sizeof(unsigned char)) + (nc + 1U) * sizeof(int)
               + nmw * sizeof(unsigned int)
               + n * (sizeof(std::uint32_t) * 5U + sizeof(std::uint16_t) + sizeof(float4) * 2U
                      + sizeof(int));
    }
};

template<BuildVariant Var = BuildVariant::Split8iStg>
inline void launchBuildInner(const float4*            x,
                             const int*               origOfSlot,
                             const double*            box,
                             int                      nAtoms,
                             int                      waterType,
                             float                    rInner,
                             const cell_nb::CellGrid& grid,
                             CgListTarget             inner,
                             int                      cap,
                             int*                     failure,
                             cudaStream_t             stream)
{
    constexpr int  kI       = (Var == BuildVariant::Split4iDir || Var == BuildVariant::Split4iStg) ? 4 : 8;
    constexpr bool kStage   = (Var == BuildVariant::Split8iStg || Var == BuildVariant::Split4iStg
                               || Var == BuildVariant::Split8iParStg);
    constexpr bool kMerged  = (Var == BuildVariant::Split8iPar || Var == BuildVariant::Split8iParStg);
    const cell_nb::CellGridView gv = cell_nb::CellGridView::from(grid, waterType);
    const int bl4                  = ((nAtoms + 3) / 4 + 3) / 4;
    if (nAtoms < 32768)
    {
        detail::buildFallbackKernel<kI, false><<<bl4, 128, 0, stream>>>(
                x, origOfSlot, box, nAtoms, rInner, gv, inner, cap, failure);
        return;
    }
    const int   blI  = ((nAtoms + kI - 1) / kI + 3) / 4;
    const float rIn2 = rInner * rInner;
    if constexpr (kMerged)
    {
        detail::buildFastBoundaryKernel<8, kStage, true><<<blI, 128, 0, stream>>>(
                x, box, nAtoms, grid.gx, grid.gy, grid.gz, rIn2, grid.cellStart, grid.cellOfSlot,
                grid.molTagSlot, inner.entries, inner.rowEnd, cap, failure);
    }
    else
    {
        detail::buildFastInteriorKernel<kI, kStage><<<blI, 128, 0, stream>>>(
                x, nAtoms, grid.gx, grid.gy, grid.gz, rIn2, grid.cellStart, grid.cellOfSlot,
                grid.molTagSlot, inner.entries, inner.rowEnd, cap, failure);
        detail::buildFastBoundaryKernel<kI, kStage, false><<<blI, 128, 0, stream>>>(
                x, box, nAtoms, grid.gx, grid.gy, grid.gz, rIn2, grid.cellStart, grid.cellOfSlot,
                grid.molTagSlot, inner.entries, inner.rowEnd, cap, failure);
    }
    detail::buildFallbackKernel<kI, true><<<bl4, 128, 0, stream>>>(
            x, origOfSlot, box, nAtoms, rInner, gv, inner, cap, failure);
}

// Complete direct rebuild + V10 typed inner-list construction (replaces both findNeighbors & splitInner).
// Caller invokes bonded remapKernel afterward since slots are permuted into contiguous cell order.
template<BuildVariant Var = BuildVariant::Split8iStg>
inline void launchRebuildAndBuildInner(CgSlots                  slots,
                                       const double*            box,
                                       int                      nAtoms,
                                       int                      waterType,
                                       float                    rInner,
                                       const cell_nb::CellGrid& grid,
                                       CgListTarget             inner,
                                       int                      cap,
                                       int*                     failure,
                                       cudaStream_t             stream)
{
    cell_nb::launchRebuild(slots, box, nAtoms, waterType, rInner * rInner, grid, failure, stream,
                           rInner, ListFailure::BadBox, ListFailure::RowOverflow,
                           ListFailure::DeltaOverflow);
    launchBuildInner<Var>(slots.x, slots.origOfSlot, box, nAtoms, waterType, rInner, grid, inner,
                          cap, failure, stream);
}

} // namespace gmx5x::direct_inner
#endif // __CUDACC__ && GMX5X_LIST_V10

#endif // GMX5X_NEON_DIRECT_INNER_CUH
