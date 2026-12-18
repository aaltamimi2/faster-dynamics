// [OPUS] Fast inner-list prune (built for System B): V10 directed atom lists from Ci=4 full outer rows (AtomExact),
// stripe layout typedIndex(i,k,cap,n) for n >= 32768. Drop-in for list_impl::splitInner<4> with an identical
// result: same retention test (same float expressions), same entry codes, same per-atom order (outer order),
// same start/end/descriptor writes, same failure bits. Entries at k >= count are unspecified (as in splitInner,
// which leaves them stale); consumers read k < count only.
//
// Differences from splitInner, performance only:
//  * two warps (the two Ci=4 outer rows) per stripe group of 8 atoms; retained codes (k < cap) are staged in
//    shared memory as per-atom rows and each group's stripe block is written with coalesced stores;
//  * predicated ballot compaction, type-range (DeltaOverflow) test hoisted out of the per-atom path,
//    warp-uniform central / minimum-image selection (bitwise equal to both), pinned staging/type registers;
//  * outer entries prefetched one (Pipe 1) or two (Pipe 2) batches ahead.
//
// Entry points (Ci = 4, full list, AtomExact, 32768 <= nAtoms <= kMaxListAtoms = 2^17: the typedIndex stripe layout
// and the 17-bit V10 j field; cap 128 / 144 / 192; others throw. No system-specific atom count; atom types >= 16
// fail closed with DeltaOverflow exactly as splitInner):
//   gmx5x::launchFastPrune(x, box, cfg, outer, CgListTarget{inner.list, inner.entries, inner.start}, cap,
//                          failure, stream)                       whole list
//   gmx5x::launchRollingPrune(..., cap, failure, part, parts, stream)  stripe groups g = i / 8 with g % parts == part
// CgListTarget.rowEnd carries the 2n+1 int span of list_impl::Target::start: start[0..n], end = start + n + 1.
#ifndef GMX5X_OPUS_FAST_PRUNE_CUH
#define GMX5X_OPUS_FAST_PRUNE_CUH

#include "astra_device_list.cuh" // CgPairList, CgListConfig, CgListTarget, ListFailure, typedIndex (V10)

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__) && defined(GMX5X_LIST_V10)
namespace gmx5x
{
namespace opus_prune
{
constexpr unsigned c_fullMask = 0xffffffffU;
constexpr unsigned c_padEntry = 0x80000000U; // central, mask 0, j 0: never retained, keeps the batch central

// Exactly list_impl::Box (float box, 1/length, fmaf order)
struct PruneBox
{
    float3 length, inv;
};
__device__ __forceinline__ PruneBox pruneBox(const double* box)
{
    PruneBox b;
    b.length = make_float3(box[0], box[1], box[2]);
    b.inv    = make_float3(1.0f / b.length.x, 1.0f / b.length.y, 1.0f / b.length.z);
    return b;
}
__device__ __forceinline__ float pruneDirect2(const float4& a, const float4& b)
{
    const float x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
    return fmaf(x, x, fmaf(y, y, z * z));
}
// list_impl::Box::distance2 (minimum image per component)
__device__ __forceinline__ float pruneDistance2(const PruneBox& bx, const float4& a, const float4& b)
{
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    const float x  = fmaf(-rintf(dx * bx.inv.x), bx.length.x, dx);
    const float y  = fmaf(-rintf(dy * bx.inv.y), bx.length.y, dy);
    const float z  = fmaf(-rintf(dz * bx.inv.z), bx.length.z, dz);
    return fmaf(x, x, fmaf(y, y, z * z));
}
// central ? direct2 : distance2, bitwise: fmaf(-0, L, d) == d for every d (incl. -0)
__device__ __forceinline__ float pruneImage2(const PruneBox& bx, const float4& a, const float4& b, bool central)
{
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    const float sx = central ? 0.0f : rintf(dx * bx.inv.x);
    const float sy = central ? 0.0f : rintf(dy * bx.inv.y);
    const float sz = central ? 0.0f : rintf(dz * bx.inv.z);
    const float x  = fmaf(-sx, bx.length.x, dx);
    const float y  = fmaf(-sy, bx.length.y, dy);
    const float z  = fmaf(-sz, bx.length.z, dz);
    return fmaf(x, x, fmaf(y, y, z * z));
}

// One block = G stripe groups (8 atoms each; two warps = the group's two Ci=4 outer rows). A launch covers stripe
// groups groupBegin + groupStride * j, j < groupCount (rolling parts: groupBegin = part, groupStride = parts).
// Pipe 2: outer entries two batches and x[j] one batch ahead; Pipe 1: entries one batch ahead, x[j] in-batch
// (fewer live registers). Probe = 1 (benchmarks only): no list output, the compaction result feeds a checksum.
template<int Cap, int G, int Pipe = 2, int Probe = 0>
__global__ void __launch_bounds__(64 * G, 16 / G) fastPruneV10Kernel(const float4* __restrict__ x, const double* __restrict__ box,
                                                                     CgListConfig cfg, const CgPairList* __restrict__ outer,
                                                                     CgListTarget inner, int* failure, unsigned* probeSink,
                                                                     int groupBegin, int groupStride, int groupCount)
{
    static_assert(Cap % 16 == 0 && Cap >= 32, "capacity: multiple of 16");
    constexpr int SL = Cap + 4; // staging row stride (words); SL % 8 == 4: conflict-free transposed reads
    static_assert(SL % 8 == 4, "staging stride");
    __shared__ unsigned s_out[Probe ? 1 : G * 8 * SL];
    __shared__ int      s_used[G][8];
    __shared__ PruneBox s_bx;
    const int           warp  = threadIdx.x >> 5;
    const int           lane  = threadIdx.x & 31;
    const int           g     = warp >> 1; // stripe group within the block
    const int           half  = warp & 1;  // outer row within the stripe group
    const int           n     = cfg.nAtoms;
    const int           j     = blockIdx.x * G + g;
    const bool          active = j < groupCount;
    const int           group = groupBegin + groupStride * j;
    const int           row   = 2 * group + half;
    const int           i0    = 4 * row;
    // staging word index of this row's atom 0 (atom a adds a * SL); pinned in a register (no per-store remat)
    int                 rb    = Probe ? 0 : (8 * g + 4 * half) * SL;
    asm volatile("" : "+r"(rb));
    int                 u0 = 0, u1 = 0, u2 = 0, u3 = 0; // retained per atom (may exceed Cap: overflow)
    unsigned            chk = 0;
    if (threadIdx.x == 0)
    {
        s_bx = pruneBox(box);
    }
    __syncthreads();
    if (active && i0 < n)
    {
        const float    limit = cfg.inner * cfg.inner;
        unsigned       below = (1U << lane) - 1U;
        asm volatile("" : "+r"(below));
        const std::uint32_t* __restrict__ ent = outer->entries;
        const float4   ix0 = x[min(i0, n - 1)], ix1 = x[min(i0 + 1, n - 1)], ix2 = x[min(i0 + 2, n - 1)],
                     ix3 = x[min(i0 + 3, n - 1)];
        const unsigned t0 = __float_as_uint(ix0.w), t1 = __float_as_uint(ix1.w), t2 = __float_as_uint(ix2.w),
                       t3 = __float_as_uint(ix3.w);
        unsigned       tc0 = (t0 & 15U) << 21, tc1 = (t1 & 15U) << 21, tc2 = (t2 & 15U) << 21, tc3 = (t3 & 15U) << 21;
        asm volatile("" : "+r"(tc0), "+r"(tc1), "+r"(tc2), "+r"(tc3));
        const unsigned tiOr  = t0 | t1 | t2 | t3;
        const int      begin = outer->rowStart[row];
        const int      stop  = pairEnd(*outer, row);
        unsigned       eA    = begin + lane < stop ? __ldg(ent + begin + lane) : c_padEntry;
        unsigned       eB    = Pipe == 2 && begin + 32 + lane < stop ? __ldg(ent + begin + 32 + lane) : c_padEntry;
        float4         xA    = Pipe == 2 ? __ldg(x + pairJ(eA)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int p = begin; p < stop; p += 32)
        {
            const int      pc      = p + (Pipe == 2 ? 64 : 32) + lane;
            const unsigned eC      = pc < stop ? __ldg(ent + pc) : c_padEntry;
            const float4   xB      = Pipe == 2 ? __ldg(x + pairJ(eB)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const unsigned entry   = eA;
            const float4   xj      = Pipe == 2 ? xA : __ldg(x + pairJ(eA));
            const bool     central = pairCentral(entry);
            float          d0, d1, d2, d3;
            if (__ballot_sync(c_fullMask, central) == c_fullMask)
            {
                d0 = pruneDirect2(ix0, xj);
                d1 = pruneDirect2(ix1, xj);
                d2 = pruneDirect2(ix2, xj);
                d3 = pruneDirect2(ix3, xj);
            }
            else
            {
                const PruneBox bx = s_bx;
                d0 = pruneImage2(bx, ix0, xj, central);
                d1 = pruneImage2(bx, ix1, xj, central);
                d2 = pruneImage2(bx, ix2, xj, central);
                d3 = pruneImage2(bx, ix3, xj, central);
            }
            const unsigned tj   = __float_as_uint(xj.w);
            const unsigned code = unsigned(pairJ(entry)) | ((tj & 15U) << 17) | (central ? 0U : 0x80000000U);
            // mask bit a selects limit or -1 (d >= 0 is never < -1): one compare per atom
            const bool     r0   = d0 < ((entry & 1U) ? limit : -1.0f);
            const bool     r1   = d1 < ((entry & 2U) ? limit : -1.0f);
            const bool     r2   = d2 < ((entry & 4U) ? limit : -1.0f);
            const bool     r3   = d3 < ((entry & 8U) ? limit : -1.0f);
            const unsigned v0   = __ballot_sync(c_fullMask, r0);
            const unsigned v1   = __ballot_sync(c_fullMask, r1);
            const unsigned v2   = __ballot_sync(c_fullMask, r2);
            const unsigned v3   = __ballot_sync(c_fullMask, r3);
            const int      k0   = u0 + __popc(v0 & below);
            const int      k1   = u1 + __popc(v1 & below);
            const int      k2   = u2 + __popc(v2 & below);
            const int      k3   = u3 + __popc(v3 & below);
            if constexpr (Probe != 0)
            {
                chk += (r0 ? code + k0 : 0U) ^ (r1 ? code + k1 : 0U) ^ (r2 ? code + k2 : 0U) ^ (r3 ? code + k3 : 0U);
            }
            else
            {
                // stored = retained and k < Cap (as splitInner); the whole row is staged in shared memory
                if (r0 && k0 < Cap) s_out[rb + k0] = code | tc0;
                if (r1 && k1 < Cap) s_out[rb + SL + k1] = code | tc1;
                if (r2 && k2 < Cap) s_out[rb + 2 * SL + k2] = code | tc2;
                if (r3 && k3 < Cap) s_out[rb + 3 * SL + k3] = code | tc3;
            }
            if ((tj | tiOr) >= 16U) // splitInner's DeltaOverflow test on stored entries; never taken for B
            {
                const bool bad = (r0 && k0 < Cap && (t0 | tj) >= 16U) || (r1 && k1 < Cap && (t1 | tj) >= 16U)
                                 || (r2 && k2 < Cap && (t2 | tj) >= 16U) || (r3 && k3 < Cap && (t3 | tj) >= 16U);
                if (bad)
                {
                    atomicOr(failure, DeltaOverflow);
                }
            }
            u0 += __popc(v0);
            u1 += __popc(v1);
            u2 += __popc(v2);
            u3 += __popc(v3);
            if constexpr (Pipe == 2)
            {
                eA = eB;
                xA = xB;
                eB = eC;
            }
            else
            {
                eA = eC;
            }
        }
    }
    if constexpr (Probe != 0)
    {
        chk += unsigned(u0 + u1 + u2 + u3);
        if (chk == 0x9e3779b9U)
        {
            probeSink[0] = chk;
        }
        return;
    }
    if (lane == 0)
    {
        s_used[g][4 * half + 0] = u0;
        s_used[g][4 * half + 1] = u1;
        s_used[g][4 * half + 2] = u2;
        s_used[g][4 * half + 3] = u3;
    }
    __syncthreads();
    // Coalesced write-out of each stripe group block [0, ceil(max stored / 4) * 32) and per-atom metadata
    const int gi0 = 8 * group;
    if (active && gi0 < n)
    {
        int maxStored = 0;
#pragma unroll
        for (int a = 0; a < 8; a++)
        {
            maxStored = max(maxStored, min(s_used[g][a], Cap));
        }
        const int       nWords = ((maxStored + 3) >> 2) * 32;
        unsigned*       dst    = inner.entries + static_cast<size_t>(group) * (8 * Cap);
        const unsigned* src    = s_out + g * 8 * SL;
        for (int q = threadIdx.x & 63; q < nWords; q += 64)
        {
            dst[q] = src[((q >> 2) & 7) * SL + (q >> 5) * 4 + (q & 3)];
        }
        const int t64 = threadIdx.x & 63;
        if (t64 < 8)
        {
            const int i = gi0 + t64;
            if (i < n)
            {
                const int used = s_used[g][t64];
                int*      st   = inner.rowEnd; // list_impl::Target::start, 2n+1 ints
                if (used > Cap)
                {
                    atomicOr(failure, RowOverflow);
                }
                st[i]         = i * Cap;
                st[n + 1 + i] = i * Cap + min(used, Cap);
            }
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        int* st     = inner.rowEnd;
        st[n]       = n * Cap;
        *inner.list = CgPairList{ st, inner.entries, n, n * Cap, 1, cfg.inner, st + n + 1, Cap };
    }
}

// Prunes the stripe groups g (atoms 8g..8g+7) with g % parts == part; parts = 1 is the whole list.
// Every launch also writes start[n] and the descriptor (identical values for every part).
template<int Cap, int G, int Pipe = 2, int Probe = 0>
inline void launchFastPruneT(const float4* x, const double* box, CgListConfig cfg, const CgPairList* outer,
                             CgListTarget inner, int* failure, cudaStream_t stream, int part = 0, int parts = 1,
                             unsigned* probeSink = nullptr)
{
    const int nGroups8 = (cfg.nAtoms + 7) / 8;
    const int count    = (nGroups8 - part + parts - 1) / parts; // groups part, part + parts, ... < nGroups8
    const int blocks   = std::max(1, (count + G - 1) / G);
    fastPruneV10Kernel<Cap, G, Pipe, Probe>
            <<<blocks, 64 * G, 0, stream>>>(x, box, cfg, outer, inner, failure, probeSink, part, parts, count);
}
} // namespace opus_prune

//! Rolling part of the B prune: stripe groups g = i / 8 with g % parts == part (0 <= part < parts), same output
//! as splitInner<4> for those atoms (entries, start[i], end[i]); also writes start[n] and *inner.list.
//! Needs Ci 4, full, AtomExact and 32768 <= nAtoms <= kMaxListAtoms (stripe layout, V10 j); cap 128, 144 or 192.
//! Throws otherwise.
inline void launchRollingPrune(const float4* x, const double* box, CgListConfig cfg, const CgPairList* outer,
                               CgListTarget inner, int cap, int* failure, int part, int parts, cudaStream_t stream)
{
    if (cfg.Ci != 4 || !cfg.fullList || cfg.maskMode != CgMaskMode::AtomExact || cfg.nAtoms < 32768
        || cfg.nAtoms > kMaxListAtoms)
    {
        throw std::invalid_argument(
                "gmx5x::launchRollingPrune: needs Ci 4, full list, AtomExact, 32768 <= n <= 2^17 (V10 stripe layout)");
    }
    if (parts < 1 || part < 0 || part >= parts || parts > (cfg.nAtoms + 7) / 8)
    {
        throw std::invalid_argument("gmx5x::launchRollingPrune: need 0 <= part < parts");
    }
    switch (cap)
    {
        case 192: opus_prune::launchFastPruneT<192, 1>(x, box, cfg, outer, inner, failure, stream, part, parts); break;
        case 144: opus_prune::launchFastPruneT<144, 1>(x, box, cfg, outer, inner, failure, stream, part, parts); break;
        case 128: opus_prune::launchFastPruneT<128, 1>(x, box, cfg, outer, inner, failure, stream, part, parts); break;
        default: throw std::invalid_argument("gmx5x::launchRollingPrune: cap must be 128, 144 or 192");
    }
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess)
    {
        throw std::runtime_error(std::string("gmx5x::launchRollingPrune: ") + cudaGetErrorString(e));
    }
}

//! Drop-in for splitInner<4> on stripe-layout lists (see the file comment): the whole list in one launch.
inline void launchFastPrune(const float4* x, const double* box, CgListConfig cfg, const CgPairList* outer,
                            CgListTarget inner, int cap, int* failure, cudaStream_t stream)
{
    launchRollingPrune(x, box, cfg, outer, inner, cap, failure, 0, 1, stream);
}
} // namespace gmx5x
#endif // __CUDACC__ && GMX5X_LIST_V10
#endif // GMX5X_OPUS_FAST_PRUNE_CUH
