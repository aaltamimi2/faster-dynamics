// [OPUS] NS-step (initial) short prune for System B (Astra request 2026-12-17 15:49): the same T4 V1 int16 list,
// start/end metadata, descriptor, fail-closed rule and pureWater as gmx5x::launchShortPrune (opus_short_prune.cuh v2
// 5417ade1), but the retention bits come precomputed from the outer search: no x[j] load, no distance test, no PBC.
//
// Outer entry (4x1 V10 u32, as written by the outer search):
//   bits 0-3   outer mask, bit a = row atom a (bits 4-7 zero for Ci 4)
//   bits 8-24  j (17 bits, pairJ)
//   bits 25-28 inner mask, bit 25+a = row atom a retained at the inner radius (ANDed with outer bit a here)
//   bit  29    jWater: type(j) == waterType
//   bit  30    ignored
//   bit  31    central flag (ignored here; used by the regular prunes)
// launchShortPrune, launchFastPrune and splitInner read j through pairJ (17-bit mask) and the mask through bits 0-7,
// so the extra bits do not change their results.
// With inner bits equal to launchShortPrune's retention test at the same coordinates, the output is identical to
// launchShortPrune's. x is read only for the four row atoms' .w (i side of pureWater).
//
//   gmx5x::launchInitialShortPrune(x, cfg, outer, CgListTarget{list, entries, start}, cap, failure, pad, waterType,
//                                  pureWater, stream)
// Requirements (throws otherwise): Ci 4, full list, AtomExact, cap 144 or 192, 4 <= pad, n >= 2 * pad, n >= 64.
#ifndef GMX5X_OPUS_INITIAL_PRUNE_CUH
#define GMX5X_OPUS_INITIAL_PRUNE_CUH

#include "opus_short_prune.cuh"

#if defined(__CUDACC__) && defined(GMX5X_LIST_V10)

namespace gmx5x
{
namespace opus_initial
{
using opus_short::c_fullMask;
using opus_short::exactShort;

constexpr unsigned c_innerShift = 25;       // inner mask bits 25..28
constexpr unsigned c_jWaterBit  = 1U << 29; // type(j) == waterType

// One block = one stripe group (8 atoms; two warps = the group's two Ci=4 outer rows), as shortPruneKernel.
template<int Cap, int MinBlocks = 16>
__global__ void __launch_bounds__(64, MinBlocks) initialShortPruneKernel(const float4* __restrict__ x, CgListConfig cfg,
                                                                  const CgPairList* __restrict__ outer,
                                                                  CgListTarget inner, int* failure, int padEff,
                                                                  int fastPad, unsigned waterType,
                                                                  unsigned char* __restrict__ pureWater,
                                                                  int groupBegin, int groupStride, int groupCount)
{
    static_assert(Cap % 16 == 0 && Cap >= 32, "capacity: multiple of 16");
    constexpr int SL = Cap + 8; // staging row stride (shorts); SL % 16 == 8: conflict-free 8-byte transposed reads
    static_assert(SL % 16 == 8, "staging stride");
    __shared__ __align__(16) short s_out[8 * SL];
    __shared__ int                 s_used[8];
    __shared__ int                 s_impure[2];
    const int                      half   = threadIdx.x >> 5; // outer row within the stripe group
    const int                      lane   = threadIdx.x & 31;
    const int                      n      = cfg.nAtoms;
    const int                      b      = blockIdx.x;
    const bool                     active = b < groupCount;
    const int                      group  = groupBegin + groupStride * b;
    const int                      row    = 2 * group + half;
    const int                      i0     = 4 * row;
    const int                      rb     = 4 * half * SL; // staging index of this row's atom 0 (atom a adds a * SL)
    // byte offsets into s_out: atom a slot k at 2 * (rb + a * SL + k); w_a = 2 * (rb + retained count of atom a)
    int         w0 = 2 * rb, w1 = 2 * rb, w2 = 2 * rb, w3 = 2 * rb;
    bool        impure = false; // this lane saw a non-water valid i or retained j
    char* const sb     = reinterpret_cast<char*>(s_out);
    if (active && i0 < n)
    {
        unsigned below = (1U << lane) - 1U;
        int      lim2  = 2 * (rb + Cap); // stored iff byte offset < lim2 (k < Cap)
        asm volatile("" : "+r"(below), "+r"(lim2));
        const int                         nh  = n >> 1;
        const std::uint32_t* __restrict__ ent = outer->entries;
        // valid row atoms (partial final row): only their bits count
        const unsigned rowMask = i0 + 4 <= n ? 0xfU : ((1U << (n - i0)) - 1U);
        impure = __float_as_uint(x[i0].w) != waterType || (i0 + 1 < n && __float_as_uint(x[i0 + 1].w) != waterType)
                 || (i0 + 2 < n && __float_as_uint(x[i0 + 2].w) != waterType)
                 || (i0 + 3 < n && __float_as_uint(x[i0 + 3].w) != waterType);
        const int begin = outer->rowStart[row];
        const int stop  = pairEnd(*outer, row);
        // padding lanes: entry 0 = no bits, never retained
        unsigned eA = begin + lane < stop ? __ldg(ent + begin + lane) : 0U;
        unsigned eB = begin + 32 + lane < stop ? __ldg(ent + begin + 32 + lane) : 0U;
        for (int p = begin; p < stop; p += 32)
        {
            const int      pc    = p + 64 + lane;
            const unsigned eC    = pc < stop ? __ldg(ent + pc) : 0U;
            const unsigned entry = eA;
            const unsigned keep  = (entry >> c_innerShift) & entry & rowMask; // inner bit && outer bit && valid
            const bool     r0    = (keep & 1U) != 0U;
            const bool     r1    = (keep & 2U) != 0U;
            const bool     r2    = (keep & 4U) != 0U;
            const bool     r3    = (keep & 8U) != 0U;
            const unsigned v0    = __ballot_sync(c_fullMask, r0);
            const unsigned v1    = __ballot_sync(c_fullMask, r1);
            const unsigned v2    = __ballot_sync(c_fullMask, r2);
            const unsigned v3    = __ballot_sync(c_fullMask, r3);
            const int      k0    = w0 + 2 * __popc(v0 & below);
            const int      k1    = w1 + 2 * __popc(v1 & below);
            const int      k2    = w2 + 2 * __popc(v2 & below);
            const int      k3    = w3 + 2 * __popc(v3 & below);
            const int      raw   = int(pairJ(entry)) - i0;
            const bool     any   = keep != 0U;
            // raw - a is atom a's circular delta and valid for every a (no wrap needed)
            const bool fast = unsigned(raw + fastPad - 3) <= unsigned(2 * fastPad - 3) && unsigned(raw) > 3U;
            if (__any_sync(c_fullMask, any && !fast))
            {
                // exact per atom, fail closed (never taken for B with pad 16384)
                const int j = raw + i0;
                if (r0 && k0 < lim2) *reinterpret_cast<short*>(sb + k0) = exactShort(j, i0, n, nh, padEff, failure);
                if (r1 && k1 < lim2)
                    *reinterpret_cast<short*>(sb + k1 + 2 * SL) = exactShort(j, i0 + 1, n, nh, padEff, failure);
                if (r2 && k2 < lim2)
                    *reinterpret_cast<short*>(sb + k2 + 4 * SL) = exactShort(j, i0 + 2, n, nh, padEff, failure);
                if (r3 && k3 < lim2)
                    *reinterpret_cast<short*>(sb + k3 + 6 * SL) = exactShort(j, i0 + 3, n, nh, padEff, failure);
            }
            else
            {
                if (r0 && k0 < lim2) *reinterpret_cast<short*>(sb + k0) = static_cast<short>(raw);
                if (r1 && k1 < lim2) *reinterpret_cast<short*>(sb + k1 + 2 * SL) = static_cast<short>(raw - 1);
                if (r2 && k2 < lim2) *reinterpret_cast<short*>(sb + k2 + 4 * SL) = static_cast<short>(raw - 2);
                if (r3 && k3 < lim2) *reinterpret_cast<short*>(sb + k3 + 6 * SL) = static_cast<short>(raw - 3);
            }
            impure = impure || (any && (entry & c_jWaterBit) == 0U);
            w0 += 2 * __popc(v0);
            w1 += 2 * __popc(v1);
            w2 += 2 * __popc(v2);
            w3 += 2 * __popc(v3);
            eA = eB;
            eB = eC;
        }
    }
    const bool rowImpure = __any_sync(c_fullMask, impure);
    if (lane == 0)
    {
        s_used[4 * half + 0] = (w0 >> 1) - rb;
        s_used[4 * half + 1] = (w1 >> 1) - rb;
        s_used[4 * half + 2] = (w2 >> 1) - rb;
        s_used[4 * half + 3] = (w3 >> 1) - rb;
        s_impure[half]       = rowImpure ? 1 : 0;
    }
    __syncthreads();
    // Coalesced write-out of the stripe group block [0, ceil(max stored / 4) * 32) shorts, metadata, pureWater
    const int gi0 = 8 * group;
    if (active && gi0 < n)
    {
        int maxStored = 0;
#pragma unroll
        for (int a = 0; a < 8; a++)
        {
            maxStored = max(maxStored, min(s_used[a], Cap));
        }
        // 8-byte units: dst shorts 4u..4u+3 = atom (u & 7), k = 4 (u >> 3) .. +3 = 4 consecutive staged shorts
        const int nQuads = ((maxStored + 3) >> 2) * 8;
        uint2*    dst = reinterpret_cast<uint2*>(reinterpret_cast<short*>(inner.entries) + static_cast<size_t>(group) * (8 * Cap));
        for (int u = threadIdx.x; u < nQuads; u += 64)
        {
            dst[u] = *reinterpret_cast<const uint2*>(s_out + (u & 7) * SL + (u >> 3) * 4);
        }
        const int t = threadIdx.x;
        if (t < 8)
        {
            const int i = gi0 + t;
            if (i < n)
            {
                const int used = s_used[t];
                int*      st   = inner.rowEnd; // list_impl::Target::start, 2n+1 ints
                if (used > Cap)
                {
                    atomicOr(failure, RowOverflow);
                }
                st[i]         = i * Cap;
                st[n + 1 + i] = i * Cap + min(used, Cap);
            }
        }
        else if (t == 8)
        {
            pureWater[group] = (s_impure[0] | s_impure[1]) ? 0 : 1;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        int* st     = inner.rowEnd;
        st[n]       = n * Cap;
        *inner.list = CgPairList{ st, inner.entries, n, n * Cap, 1, cfg.inner, st + n + 1, Cap };
    }
}

template<int Cap, int MinBlocks = 16>
inline void launchInitialShortPruneT(const float4* x, CgListConfig cfg, const CgPairList* outer, CgListTarget inner,
                                     int* failure, int pad, int waterType, unsigned char* pureWater, cudaStream_t stream)
{
    const int n        = cfg.nAtoms;
    const int padEff   = std::min(pad, 32767);
    const int fastPad  = std::min(padEff, n / 2 - 4);
    const int nGroups8 = (n + 7) / 8;
    initialShortPruneKernel<Cap, MinBlocks><<<std::max(1, nGroups8), 64, 0, stream>>>(
            x, cfg, outer, inner, failure, padEff, fastPad, unsigned(waterType), pureWater, 0, 1, nGroups8);
}
} // namespace opus_initial

//! First prune of an NS lifetime from the search's precomputed inner and jWater bits (see the file comment).
inline void launchInitialShortPrune(const float4* x, CgListConfig cfg, const CgPairList* outer, CgListTarget target,
                                    int cap, int* failure, int pad, int waterType, unsigned char* pureWater,
                                    cudaStream_t stream)
{
    if (cfg.Ci != 4 || !cfg.fullList || cfg.maskMode != CgMaskMode::AtomExact || cfg.nAtoms < 64)
    {
        throw std::invalid_argument("gmx5x::launchInitialShortPrune: needs Ci 4, full list, AtomExact, n >= 64");
    }
    if (pad < 4 || cfg.nAtoms < 2 * pad || waterType < 0 || pureWater == nullptr)
    {
        throw std::invalid_argument(
                "gmx5x::launchInitialShortPrune: needs 4 <= pad, n >= 2 * pad, waterType >= 0, pureWater");
    }
    switch (cap)
    {
        case 192:
            opus_initial::launchInitialShortPruneT<192>(x, cfg, outer, target, failure, pad, waterType, pureWater, stream);
            break;
        case 144:
            opus_initial::launchInitialShortPruneT<144>(x, cfg, outer, target, failure, pad, waterType, pureWater, stream);
            break;
        default: throw std::invalid_argument("gmx5x::launchInitialShortPrune: cap must be 144 or 192");
    }
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess)
    {
        throw std::runtime_error(std::string("gmx5x::launchInitialShortPrune: ") + cudaGetErrorString(e));
    }
}
} // namespace gmx5x
#endif // __CUDACC__ && GMX5X_LIST_V10
#endif // GMX5X_OPUS_INITIAL_PRUNE_CUH
