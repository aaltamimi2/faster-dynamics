// [OPUS] Short prune v3 (LAB, unvalidated): the v2 algorithm of opus_short_prune.cuh (5417ade1) with a leaner hot
// loop. Output (T4 V1 int16 list, start/end, descriptor, failure bits, pureWater) is meant to be bit-identical to v2.
// Changes against v2:
//  - row-internal entries (j in i0..i0+3) stay on the fast path: raw - a is their exact delta, and a retained self
//    pair (delta 0) stores 0 like exactShort does; its DeltaOverflow bit is raised once per row from selfAcc
//    (bit `raw` of the entry's outer mask, raw in 0..3)
//  - Wrap != 0: the fast path wraps raw = j - i0 circularly once per lane, so periodic-boundary pairs whose raw index
//    difference is near +-n no longer send their batch to the exact path
//  - warp-uniform row bounds and hoist decision (shfl / vote), so the ballots need no divergence checks
//  - fast test is one add and one unsigned compare; the mask test is written as a bit test
#ifndef GMX5X_OPUS_SHORT_V3_LAB_CUH
#define GMX5X_OPUS_SHORT_V3_LAB_CUH

#include "opus_short_prune.cuh"

#if defined(__CUDACC__) && defined(GMX5X_LIST_V10)

namespace gmx5x
{
namespace opus_short_v3
{
using opus_short::c_fullMask;
using opus_short::c_padEntry;
using opus_short::exactShort;
using opus_short::ShortBox;
using opus_short::shortBox;
using opus_short::shortDirect2;
using opus_short::shortImage2;

// v >> s with PTX clamping (s >= 32 gives 0)
__device__ __forceinline__ unsigned shrClamp(unsigned v, unsigned s)
{
    unsigned r;
    asm("shr.b32 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(s));
    return r;
}

// opaque AND (keeps the mask test a single LOP3 with a predicate result instead of shift + and + compare)
__device__ __forceinline__ bool bitSet(unsigned v, unsigned bit)
{
    unsigned r;
    asm("and.b32 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(bit));
    return r != 0U;
}

// retained = (entry & bit) != 0 && d < limit; returns the warp ballot of retained. A retained lane stores the low
// 16 bits of val at shared byte address k + OFF, k = w + 2 * popc(ballot & below), if k < lim2.
template<int OFF>
__device__ __forceinline__ unsigned retainStore(float d, float limit, unsigned entry, unsigned bit, unsigned w,
                                                unsigned below, unsigned lim2, unsigned val)
{
    unsigned v;
    asm volatile(
            "{\n\t"
            ".reg .pred q, p, s;\n\t"
            ".reg .b32 t, k;\n\t"
            "and.b32 t, %2, %3;\n\t"
            "setp.ne.b32 q, t, 0;\n\t"
            "setp.lt.and.f32 p, %1, %4, q;\n\t"
            "vote.sync.ballot.b32 %0, p, 0xffffffff;\n\t"
            "and.b32 t, %0, %6;\n\t"
            "popc.b32 t, t;\n\t"
            "mad.lo.u32 k, t, 2, %5;\n\t"
            "setp.lt.and.u32 s, k, %7, p;\n\t"
            "@s st.shared.u16 [k+%9], %8;\n\t"
            "}"
            : "=r"(v)
            : "f"(d), "r"(entry), "r"(bit), "f"(limit), "r"(w), "r"(below), "r"(lim2), "r"(val), "n"(OFF)
            : "memory");
    return v;
}

// warp ballot of a != b
__device__ __forceinline__ unsigned ballotNe(unsigned a, unsigned b)
{
    unsigned v;
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %1, %2;\n\tvote.sync.ballot.b32 %0, p, 0xffffffff;\n\t}"
                 : "=r"(v)
                 : "r"(a), "r"(b));
    return v;
}

// raw += add if unsigned(raw + bias) > span
__device__ __forceinline__ int wrapIf(int raw, int bias, unsigned span, int add)
{
    asm("{\n\t.reg .pred p;\n\t.reg .b32 t;\n\tadd.s32 t, %0, %1;\n\tsetp.gt.u32 p, t, %2;\n\t@p add.s32 %0, %0, %3;\n\t}"
        : "+r"(raw)
        : "r"(bias), "r"(span), "r"(add));
    return raw;
}

// squared distances of the four row atoms to xj (v2's three paths, same arithmetic)
__device__ __forceinline__ void dist4(unsigned entry, const float4& xj, const float4& ix0, const float4& ix1,
                                      const float4& ix2, const float4& ix3, bool hoistOK, const ShortBox& sbx,
                                      float& d0, float& d1, float& d2, float& d3)
{
    const bool central = int(entry) < 0; // bit 31
    if (!__any_sync(c_fullMask, !central))
    {
        d0 = shortDirect2(ix0, xj);
        d1 = shortDirect2(ix1, xj);
        d2 = shortDirect2(ix2, xj);
        d3 = shortDirect2(ix3, xj);
    }
    else if (hoistOK)
    {
        const ShortBox bx = sbx;
        const float    ax = ix0.x - xj.x, ay = ix0.y - xj.y, az = ix0.z - xj.z;
        const float    sx = central ? 0.0f : rintf(ax * bx.inv.x);
        const float    sy = central ? 0.0f : rintf(ay * bx.inv.y);
        const float    sz = central ? 0.0f : rintf(az * bx.inv.z);
        auto           img = [&](float dx, float dy, float dz) {
            const float ex = fmaf(-sx, bx.length.x, dx), ey = fmaf(-sy, bx.length.y, dy),
                        ez = fmaf(-sz, bx.length.z, dz);
            return fmaf(ex, ex, fmaf(ey, ey, ez * ez));
        };
        d0 = img(ax, ay, az);
        d1 = img(ix1.x - xj.x, ix1.y - xj.y, ix1.z - xj.z);
        d2 = img(ix2.x - xj.x, ix2.y - xj.y, ix2.z - xj.z);
        d3 = img(ix3.x - xj.x, ix3.y - xj.y, ix3.z - xj.z);
    }
    else
    {
        const ShortBox bx = sbx;
        d0                = shortImage2(bx, ix0, xj, central);
        d1                = shortImage2(bx, ix1, xj, central);
        d2                = shortImage2(bx, ix2, xj, central);
        d3                = shortImage2(bx, ix3, xj, central);
    }
}

// Unroll 2: two batches per iteration (no float4 register rotation). The main pass stores raw - a for every
// retained pair; a row with any retained pair outside the fast range is redone by an exact pass (v2's exactShort).
// V = 1: T4 V1 (k/4)*32 + (i%8)*4 + k%4 within the 8-atom group; V = 2: T4 V2 (k/8)*64 + (i%8)*8 + k%8
template<int Cap, int Unroll, int Wrap, int V, int MinBlocks = 16>
__global__ void __launch_bounds__(64, MinBlocks)
        shortPruneV3Kernel(const float4* __restrict__ x, const double* __restrict__ box, CgListConfig cfg,
                           const CgPairList* __restrict__ outer, CgListTarget inner, int* failure, int padEff,
                           float limit, int nh, int fastBias, unsigned fastSpan, unsigned waterType,
                           unsigned char* __restrict__ pureWater, int groupCount)
{
    static_assert(Cap % 16 == 0 && Cap >= 32, "capacity: multiple of 16");
    static_assert(Unroll == 1 || Unroll == 2, "unroll 1 or 2");
    static_assert(V == 1 || V == 2, "output layout V1 or V2");
    constexpr int SL = Cap + 8; // staging row stride (shorts); SL % 16 == 8: conflict-free 8-byte transposed reads
    static_assert(SL % 16 == 8, "staging stride");
    __shared__ __align__(16) short s_out[8 * SL];
    __shared__ int                 s_used[8];
    __shared__ int                 s_impure[2];
    __shared__ ShortBox            s_bx;
    const int                      half  = threadIdx.x >> 5; // outer row within the stripe group
    const int                      lane  = threadIdx.x & 31;
    const int                      n     = cfg.nAtoms;
    const int                      group = blockIdx.x;
    const int                      row   = 2 * group + half;
    const int                      i0    = 4 * row;
    const int                      rb    = 4 * half * SL; // staging index of this row's atom 0 (atom a adds a * SL)
    const bool                     rowOK = group < groupCount && i0 < n;
    // byte offsets into s_out: atom a slot k at 2 * (rb + a * SL + k); w_a = 2 * (rb + retained count of atom a)
    int w0 = 2 * rb, w1 = 2 * rb, w2 = 2 * rb, w3 = 2 * rb;
    if (threadIdx.x == 0)
    {
        s_bx = shortBox(box);
    }
    __syncthreads();
    char* const sb = reinterpret_cast<char*>(s_out);
    // warp-uniform row bounds: empty loop for an inactive block or a row past n
    int begin = 0, stop = 0;
    if (rowOK)
    {
        begin = outer->rowStart[row];
        stop  = pairEnd(*outer, row);
    }
    begin = __shfl_sync(c_fullMask, begin, 0);
    stop  = __shfl_sync(c_fullMask, stop, 0);
    // atoms past n (partial final row) get NaN coordinates: never retained, never stored
    const int    ic   = rowOK ? i0 : 0;
    const float  qnan = __int_as_float(0x7fffffff);
    const float4 xnan = make_float4(qnan, qnan, qnan, 0.0f);
    const float4 ix0  = x[ic];
    const float4 ix1 = ic + 1 < n ? x[ic + 1] : xnan, ix2 = ic + 2 < n ? x[ic + 2] : xnan,
                 ix3 = ic + 3 < n ? x[ic + 3] : xnan;
    bool impure = rowOK
                  && (__float_as_uint(ix0.w) != waterType || (i0 + 1 < n && __float_as_uint(ix1.w) != waterType)
                      || (i0 + 2 < n && __float_as_uint(ix2.w) != waterType)
                      || (i0 + 3 < n && __float_as_uint(ix3.w) != waterType));
    bool hoistOK;
    {
        const ShortBox bx = s_bx;
        // fmaxf drops NaN (atoms past n)
        const float sx = fmaxf(fmaxf(fabsf(ix1.x - ix0.x), fabsf(ix2.x - ix0.x)), fabsf(ix3.x - ix0.x));
        const float sy = fmaxf(fmaxf(fabsf(ix1.y - ix0.y), fabsf(ix2.y - ix0.y)), fabsf(ix3.y - ix0.y));
        const float sz = fmaxf(fmaxf(fabsf(ix1.z - ix0.z), fabsf(ix2.z - ix0.z)), fabsf(ix3.z - ix0.z));
        hoistOK = sx < 0.5f * bx.length.x - cfg.inner - 0.01f && sy < 0.5f * bx.length.y - cfg.inner - 0.01f
                  && sz < 0.5f * bx.length.z - cfg.inner - 0.01f;
        hoistOK = __all_sync(c_fullMask, hoistOK); // same value on every lane; uniform for the compiler
    }
    const unsigned below   = (1U << lane) - 1U;
    const int      lim2    = 2 * (rb + Cap); // stored iff byte offset < lim2 (k < Cap)
    const unsigned sbase   = static_cast<unsigned>(__cvta_generic_to_shared(s_out)); // shared window address
    unsigned       selfAcc = 0;              // bit 0: a retained self pair (delta 0) was seen
    unsigned       badMax  = 0;              // max over entries of unsigned(raw + fastBias); > fastSpan: exact pass
    const unsigned padE    = c_padEntry | (unsigned(ic) << 8); // padding lane: j = i0 (raw 0), no mask bits
    unsigned       impAcc  = 0;  // OR over batches of (retained ballots) & (non-water j ballot)
    // circular wrap of raw = j - i0: j outside [i0 - nh, i0 + nh] needs -n (rows with i0 < nh) or +n (others);
    // only one direction is possible per row
    const int      wdir    = i0 < nh ? -n : n;
    const std::uint32_t* __restrict__ ent = outer->entries;

    // fast pass state: shared addresses (sbase + byte offset) for the asm stores
    unsigned       a0 = sbase + 2 * rb, a1 = a0, a2 = a0, a3 = a0;
    unsigned       alim = sbase + unsigned(lim2);
    // loop invariants as opaque registers (the compiler otherwise recomputes them from %tid every batch)
    unsigned belowR = below, padER = padE, i0R = unsigned(i0), wdirR = unsigned(wdir);
    asm volatile("" : "+r"(belowR), "+r"(padER), "+r"(i0R), "+r"(wdirR), "+r"(alim));
    auto fastBatch = [&](const unsigned entry, const float4& xj) {
        float d0, d1, d2, d3;
        dist4(entry, xj, ix0, ix1, ix2, ix3, hoistOK, s_bx, d0, d1, d2, d3);
        int raw = int(pairJ(entry)) - int(i0R);
        if constexpr (Wrap != 0)
        {
            raw = wrapIf(raw, nh, unsigned(2 * nh), int(wdirR));
        }
        const unsigned v0 = retainStore<0>(d0, limit, entry, 1U, a0, belowR, alim, unsigned(raw));
        const unsigned v1 = retainStore<2 * SL>(d1, limit, entry, 2U, a1, belowR, alim, unsigned(raw - 1));
        const unsigned v2 = retainStore<4 * SL>(d2, limit, entry, 4U, a2, belowR, alim, unsigned(raw - 2));
        const unsigned v3 = retainStore<6 * SL>(d3, limit, entry, 8U, a3, belowR, alim, unsigned(raw - 3));
        badMax = max(badMax, unsigned(raw + fastBias)); // every entry, retained or not
        // self pair of atom raw (raw in 0..3) in the outer mask: always retained (distance 0), stored delta 0
        selfAcc |= shrClamp(entry & 0xfU, unsigned(raw)) & 1U;
        impAcc |= (v0 | v1 | v2 | v3) & ballotNe(__float_as_uint(xj.w), waterType);
        a0 += 2 * __popc(v0);
        a1 += 2 * __popc(v1);
        a2 += 2 * __popc(v2);
        a3 += 2 * __popc(v3);
    };

    unsigned eA = begin + lane < stop ? __ldg(ent + begin + lane) : padE;
    unsigned eB = begin + 32 + lane < stop ? __ldg(ent + begin + 32 + lane) : padE;
    float4   xA = __ldg(x + pairJ(eA));
    if constexpr (Unroll == 1)
    {
        for (int p = begin; p < stop; p += 32)
        {
            const int      pc = p + 64 + lane;
            const unsigned eC = pc < stop ? __ldg(ent + pc) : padER;
            const float4   xB = __ldg(x + pairJ(eB));
            fastBatch(eA, xA);
            eA = eB;
            xA = xB;
            eB = eC;
        }
    }
    else
    {
        // top of iteration (batch t): eA = e(t), xA = x(t), eB = e(t + 1)
        for (int p = begin; p < stop; p += 64)
        {
            const int      pc = p + 64 + lane;
            const unsigned eC = pc < stop ? __ldg(ent + pc) : padER; // e(t + 2)
            const float4   xB = __ldg(x + pairJ(eB));                     // x(t + 1)
            fastBatch(eA, xA);
            if (p + 32 >= stop)
            {
                break;
            }
            const int      pd = p + 96 + lane;
            const unsigned eD = pd < stop ? __ldg(ent + pd) : padER; // e(t + 3)
            xA                = __ldg(x + pairJ(eC));                     // x(t + 2)
            fastBatch(eB, xB);
            eA = eC;
            eB = eD;
        }
    }
    w0 = int(a0 - sbase);
    w1 = int(a1 - sbase);
    w2 = int(a2 - sbase);
    w3 = int(a3 - sbase);
    if (__any_sync(c_fullMask, badMax > fastSpan))
    {
        // exact pass over the whole row (never taken for B with pad 16384): v2's exactShort per retained pair
        w0 = w1 = w2 = w3 = 2 * rb;
        for (int p = begin; p < stop; p += 32)
        {
            const unsigned entry = p + lane < stop ? __ldg(ent + p + lane) : padE;
            const float4   xj    = __ldg(x + pairJ(entry));
            float          d0, d1, d2, d3;
            dist4(entry, xj, ix0, ix1, ix2, ix3, hoistOK, s_bx, d0, d1, d2, d3);
            const bool     r0 = (entry & 1U) && d0 < limit;
            const bool     r1 = (entry & 2U) && d1 < limit;
            const bool     r2 = (entry & 4U) && d2 < limit;
            const bool     r3 = (entry & 8U) && d3 < limit;
            const unsigned v0 = __ballot_sync(c_fullMask, r0);
            const unsigned v1 = __ballot_sync(c_fullMask, r1);
            const unsigned v2 = __ballot_sync(c_fullMask, r2);
            const unsigned v3 = __ballot_sync(c_fullMask, r3);
            const int      k0 = w0 + 2 * __popc(v0 & below);
            const int      k1 = w1 + 2 * __popc(v1 & below);
            const int      k2 = w2 + 2 * __popc(v2 & below);
            const int      k3 = w3 + 2 * __popc(v3 & below);
            const int      j  = int(pairJ(entry));
            if (r0 && k0 < lim2) *reinterpret_cast<short*>(sb + k0) = exactShort(j, i0, n, nh, padEff, failure);
            if (r1 && k1 < lim2)
                *reinterpret_cast<short*>(sb + k1 + 2 * SL) = exactShort(j, i0 + 1, n, nh, padEff, failure);
            if (r2 && k2 < lim2)
                *reinterpret_cast<short*>(sb + k2 + 4 * SL) = exactShort(j, i0 + 2, n, nh, padEff, failure);
            if (r3 && k3 < lim2)
                *reinterpret_cast<short*>(sb + k3 + 6 * SL) = exactShort(j, i0 + 3, n, nh, padEff, failure);
            w0 += 2 * __popc(v0);
            w1 += 2 * __popc(v1);
            w2 += 2 * __popc(v2);
            w3 += 2 * __popc(v3);
        }
    }
    const bool rowImpure = __any_sync(c_fullMask, impure) || impAcc != 0U;
    const bool rowSelf   = __any_sync(c_fullMask, selfAcc != 0U);
    if (lane == 0)
    {
        s_used[4 * half + 0] = (w0 >> 1) - rb;
        s_used[4 * half + 1] = (w1 >> 1) - rb;
        s_used[4 * half + 2] = (w2 >> 1) - rb;
        s_used[4 * half + 3] = (w3 >> 1) - rb;
        s_impure[half]       = rowImpure ? 1 : 0;
        if (rowSelf)
        {
            atomicOr(failure, DeltaOverflow);
        }
    }
    __syncthreads();
    // Coalesced write-out of the stripe group block [0, ceil(max stored / 4) * 32) shorts, metadata, pureWater
    const int gi0 = 8 * group;
    if (group < groupCount && gi0 < n)
    {
        int maxStored = 0;
#pragma unroll
        for (int a = 0; a < 8; a++)
        {
            maxStored = max(maxStored, min(s_used[a], Cap));
        }
        short* const gdst = reinterpret_cast<short*>(inner.entries) + static_cast<size_t>(group) * (8 * Cap);
        if constexpr (V == 1)
        {
            // 8-byte units: dst shorts 4u..4u+3 = atom (u & 7), k = 4 (u >> 3) .. +3 = 4 consecutive staged shorts
            const int nQuads = ((maxStored + 3) >> 2) * 8;
            uint2*    dst    = reinterpret_cast<uint2*>(gdst);
            for (int u = threadIdx.x; u < nQuads; u += 64)
            {
                dst[u] = *reinterpret_cast<const uint2*>(s_out + (u & 7) * SL + (u >> 3) * 4);
            }
        }
        else
        {
            // 16-byte units: dst shorts 8u..8u+7 = atom (u & 7), k = 8 (u >> 3) .. +7 (SL * 2 bytes % 16 == 0)
            static_assert((SL * 2) % 16 == 0 && Cap % 8 == 0, "V2 staging alignment");
            const int nOcts = ((maxStored + 7) >> 3) * 8;
            uint4*    dst   = reinterpret_cast<uint4*>(gdst);
            for (int u = threadIdx.x; u < nOcts; u += 64)
            {
                dst[u] = *reinterpret_cast<const uint4*>(s_out + (u & 7) * SL + (u >> 3) * 8);
            }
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

template<int Cap, int Unroll, int Wrap, int V, int MinBlocks = 16>
inline void launchV3(const float4* x, const double* box, CgListConfig cfg, const CgPairList* outer, CgListTarget inner,
                     int* failure, int pad, int waterType, unsigned char* pureWater, cudaStream_t stream)
{
    const int n        = cfg.nAtoms;
    const int padEff   = std::min(pad, 32767);
    const int fastPad  = std::min(padEff, n / 2 - 4);
    const int nGroups8 = (n + 7) / 8;
    shortPruneV3Kernel<Cap, Unroll, Wrap, V, MinBlocks><<<std::max(1, nGroups8), 64, 0, stream>>>(
            x, box, cfg, outer, inner, failure, padEff, cfg.inner * cfg.inner, n >> 1, fastPad - 3,
            unsigned(2 * fastPad - 3), unsigned(waterType), pureWater, nGroups8);
}
} // namespace opus_short_v3
} // namespace gmx5x
#endif // __CUDACC__ && GMX5X_LIST_V10
#endif // GMX5X_OPUS_SHORT_V3_LAB_CUH
