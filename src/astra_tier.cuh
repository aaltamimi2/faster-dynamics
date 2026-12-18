// Experimental two nested, simultaneously valid Verlet rows. Based on
// Opus shortPruneKernel 5417ade186499418. On each refresh, stable-partition
// neighbors by distance into a conservative first-half prefix and a tail.
// Use the complete set in the second half of the same pruning interval.
#pragma once
#include "opus_short_prune.cuh"
namespace gmx5x::astra_tier
{
using namespace opus_short;
template<int Cap, int Hoist = 1>
__global__ void __launch_bounds__(64, 16) tierPrune(const float4* __restrict__ x, const double* __restrict__ box,
                                                           CgListConfig cfg, const CgPairList* __restrict__ outer,
                                                           CgListTarget inner, int* failure, int padEff, int fastPad,
                                                           unsigned waterType, unsigned char* __restrict__ pureWater,
                                                           int groupBegin, int groupStride, int groupCount, float narrow, int* narrowEnd)
{
    static_assert(Cap % 16 == 0 && Cap >= 32, "capacity: multiple of 16");
    constexpr int SL = Cap*2 + 8; // staging row stride (shorts); SL % 16 == 8: conflict-free 8-byte transposed reads
    static_assert(SL % 16 == 8, "staging stride");
    __shared__ __align__(16) short s_out[8 * SL];
    __shared__ int s_used[8],s_narrow[8];
    __shared__ int                 s_impure[2];
    __shared__ ShortBox            s_bx;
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

    int nw[4]={}, nw2[4]={};
    bool impure = false; // this lane saw a non-water valid i or retained j
    if (threadIdx.x == 0)
    {
        s_bx = shortBox(box);
    }
    __syncthreads();

    if (active && i0 < n)
    {
        const float limit = cfg.inner * cfg.inner;
        unsigned    below = (1U << lane) - 1U;

        const int                         nh  = n >> 1;
        const std::uint32_t* __restrict__ ent = outer->entries;
        // atoms past n (partial final row) get NaN coordinates: never retained, never stored
        const float  qnan = __int_as_float(0x7fffffff);
        const float4 xnan = make_float4(qnan, qnan, qnan, 0.0f);
        const float4 ix0  = x[i0];
        const float4 ix1 = i0 + 1 < n ? x[i0 + 1] : xnan, ix2 = i0 + 2 < n ? x[i0 + 2] : xnan,
                     ix3 = i0 + 3 < n ? x[i0 + 3] : xnan;
        impure = __float_as_uint(ix0.w) != waterType || (i0 + 1 < n && __float_as_uint(ix1.w) != waterType)
                 || (i0 + 2 < n && __float_as_uint(ix2.w) != waterType)
                 || (i0 + 3 < n && __float_as_uint(ix3.w) != waterType);
        bool hoistOK = false;
        if constexpr (Hoist != 0)
        {
            const ShortBox bx = s_bx;
            // fmaxf drops NaN (atoms past n)
            const float sx = fmaxf(fmaxf(fabsf(ix1.x - ix0.x), fabsf(ix2.x - ix0.x)), fabsf(ix3.x - ix0.x));
            const float sy = fmaxf(fmaxf(fabsf(ix1.y - ix0.y), fabsf(ix2.y - ix0.y)), fabsf(ix3.y - ix0.y));
            const float sz = fmaxf(fmaxf(fabsf(ix1.z - ix0.z), fabsf(ix2.z - ix0.z)), fabsf(ix3.z - ix0.z));
            hoistOK        = sx < 0.5f * bx.length.x - cfg.inner - 0.01f && sy < 0.5f * bx.length.y - cfg.inner - 0.01f
                      && sz < 0.5f * bx.length.z - cfg.inner - 0.01f;
        }
        const int begin = outer->rowStart[row];
        const int stop  = pairEnd(*outer, row);
        unsigned  eA    = begin + lane < stop ? __ldg(ent + begin + lane) : c_padEntry;
        unsigned  eB    = begin + 32 + lane < stop ? __ldg(ent + begin + 32 + lane) : c_padEntry;
        float4    xA    = __ldg(x + pairJ(eA));
        for (int p = begin; p < stop; p += 32)
        {
            const int      pc      = p + 64 + lane;
            const unsigned eC      = pc < stop ? __ldg(ent + pc) : c_padEntry;
            const float4   xB      = __ldg(x + pairJ(eB));
            const unsigned entry   = eA;
            const float4   xj      = xA;
            const bool     central = int(entry) < 0; // bit 31
            float          d0, d1, d2, d3;
            if (__all_sync(c_fullMask, central))
            {
                d0 = shortDirect2(ix0, xj);
                d1 = shortDirect2(ix1, xj);
                d2 = shortDirect2(ix2, xj);
                d3 = shortDirect2(ix3, xj);
            }
            else if (Hoist != 0 && hoistOK)
            {
                const ShortBox bx = s_bx;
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
                const ShortBox bx = s_bx;
                d0                = shortImage2(bx, ix0, xj, central);
                d1                = shortImage2(bx, ix1, xj, central);
                d2                = shortImage2(bx, ix2, xj, central);
                d3                = shortImage2(bx, ix3, xj, central);
            }

            const float dist[4]={d0,d1,d2,d3};
            const int j=pairJ(entry);
            const int raw=j-i0;
            const bool fast=unsigned(raw+fastPad-3)<=unsigned(2*fastPad-3) && unsigned(raw)>3U;
            const bool allFast=__all_sync(c_fullMask,fast || (entry&15)==0);
            #pragma unroll
            for(int a=0;a<4;++a)
            {
                const bool keep=bool(entry&(1U<<a)) && dist[a]<limit;
                const bool early=dist[a]<narrow;
                const unsigned v1=__ballot_sync(c_fullMask,keep&&early);
                const unsigned v2=__ballot_sync(c_fullMask,keep&&!early);
                const int pos=(early?nw[a]:nw2[a])+__popc((early?v1:v2)&below);
                if(keep && pos<Cap)
                {
                    const short d=allFast?short(raw-a):exactShort(j,i0+a,n,nh,padEff,failure);
                    s_out[rb+a*SL+pos+(early?0:Cap)]=d;
                }
                impure |= keep && __float_as_uint(xj.w)!=waterType;
                nw[a]+=__popc(v1);
                nw2[a]+=__popc(v2);
            }
            eA = eB;
            xA = xB;
            eB = eC;
        }
    }
    const bool rowImpure = __any_sync(c_fullMask, impure);
    if (lane == 0)
    {

        #pragma unroll
        for(int a=0;a<4;++a)
        {
            s_used[4*half+a]=nw[a]+nw2[a];
            s_narrow[4*half+a]=nw[a];
        }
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

        short* dst=reinterpret_cast<short*>(inner.entries)+group*8*Cap;
        const int a=(threadIdx.x&31)>>2;
        const int first=4*half+(lane&3), count0=s_narrow[a], total=min(Cap,s_used[a]);
        for(int k=first;k<maxStored;k+=8)
        {
            if(k<total)
                dst[(k>>2)*32+lane]=s_out[a*SL+k+(k<count0?0:Cap-count0)];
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
                narrowEnd[i]  = i * Cap + min(s_narrow[t],Cap);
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

}
