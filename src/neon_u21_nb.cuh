// Ghost-padded circular int16_t delta + M-wrapped 64-bit uint2 (ux:21, uy:21, uz:22)
// 1x1 directed LJ-only (potential-shift) nonbonded force consumer & coordinate packer.
//
// Motivation & math (receipt: results/neon_u21_i16_20261217.md):
//   - Pairs in the pruned inner list satisfy |dx| <= r_in, not the full box length L.
//   - Wrapping coordinates modulo L_d / M_d for an exact positive integer M_d preserves exact
//     3D periodic boundary conditions (M_d * 2^b == 0 mod 2^b) while amplifying resolution by M_d.
//   - chooseU21PeriodAxis(L, rIn, rCut) selects M = max(1, floor(L / max(rIn+rCut+0.50, 2*rIn+0.25))),
//     giving M = 6 on System B (L/6 = 3.343 nm, step 1.59e-6 nm < FP32 ULP 1.91e-6 nm at 20 nm,
//     anti-alias margin 0.977 nm = 18.6 sigma over s=10).
//   - Halves pBase (16 B uint4 -> 8 B uint2; 16 atoms per 128-B L1 line vs 8) and cuts L2 pack
//     store bandwidth by ~50%. Consumes the exact same T=4, V=1 int16_t deltas and pureWater
//     flags as neon_i16_nb.cuh (zero change to opus_short_prune.cuh).
//   - Mixed warps (~13%) and bonded-atom force atomicAdd read a separate ghost-padded
//     uint8_t types[-pad..n+pad-1] buffer populated once per NS step by launchPackU21Ghost.
//
// Optional compile-time macros:
//   - GMX5X_I16_THREADS (default 256 for U21; override to 128..1024, multiple of 32)
//   - GMX5X_I16_SWIZZLE_PITCH (default 0; >1 enables bijective transpose matching astra_swizzle_lab.cu)
//   - GMX5X_LJ_RCP (use single-cycle MUFU rcp.approx.ftz.f32 instead of rsqrtf)
//   - GMX5X_U21_UNMASKED (drop 2 AND masks in unpack; strictly antisymmetric F_ij = -F_ji with
//     ~0.8e-6 nm cross-axis low-bit noise; default masked is strictly curl-free on the lattice)
//
// Valid only when all charges are zero (qAllZero asserted by exporter), nTypes <= 16, and box
// is orthorhombic. Does not modify neon_i16_nb.cuh.
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#ifndef GMX5X_NEON_U21_NB_CUH
#define GMX5X_NEON_U21_NB_CUH

#include "astra_step.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace gmx5x
{

inline int chooseU21PeriodAxis(double boxLen, double rIn, double rCut)
{
    const double minPeriod = std::max(rIn + rCut + 0.50, 2.0 * rIn + 0.25);
    if (!(boxLen > 0.0) || !(minPeriod > 0.0)) return 1;
    return std::max(1, static_cast<int>(std::floor(boxLen / minPeriod)));
}

// Minimum boxLen / M_d required before launchPackU21Ghost flags failure (0.30 nm dynamic margin).
inline float u21MinCellLength(double rIn, double rCut)
{
    return static_cast<float>(std::max(rIn + rCut + 0.30, 2.0 * rIn + 0.15));
}

#if defined(__CUDACC__)

inline int3 chooseU21Period(const double box[3], double rIn, double rCut)
{
    return make_int3(chooseU21PeriodAxis(box[0], rIn, rCut),
                     chooseU21PeriodAxis(box[1], rIn, rCut),
                     chooseU21PeriodAxis(box[2], rIn, rCut));
}

#endif

#if defined(__CUDACC__) && defined(GMX5X_LIST_V10)

namespace u21_nb_detail
{

#ifdef GMX5X_I16_THREADS
constexpr int kForceThreads = GMX5X_I16_THREADS;
#else
constexpr int kForceThreads = 256;
#endif
#ifdef GMX5X_I16_SWIZZLE_PITCH
constexpr int kSwizzlePitch = GMX5X_I16_SWIZZLE_PITCH;
#else
constexpr int kSwizzlePitch = 0;
#endif
static_assert(kForceThreads >= 32 && (kForceThreads % 32) == 0 && kForceThreads <= 1024,
              "GMX5X_I16_THREADS must be a multiple of 32 in [32, 1024]");
constexpr int      kPackThreads = 256;
constexpr unsigned kAll         = 0xffffffffU;

__device__ __forceinline__ float invR2(float rr)
{
#ifdef GMX5X_LJ_RCP
    float r2;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r2) : "f"(rr));
    return r2;
#else
    const float r1 = rsqrtf(rr);
    return r1 * r1;
#endif
}

__device__ __forceinline__ std::uint32_t quantAxis(float v, float h, float l)
{
    // TwoProd residual keeps 22-bit z (e.g. M=6 -> 2.52e7 in [2^24, 2^25)) exact to <= 0.5 ULP.
    // Valid for |v| * M < 2^31 / 2^22 = 512 * box[d] (always satisfied after periodic putInBox).
    const float p = __fmul_rn(v, h);
    const float e = __fmaf_rn(v, h, -p);
    return static_cast<std::uint32_t>(__float2int_rn(p))
           + static_cast<std::uint32_t>(__float2int_rn(__fmaf_rn(v, l, e)));
}

// Per-warp scale helper matching neon_coupling_kernels.cuh WriteFracU21 bit-for-bit.
// Layout: lo = ux | (uy << 21), hi = (uy >> 11) | (uz << 10) with ux:21, uy:21, uz:22 bits.
struct U21PackScale
{
    float hx = 0.0f, lx = 0.0f;
    float hy = 0.0f, ly = 0.0f;
    float hz = 0.0f, lz = 0.0f;

    // Must be called by all 32 lanes of a warp before any early return on thread index.
    __device__ __forceinline__ void loadWarp(const double* __restrict__ box, int3 mult,
                                             float minCell, int* failure, int failBit)
    {
        const int lane = threadIdx.x & 31;
        float     h = 0.0f, l = 0.0f;
        if (lane < 3 && box != nullptr)
        {
            const int   md = (lane == 0) ? mult.x : ((lane == 1) ? mult.y : mult.z);
            const float bf = static_cast<float>(box[lane]);
            if (failure != nullptr && blockIdx.x == 0 && !(bf >= static_cast<float>(md) * minCell))
            {
                atomicOr(failure, failBit);
            }
            if (bf > 0.0f && md > 0)
            {
                const float r     = __frcp_rn(bf);
                const float scale = static_cast<float>(md) * ((lane == 2) ? 0x1p22f : 0x1p21f);
                h                 = __fmul_rn(r, scale);
                l                 = __fmul_rn(__fmul_rn(__fmaf_rn(-r, bf, 1.0f), r), scale);
            }
        }
        hx = __shfl_sync(kAll, h, 0);
        lx = __shfl_sync(kAll, l, 0);
        hy = __shfl_sync(kAll, h, 1);
        ly = __shfl_sync(kAll, l, 1);
        hz = __shfl_sync(kAll, h, 2);
        lz = __shfl_sync(kAll, l, 2);
    }

    __device__ __forceinline__ void
    storeGhost(float4 xi, int slot, int n, int pad, uint2* __restrict__ pBase,
               unsigned char* __restrict__ types) const
    {
        const std::uint32_t ux = quantAxis(xi.x, hx, lx) & 0x1fffffU;
        const std::uint32_t uy = quantAxis(xi.y, hy, ly) & 0x1fffffU;
        const std::uint32_t uz = quantAxis(xi.z, hz, lz) & 0x3fffffU;
        const uint2         u  = make_uint2(ux | (uy << 21U), (uy >> 11U) | (uz << 10U));
        pBase[slot]            = u;
        if (slot < pad) pBase[n + slot] = u;
        if (slot >= n - pad) pBase[slot - n] = u;
        if (types != nullptr)
        {
            const unsigned char t = static_cast<unsigned char>(__float_as_uint(xi.w) & 0xffU);
            types[slot]           = t;
            if (slot < pad) types[n + slot] = t;
            if (slot >= n - pad) types[slot - n] = t;
        }
    }
};

__launch_bounds__(kPackThreads) __global__
        void packU21GhostKernel(const float4* __restrict__ x, const double* __restrict__ box,
                                int n, int pad, int3 mult, float minCell, uint2* __restrict__ p,
                                unsigned char* __restrict__ types, int* failure, int failBit)
{
    U21PackScale ps;
    ps.loadWarp(box, mult, minCell, failure, failBit);
    const int i = blockIdx.x * kPackThreads + threadIdx.x;
    if (i >= n) return;
    ps.storeGhost(__ldg(&x[i]), i, n, pad, p, types);
}

template<bool Vir, bool Ener, bool Trace>
__launch_bounds__(kForceThreads) __global__
        void ljU21Kernel(CgStep s, const uint2* __restrict__ pBase,
                         const unsigned char* __restrict__ types,
                         const unsigned char* __restrict__ pureWater, int3 mult)
{
    static_assert(!Trace || (Vir && !Ener), "Trace1 requires Vir=true and Ener=false");
    constexpr int kLanes = 4;
    constexpr int kGroup = 8;

    int block = static_cast<int>(blockIdx.x);
    if constexpr (kSwizzlePitch > 1)
    {
        constexpr unsigned pitch    = (kSwizzlePitch > 1) ? static_cast<unsigned>(kSwizzlePitch) : 1U;
        const unsigned     physical = static_cast<unsigned>(blockIdx.x);
        const unsigned     y        = physical / pitch;
        const unsigned     x        = physical - y * pitch;
        const unsigned     height   = static_cast<unsigned>(gridDim.x) / pitch;
        block                       = static_cast<int>(
                y + x * height + min(x, static_cast<unsigned>(gridDim.x) - height * pitch));
    }
    const int tid  = block * kForceThreads + static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int i    = tid >> 2;
    const int sub  = lane & 3;
    const int n    = s.nAtoms;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float acc[(Vir || Ener) ? 7 : 1] = {};
    if constexpr (!Vir && !Ener)
    {
        const float u_ = (Vir || Ener) ? acc[0] : 0.0f;
        (void)u_;
    }

    const float bx      = static_cast<float>(s.box[0]);
    const float by      = static_cast<float>(s.box[1]);
    const float bz      = static_cast<float>(s.box[2]);
    const float sx      = bx * (0x1p-32f / static_cast<float>(mult.x));
    const float sy      = by * (0x1p-32f / static_cast<float>(mult.y));
    const float sz      = bz * (0x1p-32f / static_cast<float>(mult.z));
    const bool  isCubic = ((!Vir && !Ener) || Trace) && (sx == sy) && (sy == sz);

    if (i < n)
    {
        const float2* __restrict__ params = s.typedLj;
        const float rc2                   = s.cutoff2;
#ifdef GMX5X_DIRECT_ROWS
        const int cap                    = s.rowCapacity;
        const short* __restrict__ codes0 = reinterpret_cast<const short*>(s.codes);
        const int count                  = s.ends[i] - i * cap;
#else
        const auto& v                    = *s.list;
        const int cap                    = v.capacity;
        const short* __restrict__ codes0 = reinterpret_cast<const short*>(v.entries);
        const int count                  = v.rowEnd[i] - i * cap;
#endif
        const short* __restrict__ it     = codes0 + wid * (kGroup * cap) + lane;
        const uint2* __restrict__ piBase = pBase + i;
        const uint2 pi                   = piBase[0];
        const std::uint32_t pix          = pi.x << 11U;
#ifdef GMX5X_U21_UNMASKED
        const std::uint32_t piy = __funnelshift_l(pi.x, pi.y, 22);
        const std::uint32_t piz = pi.y;
#else
        const std::uint32_t piy = __funnelshift_l(pi.x, pi.y, 22) & 0xfffff800U;
        const std::uint32_t piz = pi.y & 0xfffffc00U;
#endif
        const bool isPure = (pureWater != nullptr) && (s.waterType >= 0) && (s.waterType < 16)
                            && (pureWater[wid] != 0U);

        auto unpack = [&](uint2 pj, float& dx, float& dy, float& dz) {
            const std::uint32_t pjx = pj.x << 11U;
#ifdef GMX5X_U21_UNMASKED
            const std::uint32_t pjy = __funnelshift_l(pj.x, pj.y, 22);
            const std::uint32_t pjz = pj.y;
#else
            const std::uint32_t pjy = __funnelshift_l(pj.x, pj.y, 22) & 0xfffff800U;
            const std::uint32_t pjz = pj.y & 0xfffffc00U;
#endif
            dx = static_cast<float>(static_cast<int>(pix - pjx));
            dy = static_cast<float>(static_cast<int>(piy - pjy));
            dz = static_cast<float>(static_cast<int>(piz - pjz));
        };

        if (isPure && isCubic)
        {
            // Factor isotropic scale sx out of (dx, dy, dz): saves 2 FMUL/pair (13.9M->4.6M FMUL).
            const float  s2  = sx * sx;
            const float2 ww  = params[s.waterType * 17];
            const float  c6  = ww.x * sx;
            const float  c12 = ww.y * sx;
#pragma unroll 2
            for (int k = sub; k < count; k += kLanes, it += 32)
            {
                float ix, iy, iz;
                unpack(piBase[*it], ix, iy, iz);
                const float rr  = fmaf(ix, ix, fmaf(iy, iy, iz * iz)) * s2;
                const float r2  = invR2(rr);
                const float r6  = r2 * r2 * r2;
                const float fac = (rr < rc2) ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
                fx              = fmaf(ix, fac, fx);
                fy              = fmaf(iy, fac, fy);
                fz              = fmaf(iz, fac, fz);
                if constexpr (Trace) acc[0] = fmaf(rr, fac, acc[0]);
            }
        }
        else if (isPure)
        {
            const float2 ww = params[s.waterType * 17];
#pragma unroll 2
            for (int k = sub; k < count; k += kLanes, it += 32)
            {
                float dx, dy, dz;
                unpack(piBase[*it], dx, dy, dz);
                dx *= sx;
                dy *= sy;
                dz *= sz;
                const float rr = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                if constexpr ((!Vir && !Ener) || Trace)
                {
                    const float r2  = invR2(rr);
                    const float r6  = r2 * r2 * r2;
                    const float fac = (rr < rc2) ? fmaf(ww.y, r6, -ww.x) * r6 * r2 : 0.0f;
                    fx              = fmaf(dx, fac, fx);
                    fy              = fmaf(dy, fac, fy);
                    fz              = fmaf(dz, fac, fz);
                    if constexpr (Trace) acc[0] = fmaf(rr, fac, acc[0]);
                }
                else if (rr < rc2 && rr > 0.0f)
                {
                    const float r2  = invR2(rr);
                    const float r6  = r2 * r2 * r2;
                    const float fac = fmaf(ww.y, r6, -ww.x) * r6 * r2;
                    const float ax = dx * fac, ay = dy * fac, az = dz * fac;
                    fx += ax;
                    fy += ay;
                    fz += az;
                    if constexpr (Vir)
                    {
                        acc[0] += dx * ax;
                        acc[1] += dy * ay;
                        acc[2] += dz * az;
                        acc[3] += dx * ay;
                        acc[4] += dx * az;
                        acc[5] += dy * az;
                    }
                    if constexpr (Ener)
                    {
                        acc[6] += ww.y * (r6 * r6 + s.repShift) * (1.0f / 12.0f)
                                  - ww.x * (r6 + s.dispShift) * (1.0f / 6.0f);
                    }
                }
            }
        }
        else
        {
            const unsigned char* __restrict__ tiPtr = types + i;
            const std::uint32_t tiBase              = (static_cast<std::uint32_t>(tiPtr[0]) & 15U) << 4U;
            const float         vScale              = (Trace && isCubic) ? sx : 1.0f;
#pragma unroll 2
            for (int k = sub; k < count; k += kLanes, it += 32)
            {
                const int    delta = static_cast<int>(*it);
                float        dx, dy, dz;
                unpack(piBase[delta], dx, dy, dz);
                dx *= sx;
                dy *= sy;
                dz *= sz;
                const float  rr = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                const float2 lp = params[tiBase | (static_cast<std::uint32_t>(tiPtr[delta]) & 15U)];
                if constexpr ((!Vir && !Ener) || Trace)
                {
                    const float r2  = invR2(rr);
                    const float r6  = r2 * r2 * r2;
                    const float fac = (rr < rc2) ? fmaf(lp.y, r6, -lp.x) * r6 * r2 : 0.0f;
                    fx              = fmaf(dx, fac, fx);
                    fy              = fmaf(dy, fac, fy);
                    fz              = fmaf(dz, fac, fz);
                    if constexpr (Trace) acc[0] = fmaf(rr, fac * vScale, acc[0]);
                }
                else if (rr < rc2 && rr > 0.0f)
                {
                    const float r2  = invR2(rr);
                    const float r6  = r2 * r2 * r2;
                    const float fac = fmaf(lp.y, r6, -lp.x) * r6 * r2;
                    const float ax = dx * fac, ay = dy * fac, az = dz * fac;
                    fx += ax;
                    fy += ay;
                    fz += az;
                    if constexpr (Vir)
                    {
                        acc[0] += dx * ax;
                        acc[1] += dy * ay;
                        acc[2] += dz * az;
                        acc[3] += dx * ay;
                        acc[4] += dx * az;
                        acc[5] += dy * az;
                    }
                    if constexpr (Ener)
                    {
                        acc[6] += lp.y * (r6 * r6 + s.repShift) * (1.0f / 12.0f)
                                  - lp.x * (r6 + s.dispShift) * (1.0f / 6.0f);
                    }
                }
            }
            (void)vScale;
        }
    }

#pragma unroll
    for (int k = kLanes / 2; k > 0; k >>= 1)
    {
        fx += __shfl_xor_sync(kAll, fx, k);
        fy += __shfl_xor_sync(kAll, fy, k);
        fz += __shfl_xor_sync(kAll, fz, k);
    }

    if (i < n && sub == 0)
    {
        if (!(isfinite(fx) && isfinite(fy) && isfinite(fz))) atomicOr(s.failure, 2);
        float4* __restrict__ f = s.slots.f;
#ifdef GMX5X_LIST_V12
        const unsigned ti = static_cast<unsigned>(types[i]);
        if (ti < 32U && ((s.bondedTypes >> ti) & 1U) != 0U)
        {
            atomicAdd(&f[i].x, fx);
            atomicAdd(&f[i].y, fy);
            atomicAdd(&f[i].z, fz);
        }
        else
#endif
        {
            f[i] = make_float4(fx, fy, fz, 0.0f);
        }
    }

    if constexpr (Vir || Ener)
    {
        constexpr int count = Trace ? 1 : (Ener ? 7 : 6);
        __shared__ float partial[kForceThreads / 32][count];
#pragma unroll
        for (int a = 0; a < count; ++a)
        {
#pragma unroll
            for (int k = 16; k > 0; k >>= 1) acc[a] += __shfl_xor_sync(kAll, acc[a], k);
            if (lane == 0) partial[threadIdx.x >> 5][a] = acc[a];
        }
        __syncthreads();
        if (threadIdx.x < count)
        {
            const int term = threadIdx.x;
            double    z    = 0.0;
#pragma unroll
            for (int w = 0; w < kForceThreads / 32; ++w) z += static_cast<double>(partial[w][term]);
            if constexpr (Trace)
            {
                const double virScale = (isCubic && sx > 0.0f) ? (-0.25 / static_cast<double>(sx)) : -0.25;
                atomicAdd(s.forceVir6, virScale * z);
            }
            else if (term < 6)
            {
                atomicAdd(s.forceVir6 + term, -0.25 * z);
            }
            else
            {
                atomicAdd(s.potTerms6, 0.5 * z);
            }
        }
    }
}

} // namespace u21_nb_detail

inline void launchPackU21Ghost(const float4* x, const double* box, int n, int pad, int3 mult,
                               float minCell, uint2* p, unsigned char* types, int* failure,
                               int failBit, cudaStream_t stream)
{
    if (n <= 0) return;
    const int blocks = (n + u21_nb_detail::kPackThreads - 1) / u21_nb_detail::kPackThreads;
    u21_nb_detail::packU21GhostKernel<<<blocks, u21_nb_detail::kPackThreads, 0, stream>>>(
            x, box, n, pad, mult, minCell, p, types, failure, failBit);
}

inline void launchU21Nonbonded(const CgStep& s, const StepFlags& f, const uint2* p,
                               const unsigned char* types, const unsigned char* pureWater,
                               int3 mult, cudaStream_t stream)
{
    if (s.nAtoms <= 0) return;
    const int blocks =
            (s.nAtoms * 4 + u21_nb_detail::kForceThreads - 1) / u21_nb_detail::kForceThreads;
    if (f.bCalcEner)
    {
        u21_nb_detail::ljU21Kernel<true, true, false>
                <<<blocks, u21_nb_detail::kForceThreads, 0, stream>>>(s, p, types, pureWater, mult);
    }
    else if (f.bCalcVir && !f.needFullEkinTensor && s.nAtoms >= 32768)
    {
        u21_nb_detail::ljU21Kernel<true, false, true>
                <<<blocks, u21_nb_detail::kForceThreads, 0, stream>>>(s, p, types, pureWater, mult);
    }
    else if (f.bCalcVir)
    {
        u21_nb_detail::ljU21Kernel<true, false, false>
                <<<blocks, u21_nb_detail::kForceThreads, 0, stream>>>(s, p, types, pureWater, mult);
    }
    else
    {
        u21_nb_detail::ljU21Kernel<false, false, false>
                <<<blocks, u21_nb_detail::kForceThreads, 0, stream>>>(s, p, types, pureWater, mult);
    }
}

#endif // __CUDACC__ && GMX5X_LIST_V10

} // namespace gmx5x

#endif