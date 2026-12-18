// Ghost-padded circular int16_t delta + Anton-style uint32 wrapped fractional coordinate
// 1x1 directed LJ-only (potential-shift) nonbonded force consumer & coordinate packer.
//
// Contract (inbox/neon/20261217_1526_from_astra_i16_integration.md):
//   - Namespace: gmx5x (requires __CUDACC__ and GMX5X_LIST_V10; validated under GMX5X_LIST_V26).
//   - launchPackU32Ghost(x, box, n, pad, p, stream):
//       packs float4 x[0..n-1] (type payload in .w) into ghost-padded uint4 p[-pad..n+pad-1],
//       where p points to atom 0 and caller guarantees n >= 2 * pad (for pad > 0) and allocates
//       at least n + 2 * pad uint4 elements. Uses float-rounded box diagonal. By default uses
//       pure FP32 double-float compensated 16/16 packing (<= 1 ULP of uint32 = 4.67e-9 nm on a
//       20 nm box, unbiased, valid for |x| < 32768 * box[d], zero per-atom FP64, zero barrier,
//       bitwise identical to packU32GhostSlot and neon_coupling_kernels.cuh WriteFracU32).
//       Define GMX5X_PACK_U32_MAGIC32 for zero-XU 0x1.8p23f rounding (|x| < 64 * box[d]), or
//       GMX5X_PACK_U32_FP64 for exact FP64 __double2ll_rn.
//   - packU32GhostSlot(x, box, i, n, pad, p):
//       standalone __device__ __forceinline__ helper suitable for fusing into update kernels
//       (plus packU32GhostSlotInv taking precomputed 0x1p32 / double(float(box[d]))).
//       Note: fractional uint32 p = x / box mod 1 is invariant under C-rescale scaling and
//       Stop-CM; pass the pre-scale box diagonal when fusing into an update step.
//   - launchI16Nonbonded(s, f, p, pureWater, stream):
//       consumes T=4, V=1 striped circular signed int16_t deltas from
//       reinterpret_cast<const short*>(s.codes) at offset
//         (i / 8) * (8 * cap) + (k / 4) * 32 + (i % 8) * 4 + (k % 4),
//       with cap = s.rowCapacity and count = s.ends[i] - i * cap, where every delta satisfies
//       |delta| <= pad (produced by opus_short_prune.cuh, fail-closed via DeltaOverflow).
//       pureWater[i / 8] != 0 iff all valid i in the 8-atom warp group and all their listed j
//       have type == s.waterType (nullptr is accepted and disables the pure-W fast path).
//       Uses s.typedLj (stride 16), rcp.approx.ftz.f32 when GMX5X_LJ_RCP is defined (else rsqrtf),
//       s.bondedTypes atomicAdd on overlapping bonded steps (GMX5X_LIST_V12), failure bit 1 (val 2)
//       on non-finite force sums, and FP64 block reductions into s.forceVir6 / s.potTerms6.
//       Uses Trace1 virial when f.bCalcVir && !f.bCalcEner && !f.needFullEkinTensor && s.isotropic
//       (isotropic pressure coupling only), and full 6-component virial otherwise.
//
// Valid only when all charges are zero (qAllZero asserted by exporter) and box is orthorhombic.
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#ifndef GMX5X_NEON_I16_NB_CUH
#define GMX5X_NEON_I16_NB_CUH

#include "astra_step.cuh"

#include <cstdint>

#if defined(__CUDACC__) && defined(GMX5X_LIST_V10)
namespace gmx5x
{

namespace i16_nb_detail
{

#ifndef GMX5X_I16_THREADS
#    define GMX5X_I16_THREADS 128
#endif
#ifndef GMX5X_I16_SWIZZLE_PITCH
#    define GMX5X_I16_SWIZZLE_PITCH 0
#endif
#ifndef GMX5X_I16_V
#    define GMX5X_I16_V 1
#endif
#ifndef GMX5X_I16_INPUT_V
#    define GMX5X_I16_INPUT_V 1
#endif
#ifndef GMX5X_I16_CUBIC
#    define GMX5X_I16_CUBIC 0
#endif
constexpr int kForceThreads = GMX5X_I16_THREADS;       // default 128 (4 warps = 32 atoms/block; 256 = 64 atoms/block)
constexpr int kSwizzlePitch = GMX5X_I16_SWIZZLE_PITCH; // 0/1 = off; >1 = transposed CTA bijection (e.g. 660)
constexpr int kVec          = GMX5X_I16_V;             // 1 = T4V1 short; 2 = T4V2 short2 (branchless cnt-1 loop)
constexpr int kInputVec     = GMX5X_I16_INPUT_V;       // 1 = T4V1 input layout (default); 2 = T4V2 octet input layout
constexpr bool kAllowCubic  = (GMX5X_I16_CUBIC != 0);  // 1 = factor isotropic sx out of (dx,dy,dz) when sx==sy==sz
static_assert(kForceThreads >= 32 && (kForceThreads % 32) == 0 && kForceThreads <= 1024,
              "GMX5X_I16_THREADS must be a multiple of 32 in [32, 1024]");
static_assert(kVec == 1 || kVec == 2, "GMX5X_I16_V must be 1 (T4V1) or 2 (T4V2)");
static_assert(kInputVec == 1 || kInputVec == 2, "GMX5X_I16_INPUT_V must be 1 (T4V1) or 2 (T4V2)");
static_assert(!(kVec == 1 && kInputVec == 2), "GMX5X_I16_INPUT_V=2 requires GMX5X_I16_V=2");
constexpr int      kPackThreads = 256;
constexpr unsigned kAll         = 0xffffffffU;

__device__ __forceinline__ double boxInv2p32(double boxLen)
{
    const double bf = static_cast<double>(static_cast<float>(boxLen));
    return (bf > 0.0) ? (0x1p32 / bf) : 0.0;
}

__device__ __forceinline__ float invR2(float rr)
{
#ifdef GMX5X_LJ_RCP
    // Normal-range CG bead separations; cutoff rr < cutoff2 is evaluated directly on rr.
    float r2;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r2) : "f"(rr));
    return r2;
#else
    const float r1 = rsqrtf(rr);
    return r1 * r1;
#endif
}

template<bool Vir, bool Ener, bool Trace>
__launch_bounds__(kForceThreads) __global__
        void ljI16Kernel(CgStep s, const uint4* __restrict__ pBase,
                         const unsigned char* __restrict__ pureWater)
{
    static_assert(!Trace || (Vir && !Ener), "Trace1 requires Vir=true and Ener=false");
    constexpr int kLanes = 4;
    constexpr int kGroup = 8; // 32 / kLanes atoms per warp

    int block = static_cast<int>(blockIdx.x);
    if constexpr (kSwizzlePitch > 1)
    {
        // Bijective transpose permutation matching astra_swizzle_lab.cu (identity if gridDim.x < pitch).
        constexpr unsigned pitch = (kSwizzlePitch > 1) ? static_cast<unsigned>(kSwizzlePitch) : 1U;
        const unsigned physical = static_cast<unsigned>(blockIdx.x);
        const unsigned y        = physical / pitch;
        const unsigned x        = physical - y * pitch;
        const unsigned height   = static_cast<unsigned>(gridDim.x) / pitch;
        block                   = static_cast<int>(
                y + x * height + min(x, static_cast<unsigned>(gridDim.x) - height * pitch));
    }
    const int tid  = block * kForceThreads + static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = threadIdx.x & 31;
    const int i    = tid >> 2; // tid / kLanes
    const int sub  = lane & 3; // lane % kLanes
    const int n    = s.nAtoms;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float acc[(Vir || Ener) ? 7 : 1] = {};
    if constexpr (!Vir && !Ener)
    {
        const float u_ = (Vir || Ener) ? acc[0] : 0.0f;
        (void)u_;
    }
    const float sx      = static_cast<float>(s.box[0]) * 0x1p-32f;
    const float sy      = static_cast<float>(s.box[1]) * 0x1p-32f;
    const float sz      = static_cast<float>(s.box[2]) * 0x1p-32f;
    const bool  isCubic = kAllowCubic && ((!Vir && !Ener) || Trace) && (sx == sy) && (sy == sz);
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
        // T4V1 input: (wid)*8*cap + (k/4)*32 + sg*4 + (k%4).
        // T4V2 input: (wid)*8*cap + (k/8)*64 + sg*8 + (k%8) (128-B full cache line per k-chunk).
        // For kVec==2 on T4V1 input, sub=0,1,2,3 map to k=0,2,4,6 -> sg*4 + {0,2,32,34}, then +64 per k+=8.
        const int laneOff = (kVec == 1) ? lane
                                        : ((kInputVec == 2) ? (lane * 2)
                                                            : ((lane & ~3) + ((lane & 1) << 1) + ((lane & 2) << 4)));
        const short* __restrict__ it     = codes0 + wid * (kGroup * cap) + laneOff;
        const uint4* __restrict__ piBase = pBase + i;
        const uint4 pi                   = piBase[0];
        const bool  isPure               = (pureWater != nullptr) && (s.waterType >= 0)
                            && (s.waterType < 16) && (pureWater[wid] != 0U);

        auto accumPair = [&](float2 lp, uint4 pj, float vScale) {
            const float dx = static_cast<float>(static_cast<int>(pi.x - pj.x)) * sx;
            const float dy = static_cast<float>(static_cast<int>(pi.y - pj.y)) * sy;
            const float dz = static_cast<float>(static_cast<int>(pi.z - pj.z)) * sz;
#ifdef GMX5X_EWALD
            // Match upstream gmxDeviceNorm2 left-to-right contraction (x*x + y*y) + z*z for all pairs.
            const float rr = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
#else
            const float rr = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
#endif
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
                const float ax  = dx * fac;
                const float ay  = dy * fac;
                const float az  = dz * fac;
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
            (void)vScale;
        };

        auto runIter = [&](auto fn) {
            if constexpr (kVec == 1)
            {
#pragma unroll 2
                for (int k = sub; k < count; k += kLanes, it += 32) fn(static_cast<int>(*it));
            }
            else
            {
                // Branchless short2 loop with single scalar tail (receipt: results/neon_u32_12b_20261217.md).
                const int full = count - 1;
                int       k    = sub * 2;
#pragma unroll 1
                for (; k < full; k += 8, it += 64)
                {
                    const short2 dd = *reinterpret_cast<const short2*>(it);
                    fn(static_cast<int>(dd.x));
                    fn(static_cast<int>(dd.y));
                }
                if (k < count) fn(static_cast<int>(*it));
            }
        };

        if (isPure && isCubic)
        {
            const float  s2  = sx * sx;
            const float2 ww  = params[s.waterType * 17];
            const float  c6  = ww.x * sx;
            const float  c12 = ww.y * sx;
            runIter([&](int delta) {
                const uint4 pj  = piBase[delta];
                const float ix  = static_cast<float>(static_cast<int>(pi.x - pj.x));
                const float iy  = static_cast<float>(static_cast<int>(pi.y - pj.y));
                const float iz  = static_cast<float>(static_cast<int>(pi.z - pj.z));
#ifdef GMX5X_EWALD
                // Match upstream gmxDeviceNorm2 left-to-right contraction (x*x + y*y) + z*z for all pairs.
                const float rr  = fmaf(iz, iz, fmaf(iy, iy, ix * ix)) * s2;
#else
                const float rr  = fmaf(ix, ix, fmaf(iy, iy, iz * iz)) * s2;
#endif
                const float r2  = invR2(rr);
                const float r6  = r2 * r2 * r2;
                const float fac = (rr < rc2) ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
                fx              = fmaf(ix, fac, fx);
                fy              = fmaf(iy, fac, fy);
                fz              = fmaf(iz, fac, fz);
                if constexpr (Trace) acc[0] = fmaf(rr, fac, acc[0]);
            });
        }
        else if (isPure)
        {
            const float2 ww = params[s.waterType * 17];
            runIter([&](int delta) { accumPair(ww, piBase[delta], 1.0f); });
        }
        else
        {
            const std::uint32_t tiBase = (pi.w & 15U) << 4U;
            const float         vScale = (Trace && isCubic) ? sx : 1.0f;
            runIter([&](int delta) {
                const uint4 pj = piBase[delta];
                accumPair(params[tiBase | (pj.w & 15U)], pj, vScale);
            });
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
        const unsigned ti = pBase[i].w;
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

__launch_bounds__(kPackThreads) __global__
        void packU32GhostKernel(const float4* __restrict__ x, const double* __restrict__ box,
                                int n, int pad, uint4* __restrict__ p,
                                unsigned char* __restrict__ typeSlot);

} // namespace i16_nb_detail

// Fast fused-update variant taking precomputed inv2p32[d] = 0x1p32 / double(float(box[d])).
// Writes p[i] plus mirrored ghost copy if i < pad (p[n + i]) or i >= n - pad (p[i - n]).
__device__ __forceinline__ void packU32GhostSlotInv(float4 x,
                                                    double invBx2p32,
                                                    double invBy2p32,
                                                    double invBz2p32,
                                                    int    i,
                                                    int    n,
                                                    int    pad,
                                                    uint4* p)
{
    const uint4 u = make_uint4(
            static_cast<std::uint32_t>(__double2ll_rn(static_cast<double>(x.x) * invBx2p32)),
            static_cast<std::uint32_t>(__double2ll_rn(static_cast<double>(x.y) * invBy2p32)),
            static_cast<std::uint32_t>(__double2ll_rn(static_cast<double>(x.z) * invBz2p32)),
            __float_as_uint(x.w));
    p[i] = u;
    if (i < pad) p[n + i] = u;
    if (i >= n - pad) p[i - n] = u;
}

// Standalone per-slot packer matching launchPackU32Ghost and neon_coupling_kernels.cuh
// WriteFracU32 bit-for-bit (default: pure FP32 compensated 16/16 split; GMX5X_PACK_U32_FP64
// selects exact FP64 __double2ll_rn). Safe to call from divergent lanes (no warp shuffles).
__device__ __forceinline__ void packU32GhostSlot(float4 x, const double* box, int i, int n,
                                                 int pad, uint4* p)
{
#ifdef GMX5X_PACK_U32_FP64
    packU32GhostSlotInv(x, i16_nb_detail::boxInv2p32(box[0]), i16_nb_detail::boxInv2p32(box[1]),
                        i16_nb_detail::boxInv2p32(box[2]), i, n, pad, p);
#else
    auto packAxis = [](float v, double boxLen) {
        const float bf = static_cast<float>(boxLen);
        if (!(bf > 0.0f)) return 0U;
        const float r     = __frcp_rn(bf);
        const float lo    = __fmul_rn(__fmaf_rn(-r, bf, 1.0f), r);
        const float sHi   = __fmul_rn(r, 0x1p32f);
        const float sLo   = __fmul_rn(lo, 0x1p32f);
        const float sHi16 = __fmul_rn(sHi, 0x1p-16f);
#    ifdef GMX5X_PACK_U32_MAGIC32
        const float m1  = __fmaf_rn(v, sHi16, 0x1.8p23f);
        const float tf  = __fsub_rn(m1, 0x1.8p23f);
        const float rem = __fmaf_rn(v, sLo, __fmaf_rn(v, sHi, __fmul_rn(tf, -0x1p16f)));
        const float m2  = __fadd_rn(rem, 0x1.8p23f);
        return (__float_as_uint(m1) << 16U) + (__float_as_uint(m2) - 0x4b400000U);
#    else
        const float tf  = rintf(__fmul_rn(v, sHi16));
        const float rem = __fmaf_rn(v, sLo, __fmaf_rn(v, sHi, __fmul_rn(tf, -0x1p16f)));
        return (static_cast<std::uint32_t>(__float2int_rn(tf)) << 16U)
               + static_cast<std::uint32_t>(__float2int_rn(rem));
#    endif
    };
    const uint4 u = make_uint4(packAxis(x.x, box[0]), packAxis(x.y, box[1]), packAxis(x.z, box[2]),
                               __float_as_uint(x.w));
    p[i]          = u;
    if (i < pad) p[n + i] = u;
    if (i >= n - pad) p[i - n] = u;
#endif
}

namespace i16_nb_detail
{

__launch_bounds__(kPackThreads) __global__
        void packU32GhostKernel(const float4* __restrict__ x, const double* __restrict__ box,
                                int n, int pad, uint4* __restrict__ p,
                                unsigned char* __restrict__ typeSlot)
{
    const int lane = threadIdx.x & 31;
#ifdef GMX5X_PACK_U32_FP64
    const double v   = (lane < 3) ? boxInv2p32(box[lane]) : 0.0;
    const double ix  = __shfl_sync(kAll, v, 0);
    const double iy  = __shfl_sync(kAll, v, 1);
    const double iz  = __shfl_sync(kAll, v, 2);
    const int    i   = blockIdx.x * kPackThreads + threadIdx.x;
    if (i >= n) return;
    const float4 a = __ldg(&x[i]);
    packU32GhostSlotInv(a, ix, iy, iz, i, n, pad, p);
    if (typeSlot != nullptr) typeSlot[i] = static_cast<unsigned char>(__float_as_uint(a.w) & 0xffU);
#else
    float h = 0.0f, l = 0.0f;
    if (lane < 3)
    {
        const float bf = static_cast<float>(box[lane]);
        if (bf > 0.0f)
        {
            const float r  = __frcp_rn(bf);
            const float lo = __fmul_rn(__fmaf_rn(-r, bf, 1.0f), r);
            h              = __fmul_rn(r, 0x1p32f);
            l              = __fmul_rn(lo, 0x1p32f);
        }
    }
    const float sHix   = __shfl_sync(kAll, h, 0);
    const float sLox   = __shfl_sync(kAll, l, 0);
    const float sHi16x = __fmul_rn(sHix, 0x1p-16f);
    const float sHiy   = __shfl_sync(kAll, h, 1);
    const float sLoy   = __shfl_sync(kAll, l, 1);
    const float sHi16y = __fmul_rn(sHiy, 0x1p-16f);
    const float sHiz   = __shfl_sync(kAll, h, 2);
    const float sLoz   = __shfl_sync(kAll, l, 2);
    const float sHi16z = __fmul_rn(sHiz, 0x1p-16f);
    const int   i      = blockIdx.x * kPackThreads + threadIdx.x;
    if (i >= n) return;
    const float4 a = __ldg(&x[i]);
    auto packCoord = [](float v, float sHi, float sLo, float sHi16) {
#    ifdef GMX5X_PACK_U32_MAGIC32
        const float m1  = __fmaf_rn(v, sHi16, 0x1.8p23f);
        const float tf  = __fsub_rn(m1, 0x1.8p23f);
        const float rem = __fmaf_rn(v, sLo, __fmaf_rn(v, sHi, __fmul_rn(tf, -0x1p16f)));
        const float m2  = __fadd_rn(rem, 0x1.8p23f);
        return (__float_as_uint(m1) << 16U) + (__float_as_uint(m2) - 0x4b400000U);
#    else
        const float tf  = rintf(__fmul_rn(v, sHi16));
        const float rem = __fmaf_rn(v, sLo, __fmaf_rn(v, sHi, __fmul_rn(tf, -0x1p16f)));
        return (static_cast<std::uint32_t>(__float2int_rn(tf)) << 16U)
               + static_cast<std::uint32_t>(__float2int_rn(rem));
#    endif
    };
    const std::uint32_t tw = __float_as_uint(a.w);
    const uint4         u  = make_uint4(packCoord(a.x, sHix, sLox, sHi16x),
                                        packCoord(a.y, sHiy, sLoy, sHi16y),
                                        packCoord(a.z, sHiz, sLoz, sHi16z), tw);
    p[i]                   = u;
    if (i < pad) p[n + i] = u;
    if (i >= n - pad) p[i - n] = u;
    if (typeSlot != nullptr) typeSlot[i] = static_cast<unsigned char>(tw & 0xffU);
#endif
}

template<bool Continuous>
__launch_bounds__(kPackThreads) __global__
        void unpackU32ToXKernel(const uint4* __restrict__ p, const double* __restrict__ box, int n,
                                float4* __restrict__ x, unsigned skipTypeMask, int* failure)
{
    const int lane = threadIdx.x & 31;
    float     bL   = 0.0f;
    if (lane < 3)
    {
        bL = static_cast<float>(box[lane]);
        if (failure != nullptr && blockIdx.x == 0 && !(bL > 0.0f && isfinite(bL)))
        {
            atomicOr(failure, 2);
        }
    }
    const float bx = __shfl_sync(kAll, bL, 0);
    const float by = __shfl_sync(kAll, bL, 1);
    const float bz = __shfl_sync(kAll, bL, 2);
    const int   i  = blockIdx.x * kPackThreads + threadIdx.x;
    if (i >= n) return;
    const uint4    pi = __ldg(&p[i]);
    const unsigned ti = pi.w;
    if (skipTypeMask != 0U && ti < 32U && ((skipTypeMask >> ti) & 1U) != 0U) return;
    float wx = static_cast<float>(pi.x) * (bx * 0x1p-32f);
    float wy = static_cast<float>(pi.y) * (by * 0x1p-32f);
    float wz = static_cast<float>(pi.z) * (bz * 0x1p-32f);
    if constexpr (Continuous)
    {
        // Snap wrapped coordinate to the nearest periodic image of the prior x[i] so outer-list
        // central=true pairs and unwrapped snapshot coordinates stay continuous (no spurious +-L).
        const float4 ref = x[i];
        const float  nx  = fmaf(-rintf((wx - ref.x) * __frcp_rn(bx)), bx, wx);
        const float  ny  = fmaf(-rintf((wy - ref.y) * __frcp_rn(by)), by, wy);
        const float  nz  = fmaf(-rintf((wz - ref.z) * __frcp_rn(bz)), bz, wz);
        if (failure != nullptr
            && !(isfinite(nx) && isfinite(ny) && isfinite(nz) && isfinite(ref.x) && isfinite(ref.y)
                 && isfinite(ref.z) && fabsf(nx - ref.x) < 0.25f * bx
                 && fabsf(ny - ref.y) < 0.25f * by && fabsf(nz - ref.z) < 0.25f * bz))
        {
            atomicOr(failure, 2);
        }
        x[i] = make_float4(nx, ny, nz, __uint_as_float(ti));
    }
    else
    {
        // Wrap strictly into [0, box[d]) (replaces putInBox before list.rebuild on step > 0).
        if (wx >= bx || !(wx >= 0.0f)) wx = 0.0f;
        if (wy >= by || !(wy >= 0.0f)) wy = 0.0f;
        if (wz >= bz || !(wz >= 0.0f)) wz = 0.0f;
        x[i] = make_float4(wx, wy, wz, __uint_as_float(ti));
    }
}

template<bool UpdateXRef>
__launch_bounds__(kPackThreads) __global__
        void unpackU32ToXPruneKernel(const uint4* __restrict__ p, const float4* __restrict__ v,
                                     const double* __restrict__ box, int n,
                                     float4* __restrict__ xRef, float4* __restrict__ xPrune,
                                     float dtShift, float maxShift, unsigned bondedSkipRefMask,
                                     int* failure)
{
    const int lane = threadIdx.x & 31;
    float     bL   = 0.0f;
    if (lane < 3)
    {
        bL = static_cast<float>(box[lane]);
        if (failure != nullptr && blockIdx.x == 0 && !(bL > 0.0f && isfinite(bL)))
        {
            atomicOr(failure, 2);
        }
    }
    const float bx = __shfl_sync(kAll, bL, 0);
    const float by = __shfl_sync(kAll, bL, 1);
    const float bz = __shfl_sync(kAll, bL, 2);
    const int   i  = blockIdx.x * kPackThreads + threadIdx.x;
    if (i >= n) return;
    const float4 ref = xRef[i];
    float        nx = ref.x, ny = ref.y, nz = ref.z;
    float        tw = ref.w;
    if (p != nullptr)
    {
        const uint4    pi       = __ldg(&p[i]);
        const unsigned ti       = pi.w;
        const bool     isBonded = (bondedSkipRefMask != 0U) && (ti < 32U)
                              && (((bondedSkipRefMask >> ti) & 1U) != 0U);
        if (!isBonded)
        {
            const float wx = static_cast<float>(pi.x) * (bx * 0x1p-32f);
            const float wy = static_cast<float>(pi.y) * (by * 0x1p-32f);
            const float wz = static_cast<float>(pi.z) * (bz * 0x1p-32f);
            nx             = fmaf(-rintf((wx - ref.x) * __frcp_rn(bx)), bx, wx);
            ny             = fmaf(-rintf((wy - ref.y) * __frcp_rn(by)), by, wy);
            nz             = fmaf(-rintf((wz - ref.z) * __frcp_rn(bz)), bz, wz);
            tw             = __uint_as_float(ti);
            if (failure != nullptr
                && !(isfinite(nx) && isfinite(ny) && isfinite(nz) && isfinite(ref.x)
                     && isfinite(ref.y) && isfinite(ref.z) && fabsf(nx - ref.x) < 0.25f * bx
                     && fabsf(ny - ref.y) < 0.25f * by && fabsf(nz - ref.z) < 0.25f * bz))
            {
                atomicOr(failure, 2);
            }
            if constexpr (UpdateXRef) xRef[i] = make_float4(nx, ny, nz, tw);
        }
    }
    float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;
    if (v != nullptr && dtShift != 0.0f && maxShift > 0.0f)
    {
        const float4 vi = __ldg(&v[i]);
        dvx             = vi.x * dtShift;
        dvy             = vi.y * dtShift;
        dvz             = vi.z * dtShift;
        const float d2  = fmaf(dvx, dvx, fmaf(dvy, dvy, dvz * dvz));
        const float m2  = maxShift * maxShift;
        if (d2 > m2)
        {
            const float sc = maxShift * rsqrtf(d2);
            dvx *= sc;
            dvy *= sc;
            dvz *= sc;
        }
        if (failure != nullptr && !(isfinite(dvx) && isfinite(dvy) && isfinite(dvz)))
        {
            atomicOr(failure, 2);
        }
    }
    xPrune[i] = make_float4(nx + dvx, ny + dvy, nz + dvz, tw);
}

} // namespace i16_nb_detail

inline void launchPackU32Ghost(const float4* x, const double* box, int n, int pad, uint4* p,
                               cudaStream_t stream, unsigned char* typeSlot = nullptr)
{
    if (n <= 0) return;
    const int blocks = (n + i16_nb_detail::kPackThreads - 1) / i16_nb_detail::kPackThreads;
    i16_nb_detail::packU32GhostKernel<<<blocks, i16_nb_detail::kPackThreads, 0, stream>>>(
            x, box, n, pad, p, typeSlot);
}

// Materialize float4 x[0..n-1] from sole-state uint4 p[0..n-1] (NativeFracU32 mode).
//   - continuous=true: snap to nearest periodic image of existing x[i] (call before
//     launchShortPrune and before snapshot/checkpoint output; preserves central=true pairs).
//   - continuous=false: wrap strictly into [0, box[d]) without reading prior x[i] (replaces
//     putInBox on f.bNS for step > 0 before list.rebuild).
//   - skipTypeMask: bitmask of atom types (< 32) whose x[i] is already maintained directly
//     (e.g. bondedTypes when continuous=true; pass 0 when continuous=false to wrap all atoms).
inline void launchUnpackU32ToX(const uint4* p, const double* box, int n, float4* x,
                               cudaStream_t stream, bool continuous = true,
                               unsigned skipTypeMask = 0U, int* failure = nullptr)
{
    if (n <= 0) return;
    const int blocks = (n + i16_nb_detail::kPackThreads - 1) / i16_nb_detail::kPackThreads;
    if (continuous)
    {
        i16_nb_detail::unpackU32ToXKernel<true><<<blocks, i16_nb_detail::kPackThreads, 0, stream>>>(
                p, box, n, x, skipTypeMask, failure);
    }
    else
    {
        i16_nb_detail::unpackU32ToXKernel<false><<<blocks, i16_nb_detail::kPackThreads, 0, stream>>>(
                p, box, n, x, skipTypeMask, failure);
    }
}

// Single-pass continuous U32 unpack + Euclidean-sphere-clamped velocity temporal centering
// (xPrune[i] = x_cont[i] + clamp(|dtShift * v[i]| <= maxShift)) into a SEPARATE scratch buffer
// xPrune (never pollutes live xRef / snapshot / bondedKernel / continuous-unwrap reference).
// Caller guarantees xPrune != xRef when dtShift != 0. If p == nullptr (e.g. f.bNS where xRef is
// already current), shifts xRef directly into xPrune.
inline void launchUnpackU32ToXPrune(const uint4* p, const float4* v, const double* box, int n,
                                    float4* xRef, float4* xPrune, float dtShift, float maxShift,
                                    cudaStream_t stream, bool updateXRef = true,
                                    unsigned bondedSkipRefMask = 0U, int* failure = nullptr)
{
    if (n <= 0) return;
    const int blocks = (n + i16_nb_detail::kPackThreads - 1) / i16_nb_detail::kPackThreads;
    if (updateXRef)
    {
        i16_nb_detail::unpackU32ToXPruneKernel<true>
                <<<blocks, i16_nb_detail::kPackThreads, 0, stream>>>(
                        p, v, box, n, xRef, xPrune, dtShift, maxShift, bondedSkipRefMask, failure);
    }
    else
    {
        i16_nb_detail::unpackU32ToXPruneKernel<false>
                <<<blocks, i16_nb_detail::kPackThreads, 0, stream>>>(
                        p, v, box, n, xRef, xPrune, dtShift, maxShift, bondedSkipRefMask, failure);
    }
}

inline void launchI16Nonbonded(const CgStep& s, const StepFlags& f, const uint4* p,
                               const unsigned char* pureWater, cudaStream_t stream)
{
    if (s.nAtoms <= 0) return;
    const int blocks = (s.nAtoms * 4 + i16_nb_detail::kForceThreads - 1) / i16_nb_detail::kForceThreads;
    if (f.bCalcEner)
    {
        i16_nb_detail::ljI16Kernel<true, true, false>
                <<<blocks, i16_nb_detail::kForceThreads, 0, stream>>>(s, p, pureWater);
    }
    else if (f.bCalcVir && !f.needFullEkinTensor && s.isotropic)
    {
        i16_nb_detail::ljI16Kernel<true, false, true>
                <<<blocks, i16_nb_detail::kForceThreads, 0, stream>>>(s, p, pureWater);
    }
    else if (f.bCalcVir)
    {
        i16_nb_detail::ljI16Kernel<true, false, false>
                <<<blocks, i16_nb_detail::kForceThreads, 0, stream>>>(s, p, pureWater);
    }
    else
    {
        i16_nb_detail::ljI16Kernel<false, false, false>
                <<<blocks, i16_nb_detail::kForceThreads, 0, stream>>>(s, p, pureWater);
    }
}

} // namespace gmx5x
#endif
#endif
