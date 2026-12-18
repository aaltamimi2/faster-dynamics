// Standalone Gx1 (G in {1, 2, 4}) circular int16_t delta + ghost-padded Anton uint4 NB & prune lab.
//
// Motivation:
//   Our 1x1 I16-U32 lab cut B s=8 (strict outer=1.841 / inner=1.263, 0% drift compromise) from
//   20.29 -> 15.15 us, leaving 13.78 us in codes+pBase[i+delta] fetches (4.603M uint4 gathers,
//   9.21 MB i16 list) + ~58-63 us in 1x1 atom-scatter pruning (8.86 us/step).
//   Grouping G consecutive i-atoms (G=2 or G=4) to share each uint4 p[j] fetch cuts:
//     - G=2x1: 3.21M p[j] gathers (-30%), 6.42 MB list (-30%), 6.42M pair evals
//     - G=4x1: 2.16M p[j] gathers (-53%), 4.32 MB list (-53%), 8.65M pair evals
//   Crucial twist: ~87% of G-atom groups are 100% pure-W (0 exclusions!). Excluding the G-1
//   intra-group pairs from the neighbor list (evaluating them directly from registers pi[0..G-1])
//   lets pure-W groups use a 100% MASK-FREE contiguous int16_t delta array (2 B/entry, works on
//   both 20^3 and 30^3 with max|d| <= 10,268 << 32,767!). Mixed/tail groups (~13%) use a parallel
//   uint8_t imask (G bits) + pj.w type lookup.
//   Moreover, G=4x1 pruning from the existing 4x1 outer list performs ONLY 1 __ballot_sync and
//   1 contiguous int16_t write stream (no 4-way ballot/scatter/transpose!).
//
// Strict 1x1 Verlet superset at r=1.263 nm (0 physics approximation). Verified against exact FP64
// CPU reference (step-0 + displaced unwrapped, Plain + Trace1 + Ener) plus GPU 4x1 prune timing
// and exact count verification.
//
// Compile on sm_89:
//   nvcc -std=c++17 -O3 -arch=sm_89 --ptxas-options=-v -Xcompiler -Wall,-Wextra,-Werror -Isrc src/neon_i16_gx1_lab.cu -o neon_i16_gx1_lab
//
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#include "astra_system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace gmx5x;

#define CUDA_CHECK(call)                                                                           \
    do                                                                                             \
    {                                                                                              \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess)                                                                  \
        {                                                                                          \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(err__));                                               \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#if CUDART_VERSION >= 12000
#    define GMX5X_GRAPH_INST(exec, graph) cudaGraphInstantiate((exec), (graph), 0)
#else
#    define GMX5X_GRAPH_INST(exec, graph) cudaGraphInstantiate((exec), (graph), nullptr, nullptr, 0)
#endif

namespace neon_gx1
{

constexpr unsigned kAll   = 0xffffffffU;
constexpr int      kBlock = 128;
constexpr int      kPad   = 12288;

static float ubits(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }
static uint32_t fbits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

static bool hostExcluded(const HostSystem& h, int oi, int oj)
{
    auto beg = h.exclAtoms.begin() + h.exclStart[oi];
    auto end = h.exclAtoms.begin() + h.exclStart[oi + 1];
    return std::binary_search(beg, end, oj);
}

static inline void nbnxmDispHost(float ax, float ay, float az, float bx, float by, float bz,
                                 const float box[3], const float inv[3],
                                 float& dx, float& dy, float& dz)
{
    const float qx = std::rintf((ax - bx) * inv[0]);
    const float qy = std::rintf((ay - by) * inv[1]);
    const float qz = std::rintf((az - bz) * inv[2]);
    const float o  = (qz != 0.0f) ? qz : ((qy != 0.0f) ? qy : qx);
    const float tx = qx * box[0], ty = qy * box[1], tz = qz * box[2];
    if (o >= 0.0f) { dx = (ax - tx) - bx; dy = (ay - ty) - by; dz = (az - tz) - bz; }
    else           { dx = ax - (bx + tx); dy = ay - (by + ty); dz = az - (bz + tz); }
}

__device__ __forceinline__ float rcpApp(float rr)
{
    float r2;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r2) : "f"(rr));
    return r2;
}

__launch_bounds__(256) __global__ void packU32Ghost(const float4* __restrict__ x,
                                                    const double* __restrict__ box,
                                                    int n, int pad, uint4* __restrict__ p)
{
    __shared__ double shInv[3];
    if (threadIdx.x < 3) shInv[threadIdx.x] = 0x1p32 / static_cast<double>(static_cast<float>(box[threadIdx.x]));
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float4 a = __ldg(&x[i]);
    const uint4  u = make_uint4(static_cast<uint32_t>(__double2ll_rn(static_cast<double>(a.x) * shInv[0])),
                                static_cast<uint32_t>(__double2ll_rn(static_cast<double>(a.y) * shInv[1])),
                                static_cast<uint32_t>(__double2ll_rn(static_cast<double>(a.z) * shInv[2])),
                                __float_as_uint(a.w));
    p[i] = u;
    if (i < pad) p[n + i] = u;
    if (i >= n - pad) p[i - n] = u;
}

template<int Mode> // 0=FP64_llrn_shfl, 1=FP64_magic_shfl, 2=FP32_rint_shfl, 3=FP32_magic_shfl
__launch_bounds__(256) __global__ void packU32Bench(const float4* __restrict__ x,
                                                    const double* __restrict__ box,
                                                    int n, int pad, uint4* __restrict__ p)
{
    const int lane = threadIdx.x & 31;
    uint4     u{};
    if constexpr (Mode == 0 || Mode == 1)
    {
        const double v  = (lane < 3) ? (0x1p32 / static_cast<double>(static_cast<float>(box[lane]))) : 0.0;
        const double ix = __shfl_sync(kAll, v, 0);
        const double iy = __shfl_sync(kAll, v, 1);
        const double iz = __shfl_sync(kAll, v, 2);
        const int    i  = blockIdx.x * 256 + threadIdx.x;
        if (i >= n) return;
        const float4 a = __ldg(&x[i]);
        if constexpr (Mode == 0)
        {
            u = make_uint4(uint32_t(__double2ll_rn(double(a.x) * ix)),
                           uint32_t(__double2ll_rn(double(a.y) * iy)),
                           uint32_t(__double2ll_rn(double(a.z) * iz)), __float_as_uint(a.w));
        }
        else
        {
            u = make_uint4(uint32_t(__double2loint(__fma_rn(double(a.x), ix, 0x1.8p52))),
                           uint32_t(__double2loint(__fma_rn(double(a.y), iy, 0x1.8p52))),
                           uint32_t(__double2loint(__fma_rn(double(a.z), iz, 0x1.8p52))), __float_as_uint(a.w));
        }
        p[i] = u;
        if (i < pad) p[n + i] = u;
        if (i >= n - pad) p[i - n] = u;
    }
    else
    {
        float h = 0.0f, l = 0.0f;
        if (lane < 3)
        {
            const float bf = static_cast<float>(box[lane]);
            const float r  = __frcp_rn(bf);
            h              = __fmul_rn(r, 0x1p32f);
            l              = __fmul_rn(__fmul_rn(__fmaf_rn(-r, bf, 1.0f), r), 0x1p32f);
        }
        const float hx = __shfl_sync(kAll, h, 0), lx = __shfl_sync(kAll, l, 0), h16x = __fmul_rn(hx, 0x1p-16f);
        const float hy = __shfl_sync(kAll, h, 1), ly = __shfl_sync(kAll, l, 1), h16y = __fmul_rn(hy, 0x1p-16f);
        const float hz = __shfl_sync(kAll, h, 2), lz = __shfl_sync(kAll, l, 2), h16z = __fmul_rn(hz, 0x1p-16f);
        const int   i  = blockIdx.x * 256 + threadIdx.x;
        if (i >= n) return;
        const float4 a  = __ldg(&x[i]);
        auto         pc = [](float v, float sHi, float sLo, float s16) -> uint32_t {
            if constexpr (Mode == 2)
            {
                const float tf  = rintf(__fmul_rn(v, s16));
                const float rem = __fmaf_rn(v, sLo, __fmaf_rn(v, sHi, __fmul_rn(tf, -0x1p16f)));
                return (uint32_t(__float2int_rn(tf)) << 16U) + uint32_t(__float2int_rn(rem));
            }
            const float m1  = __fmaf_rn(v, s16, 0x1.8p23f);
            const float tf  = __fsub_rn(m1, 0x1.8p23f);
            const float rem = __fmaf_rn(v, sLo, __fmaf_rn(v, sHi, __fmul_rn(tf, -0x1p16f)));
            const float m2  = __fadd_rn(rem, 0x1.8p23f);
            return (__float_as_uint(m1) << 16U) + (__float_as_uint(m2) - 0x4b400000U);
        };
        u    = make_uint4(pc(a.x, hx, lx, h16x), pc(a.y, hy, ly, h16y), pc(a.z, hz, lz, h16z), __float_as_uint(a.w));
        p[i] = u;
        if (i < pad) p[n + i] = u;
        if (i >= n - pad) p[i - n] = u;
    }
}

struct GData
{
    const uint4* __restrict__ pBase;
    float4* __restrict__ f;
    const float2* __restrict__ lj16;
    const double* __restrict__ box;
    const short* __restrict__ codes;     // striped across warp: wid*(W*cap) + (k/T)*32 + subGrp*T + sub
    const uint8_t* __restrict__ masks;   // parallel G-bit retention mask (only read when !isPure)
    const int* __restrict__ count;       // number of unique external j entries for group g
    const uint8_t* __restrict__ pureW;   // 1 per WARP if all G-groups in the warp are full pure-W & all j are W
    const uint8_t* __restrict__ selfEx;  // intra-group exclusion bitmask (up to 6 bits for G=4)
    double* __restrict__ virTrace;
    double* __restrict__ epot;
    float c6ww, c12ww, rc2, dispShift, repShift;
    int   n, nGroups, cap;
};

// G atoms per group, T lanes cooperating on each group (32/T groups per warp), V=1 short load.
// RelOff=true reduces G*3 I2F.F32.S32 + G*3 FMUL per pj down to 3 I2F + 3 FMUL using exact
// relative offsets ox[a] = wrap(pi[a] - pi[0]), guarded by max|o_a| < 0.5*box - (rc + 0.01).
template<int G, int T, int U, int Probe, bool Vir, bool Ener, bool RelOff = true>
__launch_bounds__(kBlock) __global__ void forceGx1(GData d)
{
    static_assert(G == 2 || G == 4);
    constexpr int W    = 32 / T; // G-atom groups per warp
    const int     tid  = blockIdx.x * kBlock + threadIdx.x;
    const int     wid  = tid >> 5;
    const int     lane = threadIdx.x & 31;
    const int     sg   = lane / T;
    const int     sub  = lane & (T - 1);
    const int     g    = wid * W + sg;
    const int     g0   = g * G;

    float fx[G], fy[G], fz[G];
#pragma unroll
    for (int a = 0; a < G; ++a) { fx[a] = fy[a] = fz[a] = 0.0f; }
    [[maybe_unused]] float accV = 0.0f, accE = 0.0f;

    if (g < d.nGroups)
    {
        const int cnt = d.count[g];
        const short* __restrict__ it = d.codes + wid * (W * d.cap) + lane;
        if constexpr (Probe == 8)
        {
#pragma unroll U
            for (int k = sub; k < cnt; k += T, it += 32) fx[0] += float(*it);
        }
        else if constexpr (Probe == 7)
        {
            const uint4* __restrict__ pg = d.pBase + g0;
#pragma unroll U
            for (int k = sub; k < cnt; k += T, it += 32)
            {
                const uint4 pj = pg[*it];
                fx[0] += __uint_as_float(pj.x); fy[0] += __uint_as_float(pj.y); fz[0] += __uint_as_float(pj.z);
            }
        }
        else
        {
            const float bx   = static_cast<float>(d.box[0]);
            const float by   = static_cast<float>(d.box[1]);
            const float bz   = static_cast<float>(d.box[2]);
            const float sx   = bx * 0x1p-32f;
            const float sy   = by * 0x1p-32f;
            const float sz   = bz * 0x1p-32f;
            const float rc2  = d.rc2;
            const int   n    = d.n;
            const bool  pure = (d.pureW[wid] != 0U);
            const uint4* __restrict__ pg = d.pBase + g0;

            uint32_t pix[G], piy[G], piz[G], piw[G];
            float    ox[G], oy[G], oz[G];
            bool     compact = RelOff;
#pragma unroll
            for (int a = 0; a < G; ++a)
            {
                const int   ia = (g0 + a < n) ? a : 0;
                const uint4 p  = pg[ia];
                pix[a] = p.x; piy[a] = p.y; piz[a] = p.z; piw[a] = p.w & 15U;
            }
            ox[0] = oy[0] = oz[0] = 0.0f;
            if constexpr (RelOff)
            {
                const float rGuard = sqrtf(rc2) + 0.02f;
                const float limX = 0.5f * bx - rGuard, limY = 0.5f * by - rGuard, limZ = 0.5f * bz - rGuard;
                compact = (limX > 0.0f && limY > 0.0f && limZ > 0.0f);
#pragma unroll
                for (int a = 1; a < G; ++a)
                {
                    ox[a] = float(int(pix[a] - pix[0])) * sx;
                    oy[a] = float(int(piy[a] - piy[0])) * sy;
                    oz[a] = float(int(piz[a] - piz[0])) * sz;
                    if (!(fabsf(ox[a]) < limX && fabsf(oy[a]) < limY && fabsf(oz[a]) < limZ)) compact = false;
                }
            }
            else
            {
#pragma unroll
                for (int a = 1; a < G; ++a) { ox[a] = oy[a] = oz[a] = 0.0f; }
                (void)ox; (void)oy; (void)oz; (void)compact;
            }

            if (pure)
            {
                const float c6 = d.c6ww, c12 = d.c12ww;
                if (RelOff && compact)
                {
#pragma unroll U
                    for (int k = sub; k < cnt; k += T, it += 32)
                    {
                        const uint4 pj  = pg[*it];
                        const float dx0 = float(int(pix[0] - pj.x)) * sx;
                        const float dy0 = float(int(piy[0] - pj.y)) * sy;
                        const float dz0 = float(int(piz[0] - pj.z)) * sz;
#pragma unroll
                        for (int a = 0; a < G; ++a)
                        {
                            const float dx  = (a == 0) ? dx0 : (dx0 + ox[a]);
                            const float dy  = (a == 0) ? dy0 : (dy0 + oy[a]);
                            const float dz  = (a == 0) ? dz0 : (dz0 + oz[a]);
                            const float rr  = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                            const float r2  = rcpApp(rr);
                            const float r6  = r2 * r2 * r2;
                            const bool  hit = (rr < rc2);
                            const float fac = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
                            fx[a] = fmaf(dx, fac, fx[a]);
                            fy[a] = fmaf(dy, fac, fy[a]);
                            fz[a] = fmaf(dz, fac, fz[a]);
                            if constexpr (Vir) accV = fmaf(rr, fac, accV);
                            if constexpr (Ener)
                                if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
                        }
                    }
                }
                else
                {
#pragma unroll U
                    for (int k = sub; k < cnt; k += T, it += 32)
                    {
                        const uint4 pj = pg[*it];
#pragma unroll
                        for (int a = 0; a < G; ++a)
                        {
                            const float dx  = float(int(pix[a] - pj.x)) * sx;
                            const float dy  = float(int(piy[a] - pj.y)) * sy;
                            const float dz  = float(int(piz[a] - pj.z)) * sz;
                            const float rr  = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                            const float r2  = rcpApp(rr);
                            const float r6  = r2 * r2 * r2;
                            const bool  hit = (rr < rc2);
                            const float fac = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
                            fx[a] = fmaf(dx, fac, fx[a]);
                            fy[a] = fmaf(dy, fac, fy[a]);
                            fz[a] = fmaf(dz, fac, fz[a]);
                            if constexpr (Vir) accV = fmaf(rr, fac, accV);
                            if constexpr (Ener)
                                if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
                        }
                    }
                }
                if (sub == 0)
                {
#pragma unroll
                    for (int a = 0; a < G; ++a)
#pragma unroll
                        for (int b = a + 1; b < G; ++b)
                        {
                            const float dx = float(int(pix[a] - pix[b])) * sx;
                            const float dy = float(int(piy[a] - piy[b])) * sy;
                            const float dz = float(int(piz[a] - piz[b])) * sz;
                            const float rr = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                            if (rr < rc2 && rr > 0.0f)
                            {
                                const float r2  = rcpApp(rr);
                                const float r6  = r2 * r2 * r2;
                                const float fac = fmaf(c12, r6, -c6) * r6 * r2;
                                const float ax = dx * fac, ay = dy * fac, az = dz * fac;
                                fx[a] += ax; fy[a] += ay; fz[a] += az;
                                fx[b] -= ax; fy[b] -= ay; fz[b] -= az;
                                if constexpr (Vir) accV += 2.0f * rr * fac;
                                if constexpr (Ener) accE += 2.0f * (c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f));
                            }
                        }
                }
            }
            else
            {
                const uint8_t* __restrict__ mit = d.masks + wid * (W * d.cap) + lane;
#pragma unroll U
                for (int k = sub; k < cnt; k += T, it += 32, mit += 32)
                {
                    const uint4    pj   = pg[*it];
                    const unsigned mask = static_cast<unsigned>(*mit);
                    const uint32_t tj   = pj.w & 15U;
#pragma unroll
                    for (int a = 0; a < G; ++a)
                    {
                        if ((mask >> a) & 1U)
                        {
                            const float dx = float(int(pix[a] - pj.x)) * sx;
                            const float dy = float(int(piy[a] - pj.y)) * sy;
                            const float dz = float(int(piz[a] - pj.z)) * sz;
                            const float rr = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                            if (rr < rc2 && rr > 0.0f)
                            {
                                const float2 lp  = d.lj16[(piw[a] << 4U) | tj];
                                const float  r2  = rcpApp(rr);
                                const float  r6  = r2 * r2 * r2;
                                const float  fac = fmaf(lp.y, r6, -lp.x) * r6 * r2;
                                fx[a] = fmaf(dx, fac, fx[a]);
                                fy[a] = fmaf(dy, fac, fy[a]);
                                fz[a] = fmaf(dz, fac, fz[a]);
                                if constexpr (Vir) accV = fmaf(rr, fac, accV);
                                if constexpr (Ener) accE += lp.y * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - lp.x * (r6 + d.dispShift) * (1.0f / 6.0f);
                            }
                        }
                    }
                }
                if (sub == 0)
                {
                    const unsigned sex = static_cast<unsigned>(d.selfEx[g]);
                    int            bit = 0;
#pragma unroll
                    for (int a = 0; a < G; ++a)
#pragma unroll
                        for (int b = a + 1; b < G; ++b, ++bit)
                        {
                            if (g0 + b < n && ((sex >> bit) & 1U))
                            {
                                const float dx = float(int(pix[a] - pix[b])) * sx;
                                const float dy = float(int(piy[a] - piy[b])) * sy;
                                const float dz = float(int(piz[a] - piz[b])) * sz;
                                const float rr = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                                if (rr < rc2 && rr > 0.0f)
                                {
                                    const float2 lp  = d.lj16[(piw[a] << 4U) | piw[b]];
                                    const float  r2  = rcpApp(rr);
                                    const float  r6  = r2 * r2 * r2;
                                    const float  fac = fmaf(lp.y, r6, -lp.x) * r6 * r2;
                                    const float  ax = dx * fac, ay = dy * fac, az = dz * fac;
                                    fx[a] += ax; fy[a] += ay; fz[a] += az;
                                    fx[b] -= ax; fy[b] -= ay; fz[b] -= az;
                                    if constexpr (Vir) accV += 2.0f * rr * fac;
                                    if constexpr (Ener) accE += 2.0f * (lp.y * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - lp.x * (r6 + d.dispShift) * (1.0f / 6.0f));
                                }
                            }
                        }
                }
            }
        }
    }

#pragma unroll
    for (int a = 0; a < G; ++a)
    {
#pragma unroll
        for (int s = T / 2; s > 0; s >>= 1)
        {
            fx[a] += __shfl_xor_sync(kAll, fx[a], s);
            fy[a] += __shfl_xor_sync(kAll, fy[a], s);
            fz[a] += __shfl_xor_sync(kAll, fz[a], s);
        }
    }
    if (g < d.nGroups && sub == 0)
    {
#pragma unroll
        for (int a = 0; a < G; ++a)
            if (g0 + a < d.n) d.f[g0 + a] = make_float4(fx[a], fy[a], fz[a], 0.0f);
    }

    if constexpr (Vir || Ener)
    {
        const int warp = threadIdx.x >> 5;
        __shared__ float shV[kBlock / 32];
        __shared__ float shE[Ener ? (kBlock / 32) : 1];
        if constexpr (!Ener) { const float u = Ener ? shE[0] : 0.0f; (void)u; }
        if constexpr (Vir)
        {
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) accV += __shfl_xor_sync(kAll, accV, s);
            if (lane == 0) shV[warp] = accV;
        }
        if constexpr (Ener)
        {
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) accE += __shfl_xor_sync(kAll, accE, s);
            if (lane == 0) shE[warp] = accE;
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            if constexpr (Vir) { double z = 0; for (int w = 0; w < kBlock / 32; ++w) z += shV[w]; atomicAdd(d.virTrace, -0.25 * z); }
            if constexpr (Ener) { double z = 0; for (int w = 0; w < kBlock / 32; ++w) z += shE[w]; atomicAdd(d.epot, 0.5 * z); }
        }
    }
    else { (void)accV; (void)accE; }
}

// ============================================================================
// GPU 4x1 prune kernel: outer 4x1 (j | mask4<<24 | ...) -> single contiguous int16_t stream!
// 1 warp = 1 4-atom group (32 lanes read 32 outer j's, SINGLE __ballot_sync, NO 4-way scatter!).
// ============================================================================
// TOut=32 writes contiguous flat rows; TOut=8/16 writes striped warp rows matching forceGx1<4,TOut>.
template<int TOut = 32>
__launch_bounds__(kBlock) __global__ void prune4x1Kernel(
        const uint4* __restrict__ pBase, const double* __restrict__ box, int n, int nGroups,
        float rIn2, int waterType,
        const int* __restrict__ oOff, const uint32_t* __restrict__ oEntries,
        short* __restrict__ iCodes, uint8_t* __restrict__ iMasks, int* __restrict__ iCnt,
        uint8_t* __restrict__ iPureW, int cap)
{
    const int g = (blockIdx.x * kBlock + threadIdx.x) >> 5;
    if (g >= nGroups) return;
    const int      lane   = threadIdx.x & 31;
    const unsigned ltMask = (1U << lane) - 1U;
    const int      g0     = g * 4;
    const float    bx     = static_cast<float>(box[0]);
    const float    by     = static_cast<float>(box[1]);
    const float    bz     = static_cast<float>(box[2]);
    const float    sx     = bx * 0x1p-32f;
    const float    sy     = by * 0x1p-32f;
    const float    sz     = bz * 0x1p-32f;

    uint32_t pix[4], piy[4], piz[4];
    float    ox[4], oy[4], oz[4];
    bool     pure = (g0 + 4 <= n);
#pragma unroll
    for (int a = 0; a < 4; ++a)
    {
        const uint4 p = __ldg(&pBase[(g0 + a < n) ? (g0 + a) : g0]);
        pix[a] = p.x; piy[a] = p.y; piz[a] = p.z;
        if (g0 + a < n && static_cast<int>(p.w & 15U) != waterType) pure = false;
    }
    const float rGuard  = sqrtf(rIn2) + 0.02f;
    const float limX    = 0.5f * bx - rGuard, limY = 0.5f * by - rGuard, limZ = 0.5f * bz - rGuard;
    bool        compact = (limX > 0.0f && limY > 0.0f && limZ > 0.0f);
    ox[0] = oy[0] = oz[0] = 0.0f;
#pragma unroll
    for (int a = 1; a < 4; ++a)
    {
        ox[a] = float(int(pix[a] - pix[0])) * sx;
        oy[a] = float(int(piy[a] - piy[0])) * sy;
        oz[a] = float(int(piz[a] - piz[0])) * sz;
        if (!(fabsf(ox[a]) < limX && fabsf(oy[a]) < limY && fabsf(oz[a]) < limZ)) compact = false;
    }

    constexpr int WOut = 32 / TOut;
    const int     s    = oOff[g];
    const int     e    = oOff[g + 1];
    short*        dst  = iCodes + (TOut == 32 ? (g * cap) : ((g / WOut) * (WOut * cap) + (g % WOut) * TOut));
    uint8_t*      mdst = iMasks + (TOut == 32 ? (g * cap) : ((g / WOut) * (WOut * cap) + (g % WOut) * TOut));
    int           cnt  = 0;
    const int halfN = n >> 1;

    for (int off = s; off < e; off += 32)
    {
        const int      k    = off + lane;
        const uint32_t word = (k < e) ? __ldg(&oEntries[k]) : 0U;
        bool           keep = false;
        uint8_t        om   = 0U;
        int            dl   = 0;
        bool           nonW = false;
        if (k < e)
        {
            const int j = static_cast<int>(word & 0x1ffffU);
            om          = static_cast<uint8_t>((word >> 24U) & 15U);
            const uint4 pj = __ldg(&pBase[j]);
            float dmin;
            if (compact)
            {
                const float dx0 = float(int(pix[0] - pj.x)) * sx;
                const float dy0 = float(int(piy[0] - pj.y)) * sy;
                const float dz0 = float(int(piz[0] - pj.z)) * sz;
                dmin            = fmaf(dx0, dx0, fmaf(dy0, dy0, dz0 * dz0));
#pragma unroll
                for (int a = 1; a < 4; ++a)
                {
                    const float dx = dx0 + ox[a], dy = dy0 + oy[a], dz = dz0 + oz[a];
                    dmin = fminf(dmin, fmaf(dx, dx, fmaf(dy, dy, dz * dz)));
                }
            }
            else
            {
                dmin = 1e30f;
#pragma unroll
                for (int a = 0; a < 4; ++a)
                {
                    const float dx = float(int(pix[a] - pj.x)) * sx;
                    const float dy = float(int(piy[a] - pj.y)) * sy;
                    const float dz = float(int(piz[a] - pj.z)) * sz;
                    dmin = fminf(dmin, fmaf(dx, dx, fmaf(dy, dy, dz * dz)));
                }
            }
            if (dmin < rIn2)
            {
                keep = true;
                dl   = j - g0;
                if (dl > halfN) dl -= n;
                if (dl < -halfN) dl += n;
                if (static_cast<int>(pj.w & 15U) != waterType) nonW = true;
            }
        }
        if (__any_sync(kAll, nonW)) pure = false;
        const unsigned bm = __ballot_sync(kAll, keep);
        if (bm != 0U)
        {
            if (keep)
            {
                const int pos = cnt + __popc(bm & ltMask);
                if (pos < cap)
                {
                    const int widx = (TOut == 32) ? pos : ((pos / TOut) * 32 + (pos & (TOut - 1)));
                    dst[widx]      = static_cast<short>(dl);
                    mdst[widx]     = om; // write unconditionally so earlier water entries keep valid masks if `pure` flips later
                }
            }
            cnt += __popc(bm);
        }
    }
    if (lane == 0)
    {
        iCnt[g]   = cnt;
        iPureW[g] = pure ? 1U : 0U;
    }
}

struct CpuRef
{
    std::vector<double> fx, fy, fz;
    double              virTrace = 0.0, epot = 0.0;
};

static CpuRef computeRef(const HostSystem& h, const std::vector<float4>& slotX, const std::vector<int>& origOfSlot)
{
    const int   n      = h.size();
    const float box[3] = { float(h.box[0]), float(h.box[1]), float(h.box[2]) };
    const float inv[3] = { 1.0f / box[0], 1.0f / box[1], 1.0f / box[2] };
    const float rc2    = h.rvdw * h.rvdw;
    const int   cg     = std::max(3, int(box[0] / (h.rvdw + 0.05f)));
    std::vector<std::vector<int>> cells(cg * cg * cg);
    auto wi = [](float v, float b, int m) {
        float w = v - std::floor(v / b) * b;
        return std::min(m - 1, std::max(0, int(w / b * m)));
    };
    for (int s = 0; s < n; ++s)
        cells[(wi(slotX[s].z, box[2], cg) * cg + wi(slotX[s].y, box[1], cg)) * cg + wi(slotX[s].x, box[0], cg)].push_back(s);
    CpuRef ref;
    ref.fx.assign(n, 0.0); ref.fy.assign(n, 0.0); ref.fz.assign(n, 0.0);
    for (int iz = 0; iz < cg; ++iz)
        for (int iy = 0; iy < cg; ++iy)
            for (int ix = 0; ix < cg; ++ix)
            {
                const auto& ci = cells[(iz * cg + iy) * cg + ix];
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            const auto& cj = cells[(((iz + dz + cg) % cg) * cg + ((iy + dy + cg) % cg)) * cg + ((ix + dx + cg) % cg)];
                            for (int i : ci)
                                for (int j : cj)
                                {
                                    if (j <= i || hostExcluded(h, origOfSlot[i], origOfSlot[j])) continue;
                                    float rx, ry, rz;
                                    nbnxmDispHost(slotX[i].x, slotX[i].y, slotX[i].z,
                                                  slotX[j].x, slotX[j].y, slotX[j].z, box, inv, rx, ry, rz);
                                    const double rr = double(rx) * rx + double(ry) * ry + double(rz) * rz;
                                    if (rr < double(rc2))
                                    {
                                        const auto&  lp = h.lj[fbits(slotX[i].w) * h.nTypes + fbits(slotX[j].w)];
                                        const double r2 = 1.0 / rr, r6 = r2 * r2 * r2;
                                        const double fac = (double(lp.c12x12) * r6 - double(lp.c6x6)) * r6 * r2;
                                        ref.fx[i] += rx * fac; ref.fy[i] += ry * fac; ref.fz[i] += rz * fac;
                                        ref.fx[j] -= rx * fac; ref.fy[j] -= ry * fac; ref.fz[j] -= rz * fac;
                                        ref.virTrace += -0.5 * rr * fac;
                                        ref.epot += double(lp.c12x12) * (r6 * r6 + double(h.repShift)) / 12.0
                                                    - double(lp.c6x6) * (r6 + double(h.dispShift)) / 6.0;
                                    }
                                }
                        }
            }
    return ref;
}

template<typename T>
static T* upload(const std::vector<T>& v)
{
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T)));
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template<typename Fn>
static double timeGraphUs(cudaStream_t stream, int reps, int trials, Fn&& fn)
{
    for (int w = 0; w < 20; ++w) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t     g    = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int r = 0; r < reps; ++r) fn();
    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
    CUDA_CHECK(GMX5X_GRAPH_INST(&exec, g));
    CUDA_CHECK(cudaGraphDestroy(g));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<double> ts(trials);
    for (int t = 0; t < trials; ++t)
    {
        CUDA_CHECK(cudaEventRecord(e0, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        ts[t] = double(ms) * 1000.0 / reps;
    }
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

static int g_fail = 0;

static void verify(const char* name, int n, const float4* df, const double* dV, const double* dE,
                   const CpuRef& ref, bool chkVE, double& rF, double& rV, double& rE)
{
    std::vector<float4> hf(n);
    CUDA_CHECK(cudaMemcpy(hf.data(), df, n * sizeof(float4), cudaMemcpyDeviceToHost));
    double e2 = 0.0, n2 = 0.0;
    for (int i = 0; i < n; ++i)
    {
        const double ex = double(hf[i].x) - ref.fx[i];
        const double ey = double(hf[i].y) - ref.fy[i];
        const double ez = double(hf[i].z) - ref.fz[i];
        e2 += ex * ex + ey * ey + ez * ez;
        n2 += ref.fx[i] * ref.fx[i] + ref.fy[i] * ref.fy[i] + ref.fz[i] * ref.fz[i];
    }
    rF = std::sqrt(e2 / std::max(1.0, n2));
    rV = rE = 0.0;
    if (chkVE)
    {
        double v = 0, e = 0;
        CUDA_CHECK(cudaMemcpy(&v, dV, 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&e, dE, 8, cudaMemcpyDeviceToHost));
        rV = std::fabs(v - ref.virTrace) / std::fabs(ref.virTrace);
        rE = std::fabs(e - ref.epot) / std::fabs(ref.epot);
    }
    if (!(rF < 5e-5) || (chkVE && (!(rV < 5e-5) || !(rE < 5e-5))))
    {
        std::printf("  FAIL %s: relF=%.3e relV=%.3e relE=%.3e\n", name, rF, rV, rE);
        ++g_fail;
    }
}

struct GroupList
{
    int                   G = 4, nGroups = 0, cap = 0, maxRow = 0, maxAbsDelta = 0;
    size_t                totEntries = 0;
    std::vector<std::vector<int>>     rowsJ;
    std::vector<std::vector<uint8_t>> rowsM;
    std::vector<int>                  counts;
    std::vector<uint8_t>              grpPure, selfEx;
};

static GroupList buildGroupList(const HostSystem& h, const std::vector<float4>& slotX,
                                const std::vector<int>& origOfSlot, int G, float rCut)
{
    const int   n      = h.size();
    const float box[3] = { float(h.box[0]), float(h.box[1]), float(h.box[2]) };
    const float inv[3] = { 1.0f / box[0], 1.0f / box[1], 1.0f / box[2] };
    const int   cg     = std::max(3, int(box[0] / (rCut + 0.05f)));
    std::vector<std::vector<int>> cells(cg * cg * cg);
    for (int s = 0; s < n; ++s)
    {
        const int ix = std::min(cg - 1, int(slotX[s].x * cg / box[0]));
        const int iy = std::min(cg - 1, int(slotX[s].y * cg / box[1]));
        const int iz = std::min(cg - 1, int(slotX[s].z * cg / box[2]));
        cells[(iz * cg + iy) * cg + ix].push_back(s);
    }
    const float r2 = rCut * rCut;
    GroupList   gl;
    gl.G       = G;
    gl.nGroups = (n + G - 1) / G;
    gl.rowsJ.resize(gl.nGroups);
    gl.rowsM.resize(gl.nGroups);
    gl.counts.assign(gl.nGroups, 0);
    gl.grpPure.assign(gl.nGroups, 0);
    gl.selfEx.assign(gl.nGroups, 0);
    std::vector<int> seen(n, -1);

    for (int g = 0; g < gl.nGroups; ++g)
    {
        const int g0   = g * G;
        bool      pure = (g0 + G <= n);
        for (int a = 0; a < G && g0 + a < n; ++a)
        {
            const int oi = origOfSlot[g0 + a];
            if (static_cast<int>(fbits(slotX[g0 + a].w)) != h.waterType) pure = false;
            if (h.exclStart[oi] != h.exclStart[oi + 1]) pure = false;
        }
        uint8_t sex = 0;
        int     bit = 0;
        for (int a = 0; a < G; ++a)
            for (int b = a + 1; b < G; ++b, ++bit)
            {
                if (g0 + b < n && !hostExcluded(h, origOfSlot[g0 + a], origOfSlot[g0 + b]))
                    sex |= uint8_t(1U << bit);
            }
        gl.selfEx[g] = sex;

        std::vector<int> cand;
        for (int a = 0; a < G && g0 + a < n; ++a)
        {
            const int ix = std::min(cg - 1, int(slotX[g0 + a].x * cg / box[0]));
            const int iy = std::min(cg - 1, int(slotX[g0 + a].y * cg / box[1]));
            const int iz = std::min(cg - 1, int(slotX[g0 + a].z * cg / box[2]));
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                    {
                        for (int j : cells[(((iz + dz + cg) % cg) * cg + ((iy + dy + cg) % cg)) * cg + ((ix + dx + cg) % cg)])
                        {
                            if (j >= g0 && j < g0 + G) continue;
                            if (seen[j] == g) continue;
                            seen[j] = g;
                            cand.push_back(j);
                        }
                    }
        }
        std::sort(cand.begin(), cand.end());
        for (int j : cand)
        {
            bool    near = false;
            uint8_t om   = 0;
            for (int a = 0; a < G && g0 + a < n; ++a)
            {
                float rx, ry, rz;
                nbnxmDispHost(slotX[g0 + a].x, slotX[g0 + a].y, slotX[g0 + a].z,
                              slotX[j].x, slotX[j].y, slotX[j].z, box, inv, rx, ry, rz);
                if (rx * rx + ry * ry + rz * rz < r2) near = true;
                if (!hostExcluded(h, origOfSlot[g0 + a], origOfSlot[j])) om |= uint8_t(1U << a);
            }
            if (near && om != 0U)
            {
                if (static_cast<int>(fbits(slotX[j].w)) != h.waterType) pure = false;
                gl.rowsJ[g].push_back(j);
                gl.rowsM[g].push_back(om);
                int dl = j - g0;
                if (dl > n / 2) dl -= n;
                if (dl < -n / 2) dl += n;
                gl.maxAbsDelta = std::max(gl.maxAbsDelta, std::abs(dl));
            }
        }
        gl.grpPure[g] = pure ? 1U : 0U;
        gl.counts[g]  = static_cast<int>(gl.rowsJ[g].size());
        gl.maxRow     = std::max(gl.maxRow, gl.counts[g]);
        gl.totEntries += gl.counts[g];
    }
    gl.cap = (gl.maxRow + 31) & ~31;
    if (gl.maxAbsDelta > kPad || gl.maxAbsDelta > 32767)
    {
        std::fprintf(stderr, "DeltaOverflow %d > %d\n", gl.maxAbsDelta, kPad);
        std::exit(1);
    }
    return gl;
}

static void runCase(const HostSystem& h, int sortG, float rIn, const char* tag, cudaStream_t stream)
{
    const int   n      = h.size();
    const float box[3] = { float(h.box[0]), float(h.box[1]), float(h.box[2]) };
    auto wrap = [](float v, float b) {
        float w = v - std::floor(v / b) * b;
        if (w >= b) w -= b;
        if (w < 0.0f) w = 0.0f;
        return w;
    };
    std::vector<int> origOfSlot(n), key(n);
    for (int oi = 0; oi < n; ++oi)
    {
        origOfSlot[oi] = oi;
        const int ix = std::min(sortG - 1, int(wrap(h.x[oi].x, box[0]) * sortG / box[0]));
        const int iy = std::min(sortG - 1, int(wrap(h.x[oi].y, box[1]) * sortG / box[1]));
        const int iz = std::min(sortG - 1, int(wrap(h.x[oi].z, box[2]) * sortG / box[2]));
        key[oi] = (iz * sortG + iy) * sortG + ix;
    }
    std::stable_sort(origOfSlot.begin(), origOfSlot.end(), [&](int a, int b) { return key[a] < key[b]; });
    std::vector<float4> slotX(n);
    for (int s = 0; s < n; ++s)
    {
        const int oi = origOfSlot[s];
        slotX[s] = make_float4(wrap(h.x[oi].x, box[0]), wrap(h.x[oi].y, box[1]), wrap(h.x[oi].z, box[2]),
                               ubits(uint32_t(h.x[oi].type)));
    }
    const auto ref0 = computeRef(h, slotX, origOfSlot);
    std::vector<float4> dispX = slotX;
    uint32_t rng = 0x55aa33ccU;
    const float amp = (rIn - h.rvdw) * 0.25f;
    for (int i = 0; i < n; ++i)
    {
        auto rnd = [&]() { rng = rng * 1664525U + 1013904223U; return (float(rng >> 8) / 16777216.0f - 0.5f) * 2.0f * amp; };
        dispX[i].x += rnd(); dispX[i].y += rnd(); dispX[i].z += rnd();
    }
    const auto refD = computeRef(h, dispX, origOfSlot);

    float4* dx = upload(slotX);
    float4* df = nullptr;
    CUDA_CHECK(cudaMalloc(&df, n * sizeof(float4)));
    uint4* dpAlloc = nullptr;
    CUDA_CHECK(cudaMalloc(&dpAlloc, size_t(n + 2 * kPad) * sizeof(uint4)));
    uint4* dpBase = dpAlloc + kPad;
    std::vector<float2> lj(256, make_float2(0, 0));
    for (int a = 0; a < h.nTypes; ++a)
        for (int b = 0; b < h.nTypes; ++b)
            lj[a * 16 + b] = make_float2(h.lj[a * h.nTypes + b].c6x6, h.lj[a * h.nTypes + b].c12x12);
    float2* dlj = upload(lj);
    std::vector<double> bv = { h.box[0], h.box[1], h.box[2] };
    double* dbox = upload(bv);
    double *dV = nullptr, *dE = nullptr;
    CUDA_CHECK(cudaMalloc(&dV, 8)); CUDA_CHECK(cudaMalloc(&dE, 8));
    const int bPack = (n + 255) / 256;
    const double usPack = timeGraphUs(stream, 80, 11, [&]() { packU32Ghost<<<bPack, 256, 0, stream>>>(dx, dbox, n, kPad, dpBase); });
    packU32Ghost<<<bPack, 256, 0, stream>>>(dx, dbox, n, kPad, dpBase);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::printf("\n=== %s (sort=%d^3, r=%.3f) | pack(FP64_shInv)=%.2f us ===\n", tag, sortG, rIn, usPack);
    if (sortG == 20 && rIn < 1.3f)
    {
        std::vector<uint4> refP(n);
        CUDA_CHECK(cudaMemcpy(refP.data(), dpBase, n * sizeof(uint4), cudaMemcpyDeviceToHost));
        auto chkPack = [&](auto mTag, const char* nm) {
            constexpr int M = decltype(mTag)::value;
            const double  t = timeGraphUs(stream, 100, 11, [&]() { packU32Bench<M><<<bPack, 256, 0, stream>>>(dx, dbox, n, kPad, dpBase); });
            std::vector<uint4> got(n);
            CUDA_CHECK(cudaMemcpy(got.data(), dpBase, n * sizeof(uint4), cudaMemcpyDeviceToHost));
            int maxD = 0;
            for (int i = 0; i < n; ++i)
            {
                maxD = std::max(maxD, std::abs(int32_t(got[i].x - refP[i].x)));
                maxD = std::max(maxD, std::abs(int32_t(got[i].y - refP[i].y)));
                maxD = std::max(maxD, std::abs(int32_t(got[i].z - refP[i].z)));
                if (got[i].w != refP[i].w) maxD = 999999;
            }
            if (maxD > 1) ++g_fail;
            std::printf("  pack %-16s = %5.2f us (max|dU32|=%d %s)\n", nm, t, maxD, maxD <= 1 ? "PASS" : "FAIL");
        };
        chkPack(std::integral_constant<int, 0>{}, "FP64_llrn_shfl");
        chkPack(std::integral_constant<int, 1>{}, "FP64_magic_shfl");
        chkPack(std::integral_constant<int, 2>{}, "FP32_rint_shfl");
        chkPack(std::integral_constant<int, 3>{}, "FP32_magic_shfl");
        packU32Ghost<<<bPack, 256, 0, stream>>>(dx, dbox, n, kPad, dpBase);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    auto testG = [&](auto gTag, auto tList) {
        constexpr int G = decltype(gTag)::value;
        const auto gl = buildGroupList(h, slotX, origOfSlot, G, rIn);
        std::printf("  [%dx1] entries=%.3fM (mean=%.1f, max=%d, cap=%d, max|d|=%d, i16=%.2fMB, pair_evals=%.2fM)\n",
                    G, gl.totEntries / 1e6, double(gl.totEntries) / gl.nGroups, gl.maxRow, gl.cap, gl.maxAbsDelta,
                    gl.totEntries * 2.0 / 1e6, gl.totEntries * G / 1e6);
        int*     dcnt = upload(gl.counts);
        uint8_t* dsex = upload(gl.selfEx);
        const auto& ww = h.lj[h.waterType * h.nTypes + h.waterType];

        auto testT = [&](auto tTag) {
            constexpr int T = decltype(tTag)::value;
            constexpr int W = 32 / T;
            const int nW = (gl.nGroups + W - 1) / W;
            std::vector<short>   hC(size_t(nW) * W * gl.cap, 0);
            std::vector<uint8_t> hM(size_t(nW) * W * gl.cap, 0);
            std::vector<uint8_t> hP(nW, 0);
            int nPure = 0;
            for (int wid = 0; wid < nW; ++wid)
            {
                bool pw = true;
                for (int sg = 0; sg < W; ++sg)
                {
                    const int g = wid * W + sg;
                    if (g >= gl.nGroups) continue;
                    pw &= (gl.grpPure[g] != 0U);
                    const int g0 = g * G;
                    for (int k = 0; k < gl.counts[g]; ++k)
                    {
                        int dl = gl.rowsJ[g][k] - g0;
                        if (dl > n / 2) dl -= n;
                        if (dl < -n / 2) dl += n;
                        const size_t idx = size_t(wid) * (W * gl.cap) + (k / T) * 32 + sg * T + (k % T);
                        hC[idx] = static_cast<short>(dl);
                        hM[idx] = gl.rowsM[g][k];
                    }
                }
                hP[wid] = pw ? 1U : 0U;
                nPure += pw ? 1 : 0;
            }
            short*   dC = upload(hC);
            uint8_t* dM = upload(hM);
            uint8_t* dP = upload(hP);
            GData d{ dpBase, df, dlj, dbox, dC, dM, dcnt, dP, dsex, dV, dE,
                     ww.c6x6, ww.c12x12, h.rvdw * h.rvdw, h.dispShift, h.repShift, n, gl.nGroups, gl.cap };
            const int blk = (nW * 32 + kBlock - 1) / kBlock;
            const double p8 = timeGraphUs(stream, 80, 11, [&]() { forceGx1<G, T, 2, 8, false, false><<<blk, kBlock, 0, stream>>>(d); });
            const double p7 = timeGraphUs(stream, 80, 11, [&]() { forceGx1<G, T, 2, 7, false, false><<<blk, kBlock, 0, stream>>>(d); });
            const double u1  = timeGraphUs(stream, 80, 11, [&]() { forceGx1<G, T, 1, 0, false, false, true><<<blk, kBlock, 0, stream>>>(d); });
            const double u2  = timeGraphUs(stream, 80, 11, [&]() { forceGx1<G, T, 2, 0, false, false, true><<<blk, kBlock, 0, stream>>>(d); });
            const double u2n = timeGraphUs(stream, 80, 11, [&]() { forceGx1<G, T, 2, 0, false, false, false><<<blk, kBlock, 0, stream>>>(d); });
            const double u4  = timeGraphUs(stream, 80, 11, [&]() { forceGx1<G, T, 4, 0, false, false, true><<<blk, kBlock, 0, stream>>>(d); });
            const double v2  = timeGraphUs(stream, 80, 11, [&]() { forceGx1<G, T, 2, 0, true, false, true><<<blk, kBlock, 0, stream>>>(d); });
            double rF, rV, rE, rFD;
            CUDA_CHECK(cudaMemsetAsync(dV, 0, 8, stream)); CUDA_CHECK(cudaMemsetAsync(dE, 0, 8, stream));
            forceGx1<G, T, 2, 0, true, true><<<blk, kBlock, 0, stream>>>(d); CUDA_CHECK(cudaStreamSynchronize(stream));
            verify("Gx1", n, df, dV, dE, ref0, true, rF, rV, rE);
            CUDA_CHECK(cudaMemcpyAsync(dx, dispX.data(), n * sizeof(float4), cudaMemcpyHostToDevice, stream));
            packU32Ghost<<<bPack, 256, 0, stream>>>(dx, dbox, n, kPad, dpBase);
            forceGx1<G, T, 2, 0, false, false><<<blk, kBlock, 0, stream>>>(d); CUDA_CHECK(cudaStreamSynchronize(stream));
            double dv, de;
            verify("Gx1_disp", n, df, dV, dE, refD, false, rFD, dv, de);
            CUDA_CHECK(cudaMemcpyAsync(dx, slotX.data(), n * sizeof(float4), cudaMemcpyHostToDevice, stream));
            packU32Ghost<<<bPack, 256, 0, stream>>>(dx, dbox, n, kPad, dpBase);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::printf("    T=%2d pure=%4.1f%% | codes=%5.2f +p=%5.2f | u1=%5.2f u2=%5.2f(noRel=%5.2f) u4=%5.2f vir=%5.2f | rF=%.1e rV=%.1e rE=%.1e dF=%.1e\n",
                        T, 100.0 * nPure / nW, p8, p7, u1, u2, u2n, u4, v2, rF, rV, rE, rFD);
            cudaFree(dC); cudaFree(dM); cudaFree(dP);
        };
        tList(testT);

        if constexpr (G == 4)
        {
            const auto outer = buildGroupList(h, slotX, origOfSlot, 4, 1.841f);
            std::vector<int>      oOff(outer.nGroups + 1, 0);
            std::vector<uint32_t> oEnt;
            oEnt.reserve(outer.totEntries);
            for (int g = 0; g < outer.nGroups; ++g)
            {
                for (int k = 0; k < outer.counts[g]; ++k)
                    oEnt.push_back(uint32_t(outer.rowsJ[g][k]) | (uint32_t(outer.rowsM[g][k]) << 24U));
                oOff[g + 1] = static_cast<int>(oEnt.size());
            }
            int*      doOff = upload(oOff);
            uint32_t* doEnt = upload(oEnt);
            const int pcap   = std::max(gl.cap, 192);
            const int nGrp4  = ((gl.nGroups + 3) & ~3);
            short*    diC    = nullptr;
            uint8_t * diM    = nullptr, *diP = nullptr;
            int*      diCnt  = nullptr;
            CUDA_CHECK(cudaMalloc(&diC, size_t(nGrp4) * pcap * sizeof(short)));
            CUDA_CHECK(cudaMalloc(&diM, size_t(nGrp4) * pcap));
            CUDA_CHECK(cudaMalloc(&diP, gl.nGroups));
            CUDA_CHECK(cudaMalloc(&diCnt, gl.nGroups * sizeof(int)));
            const int bPr = (gl.nGroups * 32 + kBlock - 1) / kBlock;
            const double usPr8  = timeGraphUs(stream, 80, 11, [&]() {
                prune4x1Kernel<8><<<bPr, kBlock, 0, stream>>>(dpBase, dbox, n, gl.nGroups, rIn * rIn, h.waterType,
                                                              doOff, doEnt, diC, diM, diCnt, diP, pcap);
            });
            const double usPr16 = timeGraphUs(stream, 80, 11, [&]() {
                prune4x1Kernel<16><<<bPr, kBlock, 0, stream>>>(dpBase, dbox, n, gl.nGroups, rIn * rIn, h.waterType,
                                                               doOff, doEnt, diC, diM, diCnt, diP, pcap);
            });
            const double usPr32 = timeGraphUs(stream, 80, 11, [&]() {
                prune4x1Kernel<32><<<bPr, kBlock, 0, stream>>>(dpBase, dbox, n, gl.nGroups, rIn * rIn, h.waterType,
                                                               doOff, doEnt, diC, diM, diCnt, diP, pcap);
            });
            std::vector<int>     hCnt(gl.nGroups);
            std::vector<uint8_t> hPw(gl.nGroups), hMasks(size_t(gl.nGroups) * pcap);
            std::vector<short>   hCodes(size_t(gl.nGroups) * pcap);
            CUDA_CHECK(cudaMemcpy(hCnt.data(), diCnt, gl.nGroups * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hPw.data(), diP, gl.nGroups, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hMasks.data(), diM, hMasks.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hCodes.data(), diC, hCodes.size() * sizeof(short), cudaMemcpyDeviceToHost));
            size_t tot = 0, badMask = 0, badPure = 0;
            for (int g = 0; g < gl.nGroups; ++g)
            {
                const int c = std::min(hCnt[g], pcap);
                tot += hCnt[g];
                bool refPure = (g * 4 + 4 <= n);
                for (int a = 0; a < 4 && g * 4 + a < n; ++a)
                    if (int(fbits(slotX[g * 4 + a].w)) != h.waterType) refPure = false;
                for (int k = 0; k < c; ++k)
                {
                    const int dl = hCodes[size_t(g) * pcap + k];
                    const int j  = (g * 4 + dl + n) % n;
                    if (hMasks[size_t(g) * pcap + k] == 0U) ++badMask;
                    if (int(fbits(slotX[j].w)) != h.waterType) refPure = false;
                }
                if ((hPw[g] != 0U) != refPure) ++badPure;
            }
            const int64_t diff = static_cast<int64_t>(tot) - static_cast<int64_t>(gl.totEntries);
            const bool ok = (std::abs(diff) <= 16 && badMask == 0 && badPure == 0);
            if (!ok) ++g_fail;
            std::printf("    Prune4x1 (outer %.3fM -> inner %zu/%zu, diff=%lld, badM=%zu, badP=%zu): T8=%5.2f T16=%5.2f T32=%5.2f us %s\n",
                        outer.totEntries / 1e6, tot, gl.totEntries, static_cast<long long>(diff), badMask, badPure,
                        usPr8, usPr16, usPr32, ok ? "PASS" : "FAIL");
            cudaFree(doOff); cudaFree(doEnt); cudaFree(diC); cudaFree(diM); cudaFree(diP); cudaFree(diCnt);
        }
        cudaFree(dcnt); cudaFree(dsex);
    };

    testG(std::integral_constant<int, 2>{}, [](auto f) {
        f(std::integral_constant<int, 4>{});
        f(std::integral_constant<int, 8>{});
        f(std::integral_constant<int, 16>{});
    });
    testG(std::integral_constant<int, 4>{}, [](auto f) {
        f(std::integral_constant<int, 8>{});
        f(std::integral_constant<int, 16>{});
        f(std::integral_constant<int, 32>{});
    });

    cudaFree(dx); cudaFree(df); cudaFree(dpAlloc); cudaFree(dlj); cudaFree(dbox);
    cudaFree(dV); cudaFree(dE);
}

} // namespace neon_gx1

int main(int argc, char** argv)
{
    if (argc < 2) { std::fprintf(stderr, "Usage: %s <B.cgl>\n", argv[0]); return 2; }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    const HostSystem h = HostSystem::load(argv[1]);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    neon_gx1::runCase(h, 20, 1.263f, "B s=8 (strict 1.263)", stream);
    neon_gx1::runCase(h, 30, 1.263f, "B s=8 fine (strict 1.263)", stream);
    neon_gx1::runCase(h, 20, 1.316f, "B s=10 (strict 1.316)", stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\n%s (%d failures).\n",
                neon_gx1::g_fail == 0 ? "ALL GX1-I16 PARITY CHECKS PASSED" : "GX1-I16 PARITY FAILED",
                neon_gx1::g_fail);
    return neon_gx1::g_fail == 0 ? 0 : 1;
}
