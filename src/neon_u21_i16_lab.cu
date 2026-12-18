// Standalone sm_89 lab testing 2 orthogonal System B wins (strict outer=1.841 / inner=1.263):
//   1. U21 M-wrapped 64-bit uint2 (8 B) coordinates vs U32 128-bit uint4 (16 B) in 1x1 I16 NB:
//      Store (ux:21, uy:21, uz:22) = 64 bits modulo L/M where integer M = floor(L / (r_in+r_c+0.5))
//      (M=6 on B 20.06 nm -> step 1.59e-6 nm, FINER than FP32 ULP 1.91e-6 nm at 20 nm, exact PBC
//      since M is integer, anti-alias margin 2.243 - 1.266 = 0.977 nm = 18.6 sigma over s=10!).
//      Halves pBase (1.60 -> 0.72 MB at pad=11264), halves L1/L2 gather traffic (73.6 -> 36.8 MB),
//      packs 16 atoms per 128-B cache line (4 per 32-B sector). Mixed warps (~13%) read uint8 type[j].
//      Also compares V=1 short vs V=2 short2, Block=128 vs 256, and CTA swizzle pitch=660.
//   2. L2 update kernel store-BW variants:
//      - xOnly (V26 baseline: read x,v,f; write v,x)
//      - xPlusU32 (native28: + write uint4 p, pad=16384 or 11264)
//      - xPlusU21 (+ write uint2 p21, pad=11264)
//      - pU32Native (Anton fixed-point: read p,v,f; write v,p; update x only for 3.5% bonded atoms)
//      - pU32PostScale (postCouple when p is invariant under C-rescale: scale v + 3.5% bonded x only)
//      - xPlusU32PostScale (native28 postCouple: scale v,x + write uint4 p, pad=16384 or 11264)
//      - xPlusU21PostScale (scale v,x + write uint2 p21, pad=11264)
//
// Verified against exact FP64 CPU reference (step-0 + displaced unwrapped, Plain + Trace1 + Ener)
// across all 67,566 atoms of B.cgl.
//
// Compile on sm_89:
//   nvcc -std=c++17 -O3 -arch=sm_89 --ptxas-options=-v -Xcompiler -Wall,-Wextra,-Werror -Isrc src/neon_u21_i16_lab.cu -o u21_lab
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

namespace neon_u21
{

constexpr unsigned kAll     = 0xffffffffU;
constexpr int      kPadBig  = 16384;
constexpr int      kPadTrim = 11264;
constexpr int      kM       = 6; // integer period divisor: L/6 = 3.343 nm, half-period 1.671 nm

static float    ubits(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }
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

__device__ __forceinline__ uint32_t packFp32Rint(float x, float sHi, float sLo, float s16)
{
    const float tf  = rintf(__fmul_rn(x, s16));
    const float rem = __fmaf_rn(x, sLo, __fmaf_rn(x, sHi, __fmul_rn(tf, -0x1p16f)));
    return (uint32_t(__float2int_rn(tf)) << 16U) + uint32_t(__float2int_rn(rem));
}

// Pack (ux:21, uy:21, uz:22) = 64 bits: lo = ux | (uy << 21), hi = (uy >> 11) | (uz << 10).
// TwoProd residual keeps 22-bit z (M*2^22 ~ 2.5e7 in [2^24, 2^25)) exact to <= 0.5 ULP.
__device__ __forceinline__ uint2 packU21Direct(float x, float y, float z,
                                               float hx, float lx, float hy, float ly, float hz, float lz)
{
    auto q = [](float v, float h, float l) -> uint32_t {
        const float p = __fmul_rn(v, h);
        const float e = __fmaf_rn(v, h, -p);
        return uint32_t(__float2int_rn(p)) + uint32_t(__float2int_rn(__fmaf_rn(v, l, e)));
    };
    const uint32_t ux = q(x, hx, lx) & 0x1fffffU;
    const uint32_t uy = q(y, hy, ly) & 0x1fffffU;
    const uint32_t uz = q(z, hz, lz) & 0x3fffffU;
    return make_uint2(ux | (uy << 21U), (uy >> 11U) | (uz << 10U));
}

__launch_bounds__(256) __global__ void packU32Kernel(const float4* __restrict__ x, const double* __restrict__ box,
                                                     int n, int pad, uint4* __restrict__ p)
{
    const int lane = threadIdx.x & 31;
    float h = 0.0f, l = 0.0f;
    if (lane < 3)
    {
        const float bf = float(box[lane]), r = __frcp_rn(bf);
        h = r * 0x1p32f; l = __fmaf_rn(-r, bf, 1.0f) * r * 0x1p32f;
    }
    const float hx = __shfl_sync(kAll, h, 0), lx = __shfl_sync(kAll, l, 0), h16x = hx * 0x1p-16f;
    const float hy = __shfl_sync(kAll, h, 1), ly = __shfl_sync(kAll, l, 1), h16y = hy * 0x1p-16f;
    const float hz = __shfl_sync(kAll, h, 2), lz = __shfl_sync(kAll, l, 2), h16z = hz * 0x1p-16f;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float4 a = __ldg(&x[i]);
    const uint4 u = make_uint4(packFp32Rint(a.x, hx, lx, h16x), packFp32Rint(a.y, hy, ly, h16y),
                               packFp32Rint(a.z, hz, lz, h16z), __float_as_uint(a.w));
    p[i] = u;
    if (i < pad) p[n + i] = u;
    if (i >= n - pad) p[i - n] = u;
}

__launch_bounds__(256) __global__ void packU21Kernel(const float4* __restrict__ x, const double* __restrict__ box,
                                                     int n, int pad, uint2* __restrict__ p)
{
    const int lane = threadIdx.x & 31;
    float h = 0.0f, l = 0.0f;
    if (lane < 3)
    {
        const float bf = float(box[lane]), r = __frcp_rn(bf);
        const float mult = float(kM) * ((lane == 2) ? 0x1p22f : 0x1p21f);
        h = r * mult;
        l = __fmaf_rn(-r, bf, 1.0f) * r * mult;
    }
    const float hx = __shfl_sync(kAll, h, 0), lx = __shfl_sync(kAll, l, 0);
    const float hy = __shfl_sync(kAll, h, 1), ly = __shfl_sync(kAll, l, 1);
    const float hz = __shfl_sync(kAll, h, 2), lz = __shfl_sync(kAll, l, 2);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float4 a = __ldg(&x[i]);
    const uint2 u = packU21Direct(a.x, a.y, a.z, hx, lx, hy, ly, hz, lz);
    p[i] = u;
    if (i < pad) p[n + i] = u;
    if (i >= n - pad) p[i - n] = u;
}

// ============================================================================
// 1x1 I16 NB kernels: Fmt=0 (uint4 U32), Fmt=1 (uint2 U21 masked), Fmt=2 (uint2 U21 unmasked)
// V in {1, 2}, Block in {128, 256}, Pitch in {0, 660}, Probe in {0, 7, 8}
// ============================================================================
struct NbData
{
    const uint4* __restrict__ p32;
    const uint2* __restrict__ p21;
    const uint8_t* __restrict__ types; // ghost-padded!
    float4* __restrict__ f;
    const float2* __restrict__ lj16;
    const double* __restrict__ box;
    const short* __restrict__ codes;
    const int* __restrict__ count;
    const uint8_t* __restrict__ pureW;
    double* __restrict__ virTrace;
    double* __restrict__ epot;
    float c6ww, c12ww, rc2, dispShift, repShift;
    int   n, cap;
};

template<int Fmt, int V, int U, int Block, int Pitch, int Probe, bool Vir, bool Ener>
__launch_bounds__(Block) __global__ void force1x1(NbData d)
{
    int block = int(blockIdx.x);
    if constexpr (Pitch > 1)
    {
        constexpr unsigned P = (Pitch > 1) ? unsigned(Pitch) : 1U;
        const unsigned phys = blockIdx.x;
        const unsigned y = phys / P, x = phys - y * P;
        const unsigned h = gridDim.x / P;
        block = int(y + x * h + min(x, gridDim.x - h * P));
    }
    const int tid  = block * Block + int(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int i    = tid >> 2;
    const int sub  = lane & 3;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    [[maybe_unused]] float accV = 0.0f, accE = 0.0f;

    if (i < d.n)
    {
        const int cnt = d.count[i];
        const short* __restrict__ it = d.codes + wid * (8 * d.cap) + ((V == 1) ? lane : (lane * 2));
        if constexpr (Probe == 8)
        {
#pragma unroll U
            for (int k = sub * V; k < cnt; k += 4 * V, it += 32 * V) fx += float(*it);
        }
        else if constexpr (Probe == 7)
        {
            if constexpr (Fmt == 0)
            {
                const uint4* __restrict__ pb = d.p32 + i;
                if constexpr (V == 1)
                {
#pragma unroll U
                    for (int k = sub; k < cnt; k += 4, it += 32)
                    {
                        const uint4 pj = pb[*it];
                        fx += __uint_as_float(pj.x); fy += __uint_as_float(pj.y); fz += __uint_as_float(pj.z);
                    }
                }
                else
                {
#pragma unroll U
                    for (int k = sub * 2; k < cnt; k += 8, it += 64)
                    {
                        const short2 dd = *reinterpret_cast<const short2*>(it);
                        const uint4 p0 = pb[dd.x];
                        fx += __uint_as_float(p0.x); fy += __uint_as_float(p0.y);
                        if (k + 1 < cnt) { const uint4 p1 = pb[dd.y]; fz += __uint_as_float(p1.z); }
                    }
                }
            }
            else
            {
                const uint2* __restrict__ pb = d.p21 + i;
                if constexpr (V == 1)
                {
#pragma unroll U
                    for (int k = sub; k < cnt; k += 4, it += 32)
                    {
                        const uint2 pj = pb[*it];
                        fx += __uint_as_float(pj.x); fy += __uint_as_float(pj.y);
                    }
                }
                else
                {
#pragma unroll U
                    for (int k = sub * 2; k < cnt; k += 8, it += 64)
                    {
                        const short2 dd = *reinterpret_cast<const short2*>(it);
                        const uint2 p0 = pb[dd.x];
                        fx += __uint_as_float(p0.x); fy += __uint_as_float(p0.y);
                        if (k + 1 < cnt) { const uint2 p1 = pb[dd.y]; fz += __uint_as_float(p1.x ^ p1.y); }
                    }
                }
            }
        }
        else
        {
            const float invM = (Fmt == 0) ? 0x1p-32f : (0x1p-32f / float(kM));
            const float sx   = float(d.box[0]) * invM;
            const float sy   = float(d.box[1]) * invM;
            const float sz   = float(d.box[2]) * invM;
            const float rc2  = d.rc2;
            const bool  pure = (d.pureW[wid] != 0U);

            auto evalD = [&](float dx, float dy, float dz, float c6, float c12) {
                const float rr  = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                const float r2  = rcpApp(rr);
                const float r6  = r2 * r2 * r2;
                const bool  hit = (rr < rc2);
                const float fac = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
                fx = fmaf(dx, fac, fx); fy = fmaf(dy, fac, fy); fz = fmaf(dz, fac, fz);
                if constexpr (Vir) accV = fmaf(rr, fac, accV);
                if constexpr (Ener)
                    if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
            };

            if constexpr (Fmt == 0)
            {
                const uint4* __restrict__ pb = d.p32 + i;
                const uint4 pi = pb[0];
                const uint32_t tib = (pi.w & 15U) << 4U;
                auto stepOne = [&](int dl, bool isP) {
                    const uint4 pj = pb[dl];
                    const float dx = float(int(pi.x - pj.x)) * sx;
                    const float dy = float(int(pi.y - pj.y)) * sy;
                    const float dz = float(int(pi.z - pj.z)) * sz;
                    if (isP) evalD(dx, dy, dz, d.c6ww, d.c12ww);
                    else { const float2 lp = d.lj16[tib | (pj.w & 15U)]; evalD(dx, dy, dz, lp.x, lp.y); }
                };
                if (pure)
                {
                    if constexpr (V == 1) {
#pragma unroll U
                        for (int k = sub; k < cnt; k += 4, it += 32) stepOne(*it, true);
                    } else {
#pragma unroll U
                        for (int k = sub * 2; k < cnt; k += 8, it += 64) {
                            const short2 dd = *reinterpret_cast<const short2*>(it);
                            stepOne(dd.x, true);
                            if (k + 1 < cnt) stepOne(dd.y, true);
                        }
                    }
                }
                else
                {
                    if constexpr (V == 1) {
#pragma unroll U
                        for (int k = sub; k < cnt; k += 4, it += 32) stepOne(*it, false);
                    } else {
#pragma unroll U
                        for (int k = sub * 2; k < cnt; k += 8, it += 64) {
                            const short2 dd = *reinterpret_cast<const short2*>(it);
                            stepOne(dd.x, false);
                            if (k + 1 < cnt) stepOne(dd.y, false);
                        }
                    }
                }
            }
            else
            {
                const uint2* __restrict__ pb = d.p21 + i;
                const uint8_t* __restrict__ tb = d.types + i;
                const uint2 pi = pb[0];
                const uint32_t pix = pi.x << 11U;
                const uint32_t piy = (Fmt == 1) ? (__funnelshift_l(pi.x, pi.y, 22) & 0xfffff800U)
                                                : __funnelshift_l(pi.x, pi.y, 22);
                const uint32_t piz = (Fmt == 1) ? (pi.y & 0xfffffc00U) : pi.y;
                const uint32_t tib = uint32_t(tb[0]) << 4U;
                auto stepOne = [&](int dl, bool isP) {
                    const uint2 pj = pb[dl];
                    const uint32_t pjx = pj.x << 11U;
                    const uint32_t pjy = (Fmt == 1) ? (__funnelshift_l(pj.x, pj.y, 22) & 0xfffff800U)
                                                    : __funnelshift_l(pj.x, pj.y, 22);
                    const uint32_t pjz = (Fmt == 1) ? (pj.y & 0xfffffc00U) : pj.y;
                    const float dx = float(int(pix - pjx)) * sx;
                    const float dy = float(int(piy - pjy)) * sy;
                    const float dz = float(int(piz - pjz)) * sz;
                    if (isP) evalD(dx, dy, dz, d.c6ww, d.c12ww);
                    else { const float2 lp = d.lj16[tib | uint32_t(tb[dl])]; evalD(dx, dy, dz, lp.x, lp.y); }
                };
                if (pure)
                {
                    if constexpr (V == 1) {
#pragma unroll U
                        for (int k = sub; k < cnt; k += 4, it += 32) stepOne(*it, true);
                    } else {
#pragma unroll U
                        for (int k = sub * 2; k < cnt; k += 8, it += 64) {
                            const short2 dd = *reinterpret_cast<const short2*>(it);
                            stepOne(dd.x, true);
                            if (k + 1 < cnt) stepOne(dd.y, true);
                        }
                    }
                }
                else
                {
                    if constexpr (V == 1) {
#pragma unroll U
                        for (int k = sub; k < cnt; k += 4, it += 32) stepOne(*it, false);
                    } else {
#pragma unroll U
                        for (int k = sub * 2; k < cnt; k += 8, it += 64) {
                            const short2 dd = *reinterpret_cast<const short2*>(it);
                            stepOne(dd.x, false);
                            if (k + 1 < cnt) stepOne(dd.y, false);
                        }
                    }
                }
            }
        }
    }

    fx += __shfl_xor_sync(kAll, fx, 2); fy += __shfl_xor_sync(kAll, fy, 2); fz += __shfl_xor_sync(kAll, fz, 2);
    fx += __shfl_xor_sync(kAll, fx, 1); fy += __shfl_xor_sync(kAll, fy, 1); fz += __shfl_xor_sync(kAll, fz, 1);
    if (i < d.n && sub == 0) d.f[i] = make_float4(fx, fy, fz, 0.0f);

    if constexpr (Vir || Ener)
    {
        const int warp = int(threadIdx.x) >> 5;
        __shared__ float shV[Block / 32], shE[Ener ? (Block / 32) : 1];
        if constexpr (!Ener) { const float u = Ener ? shE[0] : 0.0f; (void)u; }
        if constexpr (Vir) { for (int s = 16; s > 0; s >>= 1) accV += __shfl_xor_sync(kAll, accV, s); if (lane == 0) shV[warp] = accV; }
        if constexpr (Ener) { for (int s = 16; s > 0; s >>= 1) accE += __shfl_xor_sync(kAll, accE, s); if (lane == 0) shE[warp] = accE; }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            if constexpr (Vir) { double z = 0; for (int w = 0; w < Block / 32; ++w) z += shV[w]; atomicAdd(d.virTrace, -0.25 * z); }
            if constexpr (Ener) { double z = 0; for (int w = 0; w < Block / 32; ++w) z += shE[w]; atomicAdd(d.epot, 0.5 * z); }
        }
    }
    else { (void)accV; (void)accE; }
}

// ============================================================================
// L2 update kernel store-BW microbenchmark (plain step & postCouple)
// Mode: 0=xOnly, 1=x+pU32, 2=x+pU21, 3=Anton pU32-native (no x R/W for water), 4=x+pU21 from pU32-native
// ============================================================================
template<int Mode>
__launch_bounds__(256) __global__ void updateBench(int n, float4* __restrict__ x, float4* __restrict__ v,
                                                   float4* __restrict__ f, uint4* __restrict__ p32,
                                                   uint2* __restrict__ p21, const double* __restrict__ box,
                                                   float dt, unsigned bondedMask, int pad)
{
    float h = 0.0f, l = 0.0f;
    if constexpr (Mode != 0)
    {
        const int lane = threadIdx.x & 31;
        if (lane < 3)
        {
            const float bf = float(box[lane]), r = __frcp_rn(bf);
            if constexpr (Mode == 1) { h = r * 0x1p32f; l = __fmaf_rn(-r, bf, 1.0f) * r * 0x1p32f; }
            else if constexpr (Mode == 2) { const float m = float(kM) * ((lane == 2) ? 0x1p22f : 0x1p21f); h = r * m; l = __fmaf_rn(-r, bf, 1.0f) * r * m; }
            else { h = dt * r * 0x1p32f; l = 0.0f; }
        }
    }
    const float hx = __shfl_sync(kAll, h, 0), lx = __shfl_sync(kAll, l, 0);
    const float hy = __shfl_sync(kAll, h, 1), ly = __shfl_sync(kAll, l, 1);
    const float hz = __shfl_sync(kAll, h, 2), lz = __shfl_sync(kAll, l, 2);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float4 vi = v[i];
    const float4 fi = f[i];
    const float imdt = vi.w * dt;
    vi.x += fi.x * imdt; vi.y += fi.y * imdt; vi.z += fi.z * imdt;
    v[i] = vi;
    if constexpr (Mode == 3)
    {
        uint4 pi = p32[i];
        pi.x += uint32_t(__float2int_rn(vi.x * hx));
        pi.y += uint32_t(__float2int_rn(vi.y * hy));
        pi.z += uint32_t(__float2int_rn(vi.z * hz));
        p32[i] = pi;
        if (i < pad) p32[n + i] = pi;
        if (i >= n - pad) p32[i - n] = pi;
        if ((bondedMask >> (pi.w & 31U)) & 1U)
        {
            float4 xi = x[i]; xi.x += vi.x * dt; xi.y += vi.y * dt; xi.z += vi.z * dt; x[i] = xi;
            f[i] = make_float4(0, 0, 0, 0);
        }
    }
    else
    {
        float4 xi = x[i];
        xi.x += vi.x * dt; xi.y += vi.y * dt; xi.z += vi.z * dt;
        x[i] = xi;
        if constexpr (Mode == 1)
        {
            const uint4 u = make_uint4(packFp32Rint(xi.x, hx, lx, hx * 0x1p-16f),
                                       packFp32Rint(xi.y, hy, ly, hy * 0x1p-16f),
                                       packFp32Rint(xi.z, hz, lz, hz * 0x1p-16f), __float_as_uint(xi.w));
            p32[i] = u; if (i < pad) p32[n + i] = u; if (i >= n - pad) p32[i - n] = u;
        }
        else if constexpr (Mode == 2)
        {
            const uint2 u = packU21Direct(xi.x, xi.y, xi.z, hx, lx, hy, ly, hz, lz);
            p21[i] = u; if (i < pad) p21[n + i] = u; if (i >= n - pad) p21[i - n] = u;
        }
        if ((bondedMask >> (__float_as_uint(xi.w) & 31U)) & 1U) f[i] = make_float4(0, 0, 0, 0);
    }
    (void)p21; (void)lx; (void)ly; (void)lz;
}

template<int Mode> // 0=x+pU32, 1=x+pU21, 2=vOnly+bondedX (Anton)
__launch_bounds__(256) __global__ void postBench(int n, float4* __restrict__ x, float4* __restrict__ v,
                                                 uint4* __restrict__ p32, uint2* __restrict__ p21,
                                                 const uint8_t* __restrict__ types, const double* __restrict__ box,
                                                 float mu, float invMu, unsigned bondedMask, int pad)
{
    float h = 0.0f, l = 0.0f;
    if constexpr (Mode != 2)
    {
        const int lane = threadIdx.x & 31;
        if (lane < 3)
        {
            const float bf = float(box[lane]), r = __frcp_rn(bf);
            if constexpr (Mode == 0) { h = r * 0x1p32f; l = __fmaf_rn(-r, bf, 1.0f) * r * 0x1p32f; }
            else { const float m = float(kM) * ((lane == 2) ? 0x1p22f : 0x1p21f); h = r * m; l = __fmaf_rn(-r, bf, 1.0f) * r * m; }
        }
    }
    const float hx = __shfl_sync(kAll, h, 0), lx = __shfl_sync(kAll, l, 0);
    const float hy = __shfl_sync(kAll, h, 1), ly = __shfl_sync(kAll, l, 1);
    const float hz = __shfl_sync(kAll, h, 2), lz = __shfl_sync(kAll, l, 2);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float4 vi = v[i]; vi.x *= invMu; vi.y *= invMu; vi.z *= invMu; v[i] = vi;
    if constexpr (Mode == 2)
    {
        if ((bondedMask >> (types[i] & 31U)) & 1U)
        {
            float4 xi = x[i]; xi.x *= mu; xi.y *= mu; xi.z *= mu; x[i] = xi;
        }
    }
    else
    {
        float4 xi = x[i]; xi.x *= mu; xi.y *= mu; xi.z *= mu; x[i] = xi;
        if constexpr (Mode == 0)
        {
            const uint4 u = make_uint4(packFp32Rint(xi.x, hx, lx, hx * 0x1p-16f),
                                       packFp32Rint(xi.y, hy, ly, hy * 0x1p-16f),
                                       packFp32Rint(xi.z, hz, lz, hz * 0x1p-16f), __float_as_uint(xi.w));
            p32[i] = u; if (i < pad) p32[n + i] = u; if (i >= n - pad) p32[i - n] = u;
        }
        else
        {
            const uint2 u = packU21Direct(xi.x, xi.y, xi.z, hx, lx, hy, ly, hz, lz);
            p21[i] = u; if (i < pad) p21[n + i] = u; if (i >= n - pad) p21[i - n] = u;
        }
    }
    (void)p32; (void)p21; (void)types; (void)bondedMask; (void)pad;
    (void)hx; (void)lx; (void)hy; (void)ly; (void)hz; (void)lz;
}

struct CpuRef { std::vector<double> fx, fy, fz; double vir = 0, ep = 0; };

static CpuRef computeRef(const HostSystem& h, const std::vector<float4>& sx, const std::vector<int>& orig)
{
    const int n = h.size();
    const float box[3] = { float(h.box[0]), float(h.box[1]), float(h.box[2]) };
    const float inv[3] = { 1.0f / box[0], 1.0f / box[1], 1.0f / box[2] };
    const float rc2 = h.rvdw * h.rvdw;
    const int cg = std::max(3, int(box[0] / (h.rvdw + 0.05f)));
    std::vector<std::vector<int>> cells(cg * cg * cg);
    auto wi = [](float v, float b, int m) { return std::min(m - 1, std::max(0, int((v - std::floor(v / b) * b) / b * m))); };
    for (int s = 0; s < n; ++s) cells[(wi(sx[s].z, box[2], cg) * cg + wi(sx[s].y, box[1], cg)) * cg + wi(sx[s].x, box[0], cg)].push_back(s);
    CpuRef r; r.fx.assign(n, 0); r.fy.assign(n, 0); r.fz.assign(n, 0);
    for (int iz = 0; iz < cg; ++iz) for (int iy = 0; iy < cg; ++iy) for (int ix = 0; ix < cg; ++ix)
        for (int dz = -1; dz <= 1; ++dz) for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
            for (int i : cells[(iz * cg + iy) * cg + ix])
                for (int j : cells[(((iz + dz + cg) % cg) * cg + ((iy + dy + cg) % cg)) * cg + ((ix + dx + cg) % cg)])
                {
                    if (j <= i || hostExcluded(h, orig[i], orig[j])) continue;
                    float rx, ry, rz; nbnxmDispHost(sx[i].x, sx[i].y, sx[i].z, sx[j].x, sx[j].y, sx[j].z, box, inv, rx, ry, rz);
                    const double rr = double(rx) * rx + double(ry) * ry + double(rz) * rz;
                    if (rr < double(rc2))
                    {
                        const auto& lp = h.lj[fbits(sx[i].w) * h.nTypes + fbits(sx[j].w)];
                        const double r2 = 1.0 / rr, r6 = r2 * r2 * r2, fac = (double(lp.c12x12) * r6 - double(lp.c6x6)) * r6 * r2;
                        r.fx[i] += rx * fac; r.fy[i] += ry * fac; r.fz[i] += rz * fac;
                        r.fx[j] -= rx * fac; r.fy[j] -= ry * fac; r.fz[j] -= rz * fac;
                        r.vir += -0.5 * rr * fac;
                        r.ep += double(lp.c12x12) * (r6 * r6 + h.repShift) / 12.0 - double(lp.c6x6) * (r6 + h.dispShift) / 6.0;
                    }
                }
    return r;
}

template<typename T> static T* upload(const std::vector<T>& v)
{
    T* p = nullptr; CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T)));
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template<typename Fn> static double timeUs(cudaStream_t st, int reps, int trials, Fn&& fn)
{
    for (int w = 0; w < 20; ++w) fn();
    CUDA_CHECK(cudaStreamSynchronize(st));
    cudaGraph_t g; cudaGraphExec_t ex;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int r = 0; r < reps; ++r) fn();
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    CUDA_CHECK(GMX5X_GRAPH_INST(&ex, g)); CUDA_CHECK(cudaGraphDestroy(g));
    cudaEvent_t a, b; CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    std::vector<double> ts(trials);
    for (int t = 0; t < trials; ++t) {
        CUDA_CHECK(cudaEventRecord(a, st)); CUDA_CHECK(cudaGraphLaunch(ex, st)); CUDA_CHECK(cudaEventRecord(b, st));
        CUDA_CHECK(cudaEventSynchronize(b)); float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b)); ts[t] = ms * 1000.0 / reps;
    }
    cudaEventDestroy(a); cudaEventDestroy(b); cudaGraphExecDestroy(ex);
    std::sort(ts.begin(), ts.end()); return ts[trials / 2];
}

static int g_fail = 0;
static void chk(const char* nm, int n, const float4* df, const double* dV, const double* dE,
                const CpuRef& ref, bool ve, double& rF, double& rV, double& rE)
{
    std::vector<float4> hf(n); CUDA_CHECK(cudaMemcpy(hf.data(), df, n * sizeof(float4), cudaMemcpyDeviceToHost));
    double e2 = 0, n2 = 0;
    for (int i = 0; i < n; ++i) {
        double ex = hf[i].x - ref.fx[i], ey = hf[i].y - ref.fy[i], ez = hf[i].z - ref.fz[i];
        e2 += ex * ex + ey * ey + ez * ez; n2 += ref.fx[i] * ref.fx[i] + ref.fy[i] * ref.fy[i] + ref.fz[i] * ref.fz[i];
    }
    rF = std::sqrt(e2 / std::max(1.0, n2)); rV = rE = 0;
    if (ve) {
        double v, e; CUDA_CHECK(cudaMemcpy(&v, dV, 8, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(&e, dE, 8, cudaMemcpyDeviceToHost));
        rV = std::fabs(v - ref.vir) / std::fabs(ref.vir); rE = std::fabs(e - ref.ep) / std::fabs(ref.ep);
    }
    if (!(rF < 5e-4) || (ve && (!(rV < 5e-4) || !(rE < 5e-5)))) { std::printf("  FAIL %s rF=%.2e rV=%.2e rE=%.2e\n", nm, rF, rV, rE); ++g_fail; }
}

static void run(const HostSystem& h, float rIn, const char* tag, cudaStream_t st)
{
    const int n = h.size(), sortG = 20;
    const float box[3] = { float(h.box[0]), float(h.box[1]), float(h.box[2]) };
    const float inv[3] = { 1.0f / box[0], 1.0f / box[1], 1.0f / box[2] };
    auto wrap = [](float v, float b) { float w = v - std::floor(v / b) * b; return w >= b ? 0.0f : (w < 0.0f ? 0.0f : w); };
    std::vector<int> orig(n), key(n);
    for (int i = 0; i < n; ++i) {
        orig[i] = i;
        int ix = std::min(sortG - 1, int(wrap(h.x[i].x, box[0]) * sortG / box[0]));
        int iy = std::min(sortG - 1, int(wrap(h.x[i].y, box[1]) * sortG / box[1]));
        int iz = std::min(sortG - 1, int(wrap(h.x[i].z, box[2]) * sortG / box[2]));
        key[i] = (iz * sortG + iy) * sortG + ix;
    }
    std::stable_sort(orig.begin(), orig.end(), [&](int a, int b) { return key[a] < key[b]; });
    std::vector<float4> sx(n), sv(n);
    std::vector<uint8_t> htypes(n + 2 * kPadBig, 0);
    unsigned bondedMask = 0;
    for (int s = 0; s < n; ++s) {
        int oi = orig[s];
        uint32_t t = uint32_t(h.x[oi].type);
        if (int(t) != h.waterType) bondedMask |= (1U << t);
        sx[s] = make_float4(wrap(h.x[oi].x, box[0]), wrap(h.x[oi].y, box[1]), wrap(h.x[oi].z, box[2]), ubits(t));
        sv[s] = make_float4(0.1f * ((s & 7) - 3), -0.08f * ((s & 3) - 1), 0.05f, 1.0f / 72.0f);
        htypes[kPadBig + s] = uint8_t(t);
    }
    for (int i = 0; i < kPadBig; ++i) {
        htypes[kPadBig + n + i] = htypes[kPadBig + i];
        htypes[kPadBig - 1 - i] = htypes[kPadBig + n - 1 - i];
    }
    const auto ref0 = computeRef(h, sx, orig);
    std::vector<float4> dxv = sx;
    uint32_t rng = 0x13572468U; const float amp = (rIn - h.rvdw) * 0.25f;
    for (int i = 0; i < n; ++i) {
        auto rf = [&]() { rng = rng * 1664525U + 1013904223U; return (float(rng >> 8) / 16777216.0f - 0.5f) * 2.0f * amp; };
        dxv[i].x += rf(); dxv[i].y += rf(); dxv[i].z += rf();
    }
    const auto refD = computeRef(h, dxv, orig);

    // Build exact 1x1 inner list
    const int cg = std::max(3, int(box[0] / (rIn + 0.05f)));
    std::vector<std::vector<int>> cells(cg * cg * cg);
    for (int s = 0; s < n; ++s) cells[(std::min(cg - 1, int(sx[s].z * cg / box[2])) * cg + std::min(cg - 1, int(sx[s].y * cg / box[1]))) * cg + std::min(cg - 1, int(sx[s].x * cg / box[0]))].push_back(s);
    const float r2 = rIn * rIn;
    std::vector<std::vector<int>> rows(n);
    std::vector<int> cnt(n, 0);
    std::vector<uint8_t> pureA(n, 1);
    int maxR = 0, maxD = 0; size_t tot = 0;
    for (int i = 0; i < n; ++i) {
        bool pw = (int(fbits(sx[i].w)) == h.waterType);
        int ix = std::min(cg - 1, int(sx[i].x * cg / box[0])), iy = std::min(cg - 1, int(sx[i].y * cg / box[1])), iz = std::min(cg - 1, int(sx[i].z * cg / box[2]));
        for (int dz = -1; dz <= 1; ++dz) for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
            for (int j : cells[(((iz + dz + cg) % cg) * cg + ((iy + dy + cg) % cg)) * cg + ((ix + dx + cg) % cg)]) {
                if (j == i || hostExcluded(h, orig[i], orig[j])) continue;
                float rx, ry, rz; nbnxmDispHost(sx[i].x, sx[i].y, sx[i].z, sx[j].x, sx[j].y, sx[j].z, box, inv, rx, ry, rz);
                if (rx * rx + ry * ry + rz * rz < r2) {
                    rows[i].push_back(j);
                    if (int(fbits(sx[j].w)) != h.waterType) pw = false;
                    int dl = j - i; if (dl > n / 2) dl -= n; if (dl < -n / 2) dl += n;
                    maxD = std::max(maxD, std::abs(dl));
                }
            }
        pureA[i] = pw ? 1 : 0; cnt[i] = int(rows[i].size()); maxR = std::max(maxR, cnt[i]); tot += cnt[i];
    }
    const int cap = (maxR + 15) & ~15;
    const int nW = (n + 7) / 8;
    std::vector<short> cV1(size_t(nW) * 8 * cap, 0), cV2(size_t(nW) * 8 * cap, 0);
    std::vector<uint8_t> hP(nW, 0);
    for (int w = 0; w < nW; ++w) {
        bool pw = true;
        for (int sg = 0; sg < 8; ++sg) {
            int i = w * 8 + sg; if (i >= n) continue;
            pw &= (pureA[i] != 0);
            for (int k = 0; k < cnt[i]; ++k) {
                int dl = rows[i][k] - i; if (dl > n / 2) dl -= n; if (dl < -n / 2) dl += n;
                cV1[size_t(w) * 8 * cap + (k / 4) * 32 + sg * 4 + (k % 4)] = short(dl);
                cV2[size_t(w) * 8 * cap + (k / 8) * 64 + sg * 8 + (k % 8)] = short(dl);
            }
        }
        hP[w] = pw ? 1 : 0;
    }

    float4 *dx = upload(sx), *dv = upload(sv), *df = nullptr;
    CUDA_CHECK(cudaMalloc(&df, n * sizeof(float4)));
    CUDA_CHECK(cudaMemset(df, 0, n * sizeof(float4)));
    uint4* dp32A = nullptr; CUDA_CHECK(cudaMalloc(&dp32A, size_t(n + 2 * kPadBig) * sizeof(uint4)));
    uint4* dp32 = dp32A + kPadBig;
    uint2* dp21A = nullptr; CUDA_CHECK(cudaMalloc(&dp21A, size_t(n + 2 * kPadBig) * sizeof(uint2)));
    uint2* dp21 = dp21A + kPadBig;
    uint8_t* dtA = upload(htypes); uint8_t* dtypes = dtA + kPadBig;
    short *dc1 = upload(cV1), *dc2 = upload(cV2);
    int* dcnt = upload(cnt); uint8_t* dP = upload(hP);
    std::vector<float2> lj(256, make_float2(0, 0));
    for (int a = 0; a < h.nTypes; ++a) for (int b = 0; b < h.nTypes; ++b) lj[a * 16 + b] = make_float2(h.lj[a * h.nTypes + b].c6x6, h.lj[a * h.nTypes + b].c12x12);
    float2* dlj = upload(lj);
    std::vector<double> bv = { h.box[0], h.box[1], h.box[2] }; double* dbox = upload(bv);
    double *dV = nullptr, *dE = nullptr; CUDA_CHECK(cudaMalloc(&dV, 8)); CUDA_CHECK(cudaMalloc(&dE, 8));
    const int bp = (n + 255) / 256;

    std::printf("\n=== %s (r=%.3f, pairs=%.3fM, mean=%.1f, cap=%d, max|d|=%d) ===\n", tag, rIn, tot / 1e6, double(tot) / n, cap, maxD);
    if (rIn < 1.3f) {
        std::printf("  packU32(16384)=%5.2f  packU32(11264)=%5.2f  packU21(16384)=%5.2f  packU21(11264)=%5.2f us\n",
                    timeUs(st, 100, 11, [&]() { packU32Kernel<<<bp, 256, 0, st>>>(dx, dbox, n, kPadBig, dp32); }),
                    timeUs(st, 100, 11, [&]() { packU32Kernel<<<bp, 256, 0, st>>>(dx, dbox, n, kPadTrim, dp32); }),
                    timeUs(st, 100, 11, [&]() { packU21Kernel<<<bp, 256, 0, st>>>(dx, dbox, n, kPadBig, dp21); }),
                    timeUs(st, 100, 11, [&]() { packU21Kernel<<<bp, 256, 0, st>>>(dx, dbox, n, kPadTrim, dp21); }));
        std::printf("  L2 upd: xOnly=%5.2f  x+U32(16k)=%5.2f  x+U32(11k)=%5.2f  x+U21(11k)=%5.2f  AntonU32(11k)=%5.2f us\n",
                    timeUs(st, 100, 11, [&]() { updateBench<0><<<bp, 256, 0, st>>>(n, dx, dv, df, dp32, dp21, dbox, 0.02f, bondedMask, kPadTrim); }),
                    timeUs(st, 100, 11, [&]() { updateBench<1><<<bp, 256, 0, st>>>(n, dx, dv, df, dp32, dp21, dbox, 0.02f, bondedMask, kPadBig); }),
                    timeUs(st, 100, 11, [&]() { updateBench<1><<<bp, 256, 0, st>>>(n, dx, dv, df, dp32, dp21, dbox, 0.02f, bondedMask, kPadTrim); }),
                    timeUs(st, 100, 11, [&]() { updateBench<2><<<bp, 256, 0, st>>>(n, dx, dv, df, dp32, dp21, dbox, 0.02f, bondedMask, kPadTrim); }),
                    timeUs(st, 100, 11, [&]() { updateBench<3><<<bp, 256, 0, st>>>(n, dx, dv, df, dp32, dp21, dbox, 0.02f, bondedMask, kPadTrim); }));
        std::printf("  L2 post: x+U32(16k)=%5.2f  x+U32(11k)=%5.2f  x+U21(11k)=%5.2f  AntonVonly=%5.2f us\n",
                    timeUs(st, 100, 11, [&]() { postBench<0><<<bp, 256, 0, st>>>(n, dx, dv, dp32, dp21, dtypes, dbox, 1.0001f, 0.9999f, bondedMask, kPadBig); }),
                    timeUs(st, 100, 11, [&]() { postBench<0><<<bp, 256, 0, st>>>(n, dx, dv, dp32, dp21, dtypes, dbox, 1.0001f, 0.9999f, bondedMask, kPadTrim); }),
                    timeUs(st, 100, 11, [&]() { postBench<1><<<bp, 256, 0, st>>>(n, dx, dv, dp32, dp21, dtypes, dbox, 1.0001f, 0.9999f, bondedMask, kPadTrim); }),
                    timeUs(st, 100, 11, [&]() { postBench<2><<<bp, 256, 0, st>>>(n, dx, dv, dp32, dp21, dtypes, dbox, 1.0001f, 0.9999f, bondedMask, kPadTrim); }));
        CUDA_CHECK(cudaMemcpyAsync(dx, sx.data(), n * sizeof(float4), cudaMemcpyHostToDevice, st));
    }
    packU32Kernel<<<bp, 256, 0, st>>>(dx, dbox, n, kPadBig, dp32);
    packU21Kernel<<<bp, 256, 0, st>>>(dx, dbox, n, kPadBig, dp21);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const auto& ww = h.lj[h.waterType * h.nTypes + h.waterType];
    NbData d1{ dp32, dp21, dtypes, df, dlj, dbox, dc1, dcnt, dP, dV, dE, ww.c6x6, ww.c12x12, h.rvdw * h.rvdw, h.dispShift, h.repShift, n, cap };
    NbData d2 = d1; d2.codes = dc2;

    auto bench = [&](auto fT, auto vT, auto bT, auto pT, const char* nm) {
        constexpr int F = decltype(fT)::value, V = decltype(vT)::value, B = decltype(bT)::value, P = decltype(pT)::value;
        const NbData& d = (V == 1) ? d1 : d2;
        const int blk = (n * 4 + B - 1) / B;
        const double p8 = timeUs(st, 100, 11, [&]() { force1x1<F, V, 2, B, P, 8, false, false><<<blk, B, 0, st>>>(d); });
        const double p7 = timeUs(st, 100, 11, [&]() { force1x1<F, V, 2, B, P, 7, false, false><<<blk, B, 0, st>>>(d); });
        const double u1 = timeUs(st, 100, 11, [&]() { force1x1<F, V, 1, B, P, 0, false, false><<<blk, B, 0, st>>>(d); });
        const double u2 = timeUs(st, 100, 11, [&]() { force1x1<F, V, 2, B, P, 0, false, false><<<blk, B, 0, st>>>(d); });
        const double vr = timeUs(st, 100, 11, [&]() { force1x1<F, V, 2, B, P, 0, true, false><<<blk, B, 0, st>>>(d); });
        double rF, rV, rE, rFD;
        CUDA_CHECK(cudaMemsetAsync(dV, 0, 8, st)); CUDA_CHECK(cudaMemsetAsync(dE, 0, 8, st));
        force1x1<F, V, 2, B, P, 0, true, true><<<blk, B, 0, st>>>(d); CUDA_CHECK(cudaStreamSynchronize(st));
        chk(nm, n, df, dV, dE, ref0, true, rF, rV, rE);
        CUDA_CHECK(cudaMemcpyAsync(dx, dxv.data(), n * sizeof(float4), cudaMemcpyHostToDevice, st));
        if constexpr (F == 0) packU32Kernel<<<bp, 256, 0, st>>>(dx, dbox, n, kPadBig, dp32);
        else packU21Kernel<<<bp, 256, 0, st>>>(dx, dbox, n, kPadBig, dp21);
        force1x1<F, V, 2, B, P, 0, false, false><<<blk, B, 0, st>>>(d); CUDA_CHECK(cudaStreamSynchronize(st));
        double dv2, de2; chk(nm, n, df, dV, dE, refD, false, rFD, dv2, de2);
        CUDA_CHECK(cudaMemcpyAsync(dx, sx.data(), n * sizeof(float4), cudaMemcpyHostToDevice, st));
        if constexpr (F == 0) packU32Kernel<<<bp, 256, 0, st>>>(dx, dbox, n, kPadBig, dp32);
        else packU21Kernel<<<bp, 256, 0, st>>>(dx, dbox, n, kPadBig, dp21);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::printf("  %-18s | c=%4.2f +p=%5.2f | u1=%5.2f u2=%5.2f vir=%5.2f | rF=%.1e rV=%.1e rE=%.1e dF=%.1e\n",
                    nm, p8, p7, u1, u2, vr, rF, rV, rE, rFD);
    };
    using IC0 = std::integral_constant<int, 0>; using IC1 = std::integral_constant<int, 1>;
    using IC2 = std::integral_constant<int, 2>; using IC128 = std::integral_constant<int, 128>;
    using IC256 = std::integral_constant<int, 256>; using IC660 = std::integral_constant<int, 660>;
    bench(IC0{}, IC1{}, IC128{}, IC0{},   "U32 V1 B128 P0");
    bench(IC0{}, IC1{}, IC256{}, IC660{}, "U32 V1 B256 P660");
    bench(IC0{}, IC2{}, IC256{}, IC660{}, "U32 V2 B256 P660");
    bench(IC1{}, IC1{}, IC128{}, IC0{},   "U21m V1 B128 P0");
    bench(IC1{}, IC1{}, IC256{}, IC660{}, "U21m V1 B256 P660");
    bench(IC1{}, IC2{}, IC128{}, IC0{},   "U21m V2 B128 P0");
    bench(IC1{}, IC2{}, IC256{}, IC660{}, "U21m V2 B256 P660");
    bench(IC2{}, IC1{}, IC256{}, IC660{}, "U21u V1 B256 P660");
    bench(IC2{}, IC2{}, IC256{}, IC660{}, "U21u V2 B256 P660");

    cudaFree(dx); cudaFree(dv); cudaFree(df); cudaFree(dp32A); cudaFree(dp21A); cudaFree(dtA);
    cudaFree(dc1); cudaFree(dc2); cudaFree(dcnt); cudaFree(dP); cudaFree(dlj); cudaFree(dbox); cudaFree(dV); cudaFree(dE);
}

} // namespace neon_u21

int main(int argc, char** argv)
{
    if (argc < 2) { std::fprintf(stderr, "Usage: %s <B.cgl>\n", argv[0]); return 2; }
    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    const HostSystem h = HostSystem::load(argv[1]);
    cudaStream_t st = nullptr; CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    neon_u21::run(h, 1.266f, "B p10 (.99, 1.266)", st);
    neon_u21::run(h, 1.316f, "B p10 (1.00, 1.316)", st);
    cudaStreamDestroy(st);
    std::printf("\n%s (%d failures).\n", neon_u21::g_fail == 0 ? "ALL U21-I16 PARITY CHECKS PASSED" : "U21-I16 FAILED", neon_u21::g_fail);
    return neon_u21::g_fail == 0 ? 0 : 1;
}