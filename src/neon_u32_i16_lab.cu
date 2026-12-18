// Standalone 1x1 NB & L1-locality microbenchmark:
//   ghost-padded circular int16_t delta (j - i mod N) + Anton-style uint32 wrapped fractional
//   coordinates (uint4 p[-pad..N+pad-1]) + warp-uniform pure-W fast path + rcp.approx.ftz.f32
//   + contiguous chunked-CTA scheduling for 128 KB Ada L1 cache locality.
//
// Key insight:
//   On cell-ordered (iz,iy,ix) System B (67,566 atoms, 20.06^3 nm), 100.000% of ALL neighbors
//   (including all 3D periodic boundary wraps, even at outer=1.841 nm 20^3 cpr=2!) satisfy
//   |((j - i + N/2) mod N) - N/2| <= 10,426 << 32,767 (6,971 on 30^3 cpr=2, 9,249 on 15^3 cpr=1).
//   With ghost copies p[-pad..-1] = p[N-pad..N-1] and p[N..N+pad-1] = p[0..pad-1] (pad = 12,288,
//   384 KB total, written directly inside advanceOne with zero extra kernel!), p[i + delta] is:
//     - 100% branchless, zero modulo/clamp, zero separate water/other split
//     - 2 B/neighbor (9.2 MB live vs 18.4 MB uint32 -> 2x fewer list bytes & 2x fewer LDGs via short2)
//     - 0 PBC branches & 0 shift bits via int32(pi - pj) * (box * 2^-32) (4.67e-9 nm resolution!)
//     - 0 LJ table loads on ~85-90% pure-W 8-atom warps (and pj.w type on the rest, already in uint4!)
//   Fail-closed DeltaOverflow bit if any |delta| > pad or > 32767.
//
// 100% general orthorhombic zero-charge CG LJ + potential shift (no hardcoded atom counts).
// Verified against exact FP64 CPU reference on step-0 and displaced unwrapped coords (no rebuild),
// Plain + Trace1 virial + Ener, plus packUint4+ghostCopy timing and inline-same-run U32 Mode0/Mode2
// baselines (matching astra_floor_lab.cu).
//
// Compile on sm_89:
//   nvcc -std=c++17 -O3 -arch=sm_89 --ptxas-options=-v -Xcompiler -Wall,-Wextra,-Werror -Isrc src/neon_u32_i16_lab.cu -o neon_u32_i16_lab
//
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#include "astra_system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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

namespace neon_u16
{

constexpr unsigned kAll   = 0xffffffffU;
constexpr int      kBlock = 128;
constexpr int      kPad   = 12288; // ghost atoms on each end (> max circular |j-i| <= 10,426)

static float ubits(uint32_t u)
{
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

static uint32_t fbits(float x)
{
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

static bool hostExcluded(const HostSystem& h, int oi, int oj)
{
    auto beg = h.exclAtoms.begin() + h.exclStart[static_cast<size_t>(oi)];
    auto end = h.exclAtoms.begin() + h.exclStart[static_cast<size_t>(oi + 1)];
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

__device__ __forceinline__ float3 nbnxmDispDev(float4 a, float4 b, float3 box, float3 inv)
{
    const float qx = rintf((a.x - b.x) * inv.x);
    const float qy = rintf((a.y - b.y) * inv.y);
    const float qz = rintf((a.z - b.z) * inv.z);
    const float o  = (qz != 0.0f) ? qz : ((qy != 0.0f) ? qy : qx);
    const float tx = qx * box.x, ty = qy * box.y, tz = qz * box.z;
    if (o >= 0.0f) return make_float3((a.x - tx) - b.x, (a.y - ty) - b.y, (a.z - tz) - b.z);
    return make_float3(a.x - (b.x + tx), a.y - (b.y + ty), a.z - (b.z + tz));
}

__device__ __forceinline__ float rcpApp(float rr)
{
    float r2;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r2) : "f"(rr));
    return r2;
}

__device__ __forceinline__ uint32_t toFracU32Fp32(float x, float invB)
{
    float f = x * invB;
    f -= floorf(f);
    return static_cast<uint32_t>(__float2int_rz((f - 0.5f) * 4294967296.0f)) ^ 0x80000000U;
}

__device__ __forceinline__ uint32_t toFracU32Fp64(float x, double invB2p32)
{
    return static_cast<uint32_t>(__double2ll_rn(static_cast<double>(x) * invB2p32));
}

// Pack float4 x -> ghost-padded uint4 pBase[-pad..n+pad-1] (pBase = pAlloc + pad).
template<bool UseFp64>
__launch_bounds__(256) __global__ void packUint4GhostKernel(const float4* __restrict__ x,
                                                            const double* __restrict__ box,
                                                            int n, int pad,
                                                            uint4* __restrict__ pBase)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float4 a = __ldg(&x[i]);
    uint4        u;
    if constexpr (UseFp64)
    {
        const double sx = 4294967296.0 / box[0];
        const double sy = 4294967296.0 / box[1];
        const double sz = 4294967296.0 / box[2];
        u = make_uint4(toFracU32Fp64(a.x, sx), toFracU32Fp64(a.y, sy), toFracU32Fp64(a.z, sz), __float_as_uint(a.w));
    }
    else
    {
        const float ix = 1.0f / static_cast<float>(box[0]);
        const float iy = 1.0f / static_cast<float>(box[1]);
        const float iz = 1.0f / static_cast<float>(box[2]);
        u = make_uint4(toFracU32Fp32(a.x, ix), toFracU32Fp32(a.y, iy), toFracU32Fp32(a.z, iz), __float_as_uint(a.w));
    }
    pBase[i] = u;
    if (i < pad) pBase[n + i] = u;
    if (i >= n - pad) pBase[i - n] = u;
}

struct Data
{
    const float4* __restrict__ x;
    const uint4* __restrict__ pBase; // points to slot 0; [-pad..n+pad-1] valid
    float4* __restrict__ f;
    const float2* __restrict__ lj16;
    const double* __restrict__ box;
    const int* __restrict__ count;
    const uint32_t* __restrict__ u32;   // striped V10 (32/T atoms per warp, T entries/atom/step)
    const short* __restrict__ i16;      // striped (32/T atoms per warp, T*V shorts/atom/step)
    const uint8_t* __restrict__ pureW;  // 1 per warp-group if all atoms in group & all their nbrs are W
    double* __restrict__ virTrace;
    double* __restrict__ epot;
    float c6ww, c12ww, rc2, dispShift, repShift;
    int   n, cap, nGroups;
};

template<bool Vir, bool Ener>
__device__ __forceinline__ void flushAccum(float accV, float accE, double* vOut, double* eOut)
{
    if constexpr (Vir || Ener)
    {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        __shared__ float shV[kBlock / 32];
        __shared__ float shE[Ener ? (kBlock / 32) : 1];
        if constexpr (!Ener) { const float u = Ener ? shE[0] : 0.0f; (void)u; }
        if constexpr (Vir)
        {
#pragma unroll
            for (int k = 16; k > 0; k >>= 1) accV += __shfl_xor_sync(kAll, accV, k);
            if (lane == 0) shV[warp] = accV;
        }
        if constexpr (Ener)
        {
#pragma unroll
            for (int k = 16; k > 0; k >>= 1) accE += __shfl_xor_sync(kAll, accE, k);
            if (lane == 0) shE[warp] = accE;
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            if constexpr (Vir)
            {
                double s = 0.0;
#pragma unroll
                for (int w = 0; w < kBlock / 32; ++w) s += shV[w];
                atomicAdd(vOut, -0.25 * s);
            }
            if constexpr (Ener)
            {
                double s = 0.0;
#pragma unroll
                for (int w = 0; w < kBlock / 32; ++w) s += shE[w];
                atomicAdd(eOut, 0.5 * s);
            }
        }
    }
}

// ============================================================================
// Baseline probes (same-run apples-to-apples with astra_floor_lab.cu)
// ============================================================================
template<int T, int U, int Mode> // Mode 0=U32+nbnxm, 2=U32+AntonU4, 7=U32+p load, 8=U32 codes only
__launch_bounds__(kBlock) __global__ void forceU32(Data d)
{
    constexpr int W = 32 / T;
    const int tid  = blockIdx.x * kBlock + threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = threadIdx.x & 31;
    const int i    = tid / T;
    const int sub  = lane % T;
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    if (i < d.n)
    {
        const float3 box = make_float3(static_cast<float>(d.box[0]), static_cast<float>(d.box[1]), static_cast<float>(d.box[2]));
        const float3 inv = make_float3(1.0f / box.x, 1.0f / box.y, 1.0f / box.z);
        const float  sx  = box.x * 0x1p-32f, sy = box.y * 0x1p-32f, sz = box.z * 0x1p-32f;
        const float4 xi  = (Mode == 0) ? d.x[i] : make_float4(0, 0, 0, 0);
        const uint4  pi  = (Mode == 2 || Mode == 7) ? d.pBase[i] : make_uint4(0, 0, 0, 0);
        const int    cnt = d.count[i];
        const uint32_t* __restrict__ it = d.u32 + wid * (W * d.cap) + lane;
#pragma unroll U
        for (int k = sub; k < cnt; k += T, it += 32)
        {
            const uint32_t c = *it;
            if constexpr (Mode == 8) { fx += __uint_as_float(c); continue; }
            const int j = static_cast<int>(c & 0x1ffffU);
            if constexpr (Mode == 7)
            {
                const uint4 pj = d.pBase[j];
                fx += __uint_as_float(pj.x); fy += __uint_as_float(pj.y); fz += __uint_as_float(pj.z);
                continue;
            }
            float3 r;
            if constexpr (Mode == 0)
            {
                const float4 xj = d.x[j];
                r = make_float3(xi.x - xj.x, xi.y - xj.y, xi.z - xj.z);
                if (c >> 31U) r = nbnxmDispDev(xi, xj, box, inv);
            }
            else
            {
                const uint4 pj = d.pBase[j];
                r = make_float3(float(int(pi.x - pj.x)) * sx,
                                float(int(pi.y - pj.y)) * sy,
                                float(int(pi.z - pj.z)) * sz);
            }
            const float2 lp  = d.lj16[(c >> 17U) & 255U];
            const float  rr  = fmaf(r.x, r.x, fmaf(r.y, r.y, r.z * r.z));
            const float  r2  = rcpApp(rr);
            const float  r6  = r2 * r2 * r2;
            const float  fac = (rr < d.rc2) ? fmaf(lp.y, r6, -lp.x) * r6 * r2 : 0.0f;
            fx = fmaf(r.x, fac, fx); fy = fmaf(r.y, fac, fy); fz = fmaf(r.z, fac, fz);
        }
        (void)inv; (void)sx; (void)sy; (void)sz; (void)xi; (void)pi;
    }
#pragma unroll
    for (int s = T / 2; s > 0; s >>= 1)
    {
        fx += __shfl_xor_sync(kAll, fx, s);
        fy += __shfl_xor_sync(kAll, fy, s);
        fz += __shfl_xor_sync(kAll, fz, s);
    }
    if (i < d.n && sub == 0) d.f[i] = make_float4(fx, fy, fz, 0.0f);
}

// ============================================================================
// Circular ghost-padded int16_t delta + Anton uint32 + warp-uniform pure-W + chunked CTA!
// Mode: 0=full LJ (all read lj16[ti*16+pj.w]), 1=pure-W warp-uniform fast path,
//       7=codes+pBase[i+d] load probe, 8=codes-only probe.
// ChunkK: consecutive warps processed sequentially by each warp (1 = standard round-robin;
//         >1 = persistent contiguous 3D slab per SM for 128 KB L1 reuse!).
// ============================================================================
template<int T, int V, int U, int Mode, int ChunkK, bool UseLdg, bool Vir, bool Ener>
__launch_bounds__(kBlock) __global__ void forceI16(Data d)
{
    constexpr int W = 32 / T; // atoms per warp
    constexpr int kWarpsPerBlock = kBlock / 32;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int sub    = lane % T;
    const int aInW   = lane / T;
    const int baseW  = blockIdx.x * (kWarpsPerBlock * ChunkK) + warp * ChunkK;
    const float sx   = static_cast<float>(d.box[0]) * 0x1p-32f;
    const float sy   = static_cast<float>(d.box[1]) * 0x1p-32f;
    const float sz   = static_cast<float>(d.box[2]) * 0x1p-32f;
    const float c6ww = d.c6ww, c12ww = d.c12ww, rc2 = d.rc2;
    const uint4* __restrict__ pBase = d.pBase;
    float accV = 0.0f, accE = 0.0f;

    auto loadP = [&](int idx) -> uint4 {
        uint4 v{};
        if constexpr (UseLdg) v = __ldg(&pBase[idx]);
        else v = pBase[idx];
        return v;
    };

    for (int ck = 0; ck < ChunkK; ++ck)
    {
        const int wid = baseW + ck;
        if (wid >= d.nGroups) break;
        const int i = wid * W + aInW;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        const bool isPure = (Mode == 1) && (d.pureW[wid] != 0U);
        if (i < d.n)
        {
            const uint4 pi  = (Mode != 8) ? loadP(i) : make_uint4(0, 0, 0, 0);
            const int   cnt = d.count[i];
            const short* __restrict__ it = d.i16 + wid * (W * d.cap) + lane * V;
            const uint4* __restrict__ piBase = pBase + i;
            const uint32_t tiBase = (pi.w & 15U) << 4U;

            auto evalOne = [&](int delta, bool valid, auto getParam) {
                const uint4 pj = UseLdg ? __ldg(&piBase[delta]) : piBase[delta];
                if constexpr (Mode == 7)
                {
                    fx += __uint_as_float(pj.x); fy += __uint_as_float(pj.y); fz += __uint_as_float(pj.z);
                    return;
                }
                const float rx  = float(int(pi.x - pj.x)) * sx;
                const float ry  = float(int(pi.y - pj.y)) * sy;
                const float rz  = float(int(pi.z - pj.z)) * sz;
                const float rr  = fmaf(rx, rx, fmaf(ry, ry, rz * rz));
                const float r2  = rcpApp(rr);
                const float r6  = r2 * r2 * r2;
                const bool  hit = (V == 1 || valid) && (rr < rc2);
                const float2 lp = getParam(pj.w);
                const float fac = hit ? fmaf(lp.y, r6, -lp.x) * r6 * r2 : 0.0f;
                fx = fmaf(rx, fac, fx); fy = fmaf(ry, fac, fy); fz = fmaf(rz, fac, fz);
                if constexpr (Vir) accV = fmaf(rr, fac, accV);
                if constexpr (Ener)
                {
                    if (hit)
                        accE += lp.y * (r6 * r6 + d.repShift) * (1.0f / 12.0f)
                                - lp.x * (r6 + d.dispShift) * (1.0f / 6.0f);
                }
            };

            auto runLoop = [&](auto getParam) {
#pragma unroll U
                for (int k = sub * V; k < cnt; k += T * V, it += 32 * V)
                {
                    if constexpr (V == 1)
                    {
                        const int d0 = it[0];
                        if constexpr (Mode == 8) fx += float(d0);
                        else evalOne(d0, true, getParam);
                    }
                    else if constexpr (V == 2)
                    {
                        const short2 w = *reinterpret_cast<const short2*>(it);
                        if constexpr (Mode == 8) fx += float(w.x + w.y);
                        else
                        {
                            evalOne(w.x, true, getParam);
                            evalOne(w.y, k + 1 < cnt, getParam);
                        }
                    }
                    else
                    {
                        const short4 w = *reinterpret_cast<const short4*>(it);
                        if constexpr (Mode == 8) fx += float(w.x + w.y + w.z + w.w);
                        else
                        {
                            evalOne(w.x, true, getParam);
                            evalOne(w.y, k + 1 < cnt, getParam);
                            evalOne(w.z, k + 2 < cnt, getParam);
                            evalOne(w.w, k + 3 < cnt, getParam);
                        }
                    }
                }
            };

            if (isPure)
            {
                runLoop([&](uint32_t) { return make_float2(c6ww, c12ww); });
            }
            else
            {
                runLoop([&](uint32_t tj) { return d.lj16[tiBase | (tj & 15U)]; });
            }
            (void)tiBase;
        }
#pragma unroll
        for (int s = T / 2; s > 0; s >>= 1)
        {
            fx += __shfl_xor_sync(kAll, fx, s);
            fy += __shfl_xor_sync(kAll, fy, s);
            fz += __shfl_xor_sync(kAll, fz, s);
        }
        if (i < d.n && sub == 0) d.f[i] = make_float4(fx, fy, fz, 0.0f);
    }
    flushAccum<Vir, Ener>(accV, accE, d.virTrace, d.epot);
    (void)sx; (void)sy; (void)sz; (void)c6ww; (void)c12ww;
}

// Also test non-interleaved block-tile chunking: ChunkK blocks share contiguous wid range
// (blockIdx.x processes [blockIdx.x*ChunkK .. (blockIdx.x+1)*ChunkK) groups of 4 warps).
template<int T, int V, int U, int ChunkK, bool UseLdg>
__launch_bounds__(kBlock) __global__ void forceI16Tile(Data d)
{
    constexpr int W = 32 / T;
    constexpr int kWarpsPerBlock = kBlock / 32;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int sub    = lane % T;
    const int aInW   = lane / T;
    const int baseW  = blockIdx.x * (kWarpsPerBlock * ChunkK);
    const float sx   = static_cast<float>(d.box[0]) * 0x1p-32f;
    const float sy   = static_cast<float>(d.box[1]) * 0x1p-32f;
    const float sz   = static_cast<float>(d.box[2]) * 0x1p-32f;
    const float c6ww = d.c6ww, c12ww = d.c12ww, rc2 = d.rc2;
    const uint4* __restrict__ pBase = d.pBase;

    for (int ck = 0; ck < ChunkK; ++ck)
    {
        const int wid = baseW + ck * kWarpsPerBlock + warp;
        if (wid >= d.nGroups) break;
        const int i = wid * W + aInW;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        const bool isPure = (d.pureW[wid] != 0U);
        if (i < d.n)
        {
            const uint4 pi  = UseLdg ? __ldg(&pBase[i]) : pBase[i];
            const int   cnt = d.count[i];
            const short* __restrict__ it = d.i16 + wid * (W * d.cap) + lane * V;
            const uint4* __restrict__ piBase = pBase + i;
            const uint32_t tiBase = (pi.w & 15U) << 4U;

            auto evalOne = [&](int delta, bool valid, float c6, float c12) {
                const uint4 pj  = UseLdg ? __ldg(&piBase[delta]) : piBase[delta];
                const float rx  = float(int(pi.x - pj.x)) * sx;
                const float ry  = float(int(pi.y - pj.y)) * sy;
                const float rz  = float(int(pi.z - pj.z)) * sz;
                const float rr  = fmaf(rx, rx, fmaf(ry, ry, rz * rz));
                const float r2  = rcpApp(rr);
                const float r6  = r2 * r2 * r2;
                const float fac = ((V == 1 || valid) && rr < rc2) ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
                fx = fmaf(rx, fac, fx); fy = fmaf(ry, fac, fy); fz = fmaf(rz, fac, fz);
            };
            if (isPure)
            {
#pragma unroll U
                for (int k = sub * V; k < cnt; k += T * V, it += 32 * V)
                {
                    if constexpr (V == 1) evalOne(it[0], true, c6ww, c12ww);
                    else if constexpr (V == 2)
                    {
                        const short2 w = *reinterpret_cast<const short2*>(it);
                        evalOne(w.x, true, c6ww, c12ww);
                        evalOne(w.y, k + 1 < cnt, c6ww, c12ww);
                    }
                    else
                    {
                        const short4 w = *reinterpret_cast<const short4*>(it);
                        evalOne(w.x, true, c6ww, c12ww);
                        evalOne(w.y, k + 1 < cnt, c6ww, c12ww);
                        evalOne(w.z, k + 2 < cnt, c6ww, c12ww);
                        evalOne(w.w, k + 3 < cnt, c6ww, c12ww);
                    }
                }
            }
            else
            {
#pragma unroll U
                for (int k = sub * V; k < cnt; k += T * V, it += 32 * V)
                {
                    auto stepMix = [&](int delta, bool valid) {
                        const uint4  pj  = UseLdg ? __ldg(&piBase[delta]) : piBase[delta];
                        const float2 lp  = d.lj16[tiBase | (pj.w & 15U)];
                        const float  rx  = float(int(pi.x - pj.x)) * sx;
                        const float  ry  = float(int(pi.y - pj.y)) * sy;
                        const float  rz  = float(int(pi.z - pj.z)) * sz;
                        const float  rr  = fmaf(rx, rx, fmaf(ry, ry, rz * rz));
                        const float  r2  = rcpApp(rr);
                        const float  r6  = r2 * r2 * r2;
                        const float  fac = ((V == 1 || valid) && rr < rc2) ? fmaf(lp.y, r6, -lp.x) * r6 * r2 : 0.0f;
                        fx = fmaf(rx, fac, fx); fy = fmaf(ry, fac, fy); fz = fmaf(rz, fac, fz);
                    };
                    if constexpr (V == 1) stepMix(it[0], true);
                    else if constexpr (V == 2)
                    {
                        const short2 w = *reinterpret_cast<const short2*>(it);
                        stepMix(w.x, true); stepMix(w.y, k + 1 < cnt);
                    }
                    else
                    {
                        const short4 w = *reinterpret_cast<const short4*>(it);
                        stepMix(w.x, true); stepMix(w.y, k + 1 < cnt);
                        stepMix(w.z, k + 2 < cnt); stepMix(w.w, k + 3 < cnt);
                    }
                }
            }
        }
#pragma unroll
        for (int s = T / 2; s > 0; s >>= 1)
        {
            fx += __shfl_xor_sync(kAll, fx, s);
            fy += __shfl_xor_sync(kAll, fy, s);
            fz += __shfl_xor_sync(kAll, fz, s);
        }
        if (i < d.n && sub == 0) d.f[i] = make_float4(fx, fy, fz, 0.0f);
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
    const float box[3] = { static_cast<float>(h.box[0]), static_cast<float>(h.box[1]), static_cast<float>(h.box[2]) };
    const float inv[3] = { 1.0f / box[0], 1.0f / box[1], 1.0f / box[2] };
    const float rc2    = h.rvdw * h.rvdw;
    const int   g      = std::max(3, static_cast<int>(box[0] / (h.rvdw + 0.05f)));
    std::vector<std::vector<int>> cells(static_cast<size_t>(g * g * g));
    auto wi = [](float v, float b, int m) {
        float w = v - std::floor(v / b) * b;
        return std::min(m - 1, std::max(0, static_cast<int>(w / b * m)));
    };
    for (int s = 0; s < n; ++s)
        cells[(wi(slotX[s].z, box[2], g) * g + wi(slotX[s].y, box[1], g)) * g + wi(slotX[s].x, box[0], g)].push_back(s);
    CpuRef ref;
    ref.fx.assign(n, 0.0); ref.fy.assign(n, 0.0); ref.fz.assign(n, 0.0);
    for (int iz = 0; iz < g; ++iz)
        for (int iy = 0; iy < g; ++iy)
            for (int ix = 0; ix < g; ++ix)
            {
                const auto& ci = cells[(iz * g + iy) * g + ix];
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            const auto& cj = cells[(((iz + dz + g) % g) * g + ((iy + dy + g) % g)) * g + ((ix + dx + g) % g)];
                            for (int i : ci)
                                for (int j : cj)
                                {
                                    if (j <= i) continue;
                                    if (hostExcluded(h, origOfSlot[i], origOfSlot[j])) continue;
                                    float rx, ry, rz;
                                    nbnxmDispHost(slotX[i].x, slotX[i].y, slotX[i].z,
                                                  slotX[j].x, slotX[j].y, slotX[j].z, box, inv, rx, ry, rz);
                                    const double rr = double(rx) * rx + double(ry) * ry + double(rz) * rz;
                                    if (rr < double(rc2))
                                    {
                                        const uint32_t ti = fbits(slotX[i].w), tj = fbits(slotX[j].w);
                                        const auto&    lp = h.lj[ti * h.nTypes + tj];
                                        const double   r2 = 1.0 / rr, r6 = r2 * r2 * r2;
                                        const double   fac = (double(lp.c12x12) * r6 - double(lp.c6x6)) * r6 * r2;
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
                   const CpuRef& ref, bool chkV, bool chkE, double& rF, double& rV, double& rE)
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
    if (chkV) { double v = 0; CUDA_CHECK(cudaMemcpy(&v, dV, 8, cudaMemcpyDeviceToHost)); rV = std::fabs(v - ref.virTrace) / std::fabs(ref.virTrace); }
    if (chkE) { double e = 0; CUDA_CHECK(cudaMemcpy(&e, dE, 8, cudaMemcpyDeviceToHost)); rE = std::fabs(e - ref.epot) / std::fabs(ref.epot); }
    if (!(rF < 5e-5) || (chkV && !(rV < 5e-5)) || (chkE && !(rE < 5e-5)))
    {
        std::printf("  FAIL %s: relF=%.3e relV=%.3e relE=%.3e\n", name, rF, rV, rE);
        ++g_fail;
    }
}

static void runCase(const HostSystem& h, int sortG, float rIn, const char* tag, cudaStream_t stream)
{
    const int   n      = h.size();
    const float box[3] = { static_cast<float>(h.box[0]), static_cast<float>(h.box[1]), static_cast<float>(h.box[2]) };
    const float inv[3] = { 1.0f / box[0], 1.0f / box[1], 1.0f / box[2] };

    // Sort in Astra V16 (iz, iy, ix) cell order, and also sort each row's neighbor list by j
    // for maximum L1 spatial locality when iterating across neighbors.
    std::vector<int> origOfSlot(n);
    std::vector<int> key(n);
    auto wrap = [](float v, float b) {
        float w = v - std::floor(v / b) * b;
        if (w >= b) w -= b;
        if (w < 0.0f) w = 0.0f;
        return w;
    };
    for (int oi = 0; oi < n; ++oi)
    {
        origOfSlot[oi] = oi;
        const int ix = std::min(sortG - 1, static_cast<int>(wrap(h.x[oi].x, box[0]) * sortG / box[0]));
        const int iy = std::min(sortG - 1, static_cast<int>(wrap(h.x[oi].y, box[1]) * sortG / box[1]));
        const int iz = std::min(sortG - 1, static_cast<int>(wrap(h.x[oi].z, box[2]) * sortG / box[2]));
        key[oi] = (iz * sortG + iy) * sortG + ix;
    }
    std::stable_sort(origOfSlot.begin(), origOfSlot.end(), [&](int a, int b) { return key[a] < key[b]; });
    std::vector<float4> slotX(n);
    for (int s = 0; s < n; ++s)
    {
        const int oi = origOfSlot[s];
        slotX[s] = make_float4(wrap(h.x[oi].x, box[0]), wrap(h.x[oi].y, box[1]), wrap(h.x[oi].z, box[2]),
                               ubits(static_cast<uint32_t>(h.x[oi].type)));
    }

    // Build exact 1x1 atom neighbor list on coarse 3x3x3 cell grid.
    const int cg = std::max(3, static_cast<int>(box[0] / (rIn + 0.01f)));
    std::vector<std::vector<int>> cells(cg * cg * cg);
    for (int s = 0; s < n; ++s)
    {
        const int ix = std::min(cg - 1, static_cast<int>(slotX[s].x * cg / box[0]));
        const int iy = std::min(cg - 1, static_cast<int>(slotX[s].y * cg / box[1]));
        const int iz = std::min(cg - 1, static_cast<int>(slotX[s].z * cg / box[2]));
        cells[(iz * cg + iy) * cg + ix].push_back(s);
    }
    const float r2 = rIn * rIn;
    std::vector<std::vector<uint32_t>> rowsU(n);
    std::vector<std::vector<int>>      rowsJ(n);
    std::vector<int>                   counts(n);
    std::vector<uint8_t>               rowPure(n, 0);
    int maxRow = 0, maxAbsDelta = 0;
    size_t totPairs = 0;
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
                            {
                                const uint32_t ti = fbits(slotX[i].w);
                                for (int j : cj)
                                {
                                    if (j == i) continue;
                                    if (hostExcluded(h, origOfSlot[i], origOfSlot[j])) continue;
                                    float rx, ry, rz;
                                    nbnxmDispHost(slotX[i].x, slotX[i].y, slotX[i].z,
                                                  slotX[j].x, slotX[j].y, slotX[j].z, box, inv, rx, ry, rz);
                                    if (rx * rx + ry * ry + rz * rz < r2)
                                    {
                                        const bool central = (std::rintf((slotX[i].x - slotX[j].x) * inv[0]) == 0.0f
                                                              && std::rintf((slotX[i].y - slotX[j].y) * inv[1]) == 0.0f
                                                              && std::rintf((slotX[i].z - slotX[j].z) * inv[2]) == 0.0f);
                                        const uint32_t tj = fbits(slotX[j].w);
                                        const uint32_t code = uint32_t(j) | ((ti * 16U + tj) << 17U) | (central ? 0U : 0x80000000U);
                                        rowsU[i].push_back(code);
                                        rowsJ[i].push_back(j);
                                    }
                                }
                            }
                        }
            }
    for (int i = 0; i < n; ++i)
    {
        // Sort neighbor list by circular slot distance / cell order (rowsJ is already in cell order,
        // and we sort by j for consistent L1 cache-line reuse across lanes).
        std::sort(rowsJ[i].begin(), rowsJ[i].end());
        std::sort(rowsU[i].begin(), rowsU[i].end(),
                  [](uint32_t a, uint32_t b) { return (a & 0x1ffffU) < (b & 0x1ffffU); });
        counts[i] = static_cast<int>(rowsJ[i].size());
        maxRow    = std::max(maxRow, counts[i]);
        totPairs += counts[i];
        bool pw = (static_cast<int>(fbits(slotX[i].w)) == h.waterType);
        for (int j : rowsJ[i])
        {
            if (static_cast<int>(fbits(slotX[j].w)) != h.waterType) pw = false;
            int d = j - i;
            if (d > n / 2) d -= n;
            if (d < -n / 2) d += n;
            maxAbsDelta = std::max(maxAbsDelta, std::abs(d));
        }
        rowPure[i] = pw ? 1 : 0;
    }
    const int cap = (maxRow + 15) & ~15;
    if (maxAbsDelta > kPad || maxAbsDelta > 32767)
    {
        std::fprintf(stderr, "DeltaOverflow %d > kPad %d\n", maxAbsDelta, kPad);
        std::exit(1);
    }

    const auto ref0 = computeRef(h, slotX, origOfSlot);
    std::vector<float4> dispX = slotX;
    uint32_t rng = 0x2468ace1U;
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
    std::vector<float2> lj(256, make_float2(0.0f, 0.0f));
    for (int a = 0; a < h.nTypes; ++a)
        for (int b = 0; b < h.nTypes; ++b)
            lj[a * 16 + b] = make_float2(h.lj[a * h.nTypes + b].c6x6, h.lj[a * h.nTypes + b].c12x12);
    float2* dlj = upload(lj);
    std::vector<double> bv = { h.box[0], h.box[1], h.box[2] };
    double* dbox = upload(bv);
    double *dV = nullptr, *dE = nullptr;
    CUDA_CHECK(cudaMalloc(&dV, 8)); CUDA_CHECK(cudaMalloc(&dE, 8));
    int* dcnt = upload(counts);

    const int bPack = (n + 255) / 256;
    const double usPack32 = timeGraphUs(stream, 80, 11, [&]() { packUint4GhostKernel<false><<<bPack, 256, 0, stream>>>(dx, dbox, n, kPad, dpBase); });
    const double usPack64 = timeGraphUs(stream, 80, 11, [&]() { packUint4GhostKernel<true><<<bPack, 256, 0, stream>>>(dx, dbox, n, kPad, dpBase); });
    packUint4GhostKernel<true><<<bPack, 256, 0, stream>>>(dx, dbox, n, kPad, dpBase);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::printf("\n=== %s (sort=%d^3, r=%.3f, pairs=%.3fM, mean=%.1f, max=%d, cap=%d, max|d|=%d, u32=%.2fMB, i16=%.2fMB) ===\n",
                tag, sortG, rIn, totPairs / 1e6, double(totPairs) / n, maxRow, cap, maxAbsDelta,
                totPairs * 4.0 / 1e6, totPairs * 2.0 / 1e6);
    std::printf("  packUint4+ghostCopy: fp32=%.2f us  fp64=%.2f us\n", usPack32, usPack64);

    auto runLayout = [&](auto tTag, auto vTag) {
        constexpr int T = decltype(tTag)::value;
        constexpr int V = decltype(vTag)::value;
        constexpr int W = 32 / T;
        const int nG = (n + W - 1) / W;
        std::vector<uint32_t> hU32(size_t(nG) * W * cap, 0U);
        std::vector<short>    hI16(size_t(nG) * W * cap, 0);
        std::vector<uint8_t>  hPW(nG, 0);
        int nPureG = 0;
        for (int wid = 0; wid < nG; ++wid)
        {
            bool pw = true;
            for (int a = 0; a < W; ++a)
            {
                const int i = wid * W + a;
                if (i >= n) continue;
                pw &= (rowPure[i] != 0);
                const int c = counts[i];
                for (int k = 0; k < c; ++k)
                {
                    if constexpr (V == 1)
                        hU32[size_t(wid) * (W * cap) + (k / T) * 32 + a * T + (k % T)] = rowsU[i][k];
                }
                const int cp = ((c + V - 1) / V) * V;
                for (int k = 0; k < cp; ++k)
                {
                    const int j = rowsJ[i][std::min(k, c - 1)];
                    int dl = j - i;
                    if (dl > n / 2) dl -= n;
                    if (dl < -n / 2) dl += n;
                    hI16[size_t(wid) * (W * cap) + (k / (T * V)) * 32 * V + (a * T + (k / V) % T) * V + (k % V)] =
                            static_cast<short>(dl);
                }
            }
            hPW[wid] = pw ? 1 : 0;
            nPureG += pw ? 1 : 0;
        }
        uint32_t* dU32 = (V == 1) ? upload(hU32) : nullptr;
        short*    dI16 = upload(hI16);
        uint8_t*  dPW  = upload(hPW);
        const auto& ww = h.lj[h.waterType * h.nTypes + h.waterType];
        Data d{ dx, dpBase, df, dlj, dbox, dcnt, dU32, dI16, dPW, dV, dE,
                ww.c6x6, ww.c12x12, h.rvdw * h.rvdw, h.dispShift, h.repShift, n, cap, nG };
        const int blk = (nG * 32 + kBlock - 1) / kBlock;
        std::printf("  --- T=%d V=%d (W=%d atoms/warp, pureW_warps=%d/%d = %.1f%%) ---\n",
                    T, V, W, nPureG, nG, 100.0 * nPureG / nG);

        if constexpr (V == 1)
        {
            const double u8 = timeGraphUs(stream, 80, 11, [&]() { forceU32<T, 4, 8><<<blk, kBlock, 0, stream>>>(d); });
            const double u7 = timeGraphUs(stream, 80, 11, [&]() { forceU32<T, 4, 7><<<blk, kBlock, 0, stream>>>(d); });
            const double u0 = timeGraphUs(stream, 80, 11, [&]() { forceU32<T, 4, 0><<<blk, kBlock, 0, stream>>>(d); });
            double rF, rV, rE;
            forceU32<T, 4, 0><<<blk, kBlock, 0, stream>>>(d); CUDA_CHECK(cudaStreamSynchronize(stream));
            verify("U32_M0", n, df, dV, dE, ref0, false, false, rF, rV, rE);
            const double u2 = timeGraphUs(stream, 80, 11, [&]() { forceU32<T, 4, 2><<<blk, kBlock, 0, stream>>>(d); });
            double rF2;
            forceU32<T, 4, 2><<<blk, kBlock, 0, stream>>>(d); CUDA_CHECK(cudaStreamSynchronize(stream));
            verify("U32_M2", n, df, dV, dE, ref0, false, false, rF2, rV, rE);
            std::printf("    U32 baseline    | codes=%5.2f  +p=%5.2f  M0=%5.2f (%.1e)  M2_u32pbc=%5.2f (%.1e)\n",
                        u8, u7, u0, rF, u2, rF2);
        }

        const double i8 = timeGraphUs(stream, 80, 11, [&]() { forceI16<T, V, 2, 8, 1, false, false, false><<<blk, kBlock, 0, stream>>>(d); });
        const double i7 = timeGraphUs(stream, 80, 11, [&]() { forceI16<T, V, 2, 7, 1, false, false, false><<<blk, kBlock, 0, stream>>>(d); });
        std::printf("    I16 probes      | codes=%5.2f  +p=%5.2f us\n", i8, i7);

        auto benchI16 = [&](const char* lbl, auto fn, int nb, bool doCheck, auto fnV, auto fnE) {
            const double us = timeGraphUs(stream, 80, 11, [&]() { fn(nb); });
            if (doCheck)
            {
                double rF, rV, rE, rFD;
                CUDA_CHECK(cudaMemsetAsync(dV, 0, 8, stream));
                CUDA_CHECK(cudaMemsetAsync(dE, 0, 8, stream));
                fnE(nb); CUDA_CHECK(cudaStreamSynchronize(stream));
                verify(lbl, n, df, dV, dE, ref0, true, true, rF, rV, rE);
                const double usV = timeGraphUs(stream, 80, 11, [&]() { fnV(nb); });
                // Displaced check (no rebuild!) + FP32 pack check on displaced
                CUDA_CHECK(cudaMemcpyAsync(dx, dispX.data(), n * sizeof(float4), cudaMemcpyHostToDevice, stream));
                packUint4GhostKernel<false><<<bPack, 256, 0, stream>>>(dx, dbox, n, kPad, dpBase);
                fn(nb); CUDA_CHECK(cudaStreamSynchronize(stream));
                double dv0, de0;
                verify(lbl, n, df, dV, dE, refD, false, false, rFD, dv0, de0);
                CUDA_CHECK(cudaMemcpyAsync(dx, slotX.data(), n * sizeof(float4), cudaMemcpyHostToDevice, stream));
                packUint4GhostKernel<true><<<bPack, 256, 0, stream>>>(dx, dbox, n, kPad, dpBase);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::printf("    %-18s | pln=%5.2f  vir=%5.2f us | relF=%.1e relV=%.1e relE=%.1e disp32F=%.1e\n",
                            lbl, us, usV, rF, rV, rE, rFD);
            }
            else
            {
                double rF, rV, rE;
                fn(nb); CUDA_CHECK(cudaStreamSynchronize(stream));
                verify(lbl, n, df, dV, dE, ref0, false, false, rF, rV, rE);
                std::printf("    %-18s | pln=%5.2f us | relF=%.1e\n", lbl, us, rF);
            }
        };

        auto noop = [](int) {};
        benchI16("I16 all u2", [&](int b) { forceI16<T, V, 2, 0, 1, false, false, false><<<b, kBlock, 0, stream>>>(d); }, blk, false, noop, noop);
        benchI16("I16 WW  u1", [&](int b) { forceI16<T, V, 1, 1, 1, false, false, false><<<b, kBlock, 0, stream>>>(d); }, blk, false, noop, noop);
        benchI16("I16 WW  u2", [&](int b) { forceI16<T, V, 2, 1, 1, false, false, false><<<b, kBlock, 0, stream>>>(d); }, blk, true,
                 [&](int b) { forceI16<T, V, 2, 1, 1, false, true, false><<<b, kBlock, 0, stream>>>(d); },
                 [&](int b) { forceI16<T, V, 2, 1, 1, false, true, true><<<b, kBlock, 0, stream>>>(d); });
        benchI16("I16 WW  u4", [&](int b) { forceI16<T, V, 4, 1, 1, false, false, false><<<b, kBlock, 0, stream>>>(d); }, blk, false, noop, noop);
        benchI16("I16 WW  u2 ldg", [&](int b) { forceI16<T, V, 2, 1, 1, true, false, false><<<b, kBlock, 0, stream>>>(d); }, blk, false, noop, noop);
        // Contiguous chunked CTA locality (K=2, 4, 8, 16)
        constexpr int kWpB = kBlock / 32;
        benchI16("I16 WW  K=4", [&](int b) { forceI16<T, V, 2, 1, 4, true, false, false><<<b, kBlock, 0, stream>>>(d); }, (nG + kWpB * 4 - 1) / (kWpB * 4), false, noop, noop);
        benchI16("I16 WW  K=8", [&](int b) { forceI16<T, V, 2, 1, 8, true, false, false><<<b, kBlock, 0, stream>>>(d); }, (nG + kWpB * 8 - 1) / (kWpB * 8), false, noop, noop);
        benchI16("I16 Tile K=4", [&](int b) { forceI16Tile<T, V, 2, 4, true><<<b, kBlock, 0, stream>>>(d); }, (nG + kWpB * 4 - 1) / (kWpB * 4), false, noop, noop);
        benchI16("I16 Tile K=8", [&](int b) { forceI16Tile<T, V, 2, 8, true><<<b, kBlock, 0, stream>>>(d); }, (nG + kWpB * 8 - 1) / (kWpB * 8), false, noop, noop);
        benchI16("I16 Tile K=16", [&](int b) { forceI16Tile<T, V, 2, 16, true><<<b, kBlock, 0, stream>>>(d); }, (nG + kWpB * 16 - 1) / (kWpB * 16), false, noop, noop);

        if (dU32) cudaFree(dU32);
        cudaFree(dI16); cudaFree(dPW);
    };

    runLayout(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    runLayout(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    runLayout(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
    runLayout(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
    runLayout(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});

    cudaFree(dx); cudaFree(df); cudaFree(dpAlloc); cudaFree(dlj); cudaFree(dbox);
    cudaFree(dV); cudaFree(dE); cudaFree(dcnt);
}

} // namespace neon_u16

int main(int argc, char** argv)
{
    if (argc < 2) { std::fprintf(stderr, "Usage: %s <B.cgl>\n", argv[0]); return 2; }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    const HostSystem h = HostSystem::load(argv[1]);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    neon_u16::runCase(h, 20, 1.263f, "B s=8 (1,1)", stream);
    neon_u16::runCase(h, 20, 1.170f, "B s=4 (1,1)", stream);
    neon_u16::runCase(h, 30, 1.263f, "B s=8 (1,1) fine", stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\n%s (%d failures).\n",
                neon_u16::g_fail == 0 ? "ALL I16-U32 PARITY CHECKS PASSED" : "I16-U32 PARITY FAILED",
                neon_u16::g_fail);
    return neon_u16::g_fail == 0 ? 0 : 1;
}
