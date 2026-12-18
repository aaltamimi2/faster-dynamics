// Standalone NBNXM-style 4x4 / 8x4 / 4x8 cluster-list zero-charge LJ-only NB & prune lab.
//
// Motivation: on System B (67,566 CG beads, 96.47% W, q == 0), 1x1 atom lists (compact::lj &
// 16-bit astra_water_lab) hit ~18-21 us/step due to 4.60M uncoalesced random x[j] gathers
// (0 reuse across i) and 18.4 MB list reads, plus ~63 us per 1x1 atom prune.
// Packing atoms into NBNXM-style 2D (x,y) z-sorted columns (padded with distant unique dummy
// sentinels) gives:
//   - 4x/8x x[j] reuse via coalesced 64-B/128-B contiguous cluster loads (0 scattered gathers)
//   - ~0.7-1.5 MB uint16_t cj lists (12-25x smaller than 18.4 MB)
//   - ~91% pure W-W cluster pairs (0 params load, 0 exclusion mask, 0 charge, 0 i==j check)
//   - smaller calcVerletBufferSize(4,4) radii (outer 1.669 nm, s=8 inner 1.218 nm, s=5 1.169 nm)
//   - ~10x faster cluster pruning (1.3M outer cluster pairs vs 5.9M atom pairs)
//
// 100% general orthorhombic zero-charge CG LJ + potential-shift (no hardcoded atom counts,
// exact FP32 positions and LJ law, exact per-pair exclusion masks, fixed integer shifts valid
// without wrapping between rebuilds). Verified against exact FP64 CPU reference on step-0 and
// displaced unwrapped coordinates (no rebuild), across Plain, Trace1 virial, and Ener modes.
//
// Compile on sm_89:
//   nvcc -std=c++17 -O3 -arch=sm_89 --ptxas-options=-v -Xcompiler -Wall,-Wextra,-Werror -Isrc src/neon_cluster_nb_lab.cu -o neon_cluster_nb_lab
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
#include <string>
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

namespace neon_cl
{

constexpr unsigned kAll    = 0xffffffffU;
constexpr int      kBlock  = 128;
constexpr int      kCentralShift = 13; // (0+1)*9 + (0+1)*3 + (0+1)
constexpr uint32_t kMaxClusters  = 65535U;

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

static bool hostExcluded(const HostSystem& h, int oi, int oj)
{
    if (oi < 0 || oj < 0) return false;
    auto beg = h.exclAtoms.begin() + h.exclStart[static_cast<size_t>(oi)];
    auto end = h.exclAtoms.begin() + h.exclStart[static_cast<size_t>(oi + 1)];
    return std::binary_search(beg, end, oj);
}

struct CpuForceRef
{
    std::vector<double> fx, fy, fz;
    double              virTrace = 0.0;
    double              epot     = 0.0;
};

static CpuForceRef computeCpuRef(const HostSystem& h, const std::vector<float4>& slotX,
                                 const std::vector<int>& origOfSlot)
{
    const int   n      = h.size();
    const int   nSlots = static_cast<int>(slotX.size());
    const float box[3] = { static_cast<float>(h.box[0]), static_cast<float>(h.box[1]), static_cast<float>(h.box[2]) };
    const float inv[3] = { 1.0f / box[0], 1.0f / box[1], 1.0f / box[2] };
    const float rc2    = h.rvdw * h.rvdw;

    // Collect real slots in orig order.
    std::vector<int> realSlots;
    realSlots.reserve(static_cast<size_t>(n));
    for (int s = 0; s < nSlots; ++s)
    {
        if (origOfSlot[static_cast<size_t>(s)] >= 0) realSlots.push_back(s);
    }
    if (static_cast<int>(realSlots.size()) != n)
    {
        std::fprintf(stderr, "Real slot count mismatch %zu != %d\n", realSlots.size(), n);
        std::exit(1);
    }

    const int gx = std::max(3, static_cast<int>(box[0] / (h.rvdw + 0.05f)));
    const int gy = std::max(3, static_cast<int>(box[1] / (h.rvdw + 0.05f)));
    const int gz = std::max(3, static_cast<int>(box[2] / (h.rvdw + 0.05f)));
    std::vector<std::vector<int>> cells(static_cast<size_t>(gx * gy * gz));
    auto wi = [](float v, float b, int g) {
        float w = v - std::floor(v / b) * b;
        return std::min(g - 1, std::max(0, static_cast<int>(w / b * g)));
    };
    for (int s : realSlots)
    {
        const float4 p = slotX[static_cast<size_t>(s)];
        cells[static_cast<size_t>((wi(p.x, box[0], gx) * gy + wi(p.y, box[1], gy)) * gz
                                  + wi(p.z, box[2], gz))]
                .push_back(s);
    }

    CpuForceRef ref;
    ref.fx.assign(static_cast<size_t>(n), 0.0);
    ref.fy.assign(static_cast<size_t>(n), 0.0);
    ref.fz.assign(static_cast<size_t>(n), 0.0);
    for (int ix = 0; ix < gx; ++ix)
        for (int iy = 0; iy < gy; ++iy)
            for (int iz = 0; iz < gz; ++iz)
            {
                const auto& ci = cells[static_cast<size_t>((ix * gy + iy) * gz + iz)];
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dz = -1; dz <= 1; ++dz)
                        {
                            const auto& cj = cells[static_cast<size_t>(
                                    (((ix + dx + gx) % gx) * gy + ((iy + dy + gy) % gy)) * gz
                                    + ((iz + dz + gz) % gz))];
                            for (int i : ci)
                            {
                                const int oi = origOfSlot[static_cast<size_t>(i)];
                                for (int j : cj)
                                {
                                    if (j <= i) continue;
                                    const int oj = origOfSlot[static_cast<size_t>(j)];
                                    if (hostExcluded(h, oi, oj)) continue;
                                    const float4 a = slotX[static_cast<size_t>(i)];
                                    const float4 b = slotX[static_cast<size_t>(j)];
                                    float rx, ry, rz;
                                    nbnxmDispHost(a.x, a.y, a.z, b.x, b.y, b.z, box, inv, rx, ry, rz);
                                    const double rr = double(rx) * rx + double(ry) * ry + double(rz) * rz;
                                    if (rr < double(rc2))
                                    {
                                        const uint32_t ti = fbits(a.w);
                                        const uint32_t tj = fbits(b.w);
                                        const auto&    lp = h.lj[static_cast<size_t>(ti * h.nTypes + tj)];
                                        const double   r2 = 1.0 / rr;
                                        const double   r6 = r2 * r2 * r2;
                                        const double   fac = (double(lp.c12x12) * r6 - double(lp.c6x6)) * r6 * r2;
                                        ref.fx[static_cast<size_t>(oi)] += rx * fac;
                                        ref.fy[static_cast<size_t>(oi)] += ry * fac;
                                        ref.fz[static_cast<size_t>(oi)] += rz * fac;
                                        ref.fx[static_cast<size_t>(oj)] -= rx * fac;
                                        ref.fy[static_cast<size_t>(oj)] -= ry * fac;
                                        ref.fz[static_cast<size_t>(oj)] -= rz * fac;
                                        ref.virTrace += -0.5 * rr * fac;
                                        ref.epot += double(lp.c12x12) * (r6 * r6 + double(h.repShift)) / 12.0
                                                    - double(lp.c6x6) * (r6 + double(h.dispShift)) / 6.0;
                                    }
                                }
                            }
                        }
            }
    return ref;
}

template<int RcpMode>
__device__ __forceinline__ float invR2(float rr)
{
    float out = 0.0f;
    if constexpr (RcpMode == 0)
    {
        const float r1 = rsqrtf(rr);
        out            = r1 * r1;
    }
    else if constexpr (RcpMode == 1)
    {
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(rr));
    }
    else
    {
        float r1;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(rr));
        out = r1 * r1;
    }
    return out;
}

__device__ __forceinline__ float3 decodeShift(uint32_t sIdx, float bx, float by, float bz)
{
    const int qx = static_cast<int>(sIdx / 9U) - 1;
    const int r  = static_cast<int>(sIdx - static_cast<uint32_t>(qx + 1) * 9U);
    const int qy = (r / 3) - 1;
    const int qz = (r - (qy + 1) * 3) - 1;
    return make_float3(static_cast<float>(qx) * bx, static_cast<float>(qy) * by, static_cast<float>(qz) * bz);
}

struct ClusterData
{
    const float4* __restrict__ x;
    float4* __restrict__ f;
    const float2* __restrict__ lj16;
    const double* __restrict__ box;
    const int* __restrict__ ww0PairOff; // offset into uint32_t (2 x uint16_t) array for 4x4, else uint16_t off
    const uint32_t* __restrict__ ww0Pairs;
    const uint16_t* __restrict__ ww0;
    const int* __restrict__ wwPOff;
    const uint32_t* __restrict__ wwP;
    const int* __restrict__ mixOff;
    const uint32_t* __restrict__ mix;
    const uint32_t* __restrict__ mixMask; // 16 bits used for 4x4, 32 bits used for 8x4 / 4x8
    double* __restrict__ virTrace;
    double* __restrict__ epot;
    float c6ww, c12ww, rc2, dispShift, repShift;
    int   nCi, nCj;
};

template<bool Vir, bool Ener>
__device__ __forceinline__ void flushBlockAccum(float accV, float accE, double scaleV, double scaleE,
                                                double* virOut, double* eOut)
{
    if constexpr (Vir || Ener)
    {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        __shared__ float shV[kBlock / 32];
        __shared__ float shE[Ener ? (kBlock / 32) : 1];
        if constexpr (!Ener)
        {
            const float u_ = Ener ? shE[0] : 0.0f;
            (void)u_;
        }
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
                atomicAdd(virOut, scaleV * s);
            }
            if constexpr (Ener)
            {
                double s = 0.0;
#pragma unroll
                for (int w = 0; w < kBlock / 32; ++w) s += shE[w];
                atomicAdd(eOut, scaleE * s);
            }
        }
    }
}

// ============================================================================
// 1) F4x4: Full-list (0 atomics), 1 warp (32 lanes) = 1 ci (4 atoms) x 2 cj (4 atoms each).
//    half = lane >> 4, il = lane & 3, jl = (lane >> 2) & 3.
// ============================================================================
template<int RcpMode, int Unroll, bool Vir, bool Ener>
__launch_bounds__(kBlock) __global__ void forceF4x4(ClusterData d)
{
    const int ci = (blockIdx.x * kBlock + threadIdx.x) >> 5;
    float accV = 0.0f, accE = 0.0f;
    if (ci < d.nCi)
    {
        const int    lane = threadIdx.x & 31;
        const int    half = lane >> 4;
        const int    il   = lane & 3;
        const int    jl   = (lane >> 2) & 3;
        const float4 a    = __ldg(&d.x[ci * 4 + il]);
        const float  ax = a.x, ay = a.y, az = a.z;
        const float  c6 = d.c6ww, c12 = d.c12ww, rc2 = d.rc2;
        float        fx = 0.0f, fy = 0.0f, fz = 0.0f;

        // Bucket 0: pure W-W central (2 uint16_t cj per uint32_t load, padded with dummyCj = nCj).
        const int p0 = d.ww0PairOff[ci];
        const int p1 = d.ww0PairOff[ci + 1];
        const uint32_t* __restrict__ pPtr = d.ww0Pairs;
#pragma unroll Unroll
        for (int k = p0; k < p1; ++k)
        {
            const uint32_t pair = __ldg(&pPtr[k]);
            const uint32_t cj   = half ? (pair >> 16U) : (pair & 0xffffU);
            const float4   b    = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
            const float    dx   = ax - b.x;
            const float    dy   = ay - b.y;
            const float    dz   = az - b.z;
            const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            const float    r2   = invR2<RcpMode>(rr);
            const float    r6   = r2 * r2 * r2;
            const bool     hit  = (rr < rc2);
            const float    fac  = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
            fx                  = fmaf(dx, fac, fx);
            fy                  = fmaf(dy, fac, fy);
            fz                  = fmaf(dz, fac, fz);
            if constexpr (Vir) accV = fmaf(rr, fac, accV);
            if constexpr (Ener)
            {
                if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
            }
        }

        // Bucket 1: pure W-W periodic.
        const int w0 = d.wwPOff[ci];
        const int w1 = d.wwPOff[ci + 1];
        const int m0 = d.mixOff[ci];
        const int m1 = d.mixOff[ci + 1];
        if (w0 < w1 || m0 < m1)
        {
            const float bx = static_cast<float>(d.box[0]);
            const float by = static_cast<float>(d.box[1]);
            const float bz = static_cast<float>(d.box[2]);
            for (int k = w0; k < w1; k += 2)
            {
                const int      idx  = k + half;
                const uint32_t word = (idx < w1) ? __ldg(&d.wwP[idx]) : (static_cast<uint32_t>(d.nCj) | (kCentralShift << 16U));
                const uint32_t cj   = word & 0xffffU;
                const float3   sh   = decodeShift(word >> 16U, bx, by, bz);
                const float4   b    = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
                const float    dx   = ax - (b.x + sh.x);
                const float    dy   = ay - (b.y + sh.y);
                const float    dz   = az - (b.z + sh.z);
                const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                const float    r2   = invR2<RcpMode>(rr);
                const float    r6   = r2 * r2 * r2;
                const bool     hit  = (rr < rc2);
                const float    fac  = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
                fx                  = fmaf(dx, fac, fx);
                fy                  = fmaf(dy, fac, fy);
                fz                  = fmaf(dz, fac, fz);
                if constexpr (Vir) accV = fmaf(rr, fac, accV);
                if constexpr (Ener)
                {
                    if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
                }
            }
            if (m0 < m1)
            {
                const uint32_t tiBase = (__float_as_uint(a.w) & 15U) << 4U;
                const int      bit    = il * 4 + jl;
                for (int k = m0; k < m1; k += 2)
                {
                    const int      idx  = k + half;
                    const uint32_t word = (idx < m1) ? __ldg(&d.mix[idx]) : (static_cast<uint32_t>(d.nCj) | (kCentralShift << 16U));
                    const uint32_t mask = (idx < m1) ? __ldg(&d.mixMask[idx]) : 0U;
                    const uint32_t cj   = word & 0xffffU;
                    const float3   sh   = decodeShift(word >> 16U, bx, by, bz);
                    const float4   b    = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
                    const float    dx   = ax - (b.x + sh.x);
                    const float    dy   = ay - (b.y + sh.y);
                    const float    dz   = az - (b.z + sh.z);
                    const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                    if (rr < rc2 && ((mask >> bit) & 1U))
                    {
                        const float2 lp  = __ldg(&d.lj16[tiBase | (__float_as_uint(b.w) & 15U)]);
                        const float  r2  = invR2<RcpMode>(rr);
                        const float  r6  = r2 * r2 * r2;
                        const float  fac = fmaf(lp.y, r6, -lp.x) * r6 * r2;
                        fx               = fmaf(dx, fac, fx);
                        fy               = fmaf(dy, fac, fy);
                        fz               = fmaf(dz, fac, fz);
                        if constexpr (Vir) accV = fmaf(rr, fac, accV);
                        if constexpr (Ener)
                            accE += lp.y * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - lp.x * (r6 + d.dispShift) * (1.0f / 6.0f);
                    }
                }
            }
        }

        // Reduce across jl (xor 4, 8) and across the 2 halves (xor 16).
        fx += __shfl_xor_sync(kAll, fx, 4); fy += __shfl_xor_sync(kAll, fy, 4); fz += __shfl_xor_sync(kAll, fz, 4);
        fx += __shfl_xor_sync(kAll, fx, 8); fy += __shfl_xor_sync(kAll, fy, 8); fz += __shfl_xor_sync(kAll, fz, 8);
        fx += __shfl_xor_sync(kAll, fx, 16); fy += __shfl_xor_sync(kAll, fy, 16); fz += __shfl_xor_sync(kAll, fz, 16);
        if (lane < 4) d.f[ci * 4 + lane] = make_float4(fx, fy, fz, 0.0f);
    }
    flushBlockAccum<Vir, Ener>(accV, accE, -0.25, 0.5, d.virTrace, d.epot);
}

// ============================================================================
// 2) F4x4_16: Full-list (0 atomics), 1 half-warp (16 lanes) = 1 ci x 1 cj.
// ============================================================================
template<int RcpMode, int Unroll, bool Vir, bool Ener>
__launch_bounds__(kBlock) __global__ void forceF4x4_16(ClusterData d)
{
    const int ci   = (blockIdx.x * kBlock + threadIdx.x) >> 4;
    float     accV = 0.0f, accE = 0.0f;
    if (ci < d.nCi)
    {
        const int      lane = threadIdx.x & 31;
        const int      sub  = lane & 15;
        const unsigned mask = (lane < 16) ? 0x0000ffffU : 0xffff0000U;
        const int      il   = sub & 3;
        const int      jl   = sub >> 2;
        const float4   a    = __ldg(&d.x[ci * 4 + il]);
        const float    ax = a.x, ay = a.y, az = a.z;
        const float    c6 = d.c6ww, c12 = d.c12ww, rc2 = d.rc2;
        float          fx = 0.0f, fy = 0.0f, fz = 0.0f;

        const int p0 = d.ww0PairOff[ci];
        const int p1 = d.ww0PairOff[ci + 1];
#pragma unroll Unroll
        for (int k = p0; k < p1; ++k)
        {
            const uint32_t cj  = __ldg(&d.ww0[k]);
            const float4   b   = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
            const float    dx  = ax - b.x;
            const float    dy  = ay - b.y;
            const float    dz  = az - b.z;
            const float    rr  = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            const float    r2  = invR2<RcpMode>(rr);
            const float    r6  = r2 * r2 * r2;
            const bool     hit = (rr < rc2);
            const float    fac = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
            fx                 = fmaf(dx, fac, fx);
            fy                 = fmaf(dy, fac, fy);
            fz                 = fmaf(dz, fac, fz);
            if constexpr (Vir) accV = fmaf(rr, fac, accV);
            if constexpr (Ener)
            {
                if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
            }
        }
        const int w0 = d.wwPOff[ci];
        const int w1 = d.wwPOff[ci + 1];
        const int m0 = d.mixOff[ci];
        const int m1 = d.mixOff[ci + 1];
        if (w0 < w1 || m0 < m1)
        {
            const float bx = static_cast<float>(d.box[0]);
            const float by = static_cast<float>(d.box[1]);
            const float bz = static_cast<float>(d.box[2]);
            for (int k = w0; k < w1; ++k)
            {
                const uint32_t word = __ldg(&d.wwP[k]);
                const uint32_t cj   = word & 0xffffU;
                const float3   sh   = decodeShift(word >> 16U, bx, by, bz);
                const float4   b    = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
                const float    dx   = ax - (b.x + sh.x);
                const float    dy   = ay - (b.y + sh.y);
                const float    dz   = az - (b.z + sh.z);
                const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                const float    r2   = invR2<RcpMode>(rr);
                const float    r6   = r2 * r2 * r2;
                const bool     hit  = (rr < rc2);
                const float    fac  = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
                fx                  = fmaf(dx, fac, fx);
                fy                  = fmaf(dy, fac, fy);
                fz                  = fmaf(dz, fac, fz);
                if constexpr (Vir) accV = fmaf(rr, fac, accV);
                if constexpr (Ener)
                {
                    if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
                }
            }
            if (m0 < m1)
            {
                const uint32_t tiBase = (__float_as_uint(a.w) & 15U) << 4U;
                const int      bit    = il * 4 + jl;
                for (int k = m0; k < m1; ++k)
                {
                    const uint32_t word = __ldg(&d.mix[k]);
                    const uint32_t mm   = __ldg(&d.mixMask[k]);
                    const uint32_t cj   = word & 0xffffU;
                    const float3   sh   = decodeShift(word >> 16U, bx, by, bz);
                    const float4   b    = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
                    const float    dx   = ax - (b.x + sh.x);
                    const float    dy   = ay - (b.y + sh.y);
                    const float    dz   = az - (b.z + sh.z);
                    const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                    if (rr < rc2 && ((mm >> bit) & 1U))
                    {
                        const float2 lp  = __ldg(&d.lj16[tiBase | (__float_as_uint(b.w) & 15U)]);
                        const float  r2  = invR2<RcpMode>(rr);
                        const float  r6  = r2 * r2 * r2;
                        const float  fac = fmaf(lp.y, r6, -lp.x) * r6 * r2;
                        fx               = fmaf(dx, fac, fx);
                        fy               = fmaf(dy, fac, fy);
                        fz               = fmaf(dz, fac, fz);
                        if constexpr (Vir) accV = fmaf(rr, fac, accV);
                        if constexpr (Ener)
                            accE += lp.y * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - lp.x * (r6 + d.dispShift) * (1.0f / 6.0f);
                    }
                }
            }
        }
        fx += __shfl_xor_sync(mask, fx, 4); fy += __shfl_xor_sync(mask, fy, 4); fz += __shfl_xor_sync(mask, fz, 4);
        fx += __shfl_xor_sync(mask, fx, 8); fy += __shfl_xor_sync(mask, fy, 8); fz += __shfl_xor_sync(mask, fz, 8);
        if (sub < 4) d.f[ci * 4 + sub] = make_float4(fx, fy, fz, 0.0f);
    }
    flushBlockAccum<Vir, Ener>(accV, accE, -0.25, 0.5, d.virTrace, d.epot);
}

// ============================================================================
// 3) F8x4 / F4x8: Full-list (0 atomics), 1 warp = 1 ci (Ci) x 1 cj (Cj), Ci*Cj == 32.
// ============================================================================
template<int Ci, int Cj, int RcpMode, int Unroll, bool Vir, bool Ener>
__launch_bounds__(kBlock) __global__ void forceF32(ClusterData d)
{
    static_assert(Ci * Cj == 32);
    const int ci   = (blockIdx.x * kBlock + threadIdx.x) >> 5;
    float     accV = 0.0f, accE = 0.0f;
    if (ci < d.nCi)
    {
        const int    lane = threadIdx.x & 31;
        const int    il   = lane & (Ci - 1);
        const int    jl   = lane / Ci;
        const float4 a    = __ldg(&d.x[ci * Ci + il]);
        const float  ax = a.x, ay = a.y, az = a.z;
        const float  c6 = d.c6ww, c12 = d.c12ww, rc2 = d.rc2;
        float        fx = 0.0f, fy = 0.0f, fz = 0.0f;

        const int p0 = d.ww0PairOff[ci];
        const int p1 = d.ww0PairOff[ci + 1];
#pragma unroll Unroll
        for (int k = p0; k < p1; ++k)
        {
            const uint32_t cj  = __ldg(&d.ww0[k]);
            const float4   b   = __ldg(&d.x[cj * static_cast<uint32_t>(Cj) + static_cast<uint32_t>(jl)]);
            const float    dx  = ax - b.x;
            const float    dy  = ay - b.y;
            const float    dz  = az - b.z;
            const float    rr  = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            const float    r2  = invR2<RcpMode>(rr);
            const float    r6  = r2 * r2 * r2;
            const bool     hit = (rr < rc2);
            const float    fac = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
            fx                 = fmaf(dx, fac, fx);
            fy                 = fmaf(dy, fac, fy);
            fz                 = fmaf(dz, fac, fz);
            if constexpr (Vir) accV = fmaf(rr, fac, accV);
            if constexpr (Ener)
            {
                if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
            }
        }
        const int w0 = d.wwPOff[ci];
        const int w1 = d.wwPOff[ci + 1];
        const int m0 = d.mixOff[ci];
        const int m1 = d.mixOff[ci + 1];
        if (w0 < w1 || m0 < m1)
        {
            const float bx = static_cast<float>(d.box[0]);
            const float by = static_cast<float>(d.box[1]);
            const float bz = static_cast<float>(d.box[2]);
            for (int k = w0; k < w1; ++k)
            {
                const uint32_t word = __ldg(&d.wwP[k]);
                const uint32_t cj   = word & 0xffffU;
                const float3   sh   = decodeShift(word >> 16U, bx, by, bz);
                const float4   b    = __ldg(&d.x[cj * static_cast<uint32_t>(Cj) + static_cast<uint32_t>(jl)]);
                const float    dx   = ax - (b.x + sh.x);
                const float    dy   = ay - (b.y + sh.y);
                const float    dz   = az - (b.z + sh.z);
                const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                const float    r2   = invR2<RcpMode>(rr);
                const float    r6   = r2 * r2 * r2;
                const bool     hit  = (rr < rc2);
                const float    fac  = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
                fx                  = fmaf(dx, fac, fx);
                fy                  = fmaf(dy, fac, fy);
                fz                  = fmaf(dz, fac, fz);
                if constexpr (Vir) accV = fmaf(rr, fac, accV);
                if constexpr (Ener)
                {
                    if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
                }
            }
            if (m0 < m1)
            {
                const uint32_t tiBase = (__float_as_uint(a.w) & 15U) << 4U;
                const int      bit    = il * Cj + jl;
                for (int k = m0; k < m1; ++k)
                {
                    const uint32_t word = __ldg(&d.mix[k]);
                    const uint32_t mm   = __ldg(&d.mixMask[k]);
                    const uint32_t cj   = word & 0xffffU;
                    const float3   sh   = decodeShift(word >> 16U, bx, by, bz);
                    const float4   b    = __ldg(&d.x[cj * static_cast<uint32_t>(Cj) + static_cast<uint32_t>(jl)]);
                    const float    dx   = ax - (b.x + sh.x);
                    const float    dy   = ay - (b.y + sh.y);
                    const float    dz   = az - (b.z + sh.z);
                    const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                    if (rr < rc2 && ((mm >> bit) & 1U))
                    {
                        const float2 lp  = __ldg(&d.lj16[tiBase | (__float_as_uint(b.w) & 15U)]);
                        const float  r2  = invR2<RcpMode>(rr);
                        const float  r6  = r2 * r2 * r2;
                        const float  fac = fmaf(lp.y, r6, -lp.x) * r6 * r2;
                        fx               = fmaf(dx, fac, fx);
                        fy               = fmaf(dy, fac, fy);
                        fz               = fmaf(dz, fac, fz);
                        if constexpr (Vir) accV = fmaf(rr, fac, accV);
                        if constexpr (Ener)
                            accE += lp.y * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - lp.x * (r6 + d.dispShift) * (1.0f / 6.0f);
                    }
                }
            }
        }
#pragma unroll
        for (int off = Ci; off < 32; off <<= 1)
        {
            fx += __shfl_xor_sync(kAll, fx, off);
            fy += __shfl_xor_sync(kAll, fy, off);
            fz += __shfl_xor_sync(kAll, fz, off);
        }
        if (lane < Ci) d.f[ci * Ci + lane] = make_float4(fx, fy, fz, 0.0f);
    }
    flushBlockAccum<Vir, Ener>(accV, accE, -0.25, 0.5, d.virTrace, d.epot);
}

// ============================================================================
// 4) H4x4: Half-list (ci <= cj), warp-reduced f_j (4x fewer atomics), 1 warp = 1 ci x 2 cj.
// ============================================================================
template<int RcpMode, int Unroll, bool Vir, bool Ener>
__launch_bounds__(kBlock) __global__ void forceH4x4(ClusterData d)
{
    const int ci   = (blockIdx.x * kBlock + threadIdx.x) >> 5;
    float     accV = 0.0f, accE = 0.0f;
    if (ci < d.nCi)
    {
        const int    lane = threadIdx.x & 31;
        const int    half = lane >> 4;
        const int    il   = lane & 3;
        const int    jl   = (lane >> 2) & 3;
        const float4 a    = __ldg(&d.x[ci * 4 + il]);
        const float  ax = a.x, ay = a.y, az = a.z;
        const float  c6 = d.c6ww, c12 = d.c12ww, rc2 = d.rc2;
        float        fx = 0.0f, fy = 0.0f, fz = 0.0f;

        auto scatterJ = [&](uint32_t cj, float jx, float jy, float jz) {
            jx += __shfl_xor_sync(kAll, jx, 1); jy += __shfl_xor_sync(kAll, jy, 1); jz += __shfl_xor_sync(kAll, jz, 1);
            jx += __shfl_xor_sync(kAll, jx, 2); jy += __shfl_xor_sync(kAll, jy, 2); jz += __shfl_xor_sync(kAll, jz, 2);
            if (il == 0 && (jx != 0.0f || jy != 0.0f || jz != 0.0f))
            {
                const uint32_t s = cj * 4U + static_cast<uint32_t>(jl);
                atomicAdd(&d.f[s].x, -jx);
                atomicAdd(&d.f[s].y, -jy);
                atomicAdd(&d.f[s].z, -jz);
            }
        };

        const int p0 = d.ww0PairOff[ci];
        const int p1 = d.ww0PairOff[ci + 1];
#pragma unroll Unroll
        for (int k = p0; k < p1; ++k)
        {
            const uint32_t pair = __ldg(&d.ww0Pairs[k]);
            const uint32_t cj   = half ? (pair >> 16U) : (pair & 0xffffU);
            const float4   b    = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
            const float    dx   = ax - b.x;
            const float    dy   = ay - b.y;
            const float    dz   = az - b.z;
            const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            const float    r2   = invR2<RcpMode>(rr);
            const float    r6   = r2 * r2 * r2;
            const bool     hit  = (rr < rc2);
            const float    fac  = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
            const float    px = dx * fac, py = dy * fac, pz = dz * fac;
            fx += px; fy += py; fz += pz;
            if (__any_sync(kAll, hit)) scatterJ(cj, px, py, pz);
            if constexpr (Vir) accV = fmaf(rr, fac, accV);
            if constexpr (Ener)
            {
                if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
            }
        }
        const int w0 = d.wwPOff[ci];
        const int w1 = d.wwPOff[ci + 1];
        const int m0 = d.mixOff[ci];
        const int m1 = d.mixOff[ci + 1];
        if (w0 < w1 || m0 < m1)
        {
            const float bx = static_cast<float>(d.box[0]);
            const float by = static_cast<float>(d.box[1]);
            const float bz = static_cast<float>(d.box[2]);
            for (int k = w0; k < w1; k += 2)
            {
                const int      idx  = k + half;
                const uint32_t word = (idx < w1) ? __ldg(&d.wwP[idx]) : (static_cast<uint32_t>(d.nCj) | (kCentralShift << 16U));
                const uint32_t cj   = word & 0xffffU;
                const float3   sh   = decodeShift(word >> 16U, bx, by, bz);
                const float4   b    = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
                const float    dx   = ax - (b.x + sh.x);
                const float    dy   = ay - (b.y + sh.y);
                const float    dz   = az - (b.z + sh.z);
                const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                const float    r2   = invR2<RcpMode>(rr);
                const float    r6   = r2 * r2 * r2;
                const bool     hit  = (rr < rc2);
                const float    fac  = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
                const float    px = dx * fac, py = dy * fac, pz = dz * fac;
                fx += px; fy += py; fz += pz;
                if (__any_sync(kAll, hit)) scatterJ(cj, px, py, pz);
                if constexpr (Vir) accV = fmaf(rr, fac, accV);
                if constexpr (Ener)
                {
                    if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
                }
            }
            if (m0 < m1)
            {
                const uint32_t tiBase = (__float_as_uint(a.w) & 15U) << 4U;
                const int      bit    = il * 4 + jl;
                for (int k = m0; k < m1; k += 2)
                {
                    const int      idx  = k + half;
                    const uint32_t word = (idx < m1) ? __ldg(&d.mix[idx]) : (static_cast<uint32_t>(d.nCj) | (kCentralShift << 16U));
                    const uint32_t mm   = (idx < m1) ? __ldg(&d.mixMask[idx]) : 0U;
                    const uint32_t cj   = word & 0xffffU;
                    const float3   sh   = decodeShift(word >> 16U, bx, by, bz);
                    const float4   b    = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
                    const float    dx   = ax - (b.x + sh.x);
                    const float    dy   = ay - (b.y + sh.y);
                    const float    dz   = az - (b.z + sh.z);
                    const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                    const bool     hit  = (rr < rc2 && ((mm >> bit) & 1U));
                    float          px = 0.0f, py = 0.0f, pz = 0.0f;
                    if (hit)
                    {
                        const float2 lp  = __ldg(&d.lj16[tiBase | (__float_as_uint(b.w) & 15U)]);
                        const float  r2  = invR2<RcpMode>(rr);
                        const float  r6  = r2 * r2 * r2;
                        const float  fac = fmaf(lp.y, r6, -lp.x) * r6 * r2;
                        px = dx * fac; py = dy * fac; pz = dz * fac;
                        fx += px; fy += py; fz += pz;
                        if constexpr (Vir) accV = fmaf(rr, fac, accV);
                        if constexpr (Ener)
                            accE += lp.y * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - lp.x * (r6 + d.dispShift) * (1.0f / 6.0f);
                    }
                    if (__any_sync(kAll, hit)) scatterJ(cj, px, py, pz);
                }
            }
        }
        fx += __shfl_xor_sync(kAll, fx, 4); fy += __shfl_xor_sync(kAll, fy, 4); fz += __shfl_xor_sync(kAll, fz, 4);
        fx += __shfl_xor_sync(kAll, fx, 8); fy += __shfl_xor_sync(kAll, fy, 8); fz += __shfl_xor_sync(kAll, fz, 8);
        fx += __shfl_xor_sync(kAll, fx, 16); fy += __shfl_xor_sync(kAll, fy, 16); fz += __shfl_xor_sync(kAll, fz, 16);
        if (lane < 4)
        {
            atomicAdd(&d.f[ci * 4 + lane].x, fx);
            atomicAdd(&d.f[ci * 4 + lane].y, fy);
            atomicAdd(&d.f[ci * 4 + lane].z, fz);
        }
    }
    flushBlockAccum<Vir, Ener>(accV, accE, -0.5, 1.0, d.virTrace, d.epot);
}

// ============================================================================
// 5) H8x4: Half-list (mi <= mj), warp-reduced f_j (8x fewer atomics!), 1 warp = 1 ci (8) x 1 cj (4).
// ============================================================================
template<int RcpMode, int Unroll, bool Vir, bool Ener>
__launch_bounds__(kBlock) __global__ void forceH8x4(ClusterData d)
{
    const int ci   = (blockIdx.x * kBlock + threadIdx.x) >> 5;
    float     accV = 0.0f, accE = 0.0f;
    if (ci < d.nCi)
    {
        const int    lane = threadIdx.x & 31;
        const int    il   = lane & 7;
        const int    jl   = lane >> 3;
        const float4 a    = __ldg(&d.x[ci * 8 + il]);
        const float  ax = a.x, ay = a.y, az = a.z;
        const float  c6 = d.c6ww, c12 = d.c12ww, rc2 = d.rc2;
        float        fx = 0.0f, fy = 0.0f, fz = 0.0f;

        auto scatterJ = [&](uint32_t cj, float jx, float jy, float jz) {
            jx += __shfl_xor_sync(kAll, jx, 1); jy += __shfl_xor_sync(kAll, jy, 1); jz += __shfl_xor_sync(kAll, jz, 1);
            jx += __shfl_xor_sync(kAll, jx, 2); jy += __shfl_xor_sync(kAll, jy, 2); jz += __shfl_xor_sync(kAll, jz, 2);
            jx += __shfl_xor_sync(kAll, jx, 4); jy += __shfl_xor_sync(kAll, jy, 4); jz += __shfl_xor_sync(kAll, jz, 4);
            if (il == 0 && (jx != 0.0f || jy != 0.0f || jz != 0.0f))
            {
                const uint32_t s = cj * 4U + static_cast<uint32_t>(jl);
                atomicAdd(&d.f[s].x, -jx);
                atomicAdd(&d.f[s].y, -jy);
                atomicAdd(&d.f[s].z, -jz);
            }
        };

        const int p0 = d.ww0PairOff[ci];
        const int p1 = d.ww0PairOff[ci + 1];
#pragma unroll Unroll
        for (int k = p0; k < p1; ++k)
        {
            const uint32_t cj  = __ldg(&d.ww0[k]);
            const float4   b   = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
            const float    dx  = ax - b.x;
            const float    dy  = ay - b.y;
            const float    dz  = az - b.z;
            const float    rr  = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            const float    r2  = invR2<RcpMode>(rr);
            const float    r6  = r2 * r2 * r2;
            const bool     hit = (rr < rc2);
            const float    fac = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
            const float    px = dx * fac, py = dy * fac, pz = dz * fac;
            fx += px; fy += py; fz += pz;
            if (__any_sync(kAll, hit)) scatterJ(cj, px, py, pz);
            if constexpr (Vir) accV = fmaf(rr, fac, accV);
            if constexpr (Ener)
            {
                if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
            }
        }
        const int w0 = d.wwPOff[ci];
        const int w1 = d.wwPOff[ci + 1];
        const int m0 = d.mixOff[ci];
        const int m1 = d.mixOff[ci + 1];
        if (w0 < w1 || m0 < m1)
        {
            const float bx = static_cast<float>(d.box[0]);
            const float by = static_cast<float>(d.box[1]);
            const float bz = static_cast<float>(d.box[2]);
            for (int k = w0; k < w1; ++k)
            {
                const uint32_t word = __ldg(&d.wwP[k]);
                const uint32_t cj   = word & 0xffffU;
                const float3   sh   = decodeShift(word >> 16U, bx, by, bz);
                const float4   b    = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
                const float    dx   = ax - (b.x + sh.x);
                const float    dy   = ay - (b.y + sh.y);
                const float    dz   = az - (b.z + sh.z);
                const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                const float    r2   = invR2<RcpMode>(rr);
                const float    r6   = r2 * r2 * r2;
                const bool     hit  = (rr < rc2);
                const float    fac  = hit ? fmaf(c12, r6, -c6) * r6 * r2 : 0.0f;
                const float    px = dx * fac, py = dy * fac, pz = dz * fac;
                fx += px; fy += py; fz += pz;
                if (__any_sync(kAll, hit)) scatterJ(cj, px, py, pz);
                if constexpr (Vir) accV = fmaf(rr, fac, accV);
                if constexpr (Ener)
                {
                    if (hit) accE += c12 * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - c6 * (r6 + d.dispShift) * (1.0f / 6.0f);
                }
            }
            if (m0 < m1)
            {
                const uint32_t tiBase = (__float_as_uint(a.w) & 15U) << 4U;
                const int      bit    = il * 4 + jl;
                for (int k = m0; k < m1; ++k)
                {
                    const uint32_t word = __ldg(&d.mix[k]);
                    const uint32_t mm   = __ldg(&d.mixMask[k]);
                    const uint32_t cj   = word & 0xffffU;
                    const float3   sh   = decodeShift(word >> 16U, bx, by, bz);
                    const float4   b    = __ldg(&d.x[cj * 4U + static_cast<uint32_t>(jl)]);
                    const float    dx   = ax - (b.x + sh.x);
                    const float    dy   = ay - (b.y + sh.y);
                    const float    dz   = az - (b.z + sh.z);
                    const float    rr   = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                    const bool     hit  = (rr < rc2 && ((mm >> bit) & 1U));
                    float          px = 0.0f, py = 0.0f, pz = 0.0f;
                    if (hit)
                    {
                        const float2 lp  = __ldg(&d.lj16[tiBase | (__float_as_uint(b.w) & 15U)]);
                        const float  r2  = invR2<RcpMode>(rr);
                        const float  r6  = r2 * r2 * r2;
                        const float  fac = fmaf(lp.y, r6, -lp.x) * r6 * r2;
                        px = dx * fac; py = dy * fac; pz = dz * fac;
                        fx += px; fy += py; fz += pz;
                        if constexpr (Vir) accV = fmaf(rr, fac, accV);
                        if constexpr (Ener)
                            accE += lp.y * (r6 * r6 + d.repShift) * (1.0f / 12.0f) - lp.x * (r6 + d.dispShift) * (1.0f / 6.0f);
                    }
                    if (__any_sync(kAll, hit)) scatterJ(cj, px, py, pz);
                }
            }
        }
        fx += __shfl_xor_sync(kAll, fx, 8); fy += __shfl_xor_sync(kAll, fy, 8); fz += __shfl_xor_sync(kAll, fz, 8);
        fx += __shfl_xor_sync(kAll, fx, 16); fy += __shfl_xor_sync(kAll, fy, 16); fz += __shfl_xor_sync(kAll, fz, 16);
        if (lane < 8)
        {
            atomicAdd(&d.f[ci * 8 + lane].x, fx);
            atomicAdd(&d.f[ci * 8 + lane].y, fy);
            atomicAdd(&d.f[ci * 8 + lane].z, fz);
        }
    }
    flushBlockAccum<Vir, Ener>(accV, accE, -0.5, 1.0, d.virTrace, d.epot);
}

// ============================================================================
// 6) GPU cluster prune kernels (outer r=1.669 -> inner rIn, fixed per-ci capacity cap).
//    Outer 4x4 entries stored in 3 parallel arrays (already split by bucket at NS time).
// ============================================================================
__launch_bounds__(256) __global__ void buildClusterAabb4(const float4* __restrict__ x, int nCl,
                                                         float4* __restrict__ cMin,
                                                         float4* __restrict__ cMax)
{
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= nCl) return;
    float lx = 1e30f, ly = 1e30f, lz = 1e30f;
    float hx = -1e30f, hy = -1e30f, hz = -1e30f;
#pragma unroll
    for (int a = 0; a < 4; ++a)
    {
        const float4 p = __ldg(&x[c * 4 + a]);
        if (p.x < 5.0e4f)
        {
            lx = fminf(lx, p.x); ly = fminf(ly, p.y); lz = fminf(lz, p.z);
            hx = fmaxf(hx, p.x); hy = fmaxf(hy, p.y); hz = fmaxf(hz, p.z);
        }
    }
    cMin[c] = make_float4(lx, ly, lz, 0.0f);
    cMax[c] = make_float4(hx, hy, hz, 0.0f);
}

__device__ __forceinline__ float aabbDist2(float4 al, float4 ah, float4 bl, float4 bh)
{
    const float dx = fmaxf(0.0f, fmaxf(al.x - bh.x, bl.x - ah.x));
    const float dy = fmaxf(0.0f, fmaxf(al.y - bh.y, bl.y - ah.y));
    const float dz = fmaxf(0.0f, fmaxf(al.z - bh.z, bl.z - ah.z));
    return fmaf(dx, dx, fmaf(dy, dy, dz * dz));
}

// Prune 4x4 outer ww0/wwP/mix -> fixed-cap inner buffers (also computes exact 4x4 min dist when Exact=true).
template<bool Exact>
__launch_bounds__(kBlock) __global__ void prune4x4Kernel(
        const float4* __restrict__ x, const float4* __restrict__ cMin, const float4* __restrict__ cMax,
        const double* __restrict__ box, int nCi, int nCj, float rIn2,
        const int* __restrict__ oW0Off, const uint16_t* __restrict__ oW0,
        const int* __restrict__ oWPOff, const uint32_t* __restrict__ oWP,
        const int* __restrict__ oMOff, const uint32_t* __restrict__ oM, const uint32_t* __restrict__ oMM,
        uint16_t* __restrict__ iW0, int* __restrict__ iW0Cnt, int capW0,
        uint32_t* __restrict__ iWP, int* __restrict__ iWPCnt, int capWP,
        uint32_t* __restrict__ iM, uint32_t* __restrict__ iMM, int* __restrict__ iMCnt, int capM)
{
    const int ci = (blockIdx.x * kBlock + threadIdx.x) >> 5;
    if (ci >= nCi) return;
    const int      lane   = threadIdx.x & 31;
    const unsigned ltMask = (1U << lane) - 1U;
    const float4   al     = __ldg(&cMin[ci]);
    const float4   ah     = __ldg(&cMax[ci]);
    const float4   ai     = __ldg(&x[ci * 4 + (lane & 3)]);
    const int      half   = lane >> 4;
    const int      jl     = (lane >> 2) & 3;
    (void)ai; (void)half; (void)jl;

    // 1) ww0
    {
        const int s = oW0Off[ci], e = oW0Off[ci + 1];
        uint16_t* dst = iW0 + ci * capW0;
        int       cnt = 0;
        for (int off = s; off < e; off += 32)
        {
            const int      k    = off + lane;
            const uint32_t cj   = (k < e) ? __ldg(&oW0[k]) : 0U;
            bool           keep = (k < e) && (aabbDist2(al, ah, __ldg(&cMin[cj]), __ldg(&cMax[cj])) < rIn2);
            unsigned       bm   = __ballot_sync(kAll, keep);
            if constexpr (Exact)
            {
                unsigned exactBm = 0U;
                while (bm != 0U)
                {
                    const int b0 = __ffs(static_cast<int>(bm)) - 1;
                    bm &= bm - 1U;
                    const int b1 = (bm != 0U) ? (__ffs(static_cast<int>(bm)) - 1) : -1;
                    if (b1 >= 0) bm &= bm - 1U;
                    const uint32_t c0 = __shfl_sync(kAll, cj, b0);
                    const uint32_t c1 = (b1 >= 0) ? __shfl_sync(kAll, cj, b1) : static_cast<uint32_t>(nCj);
                    const uint32_t cc = half ? c1 : c0;
                    const float4   bj = __ldg(&x[cc * 4U + static_cast<uint32_t>(jl)]);
                    const float    dx = ai.x - bj.x, dy = ai.y - bj.y, dz = ai.z - bj.z;
                    const unsigned hm = __ballot_sync(kAll, fmaf(dx, dx, fmaf(dy, dy, dz * dz)) < rIn2);
                    if (hm & 0x0000ffffU) exactBm |= (1U << b0);
                    if (b1 >= 0 && (hm & 0xffff0000U)) exactBm |= (1U << b1);
                }
                bm   = exactBm;
                keep = ((bm >> lane) & 1U) != 0U;
            }
            if (bm != 0U)
            {
                if (keep)
                {
                    const int pos = cnt + __popc(bm & ltMask);
                    if (pos < capW0) dst[pos] = static_cast<uint16_t>(cj);
                }
                cnt += __popc(bm);
            }
        }
        if (cnt & 1 && cnt < capW0 && lane == 0) dst[cnt] = static_cast<uint16_t>(nCj);
        if (lane == 0) iW0Cnt[ci] = cnt;
    }

    const int ws = oWPOff[ci], we = oWPOff[ci + 1];
    const int ms = oMOff[ci], me = oMOff[ci + 1];
    if (ws < we || ms < me)
    {
        const float bx = static_cast<float>(box[0]);
        const float by = static_cast<float>(box[1]);
        const float bz = static_cast<float>(box[2]);
        if (ws < we)
        {
            uint32_t* dst = iWP + ci * capWP;
            int       cnt = 0;
            for (int off = ws; off < we; off += 32)
            {
                const int      k    = off + lane;
                const uint32_t word = (k < we) ? __ldg(&oWP[k]) : 0U;
                bool           keep = false;
                if (k < we)
                {
                    const uint32_t cj = word & 0xffffU;
                    const float3   sh = decodeShift(word >> 16U, bx, by, bz);
                    float4         bl = __ldg(&cMin[cj]);
                    float4         bh = __ldg(&cMax[cj]);
                    bl.x += sh.x; bl.y += sh.y; bl.z += sh.z;
                    bh.x += sh.x; bh.y += sh.y; bh.z += sh.z;
                    keep = aabbDist2(al, ah, bl, bh) < rIn2;
                }
                unsigned bm = __ballot_sync(kAll, keep);
                if constexpr (Exact)
                {
                    unsigned exactBm = 0U;
                    while (bm != 0U)
                    {
                        const int b0 = __ffs(static_cast<int>(bm)) - 1;
                        bm &= bm - 1U;
                        const int b1 = (bm != 0U) ? (__ffs(static_cast<int>(bm)) - 1) : -1;
                        if (b1 >= 0) bm &= bm - 1U;
                        const uint32_t w0 = __shfl_sync(kAll, word, b0);
                        const uint32_t w1 = (b1 >= 0) ? __shfl_sync(kAll, word, b1)
                                                      : (static_cast<uint32_t>(nCj) | (kCentralShift << 16U));
                        const uint32_t ww = half ? w1 : w0;
                        const float3   sh = decodeShift(ww >> 16U, bx, by, bz);
                        const float4   bj = __ldg(&x[(ww & 0xffffU) * 4U + static_cast<uint32_t>(jl)]);
                        const float    dx = ai.x - (bj.x + sh.x), dy = ai.y - (bj.y + sh.y), dz = ai.z - (bj.z + sh.z);
                        const unsigned hm = __ballot_sync(kAll, fmaf(dx, dx, fmaf(dy, dy, dz * dz)) < rIn2);
                        if (hm & 0x0000ffffU) exactBm |= (1U << b0);
                        if (b1 >= 0 && (hm & 0xffff0000U)) exactBm |= (1U << b1);
                    }
                    bm   = exactBm;
                    keep = ((bm >> lane) & 1U) != 0U;
                }
                if (bm != 0U)
                {
                    if (keep)
                    {
                        const int pos = cnt + __popc(bm & ltMask);
                        if (pos < capWP) dst[pos] = word;
                    }
                    cnt += __popc(bm);
                }
            }
            if (lane == 0) iWPCnt[ci] = cnt;
        }
        else if (lane == 0) iWPCnt[ci] = 0;

        if (ms < me)
        {
            uint32_t* dstW = iM + ci * capM;
            uint32_t* dstM = iMM + ci * capM;
            int       cnt  = 0;
            for (int off = ms; off < me; off += 32)
            {
                const int      k    = off + lane;
                const uint32_t word = (k < me) ? __ldg(&oM[k]) : 0U;
                const uint32_t mask = (k < me) ? __ldg(&oMM[k]) : 0U;
                bool           keep = false;
                if (k < me)
                {
                    const uint32_t cj = word & 0xffffU;
                    const float3   sh = decodeShift(word >> 16U, bx, by, bz);
                    float4         bl = __ldg(&cMin[cj]);
                    float4         bh = __ldg(&cMax[cj]);
                    bl.x += sh.x; bl.y += sh.y; bl.z += sh.z;
                    bh.x += sh.x; bh.y += sh.y; bh.z += sh.z;
                    keep = aabbDist2(al, ah, bl, bh) < rIn2;
                }
                const unsigned bm = __ballot_sync(kAll, keep);
                if (bm != 0U)
                {
                    if (keep)
                    {
                        const int pos = cnt + __popc(bm & ltMask);
                        if (pos < capM) { dstW[pos] = word; dstM[pos] = mask; }
                    }
                    cnt += __popc(bm);
                }
            }
            if (lane == 0) iMCnt[ci] = cnt;
        }
        else if (lane == 0) iMCnt[ci] = 0;
    }
    else if (lane == 0)
    {
        iWPCnt[ci] = 0;
        iMCnt[ci]  = 0;
    }
}

// ============================================================================
// Host cluster packing & pairlist construction
// ============================================================================
struct HostClusterList
{
    int                   Ci = 4, Cj = 4, nCi = 0, nCj = 0, nSlots = 0, nDummy = 0;
    std::vector<float4>   slotX; // includes 1 extra dummyCj cluster at end
    std::vector<int>      origOfSlot;
    std::vector<uint8_t>  pureWi, pureWj;
    std::vector<int>      ww0PairOff, ww0Off, wwPOff, mixOff;
    std::vector<uint32_t> ww0Pairs;
    std::vector<uint16_t> ww0;
    std::vector<uint32_t> wwP, mix, mixMask;
    size_t                totWw0 = 0, totWwP = 0, totMix = 0;
    int                   maxWw0 = 0, maxWwP = 0, maxMix = 0;
};

static HostClusterList buildClusters(const HostSystem& h, int ncxy, int Ci, int Cj,
                                     float rCut, bool halfList, bool exactFilter,
                                     const HostClusterList* reuseCoords = nullptr)
{
    HostClusterList cl;
    cl.Ci = Ci;
    cl.Cj = Cj;
    const int   n      = h.size();
    const float bx     = static_cast<float>(h.box[0]);
    const float by     = static_cast<float>(h.box[1]);
    const float bz     = static_cast<float>(h.box[2]);
    const float inv[3] = { 1.0f / bx, 1.0f / by, 1.0f / bz };
    const int   padC   = std::max(Ci, Cj);

    if (reuseCoords != nullptr)
    {
        cl.nCi        = reuseCoords->nCi;
        cl.nCj        = reuseCoords->nCj;
        cl.nSlots     = reuseCoords->nSlots;
        cl.nDummy     = reuseCoords->nDummy;
        cl.slotX      = reuseCoords->slotX;
        cl.origOfSlot = reuseCoords->origOfSlot;
        cl.pureWi     = reuseCoords->pureWi;
        cl.pureWj     = reuseCoords->pureWj;
    }
    else
    {
        std::vector<std::vector<int>> cols(static_cast<size_t>(ncxy * ncxy));
        std::vector<std::array<float, 3>> wx(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
        {
            auto wrap = [](float v, float b) {
                float w = v - std::floor(v / b) * b;
                if (w >= b) w -= b;
                if (w < 0.0f) w = 0.0f;
                return w;
            };
            wx[static_cast<size_t>(i)] = { wrap(h.x[static_cast<size_t>(i)].x, bx),
                                           wrap(h.x[static_cast<size_t>(i)].y, by),
                                           wrap(h.x[static_cast<size_t>(i)].z, bz) };
            const int ix = std::min(ncxy - 1, static_cast<int>(wx[static_cast<size_t>(i)][0] * ncxy / bx));
            const int iy = std::min(ncxy - 1, static_cast<int>(wx[static_cast<size_t>(i)][1] * ncxy / by));
            cols[static_cast<size_t>(ix * ncxy + iy)].push_back(i);
        }
        for (auto& col : cols)
        {
            std::stable_sort(col.begin(), col.end(), [&](int a, int b) {
                return wx[static_cast<size_t>(a)][2] < wx[static_cast<size_t>(b)][2];
            });
            for (int oi : col)
            {
                const auto& p = wx[static_cast<size_t>(oi)];
                cl.slotX.push_back(make_float4(p[0], p[1], p[2], ubits(static_cast<uint32_t>(h.x[static_cast<size_t>(oi)].type))));
                cl.origOfSlot.push_back(oi);
            }
            const int rem = static_cast<int>(col.size()) % padC;
            if (rem != 0)
            {
                for (int d = rem; d < padC; ++d)
                {
                    const int s = static_cast<int>(cl.slotX.size());
                    cl.slotX.push_back(make_float4(1.0e5f + 4.0f * float(s & 1023),
                                                   1.0e5f + 4.0f * float((s >> 10) & 1023),
                                                   1.0e5f + 4.0f * float(s >> 20),
                                                   ubits(static_cast<uint32_t>(h.waterType))));
                    cl.origOfSlot.push_back(-1);
                    ++cl.nDummy;
                }
            }
        }
        cl.nSlots = static_cast<int>(cl.slotX.size());
        cl.nCi    = cl.nSlots / Ci;
        cl.nCj    = cl.nSlots / Cj;
        if (static_cast<uint32_t>(cl.nCj) >= kMaxClusters)
        {
            std::fprintf(stderr, "Too many Cj clusters %d >= 65535\n", cl.nCj);
            std::exit(1);
        }
        // Append 1 sentinel dummyCj cluster.
        for (int d = 0; d < padC; ++d)
        {
            cl.slotX.push_back(make_float4(2.0e5f + 4.0f * float(d), 2.0e5f, 2.0e5f,
                                           ubits(static_cast<uint32_t>(h.waterType))));
            cl.origOfSlot.push_back(-1);
        }
        auto isPure = [&](int start, int cnt) -> uint8_t {
            for (int a = 0; a < cnt; ++a)
            {
                const int oi = cl.origOfSlot[static_cast<size_t>(start + a)];
                if (oi < 0) continue;
                if (h.x[static_cast<size_t>(oi)].type != h.waterType) return 0;
                if (h.exclStart[static_cast<size_t>(oi)] != h.exclStart[static_cast<size_t>(oi + 1)]) return 0;
            }
            return 1;
        };
        cl.pureWi.resize(static_cast<size_t>(cl.nCi));
        cl.pureWj.resize(static_cast<size_t>(cl.nCj));
        for (int c = 0; c < cl.nCi; ++c) cl.pureWi[static_cast<size_t>(c)] = isPure(c * Ci, Ci);
        for (int c = 0; c < cl.nCj; ++c) cl.pureWj[static_cast<size_t>(c)] = isPure(c * Cj, Cj);
    }

    // Compute per-cluster AABBs over real atoms.
    auto makeAabb = [&](int nC, int C, std::vector<float4>& lo, std::vector<float4>& hi) {
        lo.resize(static_cast<size_t>(nC));
        hi.resize(static_cast<size_t>(nC));
        for (int c = 0; c < nC; ++c)
        {
            float lx = 1e30f, ly = 1e30f, lz = 1e30f, hx = -1e30f, hy = -1e30f, hz = -1e30f;
            for (int a = 0; a < C; ++a)
            {
                if (cl.origOfSlot[static_cast<size_t>(c * C + a)] < 0) continue;
                const float4 p = cl.slotX[static_cast<size_t>(c * C + a)];
                lx = std::min(lx, p.x); ly = std::min(ly, p.y); lz = std::min(lz, p.z);
                hx = std::max(hx, p.x); hy = std::max(hy, p.y); hz = std::max(hz, p.z);
            }
            if (hx - lx > 0.25f * bx || hy - ly > 0.25f * by || hz - lz > 0.25f * bz)
            {
                std::fprintf(stderr, "Cluster %d span too large for single shift!\n", c);
                std::exit(1);
            }
            lo[static_cast<size_t>(c)] = make_float4(lx, ly, lz, 0.0f);
            hi[static_cast<size_t>(c)] = make_float4(hx, hy, hz, 0.0f);
        }
    };
    std::vector<float4> iLo, iHi, jLo, jHi;
    makeAabb(cl.nCi, Ci, iLo, iHi);
    makeAabb(cl.nCj, Cj, jLo, jHi);

    // Coarse spatial hash on j cluster centers (cell >= maxRad*2 + rCut).
    float maxSpan = 0.0f;
    for (int c = 0; c < cl.nCi; ++c)
    {
        maxSpan = std::max(maxSpan, std::max({ iHi[c].x - iLo[c].x, iHi[c].y - iLo[c].y, iHi[c].z - iLo[c].z }));
    }
    for (int c = 0; c < cl.nCj; ++c)
    {
        maxSpan = std::max(maxSpan, std::max({ jHi[c].x - jLo[c].x, jHi[c].y - jLo[c].y, jHi[c].z - jLo[c].z }));
    }
    const float hStep = rCut + maxSpan + 0.05f;
    const int   gx = std::max(3, static_cast<int>(bx / hStep));
    const int   gy = std::max(3, static_cast<int>(by / hStep));
    const int   gz = std::max(3, static_cast<int>(bz / hStep));
    std::vector<std::vector<int>> grid(static_cast<size_t>(gx * gy * gz));
    for (int cj = 0; cj < cl.nCj; ++cj)
    {
        const float cx = 0.5f * (jLo[cj].x + jHi[cj].x);
        const float cy = 0.5f * (jLo[cj].y + jHi[cj].y);
        const float cz = 0.5f * (jLo[cj].z + jHi[cj].z);
        const int   ix = std::min(gx - 1, std::max(0, static_cast<int>(cx * gx / bx)));
        const int   iy = std::min(gy - 1, std::max(0, static_cast<int>(cy * gy / by)));
        const int   iz = std::min(gz - 1, std::max(0, static_cast<int>(cz * gz / bz)));
        grid[static_cast<size_t>((ix * gy + iy) * gz + iz)].push_back(cj);
    }

    const float r2 = rCut * rCut;
    const int   ratio = Ci / Cj; // 2 for 8x4, 1 for 4x4, 0 for 4x8
    cl.ww0PairOff.assign(static_cast<size_t>(cl.nCi + 1), 0);
    cl.ww0Off.assign(static_cast<size_t>(cl.nCi + 1), 0);
    cl.wwPOff.assign(static_cast<size_t>(cl.nCi + 1), 0);
    cl.mixOff.assign(static_cast<size_t>(cl.nCi + 1), 0);

    std::vector<uint16_t> rW0;
    std::vector<uint32_t> rWP, rM, rMM;
    for (int ci = 0; ci < cl.nCi; ++ci)
    {
        rW0.clear(); rWP.clear(); rM.clear(); rMM.clear();
        const float cx = 0.5f * (iLo[ci].x + iHi[ci].x);
        const float cy = 0.5f * (iLo[ci].y + iHi[ci].y);
        const float cz = 0.5f * (iLo[ci].z + iHi[ci].z);
        const int   ix = std::min(gx - 1, std::max(0, static_cast<int>(cx * gx / bx)));
        const int   iy = std::min(gy - 1, std::max(0, static_cast<int>(cy * gy / by)));
        const int   iz = std::min(gz - 1, std::max(0, static_cast<int>(cz * gz / bz)));
        const float4 al = iLo[ci], ah = iHi[ci];
        for (int ddx = -1; ddx <= 1; ++ddx)
            for (int ddy = -1; ddy <= 1; ++ddy)
                for (int ddz = -1; ddz <= 1; ++ddz)
                {
                    const auto& cell = grid[static_cast<size_t>(
                            (((ix + ddx + gx) % gx) * gy + ((iy + ddy + gy) % gy)) * gz
                            + ((iz + ddz + gz) % gz))];
                    for (int cj : cell)
                    {
                        if (halfList && cj < ci * ratio) continue;
                        const float jcx = 0.5f * (jLo[cj].x + jHi[cj].x);
                        const float jcy = 0.5f * (jLo[cj].y + jHi[cj].y);
                        const float jcz = 0.5f * (jLo[cj].z + jHi[cj].z);
                        const int   qx  = static_cast<int>(std::rintf((cx - jcx) * inv[0]));
                        const int   qy  = static_cast<int>(std::rintf((cy - jcy) * inv[1]));
                        const int   qz  = static_cast<int>(std::rintf((cz - jcz) * inv[2]));
                        const float tx = qx * bx, ty = qy * by, tz = qz * bz;
                        const float dx = std::max(0.0f, std::max(al.x - (jHi[cj].x + tx), (jLo[cj].x + tx) - ah.x));
                        const float dy = std::max(0.0f, std::max(al.y - (jHi[cj].y + ty), (jLo[cj].y + ty) - ah.y));
                        const float dz = std::max(0.0f, std::max(al.z - (jHi[cj].z + tz), (jLo[cj].z + tz) - ah.z));
                        if (dx * dx + dy * dy + dz * dz >= r2) continue;

                        const bool isSelf = (Ci >= Cj) ? (cj >= ci * ratio && cj < (ci + 1) * ratio)
                                                       : (ci >= cj * (Cj / Ci) && ci < (cj + 1) * (Cj / Ci));
                        if (exactFilter)
                        {
                            bool any = false;
                            for (int il = 0; il < Ci && !any; ++il)
                            {
                                const int si = ci * Ci + il;
                                if (cl.origOfSlot[si] < 0) continue;
                                const float4 a = cl.slotX[si];
                                for (int jl = 0; jl < Cj; ++jl)
                                {
                                    const int sj = cj * Cj + jl;
                                    if (cl.origOfSlot[sj] < 0) continue;
                                    if (isSelf && (halfList ? (si >= sj) : (si == sj))) continue;
                                    const float4 b = cl.slotX[sj];
                                    const float rx = a.x - (b.x + tx), ry = a.y - (b.y + ty), rz = a.z - (b.z + tz);
                                    if (rx * rx + ry * ry + rz * rz < r2) { any = true; break; }
                                }
                            }
                            if (!any) continue;
                        }

                        const uint32_t sIdx = static_cast<uint32_t>((qx + 1) * 9 + (qy + 1) * 3 + (qz + 1));
                        const bool     pure = (cl.pureWi[ci] && cl.pureWj[cj] && !isSelf);
                        if (pure && sIdx == kCentralShift)
                        {
                            rW0.push_back(static_cast<uint16_t>(cj));
                        }
                        else if (pure)
                        {
                            rWP.push_back(static_cast<uint32_t>(cj) | (sIdx << 16U));
                        }
                        else
                        {
                            uint32_t mask = 0U;
                            for (int il = 0; il < Ci; ++il)
                            {
                                const int si = ci * Ci + il;
                                const int oi = cl.origOfSlot[si];
                                for (int jl = 0; jl < Cj; ++jl)
                                {
                                    const int sj = cj * Cj + jl;
                                    const int oj = cl.origOfSlot[sj];
                                    if (isSelf && (halfList ? (si >= sj) : (si == sj))) continue;
                                    if (oi >= 0 && oj >= 0 && hostExcluded(h, oi, oj)) continue;
                                    mask |= (1U << (il * Cj + jl));
                                }
                            }
                            if (mask != 0U)
                            {
                                rM.push_back(static_cast<uint32_t>(cj) | (sIdx << 16U));
                                rMM.push_back(mask);
                            }
                        }
                    }
                }
        std::sort(rW0.begin(), rW0.end());
        std::sort(rWP.begin(), rWP.end());
        cl.totWw0 += rW0.size(); cl.totWwP += rWP.size(); cl.totMix += rM.size();
        cl.maxWw0 = std::max(cl.maxWw0, static_cast<int>(rW0.size()));
        cl.maxWwP = std::max(cl.maxWwP, static_cast<int>(rWP.size()));
        cl.maxMix = std::max(cl.maxMix, static_cast<int>(rM.size()));
        for (size_t k = 0; k < rW0.size(); ++k) cl.ww0.push_back(rW0[k]);
        for (size_t k = 0; k < rW0.size(); k += 2)
        {
            const uint32_t a = rW0[k];
            const uint32_t b = (k + 1 < rW0.size()) ? rW0[k + 1] : static_cast<uint32_t>(cl.nCj);
            cl.ww0Pairs.push_back(a | (b << 16U));
        }
        cl.wwP.insert(cl.wwP.end(), rWP.begin(), rWP.end());
        cl.mix.insert(cl.mix.end(), rM.begin(), rM.end());
        cl.mixMask.insert(cl.mixMask.end(), rMM.begin(), rMM.end());
        cl.ww0Off[ci + 1]     = static_cast<int>(cl.ww0.size());
        cl.ww0PairOff[ci + 1] = static_cast<int>(cl.ww0Pairs.size());
        cl.wwPOff[ci + 1]     = static_cast<int>(cl.wwP.size());
        cl.mixOff[ci + 1]     = static_cast<int>(cl.mix.size());
    }
    return cl;
}

template<typename T>
static T* upload(const std::vector<T>& v)
{
    const size_t bytes = std::max<size_t>(1, v.size()) * sizeof(T);
    T*           p     = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template<typename Fn>
static double timeGraphUs(cudaStream_t stream, int innerReps, int trials, Fn&& fn)
{
    for (int w = 0; w < 20; ++w) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t     g    = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int r = 0; r < innerReps; ++r) fn();
    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
    CUDA_CHECK(GMX5X_GRAPH_INST(&exec, g));
    CUDA_CHECK(cudaGraphDestroy(g));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<double> samples(static_cast<size_t>(trials));
    for (int t = 0; t < trials; ++t)
    {
        CUDA_CHECK(cudaEventRecord(e0, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        samples[static_cast<size_t>(t)] = double(ms) * 1000.0 / innerReps;
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct GpuBufs
{
    float4 *x = nullptr, *f = nullptr;
    float2* lj16 = nullptr;
    double *box = nullptr, *vir = nullptr, *epot = nullptr;
    int *ww0PairOff = nullptr, *ww0Off = nullptr, *wwPOff = nullptr, *mixOff = nullptr;
    uint32_t *ww0Pairs = nullptr, *wwP = nullptr, *mix = nullptr, *mixMask = nullptr;
    uint16_t* ww0 = nullptr;

    void init(const HostSystem& h, const HostClusterList& cl)
    {
        x = upload(cl.slotX);
        CUDA_CHECK(cudaMalloc(&f, cl.slotX.size() * sizeof(float4)));
        std::vector<float2> lj(256, make_float2(0.0f, 0.0f));
        for (int a = 0; a < h.nTypes; ++a)
            for (int b = 0; b < h.nTypes; ++b)
            {
                const auto& lp = h.lj[static_cast<size_t>(a * h.nTypes + b)];
                lj[static_cast<size_t>(a * 16 + b)] = make_float2(lp.c6x6, lp.c12x12);
            }
        lj16 = upload(lj);
        std::vector<double> bv = { h.box[0], h.box[1], h.box[2] };
        box = upload(bv);
        CUDA_CHECK(cudaMalloc(&vir, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&epot, sizeof(double)));
        ww0PairOff = upload(cl.ww0PairOff);
        ww0Off     = upload(cl.ww0Off);
        ww0Pairs   = upload(cl.ww0Pairs);
        ww0        = upload(cl.ww0);
        wwPOff     = upload(cl.wwPOff);
        wwP        = upload(cl.wwP);
        mixOff     = upload(cl.mixOff);
        mix        = upload(cl.mix);
        mixMask    = upload(cl.mixMask);
    }

    ClusterData view(const HostSystem& h, const HostClusterList& cl, bool usePairOff) const
    {
        const auto& ww = h.lj[static_cast<size_t>(h.waterType * h.nTypes + h.waterType)];
        return ClusterData{ x, f, lj16, box,
                            usePairOff ? ww0PairOff : ww0Off, ww0Pairs, ww0,
                            wwPOff, wwP, mixOff, mix, mixMask, vir, epot,
                            ww.c6x6, ww.c12x12, h.rvdw * h.rvdw, h.dispShift, h.repShift,
                            cl.nCi, cl.nCj };
    }

    void freeAll()
    {
        cudaFree(x); cudaFree(f); cudaFree(lj16); cudaFree(box); cudaFree(vir); cudaFree(epot);
        cudaFree(ww0PairOff); cudaFree(ww0Off); cudaFree(ww0Pairs); cudaFree(ww0);
        cudaFree(wwPOff); cudaFree(wwP); cudaFree(mixOff); cudaFree(mix); cudaFree(mixMask);
    }
};

static int g_fail = 0;

static void checkForce(const char* label, const HostSystem& h, const HostClusterList& cl,
                       const GpuBufs& g, const CpuForceRef& ref, bool checkV, bool checkE,
                       double& relFOut, double& relVOut, double& relEOut)
{
    std::vector<float4> hf(cl.slotX.size());
    CUDA_CHECK(cudaMemcpy(hf.data(), g.f, cl.slotX.size() * sizeof(float4), cudaMemcpyDeviceToHost));
    double err2 = 0.0, norm2 = 0.0;
    for (int s = 0; s < cl.nSlots; ++s)
    {
        const int oi = cl.origOfSlot[static_cast<size_t>(s)];
        if (oi < 0) continue;
        const double ex = double(hf[s].x) - ref.fx[oi];
        const double ey = double(hf[s].y) - ref.fy[oi];
        const double ez = double(hf[s].z) - ref.fz[oi];
        err2 += ex * ex + ey * ey + ez * ez;
        norm2 += ref.fx[oi] * ref.fx[oi] + ref.fy[oi] * ref.fy[oi] + ref.fz[oi] * ref.fz[oi];
    }
    relFOut = std::sqrt(err2 / std::max(1.0, norm2));
    relVOut = 0.0;
    relEOut = 0.0;
    if (checkV)
    {
        double gv = 0.0;
        CUDA_CHECK(cudaMemcpy(&gv, g.vir, sizeof(double), cudaMemcpyDeviceToHost));
        relVOut = std::fabs(gv - ref.virTrace) / std::max(1.0, std::fabs(ref.virTrace));
    }
    if (checkE)
    {
        double ge = 0.0;
        CUDA_CHECK(cudaMemcpy(&ge, g.epot, sizeof(double), cudaMemcpyDeviceToHost));
        relEOut = std::fabs(ge - ref.epot) / std::max(1.0, std::fabs(ref.epot));
    }
    if (!(relFOut < 1e-5) || (checkV && !(relVOut < 1e-5)) || (checkE && !(relEOut < 1e-5)))
    {
        std::printf("  FAIL %s: relF=%.3e relV=%.3e relE=%.3e (n=%d)\n", label, relFOut, relVOut, relEOut, h.size());
        ++g_fail;
    }
}

template<typename LaunchP, typename LaunchV, typename LaunchE>
static void evalKernel(const char* name, const HostSystem& h, const HostClusterList& cl,
                       const GpuBufs& g, const CpuForceRef& ref0, const CpuForceRef& refD,
                       const std::vector<float4>& dispX, bool needsZeroF, cudaStream_t stream,
                       LaunchP lp, LaunchV lv, LaunchE le)
{
    double rF = 0, rV = 0, rE = 0, rFD = 0, rVD = 0, rED = 0;
    // Step-0 plain
    CUDA_CHECK(cudaMemsetAsync(g.f, needsZeroF ? 0 : 0x7f, cl.slotX.size() * sizeof(float4), stream));
    lp();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    checkForce(name, h, cl, g, ref0, false, false, rF, rV, rE);
    // Step-0 Ener+Vir
    CUDA_CHECK(cudaMemsetAsync(g.f, 0, cl.slotX.size() * sizeof(float4), stream));
    CUDA_CHECK(cudaMemsetAsync(g.vir, 0, sizeof(double), stream));
    CUDA_CHECK(cudaMemsetAsync(g.epot, 0, sizeof(double), stream));
    le();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    checkForce(name, h, cl, g, ref0, true, true, rF, rV, rE);
    // Step-0 Trace1 Vir
    CUDA_CHECK(cudaMemsetAsync(g.f, 0, cl.slotX.size() * sizeof(float4), stream));
    CUDA_CHECK(cudaMemsetAsync(g.vir, 0, sizeof(double), stream));
    lv();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double rFV = 0, rVV = 0, rEV = 0;
    checkForce(name, h, cl, g, ref0, true, false, rFV, rVV, rEV);
    rV = std::max(rV, rVV);
    // Displaced unwrapped check (no rebuild!)
    CUDA_CHECK(cudaMemcpyAsync(g.x, dispX.data(), dispX.size() * sizeof(float4), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(g.f, 0, cl.slotX.size() * sizeof(float4), stream));
    CUDA_CHECK(cudaMemsetAsync(g.vir, 0, sizeof(double), stream));
    CUDA_CHECK(cudaMemsetAsync(g.epot, 0, sizeof(double), stream));
    le();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    checkForce(name, h, cl, g, refD, true, true, rFD, rVD, rED);
    // Restore step-0 x
    CUDA_CHECK(cudaMemcpyAsync(g.x, cl.slotX.data(), cl.slotX.size() * sizeof(float4), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const double usP = timeGraphUs(stream, 80, 11, [&]() {
        if (needsZeroF) CUDA_CHECK(cudaMemsetAsync(g.f, 0, cl.slotX.size() * sizeof(float4), stream));
        lp();
    });
    const double usPBare = needsZeroF ? timeGraphUs(stream, 80, 11, [&]() { lp(); }) : usP;
    const double usV = timeGraphUs(stream, 80, 11, [&]() {
        if (needsZeroF) CUDA_CHECK(cudaMemsetAsync(g.f, 0, cl.slotX.size() * sizeof(float4), stream));
        lv();
    });
    const double usE = timeGraphUs(stream, 80, 11, [&]() {
        if (needsZeroF) CUDA_CHECK(cudaMemsetAsync(g.f, 0, cl.slotX.size() * sizeof(float4), stream));
        le();
    });
    std::printf("  %-18s | pln=%6.2f (bare=%5.2f) vir=%6.2f ene=%6.2f us | relF=%.2e relV=%.2e relE=%.2e | dispF=%.2e\n",
                name, usP, usPBare, usV, usE, rF, rV, rE, rFD);
}

static std::vector<float4> makeDisplaced(const HostClusterList& cl, float amp)
{
    std::vector<float4> out = cl.slotX;
    uint32_t            rng = 0x13579bdfU;
    auto                rnd = [&]() {
        rng = rng * 1664525U + 1013904223U;
        return (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * 2.0f * amp;
    };
    for (int s = 0; s < cl.nSlots; ++s)
    {
        if (cl.origOfSlot[s] < 0) continue;
        out[s].x += rnd();
        out[s].y += rnd();
        out[s].z += rnd();
    }
    return out;
}

static void run4x4Suite(const HostSystem& h, int ncxy, float rIn, const char* tag, bool exactFilter, cudaStream_t stream)
{
    const auto cl   = buildClusters(h, ncxy, 4, 4, rIn, false, exactFilter);
    const auto clH  = buildClusters(h, ncxy, 4, 4, rIn, true, exactFilter, &cl);
    const float dAmp = std::max(0.005f, (rIn - h.rvdw) * 0.25f);
    const auto disp = makeDisplaced(cl, dAmp);
    const auto ref0 = computeCpuRef(h, cl.slotX, cl.origOfSlot);
    const auto refD = computeCpuRef(h, disp, cl.origOfSlot);
    const size_t totF = cl.totWw0 + cl.totWwP + cl.totMix;
    const size_t totH = clH.totWw0 + clH.totWwP + clH.totMix;
    const double mbF  = (cl.totWw0 * 2.0 + cl.totWwP * 4.0 + cl.totMix * 8.0) / 1e6;
    const double mbH  = (clH.totWw0 * 2.0 + clH.totWwP * 4.0 + clH.totMix * 8.0) / 1e6;
    std::printf("\n=== 4x4 %s ncxy=%d r=%.3f (%s) nCl=%d dum=%d ===\n",
                tag, ncxy, rIn, exactFilter ? "exact" : "aabb", cl.nCi, cl.nDummy);
    std::printf("  Full: cp=%.3fM (ww0=%.1f%% wwP=%.1f%% mix=%.1f%%) pairs=%.2fM list=%.2f MB max=(%d,%d,%d)\n",
                totF / 1e6, 100.0 * cl.totWw0 / totF, 100.0 * cl.totWwP / totF, 100.0 * cl.totMix / totF,
                totF * 16.0 / 1e6, mbF, cl.maxWw0, cl.maxWwP, cl.maxMix);
    std::printf("  Half: cp=%.3fM (ww0=%.1f%% wwP=%.1f%% mix=%.1f%%) pairs=%.2fM list=%.2f MB max=(%d,%d,%d)\n",
                totH / 1e6, 100.0 * clH.totWw0 / totH, 100.0 * clH.totWwP / totH, 100.0 * clH.totMix / totH,
                totH * 16.0 / 1e6, mbH, clH.maxWw0, clH.maxWwP, clH.maxMix);

    GpuBufs gf, gh;
    gf.init(h, cl);
    gh.init(h, clH);
    const ClusterData dfP = gf.view(h, cl, true);
    const ClusterData df1 = gf.view(h, cl, false);
    const ClusterData dhP = gh.view(h, clH, true);
    const int         blkW = (cl.nCi * 32 + kBlock - 1) / kBlock;
    const int         blkH = (cl.nCi * 16 + kBlock - 1) / kBlock;

    evalKernel("F4x4 rsqrtf u2", h, cl, gf, ref0, refD, disp, false, stream,
               [&]() { forceF4x4<0, 2, false, false><<<blkW, kBlock, 0, stream>>>(dfP); },
               [&]() { forceF4x4<0, 2, true, false><<<blkW, kBlock, 0, stream>>>(dfP); },
               [&]() { forceF4x4<0, 2, true, true><<<blkW, kBlock, 0, stream>>>(dfP); });
    evalKernel("F4x4 rcpApp u2", h, cl, gf, ref0, refD, disp, false, stream,
               [&]() { forceF4x4<1, 2, false, false><<<blkW, kBlock, 0, stream>>>(dfP); },
               [&]() { forceF4x4<1, 2, true, false><<<blkW, kBlock, 0, stream>>>(dfP); },
               [&]() { forceF4x4<1, 2, true, true><<<blkW, kBlock, 0, stream>>>(dfP); });
    evalKernel("F4x4 rcpApp u4", h, cl, gf, ref0, refD, disp, false, stream,
               [&]() { forceF4x4<1, 4, false, false><<<blkW, kBlock, 0, stream>>>(dfP); },
               [&]() { forceF4x4<1, 4, true, false><<<blkW, kBlock, 0, stream>>>(dfP); },
               [&]() { forceF4x4<1, 4, true, true><<<blkW, kBlock, 0, stream>>>(dfP); });
    evalKernel("F4x4 rsqApp u4", h, cl, gf, ref0, refD, disp, false, stream,
               [&]() { forceF4x4<2, 4, false, false><<<blkW, kBlock, 0, stream>>>(dfP); },
               [&]() { forceF4x4<2, 4, true, false><<<blkW, kBlock, 0, stream>>>(dfP); },
               [&]() { forceF4x4<2, 4, true, true><<<blkW, kBlock, 0, stream>>>(dfP); });
    evalKernel("F4x4_16 rcp u4", h, cl, gf, ref0, refD, disp, false, stream,
               [&]() { forceF4x4_16<1, 4, false, false><<<blkH, kBlock, 0, stream>>>(df1); },
               [&]() { forceF4x4_16<1, 4, true, false><<<blkH, kBlock, 0, stream>>>(df1); },
               [&]() { forceF4x4_16<1, 4, true, true><<<blkH, kBlock, 0, stream>>>(df1); });
    evalKernel("H4x4 rsqrtf u2", h, clH, gh, ref0, refD, disp, true, stream,
               [&]() { forceH4x4<0, 2, false, false><<<blkW, kBlock, 0, stream>>>(dhP); },
               [&]() { forceH4x4<0, 2, true, false><<<blkW, kBlock, 0, stream>>>(dhP); },
               [&]() { forceH4x4<0, 2, true, true><<<blkW, kBlock, 0, stream>>>(dhP); });
    evalKernel("H4x4 rcpApp u4", h, clH, gh, ref0, refD, disp, true, stream,
               [&]() { forceH4x4<1, 4, false, false><<<blkW, kBlock, 0, stream>>>(dhP); },
               [&]() { forceH4x4<1, 4, true, false><<<blkW, kBlock, 0, stream>>>(dhP); },
               [&]() { forceH4x4<1, 4, true, true><<<blkW, kBlock, 0, stream>>>(dhP); });

    // GPU prune benchmark from outer r=1.669 -> rIn (only when exactFilter).
    if (exactFilter)
    {
        const auto outer = buildClusters(h, ncxy, 4, 4, 1.669f, false, false, &cl);
        const auto outerH = buildClusters(h, ncxy, 4, 4, 1.669f, true, false, &cl);
        auto benchPrune = [&](const char* pTag, const HostClusterList& o, const HostClusterList& innerRef) {
            const int capW0 = std::max(16, (o.maxWw0 + 32) & ~1);
            const int capWP = std::max(16, o.maxWwP + 32);
            const int capM  = std::max(16, o.maxMix + 32);
            float4 *cMin = nullptr, *cMax = nullptr;
            CUDA_CHECK(cudaMalloc(&cMin, o.nCj * sizeof(float4)));
            CUDA_CHECK(cudaMalloc(&cMax, o.nCj * sizeof(float4)));
            int *oW0Off = upload(o.ww0Off), *oWPOff = upload(o.wwPOff), *oMOff = upload(o.mixOff);
            uint16_t* oW0 = upload(o.ww0);
            uint32_t *oWP = upload(o.wwP), *oM = upload(o.mix), *oMM = upload(o.mixMask);
            uint16_t* iW0 = nullptr;
            uint32_t *iWP = nullptr, *iM = nullptr, *iMM = nullptr;
            int *iW0C = nullptr, *iWPC = nullptr, *iMC = nullptr;
            CUDA_CHECK(cudaMalloc(&iW0, size_t(o.nCi) * capW0 * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&iWP, size_t(o.nCi) * capWP * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&iM, size_t(o.nCi) * capM * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&iMM, size_t(o.nCi) * capM * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&iW0C, o.nCi * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&iWPC, o.nCi * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&iMC, o.nCi * sizeof(int)));
            const int bA = (o.nCj + 255) / 256;
            const int bP = (o.nCi * 32 + kBlock - 1) / kBlock;
            const double usAabb = timeGraphUs(stream, 80, 11, [&]() {
                buildClusterAabb4<<<bA, 256, 0, stream>>>(gf.x, o.nCj, cMin, cMax);
                prune4x4Kernel<false><<<bP, kBlock, 0, stream>>>(
                        gf.x, cMin, cMax, gf.box, o.nCi, o.nCj, rIn * rIn,
                        oW0Off, oW0, oWPOff, oWP, oMOff, oM, oMM,
                        iW0, iW0C, capW0, iWP, iWPC, capWP, iM, iMM, iMC, capM);
            });
            const double usExact = timeGraphUs(stream, 80, 11, [&]() {
                buildClusterAabb4<<<bA, 256, 0, stream>>>(gf.x, o.nCj, cMin, cMax);
                prune4x4Kernel<true><<<bP, kBlock, 0, stream>>>(
                        gf.x, cMin, cMax, gf.box, o.nCi, o.nCj, rIn * rIn,
                        oW0Off, oW0, oWPOff, oWP, oMOff, oM, oMM,
                        iW0, iW0C, capW0, iWP, iWPC, capWP, iM, iMM, iMC, capM);
            });
            // Verify exact pruned counts match innerRef for ww0 & wwP.
            std::vector<int> hW0C(o.nCi), hWPC(o.nCi);
            CUDA_CHECK(cudaMemcpy(hW0C.data(), iW0C, o.nCi * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hWPC.data(), iWPC, o.nCi * sizeof(int), cudaMemcpyDeviceToHost));
            size_t sW0 = 0, sWP = 0;
            for (int c = 0; c < o.nCi; ++c) { sW0 += hW0C[c]; sWP += hWPC[c]; }
            const bool ok = (sW0 == innerRef.totWw0 && sWP == innerRef.totWwP);
            if (!ok) ++g_fail;
            std::printf("  Prune %-12s | outer=%.3fM | aabb=%5.2f us exact=%5.2f us | ww0=%zu/%zu wwP=%zu/%zu %s\n",
                        pTag, (o.totWw0 + o.totWwP + o.totMix) / 1e6, usAabb, usExact,
                        sW0, innerRef.totWw0, sWP, innerRef.totWwP, ok ? "PASS" : "FAIL");
            cudaFree(cMin); cudaFree(cMax); cudaFree(oW0Off); cudaFree(oW0); cudaFree(oWPOff); cudaFree(oWP);
            cudaFree(oMOff); cudaFree(oM); cudaFree(oMM); cudaFree(iW0); cudaFree(iWP); cudaFree(iM);
            cudaFree(iMM); cudaFree(iW0C); cudaFree(iWPC); cudaFree(iMC);
        };
        benchPrune("Full 4x4", outer, cl);
        benchPrune("Half 4x4", outerH, clH);
    }

    gf.freeAll();
    gh.freeAll();
}

static void run8x4Suite(const HostSystem& h, int ncxy, float rIn, const char* tag, cudaStream_t stream)
{
    const auto clF  = buildClusters(h, ncxy, 8, 4, rIn, false, true);
    const auto clH  = buildClusters(h, ncxy, 8, 4, rIn, true, true, &clF);
    const auto cl48 = buildClusters(h, ncxy, 4, 8, rIn, false, true);
    const float dAmp = std::max(0.005f, (rIn - h.rvdw) * 0.25f);
    const auto disp = makeDisplaced(clF, dAmp);
    const auto ref0 = computeCpuRef(h, clF.slotX, clF.origOfSlot);
    const auto refD = computeCpuRef(h, disp, clF.origOfSlot);
    const size_t totF = clF.totWw0 + clF.totWwP + clF.totMix;
    const size_t totH = clH.totWw0 + clH.totWwP + clH.totMix;
    const size_t tot48 = cl48.totWw0 + cl48.totWwP + cl48.totMix;
    std::printf("\n=== 8x4 & 4x8 %s ncxy=%d r=%.3f (exact) nCi8=%d nCj4=%d dum=%d ===\n",
                tag, ncxy, rIn, clF.nCi, clF.nCj, clF.nDummy);
    std::printf("  8x4 Full: cp=%.3fM pairs=%.2fM | 8x4 Half: cp=%.3fM pairs=%.2fM | 4x8 Full: cp=%.3fM pairs=%.2fM\n",
                totF / 1e6, totF * 32.0 / 1e6, totH / 1e6, totH * 32.0 / 1e6, tot48 / 1e6, tot48 * 32.0 / 1e6);

    GpuBufs gf, gh, g48;
    gf.init(h, clF);
    gh.init(h, clH);
    g48.init(h, cl48);
    const ClusterData df  = gf.view(h, clF, false);
    const ClusterData dh  = gh.view(h, clH, false);
    const ClusterData d48 = g48.view(h, cl48, false);
    const int         b8  = (clF.nCi * 32 + kBlock - 1) / kBlock;
    const int         b48 = (cl48.nCi * 32 + kBlock - 1) / kBlock;

    evalKernel("F8x4 rsqrtf u2", h, clF, gf, ref0, refD, disp, false, stream,
               [&]() { forceF32<8, 4, 0, 2, false, false><<<b8, kBlock, 0, stream>>>(df); },
               [&]() { forceF32<8, 4, 0, 2, true, false><<<b8, kBlock, 0, stream>>>(df); },
               [&]() { forceF32<8, 4, 0, 2, true, true><<<b8, kBlock, 0, stream>>>(df); });
    evalKernel("F8x4 rcpApp u4", h, clF, gf, ref0, refD, disp, false, stream,
               [&]() { forceF32<8, 4, 1, 4, false, false><<<b8, kBlock, 0, stream>>>(df); },
               [&]() { forceF32<8, 4, 1, 4, true, false><<<b8, kBlock, 0, stream>>>(df); },
               [&]() { forceF32<8, 4, 1, 4, true, true><<<b8, kBlock, 0, stream>>>(df); });
    evalKernel("F4x8 rcpApp u4", h, cl48, g48, ref0, refD, disp, false, stream,
               [&]() { forceF32<4, 8, 1, 4, false, false><<<b48, kBlock, 0, stream>>>(d48); },
               [&]() { forceF32<4, 8, 1, 4, true, false><<<b48, kBlock, 0, stream>>>(d48); },
               [&]() { forceF32<4, 8, 1, 4, true, true><<<b48, kBlock, 0, stream>>>(d48); });
    evalKernel("H8x4 rsqrtf u2", h, clH, gh, ref0, refD, disp, true, stream,
               [&]() { forceH8x4<0, 2, false, false><<<b8, kBlock, 0, stream>>>(dh); },
               [&]() { forceH8x4<0, 2, true, false><<<b8, kBlock, 0, stream>>>(dh); },
               [&]() { forceH8x4<0, 2, true, true><<<b8, kBlock, 0, stream>>>(dh); });
    evalKernel("H8x4 rcpApp u4", h, clH, gh, ref0, refD, disp, true, stream,
               [&]() { forceH8x4<1, 4, false, false><<<b8, kBlock, 0, stream>>>(dh); },
               [&]() { forceH8x4<1, 4, true, false><<<b8, kBlock, 0, stream>>>(dh); },
               [&]() { forceH8x4<1, 4, true, true><<<b8, kBlock, 0, stream>>>(dh); });

    gf.freeAll();
    gh.freeAll();
    g48.freeAll();
}

} // namespace neon_cl

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "Usage: %s <B.cgl>\n", argv[0]);
        return 2;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const HostSystem h = HostSystem::load(argv[1]);
    std::printf("Loaded %s: n=%d nTypes=%d waterType=%d qAllZero=%d rvdw=%.3f box=(%.5f,%.5f,%.5f)\n",
                argv[1], h.size(), h.nTypes, h.waterType, int(h.qAllZero), h.rvdw,
                h.box[0], h.box[1], h.box[2]);
    if (!h.qAllZero || h.waterType < 0)
    {
        std::fprintf(stderr, "Requires qAllZero && waterType >= 0\n");
        return 2;
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // calcVerletBufferSize(4,4) from results/astra_verlet_B.tsv: s=8 -> 1.218, s=5 -> 1.169, s=10 -> 1.259.
    neon_cl::run4x4Suite(h, 21, 1.218f, "B s=8", true, stream);
    neon_cl::run4x4Suite(h, 21, 1.218f, "B s=8", false, stream);
    neon_cl::run4x4Suite(h, 24, 1.218f, "B s=8", true, stream);
    neon_cl::run4x4Suite(h, 21, 1.169f, "B s=5", true, stream);
    neon_cl::run4x4Suite(h, 21, 1.259f, "B s=10", true, stream);
    neon_cl::run8x4Suite(h, 21, 1.218f, "B s=8", stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\n%s (%d failures).\n",
                neon_cl::g_fail == 0 ? "ALL CLUSTER-NB PARITY CHECKS PASSED" : "CLUSTER-NB PARITY FAILED",
                neon_cl::g_fail);
    return neon_cl::g_fail == 0 ? 0 : 1;
}
