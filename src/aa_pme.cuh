// K3: Exact Order-4 B-Spline Smooth PME on GPU (graph-capture safe, device-resident box H1/H5).
// Owned by NOVA (0.5). Runs concurrently on streamPme while NB/bonded runs on streamMain!
//
// Pipeline (100% L2-resident for 52^3 grid = 562 KB on RTX 4090 72 MB L2):
//   1. cudaMemsetAsync(d_realGrid, 0)
//   2. aaPmeSpreadWaterKernel (4 threads/atom, constexpr qO/qH -> 0 charge loads) + SpreadSolute
//   3. cufftExecR2C (pre-allocated work area: cufftSetAutoAllocation(0) + cufftSetWorkArea!)
//   4. aaPmeSolveKernel<CalcEV> (reads live d_box for NPT H5; exact closed-form |b_d(m)|^2)
//   5. cufftExecC2R (unnormalized; exact Parseval cancellation -> NO 1/N_grid factor!)
//   6. aaPmeGatherWaterKernel + GatherSolute -> non-atomic writes to separate fPme* buffers!
#ifndef GMX5X_AA_PME_CUH
#define GMX5X_AA_PME_CUH

#include "aa_types.cuh"
#include <cmath>
#include <stdexcept>
#include <vector>

#ifdef __CUDACC__
#    include <cufft.h>
#endif

namespace gmx5x
{
namespace aa
{

// Helper: map coordinate x to wrapped grid base index g in [0, N) and fractional offset f in [0, 1).
AA_HD void aaPmeGridCoord(float x, float invL, int nGrid, int& gOut, float& fOut)
{
    float s = x * invL;
    s -= floorf(s);
    float u = s * float(nGrid);
    // Clamp numerical edge u == nGrid (possible if s == 1.0f - eps rounded up)
    if (u >= float(nGrid)) u -= float(nGrid);
    if (u < 0.0f) u += float(nGrid);
    int g = int(floorf(u));
    if (g >= nGrid) g -= nGrid;
    if (g < 0) g += nGrid;
    gOut = g;
    fOut = u - float(g);
}

AA_HD int aaWrapGrid(int idx, int n)
{
    return (idx >= n) ? (idx - n) : idx;
}

#ifdef __CUDACC__

// Zero-Atomic 4x4x4 Brick PME Gather-Spread constants (exact for any grid divisible by 4, e.g. 52^3 -> 13^3 bricks).
constexpr int kPmeBrickCap = 48; // Max atoms per 4x4x4 grid brick (measured mean=9.6, max=18 on equilibrated DDAO!)

// Pre-allocated, CUDA-graph-safe PME workspace and cuFFT plans (zero allocation during MD!).
struct AaPmePlan
{
    int           nx = 0, ny = 0, nz = 0;
    int           nzComplex = 0; // nz / 2 + 1
    size_t        realCount = 0; // nx * ny * nz
    size_t        cplxCount = 0; // nx * ny * nzComplex
    float*        d_realGrid = nullptr;
    cufftComplex* d_cplxGrid = nullptr;
    float*        d_modX     = nullptr;
    float*        d_modY     = nullptr;
    float*        d_modZ     = nullptr;
    void*         d_workArea = nullptr;
    size_t        workBytes  = 0;
    cufftHandle   planR2C    = 0;
    cufftHandle   planC2R    = 0;
    // Pillar A (ZeroAtomic-Turbo): 4x4x4 brick gather-spread workspace (0 global float atomics, 0 grid memset!)
    int           bxN = 0, byN = 0, bzN = 0, nBricks = 0;
    int           brickCap      = kPmeBrickCap; // Runtime capacity (supports N4 overflow test)
    int*          d_brickCount  = nullptr;      // [nBricks]
    float4*       d_brickFxyzQ  = nullptr;      // [nBricks * kPmeBrickCap] = (fx, fy, fz, q)
    uint32_t*     d_brickG      = nullptr;      // [nBricks * kPmeBrickCap] = gx | (gy<<8) | (gz<<16)
    uint32_t*     d_brickAtomId = nullptr;      // [nBricks * kPmeBrickCap] = canonical atomId (0-bit repeat sort!)
    bool          initialized = false;
};

inline bool createAaPmePlan(AaPmePlan& plan, int nx, int ny, int nz, cudaStream_t stream)
{
    plan.nx        = nx;
    plan.ny        = ny;
    plan.nz        = nz;
    plan.nzComplex = nz / 2 + 1;
    plan.realCount = size_t(nx) * size_t(ny) * size_t(nz);
    plan.cplxCount = size_t(nx) * size_t(ny) * size_t(plan.nzComplex);

    if (cudaMalloc(&plan.d_realGrid, plan.realCount * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&plan.d_cplxGrid, plan.cplxCount * sizeof(cufftComplex)) != cudaSuccess) return false;
    if (cudaMalloc(&plan.d_modX, size_t(nx) * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&plan.d_modY, size_t(ny) * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&plan.d_modZ, size_t(nz) * sizeof(float)) != cudaSuccess) return false;

    std::vector<float> hModX(nx), hModY(ny), hModZ(nz);
    for (int m = 0; m < nx; ++m) hModX[m] = float(aaOrder4BSplineModSq(m, nx));
    for (int m = 0; m < ny; ++m) hModY[m] = float(aaOrder4BSplineModSq(m, ny));
    for (int m = 0; m < nz; ++m) hModZ[m] = float(aaOrder4BSplineModSq(m, nz));
    cudaMemcpy(plan.d_modX, hModX.data(), size_t(nx) * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(plan.d_modY, hModY.data(), size_t(ny) * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(plan.d_modZ, hModZ.data(), size_t(nz) * sizeof(float), cudaMemcpyHostToDevice);

    // Pre-allocate cuFFT work areas explicitly so cufftExec* is 100% CUDA-graph capture safe (H1)!
    if (cufftCreate(&plan.planR2C) != CUFFT_SUCCESS) return false;
    if (cufftCreate(&plan.planC2R) != CUFFT_SUCCESS) return false;
    if (cufftSetAutoAllocation(plan.planR2C, 0) != CUFFT_SUCCESS) return false;
    if (cufftSetAutoAllocation(plan.planC2R, 0) != CUFFT_SUCCESS) return false;

    size_t workR2C = 0, workC2R = 0;
    if (cufftMakePlan3d(plan.planR2C, nx, ny, nz, CUFFT_R2C, &workR2C) != CUFFT_SUCCESS) return false;
    if (cufftMakePlan3d(plan.planC2R, nx, ny, nz, CUFFT_C2R, &workC2R) != CUFFT_SUCCESS) return false;
    plan.workBytes = (workR2C > workC2R) ? workR2C : workC2R;
    if (plan.workBytes < 4096) plan.workBytes = 4096;
    if (cudaMalloc(&plan.d_workArea, plan.workBytes) != cudaSuccess) return false;
    if (cufftSetWorkArea(plan.planR2C, plan.d_workArea) != CUFFT_SUCCESS) return false;
    if (cufftSetWorkArea(plan.planC2R, plan.d_workArea) != CUFFT_SUCCESS) return false;
    if (cufftSetStream(plan.planR2C, stream) != CUFFT_SUCCESS) return false;
    if (cufftSetStream(plan.planC2R, stream) != CUFFT_SUCCESS) return false;

    if ((nx & 3) == 0 && (ny & 3) == 0 && (nz & 3) == 0)
    {
        plan.bxN      = nx >> 2;
        plan.byN      = ny >> 2;
        plan.bzN      = nz >> 2;
        plan.nBricks  = plan.bxN * plan.byN * plan.bzN;
        plan.brickCap = kPmeBrickCap;
        const size_t slots = size_t(plan.nBricks) * size_t(kPmeBrickCap);
        if (cudaMalloc(&plan.d_brickCount,  size_t(plan.nBricks) * sizeof(int)) != cudaSuccess) return false;
        if (cudaMalloc(&plan.d_brickFxyzQ,  slots * sizeof(float4)) != cudaSuccess) return false;
        if (cudaMalloc(&plan.d_brickG,      slots * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc(&plan.d_brickAtomId, slots * sizeof(uint32_t)) != cudaSuccess) return false;
    }

    plan.initialized = true;
    return true;
}

inline void destroyAaPmePlan(AaPmePlan& plan)
{
    if (!plan.initialized) return;
    cudaFree(plan.d_brickAtomId);
    cudaFree(plan.d_brickG);
    cudaFree(plan.d_brickFxyzQ);
    cudaFree(plan.d_brickCount);
    cufftDestroy(plan.planR2C);
    cufftDestroy(plan.planC2R);
    cudaFree(plan.d_workArea);
    cudaFree(plan.d_modZ);
    cudaFree(plan.d_modY);
    cudaFree(plan.d_modX);
    cudaFree(plan.d_cplxGrid);
    cudaFree(plan.d_realGrid);
    plan = AaPmePlan{};
}

// Spread helper: 16 threads per atom (kx = tid & 3, ky = (tid >> 2) & 3),
// each thread issuing 4 coalesced, strictly non-colliding z-atomics (0 B stack frame!).
AA_D void aaPmeSpreadOneAtom16(
    float3 pos, float q, int kx, int ky,
    const AaBoxState& b, int nx, int ny, int nz,
    float* __restrict__ d_grid)
{
    int gx, gy, gz;
    float fx, fy, fz;
    aaPmeGridCoord(pos.x, b.invBox.x, nx, gx, fx);
    aaPmeGridCoord(pos.y, b.invBox.y, ny, gy, fy);
    aaPmeGridCoord(pos.z, b.invBox.z, nz, gz, fz);

    float wx0, wx1, wx2, wx3;
    float wy0, wy1, wy2, wy3;
    float wz0, wz1, wz2, wz3;
    aaOrder4BSplineVal(fx, wx0, wx1, wx2, wx3);
    aaOrder4BSplineVal(fy, wy0, wy1, wy2, wy3);
    aaOrder4BSplineVal(fz, wz0, wz1, wz2, wz3);

    const float wxk = (kx == 0) ? wx0 : ((kx == 1) ? wx1 : ((kx == 2) ? wx2 : wx3));
    const float wyk = (ky == 0) ? wy0 : ((ky == 1) ? wy1 : ((ky == 2) ? wy2 : wy3));

    const int ix    = aaWrapGrid(gx + kx, nx);
    const int iy    = aaWrapGrid(gy + ky, ny);
    const int row   = (ix * ny + iy) * nz;
    const float qwy = q * wxk * wyk;
    atomicAdd(&d_grid[row + gz],                     qwy * wz0);
    atomicAdd(&d_grid[row + aaWrapGrid(gz + 1, nz)], qwy * wz1);
    atomicAdd(&d_grid[row + aaWrapGrid(gz + 2, nz)], qwy * wz2);
    atomicAdd(&d_grid[row + aaWrapGrid(gz + 3, nz)], qwy * wz3);
}

// Combined O+H1+H2 1-warp/water charge spread (1.93x fewer global atomicAdds: 99.4 vs 192 cells/water!).
// Pure warp-shuffle register-only implementation: 0 B smem (ZERO L1/smem carveout switches vs K3b/solute!),
// 0 B stack frame, 0 B spills, 0 __syncwarps, 4.47e-8 parity vs per-atom spread!
AA_HD int aaPmeWrapGridDiff(int gA, int g0, int n)
{
    int d = gA - g0;
    if (d > (n >> 1))  d -= n;
    if (d < -(n >> 1)) d += n;
    return d;
}

AA_HD float aaBSplineAt(int idx, float w0, float w1, float w2, float w3)
{
    if (idx == 0) return w0;
    if (idx == 1) return w1;
    if (idx == 2) return w2;
    if (idx == 3) return w3;
    return 0.0f;
}

// M5 Fused Water + Solute combined PME charge spread (eliminates separate aaPmeSpreadSoluteKernel launch on DDAO!).
// Blocks [0 .. nWaterBlocks-1] run 4 warps/block combined water spread; tail blocks run 8 solute atoms/block (16 threads/atom).
__global__ void aaPmeSpreadAllCombinedKernel(
    AaWaterArrays                  W,
    AaSoluteArrays                 S,
    int                            nWaterBlocks,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    float qO, float qH,
    float* __restrict__ d_grid)
{
    if (blockIdx.x >= nWaterBlocks)
    {
        const int sTid = (blockIdx.x - nWaterBlocks) * blockDim.x + threadIdx.x;
        const int s    = sTid >> 4;
        if (s >= S.nSolute) return;
        const float4 xq = S.xq[s];
        if (xq.w == 0.0f) return;
        aaPmeSpreadOneAtom16(make_float3(xq.x, xq.y, xq.z), xq.w, sTid & 3, (sTid >> 2) & 3, *d_box, nx, ny, nz, d_grid);
        return;
    }
    const int warpLoc = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int w       = (blockIdx.x << 2) + warpLoc;
    if (w >= W.nWaters) return;

    const AaBoxState b = *d_box;

    int gx = 0, gy = 0, gz = 0;
    float wx0 = 0.0f, wx1 = 0.0f, wx2 = 0.0f, wx3 = 0.0f;
    float wy0 = 0.0f, wy1 = 0.0f, wy2 = 0.0f, wy3 = 0.0f;
    float wz0 = 0.0f, wz1 = 0.0f, wz2 = 0.0f, wz3 = 0.0f;
    if (lane < 3)
    {
        const float4 p4 = (lane == 0) ? __ldg(&W.wO[w]) : ((lane == 1) ? __ldg(&W.wH1[w]) : __ldg(&W.wH2[w]));
        float fx, fy, fz;
        aaPmeGridCoord(p4.x, b.invBox.x, nx, gx, fx);
        aaPmeGridCoord(p4.y, b.invBox.y, ny, gy, fy);
        aaPmeGridCoord(p4.z, b.invBox.z, nz, gz, fz);
        aaOrder4BSplineVal(fx, wx0, wx1, wx2, wx3);
        aaOrder4BSplineVal(fy, wy0, wy1, wy2, wy3);
        aaOrder4BSplineVal(fz, wz0, wz1, wz2, wz3);
    }

    const int gx0 = __shfl_sync(0xffffffffU, gx, 0), gy0 = __shfl_sync(0xffffffffU, gy, 0), gz0 = __shfl_sync(0xffffffffU, gz, 0);
    const int gx1 = __shfl_sync(0xffffffffU, gx, 1), gy1 = __shfl_sync(0xffffffffU, gy, 1), gz1 = __shfl_sync(0xffffffffU, gz, 1);
    const int gx2 = __shfl_sync(0xffffffffU, gx, 2), gy2 = __shfl_sync(0xffffffffU, gy, 2), gz2 = __shfl_sync(0xffffffffU, gz, 2);

    const int dx1 = aaPmeWrapGridDiff(gx1, gx0, nx), dy1 = aaPmeWrapGridDiff(gy1, gy0, ny), dz1 = aaPmeWrapGridDiff(gz1, gz0, nz);
    const int dx2 = aaPmeWrapGridDiff(gx2, gx0, nx), dy2 = aaPmeWrapGridDiff(gy2, gy0, ny), dz2 = aaPmeWrapGridDiff(gz2, gz0, nz);

    const int loX = min(0, min(dx1, dx2)), hiX = max(0, max(dx1, dx2));
    const int loY = min(0, min(dy1, dy2)), hiY = max(0, max(dy1, dy2));
    const int loZ = min(0, min(dz1, dz2)), hiZ = max(0, max(dz1, dz2));
    const int spanX = hiX - loX + 4, spanY = hiY - loY + 4, spanZ = hiZ - loZ + 4;

    if (spanX <= 6 && spanY <= 6 && spanZ <= 6 && (spanX * spanY) <= 32)
    {
        const int sy = lane / spanX;
        const int sx = lane - sy * spanX;
        const int offX0 = -loX, offX1 = dx1 - loX, offX2 = dx2 - loX;
        const int offY0 = -loY, offY1 = dy1 - loY, offY2 = dy2 - loY;
        const int offZ0 = -loZ, offZ1 = dz1 - loZ, offZ2 = dz2 - loZ;

        const float wxA0 = aaBSplineAt(sx - offX0, __shfl_sync(0xffffffffU, wx0, 0), __shfl_sync(0xffffffffU, wx1, 0), __shfl_sync(0xffffffffU, wx2, 0), __shfl_sync(0xffffffffU, wx3, 0));
        const float wxA1 = aaBSplineAt(sx - offX1, __shfl_sync(0xffffffffU, wx0, 1), __shfl_sync(0xffffffffU, wx1, 1), __shfl_sync(0xffffffffU, wx2, 1), __shfl_sync(0xffffffffU, wx3, 1));
        const float wxA2 = aaBSplineAt(sx - offX2, __shfl_sync(0xffffffffU, wx0, 2), __shfl_sync(0xffffffffU, wx1, 2), __shfl_sync(0xffffffffU, wx2, 2), __shfl_sync(0xffffffffU, wx3, 2));

        const float qxy0 = qO * wxA0 * aaBSplineAt(sy - offY0, __shfl_sync(0xffffffffU, wy0, 0), __shfl_sync(0xffffffffU, wy1, 0), __shfl_sync(0xffffffffU, wy2, 0), __shfl_sync(0xffffffffU, wy3, 0));
        const float qxy1 = qH * wxA1 * aaBSplineAt(sy - offY1, __shfl_sync(0xffffffffU, wy0, 1), __shfl_sync(0xffffffffU, wy1, 1), __shfl_sync(0xffffffffU, wy2, 1), __shfl_sync(0xffffffffU, wy3, 1));
        const float qxy2 = qH * wxA2 * aaBSplineAt(sy - offY2, __shfl_sync(0xffffffffU, wy0, 2), __shfl_sync(0xffffffffU, wy1, 2), __shfl_sync(0xffffffffU, wy2, 2), __shfl_sync(0xffffffffU, wy3, 2));

        const float z0_0 = __shfl_sync(0xffffffffU, wz0, 0), z0_1 = __shfl_sync(0xffffffffU, wz1, 0), z0_2 = __shfl_sync(0xffffffffU, wz2, 0), z0_3 = __shfl_sync(0xffffffffU, wz3, 0);
        const float z1_0 = __shfl_sync(0xffffffffU, wz0, 1), z1_1 = __shfl_sync(0xffffffffU, wz1, 1), z1_2 = __shfl_sync(0xffffffffU, wz2, 1), z1_3 = __shfl_sync(0xffffffffU, wz3, 1);
        const float z2_0 = __shfl_sync(0xffffffffU, wz0, 2), z2_1 = __shfl_sync(0xffffffffU, wz1, 2), z2_2 = __shfl_sync(0xffffffffU, wz2, 2), z2_3 = __shfl_sync(0xffffffffU, wz3, 2);

        const int nXY = spanX * spanY;
        if (lane < nXY && (qxy0 != 0.0f || qxy1 != 0.0f || qxy2 != 0.0f))
        {
            const int baseX = aaWrapGrid(gx0 + loX + nx, nx);
            const int baseY = aaWrapGrid(gy0 + loY + ny, ny);
            const int baseZ = aaWrapGrid(gz0 + loZ + nz, nz);
            const int ix    = aaWrapGrid(baseX + sx, nx);
            const int iy    = aaWrapGrid(baseY + sy, ny);
            const int row   = (ix * ny + iy) * nz;
            for (int sz = 0; sz < spanZ; ++sz)
            {
                const float wzA0 = aaBSplineAt(sz - offZ0, z0_0, z0_1, z0_2, z0_3);
                const float wzA1 = aaBSplineAt(sz - offZ1, z1_0, z1_1, z1_2, z1_3);
                const float wzA2 = aaBSplineAt(sz - offZ2, z2_0, z2_1, z2_2, z2_3);
                const float val  = fmaf(qxy0, wzA0, fmaf(qxy1, wzA1, qxy2 * wzA2));
                if (val != 0.0f) atomicAdd(&d_grid[row + aaWrapGrid(baseZ + sz, nz)], val);
            }
        }
    }
    else if (lane < 16)
    {
        const int kx = lane & 3, ky = (lane >> 2) & 3;
        const float4 p0 = __ldg(&W.wO[w]), p1 = __ldg(&W.wH1[w]), p2 = __ldg(&W.wH2[w]);
        aaPmeSpreadOneAtom16(make_float3(p0.x, p0.y, p0.z), qO, kx, ky, b, nx, ny, nz, d_grid);
        aaPmeSpreadOneAtom16(make_float3(p1.x, p1.y, p1.z), qH, kx, ky, b, nx, ny, nz, d_grid);
        aaPmeSpreadOneAtom16(make_float3(p2.x, p2.y, p2.z), qH, kx, ky, b, nx, ny, nz, d_grid);
    }
}

__global__ void aaPmeSpreadWaterCombinedKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    float qO, float qH,
    float* __restrict__ d_grid)
{
    const int warpLoc = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int w       = (blockIdx.x << 2) + warpLoc;
    if (w >= W.nWaters) return; // whole-warp exit (100% warp-uniform!)

    const AaBoxState b = *d_box;

    int gx = 0, gy = 0, gz = 0;
    float wx0 = 0.0f, wx1 = 0.0f, wx2 = 0.0f, wx3 = 0.0f;
    float wy0 = 0.0f, wy1 = 0.0f, wy2 = 0.0f, wy3 = 0.0f;
    float wz0 = 0.0f, wz1 = 0.0f, wz2 = 0.0f, wz3 = 0.0f;
    if (lane < 3)
    {
        const float4 p4 = (lane == 0) ? __ldg(&W.wO[w]) : ((lane == 1) ? __ldg(&W.wH1[w]) : __ldg(&W.wH2[w]));
        float fx, fy, fz;
        aaPmeGridCoord(p4.x, b.invBox.x, nx, gx, fx);
        aaPmeGridCoord(p4.y, b.invBox.y, ny, gy, fy);
        aaPmeGridCoord(p4.z, b.invBox.z, nz, gz, fz);
        aaOrder4BSplineVal(fx, wx0, wx1, wx2, wx3);
        aaOrder4BSplineVal(fy, wy0, wy1, wy2, wy3);
        aaOrder4BSplineVal(fz, wz0, wz1, wz2, wz3);
    }

    const int gx0 = __shfl_sync(0xffffffffU, gx, 0);
    const int gy0 = __shfl_sync(0xffffffffU, gy, 0);
    const int gz0 = __shfl_sync(0xffffffffU, gz, 0);
    const int gx1 = __shfl_sync(0xffffffffU, gx, 1);
    const int gy1 = __shfl_sync(0xffffffffU, gy, 1);
    const int gz1 = __shfl_sync(0xffffffffU, gz, 1);
    const int gx2 = __shfl_sync(0xffffffffU, gx, 2);
    const int gy2 = __shfl_sync(0xffffffffU, gy, 2);
    const int gz2 = __shfl_sync(0xffffffffU, gz, 2);

    const int dx1 = aaPmeWrapGridDiff(gx1, gx0, nx);
    const int dy1 = aaPmeWrapGridDiff(gy1, gy0, ny);
    const int dz1 = aaPmeWrapGridDiff(gz1, gz0, nz);
    const int dx2 = aaPmeWrapGridDiff(gx2, gx0, nx);
    const int dy2 = aaPmeWrapGridDiff(gy2, gy0, ny);
    const int dz2 = aaPmeWrapGridDiff(gz2, gz0, nz);

    const int loX = min(0, min(dx1, dx2)), hiX = max(0, max(dx1, dx2));
    const int loY = min(0, min(dy1, dy2)), hiY = max(0, max(dy1, dy2));
    const int loZ = min(0, min(dz1, dz2)), hiZ = max(0, max(dz1, dz2));
    const int spanX = hiX - loX + 4;
    const int spanY = hiY - loY + 4;
    const int spanZ = hiZ - loZ + 4;

    if (spanX <= 6 && spanY <= 6 && spanZ <= 6 && (spanX * spanY) <= 32)
    {
        const int sy = lane / spanX;
        const int sx = lane - sy * spanX;
        const int offX0 = -loX, offX1 = dx1 - loX, offX2 = dx2 - loX;
        const int offY0 = -loY, offY1 = dy1 - loY, offY2 = dy2 - loY;
        const int offZ0 = -loZ, offZ1 = dz1 - loZ, offZ2 = dz2 - loZ;

        // Warp-uniform register shuffles (0 B smem!): X then Y then Z
        const float wxA0 = aaBSplineAt(sx - offX0,
            __shfl_sync(0xffffffffU, wx0, 0), __shfl_sync(0xffffffffU, wx1, 0),
            __shfl_sync(0xffffffffU, wx2, 0), __shfl_sync(0xffffffffU, wx3, 0));
        const float wxA1 = aaBSplineAt(sx - offX1,
            __shfl_sync(0xffffffffU, wx0, 1), __shfl_sync(0xffffffffU, wx1, 1),
            __shfl_sync(0xffffffffU, wx2, 1), __shfl_sync(0xffffffffU, wx3, 1));
        const float wxA2 = aaBSplineAt(sx - offX2,
            __shfl_sync(0xffffffffU, wx0, 2), __shfl_sync(0xffffffffU, wx1, 2),
            __shfl_sync(0xffffffffU, wx2, 2), __shfl_sync(0xffffffffU, wx3, 2));

        const float qxy0 = qO * wxA0 * aaBSplineAt(sy - offY0,
            __shfl_sync(0xffffffffU, wy0, 0), __shfl_sync(0xffffffffU, wy1, 0),
            __shfl_sync(0xffffffffU, wy2, 0), __shfl_sync(0xffffffffU, wy3, 0));
        const float qxy1 = qH * wxA1 * aaBSplineAt(sy - offY1,
            __shfl_sync(0xffffffffU, wy0, 1), __shfl_sync(0xffffffffU, wy1, 1),
            __shfl_sync(0xffffffffU, wy2, 1), __shfl_sync(0xffffffffU, wy3, 1));
        const float qxy2 = qH * wxA2 * aaBSplineAt(sy - offY2,
            __shfl_sync(0xffffffffU, wy0, 2), __shfl_sync(0xffffffffU, wy1, 2),
            __shfl_sync(0xffffffffU, wy2, 2), __shfl_sync(0xffffffffU, wy3, 2));

        const float z0_0 = __shfl_sync(0xffffffffU, wz0, 0), z0_1 = __shfl_sync(0xffffffffU, wz1, 0);
        const float z0_2 = __shfl_sync(0xffffffffU, wz2, 0), z0_3 = __shfl_sync(0xffffffffU, wz3, 0);
        const float z1_0 = __shfl_sync(0xffffffffU, wz0, 1), z1_1 = __shfl_sync(0xffffffffU, wz1, 1);
        const float z1_2 = __shfl_sync(0xffffffffU, wz2, 1), z1_3 = __shfl_sync(0xffffffffU, wz3, 1);
        const float z2_0 = __shfl_sync(0xffffffffU, wz0, 2), z2_1 = __shfl_sync(0xffffffffU, wz1, 2);
        const float z2_2 = __shfl_sync(0xffffffffU, wz2, 2), z2_3 = __shfl_sync(0xffffffffU, wz3, 2);

        const int nXY = spanX * spanY;
        if (lane < nXY && (qxy0 != 0.0f || qxy1 != 0.0f || qxy2 != 0.0f))
        {
            const int baseX = aaWrapGrid(gx0 + loX + nx, nx);
            const int baseY = aaWrapGrid(gy0 + loY + ny, ny);
            const int baseZ = aaWrapGrid(gz0 + loZ + nz, nz);
            const int ix    = aaWrapGrid(baseX + sx, nx);
            const int iy    = aaWrapGrid(baseY + sy, ny);
            const int row   = (ix * ny + iy) * nz;

            for (int sz = 0; sz < spanZ; ++sz)
            {
                const float wzA0 = aaBSplineAt(sz - offZ0, z0_0, z0_1, z0_2, z0_3);
                const float wzA1 = aaBSplineAt(sz - offZ1, z1_0, z1_1, z1_2, z1_3);
                const float wzA2 = aaBSplineAt(sz - offZ2, z2_0, z2_1, z2_2, z2_3);
                const float val  = fmaf(qxy0, wzA0, fmaf(qxy1, wzA1, qxy2 * wzA2));
                if (val != 0.0f)
                {
                    atomicAdd(&d_grid[row + aaWrapGrid(baseZ + sz, nz)], val);
                }
            }
        }
    }
    else if (lane < 16)
    {
        const int kx = lane & 3, ky = (lane >> 2) & 3;
        const float4 p0 = __ldg(&W.wO[w]);
        const float4 p1 = __ldg(&W.wH1[w]);
        const float4 p2 = __ldg(&W.wH2[w]);
        aaPmeSpreadOneAtom16(make_float3(p0.x, p0.y, p0.z), qO, kx, ky, b, nx, ny, nz, d_grid);
        aaPmeSpreadOneAtom16(make_float3(p1.x, p1.y, p1.z), qH, kx, ky, b, nx, ny, nz, d_grid);
        aaPmeSpreadOneAtom16(make_float3(p2.x, p2.y, p2.z), qH, kx, ky, b, nx, ny, nz, d_grid);
    }
}

// Water charge spread: 48 threads per water (16 threads x 3 atoms), constexpr qO/qH (zero charge loads).
__global__ void aaPmeSpreadWaterKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    float qO, float qH,
    float* __restrict__ d_grid)
{
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int atomId = tid >> 4;
    const int kx     = tid & 3;
    const int ky     = (tid >> 2) & 3;
    const int nWAtoms = W.nWaters * 3;
    if (atomId >= nWAtoms) return;

    const int w = atomId / 3;
    const int a = atomId - w * 3;
    float4 p4;
    float q;
    if (a == 0)      { p4 = __ldg(&W.wO[w]);  q = qO; }
    else if (a == 1) { p4 = __ldg(&W.wH1[w]); q = qH; }
    else             { p4 = __ldg(&W.wH2[w]); q = qH; }

    aaPmeSpreadOneAtom16(make_float3(p4.x, p4.y, p4.z), q, kx, ky, *d_box, nx, ny, nz, d_grid);
}

__global__ void aaPmeSpreadSoluteKernel(
    AaSoluteArrays                 S,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    float* __restrict__ d_grid)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int s   = tid >> 4;
    const int kx  = tid & 3;
    const int ky  = (tid >> 2) & 3;
    if (s >= S.nSolute) return;
    const float4 xq = S.xq[s];
    if (xq.w == 0.0f) return;
    aaPmeSpreadOneAtom16(make_float3(xq.x, xq.y, xq.z), xq.w, kx, ky, *d_box, nx, ny, nz, d_grid);
}

// Reciprocal-space influence function solve + optional FP64 energy & 6-component virial.
// Reads live d_box every step so NPT C-rescale box updates propagate automatically inside graph (H5)!
template<bool CalcEV>
__global__ void aaPmeSolveKernel(
    cufftComplex* __restrict__     d_cplxGrid,
    const float* __restrict__      d_modX,
    const float* __restrict__      d_modY,
    const float* __restrict__      d_modZ,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    float fc, float ewaldBeta2,
    AaAccumulators* __restrict__   d_acc)
{
    const int nzC   = (nz >> 1) + 1;
    const int total = nx * ny * nzC;
    const int idx   = blockIdx.x * blockDim.x + threadIdx.x;

    [[maybe_unused]] double eLoc = 0.0;
    [[maybe_unused]] double vLoc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (idx < total)
    {
        if (idx == 0)
        {
            d_cplxGrid[0].x = 0.0f;
            d_cplxGrid[0].y = 0.0f;
        }
        else
        {
            const int mz = idx % nzC;
            const int t  = idx / nzC;
            const int my = t % ny;
            const int mx = t / ny;

            const int kx = (mx <= (nx >> 1)) ? mx : (mx - nx);
            const int ky = (my <= (ny >> 1)) ? my : (my - ny);
            const int kz = mz;

            const AaBoxState b = *d_box;
            const float rmx = float(kx) * b.invBox.x;
            const float rmy = float(ky) * b.invBox.y;
            const float rmz = float(kz) * b.invBox.z;
            const float m2  = rmx * rmx + rmy * rmy + rmz * rmz;

            const float pi2OverBeta2 = float(kPi * kPi) / ewaldBeta2;
            const float pref = fc / (float(kPi) * b.volume);
            const float mod  = __ldg(&d_modX[mx]) * __ldg(&d_modY[my]) * __ldg(&d_modZ[mz]);
            const float eterm = pref * mod * expf(-pi2OverBeta2 * m2) / m2;

            cufftComplex qhat = d_cplxGrid[idx];
            if constexpr (CalcEV)
            {
                const double mult = (mz == 0 || ((nz & 1) == 0 && mz == (nz >> 1))) ? 1.0 : 2.0;
                const double q2   = double(qhat.x) * double(qhat.x) + double(qhat.y) * double(qhat.y);
                // Unnormalized cuFFT Parseval identity: V_recip = 0.5 * sum_all H(m) |Q_hat(m)|^2
                const double e_m  = 0.5 * mult * double(eterm) * q2;
                eLoc = e_m;
                // Exact GROMACS reciprocal virial: Xi_ab = E_m * [-0.5 delta_ab + m_a m_b (1/m^2 + pi^2/beta^2)]
                const double fac = (1.0 / double(m2)) + double(pi2OverBeta2);
                const double dmx = double(rmx), dmy = double(rmy), dmz = double(rmz);
                vLoc[0] = e_m * (-0.5 + dmx * dmx * fac);
                vLoc[1] = e_m * (-0.5 + dmy * dmy * fac);
                vLoc[2] = e_m * (-0.5 + dmz * dmz * fac);
                vLoc[3] = e_m * (dmx * dmy * fac);
                vLoc[4] = e_m * (dmx * dmz * fac);
                vLoc[5] = e_m * (dmy * dmz * fac);
            }
            (void)eLoc; (void)vLoc;
            qhat.x *= eterm;
            qhat.y *= eterm;
            d_cplxGrid[idx] = qhat;
        }
    }

    if constexpr (CalcEV)
    {
        __shared__ double s_ev[128 * 7];
        const int t = threadIdx.x;
        s_ev[t * 7 + 0] = eLoc;
        for (int c = 0; c < 6; ++c) s_ev[t * 7 + 1 + c] = vLoc[c];
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1)
        {
            if (t < off)
            {
                for (int c = 0; c < 7; ++c) s_ev[t * 7 + c] += s_ev[(t + off) * 7 + c];
            }
            __syncthreads();
        }
        if (t == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerPmeRecip], s_ev[0]);
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialPme[c], s_ev[1 + c]);
        }
    }
}

// Scalar Order-4 B-spline value & derivative helper (0 arrays, 0 local stack frame!).
AA_D void aaOrder4BSplineValDeriv(
    float f,
    float& w0, float& w1, float& w2, float& w3,
    float& dw0, float& dw1, float& dw2, float& dw3)
{
    const float omf  = 1.0f - f;
    const float f2   = f * f;
    const float omf2 = omf * omf;
    constexpr float inv6 = 1.0f / 6.0f;
    w0  = inv6 * omf2 * omf;
    w1  = inv6 * fmaf(3.0f * f - 6.0f, f2, 4.0f);
    w2  = inv6 * fmaf(-3.0f * f + 3.0f, f2, 3.0f * f + 1.0f);
    w3  = inv6 * f2 * f;
    dw0 = -0.5f * omf2;
    dw1 =  0.5f * fmaf(3.0f, f2, -4.0f * f);
    dw2 =  0.5f * fmaf(-3.0f, f2, 2.0f * f + 1.0f);
    dw3 =  0.5f * f2;
}

// Gather slice helper: 4 threads per atom (kx = tid & 3), each loading only 16 grid points (1 ix-slice)
// Pure register-only scalar form (__noinline__ prevents inflating register pressure of aaPmeGatherWaterFused2Kernel's hot fast path!).
__device__ __noinline__ float3 aaPmeGatherOneSlice4(
    float3 pos, int kx,
    const AaBoxState& b, int nx, int ny, int nz,
    const float* __restrict__ d_grid)
{
    int gx, gy, gz;
    float fx, fy, fz;
    aaPmeGridCoord(pos.x, b.invBox.x, nx, gx, fx);
    aaPmeGridCoord(pos.y, b.invBox.y, ny, gy, fy);
    aaPmeGridCoord(pos.z, b.invBox.z, nz, gz, fz);

    float tx, dx;
    {
        float wx0, wx1, wx2, wx3, dwx0, dwx1, dwx2, dwx3;
        aaOrder4BSplineValDeriv(fx, wx0, wx1, wx2, wx3, dwx0, dwx1, dwx2, dwx3);
        tx = (kx == 0) ? wx0  : ((kx == 1) ? wx1  : ((kx == 2) ? wx2  : wx3));
        dx = (kx == 0) ? dwx0 : ((kx == 1) ? dwx1 : ((kx == 2) ? dwx2 : dwx3));
    }
    float wy0, wy1, wy2, wy3, dwy0, dwy1, dwy2, dwy3;
    float wz0, wz1, wz2, wz3, dwz0, dwz1, dwz2, dwz3;
    aaOrder4BSplineValDeriv(fy, wy0, wy1, wy2, wy3, dwy0, dwy1, dwy2, dwy3);
    aaOrder4BSplineValDeriv(fz, wz0, wz1, wz2, wz3, dwz0, dwz1, dwz2, dwz3);

    const int iz0 = gz;
    const int iz1 = aaWrapGrid(gz + 1, nz);
    const int iz2 = aaWrapGrid(gz + 2, nz);
    const int iz3 = aaWrapGrid(gz + 3, nz);

    const int ix   = aaWrapGrid(gx + kx, nx);
    float sumY_val = 0.0f;
    float sumY_dy  = 0.0f;
    float sumY_dz  = 0.0f;

    #pragma unroll
    for (int ky = 0; ky < 4; ++ky)
    {
        const float wyk  = (ky == 0) ? wy0  : ((ky == 1) ? wy1  : ((ky == 2) ? wy2  : wy3));
        const float dwyk = (ky == 0) ? dwy0 : ((ky == 1) ? dwy1 : ((ky == 2) ? dwy2 : dwy3));
        const int iy  = aaWrapGrid(gy + ky, ny);
        const int row = (ix * ny + iy) * nz;
        const float p0 = __ldg(&d_grid[row + iz0]);
        const float p1 = __ldg(&d_grid[row + iz1]);
        const float p2 = __ldg(&d_grid[row + iz2]);
        const float p3 = __ldg(&d_grid[row + iz3]);

        const float zVal = fmaf(wz0,  p0, fmaf(wz1,  p1, fmaf(wz2,  p2, wz3  * p3)));
        const float zDz  = fmaf(dwz0, p0, fmaf(dwz1, p1, fmaf(dwz2, p2, dwz3 * p3)));

        sumY_val = fmaf(wyk,  zVal, sumY_val);
        sumY_dy  = fmaf(dwyk, zVal, sumY_dy);
        sumY_dz  = fmaf(wyk,  zDz,  sumY_dz);
    }
    return make_float3(dx * sumY_val, tx * sumY_dy, tx * sumY_dz);
}

// M5 Fused Water + Solute PME Force Gather (eliminates separate aaPmeGatherSoluteKernel launch on DDAO!).
__global__ void aaPmeGatherAllKernel(
    AaWaterArrays                  W,
    AaSoluteArrays                 S,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    float qO, float qH,
    const float* __restrict__ d_grid)
{
    const int tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const int atomId  = tid >> 2;
    const int kx      = tid & 3;
    const int nWAtoms = W.nWaters * 3;
    const int nTotal  = nWAtoms + S.nSolute;
    const bool valid  = (atomId < nTotal);

    float3 g = make_float3(0.0f, 0.0f, 0.0f);
    int w = 0, a = 0, s = -1;
    float q = 0.0f;
    const AaBoxState b = *d_box;

    if (valid)
    {
        if (atomId < nWAtoms)
        {
            w = atomId / 3;
            a = atomId - w * 3;
            float4 p4;
            if (a == 0)      { p4 = __ldg(&W.wO[w]);  q = qO; }
            else if (a == 1) { p4 = __ldg(&W.wH1[w]); q = qH; }
            else             { p4 = __ldg(&W.wH2[w]); q = qH; }
            g = aaPmeGatherOneSlice4(make_float3(p4.x, p4.y, p4.z), kx, b, nx, ny, nz, d_grid);
        }
        else
        {
            s = atomId - nWAtoms;
            const float4 xq = S.xq[s];
            q = xq.w;
            if (q != 0.0f) g = aaPmeGatherOneSlice4(make_float3(xq.x, xq.y, xq.z), kx, b, nx, ny, nz, d_grid);
        }
    }

    g.x += __shfl_down_sync(0xffffffffU, g.x, 2);
    g.y += __shfl_down_sync(0xffffffffU, g.y, 2);
    g.z += __shfl_down_sync(0xffffffffU, g.z, 2);
    g.x += __shfl_down_sync(0xffffffffU, g.x, 1);
    g.y += __shfl_down_sync(0xffffffffU, g.y, 1);
    g.z += __shfl_down_sync(0xffffffffU, g.z, 1);

    if (valid && kx == 0)
    {
        const float4 f4 = make_float4(
            -q * float(nx) * b.invBox.x * g.x,
            -q * float(ny) * b.invBox.y * g.y,
            -q * float(nz) * b.invBox.z * g.z,
            0.0f);
        if (s >= 0)      S.fPme[s]   = f4;
        else if (a == 0) W.fPmeO[w]  = f4;
        else if (a == 1) W.fPmeH1[w] = f4;
        else             W.fPmeH2[w] = f4;
    }
}

// Non-atomic gather directly into separate W.fPmeO/H1/H2 buffers (4 threads/atom, 2-shuffle warp reduction!).
__global__ void aaPmeGatherWaterKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    float qO, float qH,
    const float* __restrict__ d_grid)
{
    const int tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const int atomId  = tid >> 2;
    const int kx      = tid & 3;
    const int nWAtoms = W.nWaters * 3;
    const bool valid  = (atomId < nWAtoms);

    float3 g = make_float3(0.0f, 0.0f, 0.0f);
    int w = 0, a = 0;
    float q = 0.0f;
    const AaBoxState b = *d_box;

    if (valid)
    {
        w = atomId / 3;
        a = atomId - w * 3;
        float4 p4;
        if (a == 0)      { p4 = __ldg(&W.wO[w]);  q = qO; }
        else if (a == 1) { p4 = __ldg(&W.wH1[w]); q = qH; }
        else             { p4 = __ldg(&W.wH2[w]); q = qH; }
        g = aaPmeGatherOneSlice4(make_float3(p4.x, p4.y, p4.z), kx, b, nx, ny, nz, d_grid);
    }

    // Warp-uniform 4-lane reduction (every 4 aligned lanes belong to the same atom!)
    g.x += __shfl_down_sync(0xffffffffU, g.x, 2);
    g.y += __shfl_down_sync(0xffffffffU, g.y, 2);
    g.z += __shfl_down_sync(0xffffffffU, g.z, 2);
    g.x += __shfl_down_sync(0xffffffffU, g.x, 1);
    g.y += __shfl_down_sync(0xffffffffU, g.y, 1);
    g.z += __shfl_down_sync(0xffffffffU, g.z, 1);

    if (valid && kx == 0)
    {
        const float4 f4 = make_float4(
            -q * float(nx) * b.invBox.x * g.x,
            -q * float(ny) * b.invBox.y * g.y,
            -q * float(nz) * b.invBox.z * g.z,
            0.0f);
        if (a == 0)      W.fPmeO[w]  = f4;
        else if (a == 1) W.fPmeH1[w] = f4;
        else             W.fPmeH2[w] = f4;
    }
}

__global__ void aaPmeGatherSoluteKernel(
    AaSoluteArrays                 S,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    const float* __restrict__ d_grid)
{
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int s      = tid >> 2;
    const int kx     = tid & 3;
    const bool valid = (s < S.nSolute);

    float3 g = make_float3(0.0f, 0.0f, 0.0f);
    float q  = 0.0f;
    const AaBoxState b = *d_box;

    if (valid)
    {
        const float4 xq = S.xq[s];
        q = xq.w;
        if (q != 0.0f)
        {
            g = aaPmeGatherOneSlice4(make_float3(xq.x, xq.y, xq.z), kx, b, nx, ny, nz, d_grid);
        }
    }

    g.x += __shfl_down_sync(0xffffffffU, g.x, 2);
    g.y += __shfl_down_sync(0xffffffffU, g.y, 2);
    g.z += __shfl_down_sync(0xffffffffU, g.z, 2);
    g.x += __shfl_down_sync(0xffffffffU, g.x, 1);
    g.y += __shfl_down_sync(0xffffffffU, g.y, 1);
    g.z += __shfl_down_sync(0xffffffffU, g.z, 1);

    if (valid && kx == 0)
    {
        S.fPme[s] = make_float4(
            -q * float(nx) * b.invBox.x * g.x,
            -q * float(ny) * b.invBox.y * g.y,
            -q * float(nz) * b.invBox.z * g.z,
            0.0f);
    }
}

// -----------------------------------------------------------------------------
// Pillar A (ZeroAtomic-Turbo): Exact Zero-Atomic 4x4x4 Brick PME Gather-Spread!
//   1. aaPmeBinAllAtomsKernel: bins all charged water + solute atoms into (nx/4 x ny/4 x nz/4) bricks
//      (only 21k integer counts vs 700k float atomics; fail-closed kFlagCellOverflow if slot >= brickCap!).
//   2. aaPmeGatherSpread4x4x4Kernel: 1 block of 64 threads per 4x4x4 grid brick; gathers exact 2x2x2
//      neighbor bricks, sorts each brick canonically by atomId (0-bit repeat determinism!), computes
//      aligned 4-pt B-splines once into 3 KB smem, and executes a 100% branchless, zero-bank-conflict
//      FFMA inner loop with ZERO float atomics, ZERO ATOMS, ZERO RED, and ZERO d_realGrid memset!
// -----------------------------------------------------------------------------
__global__ void aaPmeBinAllAtomsKernel(
    AaWaterArrays                  W,
    AaSoluteArrays                 S,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    int byN, int bzN,
    int brickCap,
    float qO, float qH,
    int* __restrict__              d_brickCount,
    float4* __restrict__           d_brickFxyzQ,
    uint32_t* __restrict__         d_brickG,
    uint32_t* __restrict__         d_brickAtomId,
    AaAccumulators* __restrict__   d_acc)
{
    const int tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const int nWAtoms = W.nWaters * 3;
    const int nTotal  = nWAtoms + S.nSolute;
    if (tid >= nTotal) return;

    float3 pos;
    float q;
    if (tid < nWAtoms)
    {
        const int w = tid / 3;
        const int a = tid - w * 3;
        float4 p4;
        if (a == 0)      { p4 = __ldg(&W.wO[w]);  q = qO; }
        else if (a == 1) { p4 = __ldg(&W.wH1[w]); q = qH; }
        else             { p4 = __ldg(&W.wH2[w]); q = qH; }
        pos = make_float3(p4.x, p4.y, p4.z);
    }
    else
    {
        const float4 xq = S.xq[tid - nWAtoms];
        pos = make_float3(xq.x, xq.y, xq.z);
        q   = xq.w;
    }
    if (q == 0.0f) return;

    const AaBoxState b = *d_box;
    int gx, gy, gz;
    float fx, fy, fz;
    aaPmeGridCoord(pos.x, b.invBox.x, nx, gx, fx);
    aaPmeGridCoord(pos.y, b.invBox.y, ny, gy, fy);
    aaPmeGridCoord(pos.z, b.invBox.z, nz, gz, fz);

    const int bIdx = ((gx >> 2) * byN + (gy >> 2)) * bzN + (gz >> 2);
    const int slot = atomicAdd(&d_brickCount[bIdx], 1);
    if (slot < brickCap)
    {
        const int flat      = bIdx * kPmeBrickCap + slot;
        d_brickFxyzQ[flat]  = make_float4(fx, fy, fz, q);
        d_brickG[flat]      = uint32_t(gx) | (uint32_t(gy) << 8) | (uint32_t(gz) << 16);
        d_brickAtomId[flat] = uint32_t(tid);
    }
    else if (d_acc != nullptr)
    {
        atomicOr(&d_acc->overflowFlags, kFlagCellOverflow);
    }
}

__global__ void __launch_bounds__(64, 8) aaPmeGatherSpread4x4x4Kernel(
    int                            nx, int ny, int nz,
    int                            bxN, int byN, int bzN,
    int                            brickCap,
    const int* __restrict__        d_brickCount,
    const float4* __restrict__     d_brickFxyzQ,
    const uint32_t* __restrict__   d_brickG,
    const uint32_t* __restrict__   d_brickAtomId,
    float* __restrict__            d_realGrid)
{
    __shared__ float    s_wx[4][64];
    __shared__ float    s_wy[4][64];
    __shared__ float    s_wz[4][64];
    __shared__ int      s_srcIdx[8];
    __shared__ int      s_srcCnt[8];
    __shared__ int      s_srcOff[9];
    __shared__ uint32_t s_keys[8][kPmeBrickCap]; // 1,536 B smem -> 0 B stack frame / 0 B spills!

    const int tid  = threadIdx.x;
    const int lz   = tid & 3;
    const int ly   = (tid >> 2) & 3;
    const int lx   = (tid >> 4) & 3;

    const int bIdx = blockIdx.x;
    const int bz   = bIdx % bzN;
    const int tmp  = bIdx / bzN;
    const int by   = tmp % byN;
    const int bx   = tmp / byN;
    const int baseX = bx << 2;
    const int baseY = by << 2;
    const int baseZ = bz << 2;

    if (tid < 8)
    {
        const int dbx = (tid >> 2) & 1;
        const int dby = (tid >> 1) & 1;
        const int dbz = tid & 1;
        int sbx = bx - dbx; if (sbx < 0) sbx += bxN;
        int sby = by - dby; if (sby < 0) sby += byN;
        int sbz = bz - dbz; if (sbz < 0) sbz += bzN;
        const int sIdx = (sbx * byN + sby) * bzN + sbz;
        s_srcIdx[tid]  = sIdx;
        int c = d_brickCount[sIdx];
        if (c > brickCap) c = brickCap;

        // Canonical sort by atomId + exact g%4!=0 active filter in smem (0 B spills, 0-bit repeat!)
        int act = 0;
        uint32_t* keys = s_keys[tid];
        for (int loc = 0; loc < c; ++loc)
        {
            const int flat    = sIdx * kPmeBrickCap + loc;
            const uint32_t gp = d_brickG[flat];
            if ((dbx && ((gp & 3U) == 0U)) || (dby && (((gp >> 8) & 3U) == 0U)) || (dbz && (((gp >> 16) & 3U) == 0U)))
            {
                continue; // Atom's [g..g+3] stencil cannot reach this brick along a -1 axis!
            }
            const uint32_t key = (d_brickAtomId[flat] << 6) | uint32_t(loc);
            int p = act;
            while (p > 0 && keys[p - 1] > key)
            {
                keys[p] = keys[p - 1];
                --p;
            }
            keys[p] = key;
            ++act;
        }
        s_srcCnt[tid] = act;
    }
    __syncthreads();

    if (tid == 0)
    {
        int acc = 0;
        for (int nb = 0; nb < 8; ++nb)
        {
            s_srcOff[nb] = acc;
            acc += s_srcCnt[nb];
        }
        s_srcOff[8] = acc;
    }
    __syncthreads();

    const int totAtoms = s_srcOff[8];
    float qSum = 0.0f;

    for (int chunkBase = 0; chunkBase < totAtoms; chunkBase += 64)
    {
        const int nChunk = ((totAtoms - chunkBase) < 64) ? (totAtoms - chunkBase) : 64;
        if (tid < nChunk)
        {
            const int idx = chunkBase + tid;
            int nb = 0;
            if (idx >= s_srcOff[4]) nb = 4;
            if (idx >= s_srcOff[nb + 2]) nb += 2;
            if (idx >= s_srcOff[nb + 1]) nb += 1;
            const int loc  = int(s_keys[nb][idx - s_srcOff[nb]] & 63U);
            const int flat = s_srcIdx[nb] * kPmeBrickCap + loc;
            const uint32_t gp = d_brickG[flat];
            const int gx = int(gp & 255U);
            const int gy = int((gp >> 8) & 255U);
            const int gz = int((gp >> 16) & 255U);
            int ox = gx - baseX; if (ox > 3) ox -= nx; if (ox < -4) ox += nx;
            int oy = gy - baseY; if (oy > 3) oy -= ny; if (oy < -4) oy += ny;
            int oz = gz - baseZ; if (oz > 3) oz -= nz; if (oz < -4) oz += nz;

            const float4 fq = d_brickFxyzQ[flat];
            float wx0, wx1, wx2, wx3, wy0, wy1, wy2, wy3, wz0, wz1, wz2, wz3;
            aaOrder4BSplineVal(fq.x, wx0, wx1, wx2, wx3);
            aaOrder4BSplineVal(fq.y, wy0, wy1, wy2, wy3);
            aaOrder4BSplineVal(fq.z, wz0, wz1, wz2, wz3);

            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                s_wx[k][tid] = fq.w * aaBSplineAt(k - ox, wx0, wx1, wx2, wx3);
                s_wy[k][tid] = aaBSplineAt(k - oy, wy0, wy1, wy2, wy3);
                s_wz[k][tid] = aaBSplineAt(k - oz, wz0, wz1, wz2, wz3);
            }
        }
        __syncthreads();

        #pragma unroll 4
        for (int m = 0; m < nChunk; ++m)
        {
            qSum = fmaf(s_wx[lx][m] * s_wy[ly][m], s_wz[lz][m], qSum);
        }
        if (chunkBase + 64 < totAtoms) __syncthreads();
    }

    d_realGrid[((baseX + lx) * ny + (baseY + ly)) * nz + (baseZ + lz)] = qSum;
}

inline void launchPmeSpreadBrickZeroAtomic(
    AaPmePlan&        plan,
    AaWaterArrays     W,
    AaSoluteArrays    S,
    const AaBoxState* d_box,
    AaPhysicsParams   p,
    AaAccumulators*   d_acc,
    cudaStream_t      stream)
{
    if (plan.nBricks <= 0 || plan.d_brickCount == nullptr)
    {
        cudaMemsetAsync(plan.d_realGrid, 0, plan.realCount * sizeof(float), stream);
        const int wBlocks = (W.nWaters + 3) / 4;
        const int sBlocks = (S.nSolute > 0) ? ((S.nSolute * 16 + 127) / 128) : 0;
        if (wBlocks + sBlocks > 0)
        {
            if (S.nSolute > 0)
                aaPmeSpreadAllCombinedKernel<<<wBlocks + sBlocks, 128, 0, stream>>>(
                    W, S, wBlocks, d_box, plan.nx, plan.ny, plan.nz, p.qO, p.qH, plan.d_realGrid);
            else
                aaPmeSpreadWaterCombinedKernel<<<wBlocks, 128, 0, stream>>>(
                    W, d_box, plan.nx, plan.ny, plan.nz, p.qO, p.qH, plan.d_realGrid);
        }
        return;
    }
    cudaMemsetAsync(plan.d_brickCount, 0, size_t(plan.nBricks) * sizeof(int), stream);
    const int nTotal = W.nWaters * 3 + S.nSolute;
    if (nTotal > 0)
    {
        const int bBlocks = (nTotal + 127) / 128;
        aaPmeBinAllAtomsKernel<<<bBlocks, 128, 0, stream>>>(
            W, S, d_box, plan.nx, plan.ny, plan.nz, plan.byN, plan.bzN, plan.brickCap,
            p.qO, p.qH, plan.d_brickCount, plan.d_brickFxyzQ, plan.d_brickG, plan.d_brickAtomId, d_acc);
    }
    aaPmeGatherSpread4x4x4Kernel<<<plan.nBricks, 64, 0, stream>>>(
        plan.nx, plan.ny, plan.nz, plan.bxN, plan.byN, plan.bzN, plan.brickCap,
        plan.d_brickCount, plan.d_brickFxyzQ, plan.d_brickG, plan.d_brickAtomId, plan.d_realGrid);
}

// M5u Pillar 3: Lean 4-thread/atom fused water+solute Order-4 B-spline PME charge spread!
// Eliminates the 1,384-insn per-water bounding-box loop (52 branches, 45 shuffles) in favor of
// ~180 SASS insns, 0 B smem, 0 shuffles, 0 branches, 4x less B-spline ALU than 16-thr/atom!
__global__ void aaPmeSpreadAll4Kernel(
    AaWaterArrays                  W,
    AaSoluteArrays                 S,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    float qO, float qH,
    float* __restrict__ d_grid)
{
    const int tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const int atomId  = tid >> 2;
    const int kx      = tid & 3;
    const int nWAtoms = W.nWaters * 3;
    const int nTotal  = nWAtoms + S.nSolute;
    if (atomId >= nTotal) return;

    float3 pos;
    float  q;
    if (atomId < nWAtoms)
    {
        const int w = atomId / 3;
        const int a = atomId - w * 3;
        float4 p4;
        if (a == 0)      { p4 = __ldg(&W.wO[w]);  q = qO; }
        else if (a == 1) { p4 = __ldg(&W.wH1[w]); q = qH; }
        else             { p4 = __ldg(&W.wH2[w]); q = qH; }
        pos = make_float3(p4.x, p4.y, p4.z);
    }
    else
    {
        const float4 xq = S.xq[atomId - nWAtoms];
        pos = make_float3(xq.x, xq.y, xq.z);
        q   = xq.w;
        if (q == 0.0f) return;
    }

    const AaBoxState b = *d_box;
    int gx, gy, gz;
    float fx, fy, fz;
    aaPmeGridCoord(pos.x, b.invBox.x, nx, gx, fx);
    aaPmeGridCoord(pos.y, b.invBox.y, ny, gy, fy);
    aaPmeGridCoord(pos.z, b.invBox.z, nz, gz, fz);

    float wx0, wx1, wx2, wx3;
    float wy[4], wz[4];
    aaOrder4BSplineVal(fx, wx0, wx1, wx2, wx3);
    aaOrder4BSplineVal(fy, wy[0], wy[1], wy[2], wy[3]);
    aaOrder4BSplineVal(fz, wz[0], wz[1], wz[2], wz[3]);

    const float wx = (kx == 0) ? wx0 : ((kx == 1) ? wx1 : ((kx == 2) ? wx2 : wx3));
    const float qx = q * wx;
    const int   ix = aaWrapGrid(gx + kx, nx);

    const int iz0 = aaWrapGrid(gz + 0, nz);
    const int iz1 = aaWrapGrid(gz + 1, nz);
    const int iz2 = aaWrapGrid(gz + 2, nz);
    const int iz3 = aaWrapGrid(gz + 3, nz);

    #pragma unroll
    for (int ky = 0; ky < 4; ++ky)
    {
        const int   iy   = aaWrapGrid(gy + ky, ny);
        const float qxy  = qx * wy[ky];
        const int   base = (ix * ny + iy) * nz;
        atomicAdd(&d_grid[base + iz0], qxy * wz[0]);
        atomicAdd(&d_grid[base + iz1], qxy * wz[1]);
        atomicAdd(&d_grid[base + iz2], qxy * wz[2]);
        atomicAdd(&d_grid[base + iz3], qxy * wz[3]);
    }
}

__global__ void aaPmeSpreadAll16Kernel(
    AaWaterArrays                  W,
    AaSoluteArrays                 S,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    float qO, float qH,
    float* __restrict__ d_grid)
{
    const int tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const int atomId  = tid >> 4;
    const int kx      = tid & 3;
    const int ky      = (tid >> 2) & 3;
    const int nWAtoms = W.nWaters * 3;
    const int nTotal  = nWAtoms + S.nSolute;
    if (atomId >= nTotal) return;

    float3 pos;
    float  q;
    if (atomId < nWAtoms)
    {
        const int w = atomId / 3;
        const int a = atomId - w * 3;
        float4 p4;
        if (a == 0)      { p4 = __ldg(&W.wO[w]);  q = qO; }
        else if (a == 1) { p4 = __ldg(&W.wH1[w]); q = qH; }
        else             { p4 = __ldg(&W.wH2[w]); q = qH; }
        pos = make_float3(p4.x, p4.y, p4.z);
    }
    else
    {
        const float4 xq = S.xq[atomId - nWAtoms];
        pos = make_float3(xq.x, xq.y, xq.z);
        q   = xq.w;
        if (q == 0.0f) return;
    }
    aaPmeSpreadOneAtom16(pos, q, kx, ky, *d_box, nx, ny, nz, d_grid);
}

// Register-only single-index Order-4 B-spline value + derivative (0 arrays, 0 spills, exact match to aaOrder4BSpline!).
AA_D void aaOrder4BSplineSingle(float f, int k, float& wOut, float& dwOut)
{
    constexpr float inv6 = 1.0f / 6.0f;
    if (k == 0)
    {
        const float omf  = 1.0f - f;
        const float omf2 = omf * omf;
        wOut  = inv6 * omf2 * omf;
        dwOut = -0.5f * omf2;
    }
    else if (k == 1)
    {
        const float f2 = f * f;
        wOut  = inv6 * fmaf(3.0f * f - 6.0f, f2, 4.0f);
        dwOut = 0.5f * fmaf(3.0f, f2, -4.0f * f);
    }
    else if (k == 2)
    {
        const float f2 = f * f;
        wOut  = inv6 * fmaf(-3.0f * f + 3.0f, f2, 3.0f * f + 1.0f);
        dwOut = 0.5f * fmaf(-3.0f, f2, 2.0f * f + 1.0f);
    }
    else if (k == 3)
    {
        const float f2 = f * f;
        wOut  = inv6 * f2 * f;
        dwOut = 0.5f * f2;
    }
    else
    {
        wOut  = 0.0f;
        dwOut = 0.0f;
    }
}

AA_D void aaBSplinePairAt(
    int idx,
    float w0, float w1, float w2, float w3,
    float dw0, float dw1, float dw2, float dw3,
    float& wOut, float& dwOut)
{
    if (idx == 0)      { wOut = w0; dwOut = dw0; }
    else if (idx == 1) { wOut = w1; dwOut = dw1; }
    else if (idx == 2) { wOut = w2; dwOut = dw2; }
    else if (idx == 3) { wOut = w3; dwOut = dw3; }
    else               { wOut = 0.0f; dwOut = 0.0f; }
}

// Spread helper: 4 threads per atom (kx = 0..3), issuing 16 coalesced z-atomics (0 B stack frame!).
AA_D void aaPmeSpreadOneAtom4(
    float3 pos, float q, int kx,
    const AaBoxState& b, int nx, int ny, int nz,
    float* __restrict__ d_grid)
{
    int gx, gy, gz;
    float fx, fy, fz;
    aaPmeGridCoord(pos.x, b.invBox.x, nx, gx, fx);
    aaPmeGridCoord(pos.y, b.invBox.y, ny, gy, fy);
    aaPmeGridCoord(pos.z, b.invBox.z, nz, gz, fz);

    float wx0, wx1, wx2, wx3;
    float wy0, wy1, wy2, wy3;
    float wz0, wz1, wz2, wz3;
    aaOrder4BSplineVal(fx, wx0, wx1, wx2, wx3);
    aaOrder4BSplineVal(fy, wy0, wy1, wy2, wy3);
    aaOrder4BSplineVal(fz, wz0, wz1, wz2, wz3);

    const float wxk = (kx == 0) ? wx0 : ((kx == 1) ? wx1 : ((kx == 2) ? wx2 : wx3));
    const float qx  = q * wxk;
    const int   ix  = aaWrapGrid(gx + kx, nx);
    const int   iz0 = gz;
    const int   iz1 = aaWrapGrid(gz + 1, nz);
    const int   iz2 = aaWrapGrid(gz + 2, nz);
    const int   iz3 = aaWrapGrid(gz + 3, nz);

    #pragma unroll
    for (int ky = 0; ky < 4; ++ky)
    {
        const float wyk = (ky == 0) ? wy0 : ((ky == 1) ? wy1 : ((ky == 2) ? wy2 : wy3));
        const float qxy = qx * wyk;
        const int   iy  = aaWrapGrid(gy + ky, ny);
        const int   row = (ix * ny + iy) * nz;
        atomicAdd(&d_grid[row + iz0], qxy * wz0);
        atomicAdd(&d_grid[row + iz1], qxy * wz1);
        atomicAdd(&d_grid[row + iz2], qxy * wz2);
        atomicAdd(&d_grid[row + iz3], qxy * wz3);
    }
}

// M5v Pillar 1: Lean 6-thread/water Fused Per-Water Order-4 B-spline PME Charge Spread!
//   - 192 threads/block = 32 waters/block x 6 threads/water (dx = 0..5); tail blocks run 48 solute atoms/block (4 thr/atom).
//   - ZERO __shfl_sync, ZERO smem, ZERO spanX*spanY>32 fallback (handles ALL 6x6x6 union bboxes -> 1.97x fewer atomics!).
//   - 64-way bijective strided water index separates adjacent threads by ~1.5-3 nm -> eliminates inter-water L2 bank collisions!
//   - Mandatory split-water PBC healing (H1/H2 healed relative to O before indexing; VERA 1737 §2 / NEON 1959 §2.3).
//   - Live d_box dynamic span guard (evaluates spanX/Y/Z <= 6 on live box every step under NPT, LYRA 2006 §1!).
//   - HealSplit=false & CountPaths=true are test-only hooks for LYRA 2006 §1 fused-path proof & heal-disabled N-control.
template<bool HealSplit = true, bool CountPaths = false>
__global__ void __launch_bounds__(192, 5) aaPmeSpreadWaterFused6Kernel(
    AaWaterArrays                  W,
    AaSoluteArrays                 S,
    int                            nWaterBlocks,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    float qO, float qH,
    float* __restrict__ d_grid,
    int* __restrict__   d_pathCounts = nullptr)
{
    if (blockIdx.x >= nWaterBlocks)
    {
        const int sTid = (blockIdx.x - nWaterBlocks) * 192 + threadIdx.x;
        const int s    = sTid >> 2;
        if (s >= S.nSolute) return;
        const float4 xq = S.xq[s];
        if (xq.w == 0.0f) return;
        aaPmeSpreadOneAtom4(make_float3(xq.x, xq.y, xq.z), xq.w, sTid & 3, *d_box, nx, ny, nz, d_grid);
        return;
    }

    const int tid  = threadIdx.x;               // 0..191
    const int wLoc = (tid * 171) >> 10;         // exact tid / 6 for tid in [0, 191]
    const int dx   = tid - wLoc * 6;            // 0..5
    const int slot = (blockIdx.x << 5) + wLoc;  // 32 waters/block
    const int nW   = W.nWaters;
    if (slot >= nW) return;

    // 64-way bijective strided water index (exact bijection on [0, nW-1], breaks L2 atomic contention on Z-sorted waters!)
    int w = slot;
    if (nW >= 64)
    {
        const int nFull = nW & ~63;
        if (slot < nFull)
        {
            const int rows = nFull >> 6;
            w = (slot & 63) * rows + (slot >> 6);
        }
    }

    const AaBoxState b = *d_box;
    const float4 p0 = __ldg(&W.wO[w]);
    const float4 p1 = __ldg(&W.wH1[w]);
    const float4 p2 = __ldg(&W.wH2[w]);

    // Mandatory split-water heal: map H1, H2 to O's periodic image before grid indexing (zero precision loss on whole waters!)
    const float3 o = make_float3(p0.x, p0.y, p0.z);
    float3 h1 = make_float3(p1.x, p1.y, p1.z);
    float3 h2 = make_float3(p2.x, p2.y, p2.z);
    if constexpr (HealSplit)
    {
        h1.x -= rintf((h1.x - o.x) * b.invBox.x) * b.box.x;
        h1.y -= rintf((h1.y - o.y) * b.invBox.y) * b.box.y;
        h1.z -= rintf((h1.z - o.z) * b.invBox.z) * b.box.z;
        h2.x -= rintf((h2.x - o.x) * b.invBox.x) * b.box.x;
        h2.y -= rintf((h2.y - o.y) * b.invBox.y) * b.box.y;
        h2.z -= rintf((h2.z - o.z) * b.invBox.z) * b.box.z;
    }

    int gx0, gy0, gz0, gx1, gy1, gz1, gx2, gy2, gz2;
    float fx0, fy0, fz0, fx1, fy1, fz1, fx2, fy2, fz2;
    aaPmeGridCoord(o.x,  b.invBox.x, nx, gx0, fx0);
    aaPmeGridCoord(o.y,  b.invBox.y, ny, gy0, fy0);
    aaPmeGridCoord(o.z,  b.invBox.z, nz, gz0, fz0);
    aaPmeGridCoord(h1.x, b.invBox.x, nx, gx1, fx1);
    aaPmeGridCoord(h1.y, b.invBox.y, ny, gy1, fy1);
    aaPmeGridCoord(h1.z, b.invBox.z, nz, gz1, fz1);
    aaPmeGridCoord(h2.x, b.invBox.x, nx, gx2, fx2);
    aaPmeGridCoord(h2.y, b.invBox.y, ny, gy2, fy2);
    aaPmeGridCoord(h2.z, b.invBox.z, nz, gz2, fz2);

    const int dx1 = HealSplit ? aaPmeWrapGridDiff(gx1, gx0, nx) : (gx1 - gx0);
    const int dy1 = HealSplit ? aaPmeWrapGridDiff(gy1, gy0, ny) : (gy1 - gy0);
    const int dz1 = HealSplit ? aaPmeWrapGridDiff(gz1, gz0, nz) : (gz1 - gz0);
    const int dx2 = HealSplit ? aaPmeWrapGridDiff(gx2, gx0, nx) : (gx2 - gx0);
    const int dy2 = HealSplit ? aaPmeWrapGridDiff(gy2, gy0, ny) : (gy2 - gy0);
    const int dz2 = HealSplit ? aaPmeWrapGridDiff(gz2, gz0, nz) : (gz2 - gz0);

    const int loX = HealSplit ? min(0, min(dx1, dx2)) : max(-1, min(0, min(dx1, dx2)));
    const int hiX = HealSplit ? max(0, max(dx1, dx2)) : min( 1, max(0, max(dx1, dx2)));
    const int loY = HealSplit ? min(0, min(dy1, dy2)) : max(-1, min(0, min(dy1, dy2)));
    const int hiY = HealSplit ? max(0, max(dy1, dy2)) : min( 1, max(0, max(dy1, dy2)));
    const int loZ = HealSplit ? min(0, min(dz1, dz2)) : max(-1, min(0, min(dz1, dz2)));
    const int hiZ = HealSplit ? max(0, max(dz1, dz2)) : min( 1, max(0, max(dz1, dz2)));
    const int spanX = hiX - loX + 4, spanY = hiY - loY + 4, spanZ = hiZ - loZ + 4;

    if (!HealSplit || (spanX <= 6 && spanY <= 6 && spanZ <= 6))
    {
        if constexpr (CountPaths)
        {
            if (dx == 0 && d_pathCounts != nullptr) atomicAdd(&d_pathCounts[0], 1);
        }
        if (dx >= spanX) return;
        const int offX0 = -loX, offX1 = dx1 - loX, offX2 = dx2 - loX;
        const int offY0 = -loY, offY1 = dy1 - loY, offY2 = dy2 - loY;
        const int offZ0 = -loZ, offZ1 = dz1 - loZ, offZ2 = dz2 - loZ;

        float wxA0, wxA1, wxA2, dummyDw;
        aaOrder4BSplineSingle(fx0, dx - offX0, wxA0, dummyDw);
        aaOrder4BSplineSingle(fx1, dx - offX1, wxA1, dummyDw);
        aaOrder4BSplineSingle(fx2, dx - offX2, wxA2, dummyDw);
        const float qx0 = qO * wxA0;
        const float qx1 = qH * wxA1;
        const float qx2 = qH * wxA2;
        if (qx0 == 0.0f && qx1 == 0.0f && qx2 == 0.0f) return;

        float wy0_0, wy0_1, wy0_2, wy0_3, wy1_0, wy1_1, wy1_2, wy1_3, wy2_0, wy2_1, wy2_2, wy2_3;
        float wz0_0, wz0_1, wz0_2, wz0_3, wz1_0, wz1_1, wz1_2, wz1_3, wz2_0, wz2_1, wz2_2, wz2_3;
        aaOrder4BSplineVal(fy0, wy0_0, wy0_1, wy0_2, wy0_3);
        aaOrder4BSplineVal(fy1, wy1_0, wy1_1, wy1_2, wy1_3);
        aaOrder4BSplineVal(fy2, wy2_0, wy2_1, wy2_2, wy2_3);
        aaOrder4BSplineVal(fz0, wz0_0, wz0_1, wz0_2, wz0_3);
        aaOrder4BSplineVal(fz1, wz1_0, wz1_1, wz1_2, wz1_3);
        aaOrder4BSplineVal(fz2, wz2_0, wz2_1, wz2_2, wz2_3);

        const int baseX = aaWrapGrid(gx0 + loX + nx, nx);
        const int baseY = aaWrapGrid(gy0 + loY + ny, ny);
        const int baseZ = aaWrapGrid(gz0 + loZ + nz, nz);
        const int ix    = aaWrapGrid(baseX + dx, nx);

        for (int sy = 0; sy < spanY; ++sy)
        {
            const float qxy0 = qx0 * aaBSplineAt(sy - offY0, wy0_0, wy0_1, wy0_2, wy0_3);
            const float qxy1 = qx1 * aaBSplineAt(sy - offY1, wy1_0, wy1_1, wy1_2, wy1_3);
            const float qxy2 = qx2 * aaBSplineAt(sy - offY2, wy2_0, wy2_1, wy2_2, wy2_3);
            if (qxy0 == 0.0f && qxy1 == 0.0f && qxy2 == 0.0f) continue;
            const int iy  = aaWrapGrid(baseY + sy, ny);
            const int row = (ix * ny + iy) * nz;
            for (int sz = 0; sz < spanZ; ++sz)
            {
                const float val = fmaf(qxy0, aaBSplineAt(sz - offZ0, wz0_0, wz0_1, wz0_2, wz0_3),
                                  fmaf(qxy1, aaBSplineAt(sz - offZ1, wz1_0, wz1_1, wz1_2, wz1_3),
                                       qxy2 * aaBSplineAt(sz - offZ2, wz2_0, wz2_1, wz2_2, wz2_3)));
                if (val != 0.0f) atomicAdd(&d_grid[row + aaWrapGrid(baseZ + sz, nz)], val);
            }
        }
    }
    else
    {
        if constexpr (CountPaths)
        {
            if (dx == 0 && d_pathCounts != nullptr) atomicAdd(&d_pathCounts[1], 1);
        }
        if (dx < 4)
        {
            // Exact fallback for tiny boxes where grid spacing h < dOH (e.g. 3.6 nm device-test box -> span > 6)
            aaPmeSpreadOneAtom4(o,  qO, dx, b, nx, ny, nz, d_grid);
            aaPmeSpreadOneAtom4(h1, qH, dx, b, nx, ny, nz, d_grid);
            aaPmeSpreadOneAtom4(h2, qH, dx, b, nx, ny, nz, d_grid);
        }
    }
}

// M5v Pillar 1: Lean 2-thread/water Fused Per-Water Order-4 B-spline PME Force Gather!
//   - Reads each union bbox grid cell (~97.7 cells/water) EXACTLY ONCE instead of 192 per-atom loads (1.97x fewer L1/L2 loads!).
//   - 128 threads/block = 64 waters/block x 2 threads/water (110 blocks = 1.67 blk/SM -> 1 wave!); __launch_bounds__(128, 4) -> 0 B stack, 0 spills!
//   - Mandatory split-water PBC healing (VERA 1737 §2 / NEON 1959 §2.3) + 1 warp-uniform shuffle outside if (valid).
template<bool HealSplit = true, bool CountPaths = false>
__global__ void __launch_bounds__(128, 4) aaPmeGatherWaterFused2Kernel(
    AaWaterArrays                  W,
    AaSoluteArrays                 S,
    int                            nWaterBlocks,
    const AaBoxState* __restrict__ d_box,
    int nx, int ny, int nz,
    float qO, float qH,
    const float* __restrict__ d_grid,
    int* __restrict__         d_pathCounts = nullptr)
{
    const AaBoxState b = *d_box;

    // Solute tail blocks (block-uniform!)
    if (blockIdx.x >= nWaterBlocks)
    {
        const int sTid  = (blockIdx.x - nWaterBlocks) * 128 + threadIdx.x;
        const int s     = sTid >> 2;
        const int kx    = sTid & 3;
        const bool valid = (s < S.nSolute);
        float3 g = make_float3(0.0f, 0.0f, 0.0f);
        float q  = 0.0f;
        if (valid)
        {
            const float4 xq = S.xq[s];
            q = xq.w;
            if (q != 0.0f) g = aaPmeGatherOneSlice4(make_float3(xq.x, xq.y, xq.z), kx, b, nx, ny, nz, d_grid);
        }
        g.x += __shfl_down_sync(0xffffffffU, g.x, 2);
        g.y += __shfl_down_sync(0xffffffffU, g.y, 2);
        g.z += __shfl_down_sync(0xffffffffU, g.z, 2);
        g.x += __shfl_down_sync(0xffffffffU, g.x, 1);
        g.y += __shfl_down_sync(0xffffffffU, g.y, 1);
        g.z += __shfl_down_sync(0xffffffffU, g.z, 1);
        if (valid && kx == 0)
        {
            S.fPme[s] = make_float4(
                -q * float(nx) * b.invBox.x * g.x,
                -q * float(ny) * b.invBox.y * g.y,
                -q * float(nz) * b.invBox.z * g.z,
                0.0f);
        }
        return;
    }

    const int w     = (blockIdx.x << 6) + (threadIdx.x >> 1);
    const int half  = threadIdx.x & 1;
    const bool valid = (w < W.nWaters);

    float3 gO  = make_float3(0.0f, 0.0f, 0.0f);
    float3 gH1 = make_float3(0.0f, 0.0f, 0.0f);
    float3 gH2 = make_float3(0.0f, 0.0f, 0.0f);

    if (valid)
    {
        const float4 p0 = __ldg(&W.wO[w]);
        const float4 p1 = __ldg(&W.wH1[w]);
        const float4 p2 = __ldg(&W.wH2[w]);

        // Mandatory split-water heal before grid indexing (VERA 1737 §2 / NEON 1959 §2.3)
        const float3 o = make_float3(p0.x, p0.y, p0.z);
        float3 h1 = make_float3(p1.x, p1.y, p1.z);
        float3 h2 = make_float3(p2.x, p2.y, p2.z);
        if constexpr (HealSplit)
        {
            h1.x -= rintf((h1.x - o.x) * b.invBox.x) * b.box.x;
            h1.y -= rintf((h1.y - o.y) * b.invBox.y) * b.box.y;
            h1.z -= rintf((h1.z - o.z) * b.invBox.z) * b.box.z;
            h2.x -= rintf((h2.x - o.x) * b.invBox.x) * b.box.x;
            h2.y -= rintf((h2.y - o.y) * b.invBox.y) * b.box.y;
            h2.z -= rintf((h2.z - o.z) * b.invBox.z) * b.box.z;
        }

        int gx0, gy0, gz0, gx1, gy1, gz1, gx2, gy2, gz2;
        float fx0, fy0, fz0, fx1, fy1, fz1, fx2, fy2, fz2;
        aaPmeGridCoord(o.x,  b.invBox.x, nx, gx0, fx0);
        aaPmeGridCoord(o.y,  b.invBox.y, ny, gy0, fy0);
        aaPmeGridCoord(o.z,  b.invBox.z, nz, gz0, fz0);
        aaPmeGridCoord(h1.x, b.invBox.x, nx, gx1, fx1);
        aaPmeGridCoord(h1.y, b.invBox.y, ny, gy1, fy1);
        aaPmeGridCoord(h1.z, b.invBox.z, nz, gz1, fz1);
        aaPmeGridCoord(h2.x, b.invBox.x, nx, gx2, fx2);
        aaPmeGridCoord(h2.y, b.invBox.y, ny, gy2, fy2);
        aaPmeGridCoord(h2.z, b.invBox.z, nz, gz2, fz2);

        const int dx1 = HealSplit ? aaPmeWrapGridDiff(gx1, gx0, nx) : (gx1 - gx0);
        const int dy1 = HealSplit ? aaPmeWrapGridDiff(gy1, gy0, ny) : (gy1 - gy0);
        const int dz1 = HealSplit ? aaPmeWrapGridDiff(gz1, gz0, nz) : (gz1 - gz0);
        const int dx2 = HealSplit ? aaPmeWrapGridDiff(gx2, gx0, nx) : (gx2 - gx0);
        const int dy2 = HealSplit ? aaPmeWrapGridDiff(gy2, gy0, ny) : (gy2 - gy0);
        const int dz2 = HealSplit ? aaPmeWrapGridDiff(gz2, gz0, nz) : (gz2 - gz0);

        const int loX = HealSplit ? min(0, min(dx1, dx2)) : max(-1, min(0, min(dx1, dx2)));
        const int hiX = HealSplit ? max(0, max(dx1, dx2)) : min( 1, max(0, max(dx1, dx2)));
        const int loY = HealSplit ? min(0, min(dy1, dy2)) : max(-1, min(0, min(dy1, dy2)));
        const int hiY = HealSplit ? max(0, max(dy1, dy2)) : min( 1, max(0, max(dy1, dy2)));
        const int loZ = HealSplit ? min(0, min(dz1, dz2)) : max(-1, min(0, min(dz1, dz2)));
        const int hiZ = HealSplit ? max(0, max(dz1, dz2)) : min( 1, max(0, max(dz1, dz2)));
        const int spanX = hiX - loX + 4, spanY = hiY - loY + 4, spanZ = hiZ - loZ + 4;

        if (!HealSplit || (spanX <= 6 && spanY <= 6 && spanZ <= 6))
        {
            if constexpr (CountPaths)
            {
                if (half == 0 && d_pathCounts != nullptr) atomicAdd(&d_pathCounts[0], 1);
            }
            const int offX0 = -loX, offX1 = dx1 - loX, offX2 = dx2 - loX;
            const int offY0 = -loY, offY1 = dy1 - loY, offY2 = dy2 - loY;
            const int offZ0 = -loZ, offZ1 = dz1 - loZ, offZ2 = dz2 - loZ;

            const int baseX = aaWrapGrid(gx0 + loX + nx, nx);
            const int baseY = aaWrapGrid(gy0 + loY + ny, ny);
            const int baseZ = aaWrapGrid(gz0 + loZ + nz, nz);

            for (int sx = half; sx < spanX; sx += 2)
            {
                const int ix = aaWrapGrid(baseX + sx, nx);
                const bool actX0 = (unsigned(sx - offX0) < 4U);
                const bool actX1 = (unsigned(sx - offX1) < 4U);
                const bool actX2 = (unsigned(sx - offX2) < 4U);
                float wx0, dwx0, wx1, dwx1, wx2, dwx2;
                aaOrder4BSplineSingle(fx0, sx - offX0, wx0, dwx0);
                aaOrder4BSplineSingle(fx1, sx - offX1, wx1, dwx1);
                aaOrder4BSplineSingle(fx2, sx - offX2, wx2, dwx2);

                float sy0_v = 0.0f, sy0_dy = 0.0f, sy0_dz = 0.0f;
                float sy1_v = 0.0f, sy1_dy = 0.0f, sy1_dz = 0.0f;
                float sy2_v = 0.0f, sy2_dy = 0.0f, sy2_dz = 0.0f;

                for (int sy = 0; sy < spanY; ++sy)
                {
                    const bool act0 = actX0 && (unsigned(sy - offY0) < 4U);
                    const bool act1 = actX1 && (unsigned(sy - offY1) < 4U);
                    const bool act2 = actX2 && (unsigned(sy - offY2) < 4U);
                    if (!act0 && !act1 && !act2) continue;

                    const int iy  = aaWrapGrid(baseY + sy, ny);
                    const int row = (ix * ny + iy) * nz;

                    float zVal0 = 0.0f, zDz0 = 0.0f;
                    float zVal1 = 0.0f, zDz1 = 0.0f;
                    float zVal2 = 0.0f, zDz2 = 0.0f;
                    for (int sz = 0; sz < spanZ; ++sz)
                    {
                        const float p = __ldg(&d_grid[row + aaWrapGrid(baseZ + sz, nz)]);
                        if (act0)
                        {
                            float wv, dw;
                            aaOrder4BSplineSingle(fz0, sz - offZ0, wv, dw);
                            zVal0 = fmaf(wv, p, zVal0);
                            zDz0  = fmaf(dw, p, zDz0);
                        }
                        if (act1)
                        {
                            float wv, dw;
                            aaOrder4BSplineSingle(fz1, sz - offZ1, wv, dw);
                            zVal1 = fmaf(wv, p, zVal1);
                            zDz1  = fmaf(dw, p, zDz1);
                        }
                        if (act2)
                        {
                            float wv, dw;
                            aaOrder4BSplineSingle(fz2, sz - offZ2, wv, dw);
                            zVal2 = fmaf(wv, p, zVal2);
                            zDz2  = fmaf(dw, p, zDz2);
                        }
                    }

                    if (act0)
                    {
                        float wy, dwy;
                        aaOrder4BSplineSingle(fy0, sy - offY0, wy, dwy);
                        sy0_v  = fmaf(wy,  zVal0, sy0_v);
                        sy0_dy = fmaf(dwy, zVal0, sy0_dy);
                        sy0_dz = fmaf(wy,  zDz0,  sy0_dz);
                    }
                    if (act1)
                    {
                        float wy, dwy;
                        aaOrder4BSplineSingle(fy1, sy - offY1, wy, dwy);
                        sy1_v  = fmaf(wy,  zVal1, sy1_v);
                        sy1_dy = fmaf(dwy, zVal1, sy1_dy);
                        sy1_dz = fmaf(wy,  zDz1,  sy1_dz);
                    }
                    if (act2)
                    {
                        float wy, dwy;
                        aaOrder4BSplineSingle(fy2, sy - offY2, wy, dwy);
                        sy2_v  = fmaf(wy,  zVal2, sy2_v);
                        sy2_dy = fmaf(dwy, zVal2, sy2_dy);
                        sy2_dz = fmaf(wy,  zDz2,  sy2_dz);
                    }
                }

                if (actX0)
                {
                    gO.x = fmaf(dwx0, sy0_v,  gO.x);
                    gO.y = fmaf(wx0,  sy0_dy, gO.y);
                    gO.z = fmaf(wx0,  sy0_dz, gO.z);
                }
                if (actX1)
                {
                    gH1.x = fmaf(dwx1, sy1_v,  gH1.x);
                    gH1.y = fmaf(wx1,  sy1_dy, gH1.y);
                    gH1.z = fmaf(wx1,  sy1_dz, gH1.z);
                }
                if (actX2)
                {
                    gH2.x = fmaf(dwx2, sy2_v,  gH2.x);
                    gH2.y = fmaf(wx2,  sy2_dy, gH2.y);
                    gH2.z = fmaf(wx2,  sy2_dz, gH2.z);
                }
            }
        }
        else
        {
            if constexpr (CountPaths)
            {
                if (half == 0 && d_pathCounts != nullptr) atomicAdd(&d_pathCounts[1], 1);
            }
            // Exact fallback for tiny boxes (span > 6): half=0 sums kx=0,2; half=1 sums kx=1,3 -> 1 shuffle combines all 4!
            for (int sub = 0; sub < 2; ++sub)
            {
                const int kx = half + (sub << 1);
                const float3 a0 = aaPmeGatherOneSlice4(o,  kx, b, nx, ny, nz, d_grid);
                gO.x  += a0.x; gO.y  += a0.y; gO.z  += a0.z;
                const float3 a1 = aaPmeGatherOneSlice4(h1, kx, b, nx, ny, nz, d_grid);
                gH1.x += a1.x; gH1.y += a1.y; gH1.z += a1.z;
                const float3 a2 = aaPmeGatherOneSlice4(h2, kx, b, nx, ny, nz, d_grid);
                gH2.x += a2.x; gH2.y += a2.y; gH2.z += a2.z;
            }
        }
    }

    // Warp-uniform 1-step reduction between (half=0, half=1) outside if (valid)
    gO.x  += __shfl_down_sync(0xffffffffU, gO.x,  1);
    gO.y  += __shfl_down_sync(0xffffffffU, gO.y,  1);
    gO.z  += __shfl_down_sync(0xffffffffU, gO.z,  1);
    gH1.x += __shfl_down_sync(0xffffffffU, gH1.x, 1);
    gH1.y += __shfl_down_sync(0xffffffffU, gH1.y, 1);
    gH1.z += __shfl_down_sync(0xffffffffU, gH1.z, 1);
    gH2.x += __shfl_down_sync(0xffffffffU, gH2.x, 1);
    gH2.y += __shfl_down_sync(0xffffffffU, gH2.y, 1);
    gH2.z += __shfl_down_sync(0xffffffffU, gH2.z, 1);

    if (valid && half == 0)
    {
        const float sx = -float(nx) * b.invBox.x;
        const float sy = -float(ny) * b.invBox.y;
        const float sz = -float(nz) * b.invBox.z;
        W.fPmeO[w]  = make_float4(qO * sx * gO.x,  qO * sy * gO.y,  qO * sz * gO.z,  0.0f);
        W.fPmeH1[w] = make_float4(qH * sx * gH1.x, qH * sy * gH1.y, qH * sz * gH1.z, 0.0f);
        W.fPmeH2[w] = make_float4(qH * sx * gH2.x, qH * sy * gH2.y, qH * sz * gH2.z, 0.0f);
    }
}

// Launch full PME reciprocal pipeline on streamPme (100% CUDA-graph capture safe!).
inline void launchPmeStep(
    AaPmePlan&        plan,
    AaWaterArrays     W,
    AaSoluteArrays    S,
    const AaBoxState* d_box,
    bool              calcEV,
    AaPhysicsParams   p,
    AaAccumulators*   d_acc,
    cudaStream_t      streamPme,
    bool              useFastSpread = false)
{
    cudaMemsetAsync(plan.d_realGrid, 0, plan.realCount * sizeof(float), streamPme);
    if (useFastSpread)
    {
        const int wBlocks = (W.nWaters + 31) / 32;
        const int sBlocks = (S.nSolute > 0) ? ((S.nSolute * 4 + 191) / 192) : 0;
        if (wBlocks + sBlocks > 0)
        {
            aaPmeSpreadWaterFused6Kernel<true, false><<<wBlocks + sBlocks, 192, 0, streamPme>>>(
                W, S, wBlocks, d_box, plan.nx, plan.ny, plan.nz, p.qO, p.qH, plan.d_realGrid);
        }
    }
    else
    {
        const int wBlocks = (W.nWaters + 3) / 4;
        const int sBlocks = (S.nSolute > 0) ? ((S.nSolute * 16 + 127) / 128) : 0;
        if (wBlocks + sBlocks > 0)
        {
            if (S.nSolute > 0)
            {
                aaPmeSpreadAllCombinedKernel<<<wBlocks + sBlocks, 128, 0, streamPme>>>(
                    W, S, wBlocks, d_box, plan.nx, plan.ny, plan.nz, p.qO, p.qH, plan.d_realGrid);
            }
            else
            {
                aaPmeSpreadWaterCombinedKernel<<<wBlocks, 128, 0, streamPme>>>(
                    W, d_box, plan.nx, plan.ny, plan.nz, p.qO, p.qH, plan.d_realGrid);
            }
        }
    }

    if (cufftExecR2C(plan.planR2C, plan.d_realGrid, plan.d_cplxGrid) != CUFFT_SUCCESS)
    {
        throw std::runtime_error("cuFFT refused a transform");
    }

    const int solveBlocks = (int(plan.cplxCount) + 127) / 128;
    if (calcEV)
    {
        aaPmeSolveKernel<true><<<solveBlocks, 128, 0, streamPme>>>(
            plan.d_cplxGrid, plan.d_modX, plan.d_modY, plan.d_modZ,
            d_box, plan.nx, plan.ny, plan.nz, p.fc, p.ewaldBeta2, d_acc);
    }
    else
    {
        aaPmeSolveKernel<false><<<solveBlocks, 128, 0, streamPme>>>(
            plan.d_cplxGrid, plan.d_modX, plan.d_modY, plan.d_modZ,
            d_box, plan.nx, plan.ny, plan.nz, p.fc, p.ewaldBeta2, d_acc);
    }

    if (cufftExecC2R(plan.planC2R, plan.d_cplxGrid, plan.d_realGrid) != CUFFT_SUCCESS)
    {
        throw std::runtime_error("cuFFT refused a transform");
    }

#ifdef GMX5X_AA_LEGACY_M5_MODES
    if (useFastSpread)
    {
        const int wBlocks = (W.nWaters + 63) / 64;
        const int sBlocks = (S.nSolute > 0) ? ((S.nSolute * 4 + 127) / 128) : 0;
        if (wBlocks + sBlocks > 0)
        {
            aaPmeGatherWaterFused2Kernel<true, false><<<wBlocks + sBlocks, 128, 0, streamPme>>>(
                W, S, wBlocks, d_box, plan.nx, plan.ny, plan.nz, p.qO, p.qH, plan.d_realGrid);
        }
    }
    else
#endif
    {
        const int totAtoms = W.nWaters * 3 + S.nSolute;
        if (totAtoms > 0)
        {
            if (S.nSolute > 0)
            {
                const int gBlocks = (totAtoms * 4 + 127) / 128;
                aaPmeGatherAllKernel<<<gBlocks, 128, 0, streamPme>>>(
                    W, S, d_box, plan.nx, plan.ny, plan.nz, p.qO, p.qH, plan.d_realGrid);
            }
            else
            {
                const int gBlocks = (W.nWaters * 12 + 127) / 128;
                aaPmeGatherWaterKernel<<<gBlocks, 128, 0, streamPme>>>(
                    W, d_box, plan.nx, plan.ny, plan.nz, p.qO, p.qH, plan.d_realGrid);
            }
        }
    }
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_PME_CUH
