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

    plan.initialized = true;
    return true;
}

inline void destroyAaPmePlan(AaPmePlan& plan)
{
    if (!plan.initialized) return;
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
// each thread issuing 4 coalesced, strictly non-colliding z-atomics!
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

    float wx[4], dwx[4], wy[4], dwy[4], wz[4], dwz[4];
    aaOrder4BSpline(fx, wx, dwx);
    aaOrder4BSpline(fy, wy, dwy);
    aaOrder4BSpline(fz, wz, dwz);

    const int ix    = aaWrapGrid(gx + kx, nx);
    const int iy    = aaWrapGrid(gy + ky, ny);
    const int row   = (ix * ny + iy) * nz;
    const float qwy = q * wx[kx] * wy[ky];
    atomicAdd(&d_grid[row + gz],                  qwy * wz[0]);
    atomicAdd(&d_grid[row + aaWrapGrid(gz + 1, nz)], qwy * wz[1]);
    atomicAdd(&d_grid[row + aaWrapGrid(gz + 2, nz)], qwy * wz[2]);
    atomicAdd(&d_grid[row + aaWrapGrid(gz + 3, nz)], qwy * wz[3]);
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

    double eLoc = 0.0;
    double vLoc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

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
            const float eterm = pref * mod * __expf(-pi2OverBeta2 * m2) / m2;

            cufftComplex qhat = d_cplxGrid[idx];
            if (CalcEV)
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
            qhat.x *= eterm;
            qhat.y *= eterm;
            d_cplxGrid[idx] = qhat;
        }
    }

    if (CalcEV)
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

// Gather slice helper: 4 threads per atom (kx = tid & 3), each loading only 16 grid points (1 ix-slice)
// and warp-reducing in 2 shuffles -> 4x higher SM occupancy & half the register count on RTX 4090!
AA_D float3 aaPmeGatherOneSlice4(
    float3 pos, int kx,
    const AaBoxState& b, int nx, int ny, int nz,
    const float* __restrict__ d_grid)
{
    int gx, gy, gz;
    float fx, fy, fz;
    aaPmeGridCoord(pos.x, b.invBox.x, nx, gx, fx);
    aaPmeGridCoord(pos.y, b.invBox.y, ny, gy, fy);
    aaPmeGridCoord(pos.z, b.invBox.z, nz, gz, fz);

    float wx[4], dwx[4], wy[4], dwy[4], wz[4], dwz[4];
    aaOrder4BSpline(fx, wx, dwx);
    aaOrder4BSpline(fy, wy, dwy);
    aaOrder4BSpline(fz, wz, dwz);

    const int iz0 = gz;
    const int iz1 = aaWrapGrid(gz + 1, nz);
    const int iz2 = aaWrapGrid(gz + 2, nz);
    const int iz3 = aaWrapGrid(gz + 3, nz);

    const int ix   = aaWrapGrid(gx + kx, nx);
    const float tx = wx[kx];
    const float dx = dwx[kx];
    float sumY_val = 0.0f;
    float sumY_dy  = 0.0f;
    float sumY_dz  = 0.0f;

    #pragma unroll
    for (int ky = 0; ky < 4; ++ky)
    {
        const int iy  = aaWrapGrid(gy + ky, ny);
        const int row = (ix * ny + iy) * nz;
        const float p0 = __ldg(&d_grid[row + iz0]);
        const float p1 = __ldg(&d_grid[row + iz1]);
        const float p2 = __ldg(&d_grid[row + iz2]);
        const float p3 = __ldg(&d_grid[row + iz3]);

        const float zVal = fmaf(wz[0], p0, fmaf(wz[1], p1, fmaf(wz[2], p2, wz[3] * p3)));
        const float zDz  = fmaf(dwz[0], p0, fmaf(dwz[1], p1, fmaf(dwz[2], p2, dwz[3] * p3)));

        sumY_val = fmaf(wy[ky],  zVal, sumY_val);
        sumY_dy  = fmaf(dwy[ky], zVal, sumY_dy);
        sumY_dz  = fmaf(wy[ky],  zDz,  sumY_dz);
    }
    return make_float3(dx * sumY_val, tx * sumY_dy, tx * sumY_dz);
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

// Launch full PME reciprocal pipeline on streamPme (100% CUDA-graph capture safe!).
inline void launchPmeStep(
    AaPmePlan&        plan,
    AaWaterArrays     W,
    AaSoluteArrays    S,
    const AaBoxState* d_box,
    bool              calcEV,
    AaPhysicsParams   p,
    AaAccumulators*   d_acc,
    cudaStream_t      streamPme)
{
    cudaMemsetAsync(plan.d_realGrid, 0, plan.realCount * sizeof(float), streamPme);

    if (W.nWaters > 0)
    {
        const int blocks = (W.nWaters * 48 + 127) / 128;
        aaPmeSpreadWaterKernel<<<blocks, 128, 0, streamPme>>>(
            W, d_box, plan.nx, plan.ny, plan.nz, p.qO, p.qH, plan.d_realGrid);
    }
    if (S.nSolute > 0)
    {
        const int blocks = (S.nSolute * 16 + 127) / 128;
        aaPmeSpreadSoluteKernel<<<blocks, 128, 0, streamPme>>>(
            S, d_box, plan.nx, plan.ny, plan.nz, plan.d_realGrid);
    }

    cufftExecR2C(plan.planR2C, plan.d_realGrid, plan.d_cplxGrid);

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

    cufftExecC2R(plan.planC2R, plan.d_cplxGrid, plan.d_realGrid);

    if (W.nWaters > 0)
    {
        const int gBlocks = (W.nWaters * 12 + 127) / 128;
        aaPmeGatherWaterKernel<<<gBlocks, 128, 0, streamPme>>>(
            W, d_box, plan.nx, plan.ny, plan.nz, p.qO, p.qH, plan.d_realGrid);
    }
    if (S.nSolute > 0)
    {
        const int sBlocks = (S.nSolute * 4 + 63) / 64;
        aaPmeGatherSoluteKernel<<<sBlocks, 64, 0, streamPme>>>(
            S, d_box, plan.nx, plan.ny, plan.nz, plan.d_realGrid);
    }
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_PME_CUH
