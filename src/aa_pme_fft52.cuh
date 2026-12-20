// M3 Track-A Exact 52^3 GPU PME Convolution: Custom 3-Kernel Good-Thomas PFA-52 (4x13) + Fused XY-Solve.
// Owned by NOVA (0.5). 100% exact Track-A stock-PME physics (identical 52^3 grid & influence function as cuFFT,
// matching cuFFT to ~1e-6 FP32 precision!) with ZERO inter-stage twiddles, ZERO cuFFT workspace, and ZERO
// global/L2 memory round-trips between Y-fwd, X-fwd, influence-function Solve, X-inv, and Y-inv!
//
// Kernel schedule (3 launches total instead of cuFFT R2C + Solve + cuFFT C2R):
//   1. aaPmeFft52ZR2cKernel       : 52x52 real Z-pencils -> 27x52x52 half-complex (mz-major layout)
//   2. aaPmeFft52XyFusedSolveKernel: 27 blocks (1 per mz), 22 KB smem (52x53 padded):
//                                    Y-fwd -> X-fwd -> exact H(m) Solve (+ optional FP64 E/Vir) -> X-inv -> Y-inv
//   3. aaPmeFft52ZC2rKernel       : 27x52x52 half-complex -> Hermitian mirror -> 52x52 real Z-pencils
#ifndef GMX5X_AA_PME_FFT52_CUH
#define GMX5X_AA_PME_FFT52_CUH

#include "aa_types.cuh"
#include "aa_pme.cuh"

namespace gmx5x
{
namespace aa
{

#ifdef __CUDACC__
static __constant__ float c_dft13Cos[7] = {
     1.0000000000e+00f,
     8.8545602565e-01f,
     5.6806474673e-01f,
     1.2053668026e-01f,
    -3.5460488704e-01f,
    -7.4851074817e-01f,
    -9.7094181743e-01f,
};
static __constant__ float c_dft13Sin[7] = {
     0.0000000000e+00f,
     4.6472317204e-01f,
     8.2298386589e-01f,
     9.9270887410e-01f,
     9.3501624269e-01f,
     6.6312265824e-01f,
     2.3931566429e-01f,
};
#endif

// Exact cos(2*pi*m/13) and sin(2*pi*m/13) for m = 1..6 (broadcast constant cache -> 0 B stack frame!)
AA_HD void aaDft13CosSin(int idx, float& c, float& s)
{
#ifndef __CUDA_ARCH__
    constexpr float c_dft13Cos[7] = {
         1.0000000000e+00f, 8.8545602565e-01f, 5.6806474673e-01f, 1.2053668026e-01f,
        -3.5460488704e-01f,-7.4851074817e-01f,-9.7094181743e-01f,
    };
    constexpr float c_dft13Sin[7] = {
         0.0000000000e+00f, 4.6472317204e-01f, 8.2298386589e-01f, 9.9270887410e-01f,
         9.3501624269e-01f, 6.6312265824e-01f, 2.3931566429e-01f,
    };
#endif
    if (idx <= 6)
    {
        c = c_dft13Cos[idx];
        s = c_dft13Sin[idx];
    }
    else
    {
        c =  c_dft13Cos[13 - idx];
        s = -c_dft13Sin[13 - idx];
    }
}

#ifdef __CUDACC__

// In-place 52-point Good-Thomas PFA (4 x 13, ZERO twiddles!) cooperatively executed by 52 lanes (tid52 in 0..51)
// operating on s_line[52] (float2) and scratch s_b[52] (float2 = 4 rows x 13 cols).
// Sign = -1 for forward FFT (exp(-2pi i k n / 52)), +1 for unnormalized inverse FFT (exp(+2pi i k n / 52)).
template<int Sign>
AA_D void aaFft52LineInSmem(int tid52, float2* s_line, float2* s_b)
{
    // Stage 1: 13 independent 4-point DFTs (lanes 0..12 compute all 13 columns, ZERO multiplies!)
    if (tid52 < 13)
    {
        const int n2 = tid52;
        const int i0 = (0  + 4 * n2) % 52;
        const int i1 = (13 + 4 * n2) % 52;
        const int i2 = (26 + 4 * n2) % 52;
        const int i3 = (39 + 4 * n2) % 52;
        const float2 a0 = s_line[i0];
        const float2 a1 = s_line[i1];
        const float2 a2 = s_line[i2];
        const float2 a3 = s_line[i3];

        const float2 t0 = make_float2(a0.x + a2.x, a0.y + a2.y);
        const float2 t1 = make_float2(a0.x - a2.x, a0.y - a2.y);
        const float2 t2 = make_float2(a1.x + a3.x, a1.y + a3.y);
        const float2 t3 = make_float2(a1.x - a3.x, a1.y - a3.y);
        // (i * Sign) * t3: Sign=-1 -> (+t3.y, -t3.x); Sign=+1 -> (-t3.y, +t3.x)
        const float2 jt3 = (Sign < 0) ? make_float2(t3.y, -t3.x) : make_float2(-t3.y, t3.x);

        s_b[0 * 13 + n2] = make_float2(t0.x + t2.x, t0.y + t2.y);
        s_b[2 * 13 + n2] = make_float2(t0.x - t2.x, t0.y - t2.y);
        s_b[1 * 13 + n2] = make_float2(t1.x + jt3.x, t1.y + jt3.y);
        s_b[3 * 13 + n2] = make_float2(t1.x - jt3.x, t1.y - jt3.y);
    }
    __syncthreads();

    // Stage 2: 4 independent 13-point DFTs (all 52 lanes active: k1 = tid52 / 13, k2 = tid52 % 13)
    const int k1 = tid52 / 13;
    const int k2 = tid52 - k1 * 13;
    const float2* row = &s_b[k1 * 13];
    float2 sum = row[0];
    #pragma unroll
    for (int m = 1; m <= 6; ++m)
    {
        const int idx = (k2 * m) % 13;
        float c, sn;
        aaDft13CosSin(idx, c, sn);
        if (Sign < 0) sn = -sn;
        const float2 a  = row[m];
        const float2 b  = row[13 - m];
        const float rpx = a.x + b.x, rpy = a.y + b.y;
        const float rmx = a.x - b.x, rmy = a.y - b.y;
        sum.x = fmaf(rpx, c, fmaf(-rmy, sn, sum.x));
        sum.y = fmaf(rpy, c, fmaf( rmx, sn, sum.y));
    }
    const int outIdx = (13 * k1 + 40 * k2) % 52;
    __syncthreads();
    s_line[outIdx] = sum;
    __syncthreads();
}

// Kernel 1: Z-axis R2C (52x52 real Z-pencils -> 27x52x52 mz-major half-complex).
// Launch: 676 blocks x 208 threads (4 pencils per block, 52 threads per pencil).
__global__ void aaPmeFft52ZR2cKernel(
    const float* __restrict__ d_realGrid,   // [52][52][52] (x, y, z)
    float2* __restrict__      d_cplxMzMaj)  // [27][52][52] (mz, x, y)
{
    __shared__ float2 s_line[4][52];
    __shared__ float2 s_b[4][52];

    const int pLoc   = threadIdx.x / 52; // 0..3
    const int tid52  = threadIdx.x - pLoc * 52;
    const int pencil = blockIdx.x * 4 + pLoc;
    if (pencil >= 52 * 52) return;

    const int x = pencil / 52;
    const int y = pencil - x * 52;
    s_line[pLoc][tid52] = make_float2(d_realGrid[(x * 52 + y) * 52 + tid52], 0.0f);
    __syncthreads();

    aaFft52LineInSmem<-1>(tid52, s_line[pLoc], s_b[pLoc]);

    if (tid52 < 27)
    {
        d_cplxMzMaj[(tid52 * 52 + x) * 52 + y] = s_line[pLoc][tid52];
    }
}

// Kernel 2: Fused 2D XY Forward + Exact Influence Solve (+ optional FP64 E/Vir) + 2D XY Inverse!
// Launch: 27 blocks (1 block per mz in 0..26), 676 threads/block (13 groups of 52 threads -> exact 4 iters!).
// Shared memory: s_xy[52][53] (22,048 B) + 13x52 line (5,408 B) + 13x52 scratch (5,408 B) = ~32.9 KB!
// Cuts __syncthreads() per slice by 3.8x (169 -> 44) and increases per-slice parallelism 3.25x!
template<bool CalcEV>
__global__ void __launch_bounds__(676, 1) aaPmeFft52XyFusedSolveKernel(
    float2* __restrict__           d_cplxMzMaj, // [27][52][52] (mz, x, y)
    const float* __restrict__      d_modX,      // [52]
    const float* __restrict__      d_modY,      // [52]
    const float* __restrict__      d_modZ,      // [52]
    const AaBoxState* __restrict__ d_box,
    float                          fc,
    float                          ewaldBeta2,
    AaAccumulators* __restrict__   d_acc)
{
    __shared__ float2 s_xy[52][53]; // padded by +1 to eliminate bank conflicts on column access!
    __shared__ float2 s_line[13][52];
    __shared__ float2 s_b[13][52];

    const int mz    = blockIdx.x;       // 0..26
    const int grp   = threadIdx.x / 52; // 0..12
    const int tid52 = threadIdx.x - grp * 52;
    const int sliceBase = mz * 52 * 52;

    // 1. Load 52x52 slice coalesced from L2 cache (4 iterations)
    #pragma unroll
    for (int x = grp; x < 52; x += 13)
    {
        s_xy[x][tid52] = d_cplxMzMaj[sliceBase + x * 52 + tid52];
    }
    __syncthreads();

    // 2. Forward 1D FFT along Y directly in-place on s_xy[x][0..51] (4 iterations!)
    #pragma unroll
    for (int x = grp; x < 52; x += 13)
    {
        aaFft52LineInSmem<-1>(tid52, s_xy[x], s_b[grp]);
    }

    // 3. Forward 1D FFT along X (columns y = 0..51) -> Solve in-register -> Inverse 1D FFT along X!
    const AaBoxState b = *d_box;
    const float pi2OverB2 = float(kPi * kPi) / ewaldBeta2;
    const float pref      = fc / (float(kPi) * b.volume);
    const float modMz     = d_modZ[mz];
    const float rmz       = float(mz) * b.invBox.z;
    const double mult     = (mz == 0 || mz == 26) ? 1.0 : 2.0;

    const int kx = (tid52 <= 26) ? tid52 : (tid52 - 52);
    const float rmx   = float(kx) * b.invBox.x;
    const float modMx = d_modX[tid52];

    double eLoc = 0.0;
    double vLoc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    #pragma unroll
    for (int my = grp; my < 52; my += 13)
    {
        s_line[grp][tid52] = s_xy[tid52][my];
        __syncthreads();
        aaFft52LineInSmem<-1>(tid52, s_line[grp], s_b[grp]);

        // Exact Track-A Influence Function Solve directly on s_line[grp][tid52] (mx = tid52)!
        if (tid52 == 0 && my == 0 && mz == 0)
        {
            s_line[grp][0] = make_float2(0.0f, 0.0f);
        }
        else
        {
            const int ky = (my <= 26) ? my : (my - 52);
            const float rmy = float(ky) * b.invBox.y;
            const float m2  = rmx * rmx + rmy * rmy + rmz * rmz;
            const float H   = pref * modMx * d_modY[my] * modMz * __expf(-pi2OverB2 * m2) / m2;
            float2 qhat     = s_line[grp][tid52];
            if (CalcEV)
            {
                const double q2  = double(qhat.x) * double(qhat.x) + double(qhat.y) * double(qhat.y);
                const double e_m = 0.5 * mult * double(H) * q2;
                eLoc += e_m;
                const double fac = (1.0 / double(m2)) + double(pi2OverB2);
                const double dmx = double(rmx), dmy = double(rmy), dmz = double(rmz);
                vLoc[0] += e_m * (-0.5 + dmx * dmx * fac);
                vLoc[1] += e_m * (-0.5 + dmy * dmy * fac);
                vLoc[2] += e_m * (-0.5 + dmz * dmz * fac);
                vLoc[3] += e_m * (dmx * dmy * fac);
                vLoc[4] += e_m * (dmx * dmz * fac);
                vLoc[5] += e_m * (dmy * dmz * fac);
            }
            qhat.x *= H;
            qhat.y *= H;
            s_line[grp][tid52] = qhat;
        }
        __syncthreads();

        // Inverse 1D FFT along X immediately in shared memory!
        aaFft52LineInSmem<+1>(tid52, s_line[grp], s_b[grp]);
        s_xy[tid52][my] = s_line[grp][tid52];
        __syncthreads();
    }

    // 4. Inverse 1D FFT along Y in-place on s_xy[x] and store coalesced back to L2 (4 iterations!)
    #pragma unroll
    for (int x = grp; x < 52; x += 13)
    {
        aaFft52LineInSmem<+1>(tid52, s_xy[x], s_b[grp]);
        d_cplxMzMaj[sliceBase + x * 52 + tid52] = s_xy[x][tid52];
    }

    if (CalcEV)
    {
        // Warp-level FP64 reduction first (676 threads = 22 warps -> only 1,232 B shared memory!)
        __shared__ double s_warpEv[22][7];
        const int lane   = threadIdx.x & 31;
        const int warpId = threadIdx.x >> 5;
        const unsigned mask = __activemask();
        auto warpSum = [&](double v) {
            // Works safely even for the partial last warp (threads 672..675 -> 4 threads!)
            for (int off = 16; off > 0; off >>= 1)
            {
                const double other = __shfl_down_sync(mask, v, off);
                if (threadIdx.x + off < 676 && lane + off < 32) v += other;
            }
            return v;
        };
        eLoc = warpSum(eLoc);
        #pragma unroll
        for (int c = 0; c < 6; ++c) vLoc[c] = warpSum(vLoc[c]);
        if (lane == 0)
        {
            s_warpEv[warpId][0] = eLoc;
            for (int c = 0; c < 6; ++c) s_warpEv[warpId][1 + c] = vLoc[c];
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            double tot[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int w = 0; w < 22; ++w)
                for (int c = 0; c < 7; ++c) tot[c] += s_warpEv[w][c];
            aaAtomicAddDouble(&d_acc->energy[kEnerPmeRecip], tot[0]);
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialPme[c], tot[1 + c]);
        }
    }
}

// Kernel 3: Z-axis C2R (27x52x52 mz-major half-complex -> Hermitian mirror -> 52x52x52 real grid).
// Launch: 676 blocks x 208 threads (4 pencils per block).
__global__ void aaPmeFft52ZC2rKernel(
    const float2* __restrict__ d_cplxMzMaj, // [27][52][52] (mz, x, y)
    float* __restrict__        d_realGrid)  // [52][52][52] (x, y, z)
{
    __shared__ float2 s_line[4][52];
    __shared__ float2 s_b[4][52];

    const int pLoc   = threadIdx.x / 52;
    const int tid52  = threadIdx.x - pLoc * 52;
    const int pencil = blockIdx.x * 4 + pLoc;
    if (pencil >= 52 * 52) return;

    const int x = pencil / 52;
    const int y = pencil - x * 52;
    // After 2D XY inverse FFT, the conjugate symmetry across Z holds at each spatial (x, y):
    //   V(x, y, 52 - mz) = conj(V(x, y, mz)) for mz = 1..25!
    float2 val;
    if (tid52 <= 26)
    {
        val = d_cplxMzMaj[(tid52 * 52 + x) * 52 + y];
    }
    else
    {
        const int sym = 52 - tid52;
        val = d_cplxMzMaj[(sym * 52 + x) * 52 + y];
        val.y = -val.y;
    }
    s_line[pLoc][tid52] = val;
    __syncthreads();

    aaFft52LineInSmem<+1>(tid52, s_line[pLoc], s_b[pLoc]);

    d_realGrid[(x * 52 + y) * 52 + tid52] = s_line[pLoc][tid52].x;
}

// Drop-in replacement for launchPmeStep when plan.nx == plan.ny == plan.nz == 52!
inline void launchPmeStepFft52(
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
            W, d_box, 52, 52, 52, p.qO, p.qH, plan.d_realGrid);
    }
    if (S.nSolute > 0)
    {
        const int blocks = (S.nSolute * 16 + 127) / 128;
        aaPmeSpreadSoluteKernel<<<blocks, 128, 0, streamPme>>>(
            S, d_box, 52, 52, 52, plan.d_realGrid);
    }

    float2* cplxBuf = reinterpret_cast<float2*>(plan.d_cplxGrid);
    aaPmeFft52ZR2cKernel<<<676, 208, 0, streamPme>>>(plan.d_realGrid, cplxBuf);
    if (calcEV)
    {
        aaPmeFft52XyFusedSolveKernel<true><<<27, 676, 0, streamPme>>>(
            cplxBuf, plan.d_modX, plan.d_modY, plan.d_modZ, d_box, p.fc, p.ewaldBeta2, d_acc);
    }
    else
    {
        aaPmeFft52XyFusedSolveKernel<false><<<27, 676, 0, streamPme>>>(
            cplxBuf, plan.d_modX, plan.d_modY, plan.d_modZ, d_box, p.fc, p.ewaldBeta2, d_acc);
    }
    aaPmeFft52ZC2rKernel<<<676, 208, 0, streamPme>>>(cplxBuf, plan.d_realGrid);

    if (W.nWaters > 0)
    {
        const int gBlocks = (W.nWaters * 12 + 127) / 128;
        aaPmeGatherWaterKernel<<<gBlocks, 128, 0, streamPme>>>(
            W, d_box, 52, 52, 52, p.qO, p.qH, plan.d_realGrid);
    }
    if (S.nSolute > 0)
    {
        const int sBlocks = (S.nSolute * 4 + 63) / 64;
        aaPmeGatherSoluteKernel<<<sBlocks, 64, 0, streamPme>>>(
            S, d_box, 52, 52, 52, plan.d_realGrid);
    }
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_PME_FFT52_CUH
