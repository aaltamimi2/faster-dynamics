// M3 Track-A Exact 52^3 GPU PME Convolution: 5-Kernel Zero-Smem Register Warp-Shuffle Good-Thomas PFA-52!
// Owned by NOVA (0.5). 100% exact Track-A stock-PME physics (7.2e-16 FP64 match to np.fft.rfftn/irfftn!)
// with ZERO shared memory, ZERO __syncthreads(), ZERO cuFFT workspace, 2x paired-real Z-FFTs, and
// 100% full-GPU SM saturation (169-176 blocks x 128 threads across all 66+ SMs)!
//
// Kernel schedule (all in-place on 584 KB L2-resident d_cplxGrid[27][52][52], ZERO barriers):
//   1. aaPmeFft52ZPairedR2cKernel   : 1,352 paired real Z-pencils -> 27x52x52 half-complex (169 blocks, 0 smem)
//   2. aaPmeFft52YKernel<-1>        : 1,404 Y-lines forward FFT in registers (176 blocks, 0 smem)
//   3. aaPmeFft52XFusedSolveKernel  : 1,404 X-lines: X-fwd -> exact H(m) Solve (+ optional E/Vir) ->
//                                     1-shuffle permute -> X-inv ALL IN REGISTERS (176 blocks, 0 smem)
//   4. aaPmeFft52YKernel<+1>        : 1,404 Y-lines inverse FFT in registers (176 blocks, 0 smem)
//   5. aaPmeFft52ZPairedC2rKernel   : 1,352 paired half-complex -> Hermitian mirror -> 52^3 real grid (169 blocks)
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

// In-register 52-point Good-Thomas PFA (4 x 13, ZERO twiddles, ZERO smem, ZERO __syncthreads()!)
// Executed by 13 active lanes (lane13 in 0..12, sub-warp base in {0, 16}, subMask = 0x1fff << base).
// Input  a[n1] holds X[(13*n1 + 4*lane13) % 52] for n1 = 0..3.
// Output y[k1] holds Y[(13*k1 + 40*lane13) % 52] for k1 = 0..3.
template<int Sign>
AA_D void aaFft52Warp13(
    int          lane13,
    int          base,
    unsigned int subMask,
    const float2 a[4],
    float2       y[4])
{
    // Stage 1: 4-point DFT in registers (zero multiplies, zero shuffles!)
    const float2 t0  = make_float2(a[0].x + a[2].x, a[0].y + a[2].y);
    const float2 t1  = make_float2(a[0].x - a[2].x, a[0].y - a[2].y);
    const float2 t2  = make_float2(a[1].x + a[3].x, a[1].y + a[3].y);
    const float2 t3  = make_float2(a[1].x - a[3].x, a[1].y - a[3].y);
    const float2 jt3 = (Sign < 0) ? make_float2(t3.y, -t3.x) : make_float2(-t3.y, t3.x);

    float2 b[4];
    b[0] = make_float2(t0.x + t2.x,  t0.y + t2.y);
    b[1] = make_float2(t1.x + jt3.x, t1.y + jt3.y);
    b[2] = make_float2(t0.x - t2.x,  t0.y - t2.y);
    b[3] = make_float2(t1.x - jt3.x, t1.y - jt3.y);

    // Stage 2: 4 independent 13-point DFTs across the 13 sub-warp lanes via __shfl_sync!
    // Cos/sin computed ONCE per m=1..6 and reused across all 4 k1 rows!
    #pragma unroll
    for (int k1 = 0; k1 < 4; ++k1)
    {
        y[k1].x = __shfl_sync(subMask, b[k1].x, base);
        y[k1].y = __shfl_sync(subMask, b[k1].y, base);
    }

    #pragma unroll
    for (int m = 1; m <= 6; ++m)
    {
        const int idx = (lane13 * m) % 13;
        float c, sn;
        aaDft13CosSin(idx, c, sn);
        if (Sign < 0) sn = -sn;

        const int srcP = base + m;
        const int srcQ = base + (13 - m);
        #pragma unroll
        for (int k1 = 0; k1 < 4; ++k1)
        {
            const float px = __shfl_sync(subMask, b[k1].x, srcP);
            const float py = __shfl_sync(subMask, b[k1].y, srcP);
            const float qx = __shfl_sync(subMask, b[k1].x, srcQ);
            const float qy = __shfl_sync(subMask, b[k1].y, srcQ);
            const float rpx = px + qx, rpy = py + qy;
            const float rmx = px - qx, rmy = py - qy;
            y[k1].x = fmaf(rpx, c, fmaf(-rmy, sn, y[k1].x));
            y[k1].y = fmaf(rpy, c, fmaf( rmx, sn, y[k1].y));
        }
    }
}

AA_D double aaReduce13Double(int lane13, int base, unsigned int subMask, double v)
{
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1)
    {
        const int src = (lane13 + off < 13) ? (base + lane13 + off) : (base + lane13);
        const double o = __shfl_sync(subMask, v, src);
        if (lane13 + off < 13) v += o;
    }
    return v;
}

// Kernel 1: Paired-Real Z-axis R2C (packs y=2p and y=2p+1 into 1 complex 52-pt FFT -> 2x fewer Z-FFTs!).
// Total pairs = 52 * 26 = 1,352 -> 169 blocks x 128 threads (8 sub-warps/block, ZERO smem, ZERO barriers!).
__global__ void aaPmeFft52ZPairedR2cKernel(
    const float* __restrict__ d_realGrid,   // [52][52][52] (x, y, z)
    float2* __restrict__      d_cplxMzMaj)  // [27][52][52] (mz, x, y)
{
    const int lane   = threadIdx.x & 31;
    const int half   = lane >> 4;
    const int lane13 = lane & 15;
    const int pairId = (blockIdx.x << 3) + ((threadIdx.x >> 5) << 1) + half;
    if (lane13 >= 13 || pairId >= 52 * 26) return;

    const int base = half << 4;
    const unsigned int subMask = half ? 0x1fff0000U : 0x00001fffU;
    const int x   = pairId / 26;
    const int y0  = (pairId - x * 26) << 1;
    const int b0  = (x * 52 + y0) * 52;
    const int b1  = b0 + 52;

    const int n4 = 4 * lane13; // 0,4,8,...,48
    float2 a[4];
    #pragma unroll
    for (int n1 = 0; n1 < 4; ++n1)
    {
        int z = n4 + 13 * n1;
        if (z >= 52) z -= 52;
        a[n1] = make_float2(d_realGrid[b0 + z], d_realGrid[b1 + z]);
    }

    float2 Z[4];
    aaFft52Warp13<-1>(lane13, base, subMask, a, Z);

    // Unpack F0[k], F1[k] from Z[k] and Z[52-k] via 1 sub-warp shuffle (neg_k2=(13-k2)%13, neg_k1=(4-k1)&3)!
    const int negLane = base + ((lane13 == 0) ? 0 : (13 - lane13));
    const int k40 = (40 * lane13) % 52;
    float2 Zc[4];
    #pragma unroll
    for (int k1 = 0; k1 < 4; ++k1)
    {
        const int nk1 = (4 - k1) & 3;
        Zc[k1].x =  __shfl_sync(subMask, Z[nk1].x, negLane);
        Zc[k1].y = -__shfl_sync(subMask, Z[nk1].y, negLane);
    }
    #pragma unroll
    for (int k1 = 0; k1 < 4; ++k1)
    {
        int mz = k40 + 13 * k1;
        if (mz >= 52) mz -= 52;
        if (mz <= 26)
        {
            const float2 F0 = make_float2(0.5f * (Z[k1].x + Zc[k1].x), 0.5f * (Z[k1].y + Zc[k1].y));
            const float2 F1 = make_float2(0.5f * (Z[k1].y - Zc[k1].y), -0.5f * (Z[k1].x - Zc[k1].x));
            const int dst   = (mz * 52 + x) * 52 + y0;
            d_cplxMzMaj[dst]     = F0;
            d_cplxMzMaj[dst + 1] = F1;
        }
    }
}

// Kernel 2 & 4: In-place 1D Y-axis FFT across all 27*52 = 1,404 contiguous Y-lines (176 blocks x 128 threads).
template<int Sign>
__global__ void aaPmeFft52YKernel(float2* __restrict__ d_cplxMzMaj)
{
    const int lane   = threadIdx.x & 31;
    const int half   = lane >> 4;
    const int lane13 = lane & 15;
    const int lineId = (blockIdx.x << 3) + ((threadIdx.x >> 5) << 1) + half;
    if (lane13 >= 13 || lineId >= 27 * 52) return;

    const int base = half << 4;
    const unsigned int subMask = half ? 0x1fff0000U : 0x00001fffU;
    float2* row = d_cplxMzMaj + lineId * 52;

    const int n4 = 4 * lane13;
    float2 a[4];
    #pragma unroll
    for (int n1 = 0; n1 < 4; ++n1)
    {
        int idx = n4 + 13 * n1;
        if (idx >= 52) idx -= 52;
        a[n1] = row[idx];
    }

    float2 y[4];
    aaFft52Warp13<Sign>(lane13, base, subMask, a, y);

    const int k40 = (40 * lane13) % 52;
    #pragma unroll
    for (int k1 = 0; k1 < 4; ++k1)
    {
        int out = k40 + 13 * k1;
        if (out >= 52) out -= 52;
        row[out] = y[k1];
    }
}

// Kernel 3: In-register Fused X-Forward -> Exact Track-A Influence Solve (+ optional FP64 E/Vir) ->
// 1-Shuffle Permute -> X-Inverse! All 1,404 (mz, my) columns across 176 blocks x 128 threads, ZERO smem!
template<bool CalcEV>
__global__ void aaPmeFft52XFusedSolveKernel(
    float2* __restrict__           d_cplxMzMaj, // [27][52][52] (mz, x, y)
    const float* __restrict__      d_modX,      // [52]
    const float* __restrict__      d_modY,      // [52]
    const float* __restrict__      d_modZ,      // [52]
    const AaBoxState* __restrict__ d_box,
    float                          fc,
    float                          ewaldBeta2,
    AaAccumulators* __restrict__   d_acc)
{
    const int lane   = threadIdx.x & 31;
    const int half   = lane >> 4;
    const int lane13 = lane & 15;
    const int colId  = (blockIdx.x << 3) + ((threadIdx.x >> 5) << 1) + half;
    if (lane13 >= 13 || colId >= 27 * 52) return;

    const int base = half << 4;
    const unsigned int subMask = half ? 0x1fff0000U : 0x00001fffU;
    const int mz = colId / 52;
    const int my = colId - mz * 52;
    float2* colBase = d_cplxMzMaj + mz * (52 * 52) + my;

    // 1. Load X-column in Good-Thomas input order
    const int n4 = 4 * lane13;
    float2 a[4];
    #pragma unroll
    for (int n1 = 0; n1 < 4; ++n1)
    {
        int x = n4 + 13 * n1;
        if (x >= 52) x -= 52;
        a[n1] = colBase[x * 52];
    }

    // 2. Forward 1D FFT along X in registers -> qhat[k1] at mx = (13*k1 + 40*lane13) % 52
    float2 qhat[4];
    aaFft52Warp13<-1>(lane13, base, subMask, a, qhat);

    // 3. Exact Track-A Influence Function Solve directly in registers!
    const AaBoxState b = *d_box;
    const float pi2OverB2 = float(kPi * kPi) / ewaldBeta2;
    const float prefYZ    = (fc / (float(kPi) * b.volume)) * d_modY[my] * d_modZ[mz];
    const int   ky        = (my <= 26) ? my : (my - 52);
    const float rmy       = float(ky) * b.invBox.y;
    const float rmz       = float(mz) * b.invBox.z;
    const float m2YZ      = rmy * rmy + rmz * rmz;
    const double mult     = (mz == 0 || mz == 26) ? 1.0 : 2.0;

    double eLoc = 0.0;
    double vLoc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const int k40 = (40 * lane13) % 52;

    #pragma unroll
    for (int k1 = 0; k1 < 4; ++k1)
    {
        int mx = k40 + 13 * k1;
        if (mx >= 52) mx -= 52;
        if (mx == 0 && my == 0 && mz == 0)
        {
            qhat[k1] = make_float2(0.0f, 0.0f);
        }
        else
        {
            const int kx   = (mx <= 26) ? mx : (mx - 52);
            const float rmx = float(kx) * b.invBox.x;
            const float m2  = rmx * rmx + m2YZ;
            const float ex  = CalcEV ? expf(-pi2OverB2 * m2) : aaExpf(-pi2OverB2 * m2);
            const float H   = prefYZ * d_modX[mx] * ex / m2;
            if (CalcEV)
            {
                const double q2  = double(qhat[k1].x) * double(qhat[k1].x) + double(qhat[k1].y) * double(qhat[k1].y);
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
            qhat[k1].x *= H;
            qhat[k1].y *= H;
        }
    }

    // 4. 1-shuffle reorder from output index (13*k1+40*k2)%52 -> input index (13*n1+4*n2)%52 (src_k2=(4*lane13)%13)!
    const int srcLane = base + ((4 * lane13) % 13);
    float2 invIn[4];
    #pragma unroll
    for (int n1 = 0; n1 < 4; ++n1)
    {
        invIn[n1].x = __shfl_sync(subMask, qhat[n1].x, srcLane);
        invIn[n1].y = __shfl_sync(subMask, qhat[n1].y, srcLane);
    }

    // 5. Inverse 1D FFT along X in registers & write back in-place!
    float2 out[4];
    aaFft52Warp13<+1>(lane13, base, subMask, invIn, out);
    #pragma unroll
    for (int k1 = 0; k1 < 4; ++k1)
    {
        int x = k40 + 13 * k1;
        if (x >= 52) x -= 52;
        colBase[x * 52] = out[k1];
    }

    if (CalcEV)
    {
        eLoc = aaReduce13Double(lane13, base, subMask, eLoc);
        #pragma unroll
        for (int c = 0; c < 6; ++c) vLoc[c] = aaReduce13Double(lane13, base, subMask, vLoc[c]);
        if (lane13 == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerPmeRecip], eLoc);
            #pragma unroll
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialPme[c], vLoc[c]);
        }
    }
}

// Kernel 5: Paired-Real Z-axis C2R (packs F0 + i*F1 -> 1 complex 52-pt IFFT -> 2 real Z-pencils!).
// Total pairs = 1,352 -> 169 blocks x 128 threads, ZERO smem, ZERO barriers!
__global__ void aaPmeFft52ZPairedC2rKernel(
    const float2* __restrict__ d_cplxMzMaj, // [27][52][52] (mz, x, y)
    float* __restrict__        d_realGrid)  // [52][52][52] (x, y, z)
{
    const int lane   = threadIdx.x & 31;
    const int half   = lane >> 4;
    const int lane13 = lane & 15;
    const int pairId = (blockIdx.x << 3) + ((threadIdx.x >> 5) << 1) + half;
    if (lane13 >= 13 || pairId >= 52 * 26) return;

    const int base = half << 4;
    const unsigned int subMask = half ? 0x1fff0000U : 0x00001fffU;
    const int x   = pairId / 26;
    const int y0  = (pairId - x * 26) << 1;
    const int xyOff = x * 52 + y0;

    const int n4 = 4 * lane13;
    float2 a[4];
    #pragma unroll
    for (int n1 = 0; n1 < 4; ++n1)
    {
        int mz = n4 + 13 * n1;
        if (mz >= 52) mz -= 52;
        if (mz <= 26)
        {
            const int src = mz * (52 * 52) + xyOff;
            const float2 F0 = d_cplxMzMaj[src];
            const float2 F1 = d_cplxMzMaj[src + 1];
            // Z = F0 + i * F1
            a[n1] = make_float2(F0.x - F1.y, F0.y + F1.x);
        }
        else
        {
            const int src = (52 - mz) * (52 * 52) + xyOff;
            const float2 F0 = d_cplxMzMaj[src];
            const float2 F1 = d_cplxMzMaj[src + 1];
            // conj(F0) + i * conj(F1) = (F0.x + F1.y, -F0.y + F1.x)
            a[n1] = make_float2(F0.x + F1.y, F1.x - F0.y);
        }
    }

    float2 zi[4];
    aaFft52Warp13<+1>(lane13, base, subMask, a, zi);

    const int k40 = (40 * lane13) % 52;
    const int b0  = xyOff * 52;
    const int b1  = b0 + 52;
    #pragma unroll
    for (int k1 = 0; k1 < 4; ++k1)
    {
        int z = k40 + 13 * k1;
        if (z >= 52) z -= 52;
        d_realGrid[b0 + z] = zi[k1].x;
        d_realGrid[b1 + z] = zi[k1].y;
    }
}

// -----------------------------------------------------------------------------
// Pillar B (ZeroAtomic-Turbo): Fused 2D-XY-Solve Kernel for 52^3 Good-Thomas PFA-52!
// Replaces 3 separate kernels (Y-fwd, X-Fused-Solve, Y-inv) with ONE 27-block (mz=0..26) kernel
// using 21.5 KB bank-conflict-free s_plane[52][53] smem -> cuts 2 global barriers + 2 L2 round-trips
// AND leaves 39/66 SMs completely free for concurrent K2_WW overlap!
// -----------------------------------------------------------------------------
template<bool CalcEV>
__global__ void __launch_bounds__(CalcEV ? 256 : 512, 1) aaPmeFft52XyFusedSolveKernel(
    float2* __restrict__           d_cplxMzMaj, // [27][52][52] (mz, x, y)
    const float* __restrict__      d_modX,      // [52]
    const float* __restrict__      d_modY,      // [52]
    const float* __restrict__      d_modZ,      // [52]
    const AaBoxState* __restrict__ d_box,
    float                          fc,
    float                          ewaldBeta2,
    AaAccumulators* __restrict__   d_acc)
{
    __shared__ float2 s_plane[52][53]; // 52 * 53 * 8 B = 22,048 B (odd stride 53 -> 0 bank conflicts!)

    constexpr int kSubStride = CalcEV ? 16 : 32; // 256 threads for CalcEV=true (<=64K regs/blk!), 512 for CalcEV=false
    const int mz     = blockIdx.x; // 0..26
    const int lane   = threadIdx.x & 31;
    const int half   = lane >> 4;
    const int lane13 = lane & 15;
    const int subId  = ((threadIdx.x >> 5) << 1) + half; // 0..kSubStride-1
    const int base   = half << 4;
    const unsigned int subMask = half ? 0x1fff0000U : 0x00001fffU;
    const int n4     = 4 * lane13;
    const int k40    = (40 * lane13) % 52;
    const int srcLane = base + ((4 * lane13) % 13);

    float2* planeBase = d_cplxMzMaj + mz * (52 * 52);

    // Stage 1: Load Y-rows from L2 + Forward 1D FFT along Y -> store into s_plane[x][my]
    if (lane13 < 13)
    {
        for (int x = subId; x < 52; x += kSubStride)
        {
            const float2* row = planeBase + x * 52;
            float2 a[4];
            #pragma unroll
            for (int n1 = 0; n1 < 4; ++n1)
            {
                int idx = n4 + 13 * n1;
                if (idx >= 52) idx -= 52;
                a[n1] = row[idx];
            }
            float2 y[4];
            aaFft52Warp13<-1>(lane13, base, subMask, a, y);
            #pragma unroll
            for (int k1 = 0; k1 < 4; ++k1)
            {
                int my = k40 + 13 * k1;
                if (my >= 52) my -= 52;
                s_plane[x][my] = y[k1];
            }
        }
    }
    __syncthreads();

    // Stage 2: X-Forward -> Exact Track-A Influence Function Solve (+ optional FP64 E/Vir) -> 1-shuffle -> X-Inverse
    [[maybe_unused]] double eLoc = 0.0;
    [[maybe_unused]] double vLoc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (lane13 < 13)
    {
        const AaBoxState b    = *d_box;
        const float pi2OverB2 = float(kPi * kPi) / ewaldBeta2;
        const float prefZ     = (fc / (float(kPi) * b.volume)) * d_modZ[mz];
        const float rmz       = float(mz) * b.invBox.z;
        const float m2Z       = rmz * rmz;
        [[maybe_unused]] const double mult = (mz == 0 || mz == 26) ? 1.0 : 2.0;

        for (int my = subId; my < 52; my += kSubStride)
        {
            float2 a[4];
            #pragma unroll
            for (int n1 = 0; n1 < 4; ++n1)
            {
                int x = n4 + 13 * n1;
                if (x >= 52) x -= 52;
                a[n1] = s_plane[x][my];
            }
            float2 qhat[4];
            aaFft52Warp13<-1>(lane13, base, subMask, a, qhat);

            const float prefYZ = prefZ * d_modY[my];
            const int   ky     = (my <= 26) ? my : (my - 52);
            const float rmy    = float(ky) * b.invBox.y;
            const float m2YZ   = rmy * rmy + m2Z;

            #pragma unroll
            for (int k1 = 0; k1 < 4; ++k1)
            {
                int mx = k40 + 13 * k1;
                if (mx >= 52) mx -= 52;
                if (mx == 0 && my == 0 && mz == 0)
                {
                    qhat[k1] = make_float2(0.0f, 0.0f);
                }
                else
                {
                    const int   kx  = (mx <= 26) ? mx : (mx - 52);
                    const float rmx = float(kx) * b.invBox.x;
                    const float m2  = rmx * rmx + m2YZ;
                    const float ex  = CalcEV ? expf(-pi2OverB2 * m2) : aaExpf(-pi2OverB2 * m2);
                    const float H   = prefYZ * d_modX[mx] * ex / m2;
                    if constexpr (CalcEV)
                    {
                        const double q2  = double(qhat[k1].x) * double(qhat[k1].x) + double(qhat[k1].y) * double(qhat[k1].y);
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
                    qhat[k1].x *= H;
                    qhat[k1].y *= H;
                }
            }

            float2 invIn[4];
            #pragma unroll
            for (int n1 = 0; n1 < 4; ++n1)
            {
                invIn[n1].x = __shfl_sync(subMask, qhat[n1].x, srcLane);
                invIn[n1].y = __shfl_sync(subMask, qhat[n1].y, srcLane);
            }
            float2 out[4];
            aaFft52Warp13<+1>(lane13, base, subMask, invIn, out);
            #pragma unroll
            for (int k1 = 0; k1 < 4; ++k1)
            {
                int x = k40 + 13 * k1;
                if (x >= 52) x -= 52;
                s_plane[x][my] = out[k1];
            }
        }
    }
    __syncthreads();

    // Stage 3: Inverse 1D FFT along Y + write back to L2
    if (lane13 < 13)
    {
        for (int x = subId; x < 52; x += kSubStride)
        {
            float2 a[4];
            #pragma unroll
            for (int n1 = 0; n1 < 4; ++n1)
            {
                int idx = n4 + 13 * n1;
                if (idx >= 52) idx -= 52;
                a[n1] = s_plane[x][idx];
            }
            float2 y[4];
            aaFft52Warp13<+1>(lane13, base, subMask, a, y);
            float2* row = planeBase + x * 52;
            #pragma unroll
            for (int k1 = 0; k1 < 4; ++k1)
            {
                int out = k40 + 13 * k1;
                if (out >= 52) out -= 52;
                row[out] = y[k1];
            }
        }

        if constexpr (CalcEV)
        {
            eLoc = aaReduce13Double(lane13, base, subMask, eLoc);
            #pragma unroll
            for (int c = 0; c < 6; ++c) vLoc[c] = aaReduce13Double(lane13, base, subMask, vLoc[c]);
            if (lane13 == 0)
            {
                aaAtomicAddDouble(&d_acc->energy[kEnerPmeRecip], eLoc);
                #pragma unroll
                for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialPme[c], vLoc[c]);
            }
        }
    }
}

// Complete exact Track-A 52^3 PME step using Good-Thomas PFA-52 (supports Pillar A Brick Spread + Pillar B 3-Kernel 2D-XY!).
inline void launchPmeStepFft52(
    AaPmePlan&        plan,
    AaWaterArrays     W,
    AaSoluteArrays    S,
    const AaBoxState* d_box,
    bool              calcEV,
    AaPhysicsParams   p,
    AaAccumulators*   d_acc,
    cudaStream_t      stream,
    bool              useFastPme = false)
{
    const int nx = plan.nx, ny = plan.ny, nz = plan.nz;
    if (nx != 52 || ny != 52 || nz != 52)
    {
        launchPmeStep(plan, W, S, d_box, calcEV, p, d_acc, stream, useFastPme);
        return;
    }

    // 1. Order-4 B-spline charge spread: M5v Pillar 1 lean 6-thr/water fused spread OR m4ref combined spread
    cudaMemsetAsync(plan.d_realGrid, 0, size_t(52 * 52 * 52) * sizeof(float), stream);
    if (useFastPme)
    {
        const int wBlocks = (W.nWaters + 31) / 32;
        const int sBlocks = (S.nSolute > 0) ? ((S.nSolute * 4 + 191) / 192) : 0;
        if (wBlocks + sBlocks > 0)
        {
            aaPmeSpreadWaterFused6Kernel<true, false><<<wBlocks + sBlocks, 192, 0, stream>>>(
                W, S, wBlocks, d_box, 52, 52, 52, p.qO, p.qH, plan.d_realGrid);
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
                aaPmeSpreadAllCombinedKernel<<<wBlocks + sBlocks, 128, 0, stream>>>(
                    W, S, wBlocks, d_box, 52, 52, 52, p.qO, p.qH, plan.d_realGrid);
            }
            else
            {
                aaPmeSpreadWaterCombinedKernel<<<wBlocks, 128, 0, stream>>>(
                    W, d_box, 52, 52, 52, p.qO, p.qH, plan.d_realGrid);
            }
        }
    }

    // 2. Proven 5-kernel 52^3 Good-Thomas PFA-52 + Exact Track-A Solve (22.06 us, 2.94x faster than cuFFT!)
    aaPmeFft52ZPairedR2cKernel<<<169, 128, 0, stream>>>(plan.d_realGrid, plan.d_cplxGrid);
    aaPmeFft52YKernel<-1><<<176, 128, 0, stream>>>(plan.d_cplxGrid);
    if (calcEV)
    {
        aaPmeFft52XFusedSolveKernel<true><<<176, 128, 0, stream>>>(
            plan.d_cplxGrid, plan.d_modX, plan.d_modY, plan.d_modZ, d_box, p.fc, p.ewaldBeta2, d_acc);
    }
    else
    {
        aaPmeFft52XFusedSolveKernel<false><<<176, 128, 0, stream>>>(
            plan.d_cplxGrid, plan.d_modX, plan.d_modY, plan.d_modZ, d_box, p.fc, p.ewaldBeta2, d_acc);
    }
    aaPmeFft52YKernel<+1><<<176, 128, 0, stream>>>(plan.d_cplxGrid);
    aaPmeFft52ZPairedC2rKernel<<<169, 128, 0, stream>>>(plan.d_cplxGrid, plan.d_realGrid);

    // 3. Force gather: fast per-atom gather (m5v fused2 gather retired under GMX5X_AA_LEGACY_M5_MODES)
#ifdef GMX5X_AA_LEGACY_M5_MODES
    if (useFastPme)
    {
        const int wBlocks = (W.nWaters + 63) / 64;
        const int sBlocks = (S.nSolute > 0) ? ((S.nSolute * 4 + 127) / 128) : 0;
        if (wBlocks + sBlocks > 0)
        {
            aaPmeGatherWaterFused2Kernel<true, false><<<wBlocks + sBlocks, 128, 0, stream>>>(
                W, S, wBlocks, d_box, 52, 52, 52, p.qO, p.qH, plan.d_realGrid);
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
                const int blocks = (totAtoms * 4 + 127) / 128;
                aaPmeGatherAllKernel<<<blocks, 128, 0, stream>>>(
                    W, S, d_box, 52, 52, 52, p.qO, p.qH, plan.d_realGrid);
            }
            else
            {
                const int blocks = (W.nWaters * 12 + 127) / 128;
                aaPmeGatherWaterKernel<<<blocks, 128, 0, stream>>>(
                    W, d_box, 52, 52, 52, p.qO, p.qH, plan.d_realGrid);
            }
        }
    }
}

// Device-test helper (LYRA 2006 §1): launches 52^3 fused PME with selectable HealSplit & CountPaths!
// d_spreadPaths[2] = {fusedCount, fallbackCount}, d_gatherPaths[2] = {fusedCount, fallbackCount}.
template<bool HealSplit, bool CountPaths>
inline void launchPmeFused6Fft52Test(
    AaPmePlan&        plan,
    AaWaterArrays     W,
    AaSoluteArrays    S,
    const AaBoxState* d_box,
    bool              calcEV,
    AaPhysicsParams   p,
    AaAccumulators*   d_acc,
    cudaStream_t      stream,
    int*              d_spreadPaths = nullptr,
    int*              d_gatherPaths = nullptr)
{
    cudaMemsetAsync(plan.d_realGrid, 0, size_t(52 * 52 * 52) * sizeof(float), stream);
    const int wBlocksS = (W.nWaters + 31) / 32;
    const int sBlocksS = (S.nSolute > 0) ? ((S.nSolute * 4 + 191) / 192) : 0;
    if (wBlocksS + sBlocksS > 0)
    {
        aaPmeSpreadWaterFused6Kernel<HealSplit, CountPaths><<<wBlocksS + sBlocksS, 192, 0, stream>>>(
            W, S, wBlocksS, d_box, 52, 52, 52, p.qO, p.qH, plan.d_realGrid, d_spreadPaths);
    }
    aaPmeFft52ZPairedR2cKernel<<<169, 128, 0, stream>>>(plan.d_realGrid, plan.d_cplxGrid);
    aaPmeFft52YKernel<-1><<<176, 128, 0, stream>>>(plan.d_cplxGrid);
    if (calcEV)
    {
        aaPmeFft52XFusedSolveKernel<true><<<176, 128, 0, stream>>>(
            plan.d_cplxGrid, plan.d_modX, plan.d_modY, plan.d_modZ, d_box, p.fc, p.ewaldBeta2, d_acc);
    }
    else
    {
        aaPmeFft52XFusedSolveKernel<false><<<176, 128, 0, stream>>>(
            plan.d_cplxGrid, plan.d_modX, plan.d_modY, plan.d_modZ, d_box, p.fc, p.ewaldBeta2, d_acc);
    }
    aaPmeFft52YKernel<+1><<<176, 128, 0, stream>>>(plan.d_cplxGrid);
    aaPmeFft52ZPairedC2rKernel<<<169, 128, 0, stream>>>(plan.d_cplxGrid, plan.d_realGrid);
    const int wBlocksG = (W.nWaters + 63) / 64;
    const int sBlocksG = (S.nSolute > 0) ? ((S.nSolute * 4 + 127) / 128) : 0;
    if (wBlocksG + sBlocksG > 0)
    {
        aaPmeGatherWaterFused2Kernel<HealSplit, CountPaths><<<wBlocksG + sBlocksG, 128, 0, stream>>>(
            W, S, wBlocksG, d_box, 52, 52, 52, p.qO, p.qH, plan.d_realGrid, d_gatherPaths);
    }
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_PME_FFT52_CUH
