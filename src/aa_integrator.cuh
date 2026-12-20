// K5/K6 (VERA 0.3): fused leap-frog + SETTLE (water) and leap-frog + LINCS (solute), with the stock
// GROMACS 2026 (05a553da8a) operation order, so a GPU step matches stock to its own run-to-run spread.
// Design: docs/aa_k5_k7_design.md. ABI: src/aa_types.cuh (NOVA). Gates: docs/aa_verification_spec.md (LYRA).
// Track A only. Host-callable bodies (AA_HD) are unit-tested on the CPU against LYRA's FP64 oracle.
#ifndef GMX5X_AA_INTEGRATOR_CUH
#define GMX5X_AA_INTEGRATOR_CUH

#include "aa_types.cuh"

namespace gmx5x
{
namespace aa
{

// ------------------------------------------------------------------------------------------------ SETTLE parameters
// Mirrors settle.cpp:settleParameters() exactly: the inputs are the float ("real") topology values, the arithmetic
// is double where stock's is double and float where stock's is float (dOH * dOH is a real*real product there).
struct AaSettleParams
{
    float mO, mH;  // masses
    float wh;      // mH / (mO + 2 mH)
    float dOH, dHH;
    float ra, rb, rc;
    float irc2;    // 1 / dHH (stock's name)
};

inline AaSettleParams aaSettleParams(float mO, float mH, float dOH, float dHH)
{
    AaSettleParams p{};
    const double wohh = double(mO) + 2.0 * double(mH);
    p.mO              = mO;
    p.mH              = mH;
    p.wh              = float(double(mH) / wohh);
    p.dOH             = dOH;
    p.dHH             = dHH;
    const float  dOH2 = dOH * dOH;  // real * real in stock
    const double rc   = double(dHH) / 2.0;
    const double h    = std::sqrt(double(dOH2) - rc * rc);
    const double ra   = 2.0 * double(mH) * h / wohh;
    p.rb              = float(h - ra);
    p.rc              = float(rc);
    p.ra              = float(ra);
    p.irc2            = float(1.0 / double(dHH));
    return p;
}

// ------------------------------------------------------------------------------------------------ small vector math
AA_HD float3 aaSub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
AA_HD float3 aaAdd(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
AA_HD float3 aaScale(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
AA_HD float3 aaXyz(float4 a) { return make_float3(a.x, a.y, a.z); }

// rsqrt as stock calls it: CUDA rsqrtf() on the device (MUFU-based, <= 2 ULP), exact 1/sqrt on the host emulation.
AA_HD float aaStockRsqrt(float x)
{
#ifdef __CUDA_ARCH__
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

// Stock pbcDxAiuc for a rectangular box (pbc_aiuc_cuda.cuh): z, then y, then x, each with rintf.
AA_HD float3 aaPbcDxRect(float3 r1, float3 r2, float3 box, float3 invBox)
{
    float3      dr  = aaSub(r1, r2);
    const float shz = aaRintf(dr.z * invBox.z);
    dr.z            = fmaf(-shz, box.z, dr.z);
    const float shy = aaRintf(dr.y * invBox.y);
    dr.y            = fmaf(-shy, box.y, dr.y);
    const float shx = aaRintf(dr.x * invBox.x);
    dr.x            = fmaf(-shx, box.x, dr.x);
    return dr;
}

// ------------------------------------------------------------------------------------------------ SETTLE (one water)
// settle_gpu_internal.cu settleKernel body, statement for statement. x_* = positions before the update (reference
// geometry), xp_* = unconstrained positions in, constrained out; dx_* = applied corrections (for v and the virial).
// The 6 virial terms are stock's per-thread sm_threadVirial values (xx, xy, xz, yy, yz, zz), before the
// 0.5/(dt*dt) scale that stock applies after the reduction.
template<bool CalcVir>
AA_HD void aaSettleWater(const AaSettleParams& pars,
                         float3 box, float3 invBox,
                         float3 x_ow1, float3 x_hw2, float3 x_hw3,
                         float3& xprime_ow1, float3& xprime_hw2, float3& xprime_hw3,
                         float3& dxOw1, float3& dxHw2, float3& dxHw3,
                         float vir[6])
{
    constexpr float almost_zero = 1e-12f;
    const float3    dist21      = aaPbcDxRect(x_hw2, x_ow1, box, invBox);
    const float3    dist31      = aaPbcDxRect(x_hw3, x_ow1, box, invBox);
    const float3    doh2        = aaPbcDxRect(xprime_hw2, xprime_ow1, box, invBox);
    const float3    doh3        = aaPbcDxRect(xprime_hw3, xprime_ow1, box, invBox);

    const float3 a1 = aaScale(make_float3(-doh2.x - doh3.x, -doh2.y - doh3.y, -doh2.z - doh3.z), pars.wh);
    const float3 b1 = aaAdd(doh2, a1);
    const float3 c1 = aaAdd(doh3, a1);

    const float xakszd = dist21.y * dist31.z - dist21.z * dist31.y;
    const float yakszd = dist21.z * dist31.x - dist21.x * dist31.z;
    const float zakszd = dist21.x * dist31.y - dist21.y * dist31.x;
    const float xaksxd = a1.y * zakszd - a1.z * yakszd;
    const float yaksxd = a1.z * xakszd - a1.x * zakszd;
    const float zaksxd = a1.x * yakszd - a1.y * xakszd;
    const float xaksyd = yakszd * zaksxd - zakszd * yaksxd;
    const float yaksyd = zakszd * xaksxd - xakszd * zaksxd;
    const float zaksyd = xakszd * yaksxd - yakszd * xaksxd;

    const float axlng = aaStockRsqrt(xaksxd * xaksxd + yaksxd * yaksxd + zaksxd * zaksxd);
    const float aylng = aaStockRsqrt(xaksyd * xaksyd + yaksyd * yaksyd + zaksyd * zaksyd);
    const float azlng = aaStockRsqrt(xakszd * xakszd + yakszd * yakszd + zakszd * zakszd);

    float3 trns1, trns2, trns3;
    trns1.x = xaksxd * axlng;
    trns2.x = yaksxd * axlng;
    trns3.x = zaksxd * axlng;
    trns1.y = xaksyd * aylng;
    trns2.y = yaksyd * aylng;
    trns3.y = zaksyd * aylng;
    trns1.z = xakszd * azlng;
    trns2.z = yakszd * azlng;
    trns3.z = zakszd * azlng;

    float b0dx = trns1.x * dist21.x + trns2.x * dist21.y + trns3.x * dist21.z;
    float b0dy = trns1.y * dist21.x + trns2.y * dist21.y + trns3.y * dist21.z;
    float c0dx = trns1.x * dist31.x + trns2.x * dist31.y + trns3.x * dist31.z;
    float c0dy = trns1.y * dist31.x + trns2.y * dist31.y + trns3.y * dist31.z;

    const float a1d_z = trns1.z * a1.x + trns2.z * a1.y + trns3.z * a1.z;
    float3      b1d, c1d;
    b1d.x = trns1.x * b1.x + trns2.x * b1.y + trns3.x * b1.z;
    b1d.y = trns1.y * b1.x + trns2.y * b1.y + trns3.y * b1.z;
    b1d.z = trns1.z * b1.x + trns2.z * b1.y + trns3.z * b1.z;
    c1d.x = trns1.x * c1.x + trns2.x * c1.y + trns3.x * c1.z;
    c1d.y = trns1.y * c1.x + trns2.y * c1.y + trns3.y * c1.z;
    c1d.z = trns1.z * c1.x + trns2.z * c1.y + trns3.z * c1.z;

    const float sinphi = a1d_z * aaStockRsqrt(pars.ra * pars.ra);
    float       tmp2   = 1.0f - sinphi * sinphi;
    if (almost_zero > tmp2)
    {
        tmp2 = almost_zero;
    }
    const float tmp    = aaStockRsqrt(tmp2);
    const float cosphi = tmp2 * tmp;
    const float sinpsi = (b1d.z - c1d.z) * pars.irc2 * tmp;
    tmp2               = 1.0f - sinpsi * sinpsi;
    const float cospsi = tmp2 * aaStockRsqrt(tmp2);

    const float a2d_y = pars.ra * cosphi;
    const float b2d_x = -pars.rc * cospsi;
    const float t1    = -pars.rb * cosphi;
    const float t2    = pars.rc * sinpsi * sinphi;
    const float b2d_y = t1 - t2;
    const float c2d_y = t1 + t2;

    const float alpha  = b2d_x * (b0dx - c0dx) + b0dy * b2d_y + c0dy * c2d_y;
    const float beta   = b2d_x * (c0dy - b0dy) + b0dx * b2d_y + c0dx * c2d_y;
    const float gamma  = b0dx * b1d.y - b1d.x * b0dy + c0dx * c1d.y - c1d.x * c0dy;
    const float al2be2 = alpha * alpha + beta * beta;
    tmp2               = (al2be2 - gamma * gamma);
    const float sinthe = (alpha * gamma - beta * tmp2 * aaStockRsqrt(tmp2)) * aaStockRsqrt(al2be2 * al2be2);

    tmp2               = 1.0f - sinthe * sinthe;
    const float costhe = tmp2 * aaStockRsqrt(tmp2);

    float3 a3d, b3d, c3d;
    a3d.x = -a2d_y * sinthe;
    a3d.y = a2d_y * costhe;
    a3d.z = a1d_z;
    b3d.x = b2d_x * costhe - b2d_y * sinthe;
    b3d.y = b2d_x * sinthe + b2d_y * costhe;
    b3d.z = b1d.z;
    c3d.x = -b2d_x * costhe - c2d_y * sinthe;
    c3d.y = -b2d_x * sinthe + c2d_y * costhe;
    c3d.z = c1d.z;

    float3 a3, b3, c3;
    a3.x = trns1.x * a3d.x + trns1.y * a3d.y + trns1.z * a3d.z;
    a3.y = trns2.x * a3d.x + trns2.y * a3d.y + trns2.z * a3d.z;
    a3.z = trns3.x * a3d.x + trns3.y * a3d.y + trns3.z * a3d.z;
    b3.x = trns1.x * b3d.x + trns1.y * b3d.y + trns1.z * b3d.z;
    b3.y = trns2.x * b3d.x + trns2.y * b3d.y + trns2.z * b3d.z;
    b3.z = trns3.x * b3d.x + trns3.y * b3d.y + trns3.z * b3d.z;
    c3.x = trns1.x * c3d.x + trns1.y * c3d.y + trns1.z * c3d.z;
    c3.y = trns2.x * c3d.x + trns2.y * c3d.y + trns2.z * c3d.z;
    c3.z = trns3.x * c3d.x + trns3.y * c3d.y + trns3.z * c3d.z;

    dxOw1      = aaSub(a3, a1);
    dxHw2      = aaSub(b3, b1);
    dxHw3      = aaSub(c3, c1);
    xprime_ow1 = aaAdd(xprime_ow1, dxOw1);
    xprime_hw2 = aaAdd(xprime_hw2, dxHw2);
    xprime_hw3 = aaAdd(xprime_hw3, dxHw3);

    if (CalcVir)
    {
        const float3 mdb = aaScale(dxHw2, pars.mH);
        const float3 mdc = aaScale(dxHw3, pars.mH);
        const float3 mdo = aaAdd(aaAdd(aaScale(dxOw1, pars.mO), mdb), mdc);
        vir[0] = -(x_ow1.x * mdo.x + dist21.x * mdb.x + dist31.x * mdc.x);
        vir[1] = -(x_ow1.x * mdo.y + dist21.x * mdb.y + dist31.x * mdc.y);
        vir[2] = -(x_ow1.x * mdo.z + dist21.x * mdb.z + dist31.x * mdc.z);
        vir[3] = -(x_ow1.y * mdo.y + dist21.y * mdb.y + dist31.y * mdc.y);
        vir[4] = -(x_ow1.y * mdo.z + dist21.y * mdb.z + dist31.y * mdc.z);
        vir[5] = -(x_ow1.z * mdo.z + dist21.z * mdb.z + dist31.z * mdc.z);
    }
}

// ------------------------------------------------------------------------------------------------ leap-frog (one atom)
// leapfrog_gpu_internal.cu: x0 = x; v = lambda*v (if scaling); v += f*(im*dt); x += v*dt. FMAs are written
// explicitly, because that is what nvcc's default contraction makes of stock's source.
AA_HD void aaLeapFrogAtom(float3& x, float3& v, float3 f, float im, float dt, float lambda, bool scaleV)
{
    const float imdt = im * dt;
    if (scaleV)
    {
        v = aaScale(v, lambda);
    }
    v.x = fmaf(f.x, imdt, v.x);
    v.y = fmaf(f.y, imdt, v.y);
    v.z = fmaf(f.z, imdt, v.z);
    x.x = fmaf(v.x, dt, x.x);
    x.y = fmaf(v.y, dt, x.y);
    x.z = fmaf(v.z, dt, x.z);
}

// One complete water step on the host/device: update the three atoms, SETTLE, correct v (stock: v = dx*invdt + v).
// vcm is the pending linear COM velocity of the previous global step (stock subtracts it from v before this update).
template<bool CalcVir>
AA_HD void aaWaterStep(const AaSettleParams& sp,
                       float dt, float invdt, float invMO, float invMH,
                       float lambda, bool scaleV, float3 vcm, bool removeVcm,
                       float3 box, float3 invBox,
                       float3 xo[3], float3 v[3], const float3 f[3], float vir[6])
{
    float3 x0[3] = { xo[0], xo[1], xo[2] };
    for (int a = 0; a < 3; ++a)
    {
        if (removeVcm)
        {
            v[a] = aaSub(v[a], vcm);
        }
        aaLeapFrogAtom(xo[a], v[a], f[a], a == 0 ? invMO : invMH, dt, lambda, scaleV);
    }
    float3 d[3];
    aaSettleWater<CalcVir>(sp, box, invBox, x0[0], x0[1], x0[2], xo[0], xo[1], xo[2], d[0], d[1], d[2], vir);
    for (int a = 0; a < 3; ++a)
    {
        v[a].x = fmaf(d[a].x, invdt, v[a].x);
        v[a].y = fmaf(d[a].y, invdt, v[a].y);
        v[a].z = fmaf(d[a].z, invdt, v[a].z);
    }
}

// ------------------------------------------------------------------------------------------------ device kernels
// Per-step flags, decided on the device from the step counter (one captured graph serves every epoch).
struct AaStepFlags
{
    int scaleV;     // V-rescale lambda applies at this update: (step + nsttcouple - 1) % nsttcouple == 0
    int global;     // bGStat: accumulate the half-step KE tensor and the momentum of v(n+1/2)
    int calcVir;    // bCalcVir: accumulate the constraint virial
    int removeVcm;  // a COM velocity from the previous stopCM step is pending (subtract before the update)
};

// Device accumulators written by the fused update (double; zeroed by the coupling glue before a global step).
// ekin: (xx, yy, zz, xy, xz, yz) of sum 1/2 m v v (CouplingState::ekinAccum layout); vcm: (px, py, pz, M);
// virC: stock's unscaled constraint virial terms (xx, xy, xz, yy, yz, zz), scaled by 0.5f/(dt*dt) on finalize.
struct AaUpdateAccum
{
    double ekin[6];
    double vcm[4];
    double virC[6];
};

#ifdef __CUDACC__
AA_D double aaWarpSum(double v)
{
    for (int o = 16; o > 0; o >>= 1)
    {
        v += __shfl_down_sync(0xffffffffu, v, o);
    }
    return v;
}

// Block reduction of N doubles per thread into global accumulators (one atomic per value per block).
template<int N, int BlockSize>
AA_D void aaBlockReduceAdd(double (&val)[N], double* __restrict__ out)
{
    static_assert(BlockSize % 32 == 0 && BlockSize <= 1024, "block size");
    __shared__ double sm[N][BlockSize / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < N; ++k)
    {
        const double w = aaWarpSum(val[k]);
        if (lane == 0)
        {
            sm[k][warp] = w;
        }
    }
    __syncthreads();
    if (warp == 0)
    {
#pragma unroll
        for (int k = 0; k < N; ++k)
        {
            double w = (lane < BlockSize / 32) ? sm[k][lane] : 0.0;
            w        = aaWarpSum(w);
            if (lane == 0 && w != 0.0)
            {
                aaAtomicAddDouble(&out[k], w);
            }
        }
    }
}

// K5 water: one thread per rigid TIP3P water. Reads x, v, fNb + fPme; zeroes fNb (K5 owns it, NOVA 0054: the
// engine runs with zeroWaterNbBuffers = false after one zeroing before step 0); COM correction, lambda, leap-frog,
// SETTLE and the stock velocity correction; x and v written once; KE/momentum/virial on flagged steps only.
template<int BlockSize>
__global__ void __launch_bounds__(BlockSize)
        aaWaterUpdateSettleKernel(AaWaterArrays W,
                                  const AaSettleParams sp,
                                  const float dt,
                                  const float invdt,
                                  const float invMO,
                                  const float invMH,
                                  const AaBoxState* __restrict__ d_box,
                                  const float* __restrict__ d_lambda,
                                  const float* __restrict__ d_vcm,
                                  const AaStepFlags* __restrict__ d_flags,
                                  AaUpdateAccum* __restrict__ d_acc,
                                  const int zeroNb)
{
    const AaStepFlags fl  = *d_flags;
    const int         w   = blockIdx.x * BlockSize + threadIdx.x;
    const bool        act = w < W.nWaters;
    double            red[16];
#pragma unroll
    for (int k = 0; k < 16; ++k)
    {
        red[k] = 0.0;
    }
    if (act)
    {
        const float3 box    = d_box->box;
        const float3 invBox = d_box->invBox;
        float3       x[3]   = { aaXyz(W.wO[w]), aaXyz(W.wH1[w]), aaXyz(W.wH2[w]) };
        float3       v[3]   = { aaXyz(W.vO[w]), aaXyz(W.vH1[w]), aaXyz(W.vH2[w]) };
        const float3 f[3]   = { aaAdd(aaXyz(W.fNbO[w]), aaXyz(W.fPmeO[w])),
                                aaAdd(aaXyz(W.fNbH1[w]), aaXyz(W.fPmeH1[w])),
                                aaAdd(aaXyz(W.fNbH2[w]), aaXyz(W.fPmeH2[w])) };
        if (zeroNb)
        {
            const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            W.fNbO[w]      = z;
            W.fNbH1[w]     = z;
            W.fNbH2[w]     = z;
        }
        const float3 vcm = fl.removeVcm ? make_float3(d_vcm[0], d_vcm[1], d_vcm[2]) : make_float3(0.f, 0.f, 0.f);
        float        vir[6];
        if (fl.calcVir)
        {
            aaWaterStep<true>(sp, dt, invdt, invMO, invMH, d_lambda[0], fl.scaleV != 0, vcm, fl.removeVcm != 0,
                              box, invBox, x, v, f, vir);
#pragma unroll
            for (int k = 0; k < 6; ++k)
            {
                red[10 + k] = double(vir[k]);
            }
        }
        else
        {
            aaWaterStep<false>(sp, dt, invdt, invMO, invMH, d_lambda[0], fl.scaleV != 0, vcm, fl.removeVcm != 0,
                               box, invBox, x, v, f, vir);
        }
        const float wO = W.wO[w].w, wH1 = W.wH1[w].w, wH2 = W.wH2[w].w;  // keep the .w payload (cell key)
        W.wO[w]  = make_float4(x[0].x, x[0].y, x[0].z, wO);
        W.wH1[w] = make_float4(x[1].x, x[1].y, x[1].z, wH1);
        W.wH2[w] = make_float4(x[2].x, x[2].y, x[2].z, wH2);
        W.vO[w]  = make_float4(v[0].x, v[0].y, v[0].z, 0.f);
        W.vH1[w] = make_float4(v[1].x, v[1].y, v[1].z, 0.f);
        W.vH2[w] = make_float4(v[2].x, v[2].y, v[2].z, 0.f);
        if (fl.global)
        {
#pragma unroll
            for (int a = 0; a < 3; ++a)
            {
                const double m  = a == 0 ? double(sp.mO) : double(sp.mH);
                const double hm = 0.5 * m;
                const double vx = v[a].x, vy = v[a].y, vz = v[a].z;
                red[0] += hm * vx * vx;
                red[1] += hm * vy * vy;
                red[2] += hm * vz * vz;
                red[3] += hm * vx * vy;
                red[4] += hm * vx * vz;
                red[5] += hm * vy * vz;
                red[6] += m * vx;
                red[7] += m * vy;
                red[8] += m * vz;
                red[9] += m;
            }
        }
    }
    if (fl.global || fl.calcVir)  // uniform across the grid (one flags word per step)
    {
        aaBlockReduceAdd<16, BlockSize>(red, &d_acc->ekin[0]);
    }
}
#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_INTEGRATOR_CUH
