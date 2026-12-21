// Self-contained GPU device test for Track-A special functions + Parity-Balanced 8-Lane Half-List (NOVA 0.5).
// Verifies on real GPU hardware (ZERO -use_fast_math):
//   1. aaExpf(x) (= expf) across 500,000 float32 points in [-9.8, 0.0]: max ULP error <= 2 (spec §2).
//   2. aaRsqrtf(r^2) across 541k+ float32 r^2 in [0.0081, p.rc2) (incl. every ULP in last 2^17 ULPs below rc^2): max ULP <= 1.
//   3. aaEwaldDirectForceLut1536 & aaEwaldDirectForcePoly13 evaluated on GPU with REAL device aaRsqrtf:
//      verifies direct g(r^2) <= 1.0e-6 (spec §2) and reports total force error with real device aaRsqrtf.
//   4. Parity-Balanced 8-Lane Half-List vs Full-List on a 512-water periodic TIP3P box:
//      verifies symmetric parity ownership, load balance, missed_pairs == 0 audit on BOTH Full & Half,
//      and force/energy/virial agreement between Full and Half (both LUT1536 & Poly13).
// Prints JSON; exits 0 iff all checks pass.
//
// Build: nvcc -std=c++17 -O3 -arch=sm_89 -Isrc src/tests/aa_ewald_device_test.cu -o aa_ewald_device_test
#include "aa_types.cuh"
#include "aa_list.cuh"
#include "aa_water_nb.cuh"
#include "aa_water_quad_nb.cuh"
#include "aa_water_tile16_nb.cuh"
#include "aa_solute_nb.cuh"
#include "aa_list_audit.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace gmx5x::aa;

#define CHK(call)                                                                                \
    do                                                                                           \
    {                                                                                            \
        cudaError_t _e = (call);                                                                 \
        if (_e != cudaSuccess)                                                                   \
        {                                                                                        \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

__global__ void evalExpKernel(const float* __restrict__ xs, float* __restrict__ out, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = aaExpf(xs[i]);
}

__global__ void evalEwaldDeviceKernel(
    const float* __restrict__  r2s,
    int                        n,
    float                      lutScale,
    float                      cubicScale,
    const float* __restrict__  d_lut,
    const float4* __restrict__ d_c64,
    AaEwaldPoly13              poly13,
    float* __restrict__        outInvR,
    float* __restrict__        outFLut,
    float* __restrict__        outFPoly,
    float* __restrict__        outFC64,
    float* __restrict__        outGLut,
    float* __restrict__        outGPoly,
    float* __restrict__        outGC64)
{
    __shared__ float  s_g[kEwaldLutSize];
    __shared__ float4 s_c[kEwaldCubicN];
    for (int k = threadIdx.x; k < kEwaldLutSize; k += blockDim.x) s_g[k] = d_lut[k];
    for (int k = threadIdx.x; k < kEwaldCubicN;  k += blockDim.x) s_c[k] = d_c64[k];
    __syncthreads();

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float r2   = r2s[i];
    const float invR = aaRsqrtf(r2);
    outInvR[i]  = invR;
    outFLut[i]  = aaEwaldDirectForceLut1536(r2, invR, lutScale, s_g);
    outFPoly[i] = aaEwaldDirectForcePoly13(r2, invR, poly13);
    outFC64[i]  = aaEwaldDirectForceCubic64(r2, invR, cubicScale, s_c);

    // Direct device g(r^2) without invR^3 cancellation
    const float pos = fminf(r2 * lutScale, float(kEwaldLutN));
    const float fl  = floorf(pos);
    const int   idx = __float2int_rz(fl);
    const float tL  = pos - fl;
    outGLut[i] = fmaf(s_g[idx + 1] - s_g[idx], tL, s_g[idx]);

    const float posC = r2 * cubicScale;
    const int   idxC = min(__float2int_rz(floorf(posC)), kEwaldCubicN - 1);
    const float tC   = posC - __int2float_rn(idxC);
    const float4 cc  = s_c[idxC];
    outGC64[i] = fmaf(fmaf(fmaf(cc.w, tC, cc.z), tC, cc.y), tC, cc.x);

    const float t = fmaf(r2, poly13.scale2OverRc2, -1.0f);
    float g = poly13.c[13];
    g = fmaf(g, t, poly13.c[12]); g = fmaf(g, t, poly13.c[11]); g = fmaf(g, t, poly13.c[10]);
    g = fmaf(g, t, poly13.c[9]);  g = fmaf(g, t, poly13.c[8]);  g = fmaf(g, t, poly13.c[7]);
    g = fmaf(g, t, poly13.c[6]);  g = fmaf(g, t, poly13.c[5]);  g = fmaf(g, t, poly13.c[4]);
    g = fmaf(g, t, poly13.c[3]);  g = fmaf(g, t, poly13.c[2]);  g = fmaf(g, t, poly13.c[1]);
    g = fmaf(g, t, poly13.c[0]);
    outGPoly[i] = g;
}

static int64_t ulpDistFloat(float a, float b)
{
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, sizeof(int32_t));
    std::memcpy(&ib, &b, sizeof(int32_t));
    if (ia < 0) ia = int32_t(0x80000000U - uint32_t(ia));
    if (ib < 0) ib = int32_t(0x80000000U - uint32_t(ib));
    return std::llabs(int64_t(ia) - int64_t(ib));
}

// Exact host IEEE FP64 reference for the 512-water periodic TIP3P box (exact std::erfc, Force-Switch LJ, intra-water excl).
// Shared host FP64 Force-Switch LJ helper (single source of truth for ALL FP64 references, LYRA 1754 §7.1!).
// Exact GROMACS Force-Switch: V_p(r) = r^-p - (A_p/3) s^3 - (B_p/4) s^4 - C_p,
//   -dV_p/dr = p * r^(-p-1) + A_p * s^2 + B_p * s^3  (vanishes at r = rc!),
//   so f_lj / r = c12 * (12 r^-14 + (A12 s^2 + B12 s^3)/r) - c6 * (6 r^-8 + (A6 s^2 + B6 s^3)/r).
static void aaEvalForceSwitchLjFp64(
    double                 r,
    double                 c6,
    double                 c12,
    const AaPhysicsParams& p,
    double&                fOverROut,
    double&                vOut)
{
    const double invR  = 1.0 / r;
    const double invR2 = invR * invR;
    const double invR6 = invR2 * invR2 * invR2;
    const double invR12 = invR6 * invR6;
    double d6  = 6.0 * invR6 * invR2;
    double d12 = 12.0 * invR12 * invR2;
    double v6  = invR6 - double(p.fsC6);
    double v12 = invR12 - double(p.fsC12);
    if (p.useForceSwitch && r > double(p.rvdwSwitch))
    {
        const double s = r - double(p.rvdwSwitch), s2 = s * s, s3 = s2 * s, s4 = s2 * s2;
        d6  += (double(p.fsA6)  * s2 + double(p.fsB6)  * s3) * invR;
        d12 += (double(p.fsA12) * s2 + double(p.fsB12) * s3) * invR;
        v6  -= (double(p.fsA6)  / 3.0) * s3 + (double(p.fsB6)  / 4.0) * s4;
        v12 -= (double(p.fsA12) / 3.0) * s3 + (double(p.fsB12) / 4.0) * s4;
    }
    fOverROut = c12 * d12 - c6 * d6;
    vOut      = c12 * v12 - c6 * v6;
}

// Exact host-FP64 Order-4 B-spline Smooth PME reference (separable 3x1D exact FP64 DFT on N^3 grid, LYRA 1754 §7.2!).
static void computeSpmeRefFp64(
    const std::vector<float4>& wO,
    const std::vector<float4>& wH1,
    const std::vector<float4>& wH2,
    const std::vector<float4>& solXQ,
    double                     L,
    int                        N,
    const AaPhysicsParams&     p,
    std::vector<double>&       fWatOut,
    std::vector<double>&       fSolOut,
    double&                    eRecipOut,
    double                     virOut[6])
{
    const int nW   = int(wO.size());
    const int nSol = int(solXQ.size());
    const int NzC  = N / 2 + 1;
    const double invL = 1.0 / L;
    fWatOut.assign(size_t(nW) * 9, 0.0);
    fSolOut.assign(size_t(nSol) * 3, 0.0);
    eRecipOut = 0.0;
    for (int c = 0; c < 6; ++c) virOut[c] = 0.0;

    auto gridCoord64 = [&](double x, int& g, double& f) {
        double s = x * invL;
        s -= std::floor(s);
        double u = s * double(N);
        if (u >= double(N)) u -= double(N);
        if (u < 0.0) u += double(N);
        g = int(std::floor(u));
        if (g >= N) g -= N;
        if (g < 0) g += N;
        f = u - double(g);
    };
    auto bspline64 = [&](double f, double w[4], double dw[4]) {
        const double omf = 1.0 - f, f2 = f * f, omf2 = omf * omf;
        const double inv6 = 1.0 / 6.0;
        w[0]  = inv6 * omf2 * omf;
        w[1]  = inv6 * ((3.0 * f - 6.0) * f2 + 4.0);
        w[2]  = inv6 * ((-3.0 * f + 3.0) * f2 + 3.0 * f + 1.0);
        w[3]  = inv6 * f2 * f;
        dw[0] = -0.5 * omf2;
        dw[1] =  0.5 * (3.0 * f2 - 4.0 * f);
        dw[2] =  0.5 * (-3.0 * f2 + 2.0 * f + 1.0);
        dw[3] =  0.5 * f2;
    };

    std::vector<double> grid(size_t(N) * N * N, 0.0);
    auto spreadAtom = [&](double x, double y, double z, double q) {
        if (q == 0.0) return;
        int gx, gy, gz; double fx, fy, fz;
        gridCoord64(x, gx, fx); gridCoord64(y, gy, fy); gridCoord64(z, gz, fz);
        double wx[4], dwx[4], wy[4], dwy[4], wz[4], dwz[4];
        bspline64(fx, wx, dwx); bspline64(fy, wy, dwy); bspline64(fz, wz, dwz);
        for (int kx = 0; kx < 4; ++kx)
        {
            const int ix = (gx + kx) % N;
            for (int ky = 0; ky < 4; ++ky)
            {
                const int iy = (gy + ky) % N;
                const size_t row = (size_t(ix) * N + iy) * N;
                const double qxy = q * wx[kx] * wy[ky];
                for (int kz = 0; kz < 4; ++kz) grid[row + ((gz + kz) % N)] += qxy * wz[kz];
            }
        }
    };
    for (int w = 0; w < nW; ++w)
    {
        spreadAtom(wO[w].x,  wO[w].y,  wO[w].z,  double(p.qO));
        spreadAtom(wH1[w].x, wH1[w].y, wH1[w].z, double(p.qH));
        spreadAtom(wH2[w].x, wH2[w].y, wH2[w].z, double(p.qH));
    }
    for (int s = 0; s < nSol; ++s) spreadAtom(solXQ[s].x, solXQ[s].y, solXQ[s].z, double(solXQ[s].w));

    // Precompute 1D DFT trig table (N x N)
    std::vector<double> cosT(size_t(N) * N), sinT(size_t(N) * N);
    for (int k = 0; k < N; ++k)
    {
        for (int n = 0; n < N; ++n)
        {
            const double ang = kTwoPi * double(k * n) / double(N);
            cosT[size_t(k) * N + n] = std::cos(ang);
            sinT[size_t(k) * N + n] = std::sin(ang);
        }
    }

    const size_t cSize = size_t(N) * N * NzC;
    std::vector<double> aRe(cSize, 0.0), aIm(cSize, 0.0), bRe(cSize, 0.0), bIm(cSize, 0.0);

    // Forward 1D Z (real -> half-complex)
    for (int ix = 0; ix < N; ++ix)
        for (int iy = 0; iy < N; ++iy)
        {
            const double* src = &grid[(size_t(ix) * N + iy) * N];
            const size_t dstB = (size_t(ix) * N + iy) * NzC;
            for (int kz = 0; kz < NzC; ++kz)
            {
                const double* cRow = &cosT[size_t(kz) * N];
                const double* sRow = &sinT[size_t(kz) * N];
                double re = 0.0, im = 0.0;
                for (int iz = 0; iz < N; ++iz) { re += src[iz] * cRow[iz]; im -= src[iz] * sRow[iz]; }
                aRe[dstB + kz] = re; aIm[dstB + kz] = im;
            }
        }
    // Forward 1D Y
    for (int ix = 0; ix < N; ++ix)
        for (int ky = 0; ky < N; ++ky)
        {
            const double* cRow = &cosT[size_t(ky) * N];
            const double* sRow = &sinT[size_t(ky) * N];
            const size_t dstB = (size_t(ix) * N + ky) * NzC;
            for (int kz = 0; kz < NzC; ++kz)
            {
                double re = 0.0, im = 0.0;
                for (int iy = 0; iy < N; ++iy)
                {
                    const size_t si = (size_t(ix) * N + iy) * NzC + kz;
                    re += aRe[si] * cRow[iy] + aIm[si] * sRow[iy];
                    im += aIm[si] * cRow[iy] - aRe[si] * sRow[iy];
                }
                bRe[dstB + kz] = re; bIm[dstB + kz] = im;
            }
        }
    // Forward 1D X
    for (int kx = 0; kx < N; ++kx)
    {
        const double* cRow = &cosT[size_t(kx) * N];
        const double* sRow = &sinT[size_t(kx) * N];
        for (int ky = 0; ky < N; ++ky)
        {
            const size_t dstB = (size_t(kx) * N + ky) * NzC;
            for (int kz = 0; kz < NzC; ++kz)
            {
                double re = 0.0, im = 0.0;
                for (int ix = 0; ix < N; ++ix)
                {
                    const size_t si = (size_t(ix) * N + ky) * NzC + kz;
                    re += bRe[si] * cRow[ix] + bIm[si] * sRow[ix];
                    im += bIm[si] * cRow[ix] - bRe[si] * sRow[ix];
                }
                aRe[dstB + kz] = re; aIm[dstB + kz] = im;
            }
        }
    }

    // Reciprocal Green's function solve + exact Parseval E_recip & virial
    std::vector<double> mod(N);
    for (int m = 0; m < N; ++m) mod[m] = aaOrder4BSplineModSq(m, N);
    const double vol = L * L * L;
    const double beta64 = double(p.ewaldBeta);
    const double pi2OverBeta2 = (kPi * kPi) / (beta64 * beta64);
    const double pref = double(p.fc) / (kPi * vol);
    for (int mx = 0; mx < N; ++mx)
    {
        const int kx = (mx <= (N >> 1)) ? mx : (mx - N);
        const double rmx = double(kx) * invL;
        for (int my = 0; my < N; ++my)
        {
            const int ky = (my <= (N >> 1)) ? my : (my - N);
            const double rmy = double(ky) * invL;
            const size_t row = (size_t(mx) * N + my) * NzC;
            for (int mz = 0; mz < NzC; ++mz)
            {
                if (mx == 0 && my == 0 && mz == 0) { aRe[row] = 0.0; aIm[row] = 0.0; continue; }
                const double rmz = double(mz) * invL;
                const double m2  = rmx*rmx + rmy*rmy + rmz*rmz;
                const double eterm = pref * (mod[mx] * mod[my] * mod[mz]) * std::exp(-pi2OverBeta2 * m2) / m2;
                const double mult  = (mz == 0 || ((N & 1) == 0 && mz == (N >> 1))) ? 1.0 : 2.0;
                const double q2    = aRe[row + mz]*aRe[row + mz] + aIm[row + mz]*aIm[row + mz];
                const double e_m   = 0.5 * mult * eterm * q2;
                eRecipOut += e_m;
                const double fac = (1.0 / m2) + pi2OverBeta2;
                virOut[0] += e_m * (-0.5 + rmx * rmx * fac);
                virOut[1] += e_m * (-0.5 + rmy * rmy * fac);
                virOut[2] += e_m * (-0.5 + rmz * rmz * fac);
                virOut[3] += e_m * (rmx * rmy * fac);
                virOut[4] += e_m * (rmx * rmz * fac);
                virOut[5] += e_m * (rmy * rmz * fac);
                aRe[row + mz] *= eterm;
                aIm[row + mz] *= eterm;
            }
        }
    }

    // Inverse 1D X (unnormalized, +i sign)
    for (int ix = 0; ix < N; ++ix)
    {
        const double* cRow = &cosT[size_t(ix) * N];
        const double* sRow = &sinT[size_t(ix) * N];
        for (int my = 0; my < N; ++my)
        {
            const size_t dstB = (size_t(ix) * N + my) * NzC;
            for (int mz = 0; mz < NzC; ++mz)
            {
                double re = 0.0, im = 0.0;
                for (int mx = 0; mx < N; ++mx)
                {
                    const size_t si = (size_t(mx) * N + my) * NzC + mz;
                    re += aRe[si] * cRow[mx] - aIm[si] * sRow[mx];
                    im += aIm[si] * cRow[mx] + aRe[si] * sRow[mx];
                }
                bRe[dstB + mz] = re; bIm[dstB + mz] = im;
            }
        }
    }
    // Inverse 1D Y
    for (int ix = 0; ix < N; ++ix)
        for (int iy = 0; iy < N; ++iy)
        {
            const double* cRow = &cosT[size_t(iy) * N];
            const double* sRow = &sinT[size_t(iy) * N];
            const size_t dstB = (size_t(ix) * N + iy) * NzC;
            for (int mz = 0; mz < NzC; ++mz)
            {
                double re = 0.0, im = 0.0;
                for (int my = 0; my < N; ++my)
                {
                    const size_t si = (size_t(ix) * N + my) * NzC + mz;
                    re += bRe[si] * cRow[my] - bIm[si] * sRow[my];
                    im += bIm[si] * cRow[my] + bRe[si] * sRow[my];
                }
                aRe[dstB + mz] = re; aIm[dstB + mz] = im;
            }
        }
    // Inverse 1D Z (half-complex Hermitian -> real grid)
    for (int ix = 0; ix < N; ++ix)
        for (int iy = 0; iy < N; ++iy)
        {
            const size_t srcB = (size_t(ix) * N + iy) * NzC;
            double* dst = &grid[(size_t(ix) * N + iy) * N];
            for (int iz = 0; iz < N; ++iz)
            {
                const double* cRow = &cosT[size_t(iz) * N];
                const double* sRow = &sinT[size_t(iz) * N];
                double val = 0.0;
                for (int mz = 0; mz < NzC; ++mz)
                {
                    const double mult = (mz == 0 || ((N & 1) == 0 && mz == (N >> 1))) ? 1.0 : 2.0;
                    val += mult * (aRe[srcB + mz] * cRow[mz] - aIm[srcB + mz] * sRow[mz]);
                }
                dst[iz] = val;
            }
        }

    auto gatherAtom = [&](double x, double y, double z, double q, double* fDst) {
        if (q == 0.0) return;
        int gx, gy, gz; double fx, fy, fz;
        gridCoord64(x, gx, fx); gridCoord64(y, gy, fy); gridCoord64(z, gz, fz);
        double wx[4], dwx[4], wy[4], dwy[4], wz[4], dwz[4];
        bspline64(fx, wx, dwx); bspline64(fy, wy, dwy); bspline64(fz, wz, dwz);
        double gxS = 0.0, gyS = 0.0, gzS = 0.0;
        for (int kx = 0; kx < 4; ++kx)
        {
            const int ix = (gx + kx) % N;
            for (int ky = 0; ky < 4; ++ky)
            {
                const int iy = (gy + ky) % N;
                const size_t row = (size_t(ix) * N + iy) * N;
                double zV = 0.0, zDz = 0.0;
                for (int kz = 0; kz < 4; ++kz)
                {
                    const double phi = grid[row + ((gz + kz) % N)];
                    zV  += wz[kz]  * phi;
                    zDz += dwz[kz] * phi;
                }
                gxS += dwx[kx] * wy[ky]  * zV;
                gyS += wx[kx]  * dwy[ky] * zV;
                gzS += wx[kx]  * wy[ky]  * zDz;
            }
        }
        const double sc = -q * double(N) * invL;
        fDst[0] = sc * gxS; fDst[1] = sc * gyS; fDst[2] = sc * gzS;
    };
    for (int w = 0; w < nW; ++w)
    {
        gatherAtom(wO[w].x,  wO[w].y,  wO[w].z,  double(p.qO), &fWatOut[size_t(w) * 9 + 0]);
        gatherAtom(wH1[w].x, wH1[w].y, wH1[w].z, double(p.qH), &fWatOut[size_t(w) * 9 + 3]);
        gatherAtom(wH2[w].x, wH2[w].y, wH2[w].z, double(p.qH), &fWatOut[size_t(w) * 9 + 6]);
    }
    for (int s = 0; s < nSol; ++s) gatherAtom(solXQ[s].x, solXQ[s].y, solXQ[s].z, double(solXQ[s].w), &fSolOut[size_t(s) * 3]);
}

static void computeWaterWaterRefFp64(
    const std::vector<float4>& wO,
    const std::vector<float4>& wH1,
    const std::vector<float4>& wH2,
    const AaBoxState&          hBox,
    const AaPhysicsParams&     p,
    std::vector<double>&       fOut,
    double&                    eTotOut,
    double                     virOut[6])
{
    const int nW = int(wO.size());
    fOut.assign(size_t(nW) * 9, 0.0);
    double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    for (int c = 0; c < 6; ++c) virOut[c] = 0.0;

    const double bx = double(hBox.box.x), by = double(hBox.box.y), bz = double(hBox.box.z);
    const double ibx = 1.0 / bx, iby = 1.0 / by, ibz = 1.0 / bz;
    const double rc  = double(p.rc), rc2 = rc * rc;
    const double rsw = double(p.rvdwSwitch);
    const double beta = double(p.ewaldBeta), beta2 = beta * beta;
    const double twoBetaOverSqrtPi = (2.0 / std::sqrt(kPi)) * beta;
    const double shift = std::erfc(beta * rc) / rc;
    const double fc    = double(p.fc);
    const double fcQOO = fc * double(p.qO) * double(p.qO);
    const double fcQOH = fc * double(p.qO) * double(p.qH);
    const double fcQHH = fc * double(p.qH) * double(p.qH);
    const double c6OO  = double(p.c6OO), c12OO = double(p.c12OO);
    const double a6 = double(p.fsA6), b6 = double(p.fsB6), c6s = double(p.fsC6);
    const double a12 = double(p.fsA12), b12 = double(p.fsB12), c12s = double(p.fsC12);

    auto addCoul = [&](double ax, double ay, double az, double px, double py, double pz, double fcQ,
                       double* fa, double* fb) {
        const double dx = ax - px, dy = ay - py, dz = az - pz;
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= rc2) return;
        const double r = std::sqrt(r2), invR = 1.0 / r, invR2 = invR * invR;
        const double br = beta * r;
        const double erfcBr = std::erfc(br);
        const double expM = std::exp(-beta2 * r2);
        const double fC = fcQ * (erfcBr * invR + twoBetaOverSqrtPi * expM) * invR2;
        eCoul += fcQ * (erfcBr * invR - shift);
        const double fx = fC * dx, fy = fC * dy, fz = fC * dz;
        fa[0] += fx; fa[1] += fy; fa[2] += fz;
        fb[0] -= fx; fb[1] -= fy; fb[2] -= fz;
        virOut[0] += -0.5 * dx * fx; virOut[1] += -0.5 * dy * fy; virOut[2] += -0.5 * dz * fz;
        virOut[3] += -0.5 * dx * fy; virOut[4] += -0.5 * dx * fz; virOut[5] += -0.5 * dy * fz;
    };

    for (int i = 0; i < nW; ++i)
    {
        const double oix = double(wO[i].x),  oiy = double(wO[i].y),  oiz = double(wO[i].z);
        const double h1ix = double(wH1[i].x), h1iy = double(wH1[i].y), h1iz = double(wH1[i].z);
        const double h2ix = double(wH2[i].x), h2iy = double(wH2[i].y), h2iz = double(wH2[i].z);
        double* fiO  = &fOut[i * 9 + 0];
        double* fiH1 = &fOut[i * 9 + 3];
        double* fiH2 = &fOut[i * 9 + 6];

        // Intra-water Ewald exclusions
        auto addExcl = [&](double ax, double ay, double az, double px, double py, double pz, double fcQ,
                           double* fa, double* fb) {
            double dx = ax - px, dy = ay - py, dz = az - pz;
            dx -= std::nearbyint(dx * ibx) * bx;
            dy -= std::nearbyint(dy * iby) * by;
            dz -= std::nearbyint(dz * ibz) * bz;
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double r = std::sqrt(r2), invR = 1.0 / r, invR2 = invR * invR;
            const double br = beta * r;
            const double erfBr = std::erf(br);
            const double expM = std::exp(-beta2 * r2);
            const double fE = -fcQ * (erfBr * invR - twoBetaOverSqrtPi * expM) * invR2;
            eExcl += -fcQ * (erfBr * invR);
            const double fx = fE * dx, fy = fE * dy, fz = fE * dz;
            fa[0] += fx; fa[1] += fy; fa[2] += fz;
            fb[0] -= fx; fb[1] -= fy; fb[2] -= fz;
            virOut[0] += -0.5 * dx * fx; virOut[1] += -0.5 * dy * fy; virOut[2] += -0.5 * dz * fz;
            virOut[3] += -0.5 * dx * fy; virOut[4] += -0.5 * dx * fz; virOut[5] += -0.5 * dy * fz;
        };
        addExcl(oix, oiy, oiz, h1ix, h1iy, h1iz, fcQOH, fiO, fiH1);
        addExcl(oix, oiy, oiz, h2ix, h2iy, h2iz, fcQOH, fiO, fiH2);
        addExcl(h1ix, h1iy, h1iz, h2ix, h2iy, h2iz, fcQHH, fiH1, fiH2);

        for (int j = i + 1; j < nW; ++j)
        {
            const double ojx = double(wO[j].x), ojy = double(wO[j].y), ojz = double(wO[j].z);
            const double sx = std::nearbyint((oix - ojx) * ibx) * bx;
            const double sy = std::nearbyint((oiy - ojy) * iby) * by;
            const double sz = std::nearbyint((oiz - ojz) * ibz) * bz;
            const double oisx = oix - sx, oisy = oiy - sy, oisz = oiz - sz;
            const double dxOO = oisx - ojx, dyOO = oisy - ojy, dzOO = oisz - ojz;
            const double r2OO = dxOO * dxOO + dyOO * dyOO + dzOO * dzOO;
            if (r2OO >= double(p.rOO_cut2)) continue;

            const double h1isx = h1ix - sx, h1isy = h1iy - sy, h1isz = h1iz - sz;
            const double h2isx = h2ix - sx, h2isy = h2iy - sy, h2isz = h2iz - sz;
            const double h1jx = double(wH1[j].x), h1jy = double(wH1[j].y), h1jz = double(wH1[j].z);
            const double h2jx = double(wH2[j].x), h2jy = double(wH2[j].y), h2jz = double(wH2[j].z);
            double* fjO  = &fOut[j * 9 + 0];
            double* fjH1 = &fOut[j * 9 + 3];
            double* fjH2 = &fOut[j * 9 + 6];

            if (r2OO < rc2)
            {
                const double r = std::sqrt(r2OO);
                double fLj = 0.0, vLj = 0.0;
                aaEvalForceSwitchLjFp64(r, c6OO, c12OO, p, fLj, vLj);
                eLj += vLj;
                const double fx = fLj * dxOO, fy = fLj * dyOO, fz = fLj * dzOO;
                fiO[0] += fx; fiO[1] += fy; fiO[2] += fz;
                fjO[0] -= fx; fjO[1] -= fy; fjO[2] -= fz;
                virOut[0] += -0.5 * dxOO * fx; virOut[1] += -0.5 * dyOO * fy; virOut[2] += -0.5 * dzOO * fz;
                virOut[3] += -0.5 * dxOO * fy; virOut[4] += -0.5 * dxOO * fz; virOut[5] += -0.5 * dyOO * fz;
                addCoul(oisx, oisy, oisz, ojx, ojy, ojz, fcQOO, fiO, fjO);
            }
            addCoul(oisx, oisy, oisz, h1jx, h1jy, h1jz, fcQOH, fiO, fjH1);
            addCoul(oisx, oisy, oisz, h2jx, h2jy, h2jz, fcQOH, fiO, fjH2);
            addCoul(h1isx, h1isy, h1isz, ojx, ojy, ojz, fcQOH, fiH1, fjO);
            addCoul(h2isx, h2isy, h2isz, ojx, ojy, ojz, fcQOH, fiH2, fjO);
            addCoul(h1isx, h1isy, h1isz, h1jx, h1jy, h1jz, fcQHH, fiH1, fjH1);
            addCoul(h1isx, h1isy, h1isz, h2jx, h2jy, h2jz, fcQHH, fiH1, fjH2);
            addCoul(h2isx, h2isy, h2isz, h1jx, h1jy, h1jz, fcQHH, fiH2, fjH1);
            addCoul(h2isx, h2isy, h2isz, h2jx, h2jy, h2jz, fcQHH, fiH2, fjH2);
        }
    }
    eTotOut = eLj + eCoul + eExcl;
}

int main()
{
    const AaPhysicsParams p = makeDefaultDdaoParams();
    const double betaD = double(p.ewaldBeta);
    const double rcD   = double(p.rc);

    // 1. Exhaustive aaExpf check over [-9.8, 0.0]
    const int nExp = 500000;
    std::vector<float> hExpX(nExp), hExpY(nExp);
    for (int i = 0; i < nExp; ++i)
    {
        hExpX[i] = float(-9.8 * double(i) / double(nExp - 1));
    }
    float *dExpX = nullptr, *dExpY = nullptr;
    CHK(cudaMalloc(&dExpX, size_t(nExp) * sizeof(float)));
    CHK(cudaMalloc(&dExpY, size_t(nExp) * sizeof(float)));
    CHK(cudaMemcpy(dExpX, hExpX.data(), size_t(nExp) * sizeof(float), cudaMemcpyHostToDevice));
    evalExpKernel<<<(nExp + 255) / 256, 256>>>(dExpX, dExpY, nExp);
    CHK(cudaMemcpy(hExpY.data(), dExpY, size_t(nExp) * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(dExpX); cudaFree(dExpY);

    int64_t maxExpUlp = 0;
    double  maxExpRel = 0.0;
    for (int i = 0; i < nExp; ++i)
    {
        const double refD = std::exp(double(hExpX[i]));
        const float  refF = float(refD);
        const int64_t u   = ulpDistFloat(hExpY[i], refF);
        const double rel  = std::abs(double(hExpY[i]) - refD) / refD;
        if (u > maxExpUlp) maxExpUlp = u;
        if (rel > maxExpRel) maxExpRel = rel;
    }

    // 2. Exhaustive device aaRsqrtf + LUT1536 + Poly13 over [0.0081, p.rc2) + last 2^17 ULPs below p.rc2
    std::vector<float> hR2;
    hR2.reserve(550000);
    for (int i = 0; i < 400000; ++i)
    {
        const double r = 0.09 + (rcD - 0.09) * (double(i) / 400000.0);
        const float r2 = float(r * r);
        if (r2 < p.rc2) hR2.push_back(r2);
    }
    {
        float cur = std::nextafter(p.rc2, 0.0f);
        for (int u = 0; u < (1 << 17); ++u)
        {
            hR2.push_back(cur);
            cur = std::nextafter(cur, 0.0f);
        }
    }
    const int nR2 = int(hR2.size());

    float hLut[kEwaldLutSize];
    aaBuildEwaldGLutHost(hLut, betaD, rcD);
    float4 hC64[kEwaldCubicN];
    aaBuildEwaldCubic64Host(hC64, betaD, rcD);
    const AaEwaldPoly13 poly13 = aaBuildEwaldPoly13Host(betaD, rcD);
    const float lutScale   = float(kEwaldLutN) / p.rc2;
    const float cubicScale = float(kEwaldCubicN) / p.rc2;

    float *dR2 = nullptr, *dLut = nullptr, *dInvR = nullptr, *dFL = nullptr, *dFP = nullptr, *dFC = nullptr, *dGL = nullptr, *dGP = nullptr, *dGC = nullptr;
    float4* dC64 = nullptr;
    CHK(cudaMalloc(&dR2,   size_t(nR2) * sizeof(float)));
    CHK(cudaMalloc(&dLut,  size_t(kEwaldLutSize) * sizeof(float)));
    CHK(cudaMalloc(&dC64,  size_t(kEwaldCubicN) * sizeof(float4)));
    CHK(cudaMalloc(&dInvR, size_t(nR2) * sizeof(float)));
    CHK(cudaMalloc(&dFL,   size_t(nR2) * sizeof(float)));
    CHK(cudaMalloc(&dFP,   size_t(nR2) * sizeof(float)));
    CHK(cudaMalloc(&dFC,   size_t(nR2) * sizeof(float)));
    CHK(cudaMalloc(&dGL,   size_t(nR2) * sizeof(float)));
    CHK(cudaMalloc(&dGP,   size_t(nR2) * sizeof(float)));
    CHK(cudaMalloc(&dGC,   size_t(nR2) * sizeof(float)));
    CHK(cudaMemcpy(dR2,  hR2.data(), size_t(nR2) * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(dLut, hLut,       size_t(kEwaldLutSize) * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(dC64, hC64,       size_t(kEwaldCubicN) * sizeof(float4), cudaMemcpyHostToDevice));

    evalEwaldDeviceKernel<<<(nR2 + 255) / 256, 256>>>(dR2, nR2, lutScale, cubicScale, dLut, dC64, poly13, dInvR, dFL, dFP, dFC, dGL, dGP, dGC);
    std::vector<float> hInvR(nR2), hFL(nR2), hFP(nR2), hFC(nR2), hGL(nR2), hGP(nR2), hGC(nR2);
    CHK(cudaMemcpy(hInvR.data(), dInvR, size_t(nR2) * sizeof(float), cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(hFL.data(),   dFL,   size_t(nR2) * sizeof(float), cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(hFP.data(),   dFP,   size_t(nR2) * sizeof(float), cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(hFC.data(),   dFC,   size_t(nR2) * sizeof(float), cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(hGL.data(),   dGL,   size_t(nR2) * sizeof(float), cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(hGP.data(),   dGP,   size_t(nR2) * sizeof(float), cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(hGC.data(),   dGC,   size_t(nR2) * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(dR2); cudaFree(dInvR); cudaFree(dFL); cudaFree(dFP); cudaFree(dFC); cudaFree(dGL); cudaFree(dGP); cudaFree(dGC);

    int64_t maxRsqrtUlp = 0;
    double maxDgLut = 0.0, maxDfLut = 0.0, maxDgPoly = 0.0, maxDfPoly = 0.0, maxDgC64 = 0.0, maxDfC64 = 0.0;
    for (int i = 0; i < nR2; ++i)
    {
        const double r2   = double(hR2[i]);
        const double r    = std::sqrt(r2);
        const double r3   = r2 * r;
        const float invRef = float(1.0 / r);
        const int64_t uR  = ulpDistFloat(hInvR[i], invRef);
        if (uR > maxRsqrtUlp) maxRsqrtUlp = uR;

        const double gRef = aaEwaldGExactFp64(r2, betaD);
        const double fRef = (1.0 / r3) - gRef;
        maxDgLut  = std::max(maxDgLut,  std::abs(double(hGL[i]) - gRef) * r3);
        maxDfLut  = std::max(maxDfLut,  std::abs(double(hFL[i]) - fRef) * r3);
        maxDgPoly = std::max(maxDgPoly, std::abs(double(hGP[i]) - gRef) * r3);
        maxDfPoly = std::max(maxDfPoly, std::abs(double(hFP[i]) - fRef) * r3);
        maxDgC64  = std::max(maxDgC64,  std::abs(double(hGC[i]) - gRef) * r3);
        maxDfC64  = std::max(maxDfC64,  std::abs(double(hFC[i]) - fRef) * r3);
    }

    // 3. Parity-Balanced 8-Lane Half-List vs Full-List GPU force/energy/virial + audit parity on 512 TIP3P waters!
    const int nxW = 8, nyW = 8, nzW = 8;
    const int nW  = nxW * nyW * nzW; // 512 waters in 3.6 nm box (L > 2*rOuterOO = 3.26 nm!)
    const float L = 3.60f;
    AaBoxState hBox{};
    hBox.box    = make_float3(L, L, L);
    hBox.invBox = make_float3(1.0f / L, 1.0f / L, 1.0f / L);
    hBox.volume = L * L * L;

    std::vector<float4> wO(nW), wH1(nW), wH2(nW), z4(nW, make_float4(0,0,0,0));
    std::vector<int> origIdx(nW);
    uint32_t rng = 0x12345678U;
    auto randf = [&]() -> float {
        rng = rng * 1664525U + 1013904223U;
        return float(rng >> 8) * (1.0f / 16777216.0f);
    };
    const float dOH = p.dOH;
    const float halfAng = 0.5f * 104.52f * float(kPi / 180.0);
    int idxW = 0;
    for (int ix = 0; ix < nxW; ++ix)
        for (int iy = 0; iy < nyW; ++iy)
            for (int iz = 0; iz < nzW; ++iz)
            {
                const float ox = (float(ix) + 0.25f + 0.5f * randf()) * (L / float(nxW));
                const float oy = (float(iy) + 0.25f + 0.5f * randf()) * (L / float(nyW));
                const float oz = (float(iz) + 0.25f + 0.5f * randf()) * (L / float(nzW));
                const float phi = float(kTwoPi) * randf();
                const float ct  = 2.0f * randf() - 1.0f;
                const float st  = std::sqrt(std::max(0.0f, 1.0f - ct * ct));
                const float ux = st * std::cos(phi), uy = st * std::sin(phi), uz = ct;
                float vx = -uy, vy = ux, vz = 0.0f;
                const float vn = std::sqrt(vx*vx + vy*vy);
                if (vn > 1e-4f) { vx /= vn; vy /= vn; } else { vx = 1.0f; vy = 0.0f; }
                const float ch = std::cos(halfAng), sh = std::sin(halfAng);
                wO[idxW]  = make_float4(ox, oy, oz, 0.0f);
                wH1[idxW] = make_float4(ox + dOH*(ch*ux + sh*vx), oy + dOH*(ch*uy + sh*vy), oz + dOH*(ch*uz + sh*vz), 0.0f);
                wH2[idxW] = make_float4(ox + dOH*(ch*ux - sh*vx), oy + dOH*(ch*uy - sh*vy), oz + dOH*(ch*uz - sh*vz), 0.0f);
                origIdx[idxW] = idxW;
                ++idxW;
            }

    auto runMode = [&](bool half, int ewaldMode, bool calcEV, std::vector<float3>& fCanon, AaAccumulators& accOut,
                       int& missedOut, int& degMin, int& degMax) {
        AaWaterArrays W{}; W.nWaters = nW;
        AaSoluteArrays S{}; S.nSolute = 0;
        const size_t wb = size_t(nW) * sizeof(float4);
        CHK(cudaMalloc(&W.wO, wb)); CHK(cudaMalloc(&W.wH1, wb)); CHK(cudaMalloc(&W.wH2, wb));
        CHK(cudaMalloc(&W.vO, wb)); CHK(cudaMalloc(&W.vH1, wb)); CHK(cudaMalloc(&W.vH2, wb));
        CHK(cudaMalloc(&W.fNbO, wb)); CHK(cudaMalloc(&W.fNbH1, wb)); CHK(cudaMalloc(&W.fNbH2, wb));
        CHK(cudaMalloc(&W.fPmeO, wb)); CHK(cudaMalloc(&W.fPmeH1, wb)); CHK(cudaMalloc(&W.fPmeH2, wb));
        CHK(cudaMalloc(&W.origIdx, size_t(nW) * sizeof(int)));
        CHK(cudaMemcpy(W.wO, wO.data(), wb, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(W.wH1, wH1.data(), wb, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(W.wH2, wH2.data(), wb, cudaMemcpyHostToDevice));
        CHK(cudaMemset(W.vO, 0, wb)); CHK(cudaMemset(W.vH1, 0, wb)); CHK(cudaMemset(W.vH2, 0, wb));
        CHK(cudaMemset(W.fNbO, 0, wb)); CHK(cudaMemset(W.fNbH1, 0, wb)); CHK(cudaMemset(W.fNbH2, 0, wb));
        CHK(cudaMemcpy(W.origIdx, origIdx.data(), size_t(nW) * sizeof(int), cudaMemcpyHostToDevice));

        AaBoxState* dBox = nullptr; AaAccumulators* dAcc = nullptr;
        CHK(cudaMalloc(&dBox, sizeof(AaBoxState)));
        CHK(cudaMalloc(&dAcc, sizeof(AaAccumulators)));
        CHK(cudaMemcpy(dBox, &hBox, sizeof(AaBoxState), cudaMemcpyHostToDevice));
        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));

        AaListConfig lcfg = makeDefaultListConfig(p.rc, p.dOH, half);
        AaListWorkspace lws{};
        allocateListWorkspace(lws, nW, 0, lcfg, true);
        launchListRebuild(W, S, lws, dBox, lcfg, dAcc, 0, 0);

        int* dPasses = nullptr;
        CHK(cudaMalloc(&dPasses, sizeof(int)));
        CHK(cudaMemset(dPasses, 0, sizeof(int)));
        const float rCheck = p.rc + 2.0f * fmaxf(p.dOH, 0.105f) + 0.02f;
        aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
            W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfg.maxInnerWW, lcfg.useHalfList,
            p.rc2, rCheck * rCheck, dAcc, dPasses);

        const float* lp = (ewaldMode == 1) ? dLut : nullptr;
        const AaEwaldPoly13* pp = (ewaldMode == 2) ? &poly13 : nullptr;
        launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfg.maxInnerWW, half, calcEV, p, dAcc, 0, lp, pp);
        CHK(cudaDeviceSynchronize());

        CHK(cudaMemcpy(&accOut, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
        missedOut = accOut.missedPairs;

        std::vector<int> hCnt(nW), hOrig(nW);
        std::vector<float4> fO(nW), fH1(nW), fH2(nW);
        CHK(cudaMemcpy(hCnt.data(),  lws.d_innerCountWW, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(hOrig.data(), W.origIdx, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(fO.data(),  W.fNbO,  wb, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(fH1.data(), W.fNbH1, wb, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(fH2.data(), W.fNbH2, wb, cudaMemcpyDeviceToHost));

        degMin = *std::min_element(hCnt.begin(), hCnt.end());
        degMax = *std::max_element(hCnt.begin(), hCnt.end());
        fCanon.assign(size_t(3 * nW), make_float3(0,0,0));
        for (int w = 0; w < nW; ++w)
        {
            const int b = 3 * hOrig[w];
            fCanon[b + 0] = make_float3(fO[w].x,  fO[w].y,  fO[w].z);
            fCanon[b + 1] = make_float3(fH1[w].x, fH1[w].y, fH1[w].z);
            fCanon[b + 2] = make_float3(fH2[w].x, fH2[w].y, fH2[w].z);
        }

        freeListWorkspace(lws);
        cudaFree(dPasses); cudaFree(dBox); cudaFree(dAcc);
        cudaFree(W.wO); cudaFree(W.wH1); cudaFree(W.wH2);
        cudaFree(W.vO); cudaFree(W.vH1); cudaFree(W.vH2);
        cudaFree(W.fNbO); cudaFree(W.fNbH1); cudaFree(W.fNbH2);
        cudaFree(W.fPmeO); cudaFree(W.fPmeH1); cudaFree(W.fPmeH2);
        cudaFree(W.origIdx);
    };

    std::vector<float3> fFullL, fHalfL, fFullP, fHalfP, fHalfLProd, fHalfPProd;
    AaAccumulators accFL{}, accHL{}, accFP{}, accHP{}, accTmp{};
    int mFL = -1, mHL = -1, mFP = -1, mHP = -1, mTmp = -1;
    int dMinF = 0, dMaxF = 0, dMinH = 0, dMaxH = 0, tmp1 = 0, tmp2 = 0;
    runMode(false, 1, true,  fFullL,     accFL,  mFL,  dMinF, dMaxF);
    runMode(true,  1, true,  fHalfL,     accHL,  mHL,  dMinH, dMaxH);
    runMode(false, 2, true,  fFullP,     accFP,  mFP,  tmp1,  tmp2);
    runMode(true,  2, true,  fHalfP,     accHP,  mHP,  tmp1,  tmp2);
    runMode(true,  1, false, fHalfLProd, accTmp, mTmp, tmp1,  tmp2);
    runMode(true,  2, false, fHalfPProd, accTmp, mTmp, tmp1,  tmp2);
    cudaFree(dLut);

    auto relL2 = [](const std::vector<float3>& a, const std::vector<float3>& b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            const double dx = double(a[i].x) - double(b[i].x);
            const double dy = double(a[i].y) - double(b[i].y);
            const double dz = double(a[i].z) - double(b[i].z);
            num += dx*dx + dy*dy + dz*dz;
            den += double(a[i].x)*double(a[i].x) + double(a[i].y)*double(a[i].y) + double(a[i].z)*double(a[i].z);
        }
        return std::sqrt(num / std::max(den, 1e-30));
    };

    const double fRelLut      = relL2(fFullL, fHalfL);
    const double fRelPoly     = relL2(fFullP, fHalfP);
    const double fRelLutProd  = relL2(fFullL, fHalfLProd);
    const double fRelPolyProd = relL2(fFullP, fHalfPProd);
    const double dELut    = std::abs((accFL.energy[0] + accFL.energy[1]) - (accHL.energy[0] + accHL.energy[1]));
    const double dEPoly   = std::abs((accFP.energy[0] + accFP.energy[1]) - (accHP.energy[0] + accHP.energy[1]));
    double dVirLut = 0.0;
    for (int c = 0; c < 6; ++c) dVirLut = std::max(dVirLut, std::abs(accFL.virialForce[c] - accHL.virialForce[c]));

    // 4. Positive + Negative Controls N1 & N2 for Block-Parallel Solute-Water Audit (LYRA 0546 + M5 L5-1/L5-3/L5-10!)
    //    Verifies clean audit, N1 drop (-> missed>0, kFlagListStale, |dE|>0), N2 dup (-> dup>0, kFlagListDup, |dE|>0).
    int swAuditCleanMissed = -1, swAuditCleanDup = -1;
    int swN1Missed = -1, swN1Flags = 0, swN2Dup = -1, swN2Flags = 0;
    double swN1De = 0.0, swN2De = 0.0;
    {
        const int nS = 4;
        std::vector<float4> hSolXQ(nS);
        std::vector<int> hSolType(nS, 0);
        for (int s = 0; s < nS; ++s)
        {
            // Place solute atom s at 0.35 nm offset from water s*10 so guaranteed < rc = 1.20 nm!
            hSolXQ[s] = make_float4(wO[s * 10].x + 0.35f, wO[s * 10].y, wO[s * 10].z, 0.25f);
        }
        AaPhysicsParams pSw = p;
        pSw.nAtomTypes = 2; // type 0 = solute, type 1 = water O
        pSw.owTypeIdx  = 1;
        float hC6[4]  = {0.0f, 1.0e-3f, 1.0e-3f, p.c6OO};
        float hC12[4] = {0.0f, 1.0e-6f, 1.0e-6f, p.c12OO};

        AaWaterArrays W{}; W.nWaters = nW;
        AaSoluteArrays S{}; S.nSolute = nS;
        const size_t wb = size_t(nW) * sizeof(float4);
        const size_t sb = size_t(nS) * sizeof(float4);
        CHK(cudaMalloc(&W.wO, wb)); CHK(cudaMalloc(&W.wH1, wb)); CHK(cudaMalloc(&W.wH2, wb));
        CHK(cudaMalloc(&W.vO, wb)); CHK(cudaMalloc(&W.vH1, wb)); CHK(cudaMalloc(&W.vH2, wb));
        CHK(cudaMalloc(&W.fNbO, wb)); CHK(cudaMalloc(&W.fNbH1, wb)); CHK(cudaMalloc(&W.fNbH2, wb));
        CHK(cudaMalloc(&W.origIdx, size_t(nW) * sizeof(int)));
        CHK(cudaMemcpy(W.wO, wO.data(), wb, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(W.wH1, wH1.data(), wb, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(W.wH2, wH2.data(), wb, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(W.origIdx, origIdx.data(), size_t(nW) * sizeof(int), cudaMemcpyHostToDevice));
        CHK(cudaMalloc(&S.xq, sb)); CHK(cudaMalloc(&S.fNb, sb));
        CHK(cudaMalloc(&S.atomType, size_t(nS) * sizeof(int)));
        CHK(cudaMalloc(&S.c6Table, 4 * sizeof(float)));
        CHK(cudaMalloc(&S.c12Table, 4 * sizeof(float)));
        CHK(cudaMemcpy(S.xq, hSolXQ.data(), sb, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(S.atomType, hSolType.data(), size_t(nS) * sizeof(int), cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(S.c6Table, hC6, 4 * sizeof(float), cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(S.c12Table, hC12, 4 * sizeof(float), cudaMemcpyHostToDevice));

        AaBoxState* dBox = nullptr; AaAccumulators* dAcc = nullptr;
        CHK(cudaMalloc(&dBox, sizeof(AaBoxState)));
        CHK(cudaMalloc(&dAcc, sizeof(AaAccumulators)));
        CHK(cudaMemcpy(dBox, &hBox, sizeof(AaBoxState), cudaMemcpyHostToDevice));
        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));

        AaListConfig lcfg = makeDefaultListConfig(p.rc, p.dOH, true);
        AaListWorkspace lws{};
        allocateListWorkspace(lws, nW, nS, lcfg, true);
        launchListRebuild(W, S, lws, dBox, lcfg, dAcc, 0, 0);

        auto evalSwEnergy = [&]() -> double {
            CHK(cudaMemset(W.fNbO, 0, wb)); CHK(cudaMemset(W.fNbH1, 0, wb)); CHK(cudaMemset(W.fNbH2, 0, wb));
            CHK(cudaMemset(S.fNb, 0, sb));
            CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
            aaSoluteWaterNbKernel<true, false><<<nS, 128>>>(S, W, dBox, lws.d_nbrSW, lws.d_countSW, lcfg.maxSolWater, pSw, dAcc);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            return a.energy[0] + a.energy[1];
        };

        const float rSW = p.rc + fmaxf(p.dOH, 0.105f) + 0.02f;
        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
        aaAuditSoluteWaterMissedBlockKernel<<<nS, 256>>>(
            S, W, dBox, lws.d_nbrSW, lws.d_countSW, lcfg.maxSolWater, p.rc2, rSW * rSW, dAcc);
        AaAccumulators aClean{};
        CHK(cudaMemcpy(&aClean, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
        swAuditCleanMissed = aClean.missedPairs;
        swAuditCleanDup    = aClean.dupPairs;
        const double eSwClean = evalSwEnergy();

        // Find a close (< rc) neighbor w of solute 0 in d_nbrSW[0]
        int hCnt0 = 0;
        CHK(cudaMemcpy(&hCnt0, lws.d_countSW, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<uint16_t> hNbr0(static_cast<size_t>(hCnt0));
        std::vector<float4> hSortedWO(nW);
        CHK(cudaMemcpy(hNbr0.data(), lws.d_nbrSW, size_t(hCnt0) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(hSortedWO.data(), W.wO, wb, cudaMemcpyDeviceToHost));
        int closeIdx = -1;
        for (int k = 0; k < hCnt0; ++k)
        {
            const float4 ow = hSortedWO[hNbr0[k]];
            const float3 dr = aaMinImage(make_float3(hSolXQ[0].x, hSolXQ[0].y, hSolXQ[0].z),
                                         make_float3(ow.x, ow.y, ow.z), hBox.box, hBox.invBox);
            if (dr.x*dr.x + dr.y*dr.y + dr.z*dr.z < p.rc2) { closeIdx = k; break; }
        }
        if (closeIdx >= 0 && hCnt0 > 1 && hCnt0 < lcfg.maxSolWater)
        {
            // N1_sw: drop closeIdx from live d_nbrSW[0]
            std::vector<uint16_t> hDrop = hNbr0;
            hDrop[closeIdx] = hDrop[hCnt0 - 1];
            const int newCntDrop = hCnt0 - 1;
            CHK(cudaMemcpy(lws.d_nbrSW, hDrop.data(), size_t(newCntDrop) * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CHK(cudaMemcpy(lws.d_countSW, &newCntDrop, sizeof(int), cudaMemcpyHostToDevice));
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            aaAuditSoluteWaterMissedBlockKernel<<<nS, 256>>>(
                S, W, dBox, lws.d_nbrSW, lws.d_countSW, lcfg.maxSolWater, p.rc2, rSW * rSW, dAcc);
            AaAccumulators aDrop{};
            CHK(cudaMemcpy(&aDrop, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            swN1Missed = aDrop.missedPairs;
            swN1Flags  = aDrop.overflowFlags;
            swN1De     = std::fabs(evalSwEnergy() - eSwClean);

            // N2_sw: duplicate closeIdx in live d_nbrSW[0]
            std::vector<uint16_t> hDup = hNbr0;
            hDup.push_back(hNbr0[closeIdx]);
            const int newCntDup = hCnt0 + 1;
            CHK(cudaMemcpy(lws.d_nbrSW, hDup.data(), size_t(newCntDup) * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CHK(cudaMemcpy(lws.d_countSW, &newCntDup, sizeof(int), cudaMemcpyHostToDevice));
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            aaAuditSoluteWaterMissedBlockKernel<<<nS, 256>>>(
                S, W, dBox, lws.d_nbrSW, lws.d_countSW, lcfg.maxSolWater, p.rc2, rSW * rSW, dAcc);
            AaAccumulators aDup{};
            CHK(cudaMemcpy(&aDup, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            swN2Dup   = aDup.dupPairs;
            swN2Flags = aDup.overflowFlags;
            swN2De    = std::fabs(evalSwEnergy() - eSwClean);
        }
        freeListWorkspace(lws);
        cudaFree(dBox); cudaFree(dAcc);
        cudaFree(S.xq); cudaFree(S.fNb); cudaFree(S.atomType); cudaFree(S.c6Table); cudaFree(S.c12Table);
        cudaFree(W.wO); cudaFree(W.wH1); cudaFree(W.wH2);
        cudaFree(W.vO); cudaFree(W.vH1); cudaFree(W.vH2);
        cudaFree(W.fNbO); cudaFree(W.fNbH1); cudaFree(W.fNbH2); cudaFree(W.origIdx);
    }

    // -------------------------------------------------------------------------
    // Test 5 (M5): L5-5 Exhaustive Ownership Antisymmetry + Q4xW8 & Core/Shell
    //              Parity + Full L5-10 Live-Array Controls N1, N2, N3, N4!
    // -------------------------------------------------------------------------
    int l5OwnMaxIdx = 2500, l5HalfOwnErr = 0, l5QuadOwnErr = 0;
    for (int a = 0; a < l5OwnMaxIdx; ++a)
    {
        if (aaHalfOwnsWaterPair(a, a)) ++l5HalfOwnErr;
        if (!aaClusterOwnsPair(a, a))  ++l5QuadOwnErr; // diagonal true by design; Quad4x8 guards qj==qi explicitly
        for (int b = a + 1; b < l5OwnMaxIdx; ++b)
        {
            const bool h1 = aaHalfOwnsWaterPair(a, b), h2 = aaHalfOwnsWaterPair(b, a);
            if (h1 == h2) ++l5HalfOwnErr;
            const bool c1 = aaClusterOwnsPair(a, b), c2 = aaClusterOwnsPair(b, a);
            if (c1 == c2) ++l5QuadOwnErr;
        }
    }

    double q4RelLutF2 = 999.0, q4RelPoly = 999.0, q4RelProd = 999.0, q4RelC64 = 999.0, fullRelC64 = 999.0, q4De = 999.0, q4Dvir = 999.0;
    double fp64FullDirect = 999.0, fp64FullLutF2 = 999.0, fp64FullC64 = 999.0, fp64Q4C64 = 999.0;
    double fp64T16Poly = 999.0, fp64T16Lut = 999.0, t16RepeatRel = 999.0, t16De = 999.0, t16Dvir = 999.0;
    int t16CleanMissed = -1, t16CleanDup = -1, t16Ovf = -1;
    int t16N1Missed = 0, t16N1Flags = 0; double t16N1De = 0.0;
    int t16N1MapMissed = 0, t16N1MapFlags = 0;
    int t16N2Dup = 0, t16N2Flags = 0; double t16N2De = 0.0;
    int t16N2OwnDup = 0, t16N2OwnFlags = 0; double t16N2OwnDe = 0.0;
    int t16N4InFlags = 0, t16N4OutFlags = 0; double t16N4InDe = 0.0, t16N4OutDe = 0.0;
    double fp64Ft2Lut = 999.0, ft2De = 999.0, ft2Dvir = 999.0;
    double fp64Ft2ShellFb = 999.0, ft2ShellFbVsCore = 999.0, ft2ShellFbDe = 999.0, ft2ShellFbDvir = 999.0;
    int ft2CleanMissed = -1, ft2CleanDup = -1, ft2Ovf = -1, ft2ShellCountTotal = 0, ft2N4OutFlags = 0, ft2RepeatBitDiffs = -1;
    // Part 5E: M5v Pillar 1 (6-thr fused K3a spread + 2-thr fused K3c gather + PFA-52 FFT vs exact host-FP64 SPME + split waters!)
    double pmeAll4VsCufftRel = 999.0, pmeAll4De = 999.0, pmeAll4Dvir = 999.0;
    double pmeFusedVsFp64Rel = 999.0, pmeFusedDeFp64 = 999.0, pmeFusedDvirFp64 = 999.0;
    double pmeSplit6nmVsFp64Rel = 999.0, pmeSplit6nmDeFp64 = 999.0, pmeSplit6nmDvirFp64 = 999.0;
    int pmeAll4Ovf = -1, pmeSplit6nmOvf = -1, pmeSplit6nmCount = 0;
    int pmeSplitSpreadPaths[2] = {0, 0}, pmeSplitGatherPaths[2] = {0, 0};
    double pmeSplitNoHealVsFp64Rel = 0.0, pmeSplitNoHealDe = 0.0;
    // LYRA 1754 §7.1: FP64 reference force-switch F(rc - eps) ~ 0 & -dV/dr finite-difference self-check!
    double fp64SelfCheckFRcEps = 999.0, fp64SelfCheckVRcEps = 999.0, fp64SelfCheckFdErr = 999.0;
    bool fp64RefSelfCheckOk = false;
    {
        const double rEps = double(p.rc) - 1.0e-6;
        double fOverR = 0.0, vAtEps = 0.0;
        aaEvalForceSwitchLjFp64(rEps, double(p.c6OO), double(p.c12OO), p, fOverR, vAtEps);
        fp64SelfCheckFRcEps = std::fabs(fOverR * rEps);
        fp64SelfCheckVRcEps = std::fabs(vAtEps);
        const double rMid = 1.10, hFd = 1.0e-6;
        double fMid = 0.0, vMid = 0.0, fP = 0.0, vP = 0.0, fM = 0.0, vM = 0.0;
        aaEvalForceSwitchLjFp64(rMid, double(p.c6OO), double(p.c12OO), p, fMid, vMid);
        aaEvalForceSwitchLjFp64(rMid + hFd, double(p.c6OO), double(p.c12OO), p, fP, vP);
        aaEvalForceSwitchLjFp64(rMid - hFd, double(p.c6OO), double(p.c12OO), p, fM, vM);
        const double fNumeric = -(vP - vM) / (2.0 * hFd);
        fp64SelfCheckFdErr = std::fabs(fMid * rMid - fNumeric);
        fp64RefSelfCheckOk = (fp64SelfCheckFRcEps < 1.0e-3 && fp64SelfCheckVRcEps < 1.0e-6 && fp64SelfCheckFdErr < 1.0e-4);
    }
    // Part 5H: M5v Pillar 2 & 3 (Lean 3-Zone Full K2_WW + FastK1 v2 + Displaced-Buffer Fallback + Per-Zone FP64 + N-controls!)
    int m5vFlatMissed = -1, m5vFlatDup = -1, m5vFlatOvf = -1; double fp64M5vFlat = 999.0;
    int m5vCleanMissed = -1, m5vCleanDup = -1, m5vOvf = -1;
    int m5vCoreTot = 0, m5vMidTot = 0, m5vFarTot = 0;
    double fp64M5vLut = 999.0, fp64M5vPoly = 999.0, m5vDe = 999.0, m5vDvir = 999.0;
    int m5vRepeatBitDiffs = -1; double m5vRepeatRel = 999.0;
    int m5vSplitCount = 0, m5vSplitMissed = -1, m5vSplitDup = -1, m5vSplitOvf = -1;
    double fp64M5vSplitLut = 999.0, fp64M5vSplitPoly = 999.0, m5vSplitDe = 999.0, m5vSplitDvir = 999.0;
    int m5vDispMissed = -1, m5vDispDup = -1, m5vDispOvf = -1;
    int m5vDispMidPairsMoved = 0, m5vDispFarPairsMoved = 0;
    int m5vFp64Hits[3] = {0, 0, 0}, m5vGpuHits[3] = {-1, -1, -1};
    int m5vMidFbCount = 0, m5vFarFbCount = 0, m5vMidFbSiteHits = 0, m5vFarFbSiteHits = 0;
    double m5vDispFullRel = 999.0, m5vDispDe = 999.0, m5vDispDvir = 999.0;
    double m5vZoneRelFp64[3] = {999.0, 999.0, 999.0};
    int m5vNMidFbHits = -1, m5vNFarFbHits = -1;
    double m5vNMidFbZoneRel = 0.0, m5vNMidFbZoneDe = 0.0;
    double m5vNFarFbZoneRel = 0.0, m5vNFarFbZoneDe = 0.0;
    int m5vPartMidLoFlags = 0, m5vPartMidHiFlags = 0;
    int m5vN1MidMissed = 0, m5vN1MidFlags = 0; double m5vN1MidDe = 0.0;
    int m5vN1FarMissed = 0, m5vN1FarFlags = 0; double m5vN1FarDe = 0.0;
    int m5vN2MidDup = 0, m5vN2MidFlags = 0; double m5vN2MidDe = 0.0;
    int m5vN2FarDup = 0, m5vN2FarFlags = 0; double m5vN2FarDe = 0.0;
    // Part 5F: M5u Pillar 2 (Multi-block L1 LUT1536 K2_SW + K2_SS + K4 vs exact FP64 on realistic DDAO contact geometry, LYRA 1617 §5.5/§5.7)
    double solMinRO_nm = 999.0, solMinRH_nm = 999.0;
    int solContactsUnder027 = 0, nWSolKept = 0;
    double solFastVsFp64Rel = 999.0, solFastDe = 999.0, solFastDeRel = 999.0, solFastDvir = 999.0, solFastRepeatRel = 999.0;
    // Part 5G: M5u Pillars 1 & 4 (FullCoreShell-Turbo) — ALL 7 LYRA 1617 §5 + LYRA 1417 §6 items!
    double fp64M5uLut = 999.0, fp64M5uPoly = 999.0, m5uDe = 999.0, m5uDvir = 999.0;
    double fp64M5uShellFb = 999.0, m5uShellFbVsCore = 999.0, m5uShellFbDe = 999.0, m5uShellFbDvir = 999.0;
    double m5uRepeatRel = 999.0;
    int m5uOvf = -1, m5uCleanMissed = -1, m5uCleanDup = -1, m5uCoreCountTotal = 0, m5uShellCountTotal = 0;
    int m5uRepeatBitDiffs = -1;
    // LYRA 1617 §5.1: Shell-only norm + exact atom-pair hit count + 2 shell N-controls (shell off + unflushed tail)
    int fp64ShellHitCount = 0, m5uShellEvalHits = -1, m5uNShellNoTailHits = -1;
    double m5uShellOnlyRelFp64 = 999.0, m5uShellOnlyDe = 999.0, m5uShellOnlyDvir = 999.0;
    double m5uNShellOffFullRel = 0.0, m5uNShellOffDe = 0.0;
    double m5uNShellNoTailRel = 0.0, m5uNShellNoTailDe = 0.0;
    // LYRA 1617 §5.2: Partition exact-once (valid boundary move invariance + cross-boundary dup + cCore > cTot violation)
    int m5uPartMoveMissed = -1, m5uPartMoveDup = -1, m5uPartMoveFlags = -1;
    double m5uPartMoveRel = 999.0, m5uPartMoveDe = 999.0;
    int m5uPartCrossDup = 0, m5uPartCrossFlags = 0; double m5uPartCrossDe = 0.0;
    int m5uPartCntMissed = 0, m5uPartCntDup = 0, m5uPartCntFlags = 0;
    // LYRA 1617 §5.4: Split-water device test (~200 explicitly split waters across periodic box)
    int m5uSplitCount = 0, m5uSplitMissed = -1, m5uSplitDup = -1, m5uSplitOvf = -1;
    double fp64M5uSplitLut = 999.0, fp64M5uSplitPoly = 999.0, m5uSplitDe = 999.0, m5uSplitDvir = 999.0;
    // LYRA 1617 §5.6: Runtime kFlagNonFinite detector test
    int m5uFiniteCleanFlags = -1, m5uNanFlags = 0;
    // LYRA 1417 §6: Live N1/N2 core+shell + Hybrid K1 N4 outer/inner
    int m5uN1CoreMissed = 0, m5uN1CoreFlags = 0; double m5uN1CoreDe = 0.0;
    int m5uN1ShellMissed = 0, m5uN1ShellFlags = 0; double m5uN1ShellDe = 0.0;
    int m5uN2CoreDup = 0, m5uN2CoreFlags = 0; double m5uN2CoreDe = 0.0;
    int m5uN2ShellDup = 0, m5uN2ShellFlags = 0; double m5uN2ShellDe = 0.0;
    int m5uN4OutFlags = 0; double m5uN4OutDe = 0.0;
    int m5uN4InRebuildFlags = 0; double m5uN4InRebuildDe = 0.0;
    int m5uN4InPruneFlags = 0; double m5uN4InPruneDe = 0.0;
    int q4CleanMissed = -1, q4CleanDup = -1, q4Ovf = -1;
    int fullCleanMissed = -1, fullCleanDup = -1, fullCleanCoreV = -1;
    int fullN1CoreMissed = 0, fullN1CoreFlags = 0, fullN1ShellMissed = 0, fullN1ShellFlags = 0;
    double fullN1CoreDe = 0.0, fullN1ShellDe = 0.0;
    int fullN2Dup = 0, fullN2Flags = 0; double fullN2De = 0.0;
    int fullN3ThreshViol = 0, fullN3ThreshFlags = 0, fullN3GeomViol = 0, fullN3GeomFlags = 0;
    double fullN3GeomDe = 0.0;
    int fullN4Flags = 0; double fullN4De = 0.0;
    int q4N1Missed = 0, q4N1Flags = 0; double q4N1De = 0.0;
    int q4N2Dup = 0, q4N2Flags = 0; double q4N2De = 0.0;
    int q4N2OwnDup = 0, q4N2OwnFlags = 0; double q4N2OwnDe = 0.0;
    int q4N4InFlags = 0, q4N4OutFlags = 0; double q4N4InDe = 0.0, q4N4OutDe = 0.0;
    int lutF2BitDiffs = -1;
    {
        float hLut1[kEwaldLutSize];
        float2 hLut2[kEwaldLutSize];
        aaBuildEwaldGLutHost(hLut1, double(p.ewaldBeta), double(p.rc));
        aaBuildEwaldG2LutHost(hLut2, double(p.ewaldBeta), double(p.rc));
        lutF2BitDiffs = 0;
        const float ls = float(kEwaldLutN) / p.rc2;
        for (int k = 1; k < 20000; ++k)
        {
            const float r2 = (p.rc2 * float(k)) / 20000.0f;
            const float invR = 1.0f / std::sqrt(r2);
            const float a = aaEwaldDirectForceLut1536(r2, invR, ls, hLut1);
            const float b = aaEwaldDirectForceLut1536F2(r2, invR, ls, hLut2);
            if (a != b) ++lutF2BitDiffs;
        }

        const int nW = 512;
        const float L = 3.6f; // L > 2*rOuterOO (3.26 nm) so kFlagBoxTooSmall == 0!
        const AaBoxState hBox = makeAaBoxState(L, L, L);
        std::vector<float4> wO(nW), wH1(nW), wH2(nW);
        std::vector<int> origIdx(nW);
        uint32_t rng = 0x55aacc11U;
        auto ur = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return float(rng & 0xFFFFFFU) / float(0x1000000U); };
        for (int i = 0; i < nW; ++i)
        {
            const int ix = i % 8, iy = (i / 8) % 8, iz = i / 64;
            const float ox = (float(ix) + 0.25f + 0.5f * ur()) * (L / 8.0f);
            const float oy = (float(iy) + 0.25f + 0.5f * ur()) * (L / 8.0f);
            const float oz = (float(iz) + 0.25f + 0.5f * ur()) * (L / 8.0f);
            const float th = 6.2831853f * ur();
            wO[i]  = make_float4(ox, oy, oz, 0.0f);
            wH1[i] = make_float4(ox + 0.09572f * std::cos(th), oy + 0.09572f * std::sin(th), oz, 0.0f);
            wH2[i] = make_float4(ox + 0.09572f * std::cos(th + 1.824f), oy + 0.09572f * std::sin(th + 1.824f), oz + 0.01f, 0.0f);
            origIdx[i] = i;
        }

        AaWaterArrays W{};
        W.nWaters = nW;
        const size_t wb = size_t(nW) * sizeof(float4);
        CHK(cudaMalloc(&W.wO, wb)); CHK(cudaMalloc(&W.wH1, wb)); CHK(cudaMalloc(&W.wH2, wb));
        CHK(cudaMalloc(&W.vO, wb)); CHK(cudaMalloc(&W.vH1, wb)); CHK(cudaMalloc(&W.vH2, wb));
        CHK(cudaMalloc(&W.fNbO, wb)); CHK(cudaMalloc(&W.fNbH1, wb)); CHK(cudaMalloc(&W.fNbH2, wb));
        CHK(cudaMalloc(&W.fPmeO, wb)); CHK(cudaMalloc(&W.fPmeH1, wb)); CHK(cudaMalloc(&W.fPmeH2, wb));
        CHK(cudaMalloc(&W.origIdx, size_t(nW) * sizeof(int)));
        CHK(cudaMemset(W.vO, 0, wb)); CHK(cudaMemset(W.vH1, 0, wb)); CHK(cudaMemset(W.vH2, 0, wb));
        CHK(cudaMemset(W.fPmeO, 0, wb)); CHK(cudaMemset(W.fPmeH1, 0, wb)); CHK(cudaMemset(W.fPmeH2, 0, wb));

        AaBoxState* dBox = nullptr; AaAccumulators* dAcc = nullptr;
        float2* dLut2 = nullptr; int* dPasses = nullptr;
        CHK(cudaMalloc(&dBox, sizeof(AaBoxState)));
        CHK(cudaMalloc(&dAcc, sizeof(AaAccumulators)));
        CHK(cudaMalloc(&dLut2, size_t(kEwaldLutSize) * sizeof(float2)));
        CHK(cudaMalloc(&dPasses, sizeof(int)));
        CHK(cudaMemcpy(dBox, &hBox, sizeof(AaBoxState), cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(dLut2, hLut2, size_t(kEwaldLutSize) * sizeof(float2), cudaMemcpyHostToDevice));

        auto uploadW = [&]() {
            CHK(cudaMemcpy(W.wO, wO.data(), wb, cudaMemcpyHostToDevice));
            CHK(cudaMemcpy(W.wH1, wH1.data(), wb, cudaMemcpyHostToDevice));
            CHK(cudaMemcpy(W.wH2, wH2.data(), wb, cudaMemcpyHostToDevice));
            CHK(cudaMemcpy(W.origIdx, origIdx.data(), size_t(nW) * sizeof(int), cudaMemcpyHostToDevice));
        };
        auto readCanonF = [&]() {
            std::vector<int> ho(nW);
            std::vector<float4> fo(nW), fh1(nW), fh2(nW);
            CHK(cudaMemcpy(ho.data(), W.origIdx, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
            CHK(cudaMemcpy(fo.data(), W.fNbO, wb, cudaMemcpyDeviceToHost));
            CHK(cudaMemcpy(fh1.data(), W.fNbH1, wb, cudaMemcpyDeviceToHost));
            CHK(cudaMemcpy(fh2.data(), W.fNbH2, wb, cudaMemcpyDeviceToHost));
            std::vector<double> f(size_t(nW) * 9, 0.0);
            for (int w = 0; w < nW; ++w)
            {
                const int id = ho[w] * 9;
                f[id+0]=fo[w].x; f[id+1]=fo[w].y; f[id+2]=fo[w].z;
                f[id+3]=fh1[w].x; f[id+4]=fh1[w].y; f[id+5]=fh1[w].z;
                f[id+6]=fh2[w].x; f[id+7]=fh2[w].y; f[id+8]=fh2[w].z;
            }
            return f;
        };

        AaSoluteArrays emptyS{};
        AaListConfig lcfgF = makeDefaultListConfig(p.rc, p.dOH, false);
        AaListWorkspace lws{};
        allocateListWorkspace(lws, nW, 0, lcfgF, true);
        AaQuadListWorkspace qws{};
        allocateQuadListWorkspace(qws, nW);
        AaTile16ListWorkspace tws{};
        allocateTile16ListWorkspace(tws, nW);

        // Exact host IEEE FP64 reference on this 512-water box (eliminates FP32-vs-FP32 error stacking!)
        std::vector<double> fFp64;
        double eRefFp64 = 0.0, virRefFp64[6] = {};
        computeWaterWaterRefFp64(wO, wH1, wH2, hBox, p, fFp64, eRefFp64, virRefFp64);

        const float rCheck     = p.rc + 2.0f * fmaxf(p.dOH, 0.105f) + 0.02f;
        const float rCoreExact2 = aaCoreExactRadiusSq(p);

        // --- Part 5A: Full Core/Shell reference + L5-10 controls N1 (core+shell), N2 (dup), N3 (thresh+geom), N4 (ovf) ---
        uploadW();
        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
        launchListRebuild(W, emptyS, lws, dBox, lcfgF, dAcc, 0, 0);
        launchListPrune(W, lws, dBox, lcfgF, dAcc, 0, 0);
        launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, false, p, dAcc, 0, nullptr, nullptr, nullptr, nullptr);
        auto fFullDirect = readCanonF();
        launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, true, p, dAcc, 0, nullptr, nullptr, dLut2);
        AaAccumulators accRef{};
        CHK(cudaMemcpy(&accRef, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
        const double eRefFull = accRef.energy[0] + accRef.energy[1] + accRef.energy[2];
        auto fRef = readCanonF();

        // Also check Full production (CalcEV=false) with Lut1536F2 and Cubic64 (BlockSize=64 single-wave!) vs Full CalcEV=true!
        launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, false, p, dAcc, 0, nullptr, nullptr, dLut2, nullptr);
        auto fFullProd = readCanonF();
        launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, false, p, dAcc, 0, nullptr, nullptr, nullptr, dC64);
        auto fFullC64 = readCanonF();

        // Clean Full Core/Shell audit (missed, dup, coreViol ALL 0!)
        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
        CHK(cudaMemset(dPasses, 0, sizeof(int)));
        aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
            W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false,
            p.rc2, rCheck * rCheck, dAcc, dPasses, rCoreExact2);
        AaAccumulators aFClean{};
        CHK(cudaMemcpy(&aFClean, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
        fullCleanMissed = aFClean.missedPairs;
        fullCleanDup    = aFClean.dupPairs;
        fullCleanCoreV  = aFClean.coreViolations;

        // Snapshot live sorted W.wO/wH1 and row 0 of d_innerWW for Full N1/N2/N3 controls
        std::vector<float4> hFWO(nW), hFWH1(nW);
        int hFCnt0 = 0;
        CHK(cudaMemcpy(hFWO.data(), W.wO, wb, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(hFWH1.data(), W.wH1, wb, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(&hFCnt0, lws.d_innerCountWW, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<uint16_t> hFRow0(static_cast<size_t>(hFCnt0));
        CHK(cudaMemcpy(hFRow0.data(), lws.d_innerWW, size_t(hFCnt0) * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        int kCore = -1, kShell = -1;
        for (int k = 0; k < hFCnt0; ++k)
        {
            const float4 oi = hFWO[0], oj = hFWO[hFRow0[k]];
            const float3 dr = aaMinImage(make_float3(oi.x, oi.y, oi.z), make_float3(oj.x, oj.y, oj.z), hBox.box, hBox.invBox);
            const float r2  = dr.x*dr.x + dr.y*dr.y + dr.z*dr.z;
            if (kCore  < 0 && r2 < 0.90f * 0.90f) kCore = k;
            if (kShell < 0 && r2 >= 0.98f * 0.98f && r2 < 1.15f * 1.15f) kShell = k;
        }

        auto evalFullEnergy = [&](int maxIn) -> double {
            CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
            launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, maxIn, false, true, p, dAcc, 0, nullptr, nullptr, dLut2);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            return a.energy[0] + a.energy[1] + a.energy[2];
        };

        // N1_full_core: drop core pair from live d_innerWW[0]
        if (kCore >= 0 && hFCnt0 > 1)
        {
            std::vector<uint16_t> row = hFRow0;
            row[kCore] = row[hFCnt0 - 1];
            const int nc = hFCnt0 - 1;
            CHK(cudaMemcpy(lws.d_innerWW, row.data(), size_t(nc) * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CHK(cudaMemcpy(lws.d_innerCountWW, &nc, sizeof(int), cudaMemcpyHostToDevice));
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false,
                p.rc2, rCheck * rCheck, dAcc, dPasses, rCoreExact2);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            fullN1CoreMissed = a.missedPairs;
            fullN1CoreFlags  = a.overflowFlags;
            fullN1CoreDe     = std::fabs(evalFullEnergy(lcfgF.maxInnerWW) - eRefFull);
        }
        // N1_full_shell: drop shell pair from live d_innerWW[0]
        if (kShell >= 0 && hFCnt0 > 1)
        {
            std::vector<uint16_t> row = hFRow0;
            row[kShell] = row[hFCnt0 - 1];
            const int nc = hFCnt0 - 1;
            CHK(cudaMemcpy(lws.d_innerWW, row.data(), size_t(nc) * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CHK(cudaMemcpy(lws.d_innerCountWW, &nc, sizeof(int), cudaMemcpyHostToDevice));
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false,
                p.rc2, rCheck * rCheck, dAcc, dPasses, rCoreExact2);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            fullN1ShellMissed = a.missedPairs;
            fullN1ShellFlags  = a.overflowFlags;
            fullN1ShellDe     = std::fabs(evalFullEnergy(lcfgF.maxInnerWW) - eRefFull);
        }
        // N2_full: duplicate core pair in live d_innerWW[0]
        if (kCore >= 0 && hFCnt0 < lcfgF.maxInnerWW)
        {
            std::vector<uint16_t> row = hFRow0;
            row.push_back(hFRow0[kCore]);
            const int nc = hFCnt0 + 1;
            CHK(cudaMemcpy(lws.d_innerWW, row.data(), size_t(nc) * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CHK(cudaMemcpy(lws.d_innerCountWW, &nc, sizeof(int), cudaMemcpyHostToDevice));
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false,
                p.rc2, rCheck * rCheck, dAcc, dPasses, rCoreExact2);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            fullN2Dup   = a.dupPairs;
            fullN2Flags = a.overflowFlags;
            fullN2De    = std::fabs(evalFullEnergy(lcfgF.maxInnerWW) - eRefFull);
        }
        // Restore intact d_innerWW[0]
        CHK(cudaMemcpy(lws.d_innerWW, hFRow0.data(), size_t(hFCnt0) * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(lws.d_innerCountWW, &hFCnt0, sizeof(int), cudaMemcpyHostToDevice));

        // N3_full_thresh: inflate core threshold to 1.10 nm on intact live d_innerWW -> MUST catch coreViolations > 0!
        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
        aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
            W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false,
            p.rc2, rCheck * rCheck, dAcc, dPasses, 1.10f * 1.10f);
        {
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            fullN3ThreshViol  = a.coreViolations;
            fullN3ThreshFlags = a.overflowFlags;
        }

        // N3_full_geom: stretch H1 of water 0 outward by 0.35 nm so a core pair (rOO < 1.006 nm) has r_H1 >= 1.20 nm!
        //               Test with REAL production aaCoreExactRadiusSq(p) AND confirm live force/energy delta!
        {
            float4 h1Bad = hFWO[0];
            h1Bad.x += 0.35f;
            CHK(cudaMemcpy(W.wH1, &h1Bad, sizeof(float4), cudaMemcpyHostToDevice));
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false,
                p.rc2, rCheck * rCheck, dAcc, dPasses, rCoreExact2);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            fullN3GeomViol  = a.coreViolations;
            fullN3GeomFlags = a.overflowFlags;
            fullN3GeomDe    = std::fabs(evalFullEnergy(lcfgF.maxInnerWW) - eRefFull);
            CHK(cudaMemcpy(W.wH1, &hFWH1[0], sizeof(float4), cudaMemcpyHostToDevice));
        }

        // N4_full: shrink maxInnerWW to 4 in launchListPrune -> MUST raise kFlagListOverflow + energy delta!
        {
            AaListConfig lcfgSmall = lcfgF;
            lcfgSmall.maxInnerWW = 4;
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            launchListPrune(W, lws, dBox, lcfgSmall, dAcc, 0, 0);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            fullN4Flags = a.overflowFlags;
            fullN4De    = std::fabs(evalFullEnergy(lcfgSmall.maxInnerWW) - eRefFull);
        }

        // --- Part 5B: Quad4x8 + Lut1536F2/Poly13 parity + L5-10 controls N1, N2 (dup + flipped owner), N4 (in + out) ---
        uploadW();
        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
        CHK(cudaMemset(dPasses, 0, sizeof(int)));
        launchQuadFullRebuild(W, emptyS, lws, qws, dBox, lcfgF, dAcc, 0);
        launchQuadPrune(W, qws, dBox, lcfgF, dAcc, 0);
        launchWaterQuad4x8HalfNb(W, dBox, qws, true, p, dAcc, 0, true, nullptr, nullptr, dLut2);
        AaAccumulators accQ4{};
        CHK(cudaMemcpy(&accQ4, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
        const double eRefQ4 = accQ4.energy[0] + accQ4.energy[1] + accQ4.energy[2];
        auto fQ4Lut = readCanonF();

        launchWaterQuad4x8HalfNb(W, dBox, qws, false, p, dAcc, 0, true, nullptr, nullptr, dLut2);
        auto fQ4Prod = readCanonF();

        const AaEwaldPoly13 polyQ4 = aaBuildEwaldPoly13Host(double(p.ewaldBeta), double(p.rc));
        launchWaterQuad4x8HalfNb(W, dBox, qws, false, p, dAcc, 0, true, nullptr, &polyQ4, nullptr, nullptr);
        auto fQ4Poly = readCanonF();

        launchWaterQuad4x8HalfNb(W, dBox, qws, false, p, dAcc, 0, true, nullptr, nullptr, nullptr, dC64);
        auto fQ4C64 = readCanonF();

        auto relL2 = [](const std::vector<double>& a, const std::vector<double>& b) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < a.size(); ++i) { const double d = a[i] - b[i]; num += d * d; den += b[i] * b[i]; }
            return (den > 0.0) ? std::sqrt(num / den) : 0.0;
        };
        q4RelLutF2 = std::max(relL2(fQ4Lut, fRef), relL2(fFullProd, fRef));
        q4RelProd  = relL2(fQ4Prod, fRef);
        q4RelPoly  = relL2(fQ4Poly, fRef);
        q4RelC64   = relL2(fQ4C64,  fRef);
        fullRelC64 = relL2(fFullC64, fRef);
        fp64FullDirect = relL2(fFullDirect, fFp64);
        fp64FullLutF2  = relL2(fFullProd,   fFp64);
        fp64FullC64    = relL2(fFullC64,    fFp64);
        fp64Q4C64      = relL2(fQ4C64,      fFp64);
        q4De       = std::fabs(eRefQ4 - eRefFull);
        q4Dvir     = 0.0;
        for (int c = 0; c < 6; ++c) q4Dvir = std::max(q4Dvir, std::fabs(accQ4.virialForce[c] - accRef.virialForce[c]));
        q4Ovf      = accRef.overflowFlags | accQ4.overflowFlags;

        auto evalQ4Energy = [&]() -> double {
            CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
            launchWaterQuad4x8HalfNb(W, dBox, qws, true, p, dAcc, 0, true, nullptr, nullptr, dLut2);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            return a.energy[0] + a.energy[1] + a.energy[2];
        };

        // Clean Quad4x8 warp-bitset audit (missed == 0 AND dup == 0!)
        const int qGrd = (qws.cws.maxClusters + 3) / 4;
        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
        aaAuditQuadWaterMissedWarpKernel<<<qGrd, 128>>>(W, dBox, qws, p.rc2, rCheck * rCheck, dAcc, dPasses);
        AaAccumulators aQClean{};
        CHK(cudaMemcpy(&aQClean, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
        q4CleanMissed = aQClean.missedPairs;
        q4CleanDup    = aQClean.dupPairs;

        // Snapshot quad metadata for live N1 / N2_dup / N2_owner controls
        int nQ = 0;
        CHK(cudaMemcpy(&nQ, qws.cws.d_nClusters, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hRng(nQ);
        std::vector<int> hQCnt(nQ), hWQuad(nW);
        std::vector<float4> hSWO(nW);
        CHK(cudaMemcpy(hRng.data(), qws.cws.d_cRange, size_t(nQ) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(hQCnt.data(), qws.d_qInnerN, size_t(nQ) * sizeof(int), cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(hWQuad.data(), qws.d_waterQuad, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(hSWO.data(), W.wO, wb, cudaMemcpyDeviceToHost));

        for (int qi = 0; qi < nQ && q4N1Missed == 0; ++qi)
        {
            const int cnt = hQCnt[qi];
            if (cnt <= 1 || cnt >= kMaxQuadInner) continue;
            const int iSt = int(hRng[qi] >> 3), iLn = int(hRng[qi] & 7U);
            std::vector<uint16_t> hRow(cnt);
            CHK(cudaMemcpy(hRow.data(), qws.d_qInner + size_t(qi) * kMaxQuadInner, size_t(cnt) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            int closeK = -1;
            for (int k = 0; k < cnt && closeK < 0; ++k)
            {
                const float4 jo = hSWO[hRow[k]];
                for (int a = 0; a < iLn; ++a)
                {
                    const float4 io = hSWO[iSt + a];
                    const float3 dr = aaMinImage(make_float3(io.x, io.y, io.z), make_float3(jo.x, jo.y, jo.z), hBox.box, hBox.invBox);
                    if (dr.x*dr.x + dr.y*dr.y + dr.z*dr.z < p.rc2) { closeK = k; break; }
                }
            }
            // Also find an in-cutoff wj in a NON-OWNED quad qj (!aaClusterOwnsPair(qi, qj))!
            int badOwnerWj = -1;
            for (int wj = 0; wj < nW && badOwnerWj < 0; ++wj)
            {
                const int qj = hWQuad[wj];
                if (qj == qi || aaClusterOwnsPair(qi, qj)) continue;
                const float4 jo = hSWO[wj];
                for (int a = 0; a < iLn; ++a)
                {
                    const float4 io = hSWO[iSt + a];
                    const float3 dr = aaMinImage(make_float3(io.x, io.y, io.z), make_float3(jo.x, jo.y, jo.z), hBox.box, hBox.invBox);
                    if (dr.x*dr.x + dr.y*dr.y + dr.z*dr.z < p.rc2) { badOwnerWj = wj; break; }
                }
            }
            if (closeK >= 0 && badOwnerWj >= 0)
            {
                // N1_q4: drop closeK from live d_qInner[qi]
                std::vector<uint16_t> rDrop = hRow;
                rDrop[closeK] = rDrop[cnt - 1];
                const int ncDrop = cnt - 1;
                CHK(cudaMemcpy(qws.d_qInner + size_t(qi) * kMaxQuadInner, rDrop.data(), size_t(ncDrop) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(qws.d_qInnerN + qi, &ncDrop, sizeof(int), cudaMemcpyHostToDevice));
                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                aaAuditQuadWaterMissedWarpKernel<<<qGrd, 128>>>(W, dBox, qws, p.rc2, rCheck * rCheck, dAcc, dPasses);
                AaAccumulators a{};
                CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                q4N1Missed = a.missedPairs;
                q4N1Flags  = a.overflowFlags;
                q4N1De     = std::fabs(evalQ4Energy() - eRefQ4);

                // N2_q4_dup: duplicate closeK in live d_qInner[qi]
                std::vector<uint16_t> rDup = hRow;
                rDup.push_back(hRow[closeK]);
                const int ncDup = cnt + 1;
                CHK(cudaMemcpy(qws.d_qInner + size_t(qi) * kMaxQuadInner, rDup.data(), size_t(ncDup) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(qws.d_qInnerN + qi, &ncDup, sizeof(int), cudaMemcpyHostToDevice));
                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                aaAuditQuadWaterMissedWarpKernel<<<qGrd, 128>>>(W, dBox, qws, p.rc2, rCheck * rCheck, dAcc, dPasses);
                CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                q4N2Dup   = a.dupPairs;
                q4N2Flags = a.overflowFlags;
                q4N2De    = std::fabs(evalQ4Energy() - eRefQ4);

                // N2_q4_owner: insert non-owned in-cutoff badOwnerWj into live d_qInner[qi] (flipped ownership!)
                std::vector<uint16_t> rOwn = hRow;
                rOwn.push_back(uint16_t(badOwnerWj));
                CHK(cudaMemcpy(qws.d_qInner + size_t(qi) * kMaxQuadInner, rOwn.data(), size_t(ncDup) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(qws.d_qInnerN + qi, &ncDup, sizeof(int), cudaMemcpyHostToDevice));
                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                aaAuditQuadWaterMissedWarpKernel<<<qGrd, 128>>>(W, dBox, qws, p.rc2, rCheck * rCheck, dAcc, dPasses);
                CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                q4N2OwnDup   = a.dupPairs;
                q4N2OwnFlags = a.overflowFlags;
                q4N2OwnDe    = std::fabs(evalQ4Energy() - eRefQ4);

                // Restore intact row
                CHK(cudaMemcpy(qws.d_qInner + size_t(qi) * kMaxQuadInner, hRow.data(), size_t(cnt) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(qws.d_qInnerN + qi, &cnt, sizeof(int), cudaMemcpyHostToDevice));
            }
        }

        // N4_q4_inner & N4_q4_outer: shrink maxQuadInner/maxQuadOuter to 4 -> MUST raise kFlagListOverflow + energy delta!
        {
            AaQuadListWorkspace qSmall = qws;
            qSmall.maxQuadInner = 4;
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            launchQuadPrune(W, qSmall, dBox, lcfgF, dAcc, 0);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            q4N4InFlags = a.overflowFlags;
            q4N4InDe    = std::fabs(evalQ4Energy() - eRefQ4);

            qSmall.maxQuadOuter = 4;
            qSmall.maxQuadInner = kMaxQuadInner;
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            launchQuadFullRebuild(W, emptyS, lws, qSmall, dBox, lcfgF, dAcc, 0);
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            q4N4OutFlags = a.overflowFlags;
            launchQuadPrune(W, qSmall, dBox, lcfgF, dAcc, 0);
            q4N4OutDe    = std::fabs(evalQ4Energy() - eRefQ4);
        }

        // --- Part 5C: M5-2 Tile16Half FP64 accuracy + L5-10 live-array controls (N1, N1_map, N2_dup, N2_owner, N4_in/out) ---
        uploadW();
        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
        CHK(cudaMemset(dPasses, 0, sizeof(int)));
        launchTile16FullRebuild(W, emptyS, lws, tws, dBox, lcfgF, dAcc, 0);
        launchTile16Prune(W, tws, dBox, lcfgF, dAcc, 0);
        launchWaterTile16HalfNb(W, dBox, tws, true, p, dAcc, 0, true, nullptr, &polyQ4);
        AaAccumulators accT16{};
        CHK(cudaMemcpy(&accT16, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
        const double eRefT16 = accT16.energy[0] + accT16.energy[1] + accT16.energy[2];

        launchWaterTile16HalfNb(W, dBox, tws, false, p, dAcc, 0, true, nullptr, &polyQ4);
        auto fT16Poly = readCanonF();
        launchWaterTile16HalfNb(W, dBox, tws, false, p, dAcc, 0, true, nullptr, &polyQ4);
        auto fT16PolyRep = readCanonF();
        float* dLut1 = nullptr;
        CHK(cudaMalloc(&dLut1, size_t(kEwaldLutSize) * sizeof(float)));
        CHK(cudaMemcpy(dLut1, hLut1, size_t(kEwaldLutSize) * sizeof(float), cudaMemcpyHostToDevice));
        launchWaterTile16HalfNb(W, dBox, tws, false, p, dAcc, 0, true, dLut1, nullptr);
        auto fT16Lut = readCanonF();
        cudaFree(dLut1);

        fp64T16Poly  = relL2(fT16Poly, fFp64);
        fp64T16Lut   = relL2(fT16Lut,  fFp64);
        t16RepeatRel = relL2(fT16Poly, fT16PolyRep);
        t16De       = std::fabs(eRefT16 - eRefFp64);
        t16Dvir     = 0.0;
        for (int c = 0; c < 6; ++c) t16Dvir = std::max(t16Dvir, std::fabs(accT16.virialForce[c] - virRefFp64[c]));
        t16Ovf      = accT16.overflowFlags;

        auto evalT16Energy = [&]() -> double {
            CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
            launchWaterTile16HalfNb(W, dBox, tws, true, p, dAcc, 0, true, nullptr, &polyQ4);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            return a.energy[0] + a.energy[1] + a.energy[2];
        };

        const int tGrd = (tws.maxTiles + 3) / 4;
        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
        aaAuditTile16WaterMissedWarpKernel<<<tGrd, 128>>>(W, dBox, tws, p.rc2, rCheck * rCheck, dAcc, dPasses);
        AaAccumulators aTClean{};
        CHK(cudaMemcpy(&aTClean, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
        t16CleanMissed = aTClean.missedPairs;
        t16CleanDup    = aTClean.dupPairs;

        int nT = 0;
        CHK(cudaMemcpy(&nT, tws.d_nTiles, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hTRng(nT);
        std::vector<int> hTCnt(nT);
        std::vector<float4> hTWO(nW);
        CHK(cudaMemcpy(hTRng.data(), tws.d_tRange, size_t(nT) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(hTCnt.data(), tws.d_tInnerN, size_t(nT) * sizeof(int), cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(hTWO.data(), W.wO, wb, cudaMemcpyDeviceToHost));

        // N1_map: corrupt d_waterTile[iStart] -> LYRA 1043 guard MUST flag missed + kFlagListStale!
        if (nT >= 2)
        {
            const int iSt0 = int(hTRng[0] >> 5);
            int badTi = 1, goodTi = 0;
            CHK(cudaMemcpy(tws.d_waterTile + iSt0, &badTi, sizeof(int), cudaMemcpyHostToDevice));
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            aaAuditTile16WaterMissedWarpKernel<<<tGrd, 128>>>(W, dBox, tws, p.rc2, rCheck * rCheck, dAcc, dPasses);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            t16N1MapMissed = a.missedPairs;
            t16N1MapFlags  = a.overflowFlags;
            CHK(cudaMemcpy(tws.d_waterTile + iSt0, &goodTi, sizeof(int), cudaMemcpyHostToDevice));
        }

        for (int ti = 0; ti < nT && t16N1Missed == 0; ++ti)
        {
            const int cnt = hTCnt[ti];
            if (cnt <= 1 || cnt >= kMaxTile16Inner) continue;
            const int iSt = int(hTRng[ti] >> 5), iLn = int(hTRng[ti] & 31U);
            std::vector<uint16_t> hRow(cnt);
            CHK(cudaMemcpy(hRow.data(), tws.d_tInner + size_t(ti) * kMaxTile16Inner, size_t(cnt) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            auto tilesClose = [&](int tj) -> bool {
                const int jSt = int(hTRng[tj] >> 5), jLn = int(hTRng[tj] & 31U);
                for (int a = 0; a < iLn; ++a)
                    for (int c = 0; c < jLn; ++c)
                    {
                        const float3 dr = aaMinImage(
                            make_float3(hTWO[iSt+a].x, hTWO[iSt+a].y, hTWO[iSt+a].z),
                            make_float3(hTWO[jSt+c].x, hTWO[jSt+c].y, hTWO[jSt+c].z),
                            hBox.box, hBox.invBox);
                        if (dr.x*dr.x + dr.y*dr.y + dr.z*dr.z < p.rc2) return true;
                    }
                return false;
            };
            int closeK = -1;
            for (int k = 0; k < cnt && closeK < 0; ++k)
                if (tilesClose(int(hRow[k]))) closeK = k;
            int badOwnerTj = -1;
            for (int tj = 0; tj < nT && badOwnerTj < 0; ++tj)
                if (tj != ti && !aaClusterOwnsPair(ti, tj) && tilesClose(tj)) badOwnerTj = tj;
            if (closeK >= 0 && badOwnerTj >= 0)
            {
                // N1_t16: drop closeK
                std::vector<uint16_t> rDrop = hRow;
                rDrop[closeK] = rDrop[cnt - 1];
                const int ncDrop = cnt - 1;
                CHK(cudaMemcpy(tws.d_tInner + size_t(ti) * kMaxTile16Inner, rDrop.data(), size_t(ncDrop) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(tws.d_tInnerN + ti, &ncDrop, sizeof(int), cudaMemcpyHostToDevice));
                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                aaAuditTile16WaterMissedWarpKernel<<<tGrd, 128>>>(W, dBox, tws, p.rc2, rCheck * rCheck, dAcc, dPasses);
                AaAccumulators a{};
                CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                t16N1Missed = a.missedPairs;
                t16N1Flags  = a.overflowFlags;
                t16N1De     = std::fabs(evalT16Energy() - eRefT16);

                // N2_t16_dup: duplicate closeK
                std::vector<uint16_t> rDup = hRow;
                rDup.push_back(hRow[closeK]);
                const int ncDup = cnt + 1;
                CHK(cudaMemcpy(tws.d_tInner + size_t(ti) * kMaxTile16Inner, rDup.data(), size_t(ncDup) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(tws.d_tInnerN + ti, &ncDup, sizeof(int), cudaMemcpyHostToDevice));
                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                aaAuditTile16WaterMissedWarpKernel<<<tGrd, 128>>>(W, dBox, tws, p.rc2, rCheck * rCheck, dAcc, dPasses);
                CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                t16N2Dup   = a.dupPairs;
                t16N2Flags = a.overflowFlags;
                t16N2De    = std::fabs(evalT16Energy() - eRefT16);

                // N2_t16_owner: insert non-owned close tj
                std::vector<uint16_t> rOwn = hRow;
                rOwn.push_back(uint16_t(badOwnerTj));
                CHK(cudaMemcpy(tws.d_tInner + size_t(ti) * kMaxTile16Inner, rOwn.data(), size_t(ncDup) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(tws.d_tInnerN + ti, &ncDup, sizeof(int), cudaMemcpyHostToDevice));
                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                aaAuditTile16WaterMissedWarpKernel<<<tGrd, 128>>>(W, dBox, tws, p.rc2, rCheck * rCheck, dAcc, dPasses);
                CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                t16N2OwnDup   = a.dupPairs;
                t16N2OwnFlags = a.overflowFlags;
                t16N2OwnDe    = std::fabs(evalT16Energy() - eRefT16);

                // Restore intact row
                CHK(cudaMemcpy(tws.d_tInner + size_t(ti) * kMaxTile16Inner, hRow.data(), size_t(cnt) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(tws.d_tInnerN + ti, &cnt, sizeof(int), cudaMemcpyHostToDevice));
            }
        }

        // N4_t16_inner & N4_t16_outer: shrink maxTileInner/maxTileOuter to 2 -> MUST raise kFlagListOverflow + dE > 1e-6!
        {
            AaTile16ListWorkspace tSmall = tws;
            tSmall.maxTileInner = 2;
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            launchTile16Prune(W, tSmall, dBox, lcfgF, dAcc, 0);
            AaAccumulators a{};
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            t16N4InFlags = a.overflowFlags;
            t16N4InDe    = std::fabs(evalT16Energy() - eRefT16);

            tSmall.maxTileOuter = 2;
            tSmall.maxTileInner = kMaxTile16Inner;
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            launchTile16FullRebuild(W, emptyS, lws, tSmall, dBox, lcfgF, dAcc, 0);
            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            t16N4OutFlags = a.overflowFlags;
            launchTile16Prune(W, tSmall, dBox, lcfgF, dAcc, 0);
            t16N4OutDe    = std::fabs(evalT16Energy() - eRefT16);
        }

        // --- Part 5D: FullTurbo v2 (Two-Zone [Core | Shell] + Tile-K1) FP64 verification & Shell-fallback proof ---
        {
            uploadW();
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            CHK(cudaMemset(dPasses, 0, sizeof(int)));
            launchTile16FullListRebuild(W, emptyS, lws, tws, dBox, lcfgF, dAcc, 0);
            launchTile16FullListPrune(W, lws, tws, dBox, lcfgF, dAcc, 0);

            // Verify Tile-K1 inner list passes exact warp-bitset audit (missed == 0, dup == 0!)
            aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0,
                p.rc2, rCheck * rCheck, dAcc, dPasses, 0.0f);
            AaAccumulators aFtClean{};
            CHK(cudaMemcpy(&aFtClean, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            ft2CleanMissed = aFtClean.missedPairs;
            ft2CleanDup    = aFtClean.dupPairs;
            ft2Ovf         = aFtClean.overflowFlags;

            // Confirm non-empty Shell zone actually exists on this box!
            std::vector<int> hInC(nW), hCoreC(nW);
            CHK(cudaMemcpy(hInC.data(), lws.d_innerCountWW, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
            CHK(cudaMemcpy(hCoreC.data(), lws.d_coreCountWW, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
            ft2ShellCountTotal = 0;
            for (int w = 0; w < nW; ++w) ft2ShellCountTotal += (hInC[w] - hCoreC[w]);

            float* dLut1 = nullptr;
            CHK(cudaMalloc(&dLut1, size_t(kEwaldLutSize) * sizeof(float)));
            CHK(cudaMemcpy(dLut1, hLut1, size_t(kEwaldLutSize) * sizeof(float), cudaMemcpyHostToDevice));

            // 1. Normal Two-Zone [Core | Shell] CalcEV=true & CalcEV=false vs exact host FP64 + 0-bit repeat (LYRA 1203 §2.4!)
            CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
            launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, true, p, dAcc, 0, dLut1, nullptr, nullptr, nullptr, lws.d_coreCountWW);
            AaAccumulators accFt2{};
            CHK(cudaMemcpy(&accFt2, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            const double eFt2 = accFt2.energy[0] + accFt2.energy[1] + accFt2.energy[2];
            launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, false, p, dAcc, 0, dLut1, nullptr, nullptr, nullptr, lws.d_coreCountWW);
            auto fFt2Prod = readCanonF();
            std::vector<float4> ft2RepA(size_t(nW) * 3), ft2RepB(size_t(nW) * 3);
            CHK(cudaMemcpy(ft2RepA.data() + 0 * nW, W.fNbO,  wb, cudaMemcpyDeviceToHost));
            CHK(cudaMemcpy(ft2RepA.data() + 1 * nW, W.fNbH1, wb, cudaMemcpyDeviceToHost));
            CHK(cudaMemcpy(ft2RepA.data() + 2 * nW, W.fNbH2, wb, cudaMemcpyDeviceToHost));
            launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, false, p, dAcc, 0, dLut1, nullptr, nullptr, nullptr, lws.d_coreCountWW);
            CHK(cudaMemcpy(ft2RepB.data() + 0 * nW, W.fNbO,  wb, cudaMemcpyDeviceToHost));
            CHK(cudaMemcpy(ft2RepB.data() + 1 * nW, W.fNbH1, wb, cudaMemcpyDeviceToHost));
            CHK(cudaMemcpy(ft2RepB.data() + 2 * nW, W.fNbH2, wb, cudaMemcpyDeviceToHost));
            ft2RepeatBitDiffs = 0;
            for (size_t k = 0; k < ft2RepA.size(); ++k)
                if (std::memcmp(&ft2RepA[k], &ft2RepB[k], sizeof(float4)) != 0) ++ft2RepeatBitDiffs;
            fp64Ft2Lut = relL2(fFt2Prod, fFp64);
            ft2De      = std::fabs(eFt2 - eRefFp64);
            ft2Dvir    = 0.0;
            for (int c = 0; c < 6; ++c) ft2Dvir = std::max(ft2Dvir, std::fabs(accFt2.virialForce[c] - virRefFp64[c]));

            // 2. Shell-fallback proof (NEON Guardrail #2): set d_coreCountWW = 0 so EVERY pair (incl. ALL rOO < rc!)
            //    executes through Zone B [nCore..nTot) -> MUST match FP64 & Zone A Core with ZERO CoreGuaranteed drop!
            CHK(cudaMemset(lws.d_coreCountWW, 0, size_t(nW) * sizeof(int)));
            CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
            launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, true, p, dAcc, 0, dLut1, nullptr, nullptr, nullptr, lws.d_coreCountWW);
            AaAccumulators accFb{};
            CHK(cudaMemcpy(&accFb, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            const double eFb = accFb.energy[0] + accFb.energy[1] + accFb.energy[2];
            launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, false, p, dAcc, 0, dLut1, nullptr, nullptr, nullptr, lws.d_coreCountWW);
            auto fFt2Fb = readCanonF();
            fp64Ft2ShellFb   = relL2(fFt2Fb, fFp64);
            ft2ShellFbVsCore = relL2(fFt2Fb, fFt2Prod);
            ft2ShellFbDe     = std::fabs(eFb - eRefFp64);
            ft2ShellFbDvir   = 0.0;
            for (int c = 0; c < 6; ++c) ft2ShellFbDvir = std::max(ft2ShellFbDvir, std::fabs(accFb.virialForce[c] - virRefFp64[c]));

            // 3. Tile-K1 full-outer overflow negative control (N4)
            AaTile16ListWorkspace tSmallF = tws;
            tSmallF.maxTileFullOuter = 2;
            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
            launchTile16FullListRebuild(W, emptyS, lws, tSmallF, dBox, lcfgF, dAcc, 0);
            AaAccumulators aN4{};
            CHK(cudaMemcpy(&aN4, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            ft2N4OutFlags = aN4.overflowFlags;

            // --- Part 5E & 5F: Clean carved-cavity (r_min >= 0.30 nm) 8-atom Solute + Solvent -> Pillar 3 (4-thr K3a PME) & Pillar 2 (Multi-blk L1 LUT K2_SW) ---
            {
                const int nSol = 8;
                AaSoluteArrays ST{};
                ST.nSolute = nSol;
                std::vector<float4> hSxq(nSol);
                std::vector<int> hSat(nSol);
                const float hCharges[8] = { -0.45f, +0.30f, -0.25f, +0.20f, +0.15f, -0.10f, +0.10f, +0.05f };
                for (int s = 0; s < nSol; ++s)
                {
                    hSxq[s] = make_float4(1.05f + 0.14f * float(s), 1.40f + 0.09f * std::sin(float(s)), 1.60f + 0.07f * std::cos(float(s)), hCharges[s]);
                    hSat[s] = (s & 1) ? 1 : 0; // 2 solute types + type 2 = OW
                }
                // Carve 0.32 nm cavity, then insert 5 physical close-contact waters matching DDAO's real contact spectrum
                // (LYRA 1617 §5.7: r_min_O <= 0.20 nm [DDAO 0.2049], r_min_H <= 0.17 nm [DDAO 0.1725], >= 5 O contacts < 0.27 nm!)
                std::vector<float4> wsO, wsH1, wsH2;
                std::vector<int> wsOrig;
                const double L64c = double(L), invL64c = 1.0 / L64c;
                auto minR2Sol = [&](const float4& a, const float4& b) -> double {
                    double dx = double(a.x) - double(b.x); dx -= std::rint(dx * invL64c) * L64c;
                    double dy = double(a.y) - double(b.y); dy -= std::rint(dy * invL64c) * L64c;
                    double dz = double(a.z) - double(b.z); dz -= std::rint(dz * invL64c) * L64c;
                    return dx*dx + dy*dy + dz*dz;
                };
                for (int w = 0; w < nW; ++w)
                {
                    double wMin2 = 1.0e9;
                    for (int s = 0; s < nSol; ++s)
                    {
                        wMin2 = std::min(wMin2, minR2Sol(hSxq[s], wO[w]));
                        wMin2 = std::min(wMin2, minR2Sol(hSxq[s], wH1[w]));
                        wMin2 = std::min(wMin2, minR2Sol(hSxq[s], wH2[w]));
                    }
                    if (wMin2 >= 0.32 * 0.32)
                    {
                        wsO.push_back(wO[w]);
                        wsH1.push_back(wH1[w]);
                        wsH2.push_back(wH2[w]);
                        wsOrig.push_back(int(wsO.size()) - 1);
                    }
                }
                auto addCloseWater = [&](float ox, float oy, float oz, float ux, float uy, float uz, float vx, float vy, float vz) {
                    // Exact TIP3P rigid geometry: dOH = 0.09572 nm, half-angle = 52.26 deg (cos=0.61208, sin=0.79080)
                    const float cH = 0.09572f * 0.61208f;
                    const float sH = 0.09572f * 0.79080f;
                    wsO.push_back(make_float4(ox, oy, oz, 0.0f));
                    wsH1.push_back(make_float4(ox + cH * ux + sH * vx, oy + cH * uy + sH * vy, oz + cH * uz + sH * vz, 0.0f));
                    wsH2.push_back(make_float4(ox + cH * ux - sH * vx, oy + cH * uy - sH * vy, oz + cH * uz - sH * vz, 0.0f));
                    wsOrig.push_back(int(wsO.size()) - 1);
                };
                // 1) Solute-O contact at exact 0.195 nm (<= 0.20 nm!), H pointing outward (+y)
                addCloseWater(hSxq[0].x, hSxq[0].y + 0.195f, hSxq[0].z,  0.0f, 1.0f, 0.0f,  0.0f, 0.0f, 1.0f);
                // 2) Solute-H H-bond contact at exact 0.165 nm (<= 0.17 nm!): O at -0.26072 nm along -y, H1 straight toward solute 1!
                {
                    const float ox = hSxq[1].x, oy = hSxq[1].y - 0.26072f, oz = hSxq[1].z;
                    wsO.push_back(make_float4(ox, oy, oz, 0.0f));
                    wsH1.push_back(make_float4(ox, oy + 0.09572f, oz, 0.0f)); // r(s1, H1) = 0.16500 nm!
                    // H2 at 104.52 deg from +y -> cos(104.52)=-0.25072, sin(104.52)=0.96806 along +z
                    wsH2.push_back(make_float4(ox, oy - 0.09572f * 0.25072f, oz + 0.09572f * 0.96806f, 0.0f));
                    wsOrig.push_back(int(wsO.size()) - 1);
                }
                // 3-5) Three more realistic solute-O contacts in [0.23, 0.265] nm (gives >= 5 solute-O contacts < 0.27 nm!)
                addCloseWater(hSxq[2].x, hSxq[2].y, hSxq[2].z + 0.235f,  0.0f, 0.0f, 1.0f,  0.0f, 1.0f, 0.0f);
                addCloseWater(hSxq[4].x, hSxq[4].y, hSxq[4].z - 0.248f,  0.0f, 0.0f,-1.0f,  0.0f, 1.0f, 0.0f);
                addCloseWater(hSxq[6].x, hSxq[6].y + 0.262f, hSxq[6].z,  0.0f, 1.0f, 0.0f,  0.0f, 0.0f, 1.0f);

                nWSolKept = int(wsO.size());
                double minRO2 = 1.0e9, minRH2 = 1.0e9;
                solContactsUnder027 = 0;
                for (int w = 0; w < nWSolKept; ++w)
                {
                    for (int s = 0; s < nSol; ++s)
                    {
                        const double r2o = minR2Sol(hSxq[s], wsO[w]);
                        minRO2 = std::min(minRO2, r2o);
                        if (r2o < 0.27 * 0.27) ++solContactsUnder027;
                        minRH2 = std::min(minRH2, minR2Sol(hSxq[s], wsH1[w]));
                        minRH2 = std::min(minRH2, minR2Sol(hSxq[s], wsH2[w]));
                    }
                }
                solMinRO_nm = std::sqrt(minRO2);
                solMinRH_nm = std::sqrt(minRH2);

                AaWaterArrays WSol{};
                WSol.nWaters = nWSolKept;
                const size_t wsb = size_t(nWSolKept) * sizeof(float4);
                CHK(cudaMalloc(&WSol.wO, wsb)); CHK(cudaMalloc(&WSol.wH1, wsb)); CHK(cudaMalloc(&WSol.wH2, wsb));
                CHK(cudaMalloc(&WSol.vO, wsb)); CHK(cudaMalloc(&WSol.vH1, wsb)); CHK(cudaMalloc(&WSol.vH2, wsb));
                CHK(cudaMalloc(&WSol.fNbO, wsb)); CHK(cudaMalloc(&WSol.fNbH1, wsb)); CHK(cudaMalloc(&WSol.fNbH2, wsb));
                CHK(cudaMalloc(&WSol.fPmeO, wsb)); CHK(cudaMalloc(&WSol.fPmeH1, wsb)); CHK(cudaMalloc(&WSol.fPmeH2, wsb));
                CHK(cudaMalloc(&WSol.origIdx, size_t(nWSolKept) * sizeof(int)));
                CHK(cudaMemcpy(WSol.wO,  wsO.data(),  wsb, cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(WSol.wH1, wsH1.data(), wsb, cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(WSol.wH2, wsH2.data(), wsb, cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(WSol.origIdx, wsOrig.data(), size_t(nWSolKept) * sizeof(int), cudaMemcpyHostToDevice));
                CHK(cudaMemset(WSol.vO, 0, wsb)); CHK(cudaMemset(WSol.vH1, 0, wsb)); CHK(cudaMemset(WSol.vH2, 0, wsb));
                CHK(cudaMemset(WSol.fNbO, 0, wsb)); CHK(cudaMemset(WSol.fNbH1, 0, wsb)); CHK(cudaMemset(WSol.fNbH2, 0, wsb));
                CHK(cudaMemset(WSol.fPmeO, 0, wsb)); CHK(cudaMemset(WSol.fPmeH1, 0, wsb)); CHK(cudaMemset(WSol.fPmeH2, 0, wsb));

                AaPhysicsParams pSol = p;
                pSol.nAtomTypes = 3;
                pSol.owTypeIdx  = 2;
                std::vector<float> hC6(9, 0.0f), hC12(9, 0.0f);
                hC6[0*3+2] = hC6[2*3+0] = 2.0e-3f; hC12[0*3+2] = hC12[2*3+0] = 2.2e-6f;
                hC6[1*3+2] = hC6[2*3+1] = 1.5e-3f; hC12[1*3+2] = hC12[2*3+1] = 1.4e-6f;
                hC6[0*3+0] = 1.8e-3f; hC12[0*3+0] = 1.9e-6f;
                hC6[0*3+1] = hC6[1*3+0] = 1.6e-3f; hC12[0*3+1] = hC12[1*3+0] = 1.6e-6f;
                hC6[1*3+1] = 1.2e-3f; hC12[1*3+1] = 1.1e-6f;

                CHK(cudaMalloc(&ST.xq, size_t(nSol) * sizeof(float4)));
                CHK(cudaMalloc(&ST.vm, size_t(nSol) * sizeof(float4)));
                CHK(cudaMalloc(&ST.fNb, size_t(nSol) * sizeof(float4)));
                CHK(cudaMalloc(&ST.fPme, size_t(nSol) * sizeof(float4)));
                CHK(cudaMalloc(&ST.atomType, size_t(nSol) * sizeof(int)));
                CHK(cudaMalloc(&ST.c6Table, hC6.size() * sizeof(float)));
                CHK(cudaMalloc(&ST.c12Table, hC12.size() * sizeof(float)));
                CHK(cudaMemcpy(ST.xq, hSxq.data(), size_t(nSol) * sizeof(float4), cudaMemcpyHostToDevice));
                CHK(cudaMemset(ST.vm, 0, size_t(nSol) * sizeof(float4)));
                CHK(cudaMemset(ST.fNb, 0, size_t(nSol) * sizeof(float4)));
                CHK(cudaMemset(ST.fPme, 0, size_t(nSol) * sizeof(float4)));
                CHK(cudaMemcpy(ST.atomType, hSat.data(), size_t(nSol) * sizeof(int), cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(ST.c6Table, hC6.data(), hC6.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(ST.c12Table, hC12.data(), hC12.size() * sizeof(float), cudaMemcpyHostToDevice));

                // Part 5E: M5v Pillar 1 — Lean 6-thr fused K3a spread + 2-thr fused K3c gather + PFA-52 FFT
                //   (a) Clean WSol (L=3.6 nm -> exercises BOTH span<=6 AND span>6 fallback!) vs exact host-FP64 SPME (<4e-6) + descriptive vs cuFFT!
                //   (b) Split-water 6.0 nm box (>= 200 split waters, h=0.1154 nm -> 100% span<=6 production fast path!) vs exact host-FP64 SPME (<4e-6)!
                AaPmePlan pmePlan{};
                if (!createAaPmePlan(pmePlan, 52, 52, 52, 0)) std::exit(3);
                // (a) Clean WSol (L=3.6 nm)
                std::vector<double> fPmeWatFp64, fPmeSolFp64;
                double ePmeFp64 = 0.0, virPmeFp64[6] = {0, 0, 0, 0, 0, 0};
                computeSpmeRefFp64(wsO, wsH1, wsH2, hSxq, double(L), 52, pSol, fPmeWatFp64, fPmeSolFp64, ePmeFp64, virPmeFp64);

                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                launchPmeStep(pmePlan, WSol, ST, dBox, true, pSol, dAcc, 0, false);
                AaAccumulators accPmeRef{};
                CHK(cudaMemcpy(&accPmeRef, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                std::vector<float4> pmeRefW(size_t(nWSolKept) * 3), pmeRefS(nSol);
                CHK(cudaMemcpy(pmeRefW.data() + 0 * nWSolKept, WSol.fPmeO,  wsb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(pmeRefW.data() + 1 * nWSolKept, WSol.fPmeH1, wsb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(pmeRefW.data() + 2 * nWSolKept, WSol.fPmeH2, wsb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(pmeRefS.data(), ST.fPme, size_t(nSol) * sizeof(float4), cudaMemcpyDeviceToHost));

                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                launchPmeStepFft52(pmePlan, WSol, ST, dBox, true, pSol, dAcc, 0, true);
                AaAccumulators accPmeAll4{};
                CHK(cudaMemcpy(&accPmeAll4, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                pmeAll4Ovf      = accPmeAll4.overflowFlags;
                pmeAll4De       = std::fabs(accPmeAll4.energy[kEnerPmeRecip] - accPmeRef.energy[kEnerPmeRecip]);
                pmeFusedDeFp64  = std::fabs(accPmeAll4.energy[kEnerPmeRecip] - ePmeFp64);
                pmeAll4Dvir     = 0.0;
                pmeFusedDvirFp64 = 0.0;
                for (int c = 0; c < 6; ++c)
                {
                    pmeAll4Dvir      = std::max(pmeAll4Dvir,      std::fabs(accPmeAll4.virialPme[c] - accPmeRef.virialPme[c]));
                    pmeFusedDvirFp64 = std::max(pmeFusedDvirFp64, std::fabs(accPmeAll4.virialPme[c] - virPmeFp64[c]));
                }

                launchPmeStepFft52(pmePlan, WSol, ST, dBox, false, pSol, dAcc, 0, true);
                std::vector<float4> pmeFAW(size_t(nWSolKept) * 3), pmeFAS(nSol);
                CHK(cudaMemcpy(pmeFAW.data() + 0 * nWSolKept, WSol.fPmeO,  wsb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(pmeFAW.data() + 1 * nWSolKept, WSol.fPmeH1, wsb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(pmeFAW.data() + 2 * nWSolKept, WSol.fPmeH2, wsb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(pmeFAS.data(), ST.fPme, size_t(nSol) * sizeof(float4), cudaMemcpyDeviceToHost));

                double numP = 0.0, denP = 0.0, numP64 = 0.0, denP64 = 0.0;
                for (int w = 0; w < nWSolKept; ++w)
                {
                    for (int a = 0; a < 3; ++a)
                    {
                        const size_t k = size_t(a) * nWSolKept + w;
                        const double dx = double(pmeFAW[k].x) - double(pmeRefW[k].x);
                        const double dy = double(pmeFAW[k].y) - double(pmeRefW[k].y);
                        const double dz = double(pmeFAW[k].z) - double(pmeRefW[k].z);
                        numP += dx*dx + dy*dy + dz*dz;
                        denP += double(pmeRefW[k].x)*pmeRefW[k].x + double(pmeRefW[k].y)*pmeRefW[k].y + double(pmeRefW[k].z)*pmeRefW[k].z;
                        const double rx = fPmeWatFp64[size_t(w)*9 + a*3 + 0];
                        const double ry = fPmeWatFp64[size_t(w)*9 + a*3 + 1];
                        const double rz = fPmeWatFp64[size_t(w)*9 + a*3 + 2];
                        const double e64x = double(pmeFAW[k].x) - rx, e64y = double(pmeFAW[k].y) - ry, e64z = double(pmeFAW[k].z) - rz;
                        numP64 += e64x*e64x + e64y*e64y + e64z*e64z;
                        denP64 += rx*rx + ry*ry + rz*rz;
                    }
                }
                for (int s = 0; s < nSol; ++s)
                {
                    const double dx = double(pmeFAS[s].x) - double(pmeRefS[s].x);
                    const double dy = double(pmeFAS[s].y) - double(pmeRefS[s].y);
                    const double dz = double(pmeFAS[s].z) - double(pmeRefS[s].z);
                    numP += dx*dx + dy*dy + dz*dz;
                    denP += double(pmeRefS[s].x)*pmeRefS[s].x + double(pmeRefS[s].y)*pmeRefS[s].y + double(pmeRefS[s].z)*pmeRefS[s].z;
                    const double rx = fPmeSolFp64[s*3+0], ry = fPmeSolFp64[s*3+1], rz = fPmeSolFp64[s*3+2];
                    const double e64x = double(pmeFAS[s].x) - rx, e64y = double(pmeFAS[s].y) - ry, e64z = double(pmeFAS[s].z) - rz;
                    numP64 += e64x*e64x + e64y*e64y + e64z*e64z;
                    denP64 += rx*rx + ry*ry + rz*rz;
                }
                pmeAll4VsCufftRel = (denP   > 0.0) ? std::sqrt(numP   / denP)   : 999.0;
                pmeFusedVsFp64Rel = (denP64 > 0.0) ? std::sqrt(numP64 / denP64) : 999.0;

                // (b) Split-water 6.0 nm PME test (VERA 1737 §2 + LYRA 1754 §7.4: h = 0.1154 nm > dOH -> 100% fused span<=6 path on >= 200 split waters!)
                {
                    const float L6 = 6.0f;
                    const AaBoxState box6 = makeAaBoxState(L6, L6, L6);
                    AaBoxState* dBox6 = nullptr;
                    CHK(cudaMalloc(&dBox6, sizeof(AaBoxState)));
                    CHK(cudaMemcpy(dBox6, &box6, sizeof(AaBoxState), cudaMemcpyHostToDevice));
                    std::vector<float4> spO6 = wsO, spH16 = wsH1, spH26 = wsH2;
                    pmeSplit6nmCount = 0;
                    for (int w = 0; w < nWSolKept; ++w)
                    {
                        // Place waters across [0, L6) keeping rigid geometry, then explicitly split ~50% across +/- L6 boundaries!
                        const float shiftX = (L6 / L - 1.0f) * spO6[w].x;
                        const float shiftY = (L6 / L - 1.0f) * spO6[w].y;
                        const float shiftZ = (L6 / L - 1.0f) * spO6[w].z;
                        spO6[w].x  += shiftX; spO6[w].y  += shiftY; spO6[w].z  += shiftZ;
                        spH16[w].x += shiftX; spH16[w].y += shiftY; spH16[w].z += shiftZ;
                        spH26[w].x += shiftX; spH26[w].y += shiftY; spH26[w].z += shiftZ;
                        if ((w & 1) == 0)
                        {
                            spH16[w].x += (w % 4 == 0) ? L6 : -L6;
                            spH26[w].y += (w % 6 == 0) ? -L6 : L6;
                            if (w % 3 == 0) spH26[w].z += L6;
                            ++pmeSplit6nmCount;
                        }
                    }
                    // Deliberately place split waters along ALL 3 axes (X/Y/Z faces, opposite sides of a face, edge, AND corner, LYRA 2006 §1!)
                    if (nWSolKept >= 8)
                    {
                        const float cH = 0.09572f * 0.61208f, sH = 0.09572f * 0.79080f;
                        // 0: X-face split (O near L6, H1 wrapped across 0)
                        spO6[0]  = make_float4(5.98f, 1.50f, 1.50f, 0.0f);
                        spH16[0] = make_float4(5.98f + cH - L6, 1.50f + sH, 1.50f, 0.0f);
                        spH26[0] = make_float4(5.98f + cH - L6, 1.50f - sH, 1.50f, 0.0f);
                        // 1: Y-face split (O near 0, H1 wrapped across L6)
                        spO6[1]  = make_float4(2.10f, 0.02f, 1.80f, 0.0f);
                        spH16[1] = make_float4(2.10f + sH, 0.02f - cH + L6, 1.80f, 0.0f);
                        spH26[1] = make_float4(2.10f - sH, 0.02f - cH + L6, 1.80f, 0.0f);
                        // 2: Z-face split (O near L6, H1 wrapped across 0)
                        spO6[2]  = make_float4(2.60f, 2.20f, 5.98f, 0.0f);
                        spH16[2] = make_float4(2.60f, 2.20f + sH, 5.98f + cH - L6, 0.0f);
                        spH26[2] = make_float4(2.60f, 2.20f - sH, 5.98f + cH - L6, 0.0f);
                        // 3: H1 and H2 on OPPOSITE sides of the X=0/L6 face! (O at 0.01, H1 at 5.95, H2 at 0.07)
                        spO6[3]  = make_float4(0.01f, 3.10f, 2.40f, 0.0f);
                        spH16[3] = make_float4(0.01f - sH + L6, 3.10f + cH, 2.40f, 0.0f);
                        spH26[3] = make_float4(0.01f + sH,      3.10f + cH, 2.40f, 0.0f);
                        // 4: Edge split (X & Y faces simultaneously: O near (5.98, 5.98, 2.90))
                        spO6[4]  = make_float4(5.98f, 5.98f, 2.90f, 0.0f);
                        spH16[4] = make_float4(5.98f + 0.06f - L6, 5.98f + 0.075f - L6, 2.90f, 0.0f);
                        spH26[4] = make_float4(5.98f + 0.075f - L6, 5.98f - 0.06f, 2.90f, 0.0f);
                        // 5: Corner split (X, Y, Z faces simultaneously: O near (5.98, 5.98, 5.98))
                        spO6[5]  = make_float4(5.98f, 5.98f, 5.98f, 0.0f);
                        spH16[5] = make_float4(5.98f + 0.055f - L6, 5.98f + 0.055f - L6, 5.98f + 0.055f - L6, 0.0f);
                        spH26[5] = make_float4(5.98f - 0.03f, 5.98f + 0.07f - L6, 5.98f - 0.05f, 0.0f);
                    }
                    std::vector<double> fSpW64, fSpS64;
                    double eSp64 = 0.0, virSp64[6] = {0, 0, 0, 0, 0, 0};
                    computeSpmeRefFp64(spO6, spH16, spH26, hSxq, double(L6), 52, pSol, fSpW64, fSpS64, eSp64, virSp64);

                    CHK(cudaMemcpy(WSol.wO,  spO6.data(),  wsb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(WSol.wH1, spH16.data(), wsb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(WSol.wH2, spH26.data(), wsb, cudaMemcpyHostToDevice));
                    int* dSpPaths = nullptr; int* dGaPaths = nullptr;
                    CHK(cudaMalloc(&dSpPaths, 2 * sizeof(int)));
                    CHK(cudaMalloc(&dGaPaths, 2 * sizeof(int)));
                    CHK(cudaMemset(dSpPaths, 0, 2 * sizeof(int)));
                    CHK(cudaMemset(dGaPaths, 0, 2 * sizeof(int)));
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    // Positive test with CountPaths=true proving 100% fused path (fallback==0) on 6.0 nm box!
                    launchPmeFused6Fft52Test<true, true>(pmePlan, WSol, ST, dBox6, true, pSol, dAcc, 0, dSpPaths, dGaPaths);
                    CHK(cudaMemcpy(pmeSplitSpreadPaths, dSpPaths, 2 * sizeof(int), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(pmeSplitGatherPaths, dGaPaths, 2 * sizeof(int), cudaMemcpyDeviceToHost));
                    AaAccumulators accSp{};
                    CHK(cudaMemcpy(&accSp, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    pmeSplit6nmOvf    = accSp.overflowFlags;
                    pmeSplit6nmDeFp64 = std::fabs(accSp.energy[kEnerPmeRecip] - eSp64);
                    pmeSplit6nmDvirFp64 = 0.0;
                    for (int c = 0; c < 6; ++c) pmeSplit6nmDvirFp64 = std::max(pmeSplit6nmDvirFp64, std::fabs(accSp.virialPme[c] - virSp64[c]));

                    auto readPmeErrVsSp64 = [&]() -> double {
                        CHK(cudaMemcpy(pmeFAW.data() + 0 * nWSolKept, WSol.fPmeO,  wsb, cudaMemcpyDeviceToHost));
                        CHK(cudaMemcpy(pmeFAW.data() + 1 * nWSolKept, WSol.fPmeH1, wsb, cudaMemcpyDeviceToHost));
                        CHK(cudaMemcpy(pmeFAW.data() + 2 * nWSolKept, WSol.fPmeH2, wsb, cudaMemcpyDeviceToHost));
                        CHK(cudaMemcpy(pmeFAS.data(), ST.fPme, size_t(nSol) * sizeof(float4), cudaMemcpyDeviceToHost));
                        double numSp = 0.0, denSp = 0.0;
                        for (int w = 0; w < nWSolKept; ++w)
                            for (int a = 0; a < 3; ++a)
                            {
                                const size_t k = size_t(a) * nWSolKept + w;
                                const double rx = fSpW64[size_t(w)*9 + a*3 + 0], ry = fSpW64[size_t(w)*9 + a*3 + 1], rz = fSpW64[size_t(w)*9 + a*3 + 2];
                                const double ex = double(pmeFAW[k].x) - rx, ey = double(pmeFAW[k].y) - ry, ez = double(pmeFAW[k].z) - rz;
                                numSp += ex*ex + ey*ey + ez*ez; denSp += rx*rx + ry*ry + rz*rz;
                            }
                        for (int s = 0; s < nSol; ++s)
                        {
                            const double rx = fSpS64[s*3+0], ry = fSpS64[s*3+1], rz = fSpS64[s*3+2];
                            const double ex = double(pmeFAS[s].x) - rx, ey = double(pmeFAS[s].y) - ry, ez = double(pmeFAS[s].z) - rz;
                            numSp += ex*ex + ey*ey + ez*ez; denSp += rx*rx + ry*ry + rz*rz;
                        }
                        return (denSp > 0.0) ? std::sqrt(numSp / denSp) : 999.0;
                    };

                    launchPmeStepFft52(pmePlan, WSol, ST, dBox6, false, pSol, dAcc, 0, true);
                    pmeSplit6nmVsFp64Rel = readPmeErrVsSp64();

                    // N-Control (LYRA 2006 §1): HealSplit=false on the exact same 6.0 nm split-water box -> MUST FAIL vs host FP64!
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    launchPmeFused6Fft52Test<false, false>(pmePlan, WSol, ST, dBox6, true, pSol, dAcc, 0, nullptr, nullptr);
                    AaAccumulators accNoH{};
                    CHK(cudaMemcpy(&accNoH, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    pmeSplitNoHealDe        = std::fabs(accNoH.energy[kEnerPmeRecip] - eSp64);
                    pmeSplitNoHealVsFp64Rel = readPmeErrVsSp64();

                    cudaFree(dSpPaths); cudaFree(dGaPaths);
                    // Restore original WSol coords for Part 5F!
                    CHK(cudaMemcpy(WSol.wO,  wsO.data(),  wsb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(WSol.wH1, wsH1.data(), wsb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(WSol.wH2, wsH2.data(), wsb, cudaMemcpyHostToDevice));
                    cudaFree(dBox6);
                }

                // Part 5F: M5u Pillar 2 — Multi-block L1 LUT1536 K2_SW + K2_SS + K4 vs exact host FP64 (clean r_min >= 0.30 nm)!
                AaSoluteExclTable sExcl{};
                sExcl.nSolute = nSol; sExcl.wordsPerRow = 1;
                std::vector<uint32_t> hMask(nSol, 0U);
                for (int a = 0; a < nSol; ++a)
                    for (int b = 0; b < nSol; ++b)
                        if (std::abs(a - b) <= 3 && a != b) hMask[a] |= (1U << b);
                CHK(cudaMalloc(&sExcl.d_mask, size_t(nSol) * sizeof(uint32_t)));
                CHK(cudaMemcpy(sExcl.d_mask, hMask.data(), size_t(nSol) * sizeof(uint32_t), cudaMemcpyHostToDevice));

                std::vector<AaHarmBond> hBonds;
                for (int a = 0; a < nSol - 1; ++a) hBonds.push_back(AaHarmBond{a, a + 1, 0.15f, 250000.0f});
                std::vector<AaHarmAngle> hAngles;
                for (int a = 0; a < nSol - 2; ++a) hAngles.push_back(AaHarmAngle{a, a + 1, a + 2, 1.91f, 450.0f});
                std::vector<AaPeriodicDih> hDihs;
                for (int a = 0; a < nSol - 3; ++a) hDihs.push_back(AaPeriodicDih{a, a + 1, a + 2, a + 3, 0.0f, 3.5f, 3, (a == 0) ? 1 : 0});
                std::vector<AaPair14> hP14;
                for (int a = 0; a < nSol - 3; ++a)
                    hP14.push_back(AaPair14{a, a + 3, 0.5f * 1.5e-3f, 0.5f * 1.5e-6f, float(0.8333333 * double(pSol.fc) * double(hCharges[a]) * double(hCharges[a + 3]))});

                AaBondedLists BT{};
                BT.nBonds = int(hBonds.size()); BT.nAngles = int(hAngles.size());
                BT.nDihs  = int(hDihs.size());  BT.nPairs14 = int(hP14.size());
                CHK(cudaMalloc(&BT.d_bonds,   hBonds.size()  * sizeof(AaHarmBond)));
                CHK(cudaMalloc(&BT.d_angles,  hAngles.size() * sizeof(AaHarmAngle)));
                CHK(cudaMalloc(&BT.d_dihs,    hDihs.size()   * sizeof(AaPeriodicDih)));
                CHK(cudaMalloc(&BT.d_pairs14, hP14.size()    * sizeof(AaPair14)));
                CHK(cudaMemcpy(BT.d_bonds,   hBonds.data(),  hBonds.size()  * sizeof(AaHarmBond),    cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(BT.d_angles,  hAngles.data(), hAngles.size() * sizeof(AaHarmAngle),   cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(BT.d_dihs,    hDihs.data(),   hDihs.size()   * sizeof(AaPeriodicDih), cudaMemcpyHostToDevice));
                CHK(cudaMemcpy(BT.d_pairs14, hP14.data(),    hP14.size()    * sizeof(AaPair14),      cudaMemcpyHostToDevice));

                std::vector<double> fSolRef(size_t(nSol) * 3, 0.0), fWatRef(size_t(nWSolKept) * 9, 0.0);
                double eSolRef = 0.0, virSolRef[6] = {0, 0, 0, 0, 0, 0};
                {
                    const double L64 = double(L), invL64 = 1.0 / L64, rc64 = double(pSol.rc), rc2_64 = rc64 * rc64;
                    const double beta64 = double(pSol.ewaldBeta), tbos64 = double(pSol.twoBetaOverSqrtPi), sh64 = double(pSol.ewaldShift);
                    auto minImg64 = [&](double ax, double ay, double az, double bx, double by, double bz, double& dx, double& dy, double& dz) {
                        dx = ax - bx; dx -= std::rint(dx * invL64) * L64;
                        dy = ay - by; dy -= std::rint(dy * invL64) * L64;
                        dz = az - bz; dz -= std::rint(dz * invL64) * L64;
                    };
                    auto addLjCoul64 = [&](double dx, double dy, double dz, double c6, double c12, double fcQ,
                                           double& fx, double& fy, double& fz, double& eAcc) {
                        const double r2 = dx*dx + dy*dy + dz*dz;
                        if (r2 >= rc2_64) { fx = fy = fz = 0.0; return; }
                        const double r = std::sqrt(r2), invR = 1.0 / r, invR2 = 1.0 / r2;
                        double fTot = 0.0;
                        if (c6 != 0.0 || c12 != 0.0)
                        {
                            double fLj = 0.0, vLj = 0.0;
                            aaEvalForceSwitchLjFp64(r, c6, c12, pSol, fLj, vLj);
                            fTot += fLj;
                            eAcc += vLj;
                        }
                        if (fcQ != 0.0)
                        {
                            const double br = beta64 * r;
                            const double ef = std::erfc(br);
                            const double ex = std::exp(-br * br);
                            fTot += fcQ * (ef * invR + tbos64 * ex) * invR2;
                            eAcc += fcQ * (ef * invR - sh64);
                        }
                        fx = fTot * dx; fy = fTot * dy; fz = fTot * dz;
                        virSolRef[0] += -0.5 * dx * fx; virSolRef[1] += -0.5 * dy * fy; virSolRef[2] += -0.5 * dz * fz;
                        virSolRef[3] += -0.5 * dx * fy; virSolRef[4] += -0.5 * dx * fz; virSolRef[5] += -0.5 * dy * fz;
                    };
                    for (int s = 0; s < nSol; ++s)
                    {
                        const double xs = hSxq[s].x, ys = hSxq[s].y, zs = hSxq[s].z, qs = hSxq[s].w;
                        const double c6sO  = hC6[hSat[s] * 3 + 2], c12sO = hC12[hSat[s] * 3 + 2];
                        for (int w = 0; w < nWSolKept; ++w)
                        {
                            const double sx = std::rint((xs - double(wsO[w].x)) * invL64) * L64;
                            const double sy = std::rint((ys - double(wsO[w].y)) * invL64) * L64;
                            const double sz = std::rint((zs - double(wsO[w].z)) * invL64) * L64;
                            const double xss = xs - sx, yss = ys - sy, zss = zs - sz;
                            double fx, fy, fz;
                            addLjCoul64(xss - wsO[w].x, yss - wsO[w].y, zss - wsO[w].z, c6sO, c12sO, double(pSol.fc) * qs * double(pSol.qO), fx, fy, fz, eSolRef);
                            fSolRef[s*3+0]+=fx; fSolRef[s*3+1]+=fy; fSolRef[s*3+2]+=fz;
                            fWatRef[w*9+0]-=fx; fWatRef[w*9+1]-=fy; fWatRef[w*9+2]-=fz;
                            addLjCoul64(xss - wsH1[w].x, yss - wsH1[w].y, zss - wsH1[w].z, 0.0, 0.0, double(pSol.fc) * qs * double(pSol.qH), fx, fy, fz, eSolRef);
                            fSolRef[s*3+0]+=fx; fSolRef[s*3+1]+=fy; fSolRef[s*3+2]+=fz;
                            fWatRef[w*9+3]-=fx; fWatRef[w*9+4]-=fy; fWatRef[w*9+5]-=fz;
                            addLjCoul64(xss - wsH2[w].x, yss - wsH2[w].y, zss - wsH2[w].z, 0.0, 0.0, double(pSol.fc) * qs * double(pSol.qH), fx, fy, fz, eSolRef);
                            fSolRef[s*3+0]+=fx; fSolRef[s*3+1]+=fy; fSolRef[s*3+2]+=fz;
                            fWatRef[w*9+6]-=fx; fWatRef[w*9+7]-=fy; fWatRef[w*9+8]-=fz;
                        }
                    }
                    for (int a = 0; a < nSol; ++a)
                    {
                        for (int b = a + 1; b < nSol; ++b)
                        {
                            double dx, dy, dz;
                            minImg64(hSxq[a].x, hSxq[a].y, hSxq[a].z, hSxq[b].x, hSxq[b].y, hSxq[b].z, dx, dy, dz);
                            const bool isEx = ((hMask[a] >> b) & 1U) != 0U;
                            double fx = 0.0, fy = 0.0, fz = 0.0;
                            if (isEx)
                            {
                                const double r2 = dx*dx + dy*dy + dz*dz, r = std::sqrt(r2), br = beta64 * r;
                                const double fcQ = double(pSol.fc) * double(hSxq[a].w) * double(hSxq[b].w);
                                const double fE  = fcQ * (tbos64 * std::exp(-br*br) - std::erf(br) / r) / r2;
                                eSolRef += fcQ * (-std::erf(br) / r);
                                fx = fE * dx; fy = fE * dy; fz = fE * dz;
                                virSolRef[0]+=-0.5*dx*fx; virSolRef[1]+=-0.5*dy*fy; virSolRef[2]+=-0.5*dz*fz;
                                virSolRef[3]+=-0.5*dx*fy; virSolRef[4]+=-0.5*dx*fz; virSolRef[5]+=-0.5*dy*fz;
                            }
                            else
                            {
                                addLjCoul64(dx, dy, dz, hC6[hSat[a]*3+hSat[b]], hC12[hSat[a]*3+hSat[b]],
                                            double(pSol.fc) * double(hSxq[a].w) * double(hSxq[b].w), fx, fy, fz, eSolRef);
                            }
                            fSolRef[a*3+0]+=fx; fSolRef[a*3+1]+=fy; fSolRef[a*3+2]+=fz;
                            fSolRef[b*3+0]-=fx; fSolRef[b*3+1]-=fy; fSolRef[b*3+2]-=fz;
                        }
                    }
                    double eB = 0, eA = 0, eDp = 0, eDi = 0, eL14 = 0, eC14 = 0;
                    for (const auto& bnd : hBonds)
                    {
                        float3 fi, fj;
                        aaEvalHarmBond<true>(bnd, make_float3(hSxq[bnd.i].x, hSxq[bnd.i].y, hSxq[bnd.i].z),
                                             make_float3(hSxq[bnd.j].x, hSxq[bnd.j].y, hSxq[bnd.j].z), hBox.box, hBox.invBox, fi, fj, eB, virSolRef);
                        fSolRef[bnd.i*3+0]+=fi.x; fSolRef[bnd.i*3+1]+=fi.y; fSolRef[bnd.i*3+2]+=fi.z;
                        fSolRef[bnd.j*3+0]+=fj.x; fSolRef[bnd.j*3+1]+=fj.y; fSolRef[bnd.j*3+2]+=fj.z;
                    }
                    for (const auto& ang : hAngles)
                    {
                        float3 fi, fj, fk;
                        aaEvalHarmAngle<true>(ang, make_float3(hSxq[ang.i].x, hSxq[ang.i].y, hSxq[ang.i].z),
                                              make_float3(hSxq[ang.j].x, hSxq[ang.j].y, hSxq[ang.j].z),
                                              make_float3(hSxq[ang.k].x, hSxq[ang.k].y, hSxq[ang.k].z), hBox.box, hBox.invBox, fi, fj, fk, eA, virSolRef);
                        fSolRef[ang.i*3+0]+=fi.x; fSolRef[ang.i*3+1]+=fi.y; fSolRef[ang.i*3+2]+=fi.z;
                        fSolRef[ang.j*3+0]+=fj.x; fSolRef[ang.j*3+1]+=fj.y; fSolRef[ang.j*3+2]+=fj.z;
                        fSolRef[ang.k*3+0]+=fk.x; fSolRef[ang.k*3+1]+=fk.y; fSolRef[ang.k*3+2]+=fk.z;
                    }
                    for (const auto& dh : hDihs)
                    {
                        float3 fi, fj, fk, fl;
                        aaEvalPeriodicDih<true>(dh, make_float3(hSxq[dh.i].x, hSxq[dh.i].y, hSxq[dh.i].z),
                                                make_float3(hSxq[dh.j].x, hSxq[dh.j].y, hSxq[dh.j].z),
                                                make_float3(hSxq[dh.k].x, hSxq[dh.k].y, hSxq[dh.k].z),
                                                make_float3(hSxq[dh.l].x, hSxq[dh.l].y, hSxq[dh.l].z), hBox.box, hBox.invBox, fi, fj, fk, fl, eDp, eDi, virSolRef);
                        fSolRef[dh.i*3+0]+=fi.x; fSolRef[dh.i*3+1]+=fi.y; fSolRef[dh.i*3+2]+=fi.z;
                        fSolRef[dh.j*3+0]+=fj.x; fSolRef[dh.j*3+1]+=fj.y; fSolRef[dh.j*3+2]+=fj.z;
                        fSolRef[dh.k*3+0]+=fk.x; fSolRef[dh.k*3+1]+=fk.y; fSolRef[dh.k*3+2]+=fk.z;
                        fSolRef[dh.l*3+0]+=fl.x; fSolRef[dh.l*3+1]+=fl.y; fSolRef[dh.l*3+2]+=fl.z;
                    }
                    for (const auto& pr : hP14)
                    {
                        float3 fi, fj;
                        aaEvalPair14<true>(pr, make_float3(hSxq[pr.i].x, hSxq[pr.i].y, hSxq[pr.i].z),
                                           make_float3(hSxq[pr.j].x, hSxq[pr.j].y, hSxq[pr.j].z), hBox.box, hBox.invBox, fi, fj, eL14, eC14, virSolRef);
                        fSolRef[pr.i*3+0]+=fi.x; fSolRef[pr.i*3+1]+=fi.y; fSolRef[pr.i*3+2]+=fi.z;
                        fSolRef[pr.j*3+0]+=fj.x; fSolRef[pr.j*3+1]+=fj.y; fSolRef[pr.j*3+2]+=fj.z;
                    }
                    eSolRef += eB + eA + eDp + eDi + eL14 + eC14;
                }

                uint16_t* dNbrSW = nullptr; int* dCntSW = nullptr;
                CHK(cudaMalloc(&dNbrSW, size_t(nSol) * lcfgF.maxSolWater * sizeof(uint16_t)));
                CHK(cudaMalloc(&dCntSW, size_t(nSol) * sizeof(int)));
                aaListBuildSoluteWaterKernel<<<nSol, 128>>>(nSol, nWSolKept, ST.xq, WSol.wO, dBox, dNbrSW, dCntSW, lcfgF, dAcc);

                CHK(cudaMemset(ST.fNb, 0, size_t(nSol) * sizeof(float4)));
                CHK(cudaMemset(WSol.fPmeO, 0, wsb)); CHK(cudaMemset(WSol.fPmeH1, 0, wsb)); CHK(cudaMemset(WSol.fPmeH2, 0, wsb));
                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                launchSoluteNbFast(ST, WSol, sExcl, dBox, dNbrSW, dCntSW, lcfgF.maxSolWater, true, pSol, dAcc, 0, true, dLut1, /*skipSoluteSolute=*/true);
                launchSoluteSoluteAndBondedFused(ST, sExcl, BT, dBox, true, pSol, dAcc, 0);
                AaAccumulators accSolA{};
                CHK(cudaMemcpy(&accSolA, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                const double eSolGpu = accSolA.energy[0]+accSolA.energy[1]+accSolA.energy[2]+accSolA.energy[4]+accSolA.energy[5]
                                     + accSolA.energy[6]+accSolA.energy[7]+accSolA.energy[8]+accSolA.energy[9];
                solFastDe    = std::fabs(eSolGpu - eSolRef);
                solFastDeRel = solFastDe / std::max(1.0, std::fabs(eSolRef));
                solFastDvir  = 0.0;
                for (int c = 0; c < 6; ++c) solFastDvir = std::max(solFastDvir, std::fabs(accSolA.virialForce[c] - virSolRef[c]));

                // Evaluate production CalcEV=false forces TWICE: vs exact host FP64 + LYRA 1617 §5.5 repeat control (FP32 atomicAdd)!
                auto runSolFastProd = [&](std::vector<float4>& outS, std::vector<float4>& outW) {
                    CHK(cudaMemset(ST.fNb, 0, size_t(nSol) * sizeof(float4)));
                    CHK(cudaMemset(WSol.fPmeO, 0, wsb)); CHK(cudaMemset(WSol.fPmeH1, 0, wsb)); CHK(cudaMemset(WSol.fPmeH2, 0, wsb));
                    launchSoluteNbFast(ST, WSol, sExcl, dBox, dNbrSW, dCntSW, lcfgF.maxSolWater, false, pSol, dAcc, 0, true, dLut1, /*skipSoluteSolute=*/true);
                    launchSoluteSoluteAndBondedFused(ST, sExcl, BT, dBox, false, pSol, dAcc, 0);
                    outS.resize(nSol); outW.resize(size_t(nWSolKept) * 3);
                    CHK(cudaMemcpy(outS.data(), ST.fNb, size_t(nSol) * sizeof(float4), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(outW.data() + 0 * nWSolKept, WSol.fPmeO,  wsb, cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(outW.data() + 1 * nWSolKept, WSol.fPmeH1, wsb, cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(outW.data() + 2 * nWSolKept, WSol.fPmeH2, wsb, cudaMemcpyDeviceToHost));
                };
                std::vector<float4> solA, watA, solB, watB;
                runSolFastProd(solA, watA);
                runSolFastProd(solB, watB);

                double numS = 0.0, denS = 0.0, numRep = 0.0, denRep = 0.0;
                for (int s = 0; s < nSol; ++s)
                {
                    const double dx = double(solA[s].x) - fSolRef[s*3+0];
                    const double dy = double(solA[s].y) - fSolRef[s*3+1];
                    const double dz = double(solA[s].z) - fSolRef[s*3+2];
                    numS += dx*dx + dy*dy + dz*dz;
                    denS += fSolRef[s*3+0]*fSolRef[s*3+0] + fSolRef[s*3+1]*fSolRef[s*3+1] + fSolRef[s*3+2]*fSolRef[s*3+2];
                    const double rx = double(solA[s].x) - double(solB[s].x);
                    const double ry = double(solA[s].y) - double(solB[s].y);
                    const double rz = double(solA[s].z) - double(solB[s].z);
                    numRep += rx*rx + ry*ry + rz*rz;
                    denRep += double(solA[s].x)*solA[s].x + double(solA[s].y)*solA[s].y + double(solA[s].z)*solA[s].z;
                }
                for (int w = 0; w < nWSolKept; ++w)
                {
                    for (int a = 0; a < 3; ++a)
                    {
                        const size_t idx = size_t(a) * nWSolKept + w;
                        const double dx = double(watA[idx].x) - fWatRef[w*9+a*3+0];
                        const double dy = double(watA[idx].y) - fWatRef[w*9+a*3+1];
                        const double dz = double(watA[idx].z) - fWatRef[w*9+a*3+2];
                        numS += dx*dx + dy*dy + dz*dz;
                        denS += fWatRef[w*9+a*3+0]*fWatRef[w*9+a*3+0] + fWatRef[w*9+a*3+1]*fWatRef[w*9+a*3+1] + fWatRef[w*9+a*3+2]*fWatRef[w*9+a*3+2];
                        const double rx = double(watA[idx].x) - double(watB[idx].x);
                        const double ry = double(watA[idx].y) - double(watB[idx].y);
                        const double rz = double(watA[idx].z) - double(watB[idx].z);
                        numRep += rx*rx + ry*ry + rz*rz;
                        denRep += double(watA[idx].x)*watA[idx].x + double(watA[idx].y)*watA[idx].y + double(watA[idx].z)*watA[idx].z;
                    }
                }
                solFastVsFp64Rel = (denS > 0.0) ? std::sqrt(numS / denS) : 999.0;
                solFastRepeatRel = (denRep > 0.0) ? std::sqrt(numRep / denRep) : 999.0;

                destroyAaPmePlan(pmePlan);
                cudaFree(dCntSW); cudaFree(dNbrSW);
                cudaFree(BT.d_bonds); cudaFree(BT.d_angles); cudaFree(BT.d_dihs); cudaFree(BT.d_pairs14);
                cudaFree(sExcl.d_mask);
                cudaFree(ST.xq); cudaFree(ST.vm); cudaFree(ST.fNb); cudaFree(ST.fPme);
                cudaFree(ST.atomType); cudaFree(ST.c6Table); cudaFree(ST.c12Table);
                cudaFree(WSol.wO); cudaFree(WSol.wH1); cudaFree(WSol.wH2);
                cudaFree(WSol.vO); cudaFree(WSol.vH1); cudaFree(WSol.vH2);
                cudaFree(WSol.fNbO); cudaFree(WSol.fNbH1); cudaFree(WSol.fNbH2);
                cudaFree(WSol.fPmeO); cudaFree(WSol.fPmeH1); cudaFree(WSol.fPmeH2);
                cudaFree(WSol.origIdx);
            }

            // --- Part 5G: M5u Pillars 1 & 4 (FullCoreShell-Turbo: Hybrid Tile16->d_outerWW->[Core|Shell] K1 + Lean Core + Warp-Compacted Shell) ---
            // M5-2-ready per LYRA 1417 §6 & NEON Guardrail #3:
            //   - Clean audit (missed==0, dup==0, ovf==0) + both Core & Shell populated
            //   - LUT1536 & Poly13 vs exact host FP64 (<5e-6, dE<1e-2, dVir<1e-1)
            //   - Bitwise 0-bit repeat for fixed lists (CalcEV=false) on K2_WW force buffers (bit_diffs==0, rel==0.0)
            //   - Shell-fallback proof (d_coreCountWW=0 -> ALL pairs incl. rOO<rc through ShellCompacted)
            //   - Live N1_core, N1_shell, N2_core, N2_shell DIRECTLY through launchWaterWaterCoreShellFullNb
            //   - Hybrid K1 N4_outer, N4_inner_rebuild, N4_inner_prune overflow controls!
            {
                uploadW();
                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                CHK(cudaMemset(dPasses, 0, sizeof(int)));
                launchHybridFullRebuild(W, emptyS, lws, tws, dBox, lcfgF, dAcc, 0);
                launchHybridFullPrune(W, lws, dBox, lcfgF, dAcc, 0);

                // Clean warp-bitset audit WITH LYRA 1617 §5.2 core+shell==inner partition identity check!
                aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                    W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0,
                    p.rc2, rCheck * rCheck, dAcc, dPasses, 0.0f, lws.d_coreCountWW);
                AaAccumulators aM5uClean{};
                CHK(cudaMemcpy(&aM5uClean, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                m5uCleanMissed = aM5uClean.missedPairs;
                m5uCleanDup    = aM5uClean.dupPairs;
                m5uOvf         = aM5uClean.overflowFlags;

                std::vector<int> hCoreCnt(nW), hTotCnt(nW);
                CHK(cudaMemcpy(hCoreCnt.data(), lws.d_coreCountWW,  size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(hTotCnt.data(),  lws.d_innerCountWW, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                m5uCoreCountTotal = 0; m5uShellCountTotal = 0;
                for (int w = 0; w < nW; ++w)
                {
                    m5uCoreCountTotal  += hCoreCnt[w];
                    m5uShellCountTotal += (hTotCnt[w] - hCoreCnt[w]);
                }

                // 1. LUT1536 CalcEV=true vs exact FP64 + CalcEV=false x2 bitwise 0-bit repeat + Poly13 vs FP64
                CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
                launchWaterWaterCoreShellFullNb(
                    W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                    true, p, dAcc, 0, dLut1, nullptr, nullptr);
                AaAccumulators accM5u{};
                CHK(cudaMemcpy(&accM5u, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                const double eRefM5u = accM5u.energy[0] + accM5u.energy[1] + accM5u.energy[2];
                m5uDe   = std::fabs(eRefM5u - eRefFp64);
                m5uDvir = 0.0;
                for (int c = 0; c < 6; ++c) m5uDvir = std::max(m5uDvir, std::fabs(accM5u.virialForce[c] - virRefFp64[c]));
                m5uOvf |= accM5u.overflowFlags;

                launchWaterWaterCoreShellFullNb(
                    W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                    false, p, dAcc, 0, dLut1, nullptr, nullptr);
                auto fM5uLutA = readCanonF();
                std::vector<float4> repA(size_t(nW) * 3), repB(size_t(nW) * 3);
                CHK(cudaMemcpy(repA.data() + 0 * nW, W.fNbO,  wb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(repA.data() + 1 * nW, W.fNbH1, wb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(repA.data() + 2 * nW, W.fNbH2, wb, cudaMemcpyDeviceToHost));

                launchWaterWaterCoreShellFullNb(
                    W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                    false, p, dAcc, 0, dLut1, nullptr, nullptr);
                auto fM5uLutB = readCanonF();
                CHK(cudaMemcpy(repB.data() + 0 * nW, W.fNbO,  wb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(repB.data() + 1 * nW, W.fNbH1, wb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(repB.data() + 2 * nW, W.fNbH2, wb, cudaMemcpyDeviceToHost));

                m5uRepeatBitDiffs = 0;
                for (size_t k = 0; k < repA.size(); ++k)
                    if (std::memcmp(&repA[k], &repB[k], sizeof(float4)) != 0) ++m5uRepeatBitDiffs;
                m5uRepeatRel = relL2(fM5uLutA, fM5uLutB);
                fp64M5uLut   = relL2(fM5uLutA, fFp64);

                launchWaterWaterCoreShellFullNb(
                    W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                    false, p, dAcc, 0, nullptr, &polyQ4, nullptr);
                fp64M5uPoly = relL2(readCanonF(), fFp64);

                // 2. Shell-fallback proof: force d_coreCountWW=0 so ALL pairs (incl. rOO<rc) go through ShellCompacted!
                CHK(cudaMemset(lws.d_coreCountWW, 0, size_t(nW) * sizeof(int)));
                CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
                launchWaterWaterCoreShellFullNb(
                    W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                    true, p, dAcc, 0, dLut1, nullptr, nullptr);
                AaAccumulators accFbM5u{};
                CHK(cudaMemcpy(&accFbM5u, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                const double eFbM5u = accFbM5u.energy[0] + accFbM5u.energy[1] + accFbM5u.energy[2];
                launchWaterWaterCoreShellFullNb(
                    W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                    false, p, dAcc, 0, dLut1, nullptr, nullptr);
                auto fFbM5u = readCanonF();
                fp64M5uShellFb   = relL2(fFbM5u, fFp64);
                m5uShellFbVsCore = relL2(fFbM5u, fM5uLutA);
                m5uShellFbDe     = std::fabs(eFbM5u - eRefFp64);
                m5uShellFbDvir   = 0.0;
                for (int c = 0; c < 6; ++c) m5uShellFbDvir = std::max(m5uShellFbDvir, std::fabs(accFbM5u.virialForce[c] - virRefFp64[c]));
                // Restore d_coreCountWW!
                CHK(cudaMemcpy(lws.d_coreCountWW, hCoreCnt.data(), size_t(nW) * sizeof(int), cudaMemcpyHostToDevice));

                auto evalM5uEnergy = [&](int maxIn) -> double {
                    CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
                    launchWaterWaterCoreShellFullNb(
                        W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, maxIn,
                        true, p, dAcc, 0, dLut1, nullptr, nullptr);
                    AaAccumulators a{};
                    CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    return a.energy[0] + a.energy[1] + a.energy[2];
                };

                // 3. Live N1_core, N1_shell, N2_core, N2_shell evaluated DIRECTLY through launchWaterWaterCoreShellFullNb!
                std::vector<float4> hMWO(nW), hMWH1(nW), hMWH2(nW);
                CHK(cudaMemcpy(hMWO.data(),  W.wO,  wb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(hMWH1.data(), W.wH1, wb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(hMWH2.data(), W.wH2, wb, cudaMemcpyDeviceToHost));
                auto countPairHitsHost = [&](int wi, int wj) -> int {
                    const float4 oi = hMWO[wi], oj = hMWO[wj];
                    const float sx = std::rint((oi.x - oj.x) * hBox.invBox.x) * hBox.box.x;
                    const float sy = std::rint((oi.y - oj.y) * hBox.invBox.y) * hBox.box.y;
                    const float sz = std::rint((oi.z - oj.z) * hBox.invBox.z) * hBox.box.z;
                    const float3 ai[3] = {
                        make_float3(oi.x - sx, oi.y - sy, oi.z - sz),
                        make_float3(hMWH1[wi].x - sx, hMWH1[wi].y - sy, hMWH1[wi].z - sz),
                        make_float3(hMWH2[wi].x - sx, hMWH2[wi].y - sy, hMWH2[wi].z - sz)
                    };
                    const float3 aj[3] = {
                        make_float3(oj.x, oj.y, oj.z),
                        make_float3(hMWH1[wj].x, hMWH1[wj].y, hMWH1[wj].z),
                        make_float3(hMWH2[wj].x, hMWH2[wj].y, hMWH2[wj].z)
                    };
                    int hits = 0;
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b)
                        {
                            const float dx = ai[a].x - aj[b].x, dy = ai[a].y - aj[b].y, dz = ai[a].z - aj[b].z;
                            if (dx*dx + dy*dy + dz*dz < p.rc2) ++hits;
                        }
                    return hits;
                };

                int wTest = -1, kCoreIdx = -1, kShellIdx = -1;
                std::vector<uint16_t> hRowOrig;
                for (int w = 0; w < nW && wTest < 0; ++w)
                {
                    const int cCore = hCoreCnt[w], cTot = hTotCnt[w];
                    if (cCore < 2 || cTot <= cCore || cTot + 1 >= lcfgF.maxInnerWW) continue;
                    std::vector<uint16_t> row(cTot);
                    CHK(cudaMemcpy(row.data(), lws.d_innerWW + size_t(w) * lcfgF.maxInnerWW, size_t(cTot) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    int kc = -1, ks = -1;
                    for (int k = 0; k < cCore && kc < 0; ++k)
                        if (countPairHitsHost(w, int(row[k])) >= 4) kc = k;
                    for (int k = cCore; k < cTot && ks < 0; ++k)
                        if (countPairHitsHost(w, int(row[k])) >= 1) ks = k;
                    if (kc >= 0 && ks >= 0)
                    {
                        wTest = w; kCoreIdx = kc; kShellIdx = ks; hRowOrig = row;
                    }
                }
                if (wTest >= 0)
                {
                    const int cCore = hCoreCnt[wTest], cTot = hTotCnt[wTest];
                    const size_t rowOff = size_t(wTest) * lcfgF.maxInnerWW;
                    auto applyRowAndAudit = [&](const std::vector<uint16_t>& rNew, int newCore, int newTot,
                                                int& outMissed, int& outDup, int& outFlags, double& outDe) {
                        CHK(cudaMemcpy(lws.d_innerWW + rowOff, rNew.data(), size_t(newTot) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                        CHK(cudaMemcpy(lws.d_coreCountWW  + wTest, &newCore, sizeof(int), cudaMemcpyHostToDevice));
                        CHK(cudaMemcpy(lws.d_innerCountWW + wTest, &newTot,  sizeof(int), cudaMemcpyHostToDevice));
                        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                        aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                            W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0,
                            p.rc2, rCheck * rCheck, dAcc, dPasses, 0.0f);
                        AaAccumulators a{};
                        CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                        outMissed = a.missedPairs;
                        outDup    = a.dupPairs;
                        outFlags  = a.overflowFlags;
                        outDe     = std::fabs(evalM5uEnergy(lcfgF.maxInnerWW) - eRefM5u);
                    };

                    int dummyInt = 0;
                    // N1_core: drop kCoreIdx from [0..cCore-1], compacting [cCore..cTot-1] down by 1
                    {
                        std::vector<uint16_t> r = hRowOrig;
                        r.erase(r.begin() + kCoreIdx);
                        applyRowAndAudit(r, cCore - 1, cTot - 1, m5uN1CoreMissed, dummyInt, m5uN1CoreFlags, m5uN1CoreDe);
                    }
                    // N1_shell: drop kShellIdx from [cCore..cTot-1]
                    {
                        std::vector<uint16_t> r = hRowOrig;
                        r.erase(r.begin() + kShellIdx);
                        applyRowAndAudit(r, cCore, cTot - 1, m5uN1ShellMissed, dummyInt, m5uN1ShellFlags, m5uN1ShellDe);
                    }
                    // N2_core: duplicate kCoreIdx inside [0..cCore] (shifting [cCore..cTot-1] up by 1)
                    {
                        std::vector<uint16_t> r = hRowOrig;
                        r.insert(r.begin() + kCoreIdx, hRowOrig[kCoreIdx]);
                        applyRowAndAudit(r, cCore + 1, cTot + 1, dummyInt, m5uN2CoreDup, m5uN2CoreFlags, m5uN2CoreDe);
                    }
                    // N2_shell: duplicate kShellIdx inside [cCore..cTot]
                    {
                        std::vector<uint16_t> r = hRowOrig;
                        r.push_back(hRowOrig[kShellIdx]);
                        applyRowAndAudit(r, cCore, cTot + 1, dummyInt, m5uN2ShellDup, m5uN2ShellFlags, m5uN2ShellDe);
                    }
                    // Restore intact row
                    CHK(cudaMemcpy(lws.d_innerWW + rowOff, hRowOrig.data(), size_t(cTot) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(lws.d_coreCountWW  + wTest, &cCore, sizeof(int), cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(lws.d_innerCountWW + wTest, &cTot,  sizeof(int), cudaMemcpyHostToDevice));
                }

                // 4. Hybrid K1 N4_outer, N4_inner_rebuild, and N4_inner_prune negative controls!
                {
                    // N4_outer: maxOuterWW = 16 -> rebuild overflows d_outerWW, prune sees truncated outer -> dE > 1e-2!
                    AaListConfig lOutSmall = lcfgF;
                    lOutSmall.maxOuterWW = 16;
                    uploadW();
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    launchHybridFullRebuild(W, emptyS, lws, tws, dBox, lOutSmall, dAcc, 0);
                    AaAccumulators aOut{};
                    CHK(cudaMemcpy(&aOut, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5uN4OutFlags = aOut.overflowFlags;
                    launchHybridFullPrune(W, lws, dBox, lOutSmall, dAcc, 0);
                    m5uN4OutDe = std::fabs(evalM5uEnergy(lOutSmall.maxInnerWW) - eRefM5u);

                    // N4_inner_rebuild: maxInnerWW = 16 -> rebuild overflows d_innerWW -> dE > 1e-2!
                    AaListConfig lInSmall = lcfgF;
                    lInSmall.maxInnerWW = 16;
                    uploadW();
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    launchHybridFullRebuild(W, emptyS, lws, tws, dBox, lInSmall, dAcc, 0);
                    AaAccumulators aInR{};
                    CHK(cudaMemcpy(&aInR, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5uN4InRebuildFlags = aInR.overflowFlags;
                    m5uN4InRebuildDe    = std::fabs(evalM5uEnergy(lInSmall.maxInnerWW) - eRefM5u);

                    // N4_inner_prune: clean rebuild, then prune with maxInnerWW = 16 -> prune32 overflows d_innerWW -> dE > 1e-2!
                    uploadW();
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    launchHybridFullRebuild(W, emptyS, lws, tws, dBox, lcfgF, dAcc, 0);
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    launchHybridFullPrune(W, lws, dBox, lInSmall, dAcc, 0);
                    AaAccumulators aInP{};
                    CHK(cudaMemcpy(&aInP, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5uN4InPruneFlags = aInP.overflowFlags;
                    m5uN4InPruneDe    = std::fabs(evalM5uEnergy(lInSmall.maxInnerWW) - eRefM5u);
                }

                // 5. LYRA 1617 §5.1 (Shell Detection Power) + §5.2 (Partition Exact-Once & Boundary Move)
                {
                    uploadW();
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    launchHybridFullRebuild(W, emptyS, lws, tws, dBox, lcfgF, dAcc, 0);
                    launchHybridFullPrune(W, lws, dBox, lcfgF, dAcc, 0);

                    std::vector<int> hCC(nW), hTC(nW), hOrg(nW);
                    std::vector<uint16_t> hAllIn(size_t(nW) * lcfgF.maxInnerWW);
                    std::vector<float4> hSO(nW), hSH1(nW), hSH2(nW);
                    CHK(cudaMemcpy(hCC.data(), lws.d_coreCountWW, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hTC.data(), lws.d_innerCountWW, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hOrg.data(), W.origIdx, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hAllIn.data(), lws.d_innerWW, hAllIn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hSO.data(), W.wO, wb, cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hSH1.data(), W.wH1, wb, cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hSH2.data(), W.wH2, wb, cudaMemcpyDeviceToHost));

                    // Exact host FP64 shell-only reference + exact in-range shell atom-pair count!
                    std::vector<double> fFp64Shell(size_t(nW) * 9, 0.0);
                    double eFp64Shell = 0.0, virFp64Shell[6] = {0, 0, 0, 0, 0, 0};
                    fp64ShellHitCount = 0;
                    const double L64s = double(L), invL64s = 1.0 / L64s, rc2_64s = double(p.rc2);
                    const double beta64s = double(p.ewaldBeta), tbos64s = double(p.twoBetaOverSqrtPi), sh64s = double(p.ewaldShift);
                    for (int wi = 0; wi < nW; ++wi)
                    {
                        const int cC = hCC[wi], cT = hTC[wi], idI = hOrg[wi] * 9;
                        const size_t baseW = size_t(wi) * lcfgF.maxInnerWW;
                        for (int k = cC; k < cT; ++k)
                        {
                            const int wj = int(hAllIn[baseW + k]);
                            const double sx = std::rint((double(hSO[wi].x) - double(hSO[wj].x)) * invL64s) * L64s;
                            const double sy = std::rint((double(hSO[wi].y) - double(hSO[wj].y)) * invL64s) * L64s;
                            const double sz = std::rint((double(hSO[wi].z) - double(hSO[wj].z)) * invL64s) * L64s;
                            const double ai[3][3] = {
                                {double(hSO[wi].x) - sx,  double(hSO[wi].y) - sy,  double(hSO[wi].z) - sz},
                                {double(hSH1[wi].x) - sx, double(hSH1[wi].y) - sy, double(hSH1[wi].z) - sz},
                                {double(hSH2[wi].x) - sx, double(hSH2[wi].y) - sy, double(hSH2[wi].z) - sz}
                            };
                            const double aj[3][3] = {
                                {double(hSO[wj].x),  double(hSO[wj].y),  double(hSO[wj].z)},
                                {double(hSH1[wj].x), double(hSH1[wj].y), double(hSH1[wj].z)},
                                {double(hSH2[wj].x), double(hSH2[wj].y), double(hSH2[wj].z)}
                            };
                            const double qArr[3] = {double(p.qO), double(p.qH), double(p.qH)};
                            for (int a = 0; a < 3; ++a)
                                for (int b = 0; b < 3; ++b)
                                {
                                    const double dx = ai[a][0] - aj[b][0], dy = ai[a][1] - aj[b][1], dz = ai[a][2] - aj[b][2];
                                    const double r2 = dx*dx + dy*dy + dz*dz;
                                    if (r2 >= rc2_64s) continue;
                                    ++fp64ShellHitCount;
                                    const double r = std::sqrt(r2), invR = 1.0 / r, invR2 = 1.0 / r2;
                                    double fTot = 0.0;
                                    if (a == 0 && b == 0)
                                    {
                                        double fLj = 0.0, vLj = 0.0;
                                        aaEvalForceSwitchLjFp64(r, double(p.c6OO), double(p.c12OO), p, fLj, vLj);
                                        fTot += fLj;
                                        eFp64Shell += 0.5 * vLj;
                                    }
                                    const double fcQ = double(p.fc) * qArr[a] * qArr[b];
                                    const double br = beta64s * r;
                                    fTot += fcQ * (std::erfc(br) * invR + tbos64s * std::exp(-br * br)) * invR2;
                                    eFp64Shell += 0.5 * fcQ * (std::erfc(br) * invR - sh64s);
                                    const double fx = fTot * dx, fy = fTot * dy, fz = fTot * dz;
                                    fFp64Shell[idI + a*3 + 0] += fx;
                                    fFp64Shell[idI + a*3 + 1] += fy;
                                    fFp64Shell[idI + a*3 + 2] += fz;
                                    virFp64Shell[0] += -0.25 * dx * fx; virFp64Shell[1] += -0.25 * dy * fy; virFp64Shell[2] += -0.25 * dz * fz;
                                    virFp64Shell[3] += -0.25 * dx * fy; virFp64Shell[4] += -0.25 * dx * fz; virFp64Shell[5] += -0.25 * dy * fz;
                                }
                        }
                    }

                    int* dShellHits = nullptr;
                    CHK(cudaMalloc(&dShellHits, sizeof(int)));

                    // Clean shell-only evaluation (relative to shell's OWN norm + exact hit count!)
                    CHK(cudaMemset(W.fNbO, 0, wb)); CHK(cudaMemset(W.fNbH1, 0, wb)); CHK(cudaMemset(W.fNbH2, 0, wb));
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    CHK(cudaMemset(dShellHits, 0, sizeof(int)));
                    launchWaterWaterShellOnlyTest<true, 1, false, true>(
                        W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                        p, dAcc, 0, dLut1, AaEwaldPoly13{}, nullptr, dShellHits);
                    AaAccumulators aShClean{};
                    CHK(cudaMemcpy(&aShClean, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(&m5uShellEvalHits, dShellHits, sizeof(int), cudaMemcpyDeviceToHost));
                    m5uShellOnlyDe = std::fabs((aShClean.energy[0] + aShClean.energy[1]) - eFp64Shell);
                    m5uShellOnlyDvir = 0.0;
                    for (int c = 0; c < 6; ++c) m5uShellOnlyDvir = std::max(m5uShellOnlyDvir, std::fabs(aShClean.virialForce[c] - virFp64Shell[c]));

                    CHK(cudaMemset(W.fNbO, 0, wb)); CHK(cudaMemset(W.fNbH1, 0, wb)); CHK(cudaMemset(W.fNbH2, 0, wb));
                    launchWaterWaterShellOnlyTest<false, 1, false, false>(
                        W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                        p, dAcc, 0, dLut1, AaEwaldPoly13{}, nullptr, nullptr);
                    m5uShellOnlyRelFp64 = relL2(readCanonF(), fFp64Shell);

                    // N-control 1a: Shell kernel switched OFF (Core only -> MUST fail!)
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    const int coreBlk = (nW * 8 + 127) / 128;
                    aaWaterWaterCoreFullNbKernel<true, 1><<<coreBlk, 128>>>(
                        W, dBox, lws.d_innerWW, lws.d_coreCountWW, lcfgF.maxInnerWW, p, dAcc, dLut1);
                    AaAccumulators aShOff{};
                    CHK(cudaMemcpy(&aShOff, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5uNShellOffDe      = std::fabs((aShOff.energy[0] + aShOff.energy[1] + aShOff.energy[2]) - eRefFp64);
                    m5uNShellOffFullRel = relL2(readCanonF(), fFp64);

                    // N-control 1b: Final partial warp queue left UNFLUSHED (SkipTailFlush=true -> MUST fail hit count + shell norm + dE!)
                    CHK(cudaMemset(W.fNbO, 0, wb)); CHK(cudaMemset(W.fNbH1, 0, wb)); CHK(cudaMemset(W.fNbH2, 0, wb));
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    CHK(cudaMemset(dShellHits, 0, sizeof(int)));
                    launchWaterWaterShellOnlyTest<true, 1, true, true>(
                        W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                        p, dAcc, 0, dLut1, AaEwaldPoly13{}, nullptr, dShellHits);
                    AaAccumulators aShNoTail{};
                    CHK(cudaMemcpy(&aShNoTail, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(&m5uNShellNoTailHits, dShellHits, sizeof(int), cudaMemcpyDeviceToHost));
                    m5uNShellNoTailDe  = std::fabs((aShNoTail.energy[0] + aShNoTail.energy[1]) - eFp64Shell);
                    m5uNShellNoTailRel = relL2(readCanonF(), fFp64Shell);

                    cudaFree(dShellHits);

                    // §5.2 Partition Exact-Once controls on water wP with cC >= 2 and cT > cC + 1:
                    int wP = -1;
                    for (int w = 0; w < nW && wP < 0; ++w)
                        if (hCC[w] >= 2 && hTC[w] > hCC[w] + 1 && hTC[w] + 1 < lcfgF.maxInnerWW) wP = w;
                    if (wP >= 0)
                    {
                        const int cC0 = hCC[wP], cT0 = hTC[wP];
                        const size_t rOff = size_t(wP) * lcfgF.maxInnerWW;
                        // (a) Valid boundary move (shift boundary cC0 -> cC0 - 1, moving 1 core pair into Shell): MUST keep exact physics & 0 audit errors!
                        const int cCMove = cC0 - 1;
                        CHK(cudaMemcpy(lws.d_coreCountWW + wP, &cCMove, sizeof(int), cudaMemcpyHostToDevice));
                        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                        aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                            W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0,
                            p.rc2, rCheck * rCheck, dAcc, dPasses, 0.0f, lws.d_coreCountWW);
                        AaAccumulators aPM{};
                        CHK(cudaMemcpy(&aPM, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                        m5uPartMoveMissed = aPM.missedPairs; m5uPartMoveDup = aPM.dupPairs; m5uPartMoveFlags = aPM.overflowFlags;
                        m5uPartMoveDe = std::fabs(evalM5uEnergy(lcfgF.maxInnerWW) - eRefFp64);
                        launchWaterWaterCoreShellFullNb(W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, p, dAcc, 0, dLut1);
                        m5uPartMoveRel = relL2(readCanonF(), fFp64);
                        CHK(cudaMemcpy(lws.d_coreCountWW + wP, &cC0, sizeof(int), cudaMemcpyHostToDevice));

                        // (b) Corrupt cross-boundary duplicate: copy a close core pair from [0..cC0) into [cC0..cT0] -> audit catches dup + kFlagListDup + dE!
                        int closeCoreK = 0;
                        for (int k = 0; k < cC0; ++k)
                        {
                            const int wj = int(hAllIn[rOff + k]);
                            const float3 dr = aaMinImage(make_float3(hSO[wP].x, hSO[wP].y, hSO[wP].z),
                                                         make_float3(hSO[wj].x, hSO[wj].y, hSO[wj].z), hBox.box, hBox.invBox);
                            if (dr.x*dr.x + dr.y*dr.y + dr.z*dr.z < p.rc2) { closeCoreK = k; break; }
                        }
                        std::vector<uint16_t> rCross(hAllIn.begin() + rOff, hAllIn.begin() + rOff + cT0);
                        rCross.push_back(rCross[closeCoreK]);
                        const int cTDup = cT0 + 1;
                        CHK(cudaMemcpy(lws.d_innerWW + rOff, rCross.data(), size_t(cTDup) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                        CHK(cudaMemcpy(lws.d_innerCountWW + wP, &cTDup, sizeof(int), cudaMemcpyHostToDevice));
                        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                        aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                            W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0,
                            p.rc2, rCheck * rCheck, dAcc, dPasses, 0.0f, lws.d_coreCountWW);
                        AaAccumulators aPC{};
                        CHK(cudaMemcpy(&aPC, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                        m5uPartCrossDup = aPC.dupPairs; m5uPartCrossFlags = aPC.overflowFlags;
                        m5uPartCrossDe  = std::fabs(evalM5uEnergy(lcfgF.maxInnerWW) - eRefM5u);
                        CHK(cudaMemcpy(lws.d_innerWW + rOff, hAllIn.data() + rOff, size_t(cT0) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                        CHK(cudaMemcpy(lws.d_innerCountWW + wP, &cT0, sizeof(int), cudaMemcpyHostToDevice));

                        // (c) Corrupt count identity (cCore = cTot + 1 -> core + shell != inner!) -> audit catches kFlagListStale | kFlagListDup!
                        const int badCore = cT0 + 1;
                        CHK(cudaMemcpy(lws.d_coreCountWW + wP, &badCore, sizeof(int), cudaMemcpyHostToDevice));
                        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                        aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                            W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0,
                            p.rc2, rCheck * rCheck, dAcc, dPasses, 0.0f, lws.d_coreCountWW);
                        AaAccumulators aPV{};
                        CHK(cudaMemcpy(&aPV, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                        m5uPartCntMissed = aPV.missedPairs; m5uPartCntDup = aPV.dupPairs; m5uPartCntFlags = aPV.overflowFlags;
                        CHK(cudaMemcpy(lws.d_coreCountWW + wP, &cC0, sizeof(int), cudaMemcpyHostToDevice));
                    }
                }

                // 6. LYRA 1617 §5.4: Split-Water Device Test (~256 waters explicitly split across +/- L periodic box!)
                {
                    std::vector<float4> spO = wO, spH1 = wH1, spH2 = wH2;
                    m5uSplitCount = 0;
                    for (int w = 0; w < nW; ++w)
                    {
                        if ((w & 1) == 0)
                        {
                            // Shift H1 and H2 across +/- L periodic images (exact same physical water; catches any missed healing!)
                            spH1[w].x += (w % 4 == 0) ? L : -L;
                            spH2[w].y += (w % 6 == 0) ? -L : L;
                            if (w % 3 == 0) spH2[w].z += L;
                            ++m5uSplitCount;
                        }
                    }
                    CHK(cudaMemcpy(W.wO, spO.data(), wb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(W.wH1, spH1.data(), wb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(W.wH2, spH2.data(), wb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(W.origIdx, origIdx.data(), size_t(nW) * sizeof(int), cudaMemcpyHostToDevice));
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    launchHybridFullRebuild(W, emptyS, lws, tws, dBox, lcfgF, dAcc, 0);
                    launchHybridFullPrune(W, lws, dBox, lcfgF, dAcc, 0);
                    aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                        W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0,
                        p.rc2, rCheck * rCheck, dAcc, dPasses, 0.0f, lws.d_coreCountWW);
                    AaAccumulators aSp{};
                    CHK(cudaMemcpy(&aSp, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5uSplitMissed = aSp.missedPairs; m5uSplitDup = aSp.dupPairs; m5uSplitOvf = aSp.overflowFlags;

                    CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
                    launchWaterWaterCoreShellFullNb(
                        W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                        true, p, dAcc, 0, dLut1, nullptr, nullptr);
                    CHK(cudaMemcpy(&aSp, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5uSplitOvf |= aSp.overflowFlags;
                    m5uSplitDe   = std::fabs((aSp.energy[0] + aSp.energy[1] + aSp.energy[2]) - eRefFp64);
                    m5uSplitDvir = 0.0;
                    for (int c = 0; c < 6; ++c) m5uSplitDvir = std::max(m5uSplitDvir, std::fabs(aSp.virialForce[c] - virRefFp64[c]));

                    launchWaterWaterCoreShellFullNb(
                        W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                        false, p, dAcc, 0, dLut1, nullptr, nullptr);
                    fp64M5uSplitLut = relL2(readCanonF(), fFp64);

                    launchWaterWaterCoreShellFullNb(
                        W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW,
                        false, p, dAcc, 0, nullptr, &polyQ4, nullptr);
                    fp64M5uSplitPoly = relL2(readCanonF(), fFp64);
                }

                // 7. LYRA 1617 §5.6: Runtime kFlagNonFinite detector test (clean == 0, injected NaN -> raises kFlagNonFinite!)
                {
                    uploadW();
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    launchCheckFiniteState(W, emptyS, dBox, dAcc, 0);
                    AaAccumulators aFin{};
                    CHK(cudaMemcpy(&aFin, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5uFiniteCleanFlags = aFin.overflowFlags;

                    float4 nanPt = make_float4(std::nanf(""), 1.0f, 1.0f, 0.0f);
                    CHK(cudaMemcpy(W.wO, &nanPt, sizeof(float4), cudaMemcpyHostToDevice));
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    launchCheckFiniteState(W, emptyS, dBox, dAcc, 0);
                    CHK(cudaMemcpy(&aFin, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5uNanFlags = aFin.overflowFlags;
                }
            }

            // --- Part 5H: M5v Pillars 2 & 3 (FastK1 v2 + Lean Branchless 3-Zone Full K2_WW + Displaced-Buffer Fallback!) ---
            // Satisfies LYRA 1754 §7.3 & NEON 1959 §2.4:
            //   1. Flat FastK1 v2 (zoneMode=0, 0 B partition smem, BuildInner=false): audit 0/0/0 + force parity <5e-6
            //   2. Clean 3-Zone (zoneMode=2): audit 0/0/0 + LUT1536 & Poly13 <5e-6 + 0-bit fixed-list repeat + split waters
            //   3. Displaced-buffer fallback test (LYRA 1754 §7.3): prune @ B35, displace pairs <= bufInner/2 so BOTH
            //      Mid (r2OO < rc2) and Far (r2OO < rOH_max2 & r_OH < rc) fallbacks fire inside certified inner buffer ->
            //      exact per-zone FP64 hit counts, per-zone own-norm rel L2 <1e-3, nonzero fallback counts, AND
            //      DisableMidFb & DisableFarFb N-controls MUST FAIL!
            //   4. 3-Zone partition count-violation (cMid < cCore, cMid > cTot) + live N1/N2 on Mid & Far!
            {
                // 5H.1 Flat FastK1 v2 (zoneMode=0)
                uploadW();
                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                launchHybridFullRebuild(W, emptyS, lws, tws, dBox, lcfgF, dAcc, 0, /*zoneMode=*/0);
                launchHybridFullPrune(W, lws, dBox, lcfgF, dAcc, 0, /*zoneMode=*/0);
                aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                    W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0,
                    p.rc2, rCheck * rCheck, dAcc, dPasses, 0.0f);
                AaAccumulators aFlat{};
                CHK(cudaMemcpy(&aFlat, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                m5vFlatMissed = aFlat.missedPairs; m5vFlatDup = aFlat.dupPairs; m5vFlatOvf = aFlat.overflowFlags;
                launchWaterWaterNb(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, false, p, dAcc, 0, dLut1);
                fp64M5vFlat = relL2(readCanonF(), fFp64);

                // 5H.2 Clean 3-Zone (zoneMode=2)
                uploadW();
                CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                launchHybridFullRebuild(W, emptyS, lws, tws, dBox, lcfgF, dAcc, 0, /*zoneMode=*/2);
                launchHybridFullPrune(W, lws, dBox, lcfgF, dAcc, 0, /*zoneMode=*/2);
                aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                    W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0,
                    p.rc2, rCheck * rCheck, dAcc, dPasses, 0.0f, lws.d_coreCountWW, lws.d_midCountWW);
                AaAccumulators a3z{};
                CHK(cudaMemcpy(&a3z, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                m5vCleanMissed = a3z.missedPairs; m5vCleanDup = a3z.dupPairs; m5vOvf = a3z.overflowFlags;

                std::vector<int> hC3(nW), hM3(nW), hT3(nW);
                CHK(cudaMemcpy(hC3.data(), lws.d_coreCountWW,  size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(hM3.data(), lws.d_midCountWW,   size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(hT3.data(), lws.d_innerCountWW, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                m5vCoreTot = 0; m5vMidTot = 0; m5vFarTot = 0;
                for (int w = 0; w < nW; ++w)
                {
                    m5vCoreTot += hC3[w];
                    m5vMidTot  += (hM3[w] - hC3[w]);
                    m5vFarTot  += (hT3[w] - hM3[w]);
                }

                CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
                launchWaterWater3ZoneFullNb(
                    W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW,
                    lcfgF.maxInnerWW, true, p, dAcc, 0, dLut1, nullptr, nullptr);
                CHK(cudaMemcpy(&a3z, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                const double eRef3z = a3z.energy[0] + a3z.energy[1] + a3z.energy[2];
                m5vDe   = std::fabs(eRef3z - eRefFp64);
                m5vDvir = 0.0;
                for (int c = 0; c < 6; ++c) m5vDvir = std::max(m5vDvir, std::fabs(a3z.virialForce[c] - virRefFp64[c]));
                m5vOvf |= a3z.overflowFlags;

                launchWaterWater3ZoneFullNb(
                    W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW,
                    lcfgF.maxInnerWW, false, p, dAcc, 0, dLut1, nullptr, nullptr);
                auto f3zA = readCanonF();
                std::vector<float4> rep3A(size_t(nW) * 3), rep3B(size_t(nW) * 3);
                CHK(cudaMemcpy(rep3A.data() + 0 * nW, W.fNbO,  wb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(rep3A.data() + 1 * nW, W.fNbH1, wb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(rep3A.data() + 2 * nW, W.fNbH2, wb, cudaMemcpyDeviceToHost));
                launchWaterWater3ZoneFullNb(
                    W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW,
                    lcfgF.maxInnerWW, false, p, dAcc, 0, dLut1, nullptr, nullptr);
                auto f3zB = readCanonF();
                CHK(cudaMemcpy(rep3B.data() + 0 * nW, W.fNbO,  wb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(rep3B.data() + 1 * nW, W.fNbH1, wb, cudaMemcpyDeviceToHost));
                CHK(cudaMemcpy(rep3B.data() + 2 * nW, W.fNbH2, wb, cudaMemcpyDeviceToHost));
                m5vRepeatBitDiffs = 0;
                for (size_t k = 0; k < rep3A.size(); ++k)
                    if (std::memcmp(&rep3A[k], &rep3B[k], sizeof(float4)) != 0) ++m5vRepeatBitDiffs;
                m5vRepeatRel = relL2(f3zA, f3zB);
                fp64M5vLut   = relL2(f3zA, fFp64);

                launchWaterWater3ZoneFullNb(
                    W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW,
                    lcfgF.maxInnerWW, false, p, dAcc, 0, nullptr, &polyQ4, nullptr);
                fp64M5vPoly = relL2(readCanonF(), fFp64);

                // 5H.3 3-Zone partition count-violation + live N1/N2 on Mid and Far!
                {
                    std::vector<float4> h3O(nW), h3H1(nW), h3H2(nW);
                    CHK(cudaMemcpy(h3O.data(),  W.wO,  wb, cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(h3H1.data(), W.wH1, wb, cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(h3H2.data(), W.wH2, wb, cudaMemcpyDeviceToHost));
                    auto countHits3 = [&](int wi, int wj) -> int {
                        const float4 oi = h3O[wi], oj = h3O[wj];
                        const float sx = std::rint((oi.x - oj.x) * hBox.invBox.x) * hBox.box.x;
                        const float sy = std::rint((oi.y - oj.y) * hBox.invBox.y) * hBox.box.y;
                        const float sz = std::rint((oi.z - oj.z) * hBox.invBox.z) * hBox.box.z;
                        const float3 ai[3] = {make_float3(oi.x-sx,oi.y-sy,oi.z-sz), make_float3(h3H1[wi].x-sx,h3H1[wi].y-sy,h3H1[wi].z-sz), make_float3(h3H2[wi].x-sx,h3H2[wi].y-sy,h3H2[wi].z-sz)};
                        const float3 aj[3] = {make_float3(oj.x,oj.y,oj.z), make_float3(h3H1[wj].x,h3H1[wj].y,h3H1[wj].z), make_float3(h3H2[wj].x,h3H2[wj].y,h3H2[wj].z)};
                        int h = 0;
                        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b)
                        {
                            const float dx = ai[a].x-aj[b].x, dy = ai[a].y-aj[b].y, dz = ai[a].z-aj[b].z;
                            if (dx*dx + dy*dy + dz*dz < p.rc2) ++h;
                        }
                        return h;
                    };
                    int wT3 = -1, kMid = -1, kFar = -1;
                    std::vector<uint16_t> rowOrig3;
                    for (int w = 0; w < nW && wT3 < 0; ++w)
                    {
                        if (hC3[w] < 2 || hM3[w] <= hC3[w] || hT3[w] <= hM3[w] || hT3[w] + 1 >= lcfgF.maxInnerWW) continue;
                        std::vector<uint16_t> r(hT3[w]);
                        CHK(cudaMemcpy(r.data(), lws.d_innerWW + size_t(w) * lcfgF.maxInnerWW, size_t(hT3[w]) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        int km = -1, kf = -1;
                        for (int k = hC3[w]; k < hM3[w] && km < 0; ++k) if (countHits3(w, int(r[k])) >= 1) km = k;
                        for (int k = hM3[w]; k < hT3[w] && kf < 0; ++k) if (countHits3(w, int(r[k])) >= 1) kf = k;
                        if (km >= 0 && kf >= 0) { wT3 = w; kMid = km; kFar = kf; rowOrig3 = r; }
                    }
                    if (wT3 >= 0)
                    {
                        const int cC = hC3[wT3], cM = hM3[wT3], cT = hT3[wT3];
                        const size_t rOff = size_t(wT3) * lcfgF.maxInnerWW;
                        // Partition count violations: cMid = cCore - 1 and cMid = cTot + 1
                        int badLo = cC - 1, badHi = cT + 1;
                        CHK(cudaMemcpy(lws.d_midCountWW + wT3, &badLo, sizeof(int), cudaMemcpyHostToDevice));
                        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                        aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0, p.rc2, rCheck*rCheck, dAcc, dPasses, 0.0f, lws.d_coreCountWW, lws.d_midCountWW);
                        AaAccumulators aV{}; CHK(cudaMemcpy(&aV, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                        m5vPartMidLoFlags = aV.overflowFlags;
                        CHK(cudaMemcpy(lws.d_midCountWW + wT3, &badHi, sizeof(int), cudaMemcpyHostToDevice));
                        CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                        aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0, p.rc2, rCheck*rCheck, dAcc, dPasses, 0.0f, lws.d_coreCountWW, lws.d_midCountWW);
                        CHK(cudaMemcpy(&aV, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                        m5vPartMidHiFlags = aV.overflowFlags;
                        CHK(cudaMemcpy(lws.d_midCountWW + wT3, &cM, sizeof(int), cudaMemcpyHostToDevice));

                        auto apply3 = [&](const std::vector<uint16_t>& rNew, int nC, int nM, int nT, int& oMiss, int& oDup, int& oFlg, double& oDe) {
                            CHK(cudaMemcpy(lws.d_innerWW + rOff, rNew.data(), size_t(nT) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                            CHK(cudaMemcpy(lws.d_coreCountWW  + wT3, &nC, sizeof(int), cudaMemcpyHostToDevice));
                            CHK(cudaMemcpy(lws.d_midCountWW   + wT3, &nM, sizeof(int), cudaMemcpyHostToDevice));
                            CHK(cudaMemcpy(lws.d_innerCountWW + wT3, &nT, sizeof(int), cudaMemcpyHostToDevice));
                            CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                            aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0, p.rc2, rCheck*rCheck, dAcc, dPasses, 0.0f, lws.d_coreCountWW, lws.d_midCountWW);
                            AaAccumulators a{}; CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                            oMiss = a.missedPairs; oDup = a.dupPairs; oFlg = a.overflowFlags;
                            CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
                            launchWaterWater3ZoneFullNb(W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW, true, p, dAcc, 0, dLut1);
                            CHK(cudaMemcpy(&a, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                            oDe = std::fabs((a.energy[0] + a.energy[1] + a.energy[2]) - eRef3z);
                        };
                        int dm = 0;
                        { auto r = rowOrig3; r.erase(r.begin() + kMid); apply3(r, cC, cM - 1, cT - 1, m5vN1MidMissed, dm, m5vN1MidFlags, m5vN1MidDe); }
                        { auto r = rowOrig3; r.erase(r.begin() + kFar); apply3(r, cC, cM,     cT - 1, m5vN1FarMissed, dm, m5vN1FarFlags, m5vN1FarDe); }
                        { auto r = rowOrig3; r.insert(r.begin() + kMid, rowOrig3[kMid]); apply3(r, cC, cM + 1, cT + 1, dm, m5vN2MidDup, m5vN2MidFlags, m5vN2MidDe); }
                        { auto r = rowOrig3; r.push_back(rowOrig3[kFar]);                apply3(r, cC, cM,     cT + 1, dm, m5vN2FarDup, m5vN2FarFlags, m5vN2FarDe); }
                        CHK(cudaMemcpy(lws.d_innerWW + rOff, rowOrig3.data(), size_t(cT) * sizeof(uint16_t), cudaMemcpyHostToDevice));
                        CHK(cudaMemcpy(lws.d_coreCountWW  + wT3, &cC, sizeof(int), cudaMemcpyHostToDevice));
                        CHK(cudaMemcpy(lws.d_midCountWW   + wT3, &cM, sizeof(int), cudaMemcpyHostToDevice));
                        CHK(cudaMemcpy(lws.d_innerCountWW + wT3, &cT, sizeof(int), cudaMemcpyHostToDevice));
                    }
                }

                // 5H.4 3-Zone Split-Water Test (~256 waters explicitly split across +/- L periodic boundaries)
                {
                    std::vector<float4> spO = wO, spH1 = wH1, spH2 = wH2;
                    m5vSplitCount = 0;
                    for (int w = 0; w < nW; ++w)
                    {
                        if ((w & 1) == 0)
                        {
                            spH1[w].x += (w % 4 == 0) ? L : -L;
                            spH2[w].y += (w % 6 == 0) ? -L : L;
                            if (w % 3 == 0) spH2[w].z += L;
                            ++m5vSplitCount;
                        }
                    }
                    CHK(cudaMemcpy(W.wO, spO.data(), wb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(W.wH1, spH1.data(), wb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(W.wH2, spH2.data(), wb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(W.origIdx, origIdx.data(), size_t(nW) * sizeof(int), cudaMemcpyHostToDevice));
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    launchHybridFullRebuild(W, emptyS, lws, tws, dBox, lcfgF, dAcc, 0, /*zoneMode=*/2);
                    launchHybridFullPrune(W, lws, dBox, lcfgF, dAcc, 0, /*zoneMode=*/2);
                    aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                        W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgF.maxInnerWW, 0,
                        p.rc2, rCheck * rCheck, dAcc, dPasses, 0.0f, lws.d_coreCountWW, lws.d_midCountWW);
                    AaAccumulators aSp{}; CHK(cudaMemcpy(&aSp, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5vSplitMissed = aSp.missedPairs; m5vSplitDup = aSp.dupPairs; m5vSplitOvf = aSp.overflowFlags;
                    CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
                    launchWaterWater3ZoneFullNb(W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW, true, p, dAcc, 0, dLut1);
                    CHK(cudaMemcpy(&aSp, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5vSplitOvf |= aSp.overflowFlags;
                    m5vSplitDe   = std::fabs((aSp.energy[0] + aSp.energy[1] + aSp.energy[2]) - eRefFp64);
                    m5vSplitDvir = 0.0;
                    for (int c = 0; c < 6; ++c) m5vSplitDvir = std::max(m5vSplitDvir, std::fabs(aSp.virialForce[c] - virRefFp64[c]));
                    launchWaterWater3ZoneFullNb(W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, p, dAcc, 0, dLut1);
                    fp64M5vSplitLut = relL2(readCanonF(), fFp64);
                    launchWaterWater3ZoneFullNb(W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW, lcfgF.maxInnerWW, false, p, dAcc, 0, nullptr, &polyQ4);
                    fp64M5vSplitPoly = relL2(readCanonF(), fFp64);
                }

                // 5H.5 LYRA 1754 §7.3 & LYRA 2006 §4 Displaced-Buffer Fallback Test (B25 in 3.6 nm box: 2*rOuter=3.303 < 3.60 -> 0 kFlagBoxTooSmall!)
                {
                    AaListConfig lcfgD = lcfgF; // B25: bufOuter=0.26, bufInner=0.055, Z1=1.21644, Z2=1.31000
                    uploadW();
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    launchHybridFullRebuild(W, emptyS, lws, tws, dBox, lcfgD, dAcc, 0, /*zoneMode=*/2);
                    launchHybridFullPrune(W, lws, dBox, lcfgD, dAcc, 0, /*zoneMode=*/2);

                    std::vector<int> hCC(nW), hMC(nW), hTC(nW), hOrg(nW);
                    std::vector<uint16_t> hAllIn(size_t(nW) * lcfgD.maxInnerWW);
                    std::vector<float4> hDO(nW), hDH1(nW), hDH2(nW);
                    CHK(cudaMemcpy(hCC.data(), lws.d_coreCountWW,  size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hMC.data(), lws.d_midCountWW,   size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hTC.data(), lws.d_innerCountWW, size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hOrg.data(), W.origIdx,         size_t(nW) * sizeof(int), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hAllIn.data(), lws.d_innerWW,   hAllIn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hDO.data(),  W.wO,  wb, cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hDH1.data(), W.wH1, wb, cudaMemcpyDeviceToHost));
                    CHK(cudaMemcpy(hDH2.data(), W.wH2, wb, cudaMemcpyDeviceToHost));

                    // Displace disjoint Mid pairs (closing by 0.052 nm: 0.026 nm/water < 0.0275 = bufInner/2!) so rOO < rc,
                    // AND disjoint Far pairs (closing by 0.052 nm) whose H points toward partner O so rOO < rOH_max AND rOH < rc!
                    std::vector<bool> usedW(nW, false);
                    const double L64d = double(L), invL64d = 1.0 / L64d;
                    const float halfPull = 0.026f; // 2 * 0.026 = 0.052 < 0.055 = bufInnerOO (100% inside certified B25 inner buffer!)
                    auto tryPullPair = [&](int wi, int wj) -> bool {
                        if (usedW[wi] || usedW[wj]) return false;
                        double dx = double(hDO[wi].x) - double(hDO[wj].x); dx -= std::rint(dx * invL64d) * L64d;
                        double dy = double(hDO[wi].y) - double(hDO[wj].y); dy -= std::rint(dy * invL64d) * L64d;
                        double dz = double(hDO[wi].z) - double(hDO[wj].z); dz -= std::rint(dz * invL64d) * L64d;
                        const double r = std::sqrt(dx*dx + dy*dy + dz*dz);
                        if (r < 0.5) return false;
                        const float ux = float(dx / r) * halfPull, uy = float(dy / r) * halfPull, uz = float(dz / r) * halfPull;
                        const float3 nOi = make_float3(hDO[wi].x - ux, hDO[wi].y - uy, hDO[wi].z - uz);
                        const float3 nOj = make_float3(hDO[wj].x + ux, hDO[wj].y + uy, hDO[wj].z + uz);
                        for (int wk = 0; wk < nW; ++wk)
                        {
                            if (wk == wi || wk == wj) continue;
                            auto dist2 = [&](float3 a, float4 b) {
                                double ex = double(a.x) - double(b.x); ex -= std::rint(ex * invL64d) * L64d;
                                double ey = double(a.y) - double(b.y); ey -= std::rint(ey * invL64d) * L64d;
                                double ez = double(a.z) - double(b.z); ez -= std::rint(ez * invL64d) * L64d;
                                return ex*ex + ey*ey + ez*ez;
                            };
                            if (dist2(nOi, hDO[wk]) < 0.24*0.24 || dist2(nOj, hDO[wk]) < 0.24*0.24) return false;
                        }
                        hDO[wi].x -= ux; hDO[wi].y -= uy; hDO[wi].z -= uz;
                        hDH1[wi].x -= ux; hDH1[wi].y -= uy; hDH1[wi].z -= uz;
                        hDH2[wi].x -= ux; hDH2[wi].y -= uy; hDH2[wi].z -= uz;
                        hDO[wj].x += ux; hDO[wj].y += uy; hDO[wj].z += uz;
                        hDH1[wj].x += ux; hDH1[wj].y += uy; hDH1[wj].z += uz;
                        hDH2[wj].x += ux; hDH2[wj].y += uy; hDH2[wj].z += uz;
                        usedW[wi] = true; usedW[wj] = true;
                        return true;
                    };
                    m5vDispMidPairsMoved = 0; m5vDispFarPairsMoved = 0;
                    // Mid window [Z1=1.21644, 1.245): pulling by 0.052 nm drives rOO into [1.164, 1.193) < 1.200 = rc!
                    for (int wi = 0; wi < nW && m5vDispMidPairsMoved < 12; ++wi)
                    {
                        if (usedW[wi]) continue;
                        const size_t bW = size_t(wi) * lcfgD.maxInnerWW;
                        for (int k = hCC[wi]; k < hMC[wi] && m5vDispMidPairsMoved < 12; ++k)
                        {
                            const int wj = int(hAllIn[bW + k]);
                            if (usedW[wj]) continue;
                            double dx = double(hDO[wi].x) - double(hDO[wj].x); dx -= std::rint(dx * invL64d) * L64d;
                            double dy = double(hDO[wi].y) - double(hDO[wj].y); dy -= std::rint(dy * invL64d) * L64d;
                            double dz = double(hDO[wi].z) - double(hDO[wj].z); dz -= std::rint(dz * invL64d) * L64d;
                            const double r = std::sqrt(dx*dx + dy*dy + dz*dz);
                            if (r < 1.245 && tryPullPair(wi, wj)) { ++m5vDispMidPairsMoved; break; }
                        }
                    }
                    // Far window [Z2=1.31000, 1.348) with H pointing toward partner O (minOH < 1.245): pulling drives rOO < 1.296 < rOH_max AND minOH < 1.193 < rc!
                    for (int wi = 0; wi < nW && m5vDispFarPairsMoved < 12; ++wi)
                    {
                        if (usedW[wi]) continue;
                        const size_t bW = size_t(wi) * lcfgD.maxInnerWW;
                        for (int k = hMC[wi]; k < hTC[wi] && m5vDispFarPairsMoved < 12; ++k)
                        {
                            const int wj = int(hAllIn[bW + k]);
                            if (usedW[wj]) continue;
                            double sx = std::rint((double(hDO[wi].x) - double(hDO[wj].x)) * invL64d) * L64d;
                            double sy = std::rint((double(hDO[wi].y) - double(hDO[wj].y)) * invL64d) * L64d;
                            double sz = std::rint((double(hDO[wi].z) - double(hDO[wj].z)) * invL64d) * L64d;
                            double oix = hDO[wi].x - sx, oiy = hDO[wi].y - sy, oiz = hDO[wi].z - sz;
                            double rOO = std::sqrt((oix-hDO[wj].x)*(oix-hDO[wj].x) + (oiy-hDO[wj].y)*(oiy-hDO[wj].y) + (oiz-hDO[wj].z)*(oiz-hDO[wj].z));
                            if (rOO >= 1.348) continue;
                            auto ohDist = [&](double ax, double ay, double az, double bx, double by, double bz) {
                                return std::sqrt((ax-bx)*(ax-bx) + (ay-by)*(ay-by) + (az-bz)*(az-bz));
                            };
                            double minOH = std::min({
                                ohDist(oix, oiy, oiz, hDH1[wj].x, hDH1[wj].y, hDH1[wj].z),
                                ohDist(oix, oiy, oiz, hDH2[wj].x, hDH2[wj].y, hDH2[wj].z),
                                ohDist(hDH1[wi].x-sx, hDH1[wi].y-sy, hDH1[wi].z-sz, hDO[wj].x, hDO[wj].y, hDO[wj].z),
                                ohDist(hDH2[wi].x-sx, hDH2[wi].y-sy, hDH2[wi].z-sz, hDO[wj].x, hDO[wj].y, hDO[wj].z)
                            });
                            if (minOH < 1.245 && tryPullPair(wi, wj)) { ++m5vDispFarPairsMoved; break; }
                        }
                    }

                    // Upload displaced coords WITHOUT rebuilding/re-pruning!
                    CHK(cudaMemcpy(W.wO,  hDO.data(),  wb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(W.wH1, hDH1.data(), wb, cudaMemcpyHostToDevice));
                    CHK(cudaMemcpy(W.wH2, hDH2.data(), wb, cudaMemcpyHostToDevice));
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    aaAuditPerWaterMissedWarpKernel<<<(nW + 3) / 4, 128>>>(
                        W, dBox, lws.d_innerWW, lws.d_innerCountWW, lcfgD.maxInnerWW, 0,
                        p.rc2, rCheck * rCheck, dAcc, dPasses, 0.0f, lws.d_coreCountWW, lws.d_midCountWW);
                    AaAccumulators aDispA{}; CHK(cudaMemcpy(&aDispA, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5vDispMissed = aDispA.missedPairs; m5vDispDup = aDispA.dupPairs; m5vDispOvf = aDispA.overflowFlags;

                    // Compute exact host FP64 total AND per-zone references on the displaced coordinates!
                    std::vector<float4> canonDO(nW), canonDH1(nW), canonDH2(nW);
                    for (int wi = 0; wi < nW; ++wi)
                    {
                        const int oi = hOrg[wi];
                        canonDO[oi] = hDO[wi]; canonDH1[oi] = hDH1[wi]; canonDH2[oi] = hDH2[wi];
                    }
                    std::vector<double> fDispFp64;
                    double eDispFp64 = 0.0, virDispFp64[6] = {0, 0, 0, 0, 0, 0};
                    computeWaterWaterRefFp64(canonDO, canonDH1, canonDH2, hBox, p, fDispFp64, eDispFp64, virDispFp64);

                    std::vector<double> fZoneFp64[3];
                    double eZoneFp64[3] = {0.0, 0.0, 0.0};
                    for (int z = 0; z < 3; ++z) { fZoneFp64[z].assign(size_t(nW) * 9, 0.0); m5vFp64Hits[z] = 0; }
                    const double rc2_64d = double(p.rc2), beta64d = double(p.ewaldBeta), tbos64d = double(p.twoBetaOverSqrtPi), sh64d = double(p.ewaldShift);
                    for (int wi = 0; wi < nW; ++wi)
                    {
                        const int idI = hOrg[wi] * 9;
                        const size_t bW = size_t(wi) * lcfgD.maxInnerWW;
                        const int bounds[4] = {0, hCC[wi], hMC[wi], hTC[wi]};
                        for (int z = 0; z < 3; ++z)
                        {
                            for (int k = bounds[z]; k < bounds[z + 1]; ++k)
                            {
                                const int wj = int(hAllIn[bW + k]);
                                const double sx = std::rint((double(hDO[wi].x) - double(hDO[wj].x)) * invL64d) * L64d;
                                const double sy = std::rint((double(hDO[wi].y) - double(hDO[wj].y)) * invL64d) * L64d;
                                const double sz = std::rint((double(hDO[wi].z) - double(hDO[wj].z)) * invL64d) * L64d;
                                const double ai[3][3] = {
                                    {double(hDO[wi].x)-sx,  double(hDO[wi].y)-sy,  double(hDO[wi].z)-sz},
                                    {double(hDH1[wi].x)-sx, double(hDH1[wi].y)-sy, double(hDH1[wi].z)-sz},
                                    {double(hDH2[wi].x)-sx, double(hDH2[wi].y)-sy, double(hDH2[wi].z)-sz}
                                };
                                const double aj[3][3] = {
                                    {double(hDO[wj].x),  double(hDO[wj].y),  double(hDO[wj].z)},
                                    {double(hDH1[wj].x), double(hDH1[wj].y), double(hDH1[wj].z)},
                                    {double(hDH2[wj].x), double(hDH2[wj].y), double(hDH2[wj].z)}
                                };
                                const double qA[3] = {double(p.qO), double(p.qH), double(p.qH)};
                                for (int a = 0; a < 3; ++a)
                                    for (int b = 0; b < 3; ++b)
                                    {
                                        const double dx = ai[a][0]-aj[b][0], dy = ai[a][1]-aj[b][1], dz = ai[a][2]-aj[b][2];
                                        const double r2 = dx*dx + dy*dy + dz*dz;
                                        if (r2 >= rc2_64d) continue;
                                        ++m5vFp64Hits[z];
                                        const double r = std::sqrt(r2), invR = 1.0 / r, invR2 = 1.0 / r2;
                                        double fTot = 0.0;
                                        if (a == 0 && b == 0)
                                        {
                                            double fLj = 0.0, vLj = 0.0;
                                            aaEvalForceSwitchLjFp64(r, double(p.c6OO), double(p.c12OO), p, fLj, vLj);
                                            fTot += fLj; eZoneFp64[z] += 0.5 * vLj;
                                        }
                                        const double fcQ = double(p.fc) * qA[a] * qA[b];
                                        const double br = beta64d * r;
                                        fTot += fcQ * (std::erfc(br) * invR + tbos64d * std::exp(-br * br)) * invR2;
                                        eZoneFp64[z] += 0.5 * fcQ * (std::erfc(br) * invR - sh64d);
                                        fZoneFp64[z][idI + a*3 + 0] += fTot * dx;
                                        fZoneFp64[z][idI + a*3 + 1] += fTot * dy;
                                        fZoneFp64[z][idI + a*3 + 2] += fTot * dz;
                                    }
                            }
                        }
                    }

                    int* dZStats = nullptr;
                    CHK(cudaMalloc(&dZStats, 7 * sizeof(int)));
                    // Full 3-zone on displaced buffer with exact hit, predicate & site-pair counters!
                    CHK(cudaMemset(dAcc, 0, offsetof(AaAccumulators, overflowFlags)));
                    CHK(cudaMemset(dZStats, 0, 7 * sizeof(int)));
                    launchWaterWater3ZoneTest<true, 1, false, false, true, 0>(
                        W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW,
                        lcfgD.maxInnerWW, p, dAcc, 0, dLut1, AaEwaldPoly13{}, nullptr, dZStats);
                    int hZStats[7] = {0, 0, 0, 0, 0, 0, 0};
                    CHK(cudaMemcpy(hZStats, dZStats, 7 * sizeof(int), cudaMemcpyDeviceToHost));
                    m5vGpuHits[0] = hZStats[0]; m5vGpuHits[1] = hZStats[1]; m5vGpuHits[2] = hZStats[2];
                    m5vMidFbCount = hZStats[3]; m5vFarFbCount = hZStats[4];
                    m5vMidFbSiteHits = hZStats[5]; m5vFarFbSiteHits = hZStats[6];
                    AaAccumulators aDispE{}; CHK(cudaMemcpy(&aDispE, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5vDispOvf |= aDispE.overflowFlags;
                    m5vDispDe   = std::fabs((aDispE.energy[0] + aDispE.energy[1] + aDispE.energy[2]) - eDispFp64);
                    m5vDispDvir = 0.0;
                    for (int c = 0; c < 6; ++c) m5vDispDvir = std::max(m5vDispDvir, std::fabs(aDispE.virialForce[c] - virDispFp64[c]));

                    launchWaterWater3ZoneFullNb(W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW, lcfgD.maxInnerWW, false, p, dAcc, 0, dLut1);
                    m5vDispFullRel = relL2(readCanonF(), fDispFp64);

                    // Isolated per-zone own-norm FP64 L2 (OnlyZone = 1, 2, 3)!
                    launchWaterWater3ZoneTest<false, 1, false, false, false, 1>(W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW, lcfgD.maxInnerWW, p, dAcc, 0, dLut1);
                    m5vZoneRelFp64[0] = relL2(readCanonF(), fZoneFp64[0]);
                    launchWaterWater3ZoneTest<false, 1, false, false, false, 2>(W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW, lcfgD.maxInnerWW, p, dAcc, 0, dLut1);
                    m5vZoneRelFp64[1] = relL2(readCanonF(), fZoneFp64[1]);
                    launchWaterWater3ZoneTest<false, 1, false, false, false, 3>(W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW, lcfgD.maxInnerWW, p, dAcc, 0, dLut1);
                    m5vZoneRelFp64[2] = relL2(readCanonF(), fZoneFp64[2]);

                    // Fallback N-Control 1: DisableMidFb = true on Mid zone (OnlyZone = 2) -> MUST fail on exact hit count drop!
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    CHK(cudaMemset(dZStats, 0, 7 * sizeof(int)));
                    launchWaterWater3ZoneTest<true, 1, true, false, true, 2>(
                        W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW,
                        lcfgD.maxInnerWW, p, dAcc, 0, dLut1, AaEwaldPoly13{}, nullptr, dZStats);
                    CHK(cudaMemcpy(hZStats, dZStats, 7 * sizeof(int), cudaMemcpyDeviceToHost));
                    m5vNMidFbHits = hZStats[1];
                    AaAccumulators aNM{}; CHK(cudaMemcpy(&aNM, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5vNMidFbZoneDe  = std::fabs((aNM.energy[0] + aNM.energy[1]) - eZoneFp64[1]);
                    m5vNMidFbZoneRel = relL2(readCanonF(), fZoneFp64[1]);

                    // Fallback N-Control 2: DisableFarFb = true on Far zone (OnlyZone = 3) -> MUST fail on exact hit count drop!
                    CHK(cudaMemset(dAcc, 0, sizeof(AaAccumulators)));
                    CHK(cudaMemset(dZStats, 0, 7 * sizeof(int)));
                    launchWaterWater3ZoneTest<true, 1, false, true, true, 3>(
                        W, dBox, lws.d_innerWW, lws.d_coreCountWW, lws.d_midCountWW, lws.d_innerCountWW,
                        lcfgD.maxInnerWW, p, dAcc, 0, dLut1, AaEwaldPoly13{}, nullptr, dZStats);
                    CHK(cudaMemcpy(hZStats, dZStats, 7 * sizeof(int), cudaMemcpyDeviceToHost));
                    m5vNFarFbHits = hZStats[2];
                    AaAccumulators aNF{}; CHK(cudaMemcpy(&aNF, dAcc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                    m5vNFarFbZoneDe  = std::fabs((aNF.energy[0] + aNF.energy[1]) - eZoneFp64[2]);
                    m5vNFarFbZoneRel = relL2(readCanonF(), fZoneFp64[2]);

                    cudaFree(dZStats);
                }
            }
            cudaFree(dLut1);
        }

        destroyTile16ListWorkspace(tws);
        destroyQuadListWorkspace(qws);
        freeListWorkspace(lws);
        cudaFree(dBox); cudaFree(dAcc); cudaFree(dLut2); cudaFree(dPasses); cudaFree(dC64);
        cudaFree(W.wO); cudaFree(W.wH1); cudaFree(W.wH2);
        cudaFree(W.vO); cudaFree(W.vH1); cudaFree(W.vH2);
        cudaFree(W.fNbO); cudaFree(W.fNbH1); cudaFree(W.fNbH2);
        cudaFree(W.fPmeO); cudaFree(W.fPmeH1); cudaFree(W.fPmeH2);
        cudaFree(W.origIdx);
    }

    const bool pass = (maxExpUlp <= 2) &&
                      (maxRsqrtUlp <= 2) &&
                      (maxDgLut <= 1.0e-6) &&
                      (maxDgPoly <= 1.0e-6) &&
                      (maxDgC64 <= 1.0e-6) &&
                      (lutF2BitDiffs == 0) &&
                      (mFL == 0 && mHL == 0 && mFP == 0 && mHP == 0) &&
                      (accFL.overflowFlags == 0 && accHL.overflowFlags == 0 && accFP.overflowFlags == 0 && accHP.overflowFlags == 0) &&
                      (dMinH > 0) &&
                      (fRelLut < 1.0e-6 && fRelPoly < 1.0e-6 && fRelLutProd < 1.0e-6 && fRelPolyProd < 1.0e-6) &&
                      (dELut < 1.0e-2 && dEPoly < 1.0e-2 && dVirLut < 1.0e-1) &&
                      (swAuditCleanMissed == 0 && swAuditCleanDup == 0) &&
                      (swN1Missed > 0 && (swN1Flags & kFlagListStale) != 0 && swN1De > 1.0e-6) &&
                      (swN2Dup > 0 && (swN2Flags & kFlagListDup) != 0 && swN2De > 1.0e-6) &&
                      (l5HalfOwnErr == 0 && l5QuadOwnErr == 0) &&
                      (fullCleanMissed == 0 && fullCleanDup == 0 && fullCleanCoreV == 0) &&
                      (fullN1CoreMissed > 0 && (fullN1CoreFlags & kFlagListStale) != 0 && fullN1CoreDe > 1.0e-6) &&
                      (fullN1ShellMissed > 0 && (fullN1ShellFlags & kFlagListStale) != 0 && fullN1ShellDe > 1.0e-6) &&
                      (fullN2Dup > 0 && (fullN2Flags & kFlagListDup) != 0 && fullN2De > 1.0e-6) &&
                      (fullN3ThreshViol > 0 && (fullN3ThreshFlags & kFlagCoreViolation) != 0) &&
                      (fullN3GeomViol > 0 && (fullN3GeomFlags & kFlagCoreViolation) != 0 && fullN3GeomDe > 1.0e-6) &&
                      ((fullN4Flags & kFlagListOverflow) != 0 && fullN4De > 1.0e-6) &&
                      (q4Ovf == 0) &&
                      (q4RelLutF2 < 1.0e-6 && q4RelProd < 1.0e-6 && q4RelPoly < 2.0e-6) &&
                      (fp64FullDirect < 5.0e-6 && fp64FullLutF2 < 5.0e-6 && fp64FullC64 < 5.0e-6 && fp64Q4C64 < 5.0e-6) &&
                      (q4De < 1.0e-2 && q4Dvir < 1.0e-1) &&
                      (q4CleanMissed == 0 && q4CleanDup == 0) &&
                      (q4N1Missed > 0 && (q4N1Flags & kFlagListStale) != 0 && q4N1De > 1.0e-6) &&
                      (q4N2Dup > 0 && (q4N2Flags & kFlagListDup) != 0 && q4N2De > 1.0e-6) &&
                      (q4N2OwnDup > 0 && (q4N2OwnFlags & kFlagListDup) != 0 && q4N2OwnDe > 1.0e-6) &&
                      ((q4N4InFlags & kFlagListOverflow) != 0 && q4N4InDe > 1.0e-6) &&
                      ((q4N4OutFlags & kFlagListOverflow) != 0 && q4N4OutDe > 1.0e-6) &&
                      (t16Ovf == 0 && fp64T16Poly < 5.0e-6 && fp64T16Lut < 5.0e-6 && t16RepeatRel < 1.0e-6) &&
                      (t16De < 1.0e-2 && t16Dvir < 1.0e-1) &&
                      (t16CleanMissed == 0 && t16CleanDup == 0) &&
                      (t16N1MapMissed > 0 && (t16N1MapFlags & kFlagListStale) != 0) &&
                      (t16N1Missed > 0 && (t16N1Flags & kFlagListStale) != 0 && t16N1De > 1.0e-6) &&
                      (t16N2Dup > 0 && (t16N2Flags & kFlagListDup) != 0 && t16N2De > 1.0e-6) &&
                      (t16N2OwnDup > 0 && (t16N2OwnFlags & kFlagListDup) != 0 && t16N2OwnDe > 1.0e-6) &&
                      ((t16N4InFlags & kFlagListOverflow) != 0 && t16N4InDe > 1.0e-6) &&
                      ((t16N4OutFlags & kFlagListOverflow) != 0 && t16N4OutDe > 1.0e-6) &&
                      (ft2Ovf == 0 && ft2CleanMissed == 0 && ft2CleanDup == 0 && ft2ShellCountTotal > 0 && ft2RepeatBitDiffs == 0) &&
                      (fp64Ft2Lut < 5.0e-6 && ft2De < 1.0e-2 && ft2Dvir < 1.0e-1) &&
                      (fp64Ft2ShellFb < 5.0e-6 && ft2ShellFbVsCore < 1.0e-6 && ft2ShellFbDe < 1.0e-2 && ft2ShellFbDvir < 1.0e-1) &&
                      ((ft2N4OutFlags & kFlagListOverflow) != 0) &&
                      fp64RefSelfCheckOk &&
                      (pmeAll4Ovf == 0 && pmeFusedVsFp64Rel < 1.0e-5 && pmeFusedDeFp64 < 2.02e-2 && pmeFusedDvirFp64 < 1.0e-2) &&
                      (pmeSplit6nmCount >= 200 && pmeSplit6nmOvf == 0 && pmeSplit6nmVsFp64Rel < 1.0e-5 && pmeSplit6nmDeFp64 < 2.02e-2 && pmeSplit6nmDvirFp64 < 1.0e-2) &&
                      (pmeSplitSpreadPaths[0] == nWSolKept && pmeSplitSpreadPaths[1] == 0 && pmeSplitGatherPaths[0] == nWSolKept && pmeSplitGatherPaths[1] == 0) &&
                      (pmeSplitNoHealVsFp64Rel > 1.0e-2 && pmeSplitNoHealDe > 1.0) &&
                      (nWSolKept >= 400 && solMinRO_nm <= 0.20 && solMinRO_nm >= 0.18 && solMinRH_nm <= 0.17 && solMinRH_nm >= 0.15 && solContactsUnder027 >= 5) &&
                      (solFastVsFp64Rel < 5.0e-6 && solFastDe < 1.0e-2 && solFastDeRel < 1.0e-5 && solFastDvir < 1.0e-1 && solFastRepeatRel < 1.0e-6) &&
                      (m5uOvf == 0 && m5uCleanMissed == 0 && m5uCleanDup == 0 && m5uCoreCountTotal > 0 && m5uShellCountTotal > 0) &&
                      (fp64M5uLut < 5.0e-6 && fp64M5uPoly < 5.0e-6 && m5uDe < 1.0e-2 && m5uDvir < 1.0e-1) &&
                      (m5uRepeatBitDiffs == 0 && m5uRepeatRel == 0.0) &&
                      (fp64M5uShellFb < 5.0e-6 && m5uShellFbVsCore < 1.0e-6 && m5uShellFbDe < 1.0e-2 && m5uShellFbDvir < 1.0e-1) &&
                      (fp64ShellHitCount > 0 && m5uShellEvalHits == fp64ShellHitCount && m5uShellOnlyRelFp64 < 1.0e-3 && m5uShellOnlyDe < 1.0e-3 && m5uShellOnlyDvir < 1.0e-2) &&
                      (m5uNShellOffFullRel > 1.0e-5 && m5uNShellOffDe > 1.0e-2) &&
                      (m5uNShellNoTailHits >= 0 && m5uNShellNoTailHits < fp64ShellHitCount && m5uNShellNoTailRel > 0.1 && m5uNShellNoTailDe > 1.0e-2) &&
                      (m5uPartMoveMissed == 0 && m5uPartMoveDup == 0 && m5uPartMoveFlags == 0 && m5uPartMoveRel < 5.0e-6 && m5uPartMoveDe < 1.0e-2) &&
                      (m5uPartCrossDup > 0 && (m5uPartCrossFlags & kFlagListDup) != 0 && m5uPartCrossDe > 1.0e-6) &&
                      (m5uPartCntMissed > 0 && m5uPartCntDup > 0 && (m5uPartCntFlags & (kFlagListStale | kFlagListDup)) == (kFlagListStale | kFlagListDup)) &&
                      (m5uSplitCount >= 200 && m5uSplitMissed == 0 && m5uSplitDup == 0 && m5uSplitOvf == 0 && fp64M5uSplitLut < 5.0e-6 && fp64M5uSplitPoly < 5.0e-6 && m5uSplitDe < 1.0e-2 && m5uSplitDvir < 1.0e-1) &&
                      (m5uFiniteCleanFlags == 0 && (m5uNanFlags & kFlagNonFinite) != 0) &&
                      (m5uN1CoreMissed > 0 && (m5uN1CoreFlags & kFlagListStale) != 0 && m5uN1CoreDe > 1.0e-6) &&
                      (m5uN1ShellMissed > 0 && (m5uN1ShellFlags & kFlagListStale) != 0 && m5uN1ShellDe > 1.0e-6) &&
                      (m5uN2CoreDup > 0 && (m5uN2CoreFlags & kFlagListDup) != 0 && m5uN2CoreDe > 1.0e-6) &&
                      (m5uN2ShellDup > 0 && (m5uN2ShellFlags & kFlagListDup) != 0 && m5uN2ShellDe > 1.0e-6) &&
                      ((m5uN4OutFlags & kFlagListOverflow) != 0 && m5uN4OutDe > 1.0e-2) &&
                      ((m5uN4InRebuildFlags & kFlagListOverflow) != 0 && m5uN4InRebuildDe > 1.0e-2) &&
                      ((m5uN4InPruneFlags & kFlagListOverflow) != 0 && m5uN4InPruneDe > 1.0e-2) &&
                      (m5vFlatMissed == 0 && m5vFlatDup == 0 && m5vFlatOvf == 0 && fp64M5vFlat < 5.0e-6) &&
                      (m5vCleanMissed == 0 && m5vCleanDup == 0 && m5vOvf == 0 && m5vCoreTot > 0 && m5vMidTot > 0 && m5vFarTot > 0) &&
                      (fp64M5vLut < 5.0e-6 && fp64M5vPoly < 5.0e-6 && m5vDe < 1.0e-2 && m5vDvir < 1.0e-1) &&
                      (m5vRepeatBitDiffs == 0 && m5vRepeatRel == 0.0) &&
                      (m5vSplitCount >= 200 && m5vSplitMissed == 0 && m5vSplitDup == 0 && m5vSplitOvf == 0 && fp64M5vSplitLut < 5.0e-6 && fp64M5vSplitPoly < 5.0e-6 && m5vSplitDe < 1.0e-2 && m5vSplitDvir < 1.0e-1) &&
                      (m5vDispMissed == 0 && m5vDispDup == 0 && m5vDispOvf == 0 && m5vDispMidPairsMoved >= 4 && m5vDispFarPairsMoved >= 4) &&
                      (m5vFp64Hits[0] > 0 && m5vFp64Hits[1] > 0 && m5vFp64Hits[2] > 0) &&
                      (m5vGpuHits[0] == m5vFp64Hits[0] && m5vGpuHits[1] == m5vFp64Hits[1] && m5vGpuHits[2] == m5vFp64Hits[2]) &&
                      (m5vMidFbCount >= 4 && m5vFarFbCount >= 4 && m5vMidFbSiteHits >= 4 && m5vFarFbSiteHits >= 4) &&
                      (m5vDispFullRel < 5.0e-6 && m5vDispDe < 1.0e-2 && m5vDispDvir < 1.0e-1) &&
                      (m5vZoneRelFp64[0] < 1.0e-3 && m5vZoneRelFp64[1] < 1.0e-3 && m5vZoneRelFp64[2] < 1.0e-3) &&
                      (m5vNMidFbHits == m5vFp64Hits[1] - m5vMidFbSiteHits && m5vNMidFbHits < m5vFp64Hits[1] && m5vNMidFbZoneRel > 1.0e-4 && m5vNMidFbZoneDe > 1.0e-5) &&
                      (m5vNFarFbHits == m5vFp64Hits[2] - m5vFarFbSiteHits && m5vNFarFbHits < m5vFp64Hits[2] && m5vNFarFbZoneRel > 1.0e-4 && m5vNFarFbZoneDe > 1.0e-5) &&
                      ((m5vPartMidLoFlags & (kFlagListStale | kFlagListDup)) == (kFlagListStale | kFlagListDup)) &&
                      ((m5vPartMidHiFlags & (kFlagListStale | kFlagListDup)) == (kFlagListStale | kFlagListDup)) &&
                      (m5vN1MidMissed > 0 && (m5vN1MidFlags & kFlagListStale) != 0 && m5vN1MidDe > 1.0e-6) &&
                      (m5vN1FarMissed > 0 && (m5vN1FarFlags & kFlagListStale) != 0 && m5vN1FarDe > 1.0e-6) &&
                      (m5vN2MidDup > 0 && (m5vN2MidFlags & kFlagListDup) != 0 && m5vN2MidDe > 1.0e-6) &&
                      (m5vN2FarDup > 0 && (m5vN2FarFlags & kFlagListDup) != 0 && m5vN2FarDe > 1.0e-6);

    std::printf("{\n"
                "  \"pass\": %s,\n"
                "  \"expf_max_ulp\": %lld, \"expf_max_rel\": %.3e,\n"
                "  \"rsqrtf_max_ulp\": %lld,\n"
                "  \"lut1536_dev_dg_r3\": %.3e, \"lut1536_dev_df_r3\": %.3e, \"lut1536f2_bit_diffs\": %d,\n"
                "  \"poly13_dev_dg_r3\": %.3e, \"poly13_dev_df_r3\": %.3e,\n"
                "  \"cubic64_dev_dg_r3\": %.3e, \"cubic64_dev_df_r3\": %.3e,\n"
                "  \"half_vs_full_lut_f_rel_l2\": %.3e, \"half_vs_full_poly_f_rel_l2\": %.3e,\n"
                "  \"half_prod_vs_full_lut_f_rel_l2\": %.3e, \"half_prod_vs_full_poly_f_rel_l2\": %.3e,\n"
                "  \"half_vs_full_dE_lut\": %.3e, \"half_vs_full_dE_poly\": %.3e, \"half_vs_full_dVir_max\": %.3e,\n"
                "  \"missed_full_lut\": %d, \"missed_half_lut\": %d, \"missed_full_poly\": %d, \"missed_half_poly\": %d,\n"
                "  \"base_overflow_flags\": {\"full_lut\": %d, \"half_lut\": %d, \"full_poly\": %d, \"half_poly\": %d},\n"
                "  \"fp64_ref_selfcheck\": {\"pass\": %s, \"f_sw_rc_minus_eps\": %.3e, \"v_sw_rc_minus_eps\": %.3e, \"fd_err_1p10\": %.3e},\n"
                "  \"deg_full_min_max\": [%d, %d], \"deg_half_min_max\": [%d, %d],\n"
                "  \"l5_own_max_idx\": %d, \"l5_half_own_err\": %d, \"l5_quad_own_err\": %d,\n"
                "  \"sw_clean\": {\"missed\": %d, \"dup\": %d},\n"
                "  \"sw_n1\": {\"missed\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"sw_n2\": {\"dup\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"full_clean\": {\"missed\": %d, \"dup\": %d, \"core_viol\": %d},\n"
                "  \"full_n1_core\": {\"missed\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"full_n1_shell\": {\"missed\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"full_n2\": {\"dup\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"full_n3_thresh\": {\"core_viol\": %d, \"flags\": %d},\n"
                "  \"full_n3_geom\": {\"core_viol\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"full_n4\": {\"flags\": %d, \"dE\": %.3e},\n"
                "  \"q4_vs_full_lutf2_f_rel_l2\": %.3e, \"q4_prod_vs_full_f_rel_l2\": %.3e, \"q4_poly_vs_full_f_rel_l2\": %.3e, \"q4_c64_vs_full_f_rel_l2\": %.3e, \"full_c64_vs_ref_f_rel_l2\": %.3e,\n"
                "  \"q4_dE\": %.3e, \"q4_dVir\": %.3e, \"q4_ovf\": %d,\n"
                "  \"q4_clean\": {\"missed\": %d, \"dup\": %d},\n"
                "  \"q4_n1\": {\"missed\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"q4_n2_dup\": {\"dup\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"q4_n2_owner\": {\"dup\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"q4_n4_inner\": {\"flags\": %d, \"dE\": %.3e}, \"q4_n4_outer\": {\"flags\": %d, \"dE\": %.3e},\n"
                "  \"fp64_ref_limit_half_spec_f1\": 5.000e-06,\n"
                "  \"fp64_ref_rel_l2\": {\"full_direct\": %.3e, \"full_lutf2\": %.3e, \"full_c64\": %.3e, \"q4_c64\": %.3e, \"t16_poly\": %.3e, \"t16_lut\": %.3e},\n"
                "  \"t16_repeat_rel_l2\": %.3e, \"t16_dE_vs_fp64\": %.3e, \"t16_dVir_vs_fp64\": %.3e, \"t16_ovf\": %d,\n"
                "  \"t16_clean\": {\"missed\": %d, \"dup\": %d},\n"
                "  \"t16_n1_map\": {\"missed\": %d, \"flags\": %d},\n"
                "  \"t16_n1\": {\"missed\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"t16_n2_dup\": {\"dup\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"t16_n2_owner\": {\"dup\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"t16_n4_inner\": {\"flags\": %d, \"dE\": %.3e}, \"t16_n4_outer\": {\"flags\": %d, \"dE\": %.3e},\n"
                "  \"ft2_clean\": {\"missed\": %d, \"dup\": %d, \"ovf\": %d, \"shell_pairs\": %d},\n"
                "  \"ft2_vs_fp64\": {\"f_rel_l2\": %.3e, \"dE\": %.3e, \"dVir\": %.3e},\n"
                "  \"ft2_shell_fallback\": {\"f_rel_l2_fp64\": %.3e, \"f_rel_l2_vs_core\": %.3e, \"dE\": %.3e, \"dVir\": %.3e},\n"
                "  \"ft2_n4_outer_flags\": %d, \"ft2_repeat_bit_diffs\": %d,\n"
                "  \"pme_fused_fft52\": {\"f_rel_l2_vs_fp64\": %.3e, \"dE_vs_fp64\": %.3e, \"dVir_vs_fp64\": %.3e, \"f_rel_l2_vs_cufft_desc\": %.3e, \"dE_vs_cufft_desc\": %.3e, \"dVir_vs_cufft_desc\": %.3e, \"ovf\": %d},\n"
                "  \"pme_fused_split_6nm\": {\"n_split\": %d, \"spread_fused\": %d, \"spread_fallback\": %d, \"gather_fused\": %d, \"gather_fallback\": %d, \"f_rel_l2_vs_fp64\": %.3e, \"dE_vs_fp64\": %.3e, \"dVir_vs_fp64\": %.3e, \"ovf\": %d},\n"
                "  \"pme_fused_split_n_noheal\": {\"f_rel_l2_vs_fp64\": %.3e, \"dE_vs_fp64\": %.3e},\n"
                "  \"solute_fast_lut_ldg\": {\"n_waters\": %d, \"r_min_O_nm\": %.4f, \"r_min_H_nm\": %.4f, \"contacts_lt_027\": %d, \"f_rel_l2_vs_fp64\": %.3e, \"dE\": %.3e, \"dE_rel\": %.3e, \"dVir\": %.3e, \"repeat_rel_l2\": %.3e},\n"
                "  \"m5u_clean\": {\"missed\": %d, \"dup\": %d, \"ovf\": %d, \"core_pairs\": %d, \"shell_pairs\": %d},\n"
                "  \"m5u_vs_fp64\": {\"lut1536\": %.3e, \"poly13\": %.3e, \"dE\": %.3e, \"dVir\": %.3e},\n"
                "  \"m5u_k2ww_fixed_list_repeat\": {\"bit_diffs\": %d, \"rel_l2\": %.3e},\n"
                "  \"m5u_shell_fallback\": {\"f_rel_l2_fp64\": %.3e, \"f_rel_l2_vs_core\": %.3e, \"dE\": %.3e, \"dVir\": %.3e},\n"
                "  \"m5u_shell_only\": {\"fp64_hits\": %d, \"gpu_hits\": %d, \"f_rel_l2_shell_norm\": %.3e, \"dE\": %.3e, \"dVir\": %.3e},\n"
                "  \"m5u_n_shell_off\": {\"f_rel_l2_full\": %.3e, \"dE\": %.3e},\n"
                "  \"m5u_n_shell_notail\": {\"gpu_hits\": %d, \"f_rel_l2_shell_norm\": %.3e, \"dE\": %.3e},\n"
                "  \"m5u_part_move_inv\": {\"missed\": %d, \"dup\": %d, \"flags\": %d, \"f_rel_l2\": %.3e, \"dE\": %.3e},\n"
                "  \"m5u_part_cross_dup\": {\"dup\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"m5u_part_count_viol\": {\"missed\": %d, \"dup\": %d, \"flags\": %d},\n"
                "  \"m5u_split_waters\": {\"n_split\": %d, \"missed\": %d, \"dup\": %d, \"ovf\": %d, \"lut1536\": %.3e, \"poly13\": %.3e, \"dE\": %.3e, \"dVir\": %.3e},\n"
                "  \"m5u_nonfinite_ctrl\": {\"clean_flags\": %d, \"nan_flags\": %d},\n"
                "  \"m5u_n1_core\": {\"missed\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"m5u_n1_shell\": {\"missed\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"m5u_n2_core\": {\"dup\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"m5u_n2_shell\": {\"dup\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"m5u_n4_outer\": {\"flags\": %d, \"dE\": %.3e},\n"
                "  \"m5u_n4_inner_rebuild\": {\"flags\": %d, \"dE\": %.3e},\n"
                "  \"m5u_n4_inner_prune\": {\"flags\": %d, \"dE\": %.3e},\n"
                "  \"m5v_flat_fastk1\": {\"missed\": %d, \"dup\": %d, \"ovf\": %d, \"f_rel_l2_fp64\": %.3e},\n"
                "  \"m5v_3zone_clean\": {\"z1_nm\": %.5f, \"z2_nm\": %.5f, \"missed\": %d, \"dup\": %d, \"ovf\": %d, \"core_pairs\": %d, \"mid_pairs\": %d, \"far_pairs\": %d},\n"
                "  \"m5v_3zone_vs_fp64\": {\"lut1536\": %.3e, \"poly13\": %.3e, \"dE\": %.3e, \"dVir\": %.3e},\n"
                "  \"m5v_3zone_repeat\": {\"bit_diffs\": %d, \"rel_l2\": %.3e},\n"
                "  \"m5v_3zone_split\": {\"n_split\": %d, \"missed\": %d, \"dup\": %d, \"ovf\": %d, \"lut1536\": %.3e, \"poly13\": %.3e, \"dE\": %.3e, \"dVir\": %.3e},\n"
                "  \"m5v_3zone_displaced\": {\"missed\": %d, \"dup\": %d, \"ovf\": %d, \"mid_pairs_pulled\": %d, \"far_pairs_pulled\": %d, \"fp64_hits\": [%d, %d, %d], \"gpu_hits\": [%d, %d, %d], \"mid_fb_pred\": %d, \"far_fb_pred\": %d, \"mid_fb_site_hits\": %d, \"far_fb_site_hits\": %d, \"full_f_rel_l2\": %.3e, \"dE\": %.3e, \"dVir\": %.3e, \"zone_own_norm_rel_l2\": [%.3e, %.3e, %.3e]},\n"
                "  \"m5v_3zone_n_mid_fb\": {\"gpu_hits\": %d, \"f_rel_l2_mid_norm\": %.3e, \"dE_mid\": %.3e},\n"
                "  \"m5v_3zone_n_far_fb\": {\"gpu_hits\": %d, \"f_rel_l2_far_norm\": %.3e, \"dE_far\": %.3e},\n"
                "  \"m5v_3zone_part_viol\": {\"mid_lt_core_flags\": %d, \"mid_gt_tot_flags\": %d},\n"
                "  \"m5v_3zone_n1_mid\": {\"missed\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"m5v_3zone_n1_far\": {\"missed\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"m5v_3zone_n2_mid\": {\"dup\": %d, \"flags\": %d, \"dE\": %.3e},\n"
                "  \"m5v_3zone_n2_far\": {\"dup\": %d, \"flags\": %d, \"dE\": %.3e}\n"
                "}\n",
                pass ? "true" : "false",
                (long long)maxExpUlp, maxExpRel, (long long)maxRsqrtUlp,
                maxDgLut, maxDfLut, lutF2BitDiffs, maxDgPoly, maxDfPoly, maxDgC64, maxDfC64,
                fRelLut, fRelPoly, fRelLutProd, fRelPolyProd, dELut, dEPoly, dVirLut,
                mFL, mHL, mFP, mHP,
                accFL.overflowFlags, accHL.overflowFlags, accFP.overflowFlags, accHP.overflowFlags,
                fp64RefSelfCheckOk ? "true" : "false", fp64SelfCheckFRcEps, fp64SelfCheckVRcEps, fp64SelfCheckFdErr,
                dMinF, dMaxF, dMinH, dMaxH,
                l5OwnMaxIdx, l5HalfOwnErr, l5QuadOwnErr,
                swAuditCleanMissed, swAuditCleanDup,
                swN1Missed, swN1Flags, swN1De,
                swN2Dup, swN2Flags, swN2De,
                fullCleanMissed, fullCleanDup, fullCleanCoreV,
                fullN1CoreMissed, fullN1CoreFlags, fullN1CoreDe,
                fullN1ShellMissed, fullN1ShellFlags, fullN1ShellDe,
                fullN2Dup, fullN2Flags, fullN2De,
                fullN3ThreshViol, fullN3ThreshFlags,
                fullN3GeomViol, fullN3GeomFlags, fullN3GeomDe,
                fullN4Flags, fullN4De,
                q4RelLutF2, q4RelProd, q4RelPoly, q4RelC64, fullRelC64, q4De, q4Dvir, q4Ovf,
                q4CleanMissed, q4CleanDup,
                q4N1Missed, q4N1Flags, q4N1De,
                q4N2Dup, q4N2Flags, q4N2De,
                q4N2OwnDup, q4N2OwnFlags, q4N2OwnDe,
                q4N4InFlags, q4N4InDe, q4N4OutFlags, q4N4OutDe,
                fp64FullDirect, fp64FullLutF2, fp64FullC64, fp64Q4C64, fp64T16Poly, fp64T16Lut,
                t16RepeatRel, t16De, t16Dvir, t16Ovf,
                t16CleanMissed, t16CleanDup,
                t16N1MapMissed, t16N1MapFlags,
                t16N1Missed, t16N1Flags, t16N1De,
                t16N2Dup, t16N2Flags, t16N2De,
                t16N2OwnDup, t16N2OwnFlags, t16N2OwnDe,
                t16N4InFlags, t16N4InDe, t16N4OutFlags, t16N4OutDe,
                ft2CleanMissed, ft2CleanDup, ft2Ovf, ft2ShellCountTotal,
                fp64Ft2Lut, ft2De, ft2Dvir,
                fp64Ft2ShellFb, ft2ShellFbVsCore, ft2ShellFbDe, ft2ShellFbDvir,
                ft2N4OutFlags, ft2RepeatBitDiffs,
                pmeFusedVsFp64Rel, pmeFusedDeFp64, pmeFusedDvirFp64, pmeAll4VsCufftRel, pmeAll4De, pmeAll4Dvir, pmeAll4Ovf,
                pmeSplit6nmCount, pmeSplitSpreadPaths[0], pmeSplitSpreadPaths[1], pmeSplitGatherPaths[0], pmeSplitGatherPaths[1],
                pmeSplit6nmVsFp64Rel, pmeSplit6nmDeFp64, pmeSplit6nmDvirFp64, pmeSplit6nmOvf,
                pmeSplitNoHealVsFp64Rel, pmeSplitNoHealDe,
                nWSolKept, solMinRO_nm, solMinRH_nm, solContactsUnder027, solFastVsFp64Rel, solFastDe, solFastDeRel, solFastDvir, solFastRepeatRel,
                m5uCleanMissed, m5uCleanDup, m5uOvf, m5uCoreCountTotal, m5uShellCountTotal,
                fp64M5uLut, fp64M5uPoly, m5uDe, m5uDvir,
                m5uRepeatBitDiffs, m5uRepeatRel,
                fp64M5uShellFb, m5uShellFbVsCore, m5uShellFbDe, m5uShellFbDvir,
                fp64ShellHitCount, m5uShellEvalHits, m5uShellOnlyRelFp64, m5uShellOnlyDe, m5uShellOnlyDvir,
                m5uNShellOffFullRel, m5uNShellOffDe,
                m5uNShellNoTailHits, m5uNShellNoTailRel, m5uNShellNoTailDe,
                m5uPartMoveMissed, m5uPartMoveDup, m5uPartMoveFlags, m5uPartMoveRel, m5uPartMoveDe,
                m5uPartCrossDup, m5uPartCrossFlags, m5uPartCrossDe,
                m5uPartCntMissed, m5uPartCntDup, m5uPartCntFlags,
                m5uSplitCount, m5uSplitMissed, m5uSplitDup, m5uSplitOvf, fp64M5uSplitLut, fp64M5uSplitPoly, m5uSplitDe, m5uSplitDvir,
                m5uFiniteCleanFlags, m5uNanFlags,
                m5uN1CoreMissed, m5uN1CoreFlags, m5uN1CoreDe,
                m5uN1ShellMissed, m5uN1ShellFlags, m5uN1ShellDe,
                m5uN2CoreDup, m5uN2CoreFlags, m5uN2CoreDe,
                m5uN2ShellDup, m5uN2ShellFlags, m5uN2ShellDe,
                m5uN4OutFlags, m5uN4OutDe,
                m5uN4InRebuildFlags, m5uN4InRebuildDe,
                m5uN4InPruneFlags, m5uN4InPruneDe,
                m5vFlatMissed, m5vFlatDup, m5vFlatOvf, fp64M5vFlat,
                double(kThreeZoneZ1), double(kThreeZoneZ2), m5vCleanMissed, m5vCleanDup, m5vOvf, m5vCoreTot, m5vMidTot, m5vFarTot,
                fp64M5vLut, fp64M5vPoly, m5vDe, m5vDvir,
                m5vRepeatBitDiffs, m5vRepeatRel,
                m5vSplitCount, m5vSplitMissed, m5vSplitDup, m5vSplitOvf, fp64M5vSplitLut, fp64M5vSplitPoly, m5vSplitDe, m5vSplitDvir,
                m5vDispMissed, m5vDispDup, m5vDispOvf, m5vDispMidPairsMoved, m5vDispFarPairsMoved,
                m5vFp64Hits[0], m5vFp64Hits[1], m5vFp64Hits[2], m5vGpuHits[0], m5vGpuHits[1], m5vGpuHits[2],
                m5vMidFbCount, m5vFarFbCount, m5vMidFbSiteHits, m5vFarFbSiteHits, m5vDispFullRel, m5vDispDe, m5vDispDvir,
                m5vZoneRelFp64[0], m5vZoneRelFp64[1], m5vZoneRelFp64[2],
                m5vNMidFbHits, m5vNMidFbZoneRel, m5vNMidFbZoneDe,
                m5vNFarFbHits, m5vNFarFbZoneRel, m5vNFarFbZoneDe,
                m5vPartMidLoFlags, m5vPartMidHiFlags,
                m5vN1MidMissed, m5vN1MidFlags, m5vN1MidDe,
                m5vN1FarMissed, m5vN1FarFlags, m5vN1FarDe,
                m5vN2MidDup, m5vN2MidFlags, m5vN2MidDe,
                m5vN2FarDup, m5vN2FarFlags, m5vN2FarDe);
    return pass ? 0 : 1;
}
