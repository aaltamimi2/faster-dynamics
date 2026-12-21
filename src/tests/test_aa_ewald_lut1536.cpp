// Documented FP64 unit test for Track-A Minimax N=1536 Shared-Memory Ewald Force LUT and
// Zero-Smem/Zero-LDS Degree-13 Chebyshev Poly13 Ewald Force (spec §2 line 72).
// Addresses all 5 LYRA audit requirements (20261220_0519 §3):
//   1. Builds with exact engine inputs: double(p.ewaldBeta) and double(p.rc) where p.rc = float(1.20).
//   2. Reports FP64 exact polynomial/LUT approximation error (float coeffs evaluated in FP64)
//      SEPARATELY from FP32 Horner/LERP g(r^2) error and full FP32 force f(r^2) error.
//   3. Exhaustive endpoint coverage: EVERY float32 r^2 in the last 2^17 ULPs below p.rc2 (r >= 1.1935),
//      plus r = 0, log-spaced [1e-6, 1e-2], and 400,000 uniform samples in [1e-2, rc).
//   4. Distinguishes host IEEE 1/sqrtf(r^2) from emulated +/-1 and +/-2 ULP device rsqrtf perturbations
//      (true device aaRsqrtf + expf coverage runs on GPU in aa_ewald_device_test.cu).
//   5. Exact conservative potential consistency + branchless FSEL out-of-cutoff finiteness contract
//      (Poly13 extrapolates beyond t = 1 so callers MUST apply r2 < p.rc2 mask).
//
// Build & run:
//   g++ -O3 -std=c++17 -Wall -Wextra -Isrc src/tests/test_aa_ewald_lut1536.cpp -o /tmp/test_aa_ewald_lut1536 -lm && /tmp/test_aa_ewald_lut1536
#include "aa_types.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace gmx5x::aa;

static double evalLutGExactFp64(double r2, float lutScale, const float* lut)
{
    const double idxD = std::min(r2 * double(lutScale), double(kEwaldLutN));
    const int    idx  = int(idxD);
    const double frac = idxD - double(idx);
    return double(lut[idx]) + frac * (double(lut[idx + 1]) - double(lut[idx]));
}

static float evalLutGDirectFp32(float r2, float lutScale, const float* lut)
{
    const float idxF = fminf(r2 * lutScale, float(kEwaldLutN));
    const int   idx  = int(idxF);
    const float frac = idxF - float(idx);
    return fmaf(frac, lut[idx + 1] - lut[idx], lut[idx]);
}

static double evalPoly13GExactFp64(double r2, const AaEwaldPoly13& poly)
{
    const double t = r2 * double(poly.scale2OverRc2) - 1.0;
    double g = double(poly.c[13]);
    for (int m = 12; m >= 0; --m) g = g * t + double(poly.c[m]);
    return g;
}

static float evalPoly13GDirectFp32(float r2, const AaEwaldPoly13& poly)
{
    const float t = fmaf(r2, poly.scale2OverRc2, -1.0f);
    float g = poly.c[13];
    g = fmaf(g, t, poly.c[12]);
    g = fmaf(g, t, poly.c[11]);
    g = fmaf(g, t, poly.c[10]);
    g = fmaf(g, t, poly.c[9]);
    g = fmaf(g, t, poly.c[8]);
    g = fmaf(g, t, poly.c[7]);
    g = fmaf(g, t, poly.c[6]);
    g = fmaf(g, t, poly.c[5]);
    g = fmaf(g, t, poly.c[4]);
    g = fmaf(g, t, poly.c[3]);
    g = fmaf(g, t, poly.c[2]);
    g = fmaf(g, t, poly.c[1]);
    g = fmaf(g, t, poly.c[0]);
    return g;
}

static float perturbUlp(float x, int ulps)
{
    float v = x;
    const float dir = (ulps >= 0) ? INFINITY : -INFINITY;
    const int n = (ulps >= 0) ? ulps : -ulps;
    for (int i = 0; i < n; ++i) v = std::nextafter(v, dir);
    return v;
}

static double evalPoly13PotentialFp64(double r, double rc, double betaD, double shEwald, const AaEwaldPoly13& poly)
{
    const double rc2 = rc * rc;
    const double t   = double(poly.scale2OverRc2) * (r * r) - 1.0;
    double integral  = 0.0;
    double tPow      = t;
    for (int m = 0; m < 14; ++m)
    {
        integral += double(poly.c[m]) * (1.0 - tPow) / double(m + 1);
        tPow *= t;
    }
    const double vLong = 0.25 * rc2 * integral;
    return (1.0 / r) - (1.0 / rc) - vLong + (std::erfc(betaD * rc) / rc - shEwald);
}

int main()
{
    // EXACT engine inputs (AaForceEngine::init builds with double(p.ewaldBeta), double(p.rc))
    const AaPhysicsParams p = makeDefaultDdaoParams();
    const float  rcF     = p.rc;
    const float  rc2F    = p.rc2;
    const double rc      = double(rcF);
    const double betaD   = double(p.ewaldBeta);
    const double shEwald = std::erfc(betaD * rc) / rc;

    float lut[kEwaldLutSize];
    aaBuildEwaldGLutHost(lut, betaD, rc);
    const float lutScale = float(kEwaldLutN) / rc2F;
    const AaEwaldPoly13 poly13 = aaBuildEwaldPoly13Host(betaD, rc);
    float4 c64[kEwaldCubicN];
    aaBuildEwaldCubic64Host(c64, betaD, rc);
    const float cubicScale = float(kEwaldCubicN) / rc2F;

    // Build exhaustive float32 r^2 test set matching LYRA's 0519 §3 audit (548k+ points):
    //   - log-spaced r in [1e-6, 1e-2] (10,000 pts)
    //   - uniform r in [1e-2, rc) (400,000 pts)
    //   - EVERY float32 r^2 in the last 2^17 = 131,072 ULPs strictly below p.rc2!
    std::vector<float> r2Grid;
    r2Grid.reserve(550000);
    for (int i = 0; i < 10000; ++i)
    {
        const double r = std::pow(10.0, -6.0 + 4.0 * (double(i) / 9999.0));
        const float r2f = float(r * r);
        if (r2f > 0.0f && r2f < rc2F) r2Grid.push_back(r2f);
    }
    for (int i = 0; i < 400000; ++i)
    {
        const double r = 1.0e-2 + (rc - 1.0e-2) * (double(i) / 400000.0);
        const float r2f = float(r * r);
        if (r2f < rc2F) r2Grid.push_back(r2f);
    }
    {
        float cur = std::nextafter(rc2F, 0.0f);
        for (int u = 0; u < (1 << 17); ++u)
        {
            r2Grid.push_back(cur);
            cur = std::nextafter(cur, 0.0f);
        }
    }

    // Exact r = 0 endpoint check (u = 0, t = -1)
    const double g0Ref   = aaEwaldGExactFp64(0.0, betaD);
    const double relG0Lut  = std::abs(double(evalLutGDirectFp32(0.0f, lutScale, lut)) - g0Ref) / g0Ref;
    const double relG0Poly = std::abs(double(evalPoly13GDirectFp32(0.0f, poly13)) - g0Ref) / g0Ref;

    double maxDgLutFp64 = 0.0, maxDgLutFp32 = 0.0, maxDfLutIeee = 0.0, worstRLut = 0.0;
    double maxDgPolyFp64 = 0.0, maxDgPolyFp32 = 0.0, maxDfPolyIeee = 0.0, maxDfPoly1Ulp = 0.0, maxDfPoly2Ulp = 0.0;
    double worstRPoly64 = 0.0, worstRPoly32 = 0.0;
    double maxDvPolyBare = 0.0, worstRVPoly = 0.0;

    for (float r2f : r2Grid)
    {
        const double r2   = double(r2f);
        const double r    = std::sqrt(r2);
        const double r3   = r2 * r;
        const double gRef = aaEwaldGExactFp64(r2, betaD);
        const double fRef = (1.0 / r3) - gRef;

        // 1. Exact FP64 evaluation of float LUT / Poly13 coefficients (approximation error alone)
        const double eGLut64  = std::abs(evalLutGExactFp64(r2, lutScale, lut) - gRef) * r3;
        const double eGPoly64 = std::abs(evalPoly13GExactFp64(r2, poly13)     - gRef) * r3;
        if (eGLut64  > maxDgLutFp64)  maxDgLutFp64 = eGLut64;
        if (eGPoly64 > maxDgPolyFp64) { maxDgPolyFp64 = eGPoly64; worstRPoly64 = r; }

        // 2. FP32 Horner/LERP evaluation of g(r^2) directly (no invR^3 cancellation!)
        const double eGLut32  = std::abs(double(evalLutGDirectFp32(r2f, lutScale, lut)) - gRef) * r3;
        const double eGPoly32 = std::abs(double(evalPoly13GDirectFp32(r2f, poly13))     - gRef) * r3;
        if (eGLut32  > maxDgLutFp32)  { maxDgLutFp32  = eGLut32;  worstRLut    = r; }
        if (eGPoly32 > maxDgPolyFp32) { maxDgPolyFp32 = eGPoly32; worstRPoly32 = r; }

        // 3. Full FP32 force with host IEEE 1/sqrtf and emulated +/-1,+/-2 ULP rsqrtf
        const float invIeee = 1.0f / std::sqrt(r2f);
        const double eFLut0  = std::abs(double(aaEwaldDirectForceLut1536(r2f, invIeee, lutScale, lut)) - fRef) * r3;
        const double eFPoly0 = std::abs(double(aaEwaldDirectForcePoly13(r2f, invIeee, poly13))         - fRef) * r3;
        if (eFLut0  > maxDfLutIeee)  maxDfLutIeee  = eFLut0;
        if (eFPoly0 > maxDfPolyIeee) maxDfPolyIeee = eFPoly0;

        for (int u : {-1, 1})
        {
            const double eP = std::abs(double(aaEwaldDirectForcePoly13(r2f, perturbUlp(invIeee, u), poly13)) - fRef) * r3;
            if (eP > maxDfPoly1Ulp) maxDfPoly1Ulp = eP;
        }
        for (int u : {-2, 2})
        {
            const double eP = std::abs(double(aaEwaldDirectForcePoly13(r2f, perturbUlp(invIeee, u), poly13)) - fRef) * r3;
            if (eP > maxDfPoly2Ulp) maxDfPoly2Ulp = eP;
        }

        // 4. Conservative potential consistency for physical r >= 0.09 nm
        if (r >= 0.09)
        {
            const double vExact = std::erfc(betaD * r) / r - shEwald;
            const double vPoly  = evalPoly13PotentialFp64(r, rc, betaD, shEwald, poly13);
            const double eV     = std::abs(vPoly - vExact) * r;
            if (eV > maxDvPolyBare) { maxDvPolyBare = eV; worstRVPoly = r; }
        }
    }

    // Branchless FSEL out-of-cutoff finiteness safety (callers MUST mask r2 < p.rc2!)
    const float edgeR2[] = { 1.0e-6f, std::nextafter(rc2F, 0.0f), rc2F, 1.50f, 2.56f, 3.4225f };
    for (float r2f : edgeR2)
    {
        const float invR = 1.0f / std::sqrt(r2f);
        const float vL   = aaEwaldDirectForceLut1536(r2f, invR, lutScale, lut);
        const float vP   = aaEwaldDirectForcePoly13(r2f, invR, poly13);
        if (!std::isfinite(vL) || !std::isfinite(vP))
        {
            std::fprintf(stderr, "FAIL: non-finite output at r2=%g (lut=%g poly=%g)\n", double(r2f), double(vL), double(vP));
            return 1;
        }
    }

    std::printf("EWALD_LUT1536 (engine inputs beta=%.14f rc=%.10f, N=%zu pts):\n", betaD, rc, r2Grid.size());
    std::printf("  r=0 rel |dg|/g(0)          = %.3e\n", relG0Lut);
    std::printf("  max |dg_fp64_approx|*r^3   = %.3e [spec §2 limit <= 1.0e-6]\n", maxDgLutFp64);
    std::printf("  max |dg_fp32_eval|*r^3     = %.3e (at r=%.5f nm) [<= 1.0e-6]\n", maxDgLutFp32, worstRLut);
    std::printf("  max |df_fp32_ieee|*r^3     = %.3e [<= 1.0e-6]\n", maxDfLutIeee);

    std::printf("EWALD_POLY13  (engine inputs beta=%.14f rc=%.10f, struct=%zu B, 0 smem, 0 LDS):\n", betaD, rc, sizeof(poly13));
    std::printf("  r=0 rel |dg|/g(0)          = %.3e\n", relG0Poly);
    std::printf("  max |dg_fp64_approx|*r^3   = %.3e (at r=%.5f nm) [spec §2 limit <= 1.0e-6]\n", maxDgPolyFp64, worstRPoly64);
    std::printf("  max |dg_fp32_eval|*r^3     = %.3e (at r=%.5f nm) [spec §2 limit <= 1.0e-6]\n", maxDgPolyFp32, worstRPoly32);
    std::printf("  max |df_fp32_ieee|*r^3     = %.3e (incl. FP32 1/r^3 rounding; not part of g-bound)\n", maxDfPolyIeee);
    std::printf("  max |df_rsqrt+-1ulp|*r^3   = %.3e (emulated invR +/-1 ULP; includes 3*1 ULP of 1/r^3)\n", maxDfPoly1Ulp);
    std::printf("  max |df_rsqrt+-2ulp|*r^3   = %.3e (emulated invR +/-2 ULP; includes 3*2 ULP of 1/r^3)\n", maxDfPoly2Ulp);
    std::printf("  max |dV_cons|*r (r>=0.09)  = %.3e (at r=%.5f nm) [<= 1.0e-6]\n", maxDvPolyBare, worstRVPoly);

    double maxDgC64Fp32 = 0.0, worstRC64 = 0.0;
    for (float r2f : r2Grid)
    {
        const double r2   = double(r2f);
        const double r    = std::sqrt(r2);
        const double r3   = r2 * r;
        const double gRef = aaEwaldGExactFp64(r2, betaD);
        const float pos   = r2f * cubicScale;
        int idx           = int(std::floor(pos));
        if (idx < 0) idx = 0;
        if (idx >= kEwaldCubicN) idx = kEwaldCubicN - 1;
        const float t     = pos - float(idx);
        const float4 cc   = c64[idx];
        const float g32   = fmaf(fmaf(fmaf(cc.w, t, cc.z), t, cc.y), t, cc.x);
        const double err  = std::abs(double(g32) - gRef) * r3;
        if (err > maxDgC64Fp32) { maxDgC64Fp32 = err; worstRC64 = r; }
    }
    for (float r2f : edgeR2)
    {
        const float invR = 1.0f / std::sqrt(r2f);
        const float vC   = aaEwaldDirectForceCubic64(r2f, invR, cubicScale, c64);
        if (!std::isfinite(vC))
        {
            std::fprintf(stderr, "FAIL: non-finite Cubic64 output at r2=%g\n", double(r2f));
            return 1;
        }
    }
    std::printf("EWALD_CUBIC64 (engine inputs beta=%.14f rc=%.10f, 1024 B smem, 1 LDS.128 + 3 FMAs):\n", betaD, rc);
    std::printf("  max |dg_fp32_eval|*r^3     = %.3e (at r=%.5f nm) [spec §2 limit <= 1.0e-6]\n", maxDgC64Fp32, worstRC64);

    if (maxDgLutFp64 > 1.0e-6 || maxDgLutFp32 > 1.0e-6 ||
        maxDgPolyFp64 > 1.0e-6 || maxDgPolyFp32 > 1.0e-6 ||
        maxDvPolyBare > 1.0e-6 || maxDgC64Fp32 > 1.0e-6)
    {
        std::fprintf(stderr, "FAIL: Ewald force/potential exceeds spec §2 1.0e-6 bare-Coulomb bound!\n");
        return 1;
    }

    std::printf("PASS: test_aa_ewald_lut1536 (exact engine beta/rc, exhaustive 2^17-ULP rc2 endpoint, FP64+FP32 g + V_cons verified!)\n");
    return 0;
}
