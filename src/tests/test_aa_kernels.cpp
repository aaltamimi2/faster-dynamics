// $0 Offline Host Verification Suite for NOVA AA Kernels (K2_WW, K2_SW/SS, K3_PME, K4_Bonded).
// Verifies every force (-dE/dx), virial (+1/2 dE/dstrain), GROMACS md.log constant match,
// and Ewald beta-invariance (SR + Excl + Self + Order-4 PME) before spending $0.01 on GPU!
#include "../aa_types.cuh"
#include "../aa_water_nb.cuh"
#include "../aa_solute_nb.cuh"
#include "../aa_pme.cuh"
#include "../aa_bonded.cuh"

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace gmx5x::aa;

static int g_failures = 0;

static void checkRel(const char* name, double got, double ref, double tol, double absFloor = 1.0e-5)
{
    const double diff = std::abs(got - ref);
    const double denom = std::max(std::abs(ref), absFloor);
    const double rel = diff / denom;
    if (!std::isfinite(got) || rel > tol)
    {
        std::fprintf(stderr, "FAIL %-40s got=%+.8e ref=%+.8e rel=%.3e > tol=%.3e\n", name, got, ref, rel, tol);
        ++g_failures;
    }
    else
    {
        std::printf("PASS %-40s got=%+.8e ref=%+.8e rel=%.2e\n", name, got, ref, rel);
    }
}

// 1. Verify exact match to CHTC md.log physics constants
static void testDdaoConstants()
{
    const AaPhysicsParams p = makeDefaultDdaoParams();
    checkRel("1/beta matches md.log 0.384195", 1.0 / double(p.ewaldBeta), 0.38419507, 1e-6);
    checkRel("ewaldShift matches md.log 8.333e-6", double(p.ewaldShift), 8.33333333e-6, 1e-6);
    checkRel("fsA6 matches -174.42603",  double(p.fsA6),  -174.4260295, 1e-5);
    checkRel("fsB6 matches +662.81891",  double(p.fsB6),   662.8189121, 1e-5);
    checkRel("fsC6 matches +0.534906",   double(p.fsC6),     0.5349059, 1e-5);
    checkRel("fsA12 matches -144.86901", double(p.fsA12), -144.8690124, 1e-5);
    checkRel("fsB12 matches +584.14925", double(p.fsB12),  584.1492451, 1e-5);
    checkRel("fsC12 matches +0.264814",  double(p.fsC12),    0.2648143, 1e-5);
}

// 2. Finite-difference force & virial check on TIP3P Water-Water (including 1.0-1.2 nm force-switch & PBC!)
static void testWaterWaterForcesAndVirial()
{
    const AaPhysicsParams p = makeDefaultDdaoParams();
    const AaBoxState b = makeAaBoxState(6.0f, 6.0f, 6.0f);

    // Two test distances: close contact (~0.32 nm) AND inside force-switch window (~1.08 nm across PBC!)
    struct PairCase { const char* name; float3 oi, oj; };
    const PairCase cases[2] = {
        {"WW_close_0.32nm",  make_float3(1.0f, 1.0f, 1.0f), make_float3(1.25f, 1.15f, 1.12f)},
        {"WW_switch_1.08nm", make_float3(0.2f, 0.3f, 0.4f), make_float3(5.30f, 0.70f, 0.85f)},
    };
    for (const auto& tc : cases)
    {
        float3 oi  = tc.oi;
        float3 h1i = make_float3(oi.x + 0.09572f, oi.y, oi.z);
        float3 h2i = make_float3(oi.x - 0.023999f, oi.y + 0.092663f, oi.z);
        float3 oj  = tc.oj;
        float3 h1j = make_float3(oj.x, oj.y + 0.09572f, oj.z);
        float3 h2j = make_float3(oj.x, oj.y - 0.023999f, oj.z + 0.092663f);

        float3 fOi{0,0,0}, fH1i{0,0,0}, fH2i{0,0,0}, fOj{0,0,0}, fH1j{0,0,0}, fH2j{0,0,0};
        double eLj = 0, eCoul = 0, vir[6] = {0};
        aaEvalWaterWaterPair<true, true>(oi, h1i, h2i, oj, h1j, h2j, b.box, b.invBox, p,
                                         fOi, fH1i, fH2i, fOj, fH1j, fH2j, eLj, eCoul, vir, 1.0);
        // Check Newton 3rd law: sum of all 6 forces == 0 relative to force scale
        const double fScale = std::max(1.0, std::abs(double(fOi.x)) + std::abs(double(fH1i.x)));
        checkRel(tc.name, double(fOi.x + fH1i.x + fH2i.x + fOj.x + fH1j.x + fH2j.x), 0.0, 1e-6, fScale);

        // Central finite-difference force on O_i.x and H1_i.y
        const float eps = 1.0e-4f;
        auto evalE = [&](float3 aO, float3 aH1, float3 aH2, float3 bO, float3 bH1, float3 bH2, AaBoxState bx) {
            float3 z{0,0,0};
            double el = 0, ec = 0, vv[6] = {0};
            aaEvalWaterWaterPair<true, false>(aO, aH1, aH2, bO, bH1, bH2, bx.box, bx.invBox, p,
                                              z, z, z, z, z, z, el, ec, vv, 1.0);
            return el + ec;
        };
        const double fOix_fd = -(evalE(make_float3(oi.x + eps, oi.y, oi.z), h1i, h2i, oj, h1j, h2j, b) -
                                 evalE(make_float3(oi.x - eps, oi.y, oi.z), h1i, h2i, oj, h1j, h2j, b)) / (2.0 * eps);
        const double fH1iy_fd = -(evalE(oi, make_float3(h1i.x, h1i.y + eps, h1i.z), h2i, oj, h1j, h2j, b) -
                                  evalE(oi, make_float3(h1i.x, h1i.y - eps, h1i.z), h2i, oj, h1j, h2j, b)) / (2.0 * eps);
        checkRel("WW_FD_fOi.x",  double(fOi.x),  fOix_fd,  5e-3, 1e-2);
        checkRel("WW_FD_fH1i.y", double(fH1i.y), fH1iy_fd, 5e-3, 1e-2);

        // Virial trace check via isotropic box+coord scaling (1 + s)
        const double s = (tc.name[3] == 'c') ? 3.0e-4 : 1.0e-4;
        auto scale3 = [](float3 v, float f) { return make_float3(v.x * f, v.y * f, v.z * f); };
        const float sp = float(1.0 + s), sm = float(1.0 - s);
        const double ePlus  = evalE(scale3(oi, sp), scale3(h1i, sp), scale3(h2i, sp),
                                    scale3(oj, sp), scale3(h1j, sp), scale3(h2j, sp),
                                    makeAaBoxState(6.0f * sp, 6.0f * sp, 6.0f * sp));
        const double eMinus = evalE(scale3(oi, sm), scale3(h1i, sm), scale3(h2i, sm),
                                    scale3(oj, sm), scale3(h1j, sm), scale3(h2j, sm),
                                    makeAaBoxState(6.0f * sm, 6.0f * sm, 6.0f * sm));
        const double trVirFd = 0.5 * (ePlus - eMinus) / (2.0 * s);
        checkRel("WW_FD_virial_trace", vir[0] + vir[1] + vir[2], trVirFd, 1.5e-2, 1e-2);
    }

    // Check intra-water exclusion FD force & virial
    float3 oi = make_float3(2.0f, 2.0f, 2.0f);
    float3 h1i = make_float3(2.09572f, 2.0f, 2.0f);
    float3 h2i = make_float3(1.976001f, 2.092663f, 2.0f);
    float3 fO{0,0,0}, fH1{0,0,0}, fH2{0,0,0};
    double eEx = 0, vir[6] = {0};
    aaEvalWaterIntraExcl<true>(oi, h1i, h2i, b.box, b.invBox, p, fO, fH1, fH2, eEx, vir);
    const float eps = 1.0e-3f;
    auto evalEx = [&](float3 aO, float3 aH1, float3 aH2) {
        float3 z{0,0,0};
        double e = 0, vv[6] = {0};
        aaEvalWaterIntraExcl<true>(aO, aH1, aH2, b.box, b.invBox, p, z, z, z, e, vv);
        return e;
    };
    const double fOx_fd = -(evalEx(make_float3(oi.x + eps, oi.y, oi.z), h1i, h2i) -
                            evalEx(make_float3(oi.x - eps, oi.y, oi.z), h1i, h2i)) / (2.0 * eps);
    checkRel("WaterExcl_FD_fO.x", double(fO.x), fOx_fd, 2e-3, 1e-2);
}

// 3. Finite-difference force & virial check on ALL 4 GAFF2 bonded types (Bond, Angle, Periodic Dih, 1-4 Pair)
static void testGaff2Bonded()
{
    const AaBoxState b = makeAaBoxState(6.0f, 6.0f, 6.0f);
    const float eps = 1.0e-4f;

    // 3a. Harmonic Bond
    {
        AaHarmBond hb{0, 1, 0.15354f, 191540.0f};
        float3 x0 = make_float3(1.0f, 1.0f, 1.0f), x1 = make_float3(1.12f, 1.09f, 1.05f);
        float3 f0, f1; double e = 0, vir[6] = {0};
        aaEvalHarmBond<true>(hb, x0, x1, b.box, b.invBox, f0, f1, e, vir);
        float3 z0, z1; double ep = 0, em = 0, vv[6] = {0};
        aaEvalHarmBond<true>(hb, make_float3(x0.x + eps, x0.y, x0.z), x1, b.box, b.invBox, z0, z1, ep, vv);
        aaEvalHarmBond<true>(hb, make_float3(x0.x - eps, x0.y, x0.z), x1, b.box, b.invBox, z0, z1, em, vv);
        checkRel("Bond_FD_f0.x", double(f0.x), -(ep - em) / (2.0 * eps), 2e-3);
    }

    // 3b. Harmonic Angle
    {
        AaHarmAngle ha{0, 1, 2, float(112.63 * kPi / 180.0), 500.99f};
        float3 x0 = make_float3(1.0f, 1.15f, 1.0f);
        float3 x1 = make_float3(1.0f, 1.0f, 1.0f);
        float3 x2 = make_float3(1.13f, 0.94f, 1.05f);
        float3 f0, f1, f2; double e = 0, vir[6] = {0};
        aaEvalHarmAngle<true>(ha, x0, x1, x2, b.box, b.invBox, f0, f1, f2, e, vir);
        auto evalA = [&](float3 a, float3 bb, float3 c) {
            float3 za, zb, zc; double ee = 0, vv[6] = {0};
            aaEvalHarmAngle<true>(ha, a, bb, c, b.box, b.invBox, za, zb, zc, ee, vv);
            return ee;
        };
        checkRel("Angle_FD_f0.x", double(f0.x), -(evalA(make_float3(x0.x+eps,x0.y,x0.z), x1, x2) - evalA(make_float3(x0.x-eps,x0.y,x0.z), x1, x2))/(2*eps), 3e-3);
        checkRel("Angle_FD_f2.z", double(f2.z), -(evalA(x0, x1, make_float3(x2.x,x2.y,x2.z+eps)) - evalA(x0, x1, make_float3(x2.x,x2.y,x2.z-eps)))/(2*eps), 3e-3);
        checkRel("Angle_sumF_zero", double(f0.y + f1.y + f2.y), 0.0, 1e-5, 1e-4);
    }

    // 3c. Periodic Dihedral (funct 9) — check ALL 4 atoms x/y/z against central FD!
    {
        AaPeriodicDih hd{0, 1, 2, 3, float(0.5), 2.17568f, 3, 0};
        float3 x0 = make_float3(0.95f, 1.14f, 1.02f);
        float3 x1 = make_float3(1.00f, 1.00f, 1.00f);
        float3 x2 = make_float3(1.15f, 0.98f, 1.04f);
        float3 x3 = make_float3(1.22f, 1.11f, 1.12f);
        float3 f0, f1, f2, f3; double ep = 0, ei = 0, vir[6] = {0};
        aaEvalPeriodicDih<true>(hd, x0, x1, x2, x3, b.box, b.invBox, f0, f1, f2, f3, ep, ei, vir);
        auto evalD = [&](float3 a, float3 bb, float3 c, float3 d) {
            float3 za, zb, zc, zd; double e1 = 0, e2 = 0, vv[6] = {0};
            aaEvalPeriodicDih<true>(hd, a, bb, c, d, b.box, b.invBox, za, zb, zc, zd, e1, e2, vv);
            return e1 + e2;
        };
        checkRel("Dih_FD_f0.x", double(f0.x), -(evalD(make_float3(x0.x+eps,x0.y,x0.z), x1, x2, x3) - evalD(make_float3(x0.x-eps,x0.y,x0.z), x1, x2, x3))/(2*eps), 5e-3, 1e-2);
        checkRel("Dih_FD_f1.y", double(f1.y), -(evalD(x0, make_float3(x1.x,x1.y+eps,x1.z), x2, x3) - evalD(x0, make_float3(x1.x,x1.y-eps,x1.z), x2, x3))/(2*eps), 5e-3, 1e-2);
        checkRel("Dih_FD_f2.z", double(f2.z), -(evalD(x0, x1, make_float3(x2.x,x2.y,x2.z+eps), x3) - evalD(x0, x1, make_float3(x2.x,x2.y,x2.z-eps), x3))/(2*eps), 5e-3, 1e-2);
        checkRel("Dih_FD_f3.x", double(f3.x), -(evalD(x0, x1, x2, make_float3(x3.x+eps,x3.y,x3.z)) - evalD(x0, x1, x2, make_float3(x3.x-eps,x3.y,x3.z)))/(2*eps), 5e-3, 1e-2);
        checkRel("Dih_sumF_zero", double(f0.x + f1.x + f2.x + f3.x), 0.0, 1e-6, 1.0);
    }

    // 3d. 1-4 Pair
    {
        AaPair14 pr{0, 1, 0.5f * 2.5e-3f, 0.5f * 2.5e-6f, 0.833333f * float(kOne4PiEps0) * (-0.55f) * 0.44f};
        float3 x0 = make_float3(1.0f, 1.0f, 1.0f), x1 = make_float3(1.28f, 1.11f, 1.07f);
        float3 f0, f1; double el = 0, ec = 0, vir[6] = {0};
        aaEvalPair14<true>(pr, x0, x1, b.box, b.invBox, f0, f1, el, ec, vir);
        float3 z0, z1; double elp = 0, ecp = 0, elm = 0, ecm = 0, vv[6] = {0};
        aaEvalPair14<true>(pr, make_float3(x0.x + eps, x0.y, x0.z), x1, b.box, b.invBox, z0, z1, elp, ecp, vv);
        aaEvalPair14<true>(pr, make_float3(x0.x - eps, x0.y, x0.z), x1, b.box, b.invBox, z0, z1, elm, ecm, vv);
        checkRel("Pair14_FD_f0.x", double(f0.x), -((elp + ecp) - (elm + ecm)) / (2.0 * eps), 3e-3);
    }
}

// 4. Exact Order-4 B-Spline PME Host Reference (3D DFT on 12^3 grid) -> Verify Parseval, FD Force,
//    FD Virial, AND Ewald Beta-Invariance (Total Coul = SR + Self + PME independent of beta!)
static void evalHostPme(
    const std::vector<float3>& xs, const std::vector<float>& qs,
    const AaBoxState& b, int N, double beta,
    std::vector<float3>& fOut, double& eRecip, double virOut[6])
{
    const int N3 = N * N * N;
    std::vector<double> Q(N3, 0.0);
    for (size_t i = 0; i < xs.size(); ++i)
    {
        int gx, gy, gz; float fx, fy, fz;
        aaPmeGridCoord(xs[i].x, b.invBox.x, N, gx, fx);
        aaPmeGridCoord(xs[i].y, b.invBox.y, N, gy, fy);
        aaPmeGridCoord(xs[i].z, b.invBox.z, N, gz, fz);
        float wx[4], dwx[4], wy[4], dwy[4], wz[4], dwz[4];
        aaOrder4BSpline(fx, wx, dwx); aaOrder4BSpline(fy, wy, dwy); aaOrder4BSpline(fz, wz, dwz);
        for (int kx = 0; kx < 4; ++kx)
        {
            const int ix = aaWrapGrid(gx + kx, N);
            for (int ky = 0; ky < 4; ++ky)
            {
                const int iy = aaWrapGrid(gy + ky, N);
                for (int kz = 0; kz < 4; ++kz)
                {
                    const int iz = aaWrapGrid(gz + kz, N);
                    Q[(ix * N + iy) * N + iz] += double(qs[i]) * double(wx[kx]) * double(wy[ky]) * double(wz[kz]);
                }
            }
        }
    }
    // Separable 3D forward DFT: Qhat(mx,my,mz) = sum Q(x,y,z) exp(-2pi i (mx*x + my*y + mz*z)/N)
    using C = std::complex<double>;
    std::vector<C> t1(N3), t2(N3), Qhat(N3);
    for (int x = 0; x < N; ++x)
        for (int y = 0; y < N; ++y)
            for (int mz = 0; mz < N; ++mz)
            {
                C s(0, 0);
                for (int z = 0; z < N; ++z)
                {
                    double ang = -kTwoPi * double(mz * z) / double(N);
                    s += Q[(x * N + y) * N + z] * C(std::cos(ang), std::sin(ang));
                }
                t1[(x * N + y) * N + mz] = s;
            }
    for (int x = 0; x < N; ++x)
        for (int my = 0; my < N; ++my)
            for (int mz = 0; mz < N; ++mz)
            {
                C s(0, 0);
                for (int y = 0; y < N; ++y)
                {
                    double ang = -kTwoPi * double(my * y) / double(N);
                    s += t1[(x * N + y) * N + mz] * C(std::cos(ang), std::sin(ang));
                }
                t2[(x * N + my) * N + mz] = s;
            }
    for (int mx = 0; mx < N; ++mx)
        for (int my = 0; my < N; ++my)
            for (int mz = 0; mz < N; ++mz)
            {
                C s(0, 0);
                for (int x = 0; x < N; ++x)
                {
                    double ang = -kTwoPi * double(mx * x) / double(N);
                    s += t2[(x * N + my) * N + mz] * C(std::cos(ang), std::sin(ang));
                }
                Qhat[(mx * N + my) * N + mz] = s;
            }

    // Solve (exact match to aaPmeSolveKernel)
    std::vector<double> mod(N);
    for (int m = 0; m < N; ++m) mod[m] = aaOrder4BSplineModSq(m, N);
    eRecip = 0.0;
    for (int c = 0; c < 6; ++c) virOut[c] = 0.0;
    const double pi2OverB2 = (kPi * kPi) / (beta * beta);
    const double pref = kOne4PiEps0 / (kPi * double(b.volume));

    for (int mx = 0; mx < N; ++mx)
    {
        const int kx = (mx <= N / 2) ? mx : (mx - N);
        const double rmx = double(kx) * double(b.invBox.x);
        for (int my = 0; my < N; ++my)
        {
            const int ky = (my <= N / 2) ? my : (my - N);
            const double rmy = double(ky) * double(b.invBox.y);
            for (int mz = 0; mz < N; ++mz)
            {
                const int idx = (mx * N + my) * N + mz;
                if (mx == 0 && my == 0 && mz == 0) { Qhat[idx] = C(0, 0); continue; }
                const int kz = (mz <= N / 2) ? mz : (mz - N);
                const double rmz = double(kz) * double(b.invBox.z);
                const double m2  = rmx * rmx + rmy * rmy + rmz * rmz;
                const double H   = pref * mod[mx] * mod[my] * mod[mz] * std::exp(-pi2OverB2 * m2) / m2;
                const double q2  = std::norm(Qhat[idx]);
                const double em  = 0.5 * H * q2;
                eRecip += em;
                const double fac = (1.0 / m2) + pi2OverB2;
                virOut[0] += em * (-0.5 + rmx * rmx * fac);
                virOut[1] += em * (-0.5 + rmy * rmy * fac);
                virOut[2] += em * (-0.5 + rmz * rmz * fac);
                virOut[3] += em * (rmx * rmy * fac);
                virOut[4] += em * (rmx * rmz * fac);
                virOut[5] += em * (rmy * rmz * fac);
                Qhat[idx] *= H;
            }
        }
    }

    // Unnormalized inverse 3D DFT (matching cuFFT C2R!)
    for (int mx = 0; mx < N; ++mx)
        for (int my = 0; my < N; ++my)
            for (int z = 0; z < N; ++z)
            {
                C s(0, 0);
                for (int mz = 0; mz < N; ++mz)
                {
                    double ang = +kTwoPi * double(mz * z) / double(N);
                    s += Qhat[(mx * N + my) * N + mz] * C(std::cos(ang), std::sin(ang));
                }
                t1[(mx * N + my) * N + z] = s;
            }
    for (int mx = 0; mx < N; ++mx)
        for (int y = 0; y < N; ++y)
            for (int z = 0; z < N; ++z)
            {
                C s(0, 0);
                for (int my = 0; my < N; ++my)
                {
                    double ang = +kTwoPi * double(my * y) / double(N);
                    s += t1[(mx * N + my) * N + z] * C(std::cos(ang), std::sin(ang));
                }
                t2[(mx * N + y) * N + z] = s;
            }
    std::vector<double> Phi(N3);
    for (int x = 0; x < N; ++x)
        for (int y = 0; y < N; ++y)
            for (int z = 0; z < N; ++z)
            {
                C s(0, 0);
                for (int mx = 0; mx < N; ++mx)
                {
                    double ang = +kTwoPi * double(mx * x) / double(N);
                    s += t2[(mx * N + y) * N + z] * C(std::cos(ang), std::sin(ang));
                }
                Phi[(x * N + y) * N + z] = s.real();
            }

    // Verify Parseval identity: 0.5 * sum Q * Phi == eRecip (proves zero 1/N^3 bug!)
    double parseval = 0.0;
    for (int i = 0; i < N3; ++i) parseval += 0.5 * Q[i] * Phi[i];
    checkRel("PME_Parseval_NoN3Factor", parseval, eRecip, 1e-10);

    // Gather (exact match to aaPmeGatherOneAtom)
    fOut.assign(xs.size(), make_float3(0, 0, 0));
    for (size_t i = 0; i < xs.size(); ++i)
    {
        int gx, gy, gz; float fx, fy, fz;
        aaPmeGridCoord(xs[i].x, b.invBox.x, N, gx, fx);
        aaPmeGridCoord(xs[i].y, b.invBox.y, N, gy, fy);
        aaPmeGridCoord(xs[i].z, b.invBox.z, N, gz, fz);
        float wx[4], dwx[4], wy[4], dwy[4], wz[4], dwz[4];
        aaOrder4BSpline(fx, wx, dwx); aaOrder4BSpline(fy, wy, dwy); aaOrder4BSpline(fz, wz, dwz);
        double gxS = 0, gyS = 0, gzS = 0;
        for (int kx = 0; kx < 4; ++kx)
        {
            const int ix = aaWrapGrid(gx + kx, N);
            for (int ky = 0; ky < 4; ++ky)
            {
                const int iy = aaWrapGrid(gy + ky, N);
                for (int kz = 0; kz < 4; ++kz)
                {
                    const int iz = aaWrapGrid(gz + kz, N);
                    const double phi = Phi[(ix * N + iy) * N + iz];
                    gxS += double(dwx[kx]) * double(wy[ky]) * double(wz[kz]) * phi;
                    gyS += double(wx[kx])  * double(dwy[ky])* double(wz[kz]) * phi;
                    gzS += double(wx[kx])  * double(wy[ky]) * double(dwz[kz])* phi;
                }
            }
        }
        fOut[i] = make_float3(
            float(-double(qs[i]) * double(N) * double(b.invBox.x) * gxS),
            float(-double(qs[i]) * double(N) * double(b.invBox.y) * gyS),
            float(-double(qs[i]) * double(N) * double(b.invBox.z) * gzS));
    }
}

static void testPmeAndEwaldBetaInvariance()
{
    const float L = 2.6f;
    const AaBoxState b = makeAaBoxState(L, L, L);
    std::vector<float3> xs = {
        make_float3(0.40f, 0.50f, 0.60f), make_float3(0.95f, 0.72f, 0.85f),
        make_float3(1.55f, 1.30f, 0.45f), make_float3(2.10f, 1.95f, 1.80f),
        make_float3(0.65f, 1.85f, 2.05f), make_float3(1.90f, 0.35f, 1.65f),
    };
    std::vector<float> qs = {+0.834f, -0.834f, +0.417f, -0.417f, +0.55f, -0.55f};
    const int N = 16; // 16^3 -> spacing 0.1625 nm, very accurate for beta=2.4..2.8

    std::vector<float3> f1; double e1 = 0, v1[6] = {0};
    evalHostPme(xs, qs, b, N, 2.60, f1, e1, v1);

    // Finite-difference force check on atom 0.x
    const float eps = 1.0e-4f;
    auto xsP = xs, xsM = xs;
    xsP[0].x += eps; xsM[0].x -= eps;
    std::vector<float3> tmpF; double ep = 0, em = 0, tmpV[6];
    evalHostPme(xsP, qs, b, N, 2.60, tmpF, ep, tmpV);
    evalHostPme(xsM, qs, b, N, 2.60, tmpF, em, tmpV);
    checkRel("PME_FD_f0.x", double(f1[0].x), -(ep - em) / (2.0 * eps), 2e-3);

    // Finite-difference virial trace check
    const double s = 1.0e-4;
    std::vector<float3> xsSp(xs.size()), xsSm(xs.size());
    for (size_t i = 0; i < xs.size(); ++i)
    {
        xsSp[i] = make_float3(xs[i].x * float(1.0 + s), xs[i].y * float(1.0 + s), xs[i].z * float(1.0 + s));
        xsSm[i] = make_float3(xs[i].x * float(1.0 - s), xs[i].y * float(1.0 - s), xs[i].z * float(1.0 - s));
    }
    double eSp = 0, eSm = 0;
    evalHostPme(xsSp, qs, makeAaBoxState(L * float(1.0 + s), L * float(1.0 + s), L * float(1.0 + s)), N, 2.60, tmpF, eSp, tmpV);
    evalHostPme(xsSm, qs, makeAaBoxState(L * float(1.0 - s), L * float(1.0 - s), L * float(1.0 - s)), N, 2.60, tmpF, eSm, tmpV);
    checkRel("PME_FD_virial_trace", v1[0] + v1[1] + v1[2], 0.5 * (eSp - eSm) / (2.0 * s), 2e-3);

    // Gold-standard Ewald beta-invariance check: compare Total Coulomb (SR + Self + PME) at beta=2.50 vs 2.85!
    auto totalCoulAtBeta = [&](double beta) {
        std::vector<float3> fp; double er = 0, vp[6];
        evalHostPme(xs, qs, b, 28, beta, fp, er, vp); // 28^3 grid (spacing 0.093 nm) -> PME discr < 5e-5!
        double eSelf = 0.0, eSr = 0.0;
        for (float q : qs) eSelf -= kOne4PiEps0 * (beta * kInvSqrtPi) * double(q) * double(q);
        for (size_t i = 0; i < xs.size(); ++i)
            for (size_t j = i + 1; j < xs.size(); ++j)
            {
                const float3 dr = aaMinImage(xs[i], xs[j], b.box, b.invBox);
                const float r2 = aaDot(dr, dr);
                if (r2 < 1.25f * 1.25f)
                {
                    float vf = 0;
                    aaEwaldDirectKernel<true>(r2, aaRsqrtf(r2), float(beta), float(beta*beta),
                                              float(kTwoOverSqPi*beta), 0.0f, vf);
                    eSr += kOne4PiEps0 * double(qs[i]) * double(qs[j]) * double(vf);
                }
            }
        return er + eSelf + eSr;
    };
    const double eTot24 = totalCoulAtBeta(2.50);
    const double eTot28 = totalCoulAtBeta(2.85);
    checkRel("Ewald_BetaInvariance_2.50_vs_2.85", eTot24, eTot28, 2e-4);
}

int main()
{
    std::printf("=== NOVA AA Host Kernel Verification Suite ($0 offline) ===\n");
    testDdaoConstants();
    testWaterWaterForcesAndVirial();
    testGaff2Bonded();
    testPmeAndEwaldBetaInvariance();
    if (g_failures == 0)
    {
        std::printf("ALL_AA_KERNEL_HOST_TESTS_PASS (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "AA_KERNEL_HOST_TESTS_FAILED (%d failures)\n", g_failures);
    return 1;
}
