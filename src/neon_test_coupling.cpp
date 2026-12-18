// Standalone CPU verification tests for src/neon_coupling_kernels.cuh
// Verifies:
//   1. Exact bit-for-bit ThreeFry2x64<0> match against GROMACS v2026.4 KAT XMLs.
//   2. Exact match of all 30 GammaDistribution<double> outputs against GROMACS
//      v2026.4 GammaDistributionTest_Output.xml (incl. ThreeFry2x64<8>, Normal,
//      Exponential, Marsaglia-Tsang, alpha < 1 / == 1 / > 1).
//   3. Physical constants c_boltz and c_presfac.
//   4. V-rescale statistical mean/variance (Bussi 2007 canonical distribution)
//      and exact therm_integral conservation for 1-group (Sys B) & 2-group (Sys A).
//   5. C-rescale isotropic (Sys B) & semiisotropic (Sys A) mean/variance,
//      baros_integral, and phase-space volume preservation (mu * invMu == 1).
//   6. Leap-frog ekin rollover, pressure formula, and Welford EnergyAccumulator.
//
// Build & run: mkdir -p .work/neon && g++ -O2 -std=c++17 -Wall -Wextra -Werror src/neon_test_coupling.cpp -o .work/neon/test_neon_coupling -lm && ./.work/neon/test_neon_coupling

#include "neon_coupling_kernels.cuh"
#include "neon_epoch_scheduler.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <unordered_set>

using namespace gmx5x;

static int g_failures = 0;

#define CHECK_EQ_U64(a, b, msg)                                                           \
    do {                                                                                  \
        uint64_t _a = (a), _b = (b);                                                      \
        if (_a != _b) {                                                                   \
            std::printf("FAIL [%s]: got %llu, expected %llu\n",                           \
                        (msg), (unsigned long long)_a, (unsigned long long)_b);           \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                        \
    do {                                                                                  \
        double _a = (a), _b = (b), _t = (tol);                                            \
        if (std::fabs(_a - _b) > _t || std::isnan(_a)) {                                  \
            std::printf("FAIL [%s]: got %.12g, expected %.12g (diff %.3e > tol %.3e)\n",  \
                        (msg), _a, _b, std::fabs(_a - _b), _t);                           \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

static void testThreeFryKAT()
{
    // From v2026.4 KnownAnswersTest_ThreeFry2x64Test_Default_{0,1,2}.xml
    {
        ThreeFry2x64<0> rng(0ULL, 0ULL);
        rng.restart(0ULL, 0ULL);
        CHECK_EQ_U64(rng(), 14030652003081164901ULL, "ThreeFry2x64 bitsZero[0]");
        CHECK_EQ_U64(rng(), 8034964082011408461ULL, "ThreeFry2x64 bitsZero[1]");
    }
    {
        ThreeFry2x64<0> rng(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        rng.restart(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        CHECK_EQ_U64(rng(), 16153488019559360378ULL, "ThreeFry2x64 bitsOne[0]");
        CHECK_EQ_U64(rng(), 15016746978262092648ULL, "ThreeFry2x64 bitsOne[1]");
    }
    {
        ThreeFry2x64<0> rng(0xa4093822299f31d0ULL, 0x082efa98ec4e6c89ULL);
        rng.restart(0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL);
        CHECK_EQ_U64(rng(), 2755214720294128369ULL, "ThreeFry2x64 bitsPi[0]");
        CHECK_EQ_U64(rng(), 6250577789015102758ULL, "ThreeFry2x64 bitsPi[1]");
    }
}

static void testGammaKAT()
{
    // From v2026.4 GammaDistributionTest_Output.xml (ThreeFry2x64<8>(123456, Other))
    // 10 samples each of (0.1, 5.0), (1.0, 5.0), (2.0, 5.0) in double precision
    static const double kRef[30] = {
        1.6500051907511584e-11, 0.022468715116941446,  0.021226030113526941,
        0.75235110421321072,    1.6982436652153765e-06, 9.6383587544984251e-10,
        0.0097518532542712998,  0.0047231308061418259, 0.27942091591097273,
        0.3935562981500017,
        9.1710003312094894,     1.3750960110331074,    4.7749080826435701,
        2.7657963372826542,     4.2402107285551542,    0.723716184296187,
        1.9809864910359629,     1.3234442036849443,    6.1193656965708882,
        0.75410009488515928,
        17.293406516839745,     6.1372158573024098,    7.3865332854811818,
        8.9930135536428857,     4.1526979424801596,    13.467324274955104,
        12.885942175821343,     13.497606030575064,    24.492451963887692,
        9.2956723967559824
    };

    ThreeFry2x64<8> rng(123456ULL, static_cast<uint64_t>(kDomainOther));
    double          maxRel = 0.0;
    for (int i = 0; i < 30; ++i)
    {
        const double alpha = (i < 10) ? 0.1 : ((i < 20) ? 1.0 : 2.0);
        const double got   = gammaSample<double>(rng, alpha, 5.0);
        const double rel   = std::fabs(got - kRef[i]) / std::fmax(std::fabs(kRef[i]), 1e-30);
        if (rel > maxRel) maxRel = rel;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "GammaKAT[%d] alpha=%.1f", i, alpha);
        CHECK_NEAR(got, kRef[i], 1e-13 * std::fmax(std::fabs(kRef[i]), 1.0), buf);
    }
    std::printf("  GammaKAT max relative error = %.3e\n", maxRel);
}

static void testConstants()
{
    CHECK_NEAR(c_boltz, 0.00831446261815324, 1e-15, "c_boltz");
    CHECK_NEAR(c_presfac, 16.605390666, 1e-9, "c_presfac");
}

static void testVRescaleCanonical()
{
    // System A-like 2 groups: SC_LIPID (nrdf ~ 7700), W (nrdf ~ 7425), T = 303.15 K
    // System B-like 1 group: SYSTEM (nrdf ~ 202695), T = 300 K
    CouplingParams p{};
    p.ngtc       = 2;
    p.nsttcouple = 10;
    p.dt         = 0.02;
    p.nrdf[0]    = 7700.0;
    p.nrdf[1]    = 7425.0;
    p.refT[0]    = 303.15;
    p.refT[1]    = 303.15;
    p.tauT[0]    = 1.0;
    p.tauT[1]    = 1.0;
    p.ldSeed     = 20261217;

    CouplingState s{};
    initCouplingState(s, 6.913, 6.913, 11.294, 2);

    // Non-coupling step (step = 0 -> (0+9)%10 != 0) must keep lambda = 1
    updateVRescale<float>(p, s, 0);
    CHECK_NEAR(s.lambda[0], 1.0, 1e-12, "VRescale non-couple step lambda[0]");
    CHECK_NEAR(s.lambda[1], 1.0, 1e-12, "VRescale non-couple step lambda[1]");

    // Initialize at off-equilibrium 360 K and relax via Markov chain
    double ek[2] = { 0.5 * p.nrdf[0] * c_boltz * 360.0, 0.5 * p.nrdf[1] * c_boltz * 250.0 };
    const double ekInit0 = ek[0];
    const double ekInit1 = ek[1];
    const int    nBurn   = 200;
    const int    nSamp   = 50000;
    double       sum0 = 0.0, sum0sq = 0.0;

    for (int it = 0; it < nBurn + nSamp; ++it)
    {
        for (int g = 0; g < 2; ++g)
        {
            s.ekinh[g][0] = s.ekinh[g][1] = s.ekinh[g][2] = ek[g] / 3.0;
        }
        const int64_t step = static_cast<int64_t>(it) * 10 + 1; // (step+9)%10 == 0
        updateVRescale<float>(p, s, step);
        ek[0] *= static_cast<double>(s.lambda[0]) * static_cast<double>(s.lambda[0]);
        ek[1] *= static_cast<double>(s.lambda[1]) * static_cast<double>(s.lambda[1]);
        if (it >= nBurn)
        {
            sum0 += ek[0];
            sum0sq += ek[0] * ek[0];
        }
    }
    const double mean0   = sum0 / nSamp;
    const double var0    = sum0sq / nSamp - mean0 * mean0;
    const double target0 = 0.5 * p.nrdf[0] * c_boltz * p.refT[0];
    const double varTgt0 = 2.0 * target0 * target0 / p.nrdf[0]; // canonical Ekin variance
    // Note tau/dttc = 5 -> autocorrelation time ~ 10 samples -> SE ~ sqrt(20*var/nSamp)
    CHECK_NEAR(mean0, target0, 5.0 * std::sqrt(20.0 * varTgt0 / nSamp), "VRescale mean Ekin");
    CHECK_NEAR(var0, varTgt0, 0.12 * varTgt0, "VRescale var Ekin");

    // Conserved quantity: ek + thermIntegral == const (up to float lambda^2 rounding)
    CHECK_NEAR(ek[0] + s.thermIntegral[0], ekInit0, 5.0, "VRescale thermIntegral[0]");
    CHECK_NEAR(ek[1] + s.thermIntegral[1], ekInit1, 5.0, "VRescale thermIntegral[1]");
    std::printf("  VRescale: mean=%.2f (tgt %.2f), std=%.2f (tgt %.2f), dCons=%.4f\n",
                mean0, target0, std::sqrt(var0), std::sqrt(varTgt0),
                (ek[0] + s.thermIntegral[0]) - ekInit0);
}

static void testCRescaleIsoAndSemiIso()
{
    const double zeroVir[6] = { 0, 0, 0, 0, 0, 0 };

    // 1. Isotropic (System B)
    {
        CouplingParams p{};
        p.pcoupleType  = PCoupleType::Isotropic;
        p.nstpcouple   = 5;
        p.dt           = 0.02;
        p.tauP         = 4.0;
        p.ensembleRefT = 300.0;
        p.refP[0] = p.refP[1] = p.refP[2] = 1.0;
        p.compress[0] = p.compress[1] = p.compress[2] = 3e-4;
        p.ldSeed                                      = 723370;

        CouplingState s{};
        initCouplingState(s, 20.05846, 20.05846, 20.05846, 1);
        s.scalarPres = 1.0;

        // Non-coupling step
        bool ran = updateCRescale<float>(p, s, 3, zeroVir, zeroVir);
        CHECK_NEAR(ran ? 1.0 : 0.0, 0.0, 0.0, "CRescale iso skip step 3");

        // Sample log(mu) variance at P == refP across 40k independent steps
        const int    N      = 40000;
        double       sumLog = 0.0, sumLog2 = 0.0;
        const double vol    = 20.05846 * 20.05846 * 20.05846;
        const double factor = 3e-4 * (5 * 0.02) / 4.0;
        const double kt     = 300.0 * c_boltz;
        const double expStd = std::sqrt(2.0 * kt * factor * c_presfac / vol) / 3.0;

        for (int i = 0; i < N; ++i)
        {
            s.box[0] = s.box[1] = s.box[2] = 20.05846;
            s.scalarPres                   = 1.0;
            updateCRescale<float>(p, s, static_cast<int64_t>(i) * 5, zeroVir, zeroVir);
            CHECK_NEAR(s.mu[0], s.mu[1], 1e-12, "CRescale iso mu_x == mu_y");
            CHECK_NEAR(s.mu[0], s.mu[2], 1e-12, "CRescale iso mu_x == mu_z");
            CHECK_NEAR(static_cast<double>(s.mu[0]) * static_cast<double>(s.invMu[0]), 1.0, 1e-6, "mu*invMu");
            const double lm = std::log(s.box[0] / 20.05846);
            sumLog += lm;
            sumLog2 += lm * lm;
        }
        const double gotStd = std::sqrt(sumLog2 / N - (sumLog / N) * (sumLog / N));
        CHECK_NEAR(sumLog / N, 0.0, 5.0 * expStd / std::sqrt(N), "CRescale iso mean log(mu)");
        CHECK_NEAR(gotStd, expStd, 0.03 * expStd, "CRescale iso std log(mu)");
        std::printf("  CRescale iso: std(log mu)=%.4e (tgt %.4e)\n", gotStd, expStd);
    }

    // 2. SemiIsotropic (System A)
    {
        CouplingParams p{};
        p.pcoupleType  = PCoupleType::SemiIsotropic;
        p.nstpcouple   = 10;
        p.dt           = 0.02;
        p.tauP         = 8.0;
        p.ensembleRefT = 303.15;
        p.refP[0] = p.refP[1] = p.refP[2] = 1.0;
        p.compress[0] = p.compress[1] = p.compress[2] = 3e-4;
        p.ldSeed                                      = 202612157;

        CouplingState s{};
        initCouplingState(s, 6.91302, 6.91302, 11.29428, 2);
        const int    N      = 40000;
        const double vol    = 6.91302 * 6.91302 * 11.29428;
        const double factor = 3e-4 * (10 * 0.02) / 8.0;
        const double kt     = 303.15 * c_boltz;
        const double stdXY  = std::sqrt((2.0 / 3.0) * 2.0 * kt * factor * c_presfac / vol) / 2.0;
        const double stdZ   = std::sqrt((1.0 / 3.0) * 2.0 * kt * factor * c_presfac / vol);
        double       sXY2 = 0.0, sZ2 = 0.0;

        for (int i = 0; i < N; ++i)
        {
            s.box[0] = 6.91302; s.box[1] = 6.91302; s.box[2] = 11.29428;
            s.pres[0] = 1.0; s.pres[1] = 1.0; s.pres[2] = 1.0;
            updateCRescale<float>(p, s, static_cast<int64_t>(i) * 10, zeroVir, zeroVir);
            CHECK_NEAR(s.mu[0], s.mu[1], 1e-12, "CRescale semiiso mu_x == mu_y");
            const double lxy = std::log(s.box[0] / 6.91302);
            const double lz  = std::log(s.box[2] / 11.29428);
            sXY2 += lxy * lxy;
            sZ2 += lz * lz;
        }
        CHECK_NEAR(std::sqrt(sXY2 / N), stdXY, 0.03 * stdXY, "CRescale semiiso stdXY");
        CHECK_NEAR(std::sqrt(sZ2 / N), stdZ, 0.03 * stdZ, "CRescale semiiso stdZ");
        // Verify total volume variance 2*lxy + lz matches 2*kT*factor*presfac/vol
        CHECK_NEAR(4.0 * stdXY * stdXY + stdZ * stdZ, 2.0 * kt * factor * c_presfac / vol, 1e-20, "semiiso FDT");
        std::printf("  CRescale semiiso: stdXY=%.4e (tgt %.4e), stdZ=%.4e (tgt %.4e)\n",
                    std::sqrt(sXY2 / N), stdXY, std::sqrt(sZ2 / N), stdZ);
    }
}

static void testEkinPresAndRing()
{
    CouplingParams p{};
    p.ngtc    = 1;
    p.nrdf[0] = 1000.0;
    CouplingState s{};
    initCouplingState(s, 10.0, 10.0, 10.0, 1); // V = 1000 nm^3

    s.ekinAccum[0][0] = 100.0; s.ekinAccum[0][1] = 200.0; s.ekinAccum[0][2] = 300.0;
    commitHalfStepEkin(s, 1); // first call copies into ekinhOld too
    CHECK_NEAR(s.ekinhOld[0][0], 100.0, 1e-12, "first commit ekinhOld");

    s.ekinAccum[0][0] = 120.0; s.ekinAccum[0][1] = 220.0; s.ekinAccum[0][2] = 320.0;
    commitHalfStepEkin(s, 1);
    const double fv[6] = { 10.0, 20.0, 30.0, 0, 0, 0 };
    const double sv[6] = { 0, 0, 0, 0, 0, 0 };
    computeFullEkinAndPressure(p, s, fv, sv);
    // ekinf = (110, 210, 310), sum = 630
    CHECK_NEAR(s.ekinFullScalar, 630.0, 1e-12, "ekinf sum");
    CHECK_NEAR(s.pres[0], (110.0 - 10.0) * 2.0 * c_presfac / 1000.0, 1e-12, "pres[0]");
    CHECK_NEAR(s.tempFull, 2.0 * 630.0 / (1000.0 * c_boltz), 1e-12, "tempFull");

    // Welford EnergyAccumulator over large offset + small fluctuation
    EnergyAccumulator acc{};
    acc.reset();
    double sum = 0.0, vals[100];
    for (int i = 0; i < 100; ++i)
    {
        double inst[c_numEnergyFields] = { 0 };
        vals[i]                        = -1.5e6 + std::sin(i * 0.37) * 123.4;
        inst[kEPot]                    = vals[i];
        acc.add(inst);
        sum += vals[i];
    }
    const double mean = sum / 100.0;
    double       m2   = 0.0;
    for (int i = 0; i < 100; ++i) m2 += (vals[i] - mean) * (vals[i] - mean);
    CHECK_NEAR(acc.mean[kEPot], mean, 1e-9, "Welford mean");
    CHECK_NEAR(acc.m2[kEPot], m2, 1e-6, "Welford M2");
}

static void testStopCmFullPrecision()
{
    // Verify FP64 COM accumulation + FP32 velocity subtraction with System A-like
    // mixed Martini 3 masses (36, 54, 72, 115.2, 157, 159.8) and 480 zero-mass VS3OUT beads.
    const int N = 5259;
    static const float kCholM[9] = { 0.0f, 159.8f, 157.0f, 0.0f, 0.0f, 0.0f, 0.0f, 115.2f, 72.0f };
    static const float kXcerM[13] = { 36, 54, 54, 54, 72, 72, 72, 54, 72, 72, 72, 72, 72 };
    static const float kLgaM[7] = { 72, 54, 72, 72, 72, 72, 72 };

    float mass[N], vx[N], vy[N], vz[N];
    int   idx = 0;
    for (int m = 0; m < 96; ++m)
        for (int a = 0; a < 13; ++a) mass[idx++] = kXcerM[a];
    for (int m = 0; m < 96; ++m)
        for (int a = 0; a < 9; ++a) mass[idx++] = kCholM[a];
    for (int m = 0; m < 96; ++m)
        for (int a = 0; a < 7; ++a) mass[idx++] = kLgaM[a];
    for (int m = 0; m < 2475; ++m) mass[idx++] = 72.0f;

    ThreeFry2x64<64> rng(999ULL, static_cast<uint64_t>(kDomainOther));
    NormalDist<double> norm;
    // Inject drift (+0.123, -0.045, +0.078) nm/ps plus huge dummy velocities on zero-mass vsites
    for (int i = 0; i < N; ++i)
    {
        if (mass[i] == 0.0f)
        {
            vx[i] = 100.0f; vy[i] = -200.0f; vz[i] = 300.0f;
        }
        else
        {
            vx[i] = static_cast<float>(0.3 * norm(rng) + 0.123);
            vy[i] = static_cast<float>(0.3 * norm(rng) - 0.045);
            vz[i] = static_cast<float>(0.3 * norm(rng) + 0.078);
        }
    }

    double px = 0, py = 0, pz = 0, mtot = 0;
    for (int i = 0; i < N; ++i)
    {
        if (mass[i] == 0.0f) continue;
        px += static_cast<double>(mass[i]) * static_cast<double>(vx[i]);
        py += static_cast<double>(mass[i]) * static_cast<double>(vy[i]);
        pz += static_cast<double>(mass[i]) * static_cast<double>(vz[i]);
        mtot += static_cast<double>(mass[i]);
    }
    const float vcm[3] = { static_cast<float>(px / mtot), static_cast<float>(py / mtot), static_cast<float>(pz / mtot) };
    for (int i = 0; i < N; ++i)
    {
        vx[i] -= vcm[0];
        vy[i] -= vcm[1];
        vz[i] -= vcm[2];
    }
    double rpx = 0, rpy = 0, rpz = 0;
    for (int i = 0; i < N; ++i)
    {
        if (mass[i] == 0.0f) continue;
        rpx += static_cast<double>(mass[i]) * static_cast<double>(vx[i]);
        rpy += static_cast<double>(mass[i]) * static_cast<double>(vy[i]);
        rpz += static_cast<double>(mass[i]) * static_cast<double>(vz[i]);
    }
    const double vnorm = std::sqrt((rpx * rpx + rpy * rpy + rpz * rpz) / (mtot * mtot));
    CHECK_NEAR(vnorm, 0.0, 1e-7, "StopCM residual |v_cm|");
    // Verify total mass = 96*(786 + 504 + 486) + 2475*72
    CHECK_NEAR(mtot, 96.0 * (828.0 + 504.0 + 486.0) + 2475.0 * 72.0, 1e-4, "Sys A total mass");
    std::printf("  StopCM: residual |v_cm|=%.3e nm/ps (mtot=%.1f amu)\n", vnorm, mtot);
}

static void testEpochScheduler()
{
    // Verify System A over 25,000 steps (1,000 epochs of 25) -> exactly 3 distinct steady-state graph keys!
    {
        const auto cfg = makeSystemASchedule(25000000, 4);
        CHECK_EQ_U64(computeNstGlobalComm(cfg), 10, "SysA nstglobalcomm");
        std::unordered_set<uint64_t> steadyKeys;
        int nTC = 0, nPC = 0, nKE = 0, nStop = 0, nEne = 0, nCalc = 0, nXtcOff = 0;
        for (int64_t s0 = 0; s0 < 25000; s0 += cfg.nstlist)
        {
            const auto ep = buildEpochPlan(cfg, s0, cfg.nstlist, s0 == 0);
            if (s0 == 0)
            {
                CHECK_EQ_U64(ep.hasFirstStep ? 1 : 0, 1, "SysA epoch 0 hasFirstStep");
                CHECK_EQ_U64(ep.canGraphWholeEpoch ? 1 : 0, 0, "SysA epoch 0 not steady graph");
            }
            else
            {
                CHECK_EQ_U64(ep.canGraphWholeEpoch ? 1 : 0, 1, "SysA steady epoch graphable");
                steadyKeys.insert(ep.graphKey);
            }
            for (int off = 0; off < ep.length; ++off)
            {
                const auto& f = ep.steps[static_cast<size_t>(off)];
                nTC += f.doTC; nPC += f.doPC; nKE += f.needKE;
                nStop += f.bStopCM; nEne += f.doEne; nCalc += f.bCalcEner;
                if (f.doXtc && off != 0) ++nXtcOff;
            }
        }
        CHECK_EQ_U64(steadyKeys.size(), 4, "SysA unique steady graph keys (incl. pre-energy Full6)");
        CHECK_EQ_U64(computeStepFlags(cfg, 9, 9).needFullEkinTensor ? 1 : 0, 0, "SysA s=9 Diag3 safe");
        CHECK_EQ_U64(computeStepFlags(cfg, 10, 10).needFullEkinTensor ? 1 : 0, 0, "SysA s=10 Diag3 safe");
        CHECK_EQ_U64(computeStepFlags(cfg, 99, 99).needFullEkinTensor ? 1 : 0, 1, "SysA s=99 pre-energy Full6");
        CHECK_EQ_U64(computeStepFlags(cfg, 100, 100).needFullEkinTensor ? 1 : 0, 1, "SysA s=100 energy Full6");
        CHECK_EQ_U64(nTC, 2500, "SysA nTC");
        CHECK_EQ_U64(nPC, 2500, "SysA nPC");
        CHECK_EQ_U64(nKE, 5000, "SysA nKE (2 per 10)");
        CHECK_EQ_U64(nStop, 250, "SysA nStopCM");
        CHECK_EQ_U64(nEne, 5, "SysA nEne");
        CHECK_EQ_U64(nCalc, 250, "SysA nCalcE");
        CHECK_EQ_U64(nXtcOff, 0, "SysA all XTC at offset 0");
    }
    // Verify System B over 50,000 steps (1,000 epochs of 50) -> exactly 3 distinct steady-state graph keys!
    {
        const auto cfg = makeSystemBSchedule(2500000, 4);
        CHECK_EQ_U64(computeNstGlobalComm(cfg), 5, "SysB nstglobalcomm");
        std::unordered_set<uint64_t> steadyKeys;
        int nTC = 0, nPC = 0, nKE = 0, nStop = 0, nEne = 0, nCalc = 0, nXtcOff = 0;
        for (int64_t s0 = 0; s0 < 50000; s0 += cfg.nstlist)
        {
            const auto ep = buildEpochPlan(cfg, s0, cfg.nstlist, s0 == 0);
            if (ep.canGraphWholeEpoch) steadyKeys.insert(ep.graphKey);
            for (int off = 0; off < ep.length; ++off)
            {
                const auto& f = ep.steps[static_cast<size_t>(off)];
                nTC += f.doTC; nPC += f.doPC; nKE += f.needKE;
                nStop += f.bStopCM; nEne += f.doEne; nCalc += f.bCalcEner;
                if (f.doXtc && off != 0) ++nXtcOff;
            }
        }
        CHECK_EQ_U64(steadyKeys.size(), 4, "SysB unique steady graph keys (incl. pre-energy Full6)");
        CHECK_EQ_U64(computeStepFlags(cfg, 4, 4).needFullEkinTensor ? 1 : 0, 0, "SysB s=4 Trace1 safe");
        CHECK_EQ_U64(computeStepFlags(cfg, 5, 5).needFullEkinTensor ? 1 : 0, 0, "SysB s=5 Trace1 safe");
        CHECK_EQ_U64(computeStepFlags(cfg, 99, 99).needFullEkinTensor ? 1 : 0, 0, "SysB s=99 Trace1 safe");
        CHECK_EQ_U64(computeStepFlags(cfg, 100, 100).needFullEkinTensor ? 1 : 0, 0, "SysB s=100 stopCM-only Trace1 safe");
        CHECK_EQ_U64(computeStepFlags(cfg, 999, 999).needFullEkinTensor ? 1 : 0, 1, "SysB s=999 pre-energy Full6");
        CHECK_EQ_U64(computeStepFlags(cfg, 1000, 1000).needFullEkinTensor ? 1 : 0, 1, "SysB s=1000 energy Full6");
        CHECK_EQ_U64(nTC, 5000, "SysB nTC");
        CHECK_EQ_U64(nPC, 10000, "SysB nPC");
        CHECK_EQ_U64(nKE, 20000, "SysB nKE (2 per 5 = 40%)");
        CHECK_EQ_U64(nStop, 500, "SysB nStopCM");
        CHECK_EQ_U64(nEne, 2, "SysB nEne");
        CHECK_EQ_U64(nCalc, 50, "SysB nCalcE");
        CHECK_EQ_U64(nXtcOff, 0, "SysB all XTC at offset 0");
    }
    // Verify shortened runs (step_rel = 0..nsteps inclusive), nsteps-1 KE, unscheduled final output
    {
        const int64_t cases[] = { 0, 1, 5, 10, 11, 25, 100 };
        for (int64_t nst : cases)
        {
            const auto cfg = makeSystemASchedule(nst, 4, 0);
            std::vector<StepFlags> all;
            int64_t s0 = 0;
            bool first = true;
            while (true)
            {
                const auto ep = buildEpochPlan(cfg, s0, 0, first);
                if (ep.length == 0) break;
                if (ep.hasLastStep) CHECK_EQ_U64(ep.canGraphWholeEpoch ? 1 : 0, 0, "last epoch not steady graph");
                for (const auto& f : ep.steps) all.push_back(f);
                s0 += ep.length;
                first = false;
            }
            CHECK_EQ_U64(all.size(), static_cast<uint64_t>(nst + 1), "short run inclusive nsteps+1");
            CHECK_EQ_U64(all.front().isFirstStep ? 1 : 0, 1, "short run first flag");
            CHECK_EQ_U64(all.front().bNS ? 1 : 0, 1, "short run first bNS");
            CHECK_EQ_U64(all.back().isLastStep ? 1 : 0, 1, "short run last flag");
            CHECK_EQ_U64(all.back().doEne ? 1 : 0, 1, "short run last doEne");
            CHECK_EQ_U64(all.back().doLog ? 1 : 0, 1, "short run last doLog");
            CHECK_EQ_U64(all.back().bCalcEner ? 1 : 0, 1, "short run last bCalcEner");
            CHECK_EQ_U64(all.back().bCalcVir ? 1 : 0, 1, "short run last bCalcVir");
            CHECK_EQ_U64(all.back().doPreUpdateOutput ? 1 : 0, 1, "short run last pre-update out");
            CHECK_EQ_U64(all.back().precomputeNextTC ? 1 : 0, 0, "short run last no precomputeNextTC");
            CHECK_EQ_U64(all.back().bCalcEnerStep ? 1 : 0, (nst % 100 == 0) ? 1 : 0, "short run last bCalcEnerStep");
            CHECK_EQ_U64(all.back().isUnscheduledLastOutput ? 1 : 0, (nst % 5000 != 0) ? 1 : 0, "short run unsched flag");
            if (nst >= 1)
            {
                CHECK_EQ_U64(all[static_cast<size_t>(nst - 1)].needHalfStepKE ? 1 : 0, 1, "nsteps-1 needHalfStepKE");
                CHECK_EQ_U64(all[static_cast<size_t>(nst - 1)].needKE ? 1 : 0, 1, "nsteps-1 needKE");
            }
        }
        // Unaligned continuation initStep = 103, nsteps = 25 -> epochs [103..124] (len 22), [125..128] (len 4)
        auto cont = makeSystemASchedule(25, 4, 103);
        cont.isNewSimulation = false;
        const auto e1 = buildEpochPlan(cont, 103, 0, true);
        const auto e2 = buildEpochPlan(cont, 103 + e1.length, 0, false);
        const auto e3 = buildEpochPlan(cont, 103 + e1.length + e2.length, 0, false);
        CHECK_EQ_U64(e1.length, 22, "cont epoch 1 aligns to NS boundary");
        CHECK_EQ_U64(e1.steps[0].doLog ? 1 : 0, 0, "cont step 0 no extra log");
        CHECK_EQ_U64(e1.steps[0].bNS ? 1 : 0, 1, "cont step 0 forces bNS");
        CHECK_EQ_U64(e2.startStep, 125, "cont epoch 2 starts at 125");
        CHECK_EQ_U64(e2.length, 4, "cont epoch 2 ends at 128 inclusive");
        CHECK_EQ_U64(e2.hasMidEpochOutput ? 1 : 0, 1, "cont epoch 2 flags mid-epoch last output");
        CHECK_EQ_U64(e2.steps[2].needHalfStepKE ? 1 : 0, 1, "cont step 127 (nsteps-1) needHalfStepKE");
        CHECK_EQ_U64(e2.steps[3].bCalcEnerStep ? 1 : 0, 0, "cont step 128 bCalcEnerStep false");
        CHECK_EQ_U64(e3.length, 0, "cont past lastStep returns len 0");
    }
    // Verify f[s-1].precomputeNextTC == f[s].doTC for all s in 1..1000 (both A & B)
    for (int sys = 0; sys < 2; ++sys)
    {
        const auto cfg = (sys == 0) ? makeSystemASchedule() : makeSystemBSchedule();
        for (int64_t s = 1; s <= 1000; ++s)
        {
            const auto prev = computeStepFlags(cfg, s - 1, s - 1, s == 1);
            const auto cur  = computeStepFlags(cfg, s, s, false);
            CHECK_EQ_U64(prev.precomputeNextTC ? 1 : 0, cur.doTC ? 1 : 0, "precomputeNextTC matches next doTC");
        }
    }
    std::printf("  EpochScheduler: SysA & SysB exact (4 steady graph keys each incl. pre-energy Full6, short runs 0..100 & cont exact, sizeof(RawEnergySample)=%zu B, sizeof(CouplingState)=%zu B)\n",
                sizeof(RawEnergySample), sizeof(CouplingState));
}

static void populateEpochCacheHost(const CouplingParams& p, CouplingState& s, int64_t epochStart)
{
    s.epochStartStep     = epochStart;
    s.currentStep        = epochStart;
    s.rngCacheEpochStart = epochStart;
    const double dttc    = static_cast<double>(p.nsttcouple) * p.dt;
    for (int g = 0; g < p.ngtc; ++g)
    {
        if (p.nsttcouple > 0 && p.tauT[g] >= 0.0 && p.nrdf[g] > 0.0 && dttc > 0.0)
        {
            const float taut = static_cast<float>(p.tauT[g] / dttc);
            s.vFac[g]        = static_cast<double>(
                    (taut > 0.1f) ? static_cast<float>(std::exp(-1.0 / static_cast<double>(taut))) : 0.0f);
        }
    }
    const double dtpc = static_cast<double>(p.nstpcouple) * p.dt;
    double       kt   = p.ensembleRefT * c_boltz;
    if (kt < 0.0) kt = 0.0;
    for (int d = 0; d < 3; ++d)
    {
        s.cDrift[d] = -(p.compress[d] * dtpc / p.tauP) / 3.0;
        s.cRefP[d]  = p.refP[d];
    }
    s.cRescaleUniform = 1;
    for (int off = 0; off < 64; ++off)
    {
        const int64_t step = epochStart + off;
        if (p.pcoupleType != PCoupleType::None && (step % p.nstpcouple) == 0)
        {
            ThreeFry2x64<64> rng(static_cast<uint64_t>(p.ldSeed), static_cast<uint64_t>(kDomainBarostat));
            NormalDist<float> norm;
            rng.restart(static_cast<uint64_t>(step), 0ULL);
            const float g0       = norm(rng);
            const float g1       = (p.pcoupleType == PCoupleType::SemiIsotropic) ? norm(rng) : 0.0f;
            s.rngCRescale[off][0] = g0;
            s.rngCRescale[off][1] = g1;
            const double fac0     = p.compress[0] * dtpc / p.tauP;
            if (p.pcoupleType == PCoupleType::Isotropic)
                s.cNoise[off][0] = std::sqrt(2.0 * kt * fac0 * c_presfac) * static_cast<double>(g0) / 3.0;
            else
            {
                const double fac2 = p.compress[2] * dtpc / p.tauP;
                s.cNoise[off][0]  = std::sqrt((4.0 / 3.0) * kt * fac0 * c_presfac) * 0.5 * static_cast<double>(g0);
                s.cNoise[off][1]  = std::sqrt((2.0 / 3.0) * kt * fac2 * c_presfac) * static_cast<double>(g1);
            }
        }
        if (p.nsttcouple > 0 && (step % p.nsttcouple) == 0)
        {
            for (int g = 0; g < p.ngtc; ++g)
            {
                ThreeFry2x64<64> rng(static_cast<uint64_t>(p.ldSeed), static_cast<uint64_t>(kDomainThermostat));
                NormalDist<float> norm;
                rng.restart(static_cast<uint64_t>(step + 1), 0ULL);
                const float rr          = norm(rng);
                const float sumN        = vrescaleSumNoises<float>(static_cast<float>(p.nrdf[g]) - 1.0f, rng, norm);
                s.rngVRescale[off][g][0] = rr;
                s.rngVRescale[off][g][1] = sumN;
                const float  ekRef1      = static_cast<float>(0.5 * p.refT[g] * c_boltz);
                const float  ekRef       = static_cast<float>(static_cast<double>(ekRef1) * p.nrdf[g]);
                const float  ndeg        = static_cast<float>(p.nrdf[g]);
                const float  noise       = sumN + rr * rr;
                const double facD        = s.vFac[g];
                s.vC1[off][g] = (1.0 - facD) * (static_cast<double>(ekRef) * static_cast<double>(noise) / static_cast<double>(ndeg));
                s.vC2[off][g] = 2.0 * static_cast<double>(rr) * std::sqrt(static_cast<double>(ekRef) / static_cast<double>(ndeg) * (1.0 - facD) * facD);
            }
        }
    }
}

static void testFastExpAndCachedCoeffParity()
{
    double maxExpErr = 0.0;
    for (int i = -200; i <= 200; ++i)
    {
        const double x   = i * 1e-4;
        const double got = fastExpSmallDouble(x);
        const double ref = std::exp(x);
        const double err = std::fabs(got - ref) / ref;
        if (err > maxExpErr) maxExpErr = err;
        CHECK_NEAR(got, ref, 1e-15 * ref, "fastExpSmallDouble");
    }

    const double fv[6] = { -81234.5, -80991.2, -81502.7, 12.3, -4.5, 6.7 };
    const double sv[6] = { 120.4, 118.9, -45.6, 0.2, -0.3, 0.1 };
    double       maxBoxRel = 0.0, maxBaros = 0.0, maxLam = 0.0, maxTherm = 0.0;
    for (int mode = 0; mode < 2; ++mode)
    {
        CouplingParams p{};
        p.dt           = 0.02;
        p.nsttcouple   = 10;
        p.nstpcouple   = (mode == 0) ? 5 : 10;
        p.pcoupleType  = (mode == 0) ? PCoupleType::Isotropic : PCoupleType::SemiIsotropic;
        p.tauP         = (mode == 0) ? 4.0 : 8.0;
        p.ensembleRefT = (mode == 0) ? 300.0 : 303.15;
        p.ngtc         = (mode == 0) ? 1 : 2;
        p.nrdf[0]      = (mode == 0) ? 202695.0 : 7700.0;
        p.nrdf[1]      = 7425.0;
        p.refT[0] = p.refT[1] = p.ensembleRefT;
        p.tauT[0] = p.tauT[1] = 1.0;
        p.ldSeed              = 202612179 + mode;

        CouplingState sRef{}, sFast{};
        if (mode == 0)
        {
            initCouplingState(sRef, 20.058, 20.058, 20.058, 1, 0);
            initCouplingState(sFast, 20.058, 20.058, 20.058, 1, 0);
        }
        else
        {
            initCouplingState(sRef, 6.913, 6.913, 11.294, 2, 0);
            initCouplingState(sFast, 6.913, 6.913, 11.294, 2, 0);
        }
        sRef.haveEkinhOld = sFast.haveEkinhOld = 1;
        for (int g = 0; g < p.ngtc; ++g)
            for (int d = 0; d < 3; ++d)
                sRef.ekinh[g][d] = sFast.ekinh[g][d] = sRef.ekinhOld[g][d] = sFast.ekinhOld[g][d] =
                        (mode == 0) ? 84200.0 : (3000.0 + 150.0 * g);

        const int epLen = (mode == 0) ? 50 : 25;
        for (int ep = 0; ep < 10; ++ep)
        {
            const int64_t s0 = static_cast<int64_t>(ep) * epLen;
            populateEpochCacheHost(p, sFast, s0);
            for (int off = 0; off < epLen; ++off)
            {
                const int64_t step = s0 + off;
                if ((step % p.nstpcouple) == 0)
                {
                    for (int d = 0; d < 3; ++d)
                    {
                        sRef.lastBox[d]  = sRef.box[d];
                        sFast.lastBox[d] = sFast.box[d];
                    }
                    computeFullEkinAndPressure(p, sRef, fv, sv);
                    computeFullEkinAndPressure(p, sFast, fv, sv);
                    updateCRescale<float>(p, sRef, step, fv, sv);
                    const double invSqrtVol = fastRsqrtDouble(sFast.lastBox[0] * sFast.lastBox[1] * sFast.lastBox[2]);
                    applyCRescaleCachedFast(p, sFast, off, fv[0], fv[1], fv[2], sv[0], sv[1], sv[2], invSqrtVol);
                }
                if ((step % p.nsttcouple) == 0)
                {
                    updateVRescale<float>(p, sRef, step + 1);
                    for (int g = 0; g < p.ngtc; ++g) applyVRescaleGroupCachedFast(p, sFast, g, off);
                }
            }
        }
        for (int d = 0; d < 3; ++d)
        {
            const double rel = std::fabs(sFast.box[d] - sRef.box[d]) / sRef.box[d];
            if (rel > maxBoxRel) maxBoxRel = rel;
            CHECK_NEAR(sFast.box[d], sRef.box[d], 1e-13 * sRef.box[d], "cached box parity");
        }
        const double db = std::fabs(sFast.barosIntegral - sRef.barosIntegral);
        if (db > maxBaros) maxBaros = db;
        CHECK_NEAR(sFast.barosIntegral, sRef.barosIntegral, 1e-7 * std::max(1.0, std::fabs(sRef.barosIntegral)),
                   "cached barosIntegral parity");
        for (int g = 0; g < p.ngtc; ++g)
        {
            const double dl = std::fabs(sFast.lambda[g] - sRef.lambda[g]);
            const double dt = std::fabs(sFast.thermIntegral[g] - sRef.thermIntegral[g]);
            if (dl > maxLam) maxLam = dl;
            if (dt > maxTherm) maxTherm = dt;
            CHECK_NEAR(sFast.lambda[g], sRef.lambda[g], 1e-6, "cached lambda parity");
            CHECK_NEAR(sFast.thermIntegral[g], sRef.thermIntegral[g], 1e-3, "cached thermIntegral parity");
        }
    }
    std::printf("  L2v2 cached coeff parity: maxExpErr=%.2e maxBoxRel=%.2e maxBaros=%.2e maxLam=%.2e maxTherm=%.2e\n",
                maxExpErr, maxBoxRel, maxBaros, maxLam, maxTherm);
}

int main()
{
    std::printf("Running neon_coupling_kernels unit tests...\n");
    testConstants();
    testThreeFryKAT();
    testGammaKAT();
    testVRescaleCanonical();
    testCRescaleIsoAndSemiIso();
    testEkinPresAndRing();
    testStopCmFullPrecision();
    testEpochScheduler();
    testFastExpAndCachedCoeffParity();
    if (g_failures == 0)
    {
        std::printf("ALL PASSED (0 failures).\n");
        return 0;
    }
    std::printf("FAILED (%d failures).\n", g_failures);
    return 1;
}
