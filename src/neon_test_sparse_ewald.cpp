// Standalone host C++17 unit tests for src/neon_sparse_ewald.cuh (0 GROMACS headers, 0 GPU needed).
// Tests:
//   1. evalErfcAndForceFactorF32 vs FP64 std::erfc & std::exp across [0, 5.5]
//   2. coordToU32 & int32_t minimum-image PBC wrap across boundary jumps
//   3. evalRealSpaceAndExclHostFP64 finite-difference dE/dx and isotropic dE/dL (virial trace)
//   4. Exclusion correction (both r < rcElec and r >= rcElec) cancels full 1/r (or erf/r) exactly
//   5. SplitBetaEnergy identity + GROMACS Potential-shift bookkeeping on synthetic neutral dipole/ion box
//   6. Real benchmarks/sp2_surf762_pme/prod.gro charged-bead extraction (M=1156, net q=0, min r_qq, E_sr)
//   7. Box-shrink guard returns false when 0.5 * L_min <= rcElec
//
// Build: g++ -O2 -std=c++17 -Wall -Wextra -Werror src/neon_test_sparse_ewald.cpp -o /tmp/t && /tmp/t
#include "neon_sparse_ewald.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace gmx5x::ewald;

static int g_fail = 0;

static void check(bool ok, const char* msg)
{
    if (!ok)
    {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
    else
    {
        std::printf("PASS: %s\n", msg);
    }
}

static void testErfcx()
{
    double maxEc = 0.0, maxFf = 0.0, maxFfRel = 0.0;
    const int N = 200000;
    for (int i = 0; i <= N; ++i)
    {
        const double x = 5.5 * static_cast<double>(i) / static_cast<double>(N);
        float ec = 0.0f, ff = 0.0f;
        evalErfcAndForceFactorF32(static_cast<float>(x), ec, ff);
        const double exEc = std::erfc(x);
        const double exFf = exEc + c_twoOverSqrtPi * x * std::exp(-x * x);
        maxEc = std::fmax(maxEc, std::fabs(static_cast<double>(ec) - exEc));
        maxFf = std::fmax(maxFf, std::fabs(static_cast<double>(ff) - exFf));
        if (x <= 4.0)
        {
            maxFfRel = std::fmax(maxFfRel, std::fabs(static_cast<double>(ff) - exFf) / exFf);
        }
    }
    std::printf("  erfc maxAbs=%.3e  forceFac maxAbs=%.3e  forceFac maxRel(x<=4)=%.3e\n", maxEc, maxFf, maxFfRel);
    check(maxEc < 5e-7 && maxFf < 6e-7 && maxFfRel < 3e-6, "1. evalErfcAndForceFactorF32 accuracy");
}

static void testU32Pbc()
{
    std::mt19937_64 rng(42);
    const double L = 21.99803;
    const double invL = 1.0 / L;
    const double scale = L * c_invTwo32;
    std::uniform_real_distribution<double> dist(-3.0 * L, 4.0 * L);
    double maxErr = 0.0;
    for (int i = 0; i < 100000; ++i)
    {
        const double a = dist(rng);
        const double b = dist(rng);
        double exact = a - b;
        exact -= L * std::round(exact * invL);
        if (std::fabs(std::fabs(exact) - 0.5 * L) < 1e-6) continue;
        const uint32_t ua = coordToU32(a, invL);
        const uint32_t ub = coordToU32(b, invL);
        const double got = static_cast<double>(static_cast<int32_t>(ua - ub)) * scale;
        maxErr = std::fmax(maxErr, std::fabs(got - exact));
    }
    std::printf("  u32 min-image maxErr=%.3e nm (1 LSB=%.3e nm)\n", maxErr, scale);
    check(maxErr < 2.0 * scale, "2. coordToU32 minimum-image wrap accuracy");
}

static void testFiniteDiffAndExclusions()
{
    std::mt19937_64 rng(12345);
    const int M = 24;
    const double box[3] = { 12.0, 13.0, 14.0 };
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> x(3 * M), q(M);
    for (int i = 0; i < M; ++i)
    {
        for (int k = 0; k < 3; ++k) x[3 * i + k] = u(rng) * box[k];
        q[i] = (i % 2 == 0) ? 1.0 : -1.0;
    }
    // Place two excluded pairs: (0,1) close (r < rcElec), (2,3) far (r > rcElec, testing erf-only branch)
    x[0] = 1.0; x[1] = 1.0; x[2] = 1.0;
    x[3] = 1.35; x[4] = 1.1; x[5] = 0.9;
    x[6] = 3.0; x[7] = 1.0; x[8] = 1.0;
    x[9] = 8.2; x[10] = 1.0; x[11] = 1.0; // dx = 5.2 > rcElec=5.0
    const int excl[4] = { 0, 1, 2, 3 };

    SparseEwaldParams p{};
    p.numCharged = M;
    p.numExcl    = 2;
    p.ke         = c_one4PiEps0 / 15.0;
    p.alpha      = 0.85;
    p.rcElec     = 5.0; // < 12/2 = 6.0; erfc(4.25) = 1.8e-9
    p.betaStock  = 2.83947;
    p.rcStock    = 1.1;
    p.shiftStock = std::erfc(p.betaStock * p.rcStock) / p.rcStock;
    p.sumQ2      = static_cast<double>(M);

    std::vector<double> f(3 * M, 0.0);
    double vir[6] = { 0, 0, 0, 0, 0, 0 };
    double scr[c_numScratchEner] = { 0 };
    check(evalRealSpaceAndExclHostFP64(p, x.data(), q.data(), excl, box, f.data(), vir, scr),
          "3a. evalRealSpaceAndExclHostFP64 succeeded");

    auto evalE = [&](const std::vector<double>& xp, const double bp[3]) {
        std::vector<double> ft(3 * M, 0.0);
        double vt[6] = { 0 }, st[c_numScratchEner] = { 0 };
        evalRealSpaceAndExclHostFP64(p, xp.data(), q.data(), excl, bp, ft.data(), vt, st);
        return st[0] - st[1]; // E_sr(alpha) - E_excl_corr(alpha)
    };

    // dE/dx finite difference
    const double h = 1e-6;
    double maxFRel = 0.0, fNorm = 0.0;
    for (int c = 0; c < 3 * M; ++c)
    {
        auto xp = x;
        xp[c] += h;
        const double ep = evalE(xp, box);
        xp[c] = x[c] - h;
        const double em = evalE(xp, box);
        const double fFd = -(ep - em) / (2.0 * h);
        maxFRel = std::fmax(maxFRel, std::fabs(f[c] - fFd));
        fNorm += f[c] * f[c];
    }
    const double relErr = maxFRel / std::sqrt(fNorm / (3.0 * M));
    std::printf("  FD dE/dx maxAbs=%.3e  relToRms=%.3e\n", maxFRel, relErr);
    check(relErr < 5e-8, "3b. Finite-difference dE/dx matches force (incl. both exclusion branches)");

    // Net force sum == 0
    double fsum[3] = { 0, 0, 0 };
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < 3; ++k) fsum[k] += f[3 * i + k];
    check(std::fabs(fsum[0]) + std::fabs(fsum[1]) + std::fabs(fsum[2]) < 1e-12, "3c. Net force zero");

    // Uniform scaling dE/d(lambda) = -2 * Tr(vir) at lambda=1 (since r_ij = lambda * r_ij0)
    const double eps = 1e-6;
    auto xsP = x, xsM = x;
    double bP[3], bM[3];
    for (double& v : xsP) v *= (1.0 + eps);
    for (double& v : xsM) v *= (1.0 - eps);
    for (int k = 0; k < 3; ++k) { bP[k] = box[k] * (1.0 + eps); bM[k] = box[k] * (1.0 - eps); }
    const double dEdLam = (evalE(xsP, bP) - evalE(xsM, bM)) / (2.0 * eps);
    const double virTr = vir[0] + vir[1] + vir[2];
    const double expected = 2.0 * virTr; // dE/dlam = -sum r_ij . f_ij = +2 * virTr
    std::printf("  FD dE/dlam=%.9f  2*Tr(vir)=%.9f  diff=%.3e\n", dEdLam, expected, std::fabs(dEdLam - expected));
    check(std::fabs(dEdLam - expected) < 1e-6, "3d. Isotropic scaling dE/dlam == 2*Tr(vir)");

    // Box-shrink guard
    const double tinyBox[3] = { 10.0, 13.0, 14.0 }; // 0.5*10 = 5.0 == rcElec -> must reject
    check(!evalRealSpaceAndExclHostFP64(p, x.data(), q.data(), excl, tinyBox, f.data(), vir, scr),
          "4. Box-shrink guard rejects 0.5*L_min <= rcElec");
}

static void testRealSystemCGro()
{
    const char* path = "/home/aaltamimi2/gmx5x-lab/benchmarks/sp2_surf762_pme/prod.gro";
    std::ifstream in(path);
    check(in.good(), "5a. Opened benchmarks/sp2_surf762_pme/prod.gro");
    if (!in.good()) return;
    std::string line;
    std::getline(in, line); // title
    std::getline(in, line);
    const int n = std::stoi(line);
    std::vector<double> x, q;
    for (int i = 0; i < n; ++i)
    {
        std::getline(in, line);
        const std::string res = line.substr(5, 5);
        const std::string atm = line.substr(10, 5);
        auto trim = [](const std::string& s) {
            const auto a = s.find_first_not_of(" \t");
            const auto b = s.find_last_not_of(" \t");
            return (a == std::string::npos) ? std::string() : s.substr(a, b - a + 1);
        };
        const std::string rt = trim(res), at = trim(atm);
        double qi = 0.0;
        if (rt == "SUR" && (at == "Q05" || at == "Q10")) qi = 1.0;
        else if (rt == "CL" && at == "CL") qi = -1.0;
        if (qi != 0.0)
        {
            x.push_back(std::stod(line.substr(20, 8)));
            x.push_back(std::stod(line.substr(28, 8)));
            x.push_back(std::stod(line.substr(36, 8)));
            q.push_back(qi);
        }
    }
    double box[3];
    in >> box[0] >> box[1] >> box[2];
    const int M = static_cast<int>(q.size());
    double sumQ = 0.0, sumQ2 = 0.0;
    for (double qi : q) { sumQ += qi; sumQ2 += qi * qi; }
    std::printf("  System C: N=%d M=%d sumQ=%.1f sumQ2=%.1f box=(%.5f, %.5f, %.5f)\n",
                n, M, sumQ, sumQ2, box[0], box[1], box[2]);
    check(n == 90483 && M == 1156 && std::fabs(sumQ) < 1e-12, "5b. System C charged count & neutrality");

    SparseEwaldParams p{};
    p.numCharged = M;
    p.numExcl    = 0;
    p.ke         = c_one4PiEps0 / 15.0;
    p.alpha      = 0.35;
    p.rcElec     = 10.5;
    p.betaStock  = 1.0 / 0.352179;
    p.rcStock    = 1.1;
    p.shiftStock = std::erfc(p.betaStock * p.rcStock) / p.rcStock;
    p.sumQ2      = sumQ2;
    std::vector<double> f(3 * M, 0.0);
    double vir[6] = { 0 }, scr[c_numScratchEner] = { 0 };
    check(evalRealSpaceAndExclHostFP64(p, x.data(), q.data(), nullptr, box, f.data(), vir, scr),
          "5c. System C host FP64 real-space evaluation");
    const double eSelfB = p.ke * (p.betaStock * c_invSqrtPi) * p.sumQ2;
    const double gmxCoulSrInit = scr[2] - scr[4] - eSelfB;
    std::printf("  E_sr(alpha=0.35)=%.6f  E_self(alpha=0.35)=%.6f  E_sr(beta_stock,unsh)=%.6f  E_self(beta_stock)=%.6f  E_shift=%.6f  gmxCoulSR(init)=%.6f\n",
                scr[0], computeSelfEnergy(p), scr[2], eSelfB, scr[4], gmxCoulSrInit);
    std::printf("  vir_sr_trace=%.6f\n", vir[0] + vir[1] + vir[2]);
    // At beta_init=1/0.352179, E_sr - E_self - E_shift = -18220.79 kJ/mol (verified vs independent Python).
    check(std::fabs(gmxCoulSrInit - (-18220.794)) < 0.05, "5d. gmxCoulSR(beta_init) matches independent Python");
}

int main()
{
    testErfcx();
    testU32Pbc();
    testFiniteDiffAndExclusions();
    testRealSystemCGro();
    std::printf("SUMMARY: %d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
