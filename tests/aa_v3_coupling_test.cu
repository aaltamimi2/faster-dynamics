// The coupling of AA-v3 against the text of stock GROMACS (functions cut out of coupling.cpp, with its own random number headers):
//   aa_v3_coupling_test.sh GROMACS_SOURCE          builds and runs this for the CPU
// aa_v3_coupling_test [runs] ; exit code 0 = all good. Environment: WRONG=1 plants mistakes, then the test must fail.
#include "aa_v3_barostat_semiiso.cuh"
#undef __CUDACC__ // of the step loop only what the host needs
#include "aa_v3_engine.cuh"
#define __CUDACC__ 1

#include <cstdlib>
#include <cstring>
#include <random>

// ---- stock
#include "gromacs/math/units.h"
#include "gromacs/random/gammadistribution.h"
#include "gromacs/random/normaldistribution.h"
#include "gromacs/random/threefry.h"
#include "gromacs/utility/real.h"
namespace stock
{
constexpr int DIM = 3, XX = 0, YY = 1, ZZ = 2, STRLEN = 4096;
using rvec = real[3];
using matrix = real[3][3];
using tensor = real[3][3];
struct Matrix3x3 { real m[3][3] = {}; real& operator()(int i, int j) { return m[i][j]; } real operator()(int i, int j) const { return m[i][j]; } };
enum class PressureCoupling { No, Berendsen, CRescale };
enum class PressureCouplingType { Isotropic, SemiIsotropic, Anisotropic, SurfaceTension };
enum class IntegrationAlgorithm { MD, VV };
static const char* enumValueToString(PressureCouplingType) { return ""; }
struct PressureCouplingOptions { PressureCouplingType epct; int nstpcouple; real tau_p; matrix ref_p, compress; };
struct t_grpopts { int ngtc; std::vector<real> nrdf, tau_t; };
struct t_inputrec { IntegrationAlgorithm eI = IntegrationAlgorithm::MD; int64_t ld_seed; t_grpopts opts; };
struct t_grp_tcstat { tensor ekinh, ekinf; double lambda; };
struct gmx_ekindata_t { std::vector<t_grp_tcstat> tcstat; std::vector<real> ref; real currentReferenceTemperature(int i) const { return ref[size_t(i)]; } };
static real trace(const tensor m) { return m[0][0] + m[1][1] + m[2][2]; }
static const char* gmx_step_str(int64_t s, char* b) { std::sprintf(b, "%ld", long(s)); return b; }
static FILE* debug = nullptr;
#define FARGS 0, "", 0
static void gmx_fatal(int, const char*, int, const char* what, ...) { throw std::runtime_error(what); }
namespace gmx { using namespace ::gmx; using stock::Matrix3x3; template<class T> using ArrayRef = T*; }
#define fprintf(...) ((void)0)
#include "gromacs/coupling_text.inc"
#undef fprintf
// calc_pres and sum_ekin with stock's types
static void pressure(const matrix box, const tensor ekin, const tensor vir, tensor pres)
{
    const real det = box[0][0] * (box[1][1] * box[2][2]);
    const real fac = gmx::c_presfac * 2.0 / det;
    for (int n = 0; n < 3; ++n) for (int m = 0; m < 3; ++m) pres[n][m] = (ekin[n][m] - vir[n][m]) * fac;
}
} // namespace stock

using namespace gmx5x::aa;
using namespace gmx5x::aa::v3;

static int bad = 0;
static void report(const char* what, double worst, double limit)
{
    std::printf("%s %-74s %.2e (limit %.1e)\n", worst <= limit ? "ok  " : "FAIL", what, worst, limit);
    bad += !(worst <= limit);
}
static double off(double a, double b) { return a == b ? 0.0 : std::fabs(a - b) / std::max(std::fabs(a), std::fabs(b)); }

int main(int argc, char** argv)
{
    const int    turns = argc > 1 ? std::atoi(argv[1]) : 4000;
    const bool   wrong = std::getenv("WRONG") != nullptr; // a planted mistake: the tail correction left out, x and z exchanged in the reference
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    static const int comp[6][2] = { { 0, 0 }, { 1, 1 }, { 2, 2 }, { 0, 1 }, { 0, 2 }, { 1, 2 } };
    int    stopped = 0;
    double worstP = 0, worstMu = 0, worstBox = 0, worstWork = 0, worstLambda = 0, worstBath = 0, largestMu = 0, largestLambda = 0;
    for (int t = 0; t < turns; ++t)
    {
        // ---- a random run
        AaSystem s;
        AaRun&   r = s.run;
        r.dt = t % 2 ? 0.002 : 0.004, r.nsttcouple = 1 + int(u(rng) * 20), r.nstpcouple = 10 * (1 + int(u(rng) * 10)), r.ldSeed = int64_t(rng()) << (t % 3 * 8);
        r.pressureCoupling = true, r.semiIsotropic = t % 3 != 0, r.tauP = 1 + 9 * u(rng);
        const float ref = float(280 + 60 * u(rng));
        s.groups.nTc = 1 + t % 8, s.groups.nCom = 1 + t % 4;
        s.box = makeAaBoxState(float(4 + 16 * u(rng)), float(4 + 16 * u(rng)), float(4 + 16 * u(rng)));
        // as dense as water: 33.4 molecules with 6 degrees of freedom per nm^3
        for (int g = 0; g < s.groups.nTc; ++g)
        {
            // small groups too: 2 and 3 degrees of freedom take another way through the random numbers; one group without coupling
            s.groups.nrdf[g] = t % 5 == 0 && g == 1 ? 2 + t % 2 : double(float(3 + 200.0 * s.box.volume / s.groups.nTc * (0.1 + 1.8 * u(rng))));
            s.groups.refT[g] = ref, s.groups.tauT[g] = t % 7 == 0 && g == 2 ? -1.0 : t % 11 == 0 ? 0.0 : double(float(0.05 + 2 * u(rng)));
        }
        for (int d = 0; d < 3; ++d)
        {
            r.refP[d]     = d && !(d == 2 && r.semiIsotropic) ? r.refP[0] : double(float(-100 + 200 * u(rng)));
            r.compress[d] = d && !(d == 2 && r.semiIsotropic) ? r.compress[0] : t % 13 == 0 ? 0.0 : double(float(3e-5 + 3e-4 * u(rng)));
        }
        s.dispCorr.pInvV2 = t % 2 ? -200.0 * s.box.volume * s.box.volume * u(rng) : 0.0;
        const auto p = AaCoupling::params(s);
        gmx5x::CouplingState cs = aaStartCoupling(s);
        cs.currentStep = int64_t(u(rng) * 1e6) * r.nstpcouple + (t % 4 == 0 ? int64_t(r.nstpcouple) << 33 : 0);

        // ---- one coupling step here and in stock
        AaAccumulatorsV3      acc{};
        stock::tensor         fv = {}, sv = {}, total = {}, ekin = {}, pres = {};
        stock::matrix         box = {};
        stock::gmx_ekindata_t kin;
        kin.tcstat.resize(size_t(p.ngtc)), kin.ref.assign(size_t(p.ngtc), ref);
        for (int d = 0; d < 3; ++d) box[d][d] = d == 0 ? s.box.box.x : d == 1 ? s.box.box.y : s.box.box.z;
        double scale = 0;
        for (int g = 0; g < p.ngtc; ++g)
            for (int c = 0; c < 6; ++c)
            {
                const double e = 0.25 * p.nrdf[g] * gmx5x::c_boltz * ref * (c < 3 ? 0.9 + 0.2 * u(rng) : 0.02 * u(rng) - 0.01);
                // stock keeps kinetic energies in real
                cs.ekinh[g][c] = float(e * (0.98 + 0.04 * u(rng))), cs.ekinAccum[g][c] = float(e);
                const auto [i, j] = comp[c];
                kin.tcstat[size_t(g)].ekinh[i][j] = kin.tcstat[size_t(g)].ekinh[j][i] = float(e);
                const real half = 0.5 * (float(cs.ekinh[g][c]) + float(e));
                ekin[i][j] += half;
                if (i != j) ekin[j][i] += half;
                scale += c < 3 ? half : 0;
            }
        const double tail = -0.5 * s.dispCorr.pInvV2 / (double(box[0][0]) * box[1][1] * box[2][2]) / gmx5x::c_presfac;
        for (int c = 0; c < 6; ++c)
        {
            const double a = scale / 3 * (c < 3 ? 0.5 + u(rng) : 0.1 * u(rng)), b = scale / 3 * (0.2 * u(rng) - 0.1), e = scale / 3 * (0.4 * u(rng) - 0.2);
            acc.base.virialForce[c] = a, acc.base.virialPme[c] = b, acc.base.virialConstraint[c] = e;
            const auto [i, j] = comp[c];
            fv[i][j] = fv[j][i] = real(a + b + (c < 3 && !wrong ? tail : 0.0)), sv[i][j] = sv[j][i] = real(e);
        }
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) total[i][j] = fv[i][j] + sv[i][j];
        stock::pressure(box, ekin, total, pres);
        if (wrong) std::swap(pres[0][0], pres[2][2]);

        AaStepV3 k;
        k.energies = k.kinetic = k.pressure = true;
        AaBoxState after = s.box;
        AaMove     move{};
        AaCoupling::step(p, s.dispCorr, k, cs, acc, after, move);
        stock::PressureCouplingOptions o{};
        o.epct = r.semiIsotropic ? stock::PressureCouplingType::SemiIsotropic : stock::PressureCouplingType::Isotropic;
        o.nstpcouple = r.nstpcouple, o.tau_p = real(r.tauP);
        for (int d = 0; d < 3; ++d) o.ref_p[d][d] = real(r.refP[d]), o.compress[d][d] = real(r.compress[d]);
        stock::Matrix3x3 mu;
        double           work   = 0;
        const real       delta  = r.dt;
        stock::pressureCouplingCalculateScalingMatrix<stock::PressureCoupling::CRescale>(nullptr, cs.currentStep, o, r.ldSeed, ref, real(r.nstpcouple * delta), pres, box, fv, sv, &mu, &work);
        scale = std::max(scale, 1.5 * std::fabs(tail)); // the largest term of the pressure
        // more than 10 % in one step must stop the run, less must not
        const double most = std::max({ std::fabs(mu(0, 0) - 1.0), std::fabs(mu(1, 1) - 1.0), std::fabs(mu(2, 2) - 1.0) });
        if (acc.base.overflowFlags || most >= 0.1)
        {
            ++stopped;
            if (!wrong && !(acc.base.overflowFlags == kFlagBoxChange && most > 0.0999999 && after.box.x == s.box.box.x)) std::printf("FAIL flags %d, stock's scaling %g\n", acc.base.overflowFlags, most), ++bad;
            continue;
        }
        const double pscale = 2 * gmx5x::c_presfac * scale / 3 / s.box.volume;
        for (int c = 0; c < 6; ++c) worstP = std::max(worstP, std::fabs(cs.pres[c] - pres[comp[c][0]][comp[c][1]]) / pscale);
        for (int d = 0; d < 3; ++d)
        {
            const float m = d == 0 ? move.mu.x : d == 1 ? move.mu.y : move.mu.z, e = d == 0 ? after.box.x : d == 1 ? after.box.y : after.box.z;
            worstMu   = std::max(worstMu, std::fabs(double(m) - mu(d, d)));
            largestMu = std::max(largestMu, std::fabs(double(m) - 1.0));
            worstBox  = std::max(worstBox, off(e, mu(d, d) * box[d][d]));
        }
        worstWork = std::max(worstWork, std::fabs(cs.barosIntegral - work) / scale);

        // ---- thermostat for the next coupling step
        const int64_t step = (cs.currentStep / r.nsttcouple) * r.nsttcouple + 1;
        stock::t_inputrec ir;
        ir.ld_seed = r.ldSeed, ir.opts.ngtc = p.ngtc;
        std::vector<double> bath(size_t(p.ngtc), 0.0);
        for (int g = 0; g < p.ngtc; ++g) ir.opts.nrdf.push_back(real(p.nrdf[g])), ir.opts.tau_t.push_back(real(p.tauT[g]));
        AaCoupling::nextLambda(p, cs, step);
        stock::vrescale_tcoupl(&ir, step, &kin, real(r.nsttcouple * r.dt), bath.data());
        for (int g = 0; g < p.ngtc; ++g)
        {
            const double here = double(cs.lambda[g]) * cs.lambda[g], there = std::pow(wrong ? kin.tcstat[size_t((g + 1) % p.ngtc)].lambda : kin.tcstat[size_t(g)].lambda, 2);
            worstLambda   = std::max(worstLambda, std::fabs(here - there) / std::max(1.0, there));
            largestLambda = std::max(largestLambda, std::fabs(double(cs.lambda[g]) - 1.0));
            worstBath     = std::max(worstBath, std::fabs(cs.thermIntegral[g] - bath[size_t(g)]) / stock::trace(kin.tcstat[size_t(g)].ekinh) / std::max(1.0, there));
        }
        // no coupling step: factors of one
        if (r.nsttcouple > 1)
        {
            AaCoupling::nextLambda(p, cs, step + 1);
            for (int g = 0; g < p.ngtc; ++g) if (cs.lambda[g] != 1.0f) ++bad;
        }
    }
    std::printf("%d random runs, 1 to 8 groups, 1/3 isotropic; largest change by the barostat %.1e, by the thermostat %.1e; %d runs stopped\n", turns, largestMu, largestLambda, stopped);
    report("pressure tensor with tail correction, against the kinetic pressure", worstP, 1e-6);
    report("scaling of the box, absolute (FP32 has steps of 6e-8 to 1.2e-7)", worstMu, 1.3e-7);
    report("new box edges", worstBox, 2.5e-7);
    report("work of the barostat, against the kinetic energy", worstWork, 1e-6);
    report("squared factors of the thermostat (ratio of the energies)", worstLambda, 1e-6);
    report("energy of the heat bath, against the kinetic energy", worstBath, 1e-6);

    // ------------------------------------------------------------------ the move kernel, and COM removal for groups
    {
        const int nw = 1000, ns = 777;
        std::normal_distribution<double> n01;
        AaSystem s;
        s.nWaters = nw, s.nSolute = ns, s.box = makeAaBoxState(8, 9, 10);
        s.groups.nTc = 3, s.groups.waterTc = 2, s.groups.nCom = 3, s.groups.waterCom = 1, s.water.mO = 15.9994f, s.water.mH = 1.008f;
        s.run.pressureCoupling = s.run.semiIsotropic = true, s.run.nstpcouple = 10;
        for (int g = 0; g < 3; ++g) s.groups.nrdf[g] = 500, s.groups.refT[g] = 300, s.groups.tauT[g] = 1;
        const auto x4 = [&](float w) { return make_float4(float(8 * u(rng)), float(9 * u(rng)), float(10 * u(rng)), w); };
        const auto v4 = [&](float w, double drift) { return make_float4(float(n01(rng) + drift), float(n01(rng) - drift), float(n01(rng) + 2 * drift), w); };
        for (int i = 0; i < ns; ++i)
        {
            const float m = i % 2 ? 12.011f : 1.008f;
            s.solTc.push_back(uint8_t(i % 3 ? 0 : 1)), s.solCom.push_back(uint8_t(i % 5 == 0 ? 2 : i % 5 == 1 ? 1 : 0)), s.solMass.push_back(m);
            s.solXQ.push_back(x4(0.1f * float(i))), s.solVM.push_back(v4(1.0f / m, 0.3 * s.solCom.back()));
        }
        for (int w = 0; w < nw; ++w)
        {
            s.wO.push_back(x4(1)), s.wH1.push_back(x4(2)), s.wH2.push_back(x4(3));
            s.vO.push_back(v4(4, 0.2)), s.vH1.push_back(v4(5, 0.2)), s.vH2.push_back(v4(6, 0.2));
        }
        const auto p  = AaCoupling::params(s);
        gmx5x::CouplingState cs = aaStartCoupling(s);
        // kinetic energies of the start, a second way
        double e[3] = {};
        for (int i = 0; i < ns; ++i) { const float4 v = s.solVM[size_t(i)]; e[s.solTc[size_t(i)]] += 0.5 * s.solMass[size_t(i)] * (double(v.x) * v.x + double(v.y) * v.y + double(v.z) * v.z); }
        for (int w = 0; w < nw; ++w) for (int a = 0; a < 3; ++a) { const float4 v = (a == 0 ? s.vO : a == 1 ? s.vH1 : s.vH2)[size_t(w)]; e[2] += 0.5 * (a ? s.water.mH : s.water.mO) * (double(v.x) * v.x + double(v.y) * v.y + double(v.z) * v.z); }
        double worst = 0;
        for (int g = 0; g < 3; ++g) worst = std::max(worst, off(e[g], cs.ekinh[g][0] + cs.ekinh[g][1] + cs.ekinh[g][2]) + off(cs.ekinhOld[g][1], cs.ekinh[g][1]));
        report("kinetic energies of the start velocities by group", worst, 1e-14);

        AaAccumulatorsV3 acc{};
        const auto momentum = [&](const std::vector<float4>* v, double (&c)[kMaxComGroups][4]) {
            std::memset(c, 0, sizeof(c));
            const auto add = [&](int g, const float4& a, double m) { c[g][0] += m * a.x, c[g][1] += m * a.y, c[g][2] += m * a.z, c[g][3] += m; };
            for (int i = 0; i < ns; ++i) add(s.solCom[size_t(i)], v[0][size_t(i)], s.solMass[size_t(i)]);
            for (int w = 0; w < nw; ++w) add(1, v[1][size_t(w)], s.water.mO), add(1, v[2][size_t(w)], s.water.mH), add(1, v[3][size_t(w)], s.water.mH);
        };
        std::vector<float4> v0[4] = { s.solVM, s.vO, s.vH1, s.vH2 };
        momentum(v0, acc.com);
        double before[kMaxComGroups][4];
        std::memcpy(before, acc.com, sizeof(before));
        for (int c = 0; c < 3; ++c) acc.base.virialForce[c] = -3000;
        for (int g = 0; g < 3; ++g) for (int c = 0; c < 6; ++c) cs.ekinAccum[g][c] = cs.ekinh[g][c];
        AaStepV3 k;
        k.energies = k.kinetic = k.pressure = k.stopCom = true;
        cs.currentStep = 20;
        AaBoxState box = s.box;
        AaMove     move{};
        AaCoupling::step(p, s.dispCorr, k, cs, acc, box, move);

        const auto up = [&](const auto& v) { using T = std::decay_t<decltype(v[0])>; T* d = nullptr; if (cudaMalloc(&d, v.size() * sizeof(T)) != cudaSuccess || cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) std::exit(3); return d; };
        const auto down = [&](const float4* d, int n) { std::vector<float4> v((size_t(n))); if (cudaMemcpy(v.data(), d, v.size() * 16, cudaMemcpyDeviceToHost) != cudaSuccess) std::exit(3); return v; };
        AaWaterArrays  W{};
        AaSoluteArrays S{};
        W.nWaters = nw, S.nSolute = ns;
        W.wO = up(s.wO), W.wH1 = up(s.wH1), W.wH2 = up(s.wH2), W.vO = up(s.vO), W.vH1 = up(s.vH1), W.vH2 = up(s.vH2), S.xq = up(s.solXQ), S.vm = up(s.solVM);
        AaGroupsDev groups;
        groups.d_com = up(s.solCom), groups.waterCom = 1;
        cudaStream_t stream;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return 3;
        AaCoupling::enqueueMove(W, S, groups, up(std::vector<AaMove>{ move }), stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) return 3;

        const std::vector<float4> x1[4] = { down(S.xq, ns), down(W.wO, nw), down(W.wH1, nw), down(W.wH2, nw) }, v1[4] = { down(S.vm, ns), down(W.vO, nw), down(W.vH1, nw), down(W.vH2, nw) };
        const std::vector<float4> x0[4] = { s.solXQ, s.wO, s.wH1, s.wH2 };
        double worstX = 0, worstV = 0;
        for (int a = 0; a < 4; ++a)
            for (size_t i = 0; i < x0[a].size(); ++i)
            {
                const float4 x = x0[a][i], y = x1[a][i], v = v0[a][i], w = v1[a][i];
                const int    g = a ? 1 : s.solCom[i];
                if (x.w != y.w || v.w != w.w) ++bad;
                worstX = std::max({ worstX, off(double(x.x) * cs.mu[0], y.x), off(double(x.y) * cs.mu[1], y.y), off(double(x.z) * cs.mu[2], y.z) });
                const auto want = [&](float vel, int d) { return (double(vel) - before[g][d] / before[g][3]) / cs.mu[d]; };
                worstV = std::max({ worstV, std::fabs(want(v.x, 0) - w.x), std::fabs(want(v.y, 1) - w.y), std::fabs(want(v.z, 2) - w.z) });
            }
        report("positions x mu", worstX, 1.2e-7);
        report("velocities (v - vcm) / mu, absolute in nm/ps", worstV, 6e-7);
        double left[kMaxComGroups][4], most = 0;
        momentum(v1, left);
        for (int g = 0; g < 3; ++g) for (int d = 0; d < 3; ++d) most = std::max(most, std::fabs(left[g][d]) / left[g][3]);
        report("velocity of the centre of mass that is left, 3 groups", most, 1e-7);
        report("box edge, volume and inverse of the new box", std::max({ off(double(s.box.box.z) * cs.mu[2], box.box.z), off(double(box.box.x) * box.box.y * box.box.z, box.volume), off(1.0 / box.box.y, box.invBox.y) }), 2e-7);
        for (const auto& c : acc.com) for (const double v : c) if (v != 0.0) ++bad; // cleared
        for (const auto& c : cs.ekinAccum) for (const double v : c) if (v != 0.0) ++bad;

        // ---- a wrong step number, a pressure that is no number, and one that is absurd: the box stays, the run stops
        const auto stops = [&](int64_t step, double virial, int flag, const char* what) {
            auto             c2 = cs;
            AaAccumulatorsV3 a2{};
            AaBoxState       b2 = s.box;
            AaMove           m2{};
            c2.currentStep = step;
            for (int d = 0; d < 3; ++d) a2.base.virialForce[d] = virial, c2.box[d] = d == 0 ? 8 : d == 1 ? 9 : 10;
            AaCoupling::step(p, s.dispCorr, k, c2, a2, b2, m2);
            const bool good = a2.base.overflowFlags == flag && b2.box.x == 8 && c2.box[2] == 10 && m2.mu.x == 1.0f && m2.invMu.z == 1.0f;
            std::printf("%s %s\n", good ? "ok  " : "FAIL", what);
            bad += !good;
        };
        stops(21, -3000, kFlagBoxChange, "a step number that is no coupling step stops the run");
        stops(20, NAN, kFlagNonFinite, "a pressure that is no number stops the run");
        stops(20, 1e12, kFlagBoxChange, "an absurd pressure stops the run");
        const auto refuses = [&](auto change, const char* what) {
            AaSystem q = s;
            change(q);
            try { AaCoupling::params(q); std::printf("FAIL %s\n", what), ++bad; } catch (const std::exception& x) { std::printf("ok   refused: %s\n", x.what()); }
        };
        refuses([](AaSystem& q) { q.groups.refT[1] = 310; }, "two temperatures");
        refuses([](AaSystem& q) { q.run.compress[1] = 1; }, "x and y differ");
        refuses([](AaSystem& q) { q.run.semiIsotropic = false; q.run.refP[2] = 0; }, "isotropic with another pressure along z");
        refuses([](AaSystem& q) { q.run.nPme = 2; q.run.nstpcouple = 5; }, "pressure step without PME");
        refuses([](AaSystem& q) { q.solCom[5] = 3; }, "a group that does not exist");
    }
    std::printf(bad ? "%d problems\n" : "all good\n", bad);
    return bad != 0;
}
