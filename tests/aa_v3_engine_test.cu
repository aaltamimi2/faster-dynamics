// The whole step loop against double precision GROMACS (ORION): AaEngine with the kernels of all lanes, on the CPU emulator or on a GPU.
//   engine_test FOLDER one        one step from the start of the reference data
//   engine_test FOLDER npt KIND   two steps with two temperature groups, C-rescale and removal of COM motion at every step
//   engine_test FOLDER graphs N   N steps with thermostat, barostat and COM removal: captured graphs against single launches, bit for bit
//   engine_test FILE.tpr lists STEPS [HEAT]   compares the pair lists of every step with a search over all pairs in FP64: every pair within the cutoff once,
//                                             exclusions once, no pair nearer than its kernel allows. HEAT: factor for the start velocities
//   engine_test FILE.tpr copies X Y Z [fast]  X * Y * Z copies side by side, up to 2^21 atoms: forces, energies and virial against one copy in FP64; not `fast`:
//                                             the lists, too
//   engine_test FILE.tpr time STEPS [X Y Z]   speed;  profile STEPS [X Y Z]  time of every group of launches
// Build and run everything on the CPU: tests/aa_v3_engine_test.sh
#include "aa_v3_parts.cuh"
#include "aa_v3_reference.hpp"
#include "aa_v3_replicate.hpp"
#include "aa_v3_topology_loader.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

using namespace gmx5x::aa;
using namespace gmx5x::aa::v3;
using ref::V3;
using Engine = AaMd;

static int  g_bad = 0;
static void line(const char* what, double value, double limit)
{
    const bool ok = value <= limit;
    g_bad += !ok;
    std::printf("  %-58s %10.2e  (limit %.0e)%s\n", what, value, limit, ok ? "" : "  FAIL");
}
static double number(const std::string& json, const std::string& block, const std::string& name)
{
    const size_t b = json.find("\"" + block + "\": {"), e = json.find("\"" + name + "\": ", b);
    return b == std::string::npos || e == std::string::npos ? 0.0 : std::stod(json.substr(e + name.size() + 4));
}
#include "aa_v3_list_audit.cuh"

static int one(const std::string& folder)
{
    ref::Folder d = ref::readFolder(folder);
    AaSystem&   s = d.s;
    s.run.nsteps = 1, s.run.nstenergy = 1, s.run.nstlog = 0, s.groups.tauT[0] = -1.0, s.groups.nCom = 0;
    std::ifstream     in(folder + "/reference.json");
    const std::string json((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    Engine            e;
    e.allocate(s, aaThisCard(), { 1 });
    e.start();

    // step 0 in two halves, for the forces
    e.forcesOnly(0);
    e.copyState(0, 0, true, true);
    const AaFrame f = e.frame(0);
    e.finishStep(0);
    e.copyState(1, 1, true, false);
    const AaFrame g = e.frame(1);
    e.checkFlags();
    const auto records = e.records();
    if (records.size() != 1) { std::printf("  FAIL: %zu records\n", records.size()); return 1; }
    const AaThermo t = aaThermo(records[0], s, aaTotalMass(s));

    // files are in input order, like the frames; M sites have no force
    const size_t        atoms = f.x.size() / 3;
    const auto          read = [&](const char* name) {
        std::vector<double> v(3 * atoms, 0.0);
        std::ifstream       q(folder + "/" + name + ".f64", std::ios::binary);
        if (q) q.read(reinterpret_cast<char*>(v.data()), long(v.size() * 8));
        return v;
    };
    std::vector<double> want(3 * atoms, 0.0);
    for (const char* k : { "f_bond", "f_angle", "f_ub", "f_dih", "f_imp", "f_rb", "f_cmap", "f_p14", "f_pair", "f_mesh" })
    {
        const auto v = read(k);
        for (size_t n = 0; n < v.size(); ++n) want[n] += v[n];
    }
    const auto xn = read("x_next"), vn = read("v_next");
    double     df = 0.0, rms = 0.0, dx = 0.0, dv = 0.0;
    std::vector<char> isM(atoms, 0);
    if (s.water.sites == 4)
        for (int w = 0; w < s.nWaters; ++w) isM[size_t(s.inputAtom[size_t(s.nSolute) + 4 * size_t(w) + 3])] = 1;
    for (size_t a = 0; a < atoms; ++a)
    {
        double e2 = 0.0, r2 = 0.0;
        for (size_t c = 3 * a; c < 3 * a + 3; ++c)
        {
            e2 += (f.f[c] - want[c]) * (f.f[c] - want[c]), rms += want[c] * want[c];
            if (isM[a]) continue; // the files have no velocity for M and an old position
            double q = g.x[c] - xn[c];
            q -= double(g.box[c % 3]) * std::rint(q / double(g.box[c % 3]));
            r2 = std::max(r2, std::abs(q));
            dv = std::max(dv, std::abs(g.v[c] - vn[c]));
        }
        df = std::max(df, std::sqrt(e2)), dx = std::max(dx, r2);
    }
    rms = std::sqrt(rms / double(atoms));
    std::printf("%s, one step\n", folder.c_str());
    line("force error / rms force, FP64 positions of the file", df / rms, 1e-3); // rounding of the positions times the stiffest bonds
    {
        const ref::Reference R(s);
        const auto           x = R.startPositions();
        ref::Terms           q;
        R.bonded(x, q), R.pairs(x, q), R.mesh(x, q);
        double worst = 0.0;
        for (size_t i = 0; i < x.size(); ++i)
        {
            const size_t w = i < size_t(s.nSolute) ? 0 : (i - size_t(s.nSolute)) / 3, k = i < size_t(s.nSolute) ? i : size_t(s.nSolute) + size_t(s.water.sites) * w + (i - size_t(s.nSolute)) % 3;
            const size_t a = 3 * size_t(s.inputAtom[k]);
            const V3     sum = q.bonded[i] + q.pairs[i] + q.mesh[i];
            worst = std::max(worst, ref::norm(V3{ f.f[a], f.f[a + 1], f.f[a + 2] } - sum));
        }
        line("force error / rms force, the same FP32 positions", worst / rms, 2e-5);
    }
    line("largest error of a position after the step, nm", dx, 2e-6);
    line("largest error of a velocity after the step, nm/ps", dv, 5e-4);
    const struct { const char* name; double mine; } terms[] = {
        { "Bond", t.bond }, { "Angle", t.angle }, { "U-B", t.ureyBradley }, { "Proper Dih.", t.properDih }, { "Ryckaert-Bell.", t.ryckaert }, { "Per. Imp. Dih.", t.periodicImproper },
        { "Improper Dih.", t.improper }, { "CMAP Dih.", t.cmap }, { "LJ-14", t.lj14 }, { "Coulomb-14", t.coulomb14 }, { "LJ (SR)", t.ljSr }, { "Disper. corr.", t.dispCorr },
        { "Coulomb (SR)", t.coulombSr }, { "Coul. recip.", t.coulRecip }, { "Potential", t.potential } };
    const double E = std::abs(number(json, "energy", "Potential"));
    for (const auto& q : terms) line(q.name, std::abs(q.mine - number(json, "energy", q.name)) / E, 2e-6);
    std::printf("    kinetic %.6f  pressure %.4f  temperature %.4f  conserved %.6f\n", t.kinetic, t.pressure, t.temperature, t.conserved);
    return g_bad != 0;
}

static int npt(const std::string& folder, const std::string& kind)
{
    ref::Folder d = ref::readFolder(folder);
    ref::readCoupling(d, kind);
    const AaSystem& s = d.s;
    Engine          e;
    e.allocate(s, aaThisCard(), { 1 });
    e.start();
    std::printf("%s, two coupled steps (%s)\n", folder.c_str(), kind.c_str());
    const size_t      atoms = s.inputAtom.size();
    std::vector<char> isM(atoms, 0);
    if (s.water.sites == 4)
        for (int w = 0; w < s.nWaters; ++w) isM[size_t(s.inputAtom[size_t(s.nSolute) + 4 * size_t(w) + 3])] = 1;
    for (int n = 1; n <= 2; ++n)
    {
        e.run(n - 1, n);
        e.copyState(0, n, true, false);
        const AaFrame       g = e.frame(0);
        std::vector<double> x(3 * atoms), v(3 * atoms);
        std::ifstream(folder + "/npt_" + kind + "_x" + std::to_string(n) + ".f64", std::ios::binary).read(reinterpret_cast<char*>(x.data()), long(x.size() * 8));
        std::ifstream(folder + "/npt_" + kind + "_v" + std::to_string(n) + ".f64", std::ios::binary).read(reinterpret_cast<char*>(v.data()), long(v.size() * 8));
        double dx = 0.0, dv = 0.0, db = 0.0;
        for (size_t c = 0; c < x.size(); ++c)
        {
            if (isM[c / 3]) continue;
            const double L = g.box[c % 3], q = g.x[c] - x[c];
            dx = std::max(dx, std::abs(q - L * std::rint(q / L))), dv = std::max(dv, std::abs(g.v[c] - v[c]));
        }
        for (size_t c = 0; c < 3; ++c) db = std::max(db, std::abs(g.box[c] - d.rows("npt_box")[size_t(n)][c]));
        const std::string at = "step " + std::to_string(n) + ": ";
        line((at + "largest error of a position, nm").c_str(), dx, 2e-6);
        line((at + "largest error of a velocity, nm/ps").c_str(), dv, 1e-3);
        line((at + "largest error of a box edge, nm").c_str(), db, 5e-7);
    }
    e.run(2, 3);
    e.checkFlags();
    const auto records = e.records();
    if (records.size() != 3) { std::printf("  FAIL: %zu records\n", records.size()); return 1; }
    for (size_t n = 0; n < 3; ++n)
    {
        const AaThermo t = aaThermo(records[n], s, aaTotalMass(s));
        const auto&    w = d.rows("npt_energies")[n];
        const double   mine[] = { t.potential, t.kinetic, t.conserved, t.temperature, t.presDC, t.pressure, t.box[0], t.box[1], t.box[2], t.density, t.vir[0], t.vir[1], t.vir[2], t.vir[3], t.vir[4], t.vir[5],
                                  t.pres[0], t.pres[1], t.pres[2], t.pres[3], t.pres[4], t.pres[5], t.groupT[0], t.groupT[1] };
        const char*    names[] = { "potential energy", "kinetic energy", "conserved energy", "temperature", "tail pressure", "pressure", "box x", "box y", "box z", "density", "virial xx", "virial yy", "virial zz",
                                   "virial xy", "virial xz", "virial yz", "pressure xx", "pressure yy", "pressure zz", "pressure xy", "pressure xz", "pressure yz", "temperature of group 0", "temperature of group 1" };
        const double   limit[] = { 0.05, 0.05, 0.1, 5e-3, 1e-3, 0.5, 5e-7, 5e-7, 5e-7, 5e-3, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1e-2, 1e-2 };
        for (size_t k = 0; k < 24; ++k)
        {
            const std::string what = "step " + std::to_string(n) + ": " + names[k] + " " + std::to_string(w[k]);
            line(what.c_str(), std::abs(mine[k] - w[k]), limit[k]);
        }
    }
    return g_bad != 0;
}

static int graphs(const std::string& folder, int n)
{
    ref::Folder d = ref::readFolder(folder);
    AaSystem&   s = d.s;
    s.run.nsteps = n - 1, s.run.nstenergy = 20, s.run.nstlog = 0, s.run.nsttcouple = 10, s.run.nstpcouple = 10, s.run.nstcomm = 20, s.run.ldSeed = 2026;
    s.run.pressureCoupling = true;
    s.groups.tauT[0] = 0.5;
    std::vector<AaFrame>                 frames;
    std::vector<std::vector<AaRecordV3>> records;
    std::vector<gmx5x::CouplingState>    states;
    for (int turn = 0; turn < 2; ++turn)
    {
        Engine e;
        e.capture = turn == 0;
        e.allocate(s, aaThisCard(), { 20 });
        e.start();
        e.run(0, n);
        e.copyState(0, n, true, false);
        frames.push_back(e.frame(0)), records.push_back(e.records()), states.push_back(e.coupling());
        e.checkFlags();
        if (turn == 0) std::printf("%s, %d steps: segments of up to %d steps, %zu graphs\n", folder.c_str(), n, e.schedule().segmentBase(), e.graphs());
    }
    const bool same = frames[0].x == frames[1].x && frames[0].v == frames[1].v && records[0].size() == records[1].size()
                   && std::memcmp(records[0].data(), records[1].data(), records[0].size() * sizeof(AaRecordV3)) == 0 && std::memcmp(&states[0], &states[1], sizeof(states[0])) == 0;
    line("graphs and single launches differ (0 = same bits)", same ? 0.0 : 1.0, 0.0);
    line("step counter", std::abs(double(states[0].currentStep - n)), 0.0);
    double first = 0.0;
    for (const auto& r : records[0])
    {
        const AaThermo t = aaThermo(r, s, aaTotalMass(s));
        if (&r == &records[0][0]) first = t.conserved;
        std::printf("    step %4lld  E %.4f  T %.3f  p %.2f bar  conserved %.4f  box %.6f\n", (long long)t.step, t.potential, t.temperature, t.pressure, t.conserved, t.box[0]);
    }
    const AaThermo last = aaThermo(records[0].back(), s, aaTotalMass(s));
    // no limit: after the energy minimisation the error of leap-frog grows from almost nothing to its usual size, about 0.015 per atom
    std::printf("    conserved energy: %+.2e kJ/mol per atom since the start\n", (last.conserved - first) / double(s.nSolute + 3 * s.nWaters));
    return g_bad != 0;
}

int main(int argc, char** argv)
{
    if (argc < 3) return 2;
    try
    {
        const std::string what = argv[2];
        const auto        number = [&](int n, int other) { return argc > n ? std::atoi(argv[n]) : other; };
        const int         bad  = what == "one"                  ? one(argv[1])
                               : what == "npt" && argc > 3    ? npt(argv[1], argv[3])
                               : what == "graphs"             ? graphs(argv[1], number(3, 60))
                               : what == "lists"              ? lists(argv[1], number(3, 20), argc > 4 ? std::atof(argv[4]) : 1.0)
                               : what == "copies" && argc > 5 ? copies(argv[1], number(3, 1), number(4, 1), number(5, 1), argc < 7)
                               : what == "profile"            ? profile(argv[1], number(3, 500), number(4, 1), number(5, 1), number(6, 1))
                               : what == "time"               ? timing(argv[1], number(3, 1000), number(4, 1), number(5, 1), number(6, 1))
                                                              : throw std::runtime_error("no test " + what);
        std::printf(bad ? "FAIL\n" : "PASS\n");
        return bad;
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
