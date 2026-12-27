// The whole step loop against double precision GROMACS (ORION): AaEngine with the kernels of all lanes, on the CPU emulator or on a GPU.
//   engine_test FOLDER one        one step from the start of the reference data
//   engine_test FILE.tpr overlaps  one step with molecules on top of each other: huge forces, too, are right to FP32
//   engine_test FOLDER npt KIND   two steps with two temperature groups, C-rescale and removal of COM motion at every step
//   engine_test FOLDER graphs N   N steps with thermostat, barostat and COM removal: captured graphs against single launches. Bit for bit on the CPU. A card adds
//                                 forces in the order in which its threads come, so there the graphs may differ from single launches as much as two runs with
//                                 single launches differ from each other
//   engine_test FILE.tpr lists STEPS [HEAT [VX VY VZ]]   compares the pair lists of every step with a search over all pairs in FP64: every pair within the
//                                             cutoff once, exclusions once, no pair nearer than its kernel allows. HEAT: factor for the start velocities;
//                                             VX VY VZ: so many nm of vacuum, for slabs and droplets
//   engine_test FILE.tpr copies X Y Z [fast]  X * Y * Z copies side by side, up to 2^21 atoms: forces, energies and virial against one copy in FP64; not `fast`:
//                                             the lists, too
//   engine_test FILE.tpr inside    forces of plain steps with the mesh inside the launch of the pair forces against the mesh by itself. Bit for bit on the CPU
//   engine_test FILE.tpr time STEPS [X Y Z]   speed;  profile STEPS [X Y Z]  time of every group of launches
//   engine_test FILE.tpr energies STEPS EVERY nve|nvt|npt [WARM]   is the energy conserved? After WARM steps as the file has them.
//   engine_test FILE.tpr fill REBUILDS [STEPS]  how full the buffers of the pair lists get while the bricks change; STEPS between two rebuilds, 0: no atom moves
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

    // the kernel for the virial without energies, if there is one; its numbers are compared below
    AaFrame          fv;
    AaAccumulatorsV3 av{};
    if (Engine::virialKernel)
    {
        e.forcesOnly(0, true);
        e.copyState(0, 0, false, true);
        fv = e.frame(0), av = e.accumulators();
        e.clearForces();
    }
    // step 0 in two halves, for the forces
    e.forcesOnly(0);
    e.copyState(0, 0, true, true);
    const AaFrame          f = e.frame(0);
    const AaAccumulatorsV3 a0 = e.accumulators();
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
    if (Engine::virialKernel)
    {
        double worst = 0.0, p = 0.0;
        for (size_t c = 0; c < f.f.size(); ++c) worst = std::max(worst, std::abs(double(fv.f[c]) - double(f.f[c])));
        for (int c = 0; c < 6; ++c) p = std::max(p, std::abs(av.base.virialForce[c] - a0.base.virialForce[c]) * 2.0 * 16.6053907 / (double(f.box[0]) * f.box[1] * f.box[2]));
        line("virial without energies: force against the other kernel / rms force", worst / rms, 2e-5);
        line("virial without energies: any element, as a pressure in bar", p, 0.1);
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

// Atoms on top of each other, as in a structure before its minimization: forces that the integers of the pair kernel can't hold. All of its variants against FP64.
static int overlaps(const std::string& file)
{
    AaSystem          s = aaLoadTpr(file);
    const double      distance[] = { 0.05, 0.08, 0.1, 0.12, 0.14, 0.16, 0.17, 0.18, 0.19, 0.2, 0.22, 0.24 };
    const int         many = int(std::size(distance));
    std::vector<int>  ions;
    std::vector<char> taken(size_t(s.nWaters), 0);
    for (int a = 0; a < s.nSolute; ++a)
        if (s.exclStart[size_t(a)] == s.exclStart[size_t(a) + 1]) ions.push_back(a);
    // from p to a place at the k-th distance from q, every time in another direction
    const auto way = [&](int k, const float4& p, const float4& q) {
        const double z = std::sin(1.7 * k + 0.3), r = std::sqrt(1.0 - z * z), l = distance[k % many];
        return make_float3(float(q.x + l * r * std::cos(2.4 * k) - p.x), float(q.y + l * r * std::sin(2.4 * k) - p.y), float(q.z + l * z - p.z));
    };
    const auto move = [](float4& p, const float3& by) { p.x += by.x, p.y += by.y, p.z += by.z; };
    const auto water = [&](int k, const float4& to) {
        size_t w = size_t(k * 37 + 5) % size_t(s.nWaters);
        while (taken[w]) w = (w + 1) % size_t(s.nWaters);
        const float3 by = way(k, s.wO[w], to);
        taken[w] = 1, move(s.wO[w], by), move(s.wH1[w], by), move(s.wH2[w], by);
    };
    int pairs = 0;
    for (int k = 0; k < 2 * many && s.nWaters > 8 * many; ++k, ++pairs)
    {
        const size_t other = size_t(s.nWaters / 2 + 41 * k) % size_t(s.nWaters);
        taken[other] = 1, water(k, s.wO[other]);
    }
    for (int k = 0; k < many && s.nSolute > 0 && s.nWaters > 8 * many; ++k, ++pairs) water(100 + k, s.solXQ[size_t(k) * size_t(s.nSolute - int(ions.size())) / size_t(many)]);
    for (int k = 0; k < std::min(many, int(ions.size())); ++k, ++pairs)
    {
        float4&      ion = s.solXQ[size_t(ions[size_t(k)])];
        const float3 by  = way(k, ion, s.solXQ[(size_t(k) * size_t(s.nSolute - int(ions.size())) + 7) / size_t(many)]);
        move(ion, by);
    }
    aaPrepareStart(s);
    s.run.nsteps = 10, s.run.nstenergy = s.run.nstcalcenergy = s.run.nstlog = 10;

    const ref::Reference R(s);
    const auto           x = R.startPositions();
    ref::Terms           q;
    R.bonded(x, q), R.pairs(x, q), R.mesh(x, q);
    std::vector<double> size;
    for (size_t i = 0; i < x.size(); ++i) size.push_back(ref::norm(q.bonded[i] + q.pairs[i] + q.mesh[i]));
    std::sort(size.begin(), size.end());
    const double usual = size[size.size() / 2], largest = size.back();
    std::printf("%s, %d pairs of molecules on top of each other (%zu ions): largest force %.1e, median %.0f, %zu atoms above 16384 kJ/mol/nm\n", file.c_str(), pairs, ions.size(), largest, usual,
                size_t(size.end() - std::upper_bound(size.begin(), size.end(), 16384.0)));

    Engine e;
    e.allocate(s, aaThisCard(), {});
    e.start();
    const struct { const char* name; int step; bool virial; } kinds[] = { { "forces alone", 1, false }, { "with the virial", 1, true }, { "with energies", 0, false } };
    for (const auto& kind : kinds)
    {
        if (kind.virial && !Engine::virialKernel) continue;
        e.forcesOnly(kind.step, kind.virial);
        e.copyState(0, kind.step, false, true);
        const AaFrame          f = e.frame(0);
        const AaAccumulatorsV3 a = e.accumulators();
        e.checkFlags();
        e.clearForces();
        double worst = 0.0, most = 0.0, off = 0.0;
        for (size_t i = 0; i < x.size(); ++i)
        {
            const size_t ns = size_t(s.nSolute), w = i < ns ? 0 : (i - ns) / 3, k = i < ns ? i : ns + size_t(s.water.sites) * w + (i - ns) % 3, c = 3 * size_t(s.inputAtom[k]);
            const V3     want = q.bonded[i] + q.pairs[i] + q.mesh[i];
            worst = std::max(worst, ref::norm(V3{ f.f[c], f.f[c + 1], f.f[c + 2] } - want) / std::max(usual, ref::norm(want)));
        }
        line((std::string(kind.name) + ": force error of an atom / its force").c_str(), worst, 1e-4);
        if (kind.step && !kind.virial) continue;
        for (int c = 0; c < 6; ++c) most = std::max(most, std::abs(q.virialForce[c])), off = std::max(off, std::abs(a.base.virialForce[c] - q.virialForce[c]));
        line((std::string(kind.name) + ": virial element / the largest").c_str(), off / most, 3e-5);
        if (!kind.step) line("with energies: Lennard-Jones", std::abs(a.base.energy[kEnerLjSr] / q.energy[kEnerLjSr] - 1.0), 3e-5);
    }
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
    for (int turn = 0; turn < 3; ++turn)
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
    const auto same = [&](int a, int b) {
        return frames[a].x == frames[b].x && frames[a].v == frames[b].v && records[a].size() == records[b].size()
            && std::memcmp(records[a].data(), records[b].data(), records[a].size() * sizeof(AaRecordV3)) == 0 && std::memcmp(&states[a], &states[b], sizeof(states[a])) == 0;
    };
    const auto rms = [&](const std::vector<float>& a, const std::vector<float>& b, bool positions) {
        double sum = 0.0;
        for (size_t k = 0; k < a.size(); ++k)
        {
            double d = double(a[k]) - double(b[k]);
            if (positions) d -= std::round(d / frames[0].box[k % 3]) * frames[0].box[k % 3];
            sum += d * d;
        }
        return std::sqrt(sum / double(a.size()));
    };
    if (same(1, 2)) line("graphs and single launches differ (0 = same bits)", same(0, 1) ? 0.0 : 1.0, 0.0);
    else
    {
        // The last bits depend on the order of additions. Energy records show the first steps, before the runs drift apart; x and v show all of them.
        const double dx = rms(frames[1].x, frames[2].x, true), dv = rms(frames[1].v, frames[2].v, false);
        std::printf("  two runs with single launches differ by %.2e nm and %.2e nm/ps rms\n", dx, dv);
        line("difference of the graphs' positions, in units of that", std::max(rms(frames[0].x, frames[1].x, true), rms(frames[0].x, frames[2].x, true)) / dx, 3.0);
        line("difference of the graphs' velocities, in units of that", std::max(rms(frames[0].v, frames[1].v, false), rms(frames[0].v, frames[2].v, false)) / dv, 3.0);
        line("the control itself, nm/ps (more than rounding: something else is wrong)", dv, 1e-4);
        double potential = 0.0;
        for (size_t r = 0; r < records[0].size() && r < records[1].size(); ++r)
            potential = std::max(potential, std::abs(aaThermo(records[0][r], s, aaTotalMass(s)).potential - aaThermo(records[1][r], s, aaTotalMass(s)).potential));
        line("potential energy of any record, kJ/mol", potential, 0.1);
        line("number of records", std::abs(double(records[0].size()) - double(records[1].size())), 0.0);
    }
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

static int inside(const char* file)
{
    const AaSystem s = aaLoadTpr(file);
    AaMd           e;
    e.allocate(s, aaThisCard(), {});
    e.start();
    const bool in = e.meshIsInside(AaStepV3{});
    if (!in && s.inputAtom.size() > 25000)
    {
        std::printf("  the mesh needs more shared memory than the pair forces have on this card: it keeps a launch of its own, nothing to compare\n");
        return 0;
    }
    line("0: plain steps have the mesh inside", in ? 0.0 : 1.0, 0.0);
    AaFrame f[3];
    for (int way = 0; way < 3; ++way) // by itself, inside, by itself
    {
        e.joint = way == 1;
        for (int i = 0; i < 3; ++i) // does a step leave everything as the next one needs it?
        {
            e.clearForces();
            e.plainForces(1);
        }
        e.copyState(0, 1, false, true);
        f[way] = e.frame(0);
    }
    e.checkFlags();
    double sum = 0.0, worst[3] = {};
    for (size_t i = 0; i < f[0].f.size(); ++i)
    {
        sum += double(f[0].f[i]) * double(f[0].f[i]);
        for (int way = 1; way < 3; ++way) worst[way] = std::max(worst[way], std::abs(double(f[way].f[i]) - double(f[0].f[i])));
    }
    const double rms = std::sqrt(3.0 * sum / double(f[0].f.size()));
    line("largest difference of a force, relative to the rms force", worst[1] / rms, 5e-6);
    line("the same between two runs with the mesh by itself", worst[2] / rms, 5e-6);
    return g_bad != 0;
}

int main(int argc, char** argv)
{
    if (argc < 3) return 2;
    try
    {
        const std::string what = argv[2];
        const auto        number = [&](int n, int other) { return argc > n ? std::atoi(argv[n]) : other; };
        const auto        real = [&](int n) { return argc > n ? std::atof(argv[n]) : 0.0; };
        const int         bad  = what == "one"                  ? one(argv[1])
                               : what == "overlaps"           ? overlaps(argv[1])
                               : what == "npt" && argc > 3    ? npt(argv[1], argv[3])
                               : what == "graphs"             ? graphs(argv[1], number(3, 60))
                               : what == "inside"             ? inside(argv[1])
                               : what == "lists"              ? lists(argv[1], number(3, 20), argc > 4 ? std::atof(argv[4]) : 1.0, { real(5), real(6), real(7) })
                               : what == "copies" && argc > 5 ? copies(argv[1], number(3, 1), number(4, 1), number(5, 1), argc < 7)
                               : what == "profile"            ? profile(argv[1], number(3, 500), number(4, 1), number(5, 1), number(6, 1))
                               : what == "energies" && argc > 5 ? energies(argv[1], number(3, 1000), number(4, 100), argv[5], number(6, 0))
                               : what == "fill"               ? fill(argv[1], number(3, 5), number(4, 0))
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
