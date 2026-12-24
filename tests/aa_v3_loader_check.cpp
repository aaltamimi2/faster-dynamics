// KIRA's loader against systems that were read independently: the folders of `aa_v3_fp64_oracle.py export` hold one.tpr and what my own parser made
// of the topology (ORION). All parameters, then all forces and energies through the FP64 reference.
//   g++ -std=c++17 -O2 -Isrc -Itests tests/aa_v3_loader_check.cpp -o check -pthread && ./check FOLDER...
#include "aa_v3_reference.hpp"

#include "aa_v3_topology_loader.hpp"

#include <cstdio>
#include <set>

using namespace gmx5x::aa;
using namespace gmx5x::aa::v3;
using namespace gmx5x::aa::v3::ref;

static int  g_bad = 0, g_done = 0;
static void near(const std::string& what, double mine, double theirs, double relative, double absolute = 0.0)
{
    const bool ok = std::abs(mine - theirs) <= relative * std::max(std::abs(mine), std::abs(theirs)) + absolute;
    ++g_done, g_bad += !ok;
    if (!ok) std::printf("  FAIL %s: %.10g, loader %.10g\n", what.c_str(), mine, theirs);
}
static void same(const std::string& what, long long mine, long long theirs) { near(what, double(mine), double(theirs), 0.0); }

static void compare(const Folder& d, const AaSystem& a, const AaSystem& b, bool coupled)
{
    same("solute atoms", a.nSolute, b.nSolute), same("waters", a.nWaters, b.nWaters), same("sites", a.water.sites, b.water.sites);
    if (a.nSolute != b.nSolute || a.nWaters != b.nWaters) return;
    // run
    near("dt", a.run.dt, b.run.dt, 1e-12);
    near("rc", a.params.rc, b.params.rc, 0.0), near("rc2", a.params.rc2, b.params.rc2, 1e-7), near("beta", a.params.ewaldBeta, b.params.ewaldBeta, 1e-7);
    near("beta2", a.params.ewaldBeta2, b.params.ewaldBeta2, 2e-7), near("beta3", a.params.ewaldBeta3, b.params.ewaldBeta3, 3e-7);
    near("2 beta / sqrt(pi)", a.params.twoBetaOverSqrtPi, b.params.twoBetaOverSqrtPi, 1e-7), near("Ewald shift", a.params.ewaldShift, b.params.ewaldShift, 3e-6); // erfc(beta rc) at beta in FP64 here, in FP32 there
    near("fc", a.params.fc, b.params.fc, 1e-7);
    same("force switch", a.params.useForceSwitch, b.params.useForceSwitch);
    if (a.params.useForceSwitch) near("rvdw-switch", a.params.rvdwSwitch, b.params.rvdwSwitch, 1e-7);
    const float AaPhysicsParams::*shape[] = { &AaPhysicsParams::fsA6, &AaPhysicsParams::fsB6, &AaPhysicsParams::fsC6, &AaPhysicsParams::fsA12, &AaPhysicsParams::fsB12, &AaPhysicsParams::fsC12 };
    const char* shapes[] = { "fsA6", "fsB6", "fsC6", "fsA12", "fsB12", "fsC12" };
    for (int k = 0; k < 6; ++k)
    {
        if (a.params.useForceSwitch) near(shapes[k], a.params.*shape[k], b.params.*shape[k], 3e-7);
    }
    same("mesh x", a.params.pmeNx, b.params.pmeNx), same("mesh y", a.params.pmeNy, b.params.pmeNy), same("mesh z", a.params.pmeNz, b.params.pmeNz);
    near("self energy", a.params.ewaldSelfEnergy, b.params.ewaldSelfEnergy, 2e-7), near("total charge", a.totalCharge, b.totalCharge, 0.0, 2e-5), near("sum q^2", a.sumQ2, b.sumQ2, 1e-7);
    near("box x", a.box.box.x, b.box.box.x, 1e-7), near("box y", a.box.box.y, b.box.box.y, 1e-7), near("box z", a.box.box.z, b.box.box.z, 1e-7);
    // water
    const AaWaterModel &p = a.water, &q = b.water;
    same("LJ on H", p.ljOnH, q.ljOnH), near("M site", p.a, q.a, 1e-6), near("q0", p.q0, q.q0, 1e-7), near("qH", p.qH, q.qH, 1e-7), near("mO", p.mO, q.mO, 1e-7), near("mH", p.mH, q.mH, 1e-7);
    near("dOH", p.dOH, q.dOH, 1e-6), near("dHH", p.dHH, q.dHH, 1e-6), near("C6 OO", p.c6OO, q.c6OO, 1e-6), near("C12 OO", p.c12OO, q.c12OO, 1e-6);
    near("C6 OH", p.c6OH, q.c6OH, 1e-6), near("C12 OH", p.c12OH, q.c12OH, 1e-6), near("C6 HH", p.c6HH, q.c6HH, 1e-6), near("C12 HH", p.c12HH, q.c12HH, 1e-6);
    // tail correction at this volume, and at another one through the derivative
    const double V = double(a.box.box.x) * double(a.box.box.y) * double(a.box.box.z);
    near("tail energy", a.dispCorr.eConst + a.dispCorr.eInvV / V, b.dispCorr.eConst + b.dispCorr.eInvV / V, 1e-6), near("tail pressure", a.dispCorr.pInvV2, b.dispCorr.pInvV2, 1e-6);
    // atoms
    double m = 0.0, x = 0.0, v = 0.0, c6 = 0.0, c12 = 0.0, charge = 0.0, invMass = 0.0;
    int    order = 0, hydrogen = 0;
    for (size_t i = 0; i < size_t(a.nSolute); ++i)
    {
        m = std::max(m, std::abs(double(a.solMass[i]) - double(b.solMass[i]))), charge = std::max(charge, std::abs(double(a.solXQ[i].w) - double(b.solXQ[i].w)));
        x = std::max({ x, std::abs(double(a.solXQ[i].x) - double(b.solXQ[i].x)), std::abs(double(a.solXQ[i].y) - double(b.solXQ[i].y)), std::abs(double(a.solXQ[i].z) - double(b.solXQ[i].z)) });
        v = std::max({ v, std::abs(double(a.solVM[i].x) - double(b.solVM[i].x)), std::abs(double(a.solVM[i].y) - double(b.solVM[i].y)), std::abs(double(a.solVM[i].z) - double(b.solVM[i].z)) });
        invMass = std::max(invMass, std::abs(double(b.solVM[i].w) * double(b.solMass[i]) - 1.0));
        hydrogen += a.solHydrogen[i] != b.solHydrogen[i];
        for (size_t j = 0; j < size_t(a.nSolute); ++j)
        {
            const auto lj = [&](const AaSystem& s, const std::vector<float>& t) { return double(t[size_t(s.solType[i]) * size_t(s.nTypes) + size_t(s.solType[j])]); };
            c6 = std::max(c6, std::abs(lj(a, a.c6) - lj(b, b.c6)) / (std::abs(lj(a, a.c6)) + 1e-12)), c12 = std::max(c12, std::abs(lj(a, a.c12) - lj(b, b.c12)) / (std::abs(lj(a, a.c12)) + 1e-18));
        }
    }
    for (size_t w = 0; w < size_t(a.nWaters); ++w)
    {
        const std::pair<const float4*, const float4*> pairs[] = { { &a.wO[w], &b.wO[w] }, { &a.wH1[w], &b.wH1[w] }, { &a.wH2[w], &b.wH2[w] } };
        for (const auto& s : pairs) x = std::max({ x, std::abs(double(s.first->x) - double(s.second->x)), std::abs(double(s.first->y) - double(s.second->y)), std::abs(double(s.first->z) - double(s.second->z)) });
        const std::pair<const float4*, const float4*> speeds[] = { { &a.vO[w], &b.vO[w] }, { &a.vH1[w], &b.vH1[w] }, { &a.vH2[w], &b.vH2[w] } };
        for (const auto& s : speeds) v = std::max({ v, std::abs(double(s.first->x) - double(s.second->x)), std::abs(double(s.first->y) - double(s.second->y)), std::abs(double(s.first->z) - double(s.second->z)) });
    }
    for (size_t i = 0; i < a.inputAtom.size(); ++i) order += i >= b.inputAtom.size() || a.inputAtom[i] != b.inputAtom[i];
    near("masses", 0.0, m, 0.0, 1e-5), near("charges", 0.0, charge, 0.0, 1e-7), near("1 / mass", 0.0, invMass, 0.0, 2e-7), near("C6 of all solute pairs", 0.0, c6, 0.0, 1e-6), near("C12 of all solute pairs", 0.0, c12, 0.0, 1e-6);
    near("positions", 0.0, x, 0.0, 3e-7), near("velocities", 0.0, v, 0.0, 1e-6), same("order of the atoms", 0, order), same("hydrogens", 0, hydrogen), same("velocities in the file", 1, b.hasVelocities);
    same("exclusions", (long long)a.exclAtom.size(), (long long)b.exclAtom.size());
    same("exclusion lists", 1, a.exclStart == b.exclStart && a.exclAtom == b.exclAtom);
    same("constraints", (long long)a.constraints.size(), (long long)b.constraints.size());
    // Is a bond in the graph for ATLAS's units? Every constraint and bond of the topology once.
    std::set<std::pair<int, int>> ga, gb;
    for (const AaSystem* s : { &a, &b })
    {
        auto& g = s == &a ? ga : gb;
        for (const auto& k : s->bonds) g.insert(std::minmax(k.i, k.j));
        for (const auto& k : s->constraints) g.insert(std::minmax(k.i, k.j));
    }
    same("graph of the bonds", 1, ga == gb);
    if (!b.ljHalf.empty() && b.ljCombines)
    {
        double worst = 0.0;
        for (size_t i = 0; i < size_t(b.nTypes); ++i)
        {
            for (size_t j = 0; j < size_t(b.nTypes); ++j)
            {
                const double sg = double(b.ljHalf[i].x) + double(b.ljHalf[j].x), e4 = double(b.ljHalf[i].y) * double(b.ljHalf[j].y), s6 = std::pow(sg, 6);
                worst = std::max({ worst, std::abs(e4 * s6 - double(b.c6[i * size_t(b.nTypes) + j])) / (double(b.c6[i * size_t(b.nTypes) + j]) + 1e-12), std::abs(e4 * s6 * s6 - double(b.c12[i * size_t(b.nTypes) + j])) / (double(b.c12[i * size_t(b.nTypes) + j]) + 1e-16) });
            }
        }
        near("combination rule", 0.0, worst, 0.0, 1e-5);
    }
    // forces and energies at the same positions
    const Reference  A(a), B(b);
    const auto       at = A.startPositions();
    Terms            s, t;
    A.bonded(at, s), A.pairs(at, s, 2), A.mesh(at, s);
    B.bonded(at, t), B.pairs(at, t, 2), B.mesh(at, t);
    const auto worst = [](const std::vector<V3>& f, const std::vector<V3>& g) {
        double w = 0.0;
        for (size_t i = 0; i < f.size(); ++i) w = std::max(w, norm(f[i] - g[i]));
        return w;
    };
    near("bonded forces, kJ/mol/nm", 0.0, worst(s.bonded, t.bonded), 0.0, 5e-3), near("pair forces, kJ/mol/nm", 0.0, worst(s.pairs, t.pairs), 0.0, 5e-3), near("mesh forces, kJ/mol/nm", 0.0, worst(s.mesh, t.mesh), 0.0, 5e-3);
    for (int k = 0; k < kEnerCount; ++k) near("energy " + std::to_string(k), s.energy[k], t.energy[k], 3e-7, 1e-4);
    for (int k = 0; k < kExtraCount; ++k) near("extra energy " + std::to_string(k), s.extra[k], t.extra[k], 1e-6, 1e-4);
    if (!coupled) return;
    same("temperature groups", a.groups.nTc, b.groups.nTc), same("COM groups", a.groups.nCom, b.groups.nCom), same("water in T group", a.groups.waterTc, b.groups.waterTc);
    same("water in COM group", a.groups.waterCom, b.groups.waterCom);
    for (int g = 0; g < a.groups.nTc; ++g)
    {
        near("nrdf", a.groups.nrdf[g], b.groups.nrdf[g], 1e-6), near("ref-t", a.groups.refT[g], b.groups.refT[g], 1e-6), near("tau-t", a.groups.tauT[g], b.groups.tauT[g], 1e-6);
    }
    same("T groups of the solute", 1, a.solTc == b.solTc), same("COM groups of the solute", 1, a.solCom == b.solCom);
    const AaRun &f = a.run, &g = b.run;
    same("nsteps", f.nsteps, g.nsteps), same("nstcalcenergy", f.nstcalcenergy, g.nstcalcenergy), same("nstenergy", f.nstenergy, g.nstenergy), same("nstlog", f.nstlog, g.nstlog), same("nsttcouple", f.nsttcouple, g.nsttcouple);
    same("nstpcouple", f.nstpcouple, g.nstpcouple), same("nstcomm", f.nstcomm, g.nstcomm), same("ld-seed", f.ldSeed, g.ldSeed), same("barostat", f.pressureCoupling, g.pressureCoupling);
    same("semi-isotropic", f.semiIsotropic, g.semiIsotropic), near("tau-p", f.tauP, g.tauP, 1e-6);
    for (int k = 0; k < 3; ++k) near("ref-p", f.refP[k], g.refP[k], 1e-6), near("compressibility", f.compress[k], g.compress[k], 1e-6);
    (void)d;
}

int main(int argc, char** argv)
{
    for (int k = 1; k < argc; ++k)
    {
        const std::string folder = argv[k];
        for (const char* file : { "one.tpr", "npt_iso.tpr", "npt_semi.tpr" })
        {
            if (!std::ifstream(folder + "/" + file)) continue;
            const int before = g_done, bad = g_bad;
            Folder    d = readFolder(folder);
            const std::string name = file;
            if (name != "one.tpr") readCoupling(d, name.substr(4, name.size() - 8));
            try
            {
                compare(d, d.s, aaLoadTpr(folder + "/" + file), name != "one.tpr");
            }
            catch (const std::exception& e)
            {
                std::printf("  FAIL %s\n", e.what());
                ++g_bad;
            }
            std::printf("%s/%s: %d comparisons, %d wrong\n", folder.c_str(), file, g_done - before, g_bad - bad);
        }
    }
    std::printf(g_bad ? "FAIL\n" : "PASS\n");
    return g_bad != 0;
}
