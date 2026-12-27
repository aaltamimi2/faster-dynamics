// AA-v3: from the files of a run to an AaSystem (KIRA). Host only.
//
//   AaSystem s = aaLoadTpr("md.tpr");                           a GROMACS run input file, 2020 to 2026
//   AaSystem s = aaLoadTop({ "topol.top", "conf.gro", "md.mdp" });   the files that grompp reads, see aa_v3_top_reader.hpp
//   AaSystem s = aaBuildSystem(raw);                            from a RawSystem, whoever filled it
//   aaWriteJson(s, out);                                        everything as JSON, for comparisons
//
// Atoms get their canonical numbers here: everything that isn't water in input order, then the waters. A molecule type is checked once and
// copied by offset. What the engine can't run ends in an exception with the reason; nothing is dropped or changed silently.
#ifndef GMX5X_AA_V3_TOPOLOGY_LOADER_HPP
#define GMX5X_AA_V3_TOPOLOGY_LOADER_HPP

#include "aa_v3_raw_topology.hpp"
#include "aa_v3_top_reader.hpp"
#include "aa_v3_tpr_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <ostream>

namespace gmx5x
{
namespace aa
{
namespace v3
{

constexpr double kBarPerPressureUnit = 1.66053906660e-27 / (1e5 * 1e-9 * 1e-12 * 1e-12); // GROMACS's c_presfac: kJ/mol/nm^3 -> bar

// ------------------------------------------------------------------------------------------------------- tail correction
// What the cutoff leaves out of -C6 / r^6 when g(r) = 1: energy per pair density (enerDiff), constant shift inside the cutoff (shift) and
// virial. The formulas are those of mdlib/dispersioncorrection.cpp, with an integral in place of its table for the switched range.
struct AaTail
{
    double enerDiff = 0.0, shift = 0.0, virDiff = 0.0;
};
inline AaTail aaTailOfSix(LjCutoff kind, double rs, double rc)
{
    constexpr double pi = 3.14159265358979323846;
    AaTail           t;
    if (kind != LjCutoff::ForceSwitch) rs = rc;
    const double rs3 = rs * rs * rs;
    if (kind != LjCutoff::None)
    {
        double a = 0.0, b = 0.0, c = std::pow(rc, -6);
        if (kind == LjCutoff::ForceSwitch) computeForceSwitchConstants(rs, rc, 6, a, b, c);
        // -1/r^6 becomes -(1/r^6 - shift) below rs, plus a switched part up to rc
        const auto v  = [&](double r) { const double x = r - rs; return -(std::pow(r, -6) - a / 3.0 * x * x * x - b / 4.0 * x * x * x * x - c); };
        const auto dv = [&](double r) { const double x = r - rs; return 6.0 * std::pow(r, -7) + a * x * x + b * x * x * x; };
        t.shift       = -1.0 / (rs3 * rs3) - v(rs);
        t.enerDiff += 4.0 * pi * t.shift * rs3 / 3.0;
        const int    n = 2000; // Simpson
        const double h = (rc - rs) / n;
        double       e = 0.0, w = 0.0;
        for (int k = 0; k <= n && h > 0.0; ++k)
        {
            const double r = rs + k * h, f = (k == 0 || k == n ? 1.0 : k % 2 ? 4.0 : 2.0) * h / 3.0;
            e += f * v(r) * r * r, w += f * dv(r) * r * r * r;
        }
        t.enerDiff -= 4.0 * pi * e;
        t.virDiff -= 4.0 * pi * w;
    }
    t.enerDiff -= 4.0 * pi / (3.0 * rs3);
    t.virDiff += 8.0 * pi / rs3;
    t.virDiff *= 0.5; // GROMACS's virial
    return t;
}

inline AaDispCorr aaDispersionCorrection(const RawSystem& s)
{
    AaDispCorr d;
    if (s.run.dispCorr == DispCorr::No) return d;
    const size_t         n = size_t(s.nTypes);
    std::vector<int64_t> count(n, 0);
    int64_t              atoms = 0;
    for (const RawBlock& b : s.blocks)
        for (const RawAtom& a : s.molecules[b.molecule].atoms) count[a.type] += b.count, atoms += b.count;
    double  sum   = 0.0;
    int64_t pairs = 0;
    for (size_t i = 0; i < n; ++i)
    {
        for (size_t j = i; j < n; ++j)
        {
            const int64_t p = i == j ? count[i] * (count[i] - 1) / 2 : count[i] * count[j];
            sum += double(p) * s.c6[i * n + j], pairs += p;
        }
    }
    for (const RawBlock& b : s.blocks)
    {
        const RawMolecule& m = s.molecules[b.molecule];
        for (size_t i = 0; i < m.atoms.size(); ++i)
            for (int j : m.excluded[i])
                if (size_t(j) > i) sum -= double(b.count) * s.c6[size_t(m.atoms[i].type) * n + m.atoms[j].type], pairs -= b.count;
    }
    if (pairs <= 0) return d;
    const double c6 = sum / double(pairs), N = double(atoms);
    const AaTail t  = aaTailOfSix(s.run.lj, s.run.rvdwSwitch, s.run.rc);
    d.eConst        = -0.5 * N * c6 * t.shift;
    d.eInvV         = 0.5 * N * N * c6 * t.enerDiff;
    if (s.run.dispCorr == DispCorr::EnerPres) d.pInvV2 = -N * N * c6 * t.virDiff / 3.0 * kBarPerPressureUnit;
    return d;
}

// --------------------------------------------------------------------------------------------------------------- waters
// Some topologies write the rigid triangle of a water as three constraints, often together with an angle or Urey-Bradley term that is at rest in it.
// Such a molecule becomes one with SETTLE and without that term: the motion is the same. False (and nothing changed) for all other molecules.
inline bool aaSettleFromConstraints(RawMolecule& m)
{
    const size_t n = m.atoms.size();
    if ((n != 3 && n != 4) || !m[Term::Settle].empty() || m[Term::Constraint].size() + m[Term::ConstraintNc].size() != 3) return false;
    double mass = 0.0, d[4] = { 0.0, 0.0, 0.0, 0.0 }; // d[i + j]: length between atoms i and j of O 0, H 1, H 2
    for (const RawAtom& a : m.atoms) mass += a.mass;
    if (std::abs(mass - 18.0153) > 0.05 || m.atoms[0].mass < 2.0 * m.atoms[1].mass) return false;
    for (Term t : { Term::Constraint, Term::ConstraintNc })
        for (const RawTerm& c : m[t])
        {
            if (c.atom[0] == c.atom[1] || c.atom[0] > 2 || c.atom[1] > 2 || d[c.atom[0] + c.atom[1]] != 0.0) return false;
            d[c.atom[0] + c.atom[1]] = c.p[0];
        }
    if (d[1] != d[2] || !(d[1] > 0.0) || !(d[3] > 0.0) || !(d[3] < 2.0 * d[1])) return false;
    for (const auto& e : m.excluded)
        if (e.size() != n - 1) return false;
    const double angle = 2.0 * std::asin(d[3] / (2.0 * d[1]));
    double       energy = 0.0; // kJ/mol of one molecule, constant
    for (Term t : { Term::Angle, Term::UreyBradley })
        for (const RawTerm& a : m[t])
        {
            if (a.atom[1] != 0 || a.atom[0] + a.atom[2] != 3) return false;
            const double off = angle - a.p[0] * 3.14159265358979323846 / 180.0;
            energy += 0.5 * a.p[1] * off * off;
            if (t == Term::UreyBradley) energy += 0.5 * a.p[3] * (d[3] - a.p[2]) * (d[3] - a.p[2]);
        }
    if (energy > 1e-5) return false; // it would be missing in the total energy
    for (Term t : { Term::Constraint, Term::ConstraintNc, Term::Angle, Term::UreyBradley }) m.terms[int(t)].clear();
    RawTerm settle{};
    settle.atom[0] = 0, settle.atom[1] = 1, settle.atom[2] = 2, settle.p[0] = d[1], settle.p[1] = d[3];
    m.terms[int(Term::Settle)].push_back(settle);
    return true;
}

inline bool aaIsWater(const RawMolecule& m)
{
    if (m[Term::Settle].empty()) return false;
    const auto   needs = [&](bool ok, const char* what) { aaNeed(ok, "water " + m.name + " " + what); };
    const size_t n     = m.atoms.size();
    needs(m[Term::Settle].size() == 1 && (n == 3 || n == 4), "has SETTLE but isn't one molecule of 3 or 4 sites");
    const auto& settle = m[Term::Settle][0].atom;
    needs(settle[0] == 0 && settle[1] == 1 && settle[2] == 2, "has to have the order O, H, H and then the M site");
    for (int t = 0; t < int(Term::Count); ++t) needs(Term(t) == Term::Settle || Term(t) == Term::VSite3 || m.terms[t].empty(), "has bonded terms or restraints besides SETTLE");
    const RawAtom &o = m.atoms[0], &h = m.atoms[1], &g = m.atoms[2];
    needs(!o.site && !h.site && !g.site && o.mass > 0.0 && h.mass > 0.0, "needs masses on O and H");
    needs(h.mass == g.mass && h.charge == g.charge && h.type == g.type, "has two different hydrogens");
    needs(m[Term::VSite3].size() == (n == 4 ? 1u : 0u), "has a fourth atom that isn't an M site");
    if (n == 4)
    {
        const RawTerm& v = m[Term::VSite3][0];
        needs(m.atoms[3].site && m.atoms[3].mass == 0.0 && v.atom[0] == 3 && v.atom[1] == 0 && v.atom[2] + v.atom[3] == 3 && v.p[0] == v.p[1], "has an M site off its axis");
        needs(o.charge == 0.0, "has charges on O and on M");
    }
    for (size_t i = 0; i < n; ++i) needs(m.excluded[i].size() == n - 1, "has interactions inside the molecule that aren't excluded");
    return true;
}

// ------------------------------------------------------------------------------------------------------------ constraints
// Do all groups of coupled constraints look like an atom with its hydrogens?
inline int32_t aaConstraintKind(const AaSystem& s)
{
    if (s.constraints.empty()) return kNoConstraints;
    std::vector<int32_t> degree(s.nSolute, 0);
    for (const AaConstraint& c : s.constraints) ++degree[c.i], ++degree[c.j];
    for (const AaConstraint& c : s.constraints)
    {
        const bool leafI = degree[c.i] == 1 && s.solHydrogen[c.i], leafJ = degree[c.j] == 1 && s.solHydrogen[c.j];
        if (!leafI && !leafJ) return kAllBonds;
    }
    return kHBonds;
}

// ---------------------------------------------------------------------------------------------------------------- physics
inline AaPhysicsParams aaPhysics(const RawRun& r, const AaWaterModel& w, double totalCharge, double sumQ2)
{
    AaPhysicsParams p{};
    const float     beta = solveEwaldBetaGmxFloat(r.rc, r.ewaldRtol);
    const double    b = double(beta), fc = kOne4PiEps0 / r.epsilonR;
    p.dt = float(r.run.dt), p.rc = float(r.rc), p.rc2 = float(r.rc * r.rc);
    p.useForceSwitch = r.lj == LjCutoff::ForceSwitch;
    p.rvdwSwitch     = float(p.useForceSwitch ? r.rvdwSwitch : r.rc);
    p.ewaldBeta = beta, p.ewaldBeta2 = float(b * b), p.ewaldBeta3 = float(b * b * b);
    p.twoBetaOverSqrtPi = float(kTwoOverSqPi * b);
    p.ewaldShift        = r.coulombShift ? float(std::erfc(b * r.rc) / r.rc) : 0.0f;
    p.fc                = float(fc);
    double a6 = 0.0, b6 = 0.0, c6 = 0.0, a12 = 0.0, b12 = 0.0, c12 = 0.0;
    if (r.lj == LjCutoff::ForceSwitch)
    {
        computeForceSwitchConstants(r.rvdwSwitch, r.rc, 6, a6, b6, c6);
        computeForceSwitchConstants(r.rvdwSwitch, r.rc, 12, a12, b12, c12);
    }
    else if (r.lj == LjCutoff::Shift) c6 = std::pow(r.rc, -6), c12 = std::pow(r.rc, -12);
    p.fsA6 = float(a6), p.fsB6 = float(b6), p.fsC6 = float(c6), p.fsA12 = float(a12), p.fsB12 = float(b12), p.fsC12 = float(c12);
    const double qO = w.sites == 4 ? 0.0 : double(w.q0), qH = double(w.qH);
    p.qO = float(qO), p.qH = float(qH), p.fcQOO = float(fc * qO * qO), p.fcQOH = float(fc * qO * qH), p.fcQHH = float(fc * qH * qH);
    p.mO = w.mO, p.mH = w.mH, p.invMO = w.mO > 0.0f ? float(1.0 / double(w.mO)) : 0.0f, p.invMH = w.mH > 0.0f ? float(1.0 / double(w.mH)) : 0.0f;
    p.dOH = w.dOH, p.dHH = w.dHH, p.c6OO = w.c6OO, p.c12OO = w.c12OO;
    p.rOO_cut = float(r.rc + 2.0 * std::max(double(w.dOH), 0.105) + 0.005), p.rOO_cut2 = p.rOO_cut * p.rOO_cut;
    p.pmeNx = r.mesh[0], p.pmeNy = r.mesh[1], p.pmeNz = r.mesh[2], p.pmeOrder = 4;
    p.ewaldSelfEnergy = -fc * b * kInvSqrtPi * sumQ2;
    p.totalCharge     = float(totalCharge);
    p.fudgeLJ         = 1.0f; // 1-4 pairs have their final C6 and C12
    p.track           = int(PhysicsTrack::TrackA_ExactStockPme);
    return p;
}

// ------------------------------------------------------------------------------------------------------------ the system
inline AaSystem aaBuildSystem(const RawSystem& raw)
{
    AaSystem      s;
    const RawRun& run   = raw.run;
    const int64_t total = raw.atoms();
    aaNeed(total > 0, "no atoms");
    aaNeed(total <= kMaxAtoms, std::to_string(total) + " atoms, at most " + std::to_string(kMaxAtoms) + " are possible");
    aaNeed(int64_t(raw.x.size()) == total && (raw.v.empty() || int64_t(raw.v.size()) == total),
           "the topology has " + std::to_string(total) + " atoms, the positions " + std::to_string(raw.x.size()));
    s.tilt   = { float(raw.tilt[0]), float(raw.tilt[1]), float(raw.tilt[2]) };
    for (int d = 0; d < 3; ++d)
    {
        const std::string edge = s.tilt.any() ? std::string(1, "abc"[d]) + "xyz"[d] + " of the box, " + std::to_string(raw.box[d]) + " nm," : "a box edge of " + std::to_string(raw.box[d]) + " nm";
        aaNeed(raw.box[d] > 2.0 * run.rc, edge + " is shorter than twice the cutoff");
        aaNeed(std::abs(raw.tilt[d]) < 0.501, "the box is too skewed: b and c may lean over by at most half an edge (gmx editconf writes such boxes)");
    }
    for (int n : run.mesh) aaNeed(n > 0, "no PME mesh is given");
    // the pair forces have a polynomial for beta * rc up to 3.46; the margin is for the FP32 number in a .tpr
    aaNeed(run.ewaldRtol > 0.999e-6, "ewald-rtol is below 1e-6; there the forces would get less exact, not more (the default is 1e-5)");
    aaNeed(run.run.dt > 0.0, "the time step isn't positive");
    s.run    = run.run;
    s.groups = run.groups;
    s.box    = makeAaBoxState(float(raw.box[0]), float(raw.box[1]), float(raw.box[2]));

    // ---- which molecules are waters, and is it one model
    std::vector<char>        isWater(raw.molecules.size(), 0);
    std::vector<RawMolecule> settled(raw.molecules.size()); // waters with three constraints, as SETTLE
    for (size_t k = 0; k < settled.size(); ++k)
    {
        if (raw.molecules[k].atoms.size() > 4) continue;
        settled[k] = raw.molecules[k];
        if (!aaSettleFromConstraints(settled[k])) settled[k].atoms.clear();
    }
    const auto molecule = [&](size_t k) -> const RawMolecule& { return settled[k].atoms.empty() ? raw.molecules[k] : settled[k]; };
    const RawMolecule* water = nullptr;
    for (const RawBlock& b : raw.blocks)
    {
        const RawMolecule& m = molecule(b.molecule);
        if (b.count == 0 || !(isWater[b.molecule] = aaIsWater(m))) continue;
        if (water)
        {
            bool same = water->atoms.size() == m.atoms.size() && water->terms[int(Term::Settle)][0].p == m[Term::Settle][0].p;
            for (size_t k = 0; same && k < m.atoms.size(); ++k)
                same = m.atoms[k].type == water->atoms[k].type && m.atoms[k].mass == water->atoms[k].mass && m.atoms[k].charge == water->atoms[k].charge;
            if (same && m.atoms.size() == 4) same = water->terms[int(Term::VSite3)][0].p == m[Term::VSite3][0].p;
            aaNeed(same, "two water models: " + water->name + " and " + m.name);
        }
        water = &m;
    }

    // ---- atom types in use
    const size_t         nRaw = size_t(raw.nTypes);
    std::vector<int32_t> typeOf(nRaw, -1);
    for (const RawBlock& b : raw.blocks)
    {
        if (b.count == 0) continue;
        for (const RawAtom& a : raw.molecules[b.molecule].atoms)
            if (!a.site) typeOf[a.type] = 0;
    }
    std::vector<size_t> rawType;
    for (size_t t = 0; t < nRaw; ++t)
    {
        if (typeOf[t] < 0) continue;
        typeOf[t] = int32_t(rawType.size());
        rawType.push_back(t);
        s.typeNames.push_back(raw.typeNames[t]);
    }
    s.nTypes = int32_t(rawType.size());
    aaNeed(s.nTypes <= kMaxAtomTypes, std::to_string(s.nTypes) + " atom types in use, at most " + std::to_string(kMaxAtomTypes) + " are possible");
    for (size_t a : rawType)
    {
        for (size_t b : rawType)
        {
            const double six = raw.c6[a * nRaw + b], twelve = raw.c12[a * nRaw + b];
            aaNeed(six == raw.c6[b * nRaw + a] && twelve == raw.c12[b * nRaw + a], "the Lennard-Jones table isn't symmetric");
            s.c6.push_back(float(six)), s.c12.push_back(float(twelve));
        }
    }
    // sigma and epsilon of the types, and whether the Lorentz-Berthelot rule gives every pair
    s.ljCombines = true;
    std::vector<std::array<double, 2>> half;
    for (size_t a : rawType)
    {
        const double six = raw.c6[a * nRaw + a], twelve = raw.c12[a * nRaw + a];
        if (six > 0.0 && twelve > 0.0) half.push_back({ 0.5 * std::pow(twelve / six, 1.0 / 6.0), six / std::sqrt(twelve) }); // 2 sqrt(eps) = C6 / sqrt(C12)
        else half.push_back({ 0.0, 0.0 }), s.ljCombines = s.ljCombines && six == 0.0 && twelve == 0.0;
        s.ljHalf.push_back(make_float2(float(half.back()[0]), float(half.back()[1])));
    }
    for (size_t a = 0; a < rawType.size(); ++a)
    {
        for (size_t b = 0; b < rawType.size(); ++b)
        {
            const double sigma6 = std::pow(half[a][0] + half[b][0], 6), e4 = half[a][1] * half[b][1];
            const double six = raw.c6[rawType[a] * nRaw + rawType[b]], twelve = raw.c12[rawType[a] * nRaw + rawType[b]];
            if (std::fabs(e4 * sigma6 - six) > 1e-5 * std::fabs(six) || std::fabs(e4 * sigma6 * sigma6 - twelve) > 1e-5 * std::fabs(twelve)) s.ljCombines = false;
        }
    }

    // ---- the water model
    if (water)
    {
        AaWaterModel&  w = s.water;
        const RawAtom &o = water->atoms[0], &h = water->atoms[1];
        w.sites = int32_t(water->atoms.size());
        w.typeO = typeOf[o.type], w.typeH = typeOf[h.type];
        w.mO = float(o.mass), w.mH = float(h.mass);
        w.q0 = float(w.sites == 4 ? water->atoms[3].charge : o.charge), w.qH = float(h.charge);
        w.dOH = float((*water)[Term::Settle][0].p[0]), w.dHH = float((*water)[Term::Settle][0].p[1]);
        aaNeed(w.dOH > 0.0f && w.dHH > 0.0f && w.dHH < 2.0f * w.dOH, "the distances of the water's SETTLE don't form a triangle");
        const size_t n = size_t(s.nTypes);
        for (size_t t = 0; t < n; ++t)
            if (s.c6[size_t(w.typeH) * n + t] != 0.0f || s.c12[size_t(w.typeH) * n + t] != 0.0f) w.ljOnH = 1;
        w.c6OO = s.c6[size_t(w.typeO) * n + w.typeO], w.c12OO = s.c12[size_t(w.typeO) * n + w.typeO];
        if (w.ljOnH)
        {
            w.c6OH = s.c6[size_t(w.typeO) * n + w.typeH], w.c12OH = s.c12[size_t(w.typeO) * n + w.typeH];
            w.c6HH = s.c6[size_t(w.typeH) * n + w.typeH], w.c12HH = s.c12[size_t(w.typeH) * n + w.typeH];
        }
        if (w.sites == 4)
        {
            w.a            = float((*water)[Term::VSite3][0].p[0]);
            const size_t m = size_t(water->atoms[3].type);
            for (size_t t : rawType) aaNeed(raw.c6[m * nRaw + t] == 0.0 && raw.c12[m * nRaw + t] == 0.0, "the M site of the water has Lennard-Jones interactions");
        }
    }

    // ---- sizes
    int64_t nSolute = 0, nWaters = 0;
    for (const RawBlock& b : raw.blocks)
    {
        if (isWater[b.molecule]) nWaters += b.count;
        else nSolute += int64_t(b.count) * int64_t(raw.molecules[b.molecule].atoms.size());
    }
    s.nSolute = int32_t(nSolute), s.nWaters = int32_t(nWaters);
    const size_t sites = size_t(s.water.sites);
    s.inputAtom.assign(size_t(nSolute) + (water ? sites : 0) * size_t(nWaters), -1);
    for (auto* v : { &s.solXQ, &s.solVM }) v->reserve(size_t(nSolute));
    for (auto* v : { &s.wO, &s.wH1, &s.wH2, &s.vO, &s.vH1, &s.vH2 }) v->reserve(size_t(nWaters));
    s.exclStart.reserve(size_t(nSolute) + 1);
    s.exclStart.push_back(0);
    s.moleculeStart.push_back(0);

    // ---- molecule by molecule
    constexpr double rad = 3.14159265358979323846 / 180.0;
    const double     fc  = kOne4PiEps0 / run.epsilonR;
    const auto       pos = [&](int64_t a, float w) { const auto& x = raw.x[size_t(a)]; return make_float4(float(x[0]), float(x[1]), float(x[2]), w); };
    const auto       vel = [&](int64_t a, float w) {
        if (raw.v.empty()) return make_float4(0.0f, 0.0f, 0.0f, w);
        const auto& v = raw.v[size_t(a)];
        return make_float4(float(v[0]), float(v[1]), float(v[2]), w);
    };
    const auto beside = [&](int64_t a, int64_t o) { // the image of a that lies nearest to o
        std::array<double, 3> x = raw.x[size_t(a)];
        for (size_t d = 3; d-- > 0;)
        {
            const double k = std::rint((x[d] - raw.x[size_t(o)][d]) / raw.box[d]);
            x[d] -= k * raw.box[d];
            if (d == 2) x[1] -= k * raw.tilt[2] * raw.box[1], x[0] -= k * raw.tilt[1] * raw.box[0];
            if (d == 1) x[0] -= k * raw.tilt[0] * raw.box[0];
        }
        return make_float4(float(x[0]), float(x[1]), float(x[2]), 0.0f);
    };
    const auto tcOf  = [&](int64_t a) { return run.tc.empty() ? uint8_t(0) : run.tc[size_t(a)]; };
    const auto comOf = [&](int64_t a) { return run.groups.nCom == 0 || run.com.empty() ? uint8_t(0) : run.com[size_t(a)]; }; // comm-mode = none: only refcoord-scaling needs the groups
    double     charge = 0.0;
    int64_t    input  = 0; // first input atom of the molecule
    bool       anyWater = false;
    for (const RawBlock& block : raw.blocks)
    {
        const RawMolecule& m = molecule(block.molecule);
        const size_t       n = m.atoms.size();
        if (block.count == 0) continue;
        double q = 0.0, q2 = 0.0;
        for (const RawAtom& a : m.atoms) q += a.charge, q2 += a.charge * a.charge;
        charge += q * block.count, s.sumQ2 += q2 * block.count;

        if (isWater[block.molecule])
        {
            for (int c = 0; c < block.count; ++c, input += int64_t(n))
            {
                const size_t w = s.wO.size();
                if (!anyWater) anyWater = true, s.groups.waterTc = tcOf(input), s.groups.waterCom = comOf(input);
                for (int k = 0; k < 3; ++k)
                    aaNeed(tcOf(input + k) == s.groups.waterTc && comOf(input + k) == s.groups.waterCom, "waters in different temperature or COM groups");
                s.wO.push_back(pos(input, 0.0f)), s.wH1.push_back(beside(input + 1, input)), s.wH2.push_back(beside(input + 2, input));
                s.vO.push_back(vel(input, 0.0f)), s.vH1.push_back(vel(input + 1, 0.0f)), s.vH2.push_back(vel(input + 2, 0.0f));
                for (size_t k = 0; k < n; ++k) s.inputAtom[size_t(nSolute) + sites * w + k] = int32_t(input + int64_t(k));
            }
            continue;
        }

        // checks once per molecule type
        for (size_t i = 0; i < n; ++i)
        {
            const RawAtom& a = m.atoms[i];
            const auto     where = [&]() { return "atom " + std::to_string(i + 1) + " (" + a.name + ") of " + m.name; };
            aaNeed(!a.site, where() + " is a virtual site; only the M site of a water is possible");
            aaNeed(a.mass > 0.0, where() + " has no mass");
            aaNeed(m.excluded[i].size() <= size_t(kMaxExclusions), where() + " has " + std::to_string(m.excluded[i].size()) + " excluded partners, at most " + std::to_string(kMaxExclusions) + " are possible");
        }
        aaNeed(m[Term::VSite3].empty() && m[Term::Settle].empty(), "virtual sites or SETTLE in " + m.name);
        const bool restrained = !m[Term::PosRes].empty();
        aaNeed(!restrained || block.posresX.size() == n * size_t(block.count), "the reference positions of " + m.name + " are incomplete");
        aaNeed(!restrained || run.posresReference != 2 || !run.posresCom.empty(), "position restraints with refcoord-scaling = com without a centre");

        for (int c = 0; c < block.count; ++c, input += int64_t(n))
        {
            const int32_t at = int32_t(s.solXQ.size());
            for (size_t i = 0; i < n; ++i)
            {
                const RawAtom& a = m.atoms[i];
                s.inputAtom[size_t(at) + i] = int32_t(input + int64_t(i));
                s.solXQ.push_back(pos(input + int64_t(i), float(a.charge)));
                s.solVM.push_back(vel(input + int64_t(i), float(1.0 / double(float(a.mass)))));
                s.solMass.push_back(float(a.mass));
                s.solType.push_back(typeOf[a.type]);
                s.solTc.push_back(tcOf(input + int64_t(i)));
                s.solCom.push_back(comOf(input + int64_t(i)));
                aaNeed(run.groups.nCom == 0 || s.solCom.back() != 255, "atoms outside of all comm-grps");
                const size_t letter = a.name.find_first_not_of("0123456789");
                s.solHydrogen.push_back(a.element > 0 ? a.element == 1 : a.mass < 4.5 && letter != std::string::npos && (a.name[letter] == 'H' || a.name[letter] == 'h'));
                for (int j : m.excluded[i]) s.exclAtom.push_back(at + j);
                s.exclStart.push_back(int32_t(s.exclAtom.size()));
            }
            s.moleculeStart.push_back(at + int32_t(n));

            const auto f = [](double v) { return float(v); };
            for (const RawTerm& t : m[Term::Bond]) s.bonds.push_back({ at + t.atom[0], at + t.atom[1], f(t.p[0]), f(t.p[1]) });
            for (const RawTerm& t : m[Term::Angle]) s.angles.push_back({ at + t.atom[0], at + t.atom[1], at + t.atom[2], f(t.p[0] * rad), f(t.p[1]) });
            for (const RawTerm& t : m[Term::UreyBradley])
                s.ureyBradleys.push_back({ at + t.atom[0], at + t.atom[1], at + t.atom[2], f(t.p[0] * rad), f(t.p[1]), f(t.p[2]), f(t.p[3]) });
            for (const Term kind : { Term::Proper, Term::PerImproper })
                for (const RawTerm& t : m[kind])
                    s.dihedrals.push_back({ at + t.atom[0], at + t.atom[1], at + t.atom[2], at + t.atom[3], f(t.p[0] * rad), f(t.p[1]), int(t.p[2]), kind == Term::PerImproper });
            for (const Term kind : { Term::Ryckaert, Term::Fourier })
                for (const RawTerm& t : m[kind])
                    s.ryckaerts.push_back({ at + t.atom[0], at + t.atom[1], at + t.atom[2], at + t.atom[3], { f(t.p[0]), f(t.p[1]), f(t.p[2]), f(t.p[3]), f(t.p[4]), f(t.p[5]) } });
            s.nFourier += int32_t(m[Term::Fourier].size());
            for (const RawTerm& t : m[Term::HarmImproper]) s.impropers.push_back({ at + t.atom[0], at + t.atom[1], at + t.atom[2], at + t.atom[3], f(t.p[0] * rad), f(t.p[1]) });
            for (const RawTerm& t : m[Term::Cmap])
            {
                aaNeed(t.p[0] >= 0.0 && t.p[0] < double(raw.cmapTables.size()), "a CMAP term of " + m.name + " has no table");
                s.cmaps.push_back({ { at + t.atom[0], at + t.atom[1], at + t.atom[2], at + t.atom[3], at + t.atom[4] }, int(t.p[0]) });
            }
            for (const RawTerm& t : m[Term::Pair14])
                s.pairs14.push_back({ at + t.atom[0], at + t.atom[1], f(t.p[0]), f(t.p[1]), f(raw.fudgeQQ * fc * m.atoms[t.atom[0]].charge * m.atoms[t.atom[1]].charge) });
            for (const RawTerm& t : m[Term::Pair14Q]) s.pairs14.push_back({ at + t.atom[0], at + t.atom[1], f(t.p[3]), f(t.p[4]), f(t.p[0] * fc * t.p[1] * t.p[2]) });
            for (const Term kind : { Term::Constraint, Term::ConstraintNc })
                for (const RawTerm& t : m[kind])
                {
                    aaNeed(t.p[0] > 0.0, "a constraint of " + m.name + " has length 0");
                    s.constraints.push_back({ at + t.atom[0], at + t.atom[1], f(t.p[0]) });
                }
            for (const RawTerm& t : m[Term::PosRes])
            {
                const auto& x0 = block.posresX[size_t(c) * n + size_t(t.atom[0])];
                AaPosRes    p{ at + t.atom[0], { f(x0[0]), f(x0[1]), f(x0[2]) }, { f(t.p[0]), f(t.p[1]), f(t.p[2]) } };
                if (run.posresReference == 1) std::swap(p.x0, p.frac); // nothing of the reference stays where it is
                if (run.posresReference == 2)
                {
                    const auto& centre = run.posresCentre(run.com.empty() ? 0 : run.com[size_t(input) + size_t(t.atom[0])]);
                    for (size_t d = 0; d < 3; ++d) p.frac[d] = f(centre[d]);
                }
                s.posres.push_back(p);
            }
            for (const RawTerm& t : m[Term::DihRes])
                if (t.p[2] != 0.0) s.dihres.push_back({ at + t.atom[0], at + t.atom[1], at + t.atom[2], at + t.atom[3], f(t.p[0] * rad), f(t.p[1] * rad), f(t.p[2]) });
        }
    }
    aaNeed(s.exclAtom.size() < size_t(std::numeric_limits<int32_t>::max()), "too many exclusions");
    for (const auto& table : raw.cmapTables) aaAppendCmapCells(table, s.cmapCells);
    for (const auto& v : raw.v) s.hasVelocities = s.hasVelocities || v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0;

    // Charges of a .tpr are rounded, so their sum misses an integer by a little; a neutral system is meant to be neutral.
    s.totalCharge        = std::fabs(charge - std::rint(charge)) < 1e-3 ? std::rint(charge) + 0.0 : charge;
    s.params             = aaPhysics(run, s.water, s.totalCharge, s.sumQ2);
    s.params.nAtomTypes  = s.nTypes;
    s.params.owTypeIdx   = s.water.typeO;
    s.params.fudgeQQ     = float(raw.fudgeQQ);
    s.dispCorr           = aaDispersionCorrection(raw);
    s.run.constraintKind = aaConstraintKind(s);
    // GROMACS's default 4/1 is too coarse for 4 fs: the energy it loses heats the molecules
    if (s.run.dt > 0.003001 && !s.constraints.empty() && (s.run.lincsOrder < 6 || s.run.lincsIter < 2))
    {
        const auto text = [&]() { return "lincs-order " + std::to_string(s.run.lincsOrder) + ", lincs-iter " + std::to_string(s.run.lincsIter); };
        const std::string given = text();
        s.run.lincsOrder = std::max(s.run.lincsOrder, 6), s.run.lincsIter = std::max(s.run.lincsIter, 2);
        s.notes.push_back(text() + " are used instead of " + given + ", because the time step is longer than 3 fs");
    }
    return s;
}

inline AaSystem aaLoadTpr(const std::string& path) { return aaBuildSystem(tpr::read(path)); }
inline AaSystem aaLoadTop(const TopInput& in)
{
    std::vector<std::string> notes;
    AaSystem                 s = aaBuildSystem(top::read(in, notes));
    s.notes.insert(s.notes.begin(), notes.begin(), notes.end());
    return s;
}

// ----------------------------------------------------------------------------------------------------------------- JSON
// One object with a member for each member of AaSystem; an array of terms becomes an array of arrays in the order of the struct's members.
class AaJson
{
public:
    explicit AaJson(std::ostream& out) : out_(out) { out_ << "{"; }
    void end() { out_ << "\n}\n"; }
    void key(const char* name)
    {
        out_ << (first_ ? "\n" : ",\n") << "\"" << name << "\": ";
        first_ = false;
    }
    AaJson& operator<<(double v)
    {
        char b[40];
        std::snprintf(b, sizeof(b), "%.17g", v);
        out_ << b;
        return *this;
    }
    AaJson& operator<<(float v)
    {
        char b[32];
        std::snprintf(b, sizeof(b), "%.9g", double(v));
        out_ << b;
        return *this;
    }
    template<class T, std::enable_if_t<std::is_integral<T>::value, int> = 0>
    AaJson& operator<<(T v) { out_ << int64_t(v); return *this; }
    AaJson& operator<<(const std::string& v)
    {
        out_ << '"';
        for (char c : v)
        {
            if (c == '"' || c == '\\') out_ << '\\' << c;
            else if (static_cast<unsigned char>(c) < 32) out_ << ' ';
            else out_ << c;
        }
        out_ << '"';
        return *this;
    }
    template<class... T>
    void row(const T&... v) // [a, b, c]
    {
        out_ << "[";
        bool one = true;
        ((out_ << (one ? "" : ", "), one = false, *this << v), ...);
        out_ << "]";
    }
    template<class V, class F>
    void list(const char* name, const V& v, F&& each) // name: [ each element ]
    {
        key(name);
        out_ << "[";
        for (size_t k = 0; k < v.size(); ++k) out_ << (k ? ",\n " : ""), each(v[k]);
        out_ << "]";
    }
    template<class V>
    void list(const char* name, const V& v) { list(name, v, [&](const auto& e) { *this << e; }); }
    template<class T>
    void value(const char* name, const T& v) { key(name), *this << v; }

private:
    std::ostream& out_;
    bool          first_ = true;
};

inline void aaWriteJson(const AaSystem& s, std::ostream& out)
{
    AaJson      j(out);
    const auto& r = s.run;
    const auto& p = s.params;
    const auto& w = s.water;
    j.value("contractVersion", kContractVersion);
    j.value("nSolute", s.nSolute), j.value("nWaters", s.nWaters), j.value("sites", w.sites);
    j.key("box"), j.row(s.box.box.x, s.box.box.y, s.box.box.z);
    if (s.tilt.any()) j.key("tilt"), j.row(s.tilt.xy, s.tilt.xz, s.tilt.yz);
    j.value("nsteps", r.nsteps), j.value("initStep", r.initStep), j.value("ldSeed", r.ldSeed), j.value("dt", r.dt), j.value("initTime", r.initTime);
    j.value("nstlist", r.nstlist), j.value("nstcalcenergy", r.nstcalcenergy), j.value("nstenergy", r.nstenergy), j.value("nstlog", r.nstlog);
    j.value("nsttcouple", r.nsttcouple), j.value("nstpcouple", r.nstpcouple), j.value("nstcomm", r.nstcomm), j.value("nstxout", r.nstxout);
    j.value("nstvout", r.nstvout), j.value("nstfout", r.nstfout), j.value("nstxoutCompressed", r.nstxoutCompressed), j.value("xtcPrecision", r.xtcPrecision);
    j.value("nPme", r.nPme), j.value("constraintKind", r.constraintKind), j.value("lincsOrder", r.lincsOrder), j.value("lincsIter", r.lincsIter);
    j.value("lincsWarnAngle", r.lincsWarnAngle), j.value("pressureCoupling", r.pressureCoupling), j.value("semiIsotropic", r.semiIsotropic);
    j.value("tauP", r.tauP), j.key("refP"), j.row(r.refP[0], r.refP[1], r.refP[2]), j.key("compress"), j.row(r.compress[0], r.compress[1], r.compress[2]);
    j.value("rlist", r.rlist), j.value("verletBufferTol", r.verletBufferTol), j.value("continuation", r.continuation);
    j.value("rc", p.rc), j.value("rvdwSwitch", p.rvdwSwitch), j.value("useForceSwitch", p.useForceSwitch), j.value("ewaldBeta", p.ewaldBeta);
    j.value("ewaldShift", p.ewaldShift), j.value("fc", p.fc), j.key("mesh"), j.row(p.pmeNx, p.pmeNy, p.pmeNz);
    j.value("ewaldSelfEnergy", p.ewaldSelfEnergy), j.value("totalCharge", s.totalCharge), j.value("sumQ2", s.sumQ2);
    j.key("water"), j.row(w.sites, w.ljOnH, w.a, w.q0, w.qH, w.mO, w.mH, w.dOH, w.dHH, w.c6OO, w.c12OO, w.c6OH, w.c12OH, w.c6HH, w.c12HH, w.typeO, w.typeH);
    j.key("dispCorr"), j.row(s.dispCorr.eConst, s.dispCorr.eInvV, s.dispCorr.pInvV2);
    j.value("nTc", s.groups.nTc), j.value("nCom", s.groups.nCom), j.value("waterTc", s.groups.waterTc), j.value("waterCom", s.groups.waterCom);
    std::vector<int> group(size_t(s.groups.nTc));
    std::iota(group.begin(), group.end(), 0);
    j.list("groups", group, [&](int g) { j.row(s.groups.nrdf[g], s.groups.refT[g], s.groups.tauT[g]); });
    const auto four = [&](const float4& v) { j.row(v.x, v.y, v.z, v.w); };
    j.list("solXQ", s.solXQ, four), j.list("solVM", s.solVM, four), j.list("solMass", s.solMass), j.list("solType", s.solType);
    j.list("solTc", s.solTc), j.list("solCom", s.solCom), j.list("solHydrogen", s.solHydrogen), j.list("moleculeStart", s.moleculeStart);
    j.value("nTypes", s.nTypes), j.list("typeNames", s.typeNames), j.list("c6", s.c6), j.list("c12", s.c12);
    j.list("ljHalf", s.ljHalf, [&](const float2& v) { j.row(v.x, v.y); }), j.value("ljCombines", s.ljCombines);
    j.list("exclStart", s.exclStart), j.list("exclAtom", s.exclAtom);
    j.list("bonds", s.bonds, [&](const AaHarmBond& t) { j.row(t.i, t.j, t.r0, t.kb); });
    j.list("angles", s.angles, [&](const AaHarmAngle& t) { j.row(t.i, t.j, t.k, t.th0Rad, t.kt); });
    j.list("ureyBradleys", s.ureyBradleys, [&](const AaUreyBradley& t) { j.row(t.i, t.j, t.k, t.th0Rad, t.kt, t.r13, t.kub); });
    j.list("dihedrals", s.dihedrals, [&](const AaPeriodicDih& t) { j.row(t.i, t.j, t.k, t.l, t.phi0Rad, t.kd, t.mult, t.isImproper); });
    j.list("ryckaerts", s.ryckaerts, [&](const AaRyckaertBellemans& t) { j.row(t.i, t.j, t.k, t.l, t.c[0], t.c[1], t.c[2], t.c[3], t.c[4], t.c[5]); }), j.value("nFourier", s.nFourier);
    j.list("impropers", s.impropers, [&](const AaHarmImproper& t) { j.row(t.i, t.j, t.k, t.l, t.xi0Rad, t.kxi); });
    j.list("cmaps", s.cmaps, [&](const AaCmap& t) { j.row(t.a[0], t.a[1], t.a[2], t.a[3], t.a[4], t.table); });
    j.list("cmapCells", s.cmapCells, [&](const AaCmapCell& t) {
        j.row(t.c[0], t.c[1], t.c[2], t.c[3], t.c[4], t.c[5], t.c[6], t.c[7], t.c[8], t.c[9], t.c[10], t.c[11], t.c[12], t.c[13], t.c[14], t.c[15]);
    });
    j.list("pairs14", s.pairs14, [&](const AaPair14& t) { j.row(t.i, t.j, t.c6_14, t.c12_14, t.qq_14); });
    j.list("constraints", s.constraints, [&](const AaConstraint& t) { j.row(t.i, t.j, t.r0); });
    j.list("posres", s.posres, [&](const AaPosRes& t) { j.row(t.i, t.x0[0], t.x0[1], t.x0[2], t.k[0], t.k[1], t.k[2], t.frac[0], t.frac[1], t.frac[2]); });
    j.list("dihres", s.dihres, [&](const AaDihRes& t) { j.row(t.i, t.j, t.k, t.l, t.phi0Rad, t.dphiRad, t.kd); });
    j.list("wO", s.wO, four), j.list("wH1", s.wH1, four), j.list("wH2", s.wH2, four), j.list("vO", s.vO, four), j.list("vH1", s.vH1, four), j.list("vH2", s.vH2, four);
    j.list("inputAtom", s.inputAtom), j.value("hasVelocities", s.hasVelocities);
    j.end();
}

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_TOPOLOGY_LOADER_HPP
