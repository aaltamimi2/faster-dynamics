// CG-V79: makes a System of a run as GROMACS describes it (ORION). Host only. Whatever the engine can't do exactly as stock is refused here, with the reason,
// before anything is written. Formulas after stock's interaction_const.cpp, rf_util.cpp, ewald_utils.cpp, position_restraints.cpp and vcm.cpp.
#ifndef GMX5X_ORION_V79_IMPORT_HPP
#define GMX5X_ORION_V79_IMPORT_HPP

#include "orion_v79_buffer.hpp"
#include "orion_v79_raw.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>

namespace gmx5x
{
namespace v79
{

// Code of the other lanes that finishes the System, called in this order
struct Finishers
{
    std::function<void(System&)>                                                            sortTypes, tailCorrection;
    std::function<std::shared_ptr<const PullSetup>(const raw::Input&, const System&)> pull;
    std::function<void(System&)>                                                            markBeads;
};

class Importer
{
public:
    explicit Importer(const raw::Input& in, Buffers buffers = {}) : in_(in), r_(in.run) { s_.buffers = std::move(buffers); } // without buffers: our own estimate

    System operator()(const Finishers& others)
    {
        checkRun();
        numbers();
        box();
        periods();
        beads();
        groups();
        lennardJones();
        electrostatics();
        coupling();
        terms();
        if (in_.groupNames[raw::gEnergyOutput].size() > 1)
            s_.notes.push_back("energygrps: this run doesn't calculate the energies between groups, and the .edr file has no columns for them. gmx mdrun -rerun does it afterwards, from the trajectory");
        if (stateB_) s_.notes.push_back("the topology has a state B, and free-energy = no: the run uses state A, as GROMACS does");
        others.sortTypes(s_);
        if (s_.lj.tail) others.tailCorrection(s_);
        if (r_.hasPull) s_.pull = others.pull(in_, s_);
        others.markBeads(s_);
        if (!s_.buffers.lj) buffers();
        return std::move(s_);
    }

private:
    static void refuse(bool there, const char* code, const std::string& what) { demand(!there, code, what); }

    void checkRun() const
    {
        refuse(r_.pbc != 0, "pbc", "pbc has to be xyz");
        refuse(r_.integrator != 0, "integrator", "the integrator has to be md");
        refuse(r_.cutoffScheme != 0, "cutoff-scheme", "the cut-off scheme has to be Verlet");
        refuse(r_.mtsLevels != 1, "mts", "multiple time steps (mts)");
        refuse(r_.comMode != 0 && r_.comMode != 2, "comm-mode", "comm-mode has to be linear or none");
        refuse(r_.freeEnergy != 0, "free-energy", "free energy perturbation");
        refuse(r_.simulatedTempering, "simulated-tempering", "simulated tempering");
        refuse(r_.expandedEnsemble, "expanded-ensemble", "expanded ensemble");
        refuse(r_.awh, "awh", "AWH");
        refuse(r_.rotation, "rotation", "enforced rotation");
        refuse(r_.imd, "imd", "interactive MD");
        refuse(r_.swaps, "swap", "computational electrophysiology");
        refuse(r_.qmmm, "qmmm", "QM/MM");
        refuse(r_.walls != 0, "walls", "walls");
        refuse(r_.anneals, "annealing", "simulated annealing");
        refuse(r_.accelerates, "acceleration", "acceleration groups");
        refuse(r_.cosAcceleration != 0.0, "cos-acceleration", "cos-acceleration");
        refuse(r_.energyGroupTables, "energygrp-tables", "energygrp-excl or energygrp-table");
        for (const auto& row : r_.deform)
            for (double d : row) refuse(d != 0.0, "deform", "deform");
        refuse(in_.repulsionPower != 12.0, "repulsion-power", "the repulsion isn't r^-12");
        for (const auto& option : r_.module)
        {
            const std::size_t slash = option.first.rfind('/');
            const std::string last  = slash == std::string::npos ? option.first : option.first.substr(slash + 1);
            const bool        on    = option.second == "true" || option.second == "1" || option.second == "yes";
            refuse(last == "active" && on, "module", "module " + option.first.substr(0, slash) + " is switched on");
            refuse(last == "E0" && std::stod(option.second) != 0.0, "electric-field", "electric field");
        }
    }

    // grompp also takes "nan" and "inf" and writes them down
    template<class Range>
    static bool finite(const Range& values)
    {
        return std::all_of(std::begin(values), std::end(values), [](double v) { return std::isfinite(float(v)); });
    }
    void numbers() const
    {
        bool good = finite(std::initializer_list<double>{ r_.dt, r_.verletBufferTol, r_.verletBufferPressureTol, r_.rcoulomb, r_.rvdwSwitch, r_.rvdw, r_.epsilonR, r_.epsilonRf, r_.ewaldRtol, r_.ensembleT,
                                                          r_.tauP, r_.lincsWarnAngle, in_.fudgeQQ })
                    && finite(r_.nrdf) && finite(r_.refT) && finite(r_.tauT);
        for (int d = 0; d < 3; ++d) good = good && finite(r_.refP[d]) && finite(r_.compress[d]);
        for (const auto& c : r_.posresCom) good = good && finite(c);
        for (const raw::PullGroup& g : r_.pull.groups) good = good && finite(g.weights);
        for (const raw::PullCoord& c : r_.pull.coords) good = good && finite(c.origin) && finite(c.vec) && finite(std::initializer_list<double>{ c.init, c.rate, c.k });
        refuse(!good, "settings", "a setting of the run input is no finite number");
        for (const raw::Block& b : in_.blocks)
        {
            const raw::Molecule& m = in_.molecules[std::size_t(b.molecule)];
            for (const raw::Atom& a : m.atoms) good = good && (b.count == 0 || finite(std::initializer_list<double>{ a.mass, a.charge }));
            refuse(!good, "topology", "molecule " + m.name + " has a mass or a charge that is no finite number");
        }
        for (const auto* from : { &in_.x, &in_.v })
            for (const auto& a : *from) good = good && finite(a);
        for (int d = 0; d < 3; ++d) good = good && finite(in_.box[d]);
        refuse(!good, "coordinates", "a position, a velocity or the box of the run input is no finite number");
    }

    void box()
    {
        const auto& b = in_.box;
        refuse(b[0][1] != 0.0 || b[0][2] != 0.0 || b[1][2] != 0.0 || !(b[0][0] > 0.0 && b[1][1] > 0.0 && b[2][2] > 0.0), "box", "the box has no lower triangular matrix with positive edges");
        s_.box.edge = { b[0][0], b[1][1], b[2][2] };
        s_.box.tilt = { float(b[1][0] / b[0][0]), float(b[2][0] / b[0][0]), float(b[2][1] / b[1][1]) };
        for (float t : { s_.box.tilt.xy, s_.box.tilt.xz, s_.box.tilt.yz })
            refuse(!(std::fabs(t) <= 0.500001f), "box", "the box is tilted by more than half an edge, use gmx editconf -pbc or make the .tpr again");
    }

    void periods()
    {
        Periods& p   = s_.periods;
        p.dt         = r_.dt;
        p.initStep   = r_.initStep;
        p.nsteps     = r_.nsteps;
        p.search     = std::max(1, r_.nstlist);
        p.energyCalc = r_.nstcalcenergy, p.energyOut = r_.nstenergy, p.log = r_.nstlog;
        p.xOut = r_.nstxout, p.vOut = r_.nstvout, p.fOut = r_.nstfout, p.xtc = r_.nstxtc;
        for (int* n : { &p.energyCalc, &p.energyOut, &p.log, &p.xOut, &p.vOut, &p.fOut, &p.xtc }) *n = std::max(0, *n);
        refuse(!(r_.dt > 0.0), "dt", "the time step has to be positive");
    }

    void beads()
    {
        const int64_t n = in_.atoms();
        refuse(n < 1 || n > kMaxBeads, "size", std::to_string(n) + " beads, 1 to " + std::to_string(kMaxBeads) + " are possible");
        refuse(int64_t(in_.x.size()) != n || (!in_.v.empty() && in_.v.size() != in_.x.size()), "size", "topology and positions have different numbers of beads");
        const auto floats = [](const std::vector<std::array<double, 3>>& from, std::vector<std::array<float, 3>>& to) {
            to.resize(from.size());
            for (std::size_t i = 0; i < from.size(); ++i) to[i] = { float(from[i][0]), float(from[i][1]), float(from[i][2]) };
        };
        floats(in_.x, s_.x);
        floats(in_.v, s_.v);
        s_.v.resize(std::size_t(n), { 0.0f, 0.0f, 0.0f });

        std::vector<int> number(std::size_t(in_.nTypes), -1); // type of the .tpr -> ours: only types in use
        bool             charged = false;
        s_.moleculeStart.push_back(0);
        s_.exclStart.push_back(0);
        for (const raw::Block& b : in_.blocks)
        {
            const raw::Molecule& m = in_.molecules[std::size_t(b.molecule)];
            for (const raw::Atom& a : m.atoms)
            {
                if (b.count == 0) continue;
                stateB_ = stateB_ || a.perturbed;
                refuse(a.other, "shells", "molecule " + m.name + " has shells or bond particles");
                refuse(!a.site && !(a.mass > 0.0), "mass", "molecule " + m.name + " has a bead without mass that isn't a virtual site");
                charged = charged || a.charge != 0.0;
                int& t  = number[std::size_t(a.type)];
                if (t < 0) t = int(s_.stockType.size()), s_.stockType.push_back(a.type);
            }
            for (int copy = 0; copy < b.count; ++copy)
            {
                const int first = s_.moleculeStart.back();
                for (std::size_t i = 0; i < m.atoms.size(); ++i)
                {
                    const raw::Atom& a = m.atoms[i];
                    s_.mass.push_back(a.site ? 0.0f : float(a.mass));
                    s_.charge.push_back(float(a.charge));
                    s_.word.push_back(uint32_t(number[std::size_t(a.type)]) | (a.site ? bead::kSite : 0u) | (a.charge != 0.0 ? bead::kCharged : 0u));
                    for (int j : m.excluded[i]) s_.exclBead.push_back(first + j);
                    refuse(s_.exclBead.size() > std::size_t(INT32_MAX), "exclusions", "more than 2^31 excluded pairs");
                    s_.exclStart.push_back(int(s_.exclBead.size()));
                    refuse(m.excluded[i].size() > std::size_t(kMaxExclusions), "exclusions",
                           "a bead of " + m.name + " has " + std::to_string(m.excluded[i].size()) + " excluded partners, at most " + std::to_string(kMaxExclusions) + " are possible");
                }
                s_.moleculeStart.push_back(first + int(m.atoms.size()));
            }
        }
        if (!charged) s_.charge.clear();
        refuse(s_.stockType.size() > std::size_t(kMaxTypes), "types", std::to_string(s_.stockType.size()) + " Lennard-Jones types are in use, at most " + std::to_string(kMaxTypes) + " are possible");
    }

    void groups()
    {
        const auto of = [&](raw::Group kind, std::size_t i) { return in_.groupOf[std::size_t(kind)].empty() ? 0 : int(in_.groupOf[std::size_t(kind)][i]); };
        const int  nTc = std::max(1, int(r_.nrdf.size())), nCom = r_.comMode == 2 ? 0 : std::max(1, int(in_.groupNames[raw::gCom].size()));
        refuse(nTc > kMaxTcGroups, "tc-grps", std::to_string(nTc) + " temperature groups, at most " + std::to_string(kMaxTcGroups) + " are possible");
        refuse(nCom > kMaxComGroups, "comm-grps", std::to_string(nCom) + " groups in comm-grps, at most " + std::to_string(kMaxComGroups) + " are possible");
        for (std::size_t i = 0; i < s_.x.size(); ++i)
        {
            const int tc = of(raw::gTemperature, i), com = of(raw::gCom, i), freeze = of(raw::gFreeze, i);
            refuse(tc >= nTc, "tc-grps", "a bead outside of all temperature groups");
            uint32_t& w = s_.word[i];
            w |= uint32_t(tc) << bead::kTcShift | uint32_t(com < nCom ? com : kNoComGroup) << bead::kComShift;
            if (r_.freezes && std::size_t(freeze) < r_.frozen.size())
                for (std::size_t d = 0; d < 3; ++d)
                    if (r_.frozen[std::size_t(freeze)][d]) w |= bead::kFrozenX << d;
        }
    }

    void lennardJones()
    {
        LennardJones& lj = s_.lj;
        lj.nTypes        = int(s_.stockType.size());
        const std::size_t n = s_.stockType.size();
        lj.table.resize(n * n);
        refuse(!in_.onlyLennardJones, "nonbonded", "the non-bonded potential isn't Lennard-Jones");
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t b = 0; b < n; ++b)
            {
                const std::array<double, 2>& c = in_.pairs[std::size_t(s_.stockType[a]) * std::size_t(in_.nTypes) + std::size_t(s_.stockType[b])];
                lj.table[a * n + b]            = { float(6.0 * c[0]), float(12.0 * c[1]) };
                refuse(!finite(std::initializer_list<double>{ 6.0 * c[0], 12.0 * c[1] }), "topology", "the Lennard-Jones parameters of two types of beads are no finite numbers");
            }
        refuse(r_.vdwType != 0, "vdwtype", "vdwtype has to be cut-off");
        lj.rc         = float(r_.rvdw);
        const float c = lj.rc;
        if (r_.vdwModifier == 1) // potential-shift
        {
            const double r3 = double(c) * c * c;
            lj.form    = Vdw::PotentialShift;
            lj.shift6  = float(-1.0 / (r3 * r3));
            lj.shift12 = float(-1.0 / (r3 * r3 * r3 * r3));
        }
        else if (r_.vdwModifier == 2 || r_.vdwModifier == 4) lj.form = Vdw::Cutoff;
        else if (r_.vdwModifier == 5)
        {
            lj.form             = Vdw::ForceSwitch;
            lj.rSwitch          = float(r_.rvdwSwitch);
            const auto constants = [&](float p, std::array<float, 3>& k) {
                const float s = lj.rSwitch, d = c - s;
                k[0] = ((p + 1) * s - (p + 4) * c) / (std::pow(c, p + 2) * (d * d));
                k[1] = -((p + 1) * s - (p + 3) * c) / (std::pow(c, p + 2) * (d * d * d));
                k[2] = -std::pow(c, -p) + p * k[0] / 3 * (d * d * d) + p * k[1] / 4 * (d * d * d * d);
            };
            constants(6.0f, lj.switch6);
            constants(12.0f, lj.switch12);
            lj.shift6 = lj.switch6[2], lj.shift12 = lj.switch12[2];
        }
        else refuse(true, "vdw-modifier", "vdw-modifier has to be potential-shift, force-switch or none");
        refuse(!(lj.rc >= 0.8f && lj.rc <= 1.6f), "rvdw", "rvdw has to be 0.8 to 1.6 nm");
        refuse(r_.dispCorr > 2, "dispcorr", "DispCorr has to be no, Ener or EnerPres");
        lj.tail         = r_.dispCorr != 0;
        lj.tailPressure = r_.dispCorr == 1;
    }

    void electrostatics()
    {
        Electrostatics& e = s_.el;
        e.fudgeQQ         = in_.fudgeQQ;
        e.rc              = double(float(r_.rcoulomb));
        const float er = float(r_.epsilonR), rf = float(r_.epsilonRf), rc = float(r_.rcoulomb);
        constexpr double e0 = 1.602176634e-19, epsilon0 = 8.8541878128e-12 * 1e-9 * 1e3 / (e0 * e0 * 6.02214076e23), onePi4Eps0 = 1.0 / (4.0 * 3.14159265358979323846 * epsilon0); // stock's units.h
        e.epsfac = er != 0.0f ? double(float(onePi4Eps0 / double(er))) : 0.0;
        for (float q : s_.charge) e.net += double(q), e.sumQ2 += double(q) * double(q);
        if (s_.charge.empty()) return;
        refuse(!(rc > 0.0f), "rcoulomb", "rcoulomb has to be positive");
        refuse(!(er >= 0.0f), "epsilon-r", "epsilon-r can't be negative"); // 0: infinite, no forces between charges, as in stock
        refuse(r_.ewaldGeometry != 0 || r_.epsilonSurface != 0.0, "ewald-geometry", "ewald-geometry has to be 3d and epsilon-surface 0");
        switch (r_.coulombType)
        {
            case 0: // plain cut-off
                e.form = Coulomb::ReactionField;
                e.cRf  = r_.coulombModifier == 1 ? double(1 / rc) : 0.0;
                break;
            case 1: // reaction-field
            {
                e.form        = Coulomb::ReactionField;
                const float k = rf == 0.0f ? 1 / (2 * rc * rc * rc) : (rf - er) / (2 * rf + er) / (rc * rc * rc);
                e.kRf = double(k), e.cRf = double(1 / rc + k * rc * rc);
                break;
            }
            case 3: // PME
            case 4: // Ewald
            case 5: // P3M-AD: the same sum as PME, on a mesh with another influence function. Our mesh is good to about 1e-6 of the force for all three
            {
                e.form = Coulomb::Ewald;
                const float tolerance = float(r_.ewaldRtol);
                refuse(!(tolerance > 0.0f && tolerance < 1.0f), "ewald-rtol", "ewald-rtol has to be between 0 and 1");
                float       beta = 5.0f, low = 0.0f, high;
                int         doublings = 0;
                do ++doublings, beta *= 2.0f;
                while (std::erfc(beta * rc) > tolerance);
                high = beta;
                for (int k = 0; k < doublings + 60; ++k)
                {
                    beta = (low + high) / 2.0f;
                    (std::erfc(beta * rc) > tolerance ? low : high) = beta;
                }
                e.beta  = double(beta);
                e.shift = r_.coulombModifier == 1 ? double(std::erfc(beta * rc) / rc) : 0.0;
                break;
            }
            default: refuse(true, "coulombtype", "coulombtype has to be reaction-field, PME, P3M-AD, Ewald or cut-off");
        }
        refuse(r_.coulombModifier == 3 || r_.coulombModifier == 5, "coulomb-modifier", "coulomb-modifier has to be potential-shift or none");
        if (e.form == Coulomb::Ewald && std::fabs(e.net) > 1e-3)
        {
            // The energy of the background is -pi f Q^2 / (2 V beta^2), its share of the pressure the same divided by V
            const double v = s_.box.volume(), p = -3.14159265358979323846 * e.epsfac * e.net * e.net / (2.0 * v * v * e.beta * e.beta) * 16.6053906717384659;
            char         text[256];
            std::snprintf(text, sizeof text, "the net charge of %.4g e is neutralised by a uniform background; stock leaves its pressure out, here %.3g bar", e.net, p);
            s_.notes.push_back(text);
        }
    }

    void coupling()
    {
        CouplingSettings& c = s_.coupling;
        c.dt   = r_.dt;
        c.seed = r_.ldSeed;
        c.nTc  = std::max(1, int(r_.nrdf.size()));
        c.nCom = r_.comMode == 2 ? 0 : std::max(1, int(in_.groupNames[raw::gCom].size()));
        c.nstcomm = c.nCom ? std::max(1, std::abs(r_.nstcomm)) : 0;
        refuse(r_.thermostat != 0 && r_.thermostat != 6, "tcoupl", "tcoupl has to be v-rescale or no");
        bool   sameT = true;
        double t0    = -1.0;
        for (std::size_t g = 0; g < r_.nrdf.size(); ++g)
        {
            c.nrdf[g] = r_.nrdf[g], c.refT[g] = r_.refT[g], c.tauT[g] = r_.thermostat ? r_.tauT[g] : -1.0;
            if (r_.nrdf[g] <= 0.0) continue;
            sameT = sameT && c.tauT[g] >= 0.0 && (t0 < 0.0 || t0 == r_.refT[g]);
            t0    = r_.refT[g];
        }
        if (r_.nrdf.empty()) c.tauT[0] = -1.0;
        c.nsttcouple = r_.thermostat ? r_.nsttcouple : 0;
        c.ensembleT  = r_.ensembleTSetting >= 0 ? (r_.ensembleTSetting == 1 ? r_.ensembleT : -1.0) : sameT ? t0 : -1.0;
        switch (r_.barostat)
        {
            case 0: c.barostat = Barostat::None; break;
            case 1: c.barostat = Barostat::Berendsen; break;
            case 2: c.barostat = Barostat::ParrinelloRahman; break;
            case 5: c.barostat = Barostat::CRescale; break;
            default: refuse(true, "pcoupl", "pcoupl has to be C-rescale, Parrinello-Rahman, Berendsen or no");
        }
        const auto& box = s_.box;
        c.tilt[0] = double(box.tilt.xy), c.tilt[1] = double(box.tilt.xz), c.tilt[2] = double(box.tilt.yz);
        c.shape[0] = box.edge[1] / box.edge[0], c.shape[1] = box.edge[2] / box.edge[0];
        if (c.barostat == Barostat::None) return;
        refuse(r_.boxCoupling < 0 || r_.boxCoupling > 3, "pcoupltype", "unknown pcoupltype");
        c.boxCoupling = BoxCoupling(r_.boxCoupling);
        c.nstpcouple  = r_.nstpcouple;
        c.tauP        = r_.tauP;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                if (a == b) c.refP[a] = r_.refP[a][b], c.compress[a] = r_.compress[a][b];
                else refuse(r_.refP[a][b] != 0.0 || r_.compress[a][b] != 0.0, "pressure-tensor", "ref-p and compressibility may only have diagonal elements");
    }

    // ----------------------------------------------------------------------------------------------------------- terms
    static Kind kindOf(int func)
    {
        using namespace raw;
        switch (func)
        {
            case fBonds: return Kind::Bond;
            case fG96Bonds: return Kind::G96Bond;
            case fHarmonic: return Kind::HarmonicPotential;
            case fFene: return Kind::FeneBond;
            case fRestraintPot: return Kind::RestraintPotential;
            case fAngles: return Kind::Angle;
            case fG96Angles: return Kind::G96Angle;
            case fUreyBradley: return Kind::UreyBradley;
            case fRestrAngles: return Kind::RestrictedAngle;
            case fPropers: return Kind::ProperDihedral;
            case fRyckaert: return Kind::RyckaertBellemans;
            case fFourier: return Kind::FourierDihedral;
            case fCbt: return Kind::CombinedBendingTorsion;
            case fImpropers: return Kind::ImproperDihedral;
            case fPerImpropers: return Kind::PeriodicImproper;
            case fLj14: return Kind::Pair14;
            case fLjC14Q: return Kind::Pair14Charges;
            case fPosRes: return Kind::PositionRestraint;
            case fFlatBottom: return Kind::FlatBottomRestraint;
            case fDihRes: return Kind::DihedralRestraint;
            case fConstr:
            case fConstrNc: return Kind::Constraint;
            case fVSite1:
            case fVSiteN: return Kind::SiteN;
            case fVSite2: return Kind::Site2;
            case fVSite2Fd: return Kind::Site2FD;
            case fVSite3: return Kind::Site3;
            case fVSite3Fd: return Kind::Site3FD;
            case fVSite3Fad: return Kind::Site3FAD;
            case fVSite3Out: return Kind::Site3Out;
            case fVSite4Fdn: return Kind::Site4FDN;
            default: return Kind::Count;
        }
    }
    int typeOf(Kind kind, const std::array<double, 12>& p) // number of the TermType with these parameters
    {
        TermType t;
        t.kind = kind;
        for (std::size_t k = 0; k < p.size(); ++k) t.p[k] = float(p[k]);
        std::string key(1, char(kind));
        key.append(reinterpret_cast<const char*>(t.p.data()), sizeof t.p);
        const auto known = typeNumber_.find(key);
        if (known != typeNumber_.end()) return known->second;
        s_.types.push_back(t);
        return typeNumber_[key] = int(s_.types.size()) - 1;
    }

    void terms()
    {
        using namespace raw;
        const int  algorithm = r_.constraintAlgorithm;
        int        first     = 0;
        bool       settles   = false;
        // The terms of a copy of a molecule, whose first bead is `first`, or those between the molecules. b, inBlock: for the references of restraints
        const auto take = [&](const std::array<std::vector<int>, std::size_t(fCount)>& lists, const std::string& owner, const Block* b, std::size_t inBlock) {
            for (int f = 0; f < fCount; ++f)
            {
                const std::vector<int>& list = lists[std::size_t(f)];
                if (list.empty() || f == fConnBonds) continue; // connections have no potential, their exclusions are in the list of exclusions
                const FuncInfo about = info(f);
                const Kind     kind  = kindOf(f);
                if (kind == Kind::Count && f != fSettle) refuse(true, "interaction", owner + " has " + about.name);
                const std::size_t width = std::size_t(about.beads) + 1;
                for (std::size_t at = 0; at < list.size(); at += width)
                {
                    const Param& q = in_.param(list[at]);
                    if (!finite(q.p)) refuse(true, "topology", owner + " has " + about.name + " with a parameter that is no finite number"); // first: a NaN looks perturbed
                    stateB_ = stateB_ || (q.perturbed && f != fPosRes);
                    Term t;
                    for (std::size_t a = 0; a + 1 < width; ++a) t.a[a] = first + list[at + 1 + a];
                    if (f == fSettle)
                    {
                        settles = true;
                        for (int side = 0; side < 3; ++side)
                        {
                            Term c;
                            c.a[0] = t.a[std::size_t(side == 2 ? 1 : 0)], c.a[1] = t.a[std::size_t(side == 0 ? 1 : 2)];
                            c.type = typeOf(Kind::Constraint, { side == 2 ? q.p[1] : q.p[0] });
                            s_.of(Kind::Constraint).push_back(c);
                        }
                        continue;
                    }
                    std::array<double, 12> p = q.p;
                    if (f == fPosRes || f == fFlatBottom) reference(*b, inBlock + std::size_t(list[at + 1]), t.a[0], p);
                    if (f == fVSite1) p = { 1.0, 1.0 };
                    t.type = typeOf(kind, p);
                    s_.of(kind).push_back(t);
                }
            }
        };
        for (const Block& b : in_.blocks)
        {
            const Molecule& m = in_.molecules[std::size_t(b.molecule)];
            stateB_ = stateB_ || b.perturbed;
            for (int copy = 0; copy < b.count; ++copy, first += int(m.atoms.size())) take(m.list, "molecule " + m.name, &b, std::size_t(copy) * m.atoms.size());
        }
        // Between molecules grompp takes only potentials, and none of a single bead. Their beads can be far apart, and in a tilted box the kernels find the nearest image only up to half of its smallest height
        first            = 0;
        const bool cross = std::any_of(in_.between.begin(), in_.between.end(), [](const std::vector<int>& list) { return !list.empty(); });
        refuse(cross && s_.box.tilted(), "intermolecular", "[ intermolecular_interactions ] in a tilted box");
        for (int f : { int(fPosRes), int(fFlatBottom), int(fSettle), int(fConstr), int(fConstrNc) }) refuse(!in_.between[std::size_t(f)].empty(), "intermolecular", std::string("[ intermolecular_interactions ] has ") + info(f).name);
        if (cross) take(in_.between, "[ intermolecular_interactions ]", nullptr, 0);
        s_.lincs.order      = r_.lincsOrder;
        s_.lincs.iterations = r_.lincsIter;
        s_.lincs.warnAngle  = float(r_.lincsWarnAngle);
        const bool shake    = !s_.of(Kind::Constraint).empty() && algorithm != 0;
        if (shake) refuse(trianglesShareASide(), "constraint-algorithm", "SHAKE with constraints between more than three beads that are all tied to each other; LINCS, which solves them here, doesn't converge for those");
        if (settles || shake)
        {
            // Stock's SETTLE is exact and its SHAKE nearly, whatever lincs-order and lincs-iter say. With their defaults, 4 and 1, water is up to 7e-5 nm off after two steps of 2 fs, and the pressure
            // of a step up to 180 bar. With 8 and 3 it is 3e-6 nm, also with 4 fs, and 0.3 bar
            s_.lincs.order = std::max(s_.lincs.order, 8), s_.lincs.iterations = std::max(s_.lincs.iterations, 3);
            const std::string how = "with lincs-order " + std::to_string(s_.lincs.order) + " and lincs-iter " + std::to_string(s_.lincs.iterations);
            if (settles) s_.notes.push_back("SETTLE: the rigid molecules are held by three constraints each, " + how);
            if (shake) s_.notes.push_back("SHAKE: the constraints are solved with LINCS, " + how);
        }
    }
    // Is a constraint a side of two triangles of constraints? A single triangle, as in water, is fine
    bool trianglesShareASide() const
    {
        std::vector<std::vector<int>> tied(s_.x.size());
        for (const Term& t : s_.of(Kind::Constraint)) tied[std::size_t(t.a[0])].push_back(t.a[1]), tied[std::size_t(t.a[1])].push_back(t.a[0]);
        for (const Term& t : s_.of(Kind::Constraint))
        {
            const std::vector<int>& other = tied[std::size_t(t.a[1])];
            if (std::count_if(tied[std::size_t(t.a[0])].begin(), tied[std::size_t(t.a[0])].end(), [&](int k) { return std::find(other.begin(), other.end(), k) != other.end(); }) > 1) return true;
        }
        return false;
    }
    // Where a restraint pulls to: x0 + frac[0] a + frac[1] b + frac[2] c
    void reference(const raw::Block& b, std::size_t inBlock, int bead, std::array<double, 12>& p) const
    {
        refuse(!b.posresX.empty() && inBlock >= b.posresX.size(), "posres", "a restrained bead has no reference position");
        const std::array<double, 3> x    = b.posresX.empty() ? std::array<double, 3>{ p[0], p[1], p[2] } : b.posresX[inBlock];
        std::array<double, 3>       frac = { 0.0, 0.0, 0.0 }, fixed = x;
        if (r_.refCoordScaling == 1) frac = x, fixed = { 0.0, 0.0, 0.0 };
        else if (r_.refCoordScaling == 2)
        {
            refuse(r_.posresCom.empty(), "posres", "no centre of the reference positions");
            const std::size_t g = in_.groupOf[raw::gCom].empty() ? 0 : in_.groupOf[raw::gCom][std::size_t(bead)];
            frac                = r_.posresCom[r_.posresCom.size() == 1 ? 0 : std::min(g, r_.posresCom.size() - 1)];
        }
        refuse(!finite(x) || !finite(frac), "posres", "a reference position is no finite number");
        for (std::size_t d = 0; d < 3; ++d) p[d] = fixed[d], p[6 + d] = frac[d]; // between them: force constants, or geometry, r and k
    }

    void buffers()
    {
        double energy = r_.verletBufferTol, pressure = r_.verletBufferPressureTol;
        if (!(energy > 0.0))
        {
            energy = 0.005, pressure = 0.1;
            s_.notes.push_back("verlet-buffer-tolerance = -1: the lists are made for 0.005 kJ/(mol ps) and 0.1 bar; rlist of the run input isn't used");
        }
        else if (!(pressure > 0.0))
        {
            pressure = 0.1;
            s_.notes.push_back("the run input has no verlet-buffer-pressure-tolerance: the lists are made for 0.1 bar");
        }
        const auto estimate = std::make_shared<BufferEstimate>(s_, energy, pressure);
        s_.buffers.lj       = [estimate](int steps) { return estimate->lj(steps); };
        s_.buffers.coulomb  = [estimate](int steps, double rc, double beta) { return estimate->coulomb(steps, rc, beta); };
    }

    const raw::Input&          in_;
    const raw::Options&        r_;
    System                     s_;
    std::map<std::string, int> typeNumber_;
    bool                       stateB_ = false; // the topology has one, and nobody asks for it
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_IMPORT_HPP
