// AA-v3: the step loop (ORION). It puts the launches of ATLAS, KIRA and SOLIS in order: one stream, one chain (contract, section 6).
//
//   AaSchedule   what each step has to do, and which steps go into one graph              host
//   aaRunStep    the order of the launches of a step; tests/aa_v3_scale_audit.cpp uses it too   host
//   aaTail       the launch of one thread after the update of a coupling or energy step    host and device
//   aaThermo     energies, temperature and pressure of a record under GROMACS's names       host
//   aaPrepareStart, aaStartCoupling   start of a new run                                    host
//   AaEngine     arrays, graphs, frames and records on the device                           nvcc
#ifndef GMX5X_AA_V3_ENGINE_CUH
#define GMX5X_AA_V3_ENGINE_CUH

#include <math.h> // isfinite without std:: in the coupling header

#include "aa_v3_barostat_semiiso.cuh"
#include "aa_v3_bonded_ff.cuh"
#include "aa_v3_types.hpp"
#include "neon_coupling_kernels.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace gmx5x
{
namespace aa
{
namespace v3
{

// ================================================================================================== schedule of a run
// Follows mdrun: steps firstStep .. lastStep inclusive, periods counted from step 0 of the simulation, energies at the first and the last step too.
class AaSchedule
{
public:
    static constexpr int kMaxSegment = 64; // steps in one graph

    AaSchedule() = default;
    // `outputs`: periods at which the host wants to stop (frames, checkpoints), 0 = never
    AaSchedule(const AaRun& run, const AaGroups& groups, int checkEvery, int rebuildEvery, const std::vector<int>& outputs) :
        run_(run), checkEvery_(checkEvery), rebuildEvery_(rebuildEvery)
    {
        if (run.nsteps < 0) throw std::runtime_error("the run needs a number of steps (nsteps >= 0)");
        if (run.nPme != 1 && run.nPme != 2) throw std::runtime_error("nPme must be 1 or 2");
        if (checkEvery < 1 || rebuildEvery % checkEvery != 0) throw std::runtime_error("the list has to be checked at least wherever it may be rebuilt");
        for (int g = 0; g < groups.nTc; ++g) thermostat_ = thermostat_ || (groups.tauT[g] >= 0.0 && groups.nrdf[g] > 0.0);
        if (thermostat_ && run.nsttcouple < 1) throw std::runtime_error("the thermostat needs nsttcouple > 0");
        if (run.pressureCoupling && (run.nstpcouple < 1 || run.tauP <= 0.0)) throw std::runtime_error("the barostat needs nstpcouple > 0 and tau-p > 0");
        com_ = groups.nCom > 0 && run.nstcomm > 0;

        // A segment ends at multiples of base_, chosen so that few different graphs are needed.
        int64_t fine = std::lcm(int64_t(checkEvery), int64_t(rebuildEvery)), coarse = 0;
        fine = std::lcm(fine, int64_t(run.nPme));
        if (thermostat_) fine = std::lcm(fine, int64_t(run.nsttcouple));
        if (run.pressureCoupling) fine = std::lcm(fine, int64_t(run.nstpcouple));
        for (int n : outputs) coarse = std::gcd(coarse, int64_t(n));
        coarse = std::gcd(coarse, int64_t(std::max(0, run.nstenergy)));
        coarse = std::gcd(coarse, int64_t(std::max(0, run.nstlog)));
        if (com_) coarse = std::gcd(coarse, int64_t(run.nstcomm));
        for (int64_t d = fine; d <= kMaxSegment; d += fine)
        {
            if (coarse % d == 0) base_ = int(d);
        }
        if (base_ == 0) base_ = fine <= kMaxSegment ? int(kMaxSegment / fine * fine) : 50;
    }

    int64_t firstStep() const { return run_.initStep; }
    int64_t lastStep() const { return run_.initStep + run_.nsteps; }
    int     segmentBase() const { return base_; }

    static bool due(int64_t step, int every) { return every > 0 && step % every == 0; }
    // V-rescale acts in the update one step after a multiple of nsttcouple, as in mdrun
    bool scalesV(int64_t step) const { return thermostat_ && step >= firstStep() && step <= lastStep() && due(step + run_.nsttcouple - 1, run_.nsttcouple); }
    bool recorded(int64_t step) const
    {
        return step == firstStep() || step == lastStep() || due(step, run_.nstenergy) || due(step, run_.nstlog);
    }

    AaStepV3 at(int64_t step) const
    {
        AaStepV3 k;
        k.check      = due(step, checkEvery_);
        k.rebuild    = due(step, rebuildEvery_);
        k.pressure   = couples(step);
        k.record     = recorded(step);
        k.energies   = k.pressure || k.record;
        k.virial     = k.energies && !k.record;
        k.kinetic    = k.energies || (step < lastStep() && (couples(step + 1) || recorded(step + 1))) // the pressure needs both half steps
                    || (thermostat_ && due(step, run_.nsttcouple));
        k.stopCom    = com_ && due(step, run_.nstcomm);
        k.scaleV     = scalesV(step);
        k.meshWeight = run_.nPme == 1 ? 1.0f : due(step, run_.nPme) ? float(run_.nPme) : 0.0f;
        k.mesh       = k.meshWeight != 0.0f || k.energies;
        return k;
    }

    // Number of steps from `step` on that go into one graph; `stop` is the next step at which the host wants something first.
    int segment(int64_t step, int64_t stop) const { return int(std::min<int64_t>(base_ - step % base_, stop - step)); }

    // Two segments with the same key consist of the same launches with the same arguments.
    std::string key(int64_t step, int n) const
    {
        std::string s;
        s.reserve(size_t(n) * 2);
        for (int64_t t = step; t < step + n; ++t)
        {
            const AaStepV3 k = at(t);
            s.push_back(char(k.check | k.rebuild << 1 | k.energies << 2 | k.mesh << 3 | k.scaleV << 4 | k.kinetic << 5 | k.stopCom << 6));
            s.push_back(char(k.pressure | k.record << 1 | scalesV(t + 1) << 2 | (k.meshWeight == 0.0f ? 0 : k.meshWeight == 1.0f ? 1 : 2) << 3));
        }
        return s;
    }

private:
    bool couples(int64_t step) const { return run_.pressureCoupling && due(step, run_.nstpcouple); }

    AaRun run_{};
    int   checkEvery_ = 5, rebuildEvery_ = 10, base_ = 0;
    bool  thermostat_ = false, com_ = false;
};

// ================================================================================================== order of the launches
// `p` does the launching: AaEngine on the card, a recorder in the audit. Everything goes to one stream, so the order here is the chain.
template<class Parts>
void aaRunForces(const AaStepV3& k, Parts& p)
{
    if (k.check || k.rebuild) p.launchLists(k);
    p.launchBonded(k); // with the first PME kernel as guest on steps with k.mesh
    p.launchPairs(k);  // on plain steps with the other PME kernels inside, if they fit in there
    if (k.mesh) p.launchMesh(k);
}
template<class Parts>
void aaRunUpdate(const AaStepV3& k, bool scaleNext, Parts& p)
{
    p.launchUpdate(k);
    if (k.tail()) p.launchTail(k, scaleNext);
    if (k.stopCom || k.pressure) p.launchMove(k);
}
template<class Parts>
void aaRunStep(const AaStepV3& k, bool scaleNext, Parts& p)
{
    aaRunForces(k, p);
    aaRunUpdate(k, scaleNext, p);
}

// ================================================================================================== the tail of a step
constexpr AaLaunchInfo kStepLaunches[] = {
    { "tail", kBufAcc | kBufBox | kBufCouple, 0, kBufAcc | kBufBox | kBufCouple | kBufRecord, kCouplingSteps },
};

struct AaRecordV3
{
    int64_t step;
    double  energy[kEnerCount], extra[kExtraCount];
    double  virialForce[6], virialPme[6], virialConstraint[6];
    double  ekinh[kMaxTcGroups][6], ekinhOld[kMaxTcGroups][6]; // half steps after and before this one
    double  thermIntegral[kMaxTcGroups], barosIntegral;
    double  box[3]; // the box this step ran with
    int     overflowFlags, constraintWarnings;
};

AA_HD void aaWriteRecord(const gmx5x::CouplingState& cs, const AaAccumulatorsV3& acc, AaRecordV3& r)
{
    r.step = cs.currentStep;
    for (int n = 0; n < kEnerCount; ++n) r.energy[n] = acc.base.energy[n];
    for (int n = 0; n < kExtraCount; ++n) r.extra[n] = acc.extra[n];
    for (int c = 0; c < 6; ++c)
    {
        r.virialForce[c]      = acc.base.virialForce[c];
        r.virialPme[c]        = acc.base.virialPme[c];
        r.virialConstraint[c] = acc.base.virialConstraint[c];
    }
    for (int g = 0; g < kMaxTcGroups; ++g)
    {
        for (int c = 0; c < 6; ++c)
        {
            r.ekinh[g][c]    = cs.ekinh[g][c];
            r.ekinhOld[g][c] = cs.ekinhOld[g][c];
        }
        r.thermIntegral[g] = cs.thermIntegral[g];
    }
    r.barosIntegral = cs.barosIntegral;
    for (int d = 0; d < 3; ++d) r.box[d] = cs.lastBox[d];
    r.overflowFlags      = acc.base.overflowFlags;
    r.constraintWarnings = acc.base.constraintWarnings;
}

// Energies and virials back to zero for the next step that needs them. Flags and counters stay.
AA_HD void aaClearEnergies(AaAccumulatorsV3& acc)
{
    for (int n = 0; n < kExtraCount; ++n) acc.extra[n] = 0.0;
    for (int n = 0; n < kEnerCount; ++n) acc.base.energy[n] = 0.0;
    for (int c = 0; c < 6; ++c) acc.base.virialForce[c] = acc.base.virialPme[c] = acc.base.virialConstraint[c] = 0.0;
}
static_assert(kAccClearBytes == sizeof(double) * (kExtraCount + kEnerCount + 18), "aaClearEnergies has to know every sum in front of the flags");

struct AaTailParams
{
    gmx5x::CouplingParams coupling;
    AaDispCorr            dispCorr;
    int                   ringSize;
};

// Coupling: SOLIS's AaCoupling (aa_v3_barostat_semiiso.cuh), a type with static functions, so that tests can put their own in its place.
//   params(system)                                              gmx5x::CouplingParams
//   step(params, dispCorr, k, state, accumulators, box, move)   kinetic energies, COM velocities, pressure, C-rescale, new box
//   nextLambda(params, state, step)                             V-rescale factors for the update of `step`
//   enqueueMove(W, S, groups, d_move, stream)                   one launch: v = (v - vcm) invMu, x = x mu
template<class Coupling>
AA_HD void aaTail(const AaStepV3& k, bool scaleNext, const AaTailParams& p, gmx5x::CouplingState& cs, AaAccumulatorsV3& acc, AaBoxState& box, AaMove& move,
                  AaRecordV3* ring, int64_t& records)
{
    Coupling::step(p.coupling, p.dispCorr, k, cs, acc, box, move);
    if (k.record) aaWriteRecord(cs, acc, ring[records++ % p.ringSize]);
    // behind the record: it has to show the thermostat's work up to this step only
    if (scaleNext) Coupling::nextLambda(p.coupling, cs, cs.currentStep + 1);
    aaClearEnergies(acc);
    ++cs.currentStep;
}

// ================================================================================================== records under GROMACS's names
struct AaThermo
{
    int64_t step = 0;
    double  time = 0.0;
    // in the order of gmx energy; terms a system doesn't have are 0
    double bond = 0, angle = 0, ureyBradley = 0, properDih = 0, ryckaert = 0, periodicImproper = 0, improper = 0, cmap = 0, lj14 = 0, coulomb14 = 0, ljSr = 0,
           dispCorr = 0, coulombSr = 0, coulRecip = 0, posRes = 0, dihRes = 0;
    double potential = 0, kinetic = 0, total = 0, conserved = 0, temperature = 0, pressure = 0, presDC = 0;
    double groupT[kMaxTcGroups] = {};
    double pres[6] = {}, vir[6] = {}, box[3] = {}, volume = 0, density = 0;
    int    overflowFlags = 0, constraintWarnings = 0;
};

inline double aaTotalMass(const AaSystem& s)
{
    double m = double(s.nWaters) * (double(s.water.mO) + 2.0 * double(s.water.mH));
    for (float v : s.solMass) m += double(v);
    return m;
}

inline AaThermo aaThermo(const AaRecordV3& r, const AaSystem& s, double totalMass)
{
    AaThermo t;
    t.step             = r.step;
    t.time             = s.run.initTime + s.run.dt * double(r.step);
    t.bond             = r.energy[kEnerBond];
    t.angle            = r.energy[kEnerAngle];
    t.ureyBradley      = r.extra[kExtraUreyBradley];
    t.properDih        = r.energy[kEnerDihProp];
    t.ryckaert         = r.extra[kExtraRyckaert];
    t.periodicImproper = r.energy[kEnerDihImp];
    t.improper         = r.extra[kExtraImproper];
    t.cmap             = r.extra[kExtraCmap];
    t.lj14             = r.energy[kEnerLj14];
    t.coulomb14        = r.energy[kEnerCoul14];
    t.ljSr             = r.energy[kEnerLjSr];
    t.coulombSr        = r.energy[kEnerCoulSr] + r.energy[kEnerCoulExcl] + r.energy[kEnerCoulSelf];
    t.coulRecip        = r.energy[kEnerPmeRecip] + r.energy[kEnerCoulBackground];
    t.posRes           = r.extra[kExtraPosRes];
    t.dihRes           = r.extra[kExtraDihRes];
    for (int d = 0; d < 3; ++d) t.box[d] = r.box[d];
    t.volume   = r.box[0] * r.box[1] * r.box[2];
    t.dispCorr = s.dispCorr.eConst + s.dispCorr.eInvV / t.volume;
    t.presDC   = s.dispCorr.pInvV2 / (t.volume * t.volume);
    t.potential = t.bond + t.angle + t.ureyBradley + t.properDih + t.ryckaert + t.periodicImproper + t.improper + t.cmap + t.lj14 + t.coulomb14 + t.ljSr
                + t.dispCorr + t.coulombSr + t.coulRecip + t.posRes + t.dihRes;

    double ekin[6] = {}, nrdf = 0.0;
    t.conserved = r.barosIntegral;
    for (int g = 0; g < s.groups.nTc; ++g)
    {
        double trace = 0.0;
        for (int c = 0; c < 6; ++c)
        {
            const double e = 0.5 * (r.ekinh[g][c] + r.ekinhOld[g][c]);
            ekin[c] += e;
            if (c < 3) trace += e;
        }
        nrdf += s.groups.nrdf[g];
        t.groupT[g] = s.groups.nrdf[g] > 0.0 ? 2.0 * trace / (s.groups.nrdf[g] * gmx5x::c_boltz) : 0.0;
        t.conserved += r.thermIntegral[g];
    }
    t.kinetic     = ekin[0] + ekin[1] + ekin[2];
    t.total       = t.potential + t.kinetic;
    t.conserved  += t.total;
    t.temperature = nrdf > 0.0 ? 2.0 * t.kinetic / (nrdf * gmx5x::c_boltz) : 0.0;
    for (int c = 0; c < 6; ++c)
    {
        const double tail = c < 3 ? t.presDC : 0.0;
        // the virial with the tail in it, as mdrun writes it
        t.vir[c]  = r.virialForce[c] + r.virialPme[c] + r.virialConstraint[c] - 0.5 * t.volume * tail / gmx5x::c_presfac;
        t.pres[c] = 2.0 * (ekin[c] - t.vir[c]) / t.volume * gmx5x::c_presfac;
    }
    t.pressure           = (t.pres[0] + t.pres[1] + t.pres[2]) / 3.0;
    t.density            = totalMass * gmx5x::c_amu / (t.volume * gmx5x::c_nano * gmx5x::c_nano * gmx5x::c_nano);
    t.overflowFlags      = r.overflowFlags;
    t.constraintWarnings = r.constraintWarnings;
    return t;
}

// ================================================================================================== start of a run
// Every atom with a mass: the solute, then O, H1 and H2 water by water. f(x, v, mass, temperature group, COM group, number in the input files)
template<class System, class F>
void aaForAtoms(System& s, F&& f)
{
    const auto group = [](const std::vector<uint8_t>& g, size_t i) { return g.empty() ? 0 : int(g[i]); };
    for (size_t i = 0; i < size_t(s.nSolute); ++i)
        f(s.solXQ[i], s.solVM[i], double(s.solMass[i]), group(s.solTc, i), group(s.solCom, i), size_t(s.inputAtom[i]));
    const int tc = s.groups.waterTc, com = s.groups.waterCom;
    for (size_t w = 0; w < size_t(s.nWaters); ++w)
    {
        const int32_t* in = &s.inputAtom[size_t(s.nSolute) + size_t(s.water.sites) * w];
        f(s.wO[w], s.vO[w], double(s.water.mO), tc, com, size_t(in[0]));
        f(s.wH1[w], s.vH1[w], double(s.water.mH), tc, com, size_t(in[1]));
        f(s.wH2[w], s.vH2[w], double(s.water.mH), tc, com, size_t(in[2]));
    }
}

// SHAKE in FP64 for the start configuration, numbers of the atoms as in aaForAtoms.
class AaStartConstraints
{
public:
    explicit AaStartConstraints(const AaSystem& s) :
        box_{ double(s.box.box.x), double(s.box.box.y), double(s.box.box.z) }, tilt_{ double(s.tilt.xy), double(s.tilt.xz), double(s.tilt.yz) }
    {
        aaForAtoms(s, [&](const float4&, const float4&, double mass, int, int, size_t) { w_.push_back(1.0 / mass); });
        for (const AaConstraint& c : s.constraints) pins_.push_back({ size_t(c.i), size_t(c.j), double(c.r0) });
        for (size_t w = 0; w < size_t(s.nWaters); ++w)
        {
            const size_t o = size_t(s.nSolute) + 3 * w;
            pins_.push_back({ o, o + 1, double(s.water.dOH) }), pins_.push_back({ o, o + 2, double(s.water.dOH) }), pins_.push_back({ o + 1, o + 2, double(s.water.dHH) });
        }
    }
    // Moves x onto the constraints along the bonds of `ref`
    void apply(const std::vector<double>& ref, std::vector<double>& x) const
    {
        for (int sweep = 0; sweep < 2000; ++sweep)
        {
            double worst = 0.0;
            for (const Pin& p : pins_)
            {
                double b[3], r[3], rr = 0.0, rb = 0.0;
                for (size_t d = 0; d < 3; ++d) b[d] = ref[3 * p.i + d] - ref[3 * p.j + d], r[d] = x[3 * p.i + d] - x[3 * p.j + d];
                near(b), near(r);
                for (size_t d = 0; d < 3; ++d) rr += r[d] * r[d], rb += r[d] * b[d];
                const double off = p.length * p.length - rr;
                worst            = std::max(worst, std::abs(off) / (p.length * p.length));
                if (!(rb > 0.1 * p.length * p.length)) throw std::runtime_error("the start configuration can't be constrained: atoms " + std::to_string(p.i) + " and " + std::to_string(p.j));
                const double g = off / (2.0 * rb * (w_[p.i] + w_[p.j]));
                for (size_t d = 0; d < 3; ++d) x[3 * p.i + d] += g * w_[p.i] * b[d], x[3 * p.j + d] -= g * w_[p.j] * b[d];
            }
            if (worst < 1e-10) return;
        }
        throw std::runtime_error("the constraints of the start configuration don't converge");
    }

private:
    struct Pin
    {
        size_t i, j;
        double length;
    };
    void near(double (&v)[3]) const
    {
        const double z = std::rint(v[2] / box_[2]);
        v[2] -= z * box_[2], v[1] -= z * (tilt_[2] * box_[1]), v[0] -= z * (tilt_[1] * box_[0]);
        const double y = std::rint(v[1] / box_[1]);
        v[1] -= y * box_[1], v[0] -= y * (tilt_[0] * box_[0]);
        v[0] -= box_[0] * std::rint(v[0] / box_[0]);
    }

    double              box_[3], tilt_[3];
    std::vector<double> w_;
    std::vector<Pin>    pins_;
};

// What mdrun does in front of a new run (continuation = no): the positions go onto the constraints, the velocities v(-1/2) are changed so that
// x(-1) fulfils them too, and the motion of the centres of mass is taken out.
inline void aaPrepareStart(AaSystem& s)
{
    std::vector<double> x, v;
    aaForAtoms(s, [&](const float4& p, const float4& u, double, int, int, size_t) {
        x.insert(x.end(), { double(p.x), double(p.y), double(p.z) }), v.insert(v.end(), { double(u.x), double(u.y), double(u.z) });
    });
    const AaStartConstraints pins(s);
    const std::vector<double> start = x;
    pins.apply(start, x);
    std::vector<double> back(x.size());
    for (size_t k = 0; k < x.size(); ++k) back[k] = x[k] - s.run.dt * v[k];
    pins.apply(x, back);
    for (size_t k = 0; k < x.size(); ++k) v[k] = (x[k] - back[k]) / s.run.dt;

    double com[kMaxComGroups][4] = {};
    size_t k = 0;
    if (s.groups.nCom > 0)
    {
        aaForAtoms(s, [&](const float4&, const float4&, double mass, int, int g, size_t) {
            for (size_t d = 0; d < 3; ++d) com[g][d] += mass * v[k++];
            com[g][3] += mass;
        });
    }
    k = 0;
    aaForAtoms(s, [&](float4& p, float4& u, double, int, int g, size_t) {
        const auto drift = [&](int d) { return com[g][3] > 0.0 ? com[g][d] / com[g][3] : 0.0; };
        p.x = float(x[k]), p.y = float(x[k + 1]), p.z = float(x[k + 2]);
        u.x = float(v[k] - drift(0)), u.y = float(v[k + 1] - drift(1)), u.z = float(v[k + 2] - drift(2));
        k += 3;
    });
}

// Coupling state in front of the first step: the box, and the kinetic energy of the start velocities v(-1/2) as both half steps, as in mdrun.
inline gmx5x::CouplingState aaStartCoupling(const AaSystem& s)
{
    gmx5x::CouplingState cs{};
    gmx5x::initCouplingState(cs, double(s.box.box.x), double(s.box.box.y), double(s.box.box.z), s.groups.nTc, s.run.initStep);
    aaForAtoms(s, [&](const float4&, const float4& v, double mass, int g, int, size_t) {
        const double x = v.x, y = v.y, z = v.z, h = 0.5 * mass;
        const double e[6] = { h * x * x, h * y * y, h * z * z, h * x * y, h * x * z, h * y * z };
        for (int c = 0; c < 6; ++c) cs.ekinAccum[g][c] += e[c];
    });
    gmx5x::commitHalfStepEkin(cs, s.groups.nTc);
    for (auto& e : cs.ekinAccum) std::fill(std::begin(e), std::end(e), 0.0);
    return cs;
}

// A configuration in the order of the input files, M sites included.
struct AaFrame
{
    int64_t            step = 0;
    int                flags = 0; // that the kernels have raised up to this state, see AaEngine::stopOn()
    float              box[3] = {};
    AaTilt             tilt;
    std::vector<float> x, v, f; // [3 * atoms]; v and f only if asked for
};

// From device order to input order. `o`, `h1`, `h2` are positions, velocities or forces of the waters.
enum class AaFrameKind
{
    Positions,
    Velocities,
    Forces
};
inline void aaToInput(const AaSystem& s, const float4* sol, const float4* o, const float4* h1, const float4* h2, const int* origIdx, AaFrameKind kind, std::vector<float>& out)
{
    const int sites = s.water.sites;
    out.assign(3 * (size_t(s.nSolute) + size_t(sites) * size_t(s.nWaters)), 0.0f);
    const auto put = [&](size_t canonical, float3 v) {
        const size_t to = 3 * size_t(s.inputAtom[canonical]);
        out[to] = v.x, out[to + 1] = v.y, out[to + 2] = v.z;
    };
    const auto xyz = [](const float4& v) { return make_float3(v.x, v.y, v.z); };
    for (size_t i = 0; i < size_t(s.nSolute); ++i) put(i, xyz(sol[i]));
    for (size_t w = 0; w < size_t(s.nWaters); ++w)
    {
        const size_t first = size_t(s.nSolute) + size_t(sites) * size_t(origIdx[w]);
        put(first, xyz(o[w]));
        put(first + 1, xyz(h1[w]));
        put(first + 2, xyz(h2[w]));
        if (sites == 4 && kind == AaFrameKind::Positions) put(first + 3, aaMSite(xyz(o[w]), xyz(h1[w]), xyz(h2[w]), s.water.a));
    }
}

// The way back, for a restart: positions and velocities in input order into the system.
inline void aaFromInput(const std::vector<float>& x, const std::vector<float>& v, AaSystem& s)
{
    if (x.size() != 3 * s.inputAtom.size() || v.size() != x.size()) throw std::runtime_error("the configuration has another number of atoms than the topology");
    aaForAtoms(s, [&](float4& p, float4& u, double, int, int, size_t input) {
        const size_t k = 3 * input;
        p.x = x[k], p.y = x[k + 1], p.z = x[k + 2];
        u.x = v[k], u.y = v[k + 1], u.z = v[k + 2];
    });
}

#ifdef __CUDACC__

#    define AA_V3_CHECK(call)                                                                                                    \
        do                                                                                                                       \
        {                                                                                                                        \
            const cudaError_t aaErr_ = (call);                                                                                   \
            if (aaErr_ != cudaSuccess) throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(aaErr_));         \
        } while (0)

// The card this process sees first (CUDA_VISIBLE_DEVICES chooses it)
inline AaCard aaThisCard()
{
    cudaDeviceProp p{};
    AA_V3_CHECK(cudaGetDeviceProperties(&p, 0));
    AaCard c;
    c.sms         = p.multiProcessorCount;
    c.arch        = 10 * p.major + p.minor;
    // What a block may take. The hardware allows 96 KB on sm_70, 64 KB on sm_75, 99 KB on sm_86 and sm_89, more on sm_80 and sm_90 (CUDA Programming Guide,
    // "Compute Capabilities"). The rest is for the static arrays of a kernel.
    c.sharedBytes = c.arch == 75 ? 60000 : c.arch < 80 ? 97000 : 100000;
    return c;
}

template<class Coupling>
__global__ void aaTailKernel(const AaStepV3 k, const bool scaleNext, const AaTailParams* p, gmx5x::CouplingState* cs, AaAccumulatorsV3* acc, AaBoxState* box,
                             AaMove* move, AaRecordV3* ring, int64_t* records)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) aaTail<Coupling>(k, scaleNext, *p, *cs, *acc, *box, *move, ring, *records);
}

// Pair forces with a kernel for the virial without energies say so: static constexpr bool virialKernel = true. Then steps with a barostat, but no record, use it.
template<class Pairs, class = void>
struct AaVirialKernel : std::false_type
{
};
template<class Pairs>
struct AaVirialKernel<Pairs, std::void_t<decltype(Pairs::virialKernel)>> : std::bool_constant<Pairs::virialKernel>
{
};

// A kernel has raised a flag
struct AaStop : std::runtime_error
{
    AaStop(int f, const std::string& what, bool small = false) : std::runtime_error(what), flags(f), smallBox(small) {}
    // A buffer that was planned for the start of the run is too small now, and nothing else is wrong. New lists for a state from before help.
    bool newListsHelp() const { return (flags & (kFlagListOverflow | kFlagBoxTooSmall | kFlagCellOverflow | kFlagSoluteList)) && !(flags & kFlagNonFinite); }
    int  flags;
    bool smallBox; // the lists had all the room that the box has, so it would stop again
};

// Pairs: ATLAS. Bonded and Update: KIRA. Mesh and Coupling: SOLIS. The calls are listed in .work/aa_v3/shared/engine_hooks.md.
template<class Pairs, class Bonded, class Update, class Mesh, class Coupling>
class AaEngine
{
public:
    // Host copies of the state for the outputs; two, so that one can be written while the next is filled.
    static constexpr int kSlots = 2;

    AaEngine() = default;
    AaEngine(const AaEngine&) = delete;
    AaEngine& operator=(const AaEngine&) = delete;
    ~AaEngine() { release(); }

    Pairs  pairs;
    Bonded bonded;
    Update update;
    Mesh   mesh;
    bool   capture   = true;  // false: no graphs, every launch on its own (for tests)
    bool   followBox = false; // true: run() comes back early when boxMoved(), and the caller goes on with planAnew()
    float  listRoom  = 1.0f;  // times the room that the pair lists get beyond what the planner has counted; for the next allocate()
    double shrink    = 0.0;   // by this share the edges may get shorter before the lists no longer fit, see AaNbChoice; for the next allocate(), too

    static constexpr bool virialKernel = AaVirialKernel<Pairs>::value;

    const AaSchedule&     schedule() const { return schedule_; }
    cudaStream_t          stream() const { return stream_; }
    const AaWaterArrays&  waters() const { return W_; }
    const AaSoluteArrays& solute() const { return S_; }
    size_t                graphs() const { return graphs_.size(); }
    size_t                deviceBytes() const { return bytes_ + pairs.deviceBytes() + bondedBytes_ + update.deviceBytes() + mesh.deviceBytes(); } // all parts

    // `outputs`: periods of frames and checkpoints. `restart`: coupling state of a checkpoint, else null.
    void allocate(const AaSystem& s, const AaCard& card, const std::vector<int>& outputs, const gmx5x::CouplingState* restart = nullptr, int ringSize = 256)
    {
        release();
        if (restart && restart != &restart_) restart_ = *restart;
        sys_      = &s;
        card_     = card;
        outputs_  = outputs;
        restarted_ = restart != nullptr;
        schedule_ = AaSchedule(s.run, s.groups, Pairs::checkEvery, Pairs::rebuildEvery, outputs);
        AA_V3_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));

        const size_t nw = size_t(s.nWaters), ns = size_t(s.nSolute), nt = size_t(s.nTypes);
        W_.nWaters = s.nWaters;
        W_.wO = upload(s.wO), W_.wH1 = upload(s.wH1), W_.wH2 = upload(s.wH2);
        W_.vO = upload(s.vO), W_.vH1 = upload(s.vH1), W_.vH2 = upload(s.vH2);
        W_.fNbO = zeros<float4>(nw), W_.fNbH1 = zeros<float4>(nw), W_.fNbH2 = zeros<float4>(nw);
        W_.fPmeO = zeros<float4>(nw), W_.fPmeH1 = zeros<float4>(nw), W_.fPmeH2 = zeros<float4>(nw);
        std::vector<int> number(nw);
        std::iota(number.begin(), number.end(), 0);
        W_.origIdx = upload(number);
        S_.nSolute = s.nSolute;
        S_.xq = upload(s.solXQ), S_.vm = upload(s.solVM);
        S_.fNb = zeros<float4>(ns), S_.fPme = zeros<float4>(ns);
        S_.atomType = upload(s.solType);
        S_.c6Table = upload(s.c6), S_.c12Table = upload(s.c12);
        if (s.c6.size() != nt * nt || s.c12.size() != nt * nt) throw std::runtime_error("the Lennard-Jones tables don't fit the number of types");
        if (s.groups.nTc > 1) groups_.d_tc = upload(s.solTc);
        if (s.groups.nCom > 1) groups_.d_com = upload(s.solCom);
        groups_.waterTc = s.groups.waterTc, groups_.waterCom = s.groups.waterCom;

        std::vector<AaTailParams> p(1);
        p[0].coupling = Coupling::params(s);
        p[0].dispCorr = s.dispCorr;
        p[0].ringSize = ringSize_ = ringSize;
        std::vector<gmx5x::CouplingState> cs(1);
        if (restart) cs[0] = *restart;
        else
        {
            cs[0] = aaStartCoupling(s);
            if (schedule_.scalesV(schedule_.firstStep())) Coupling::nextLambda(p[0].coupling, cs[0], schedule_.firstStep());
        }
        d_params_  = upload(p);
        d_couple_  = upload(cs);
        d_box_     = upload(std::vector<AaBoxState>{ s.box });
        d_acc_     = zeros<AaAccumulatorsV3>(1);
        d_move_    = zeros<AaMove>(1);
        d_ring_    = zeros<AaRecordV3>(size_t(ringSize));
        d_records_ = zeros<int64_t>(1);

        const AaBondedPlan plan = aaPlanBonded(s);
        pairs.want.room = listRoom, pairs.want.shrink = shrink;
        pairs.allocate(s, card);
        shortest_ = float(1.0 - std::max(0.002, std::min(0.01, 0.5 * pairs.mayShrink())));
        bonded.allocate(plan, 16 * std::max(1, card.sms));
        bondedBytes_ = aaBondedDeviceBytes(plan);
        update.allocate(s, card);
        mesh.allocate(s, card);
        for (int n = 0; n < kAhead; ++n) AA_V3_CHECK(cudaEventCreateWithFlags(&passed_[n], cudaEventDisableTiming | cudaEventBlockingSync));
        AA_V3_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_flags_), kAhead * sizeof(int), cudaHostAllocDefault));
        std::fill(h_flags_, h_flags_ + kAhead, 0);
        AA_V3_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_box_), kAhead * sizeof(float3), cudaHostAllocDefault));
        AA_V3_CHECK(cudaDeviceSynchronize()); // also the parts' copies with cudaMemcpy, which don't go through this stream
    }

    // First pair list. Everything after it is launches in stream order. A list that is full although it has just been planned: the planner has misjudged this
    // system. Then everything again with more room, up to 3.4 times as much.
    void start()
    {
        for (int again = 0;; ++again)
        {
            pairs.start(W_, S_, d_box_, d_acc_, stream_);
            AA_V3_CHECK(cudaStreamSynchronize(stream_));
            AA_V3_CHECK(cudaGetLastError());
            try
            {
                return void(checkFlags());
            }
            catch (const AaStop& e)
            {
                if (!e.newListsHelp() || again == 3) throw;
                listRoom *= 1.5f;
                try
                {
                    allocate(*sys_, card_, std::vector<int>(outputs_), restarted_ ? &restart_ : nullptr, ringSize_);
                }
                catch (const std::runtime_error&) // no bricks with so much room
                {
                    throw e;
                }
            }
        }
    }

    // The buffers of the lists are planned for the box at the start, with room for a density about 15 % higher, and a small box may lose 1.5 % of an edge or less
    // before the bricks no longer fit it (AaPairForces::mayShrink). True as soon as an edge is 1 % or half of that shorter, or 5 % longer; seen kAhead segments late.
    bool boxMoved() const { return boxMoved_; }

    // Plans everything anew for the state in front of `step` and goes on from there, like a restart from a checkpoint. Records and frames have to be fetched
    // before. `s` is the system that allocate() was given.
    void planAnew(AaSystem& s, int64_t step)
    {
        copyState(0, step, true, false);
        const AaFrame              now     = frame(0);
        const gmx5x::CouplingState state   = coupling();
        const AaCard               card    = card_;
        const std::vector<int>     outputs = outputs_;
        aaFromInput(now.x, now.v, s);
        s.box = makeAaBoxState(now.box[0], now.box[1], now.box[2]);
        allocate(s, card, outputs, &state, ringSize_);
        start();
    }

    // The steps from .. to - 1, in captured graphs where possible. Returns as soon as they are queued; at most kAhead segments run ahead of the host.
    // The result is the next step: `to`, or less with followBox.
    int64_t run(int64_t from, int64_t to)
    {
        for (int64_t s = from; s < to;)
        {
            const int n = schedule_.segment(s, to);
            if (cudaGraphExec_t g = graph(s, n)) AA_V3_CHECK(cudaGraphLaunch(g, stream_));
            else
            {
                for (int i = 0; i < n; ++i) step(s + i);
            }
            s += n;
            waitForSlot();
            if (followBox && boxMoved_) return s;
        }
        return to;
    }

    // A step cut in two, for output of forces: the first half leaves fNb and fPme of `step`, the second goes on from there.
    void forcesOnly(int64_t step, bool virial = false)
    {
        AaStepV3 k = outputStep(step);
        k.virial   = virial;
        aaRunForces(k, *this);
        AA_V3_CHECK(cudaGetLastError());
    }
    // A plain step without its update, for a comparison of the mesh inside and outside of the pair forces. frame() finds the mesh forces in fPme.
    void plainForces(int64_t step)
    {
        AaStepV3 k = outputStep(step);
        k.energies = k.virial = false;
        aaRunForces(k, *this);
        mesh.store(W_, S_, stream_);
        AA_V3_CHECK(cudaGetLastError());
    }
    void finishStep(int64_t step)
    {
        AaStepV3 k = outputStep(step);
        aaRunUpdate(k, schedule_.scalesV(step + 1), *this);
        AA_V3_CHECK(cudaGetLastError());
    }

    // Queues a copy of the state in front of the next step. frame() waits for it.
    void copyState(int slot, int64_t step, bool withV, bool withF)
    {
        Slot& h = slots_[slot];
        h.step = step, h.withV = withV, h.withF = withF;
        const size_t nw = size_t(W_.nWaters);
        const auto   take = [&](Pinned& to, float4* sol, float4* o, float4* h1, float4* h2) {
            get(to, { { sol, size_t(S_.nSolute) }, { o, nw }, { h1, nw }, { h2, nw } });
        };
        take(h.x, S_.xq, W_.wO, W_.wH1, W_.wH2);
        if (withV) take(h.v, S_.vm, W_.vO, W_.vH1, W_.vH2);
        if (withF)
        {
            take(h.fNb, S_.fNb, W_.fNbO, W_.fNbH1, W_.fNbH2);
            take(h.fPme, S_.fPme, W_.fPmeO, W_.fPmeH1, W_.fPmeH2);
        }
        pinned(h.order, nw * sizeof(int));
        if (nw) AA_V3_CHECK(cudaMemcpyAsync(h.order.p, W_.origIdx, nw * sizeof(int), cudaMemcpyDeviceToHost, stream_));
        pinned(h.box, sizeof(AaBoxState));
        AA_V3_CHECK(cudaMemcpyAsync(h.box.p, d_box_, sizeof(AaBoxState), cudaMemcpyDeviceToHost, stream_));
        pinned(h.flags, sizeof(int));
        AA_V3_CHECK(cudaMemcpyAsync(h.flags.p, &d_acc_->base.overflowFlags, sizeof(int), cudaMemcpyDeviceToHost, stream_));
        if (!h.done) AA_V3_CHECK(cudaEventCreateWithFlags(&h.done, cudaEventDisableTiming | cudaEventBlockingSync));
        AA_V3_CHECK(cudaEventRecord(h.done, stream_));
    }
    // May be called from another thread, as long as nobody fills the same slot again.
    AaFrame frame(int slot) const
    {
        const Slot& h = slots_[slot];
        AA_V3_CHECK(cudaEventSynchronize(h.done));
        AaFrame      f;
        const size_t nw = size_t(W_.nWaters), ns = size_t(S_.nSolute);
        const int*   order = static_cast<const int*>(h.order.p);
        const auto   put = [&](const Pinned& b, AaFrameKind kind, std::vector<float>& out) {
            const float4* q = static_cast<const float4*>(b.p);
            aaToInput(*sys_, q, q + ns, q + ns + nw, q + ns + 2 * nw, order, kind, out);
        };
        f.step = h.step, f.flags = *static_cast<const int*>(h.flags.p);
        const AaBoxState& b = *static_cast<const AaBoxState*>(h.box.p);
        f.box[0] = b.box.x, f.box[1] = b.box.y, f.box[2] = b.box.z, f.tilt = sys_->tilt;
        put(h.x, AaFrameKind::Positions, f.x);
        if (h.withV) put(h.v, AaFrameKind::Velocities, f.v);
        if (h.withF)
        {
            std::vector<float> p;
            put(h.fNb, AaFrameKind::Forces, f.f);
            put(h.fPme, AaFrameKind::Forces, p);
            for (size_t n = 0; n < p.size(); ++n) f.f[n] += p[n];
        }
        return f;
    }

    // Records written since the last call. Waits for the device.
    std::vector<AaRecordV3> records()
    {
        int64_t n = 0;
        AA_V3_CHECK(cudaMemcpyAsync(&n, d_records_, sizeof(n), cudaMemcpyDeviceToHost, stream_));
        AA_V3_CHECK(cudaStreamSynchronize(stream_));
        if (n - taken_ > ringSize_) throw std::runtime_error("more energy records than the ring holds; read them more often");
        std::vector<AaRecordV3> ring(static_cast<size_t>(ringSize_)), out;
        if (n > taken_)
        {
            AA_V3_CHECK(cudaMemcpyAsync(ring.data(), d_ring_, ring.size() * sizeof(AaRecordV3), cudaMemcpyDeviceToHost, stream_));
            AA_V3_CHECK(cudaStreamSynchronize(stream_));
        }
        for (; taken_ < n; ++taken_) out.push_back(ring[size_t(taken_ % ringSize_)]);
        return out;
    }
    int ringSize() const { return ringSize_; }

    // State of the coupling for a checkpoint. Waits for the device.
    gmx5x::CouplingState coupling() const
    {
        std::vector<gmx5x::CouplingState> cs(1);
        AA_V3_CHECK(cudaMemcpyAsync(cs.data(), d_couple_, sizeof(cs[0]), cudaMemcpyDeviceToHost, stream_));
        AA_V3_CHECK(cudaStreamSynchronize(stream_));
        return cs[0];
    }

    // Forgets forces, energies and virials, as if forcesOnly() had not been called. For tests.
    void clearForces()
    {
        const size_t nw = size_t(W_.nWaters) * sizeof(float4), ns = size_t(S_.nSolute) * sizeof(float4);
        for (float4* f : { W_.fNbO, W_.fNbH1, W_.fNbH2 })
            if (nw) AA_V3_CHECK(cudaMemsetAsync(f, 0, nw, stream_));
        if (ns) AA_V3_CHECK(cudaMemsetAsync(S_.fNb, 0, ns, stream_));
        AA_V3_CHECK(cudaMemsetAsync(d_acc_, 0, kAccClearBytes, stream_));
    }

    // Energies and virials as the kernels have left them, zero after every step with a tail. For tests. Waits for the device.
    AaAccumulatorsV3 accumulators() const
    {
        std::vector<AaAccumulatorsV3> a(1);
        AA_V3_CHECK(cudaMemcpyAsync(a.data(), d_acc_, sizeof(a[0]), cudaMemcpyDeviceToHost, stream_));
        AA_V3_CHECK(cudaStreamSynchronize(stream_));
        return a[0];
    }

    // Waits for the device and stops the run if a kernel has raised a flag. Returns the number of LINCS warnings so far.
    int checkFlags() const
    {
        int f[2] = {};
        AA_V3_CHECK(cudaMemcpyAsync(f, &d_acc_->base.overflowFlags, sizeof(int), cudaMemcpyDeviceToHost, stream_));
        AA_V3_CHECK(cudaMemcpyAsync(f + 1, &d_acc_->base.constraintWarnings, sizeof(int), cudaMemcpyDeviceToHost, stream_));
        AA_V3_CHECK(cudaStreamSynchronize(stream_));
        stopOn(f[0]);
        return f[1];
    }

    // Stops the run if a kernel has raised a flag. LINCS warnings only count; a constraint that is really off raises kFlagConstraint.
    void stopOn(int flags) const
    {
        if (flags == 0) return;
        static const struct
        {
            int         bit;
            const char* text;
        } names[] = {
            { kFlagListOverflow, "a list of pairs or of mesh charges is full" },
            { kFlagNonFinite, "a coordinate or energy is not finite, or a sum has overflowed" },
            { kFlagBoxTooSmall, "the box is too small for the cutoff and the lists" },
            { kFlagCellOverflow, "too many atoms in one place" },
            { kFlagListStale, "atoms moved further than the pair list allows before it was rebuilt" },
            { kFlagListDup, "a pair is in the list twice" },
            { kFlagCoreViolation, "a pair that should be inside the cutoff is not" },
            { kFlagSoluteList, "a buffer of the solute lists is full, or an excluded pair is beyond the cutoff" },
            { kFlagConstraint, "a constraint is more than 1 % off" },
            { kFlagBoxChange, "the box has changed more than lists or mesh allow" },
            { kFlagFrameJump, "an atom has jumped to another periodic image" },
            { kFlagPmePhase, "the PME steps are out of phase, or the mesh has waited in vain inside the pair forces (AA_JOINT=0 in the environment runs it by itself)" },
        };
        std::string m = "the simulation stopped (flags " + std::to_string(flags) + ")", between = ": ";
        for (const auto& n : names)
        {
            if (flags & n.bit) m += between + n.text, between = "; ";
        }
        const std::string small = (flags & (kFlagBoxTooSmall | kFlagListStale)) && !(flags & kFlagNonFinite) ? smallBox() : "";
        throw AaStop(flags, small.empty() ? m : m + "; " + small, !small.empty());
    }
    // What the user has to know about a box that is hardly large enough for the lists; empty if it is
    std::string smallBox() const
    {
        const float3 b    = sys_->box.box;
        const double edge = double(std::min(b.x, std::min(b.y, b.z)));
        const char*  name = sys_->tilt.any() ? "the smallest of ax, by and cz" : "the shortest edge of the box";
        char         text[320];
        if (pairs.edgeWanted() > 0.0f)
            std::snprintf(text, sizeof(text), "%s, %.3f nm, leaves hardly any room for the pair lists. With this cutoff and time step it should be at least %.3f nm, otherwise the run can stop",
                          name, edge, double(pairs.edgeWanted()));
        else if (sys_->run.pressureCoupling && shrink > pairs.mayShrink()) // it asked for more than there is: the next attempt would get the same lists
            std::snprintf(text, sizeof(text), "%s, %.3f nm, leaves room for lists that last until it is %.1f %% shorter, not more. If the box shrinks faster than that, begin with a denser one or a larger tau-p",
                          name, edge, 100.0 * pairs.mayShrink());
        else return "";
        return text;
    }

    // ------------------------------------------------------------------------------------------ the launches, called by aaRunStep
    // On plain steps the mesh runs in blocks of its own inside the launch of the pair forces, see AaPmePhases. AA_JOINT=0 in the environment: always by itself.
    bool joint = !(std::getenv("AA_JOINT") && std::getenv("AA_JOINT")[0] == '0');
    bool meshIsInside(const AaStepV3& k) const { return joint && k.mesh && !k.energies && mesh.fitsInto(pairs.forceThreads(), pairs.forceBytes()); }
    void launchLists(const AaStepV3& k) { pairs.enqueueLists(k, stream_); }
    void launchPairs(const AaStepV3& k)
    {
        AaStepV3 q = k;
        q.energies = k.energies && !(k.virial && virialKernel);
        mesh.phases(meshIsInside(k), d_box_, d_acc_, pairs.view().nBricks, card_.sms * pairs.bricksPerSm(), [&](const auto& guest) { pairs.enqueueForces(q, stream_, guest); });
    }
    void launchBonded(const AaStepV3& k)
    {
        if (k.mesh) mesh.locate(W_, S_, d_box_, [&](const auto& guest) { bonded.enqueue(S_, d_box_, k.energies, d_acc_, stream_, guest); });
        else bonded.enqueue(S_, d_box_, k.energies, d_acc_, stream_);
    }
    void launchMesh(const AaStepV3& k)
    {
        if (!meshIsInside(k)) mesh.enqueue(k, W_, S_, d_box_, d_acc_, stream_);
    }
    void launchUpdate(const AaStepV3& k)
    {
        const auto go = [&](const auto& m) {
            if (update.hasCoupled()) update.enqueueCoupled(k, W_, S_, groups_, m, d_box_, d_couple_, d_acc_, stream_);
            update.enqueue(k, W_, S_, groups_, m, d_box_, d_couple_, d_acc_, stream_);
        };
        if (k.mesh) go(mesh.forces());
        else go(AaNoMesh{});
    }
    void launchTail(const AaStepV3& k, bool scaleNext)
    {
        aaTailKernel<Coupling><<<1, 1, 0, stream_>>>(k, scaleNext, d_params_, d_couple_, d_acc_, d_box_, d_move_, d_ring_, d_records_);
    }
    void launchMove(const AaStepV3&) { Coupling::enqueueMove(W_, S_, groups_, d_move_, stream_); }

    void release()
    {
        if (!stream_) return;
        cudaStreamSynchronize(stream_);
        for (auto& g : graphs_) cudaGraphExecDestroy(g.second);
        graphs_.clear();
        for (void* p : owned_) cudaFree(p);
        owned_.clear();
        for (Slot& h : slots_)
        {
            for (Pinned* b : { &h.x, &h.v, &h.fNb, &h.fPme, &h.order, &h.box, &h.flags })
            {
                if (b->p) cudaFreeHost(b->p);
            }
            if (h.done) cudaEventDestroy(h.done);
            h = Slot{};
        }
        for (cudaEvent_t& e : passed_)
        {
            if (e) cudaEventDestroy(e);
            e = nullptr;
        }
        if (h_flags_) cudaFreeHost(h_flags_);
        if (h_box_) cudaFreeHost(h_box_);
        h_flags_ = nullptr, h_box_ = nullptr, boxMoved_ = false;
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
        W_ = AaWaterArrays{}, S_ = AaSoluteArrays{}, groups_ = AaGroupsDev{};
        bytes_ = 0, bondedBytes_ = 0, taken_ = 0, queued_ = 0;
    }

private:
    static constexpr int    kAhead     = 4;  // segments in flight
    static constexpr size_t kMaxGraphs = 64; // further variants run uncaptured

    struct Pinned
    {
        void*  p = nullptr;
        size_t n = 0;
    };
    struct Slot
    {
        Pinned      x, v, fNb, fPme, order, box, flags;
        cudaEvent_t done = nullptr;
        int64_t     step = 0;
        bool        withV = false, withF = false;
    };

    void step(int64_t s)
    {
        const AaStepV3 k = schedule_.at(s);
        aaRunStep(k, schedule_.scalesV(s + 1), *this);
        AA_V3_CHECK(cudaGetLastError()); // a refused launch would otherwise be missing from a graph without a word
    }
    AaStepV3 outputStep(int64_t s) const
    {
        AaStepV3 k = schedule_.at(s);
        k.energies = k.mesh = true; // fPme is written on steps with energies only
        k.virial   = false;
        return k;
    }

    cudaGraphExec_t graph(int64_t s, int n)
    {
        const std::string key = schedule_.key(s, n);
        const auto        old = graphs_.find(key);
        if (old != graphs_.end()) return old->second;
        if (!capture || graphs_.size() >= kMaxGraphs) return nullptr;
        cudaGraph_t     g{};
        cudaGraphExec_t e{};
        AA_V3_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < n; ++i) step(s + i);
        AA_V3_CHECK(cudaStreamEndCapture(stream_, &g));
        // Driver 580 crashes on graphs with branches: exactly one chain
        size_t nodes = 0, edges = 0, roots = 0;
        AA_V3_CHECK(cudaGraphGetNodes(g, nullptr, &nodes));
#    if CUDART_VERSION >= 13000
        AA_V3_CHECK(cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &edges));
#    else
        AA_V3_CHECK(cudaGraphGetEdges(g, nullptr, nullptr, &edges));
#    endif
        AA_V3_CHECK(cudaGraphGetRootNodes(g, nullptr, &roots));
        if (roots != 1 || edges + 1 != nodes)
        {
            throw std::runtime_error("the captured graph is not one chain: " + std::to_string(nodes) + " nodes, " + std::to_string(edges) + " edges, "
                                     + std::to_string(roots) + " roots");
        }
        AA_V3_CHECK(cudaGraphInstantiate(&e, g, 0));
        AA_V3_CHECK(cudaGraphDestroy(g));
        graphs_.emplace(key, e);
        return e;
    }

    // Copies flags and box behind a segment and looks at those of the segment kAhead before.
    void waitForSlot()
    {
        const int n = int(queued_ % kAhead);
        if (queued_ >= kAhead)
        {
            AA_V3_CHECK(cudaEventSynchronize(passed_[n]));
            stopOn(h_flags_[n]);
            if (sys_->run.pressureCoupling)
            {
                const float3 now = h_box_[n], then = sys_->box.box;
                for (float r : { now.x / then.x, now.y / then.y, now.z / then.z }) boxMoved_ = boxMoved_ || !(r > shortest_ && r < 1.05f);
            }
        }
        AA_V3_CHECK(cudaMemcpyAsync(h_flags_ + n, &d_acc_->base.overflowFlags, sizeof(int), cudaMemcpyDeviceToHost, stream_));
        if (sys_->run.pressureCoupling) AA_V3_CHECK(cudaMemcpyAsync(h_box_ + n, &d_box_->box, sizeof(float3), cudaMemcpyDeviceToHost, stream_));
        AA_V3_CHECK(cudaEventRecord(passed_[n], stream_));
        ++queued_;
    }

    template<class T>
    T* room(size_t n)
    {
        if (n == 0) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) throw std::runtime_error("not enough memory on the card (" + std::to_string((bytes_ + n * sizeof(T)) >> 20) + " MB asked for so far)");
        owned_.push_back(p);
        bytes_ += n * sizeof(T);
        return static_cast<T*>(p);
    }
    // On the stream and with a wait: copies outside of the stream could still be under way when the first kernel starts.
    template<class T>
    T* upload(const std::vector<T>& v)
    {
        T* p = room<T>(v.size());
        if (p) AA_V3_CHECK(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream_));
        AA_V3_CHECK(cudaStreamSynchronize(stream_));
        return p;
    }
    template<class T>
    T* zeros(size_t n)
    {
        T* p = room<T>(n);
        if (p) AA_V3_CHECK(cudaMemsetAsync(p, 0, n * sizeof(T), stream_));
        return p;
    }
    static void pinned(Pinned& b, size_t bytes)
    {
        if (b.n >= bytes) return;
        if (b.p) AA_V3_CHECK(cudaFreeHost(b.p));
        b = Pinned{};
        AA_V3_CHECK(cudaHostAlloc(&b.p, bytes, cudaHostAllocDefault));
        b.n = bytes;
    }
    void get(Pinned& b, std::initializer_list<std::pair<const float4*, size_t>> parts)
    {
        size_t n = 0;
        for (const auto& q : parts) n += q.second;
        pinned(b, n * sizeof(float4));
        float4* to = static_cast<float4*>(b.p);
        for (const auto& q : parts)
        {
            if (q.second) AA_V3_CHECK(cudaMemcpyAsync(to, q.first, q.second * sizeof(float4), cudaMemcpyDeviceToHost, stream_));
            to += q.second;
        }
    }

    const AaSystem*  sys_ = nullptr;
    AaCard           card_{};
    std::vector<int> outputs_;
    gmx5x::CouplingState restart_{}; // what allocate() was given, for start()
    bool                 restarted_ = false;
    AaSchedule      schedule_;
    cudaStream_t    stream_ = nullptr;
    AaWaterArrays   W_{};
    AaSoluteArrays  S_{};
    AaGroupsDev     groups_{};

    AaTailParams*         d_params_  = nullptr;
    gmx5x::CouplingState* d_couple_  = nullptr;
    AaBoxState*           d_box_     = nullptr;
    AaAccumulatorsV3*     d_acc_     = nullptr;
    AaMove*               d_move_    = nullptr;
    AaRecordV3*           d_ring_    = nullptr;
    int64_t*              d_records_ = nullptr;

    std::map<std::string, cudaGraphExec_t> graphs_;
    std::vector<void*>                     owned_;
    size_t                                 bytes_ = 0, bondedBytes_ = 0;
    int                                    ringSize_ = 0;
    int64_t                                taken_ = 0, queued_ = 0;
    std::array<Slot, kSlots>               slots_{};
    std::array<cudaEvent_t, kAhead>        passed_{};
    int*                                   h_flags_ = nullptr;
    float3*                                h_box_   = nullptr;
    bool                                   boxMoved_ = false;
    float                                  shortest_ = 0.99f; // see boxMoved()
};

#endif // __CUDACC__

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_ENGINE_CUH
