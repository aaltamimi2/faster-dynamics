// CG-V79: temperature, pressure and centre-of-mass motion (SOLIS).
//
// Up to 8 temperature groups (V-rescale); up to 4 groups for the removal of centre-of-mass motion, and beads outside of all of them; Berendsen,
// C-rescale and Parrinello-Rahman in every box coupling that stock GROMACS has for them. Formulas, random numbers and order are those of stock at
// 05a553da8a (coupling.cpp, tgroup.cpp, vcm.cpp, md.cpp), in double precision.
//
// Everything is decided at the end of a step, in one launch (couplingKernel):
//   end of step s   1. kinetic energies per group: v(s+1/2) becomes the new half step, the one before it the old one
//                   2. pressure of step s from both half steps, all virials of step s and the box that the forces of step s saw
//                   3. velocity of the centre of mass per group
//                   4. box of step s+1. Berendsen and C-rescale: from the pressure of 2. Parrinello-Rahman: from the box velocity of 6, one step before
//                   5. record for the host, with code of the step loop
//                   6. for the update of step s+1: V-rescale factors; for Parrinello-Rahman the new box velocity and its friction
//   all beads       x = x mu;  v = (v - vcm) / mu for C-rescale, v = v - vcm for all others (moveKernel, only on steps that need it)
// The update of step s+1 is then  v = lambda[group] v - friction v + dt f / m,  with the old v in both terms.
//
// Start of a run, from a checkpoint or not: startCoupling() on the host, then couplingKernel once with offset -1 and only `thermostat` and `boxSpeed`
// of couplingStep(first step - 1): point 6 with the same machine code as in a run that goes on. Stock's checkpoint has floats, so box, box velocity,
// pressure and kinetic energies are rounded to floats whenever they are written here, and a restart has the same bits.
//
// Random numbers depend on nothing but the settings and the step. So a rare launch makes them for the next 256 coupling steps (CouplingNumbers), with the
// same functions that couplingKernel uses without it: their logarithms and roots in FP64 were more than half of its time.
#ifndef GMX5X_SOLIS_V79_COUPLING_CUH
#define GMX5X_SOLIS_V79_COUPLING_CUH

#include "orion_v79_state.cuh"

#include <math.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace gmx5x
{
namespace v79
{

// Lives on the device
struct CouplingState
{
    double box[3] = {}, boxVelocity[3] = {}; // State::box points here
    double pressure[9] = {};                 // bar, of the last step that needed it, tail correction included
    double half[kMaxTcGroups][6] = {}, halfOld[kMaxTcGroups][6] = {}; // kinetic energies of the last two half steps
    double thermostatWork[kMaxTcGroups] = {}, barostatWork = 0.0;     // stock's therm_integral and baros_integral
    // Stock decides point 6 at the start of the next step. Its checkpoint has the values before it.
    double thermostatWorkBefore[kMaxTcGroups] = {}, boxVelocityBefore[3] = {};
    double lastBox[3] = {};                  // of the last forces
    float  lambda[kMaxTcGroups] = { 1, 1, 1, 1, 1, 1, 1, 1 }, friction[3] = {}; // for the next update
};

namespace coupling // only for this file
{
constexpr int    kThreads     = 64;
constexpr int    kAhead       = 256; // coupling steps whose random numbers one launch makes
constexpr double kMostScaling = 0.1; // a box edge that changes by more than this in one coupling step belongs to a run that has blown up
constexpr double kBoltz   = 1.380649e-23 * 6.02214076e23 / 1e3;                          // kJ/(mol K), stock's units.h
constexpr double kPresfac = 1.0 / (1e5 * 1e-9 * 1e-12 * 1e-12 / 1.66053906660e-27);      // bar per kJ/(mol nm^3)

// ------------------------------------------------------------------------------------------------------------ stock's random numbers
// ThreeFry2x64 with 20 rounds, the second word counts the blocks of a step (threefry.h). Numbers in FP32, as in stock with mixed precision.
class Random
{
public:
    enum Domain : uint64_t { Thermostat = 0x5000, Barostat = 0x6000 }; // gmx::RandomDomain

    V79_HD Random(int64_t seed, Domain domain, int64_t step) : key0_(uint64_t(seed)), key1_(uint64_t(domain) | uint64_t(63) << 57), step_(uint64_t(step)) { block(); }
    V79_HD float uniform(float a, float b)
    {
        if (used_ == 2) ++blocks_, block();
        const float r = float(used_++ ? word1_ : word0_) * 0x1p-64f;
        return (b - a) * (r == 1.0f ? 0.0f : r) + a;
    }
    struct Second // normal numbers come in pairs
    {
        float value = 0.0f;
        bool  there = false;
    };
    V79_HD float normal(Second& second)
    {
        if (second.there)
        {
            second.there = false;
            return second.value;
        }
        float u, v, s;
        do
        {
            u = uniform(-1.0f, 1.0f);
            v = uniform(-1.0f, 1.0f);
            s = u * u + v * v;
        } while (s > 1.0f || s == 0.0f);
        s            = float(sqrt(-2.0 * log(double(s)) / double(s)));
        second.value = v * s;
        second.there = true;
        return u * s;
    }
    // Gamma distribution for alpha > 1 (gammadistribution.h)
    V79_HD float gamma(float alpha)
    {
        Second      second;
        const float d = alpha - 1.0f / 3.0f, c = 1.0f / 3.0f * (1.0f / float(sqrt(double(d))));
        while (true)
        {
            float x, v;
            do
            {
                x = normal(second);
                v = 1.0f + c * x;
            } while (v <= 0.0f);
            v             = v * v * v;
            const float u = uniform(FLT_MIN, 1.0f), y = x * x;
            if (u < 1.0f - 0.0331f * y * y || float(log(double(u))) < 0.5f * y + d * (1.0f - v + float(log(double(v))))) return d * v;
        }
    }

private:
    V79_HD static void rounds(uint64_t& a, uint64_t& b, int r0, int r1, int r2, int r3)
    {
        const auto mix = [&](int r) { a += b, b = (b << r | b >> (64 - r)) ^ a; };
        mix(r0), mix(r1), mix(r2), mix(r3);
    }
    V79_HD void block()
    {
        const uint64_t k2 = 0x1bd11bdaa9fc1a22ull ^ key0_ ^ key1_;
        uint64_t       a = step_ + key0_, b = blocks_ + key1_;
        rounds(a, b, 16, 42, 12, 31), a += key1_, b += k2 + 1;
        rounds(a, b, 16, 32, 24, 21), a += k2, b += key0_ + 2;
        rounds(a, b, 16, 42, 12, 31), a += key0_, b += key1_ + 3;
        rounds(a, b, 16, 32, 24, 21), a += key1_, b += k2 + 4;
        rounds(a, b, 16, 42, 12, 31), word0_ = a + k2, word1_ = b + key0_ + 5;
        used_ = 0;
    }
    uint64_t key0_, key1_, step_, blocks_ = 0, word0_ = 0, word1_ = 0;
    int      used_ = 0;
};

// ------------------------------------------------------------------------------------------------------------------------- formulas
V79_HD bool coupled(const CouplingSettings& p, int g) { return p.tauT[g] >= 0.0 && p.nrdf[g] > 0.0; }
// V-rescale for the update of `step`, first part: what doesn't depend on the state of the run. All groups use the same random numbers, as in stock.
struct ThermostatDraw
{
    int64_t step;
    double  target, gain, each, factor, first; // kinetic energy that the numbers lead to, 1 - factor, energy per degree of freedom, exp(-1 / tau), first number
};
V79_HD ThermostatDraw thermostatDraw(const CouplingSettings& p, int g, int64_t step)
{
    const float    freedom = float(p.nrdf[g]), target = float(double(float(0.5 * p.refT[g] * kBoltz)) * p.nrdf[g]);
    const float    tau    = float(p.tauT[g] / (double(p.nsttcouple) * p.dt));
    const float    factor = tau > 0.1f ? float(exp(-1.0 / double(tau))) : 0.0f, others = freedom - 1.0f;
    Random         random(p.seed, Random::Thermostat, step);
    Random::Second second;
    const float    first = random.normal(second);
    float          sum   = 0.0f; // of the squares of `others` normal numbers
    if (others < 2.0f + 0.0001f)
        for (int i = int(others + 0.5f); i > 0; --i)
        {
            const float a = random.normal(second);
            sum += a * a;
        }
    else sum = float(2.0 * double(random.gamma(float(0.5 * double(others)))));
    const float noise = sum + first * first;
    return { step, double(target) * double(noise) / double(freedom), 1.0 - double(factor), double(target) / double(freedom), double(factor), double(first) };
}
// Second part: factor of the velocities of a group whose kinetic energy is `kinetic` (vrescale_resamplekin)
V79_HD float thermostatFactor(const ThermostatDraw& r, double kinetic, double& work)
{
    const float now = float(kinetic), next = float(double(now) + r.gain * (r.target - double(now)) + 2.0 * r.first * sqrt(double(now) * r.each * r.gain * r.factor));
    work -= double(next - now);
    return next <= 0.0f ? 0.0f : float(sqrt(double(next) / double(now)));
}

// Place of the element c of 9 in a symmetric tensor of 6
V79_HD int symmetricPlace(int c) { return c / 3 == c % 3 ? c / 3 : c / 3 + c % 3 + 2; }
// Stock adds the tail correction to the virial of the forces, so pressure and work of the barostat both see it.
V79_HD double tailVirial(const CouplingSettings& p, double volume) { return -0.5 * p.tailPressure / (volume * kPresfac); }

// C-rescale for edge d in a coupling step, first part: what doesn't depend on the state of the run
struct BarostatDraw
{
    int64_t step;
    double  rate, heat, random; // compressibility times period over tau-p, 2 kT of it in bar nm^3, random number
};
V79_HD double couplingRate(const CouplingSettings& p, int d) { return p.compress[d] * (double(p.nstpcouple) * p.dt) / p.tauP; }
V79_HD BarostatDraw barostatDraw(const CouplingSettings& p, int d, int64_t step)
{
    Random         random(p.seed, Random::Barostat, step);
    Random::Second pair;
    const double   rate = couplingRate(p, d), first = double(random.normal(pair)), second = double(random.normal(pair));
    const bool     alone = p.boxCoupling != BoxCoupling::Isotropic && (d == 2 || p.boxCoupling == BoxCoupling::Anisotropic);
    return { step, rate, 2.0 * fmax(p.ensembleT * kBoltz, 0.0) * rate * kPresfac, alone ? second : first };
}
// Berendsen and C-rescale: factor of edge d in a coupling step (calculateScalingMatrixImplDetail). Berendsen doesn't need `r`.
V79_HD double edgeScaling(const CouplingSettings& p, const BarostatDraw& r, const double* pres, const double* box, int d)
{
    const bool   iso = p.boxCoupling == BoxCoupling::Isotropic, tension = p.boxCoupling == BoxCoupling::SurfaceTension;
    const bool   plane = d < 2 && !iso && p.boxCoupling != BoxCoupling::Anisotropic; // x and y together
    const double now = iso ? (pres[0] + pres[4] + pres[8]) / 3.0 : plane ? 0.5 * (pres[0] + pres[4]) : pres[4 * d];
    if (p.barostat == Barostat::Berendsen)
    {
        const double period = double(p.nstpcouple) * p.dt, factor = couplingRate(p, d);
        if (!tension) return 1.0 - factor * (p.refP[d] - now) / 3.0;
        const double alongZ = p.compress[2] != 0.0 ? period / p.tauP * (p.refP[2] - pres[8]) : 0.0, muZ = 1.0 - p.compress[2] * alongZ;
        return d == 2 ? muZ : 1.0 + factor * (p.refP[d] / (muZ * box[2]) - (pres[8] + alongZ - now)) / 2.0;
    }
    const double heat   = r.heat / (box[0] * box[1] * box[2]);
    const double noise  = iso ? sqrt(heat) * r.random / 3.0 : plane ? sqrt(2.0 * heat / 3.0) / 2.0 * r.random : sqrt(heat / 3.0) * r.random;
    const double target = tension && plane ? p.refP[2] - p.refP[d] / box[2] : p.refP[d];
    return exp(-r.rate * (target - now) / 3.0 + noise);
}

// The box shape that stock restores after every change (do_box_rel), for a box or for its velocity
V79_HD double keepShape(const CouplingSettings& p, double alongX, double edge, int d)
{
    if (d == 1 && (p.boxCoupling == BoxCoupling::Isotropic || p.boxCoupling == BoxCoupling::SemiIsotropic)) return alongX * p.shape[0];
    if (d == 2 && p.boxCoupling == BoxCoupling::Isotropic) return alongX * p.shape[1];
    return edge;
}

// Parrinello-Rahman: inverse mass of edge d, without kPresfac as in stock (calcParrinelloRahmanInvMass)
V79_HD double edgeInverseMass(const CouplingSettings& p, const double* box, int d)
{
    constexpr double pi = 3.14159265358979323846;
    return 4.0 * pi * pi * p.compress[d] / (3.0 * p.tauP * p.tauP * fmax(fmax(box[0], box[1]), box[2]));
}
// Acceleration of edge d (parrinellorahman_pcoupl). In a tilted box the pressure below the diagonal takes part.
V79_HD double edgeAcceleration(const CouplingSettings& p, const double* pres, const double* box, int d)
{
    const double xy = p.tilt[0], xz = p.tilt[1], yz = p.tilt[2], volume = box[0] * box[1] * box[2], w = edgeInverseMass(p, box, d);
    double       more[3];
    for (int i = 0; i < 3; ++i)
    {
        more[i] = pres[4 * i] - p.refP[i];
        if (p.boxCoupling == BoxCoupling::SurfaceTension && i < 2) more[i] = 0.5 * (pres[0] + pres[4]) - (pres[8] - p.refP[i] / box[i]); // box[i], not cz, is stock's
    }
    const double t[3] = { more[0] / box[0] - pres[3] * xy / box[1] + pres[6] * (xy * yz - xz) / box[2], more[1] / box[1] - pres[7] * yz / box[2], more[2] / box[2] };
    if (p.boxCoupling == BoxCoupling::Isotropic) return w * box[d] * (box[0] * box[1] * t[2] + box[0] * t[1] * box[2] + t[0] * box[1] * box[2]) / 3.0;
    if (p.boxCoupling == BoxCoupling::Anisotropic || d == 2) return w * volume * t[d];
    return w * box[d] * box[2] * (box[0] * t[1] + t[0] * box[1]) / 2.0;
}
} // namespace coupling

// -------------------------------------------------------------------------------------------------------------------- for the step loop
// What the coupling needs of a step. energiesNow: this step gets a record. energiesNext: the next step gets one, or a checkpoint follows on this step.
V79_HD CouplingStep couplingStep(const CouplingSettings& p, int64_t step, bool energiesNow, bool energiesNext)
{
    const auto due      = [](int64_t s, int32_t period) { return period > 0 && s % period == 0; };
    const bool barostat = p.barostat != Barostat::None, rahman = p.barostat == Barostat::ParrinelloRahman;
    bool       couples  = false;
    for (int g = 0; g < p.nTc; ++g) couples = couples || (p.tauT[g] >= 0.0 && p.nrdf[g] > 0.0);
    CouplingStep k;
    k.record     = energiesNow;
    k.pressure   = energiesNow || (barostat && due(step, p.nstpcouple));
    k.thermostat = couples && due(step, p.nsttcouple);
    k.kinetic    = k.pressure || k.thermostat || energiesNext || (barostat && due(step + 1, p.nstpcouple));
    k.stopCom    = p.nCom > 0 && due(step, p.nstcomm);
    k.boxSpeed   = rahman && due(step, p.nstpcouple);
    k.scaleBox   = rahman ? due(step + p.nstpcouple - 1, p.nstpcouple) : barostat && due(step, p.nstpcouple);
    k.planar     = k.pressure && !k.record && !rahman && p.boxCoupling != BoxCoupling::Anisotropic;
    return k;
}

// What stock adds to the total energy for its conserved energy (NPT_energy), kJ/mol. All values from the same record.
V79_HD double couplingEnergy(const CouplingSettings& p, const double* thermostatWork, double barostatWork, const double* box, const double* boxVelocity)
{
    double sum = p.barostat == Barostat::Berendsen || p.barostat == Barostat::CRescale ? barostatWork : 0.0;
    for (int g = 0; g < p.nTc; ++g) sum += thermostatWork[g];
    if (p.barostat != Barostat::ParrinelloRahman) return sum;
    for (int d = 0; d < 3; ++d)
    {
        const double w = coupling::edgeInverseMass(p, box, d);
        if (w > 0.0) sum += 0.5 * boxVelocity[d] * boxVelocity[d] / (w * coupling::kPresfac);
    }
    return sum + box[0] * box[1] * box[2] * (p.refP[0] + p.refP[1] + p.refP[2]) / (3.0 * coupling::kPresfac);
}

// Refuses, with the reason, whatever this file can't do exactly as stock.
inline void checkCoupling(const CouplingSettings& p)
{
    demand(p.dt > 0.0, "dt", "the time step must be positive");
    demand(p.nTc >= 1 && p.nTc <= kMaxTcGroups, "tc-grps", "1 to 8 temperature groups are possible");
    demand(p.nCom >= 0 && p.nCom <= kMaxComGroups, "comm-grps", "at most 4 groups for the removal of centre-of-mass motion are possible");
    demand(p.nCom == 0 || p.nstcomm > 0, "comm-grps", "the removal of centre-of-mass motion needs nstcomm > 0");
    for (int g = 0; g < p.nTc; ++g)
    {
        if (!coupling::coupled(p, g)) continue;
        demand(p.nsttcouple > 0, "tcoupl", "the thermostat needs nsttcouple > 0");
        // Below three, thermostatDraw() adds up single random numbers, and there are only whole numbers of them. vrescale_sumnoises() of stock ends the run there, with this limit
        const float others = float(p.nrdf[g]) - 1.0f;
        if (others < 2.0f + 0.0001f && std::fabs(others - std::rint(others)) > 0.0001f)
            throw Refusal("tc-grps", "temperature group " + std::to_string(g + 1) + " has " + std::to_string(p.nrdf[g])
                          + " degrees of freedom. Below 3, v-rescale needs a whole number, in GROMACS as well: put these few beads into a larger group", true);
    }
    if (p.barostat == Barostat::None) return;
    const bool iso = p.boxCoupling == BoxCoupling::Isotropic, aniso = p.boxCoupling == BoxCoupling::Anisotropic;
    demand(p.nstpcouple > 0 && p.tauP > 0.0, "pcoupl", "nstpcouple and tau-p must be positive");
    for (int d = 0; d < 3; ++d) demand(p.compress[d] >= 0.0, "pcoupl", "a compressibility is negative");
    demand(aniso || (p.refP[0] == p.refP[1] && p.compress[0] == p.compress[1]), "pcoupl", "x and y need the same pressure and compressibility");
    demand(!iso || (p.refP[0] == p.refP[2] && p.compress[0] == p.compress[2]), "pcoupl", "isotropic coupling needs the same pressure and compressibility along z");
    demand(p.barostat != Barostat::CRescale || !aniso, "pcoupl", "stock GROMACS has no anisotropic C-rescale");
    demand(p.barostat != Barostat::CRescale || p.ensembleT >= 0.0, "pcoupl", "C-rescale needs an ensemble temperature (the same ref-t in all groups)");
    demand(p.barostat != Barostat::ParrinelloRahman || iso || p.boxCoupling == BoxCoupling::SemiIsotropic || (p.tilt[0] == 0.0 && p.tilt[1] == 0.0 && p.tilt[2] == 0.0), "tilted-box",
           "anisotropic and surface tension Parrinello-Rahman change the angles of a tilted box, use isotropic or semi-isotropic coupling");
}

// The state before the first launch (offset -1). Without a checkpoint `half` has to be the kinetic energies of the start velocities, per group in the
// order xx yy zz xy xz yz: from stock's own start of a run, or let that launch take them from CouplingSums::kinetic by setting `kinetic` for it.
inline CouplingState startCoupling(const Box& box, const CouplingCheckpoint& c)
{
    CouplingState s;
    const auto    copy = [](const double* from, double* to, int n) { for (int i = 0; i < n; ++i) to[i] = double(float(from[i])); };
    copy(box.edge.data(), s.box, 3), copy(s.box, s.lastBox, 3), copy(c.boxVelocity, s.boxVelocity, 3), copy(c.pressure, s.pressure, 9);
    copy(c.half[0], s.half[0], kMaxTcGroups * 6), copy(c.half[0], s.halfOld[0], kMaxTcGroups * 6);
    for (int g = 0; g < kMaxTcGroups; ++g) s.thermostatWork[g] = c.thermostatWork[g];
    s.barostatWork = c.barostatWork;
    return s;
}
// What a checkpoint after the last step has to hold. The box is CouplingState::box.
inline CouplingCheckpoint saveCoupling(const CouplingState& s)
{
    CouplingCheckpoint c;
    c.fromCheckpoint = true;
    for (int i = 0; i < kMaxTcGroups * 6; ++i) c.half[i / 6][i % 6] = s.half[i / 6][i % 6];
    for (int g = 0; g < kMaxTcGroups; ++g) c.thermostatWork[g] = s.thermostatWorkBefore[g];
    for (int d = 0; d < 3; ++d) c.boxVelocity[d] = s.boxVelocityBefore[d];
    for (int i = 0; i < 9; ++i) c.pressure[i] = s.pressure[i];
    c.barostatWork = s.barostatWork;
    return c;
}

#ifdef __CUDACC__
// ------------------------------------------------------------------------------------------------------------------------ on the device
// An FP64 instruction keeps the units of a consumer card as busy for one thread as for a whole warp, so groups, edges and words are spread over
// threads: warp 0 does pressure, box and record, warp 1 the thermostat, at the same time.
struct CouplingShared
{
    // for the record: everything of the step that ends
    double half[kMaxTcGroups * 6], halfOld[kMaxTcGroups * 6]; // kinetic energies of the two half steps; the full step has their mean
    double thermostatWork[kMaxTcGroups], barostatWork;
    double kinetic[9], virial[9], pressure[9];    // of the full step, all groups; virial of all forces, tail and constraints
    double box[3], nextBox[3], boxVelocity[3];    // box of the forces, box from now on, velocity that belongs to it
    float  lambda[kMaxTcGroups];                  // that the update of this step has used
    // work space
    double mu[3], speed[3];
};

// First parts of the coupling steps to come. Entry i belongs to the end of step first + i periods; [0] thermostat, [1] barostat.
struct CouplingAhead
{
    int64_t                  first[2];
    coupling::ThermostatDraw thermostat[coupling::kAhead][kMaxTcGroups];
    coupling::BarostatDraw   barostat[coupling::kAhead][3];
};
// One thread for each coupling step, one block for each group and edge
template<class = void>
__global__ void __launch_bounds__(coupling::kAhead) aheadKernel(const CouplingSettings* __restrict__ d_p, CouplingAhead* __restrict__ d_ahead, const int64_t thermostat, const int64_t barostat)
{
    using namespace coupling;
    const CouplingSettings& p = *d_p;
    const int               i = threadIdx.x, g = blockIdx.x, d = g - p.nTc;
    if (d < 0 && coupled(p, g)) d_ahead->thermostat[i][g] = thermostatDraw(p, g, thermostat + int64_t(i) * p.nsttcouple + 1); // for the update after that step
    if (d >= 0 && p.barostat == Barostat::CRescale) d_ahead->barostat[i][d] = barostatDraw(p, d, barostat + int64_t(i) * p.nstpcouple);
    if (i == 0 && g == 0) d_ahead->first[0] = thermostat, d_ahead->first[1] = barostat;
}

// Keeps the table filled. The steps of a graph read it, but reach() itself never belongs into a graph.
class CouplingNumbers
{
public:
    static constexpr int kSteps = 128; // that one call of reach() is good for

    CouplingNumbers(const CouplingSettings& p, cudaStream_t stream) : p_(p), barostat_(p.barostat == Barostat::CRescale)
    {
        const char* way = std::getenv("GMX5X_NUMBERS"); // for measurements. now: every coupling launch makes its own numbers
        if (way && std::strcmp(way, "now") && std::strcmp(way, "ahead")) throw Refusal("GMX5X_NUMBERS", std::string("ahead or now, not ") + way);
        if (way && !std::strcmp(way, "now")) return;
        for (int g = 0; g < p.nTc; ++g) thermostat_ = thermostat_ || coupling::coupled(p, g);
        if (!thermostat_ && !barostat_) return;
        require(cudaMalloc(reinterpret_cast<void**>(&d_ahead_), sizeof(CouplingAhead)));
        require(cudaMemsetAsync(d_ahead_, 0x80, sizeof(CouplingAhead), stream)); // steps that no run has, so an entry that nobody has written is seen
    }
    ~CouplingNumbers() { cudaFree(d_ahead_); }
    CouplingNumbers(const CouplingNumbers&) = delete;
    CouplingNumbers& operator=(const CouplingNumbers&) = delete;

    // Before the launches of the steps from `step` on: launches aheadKernel if the numbers don't reach to the end of step + kSteps - 1, or if `anew`.
    // The end of step - 1 is included, for the start of a run.
    void reach(cudaStream_t stream, const CouplingSettings* d_p, int64_t step, bool anew = false)
    {
        if (!d_ahead_ || (!anew && step > from_ && step + kSteps <= to_)) return;
        from_                    = step - 1;
        const auto    multiple   = [&](int64_t n) { const int64_t r = from_ % n; return r > 0 ? from_ + n - r : from_ - r; }; // the first one from there on
        const int64_t thermostat = thermostat_ ? multiple(p_.nsttcouple) : 0, barostat = barostat_ ? multiple(p_.nstpcouple) : 0;
        to_ = INT64_MAX; // the first step without numbers
        if (thermostat_) to_ = thermostat + int64_t(coupling::kAhead) * p_.nsttcouple;
        if (barostat_) to_ = std::min(to_, barostat + int64_t(coupling::kAhead) * p_.nstpcouple);
        aheadKernel<><<<p_.nTc + 3, coupling::kAhead, 0, stream>>>(d_p, d_ahead_, thermostat, barostat);
        require(cudaGetLastError());
    }
    const CouplingAhead* table() const { return d_ahead_; } // for couplingKernel; nullptr: it makes the numbers itself

private:
    static_assert(coupling::kAhead > kSteps, "with a period of 1 the table has to hold the steps of one graph and the one before");
    static void require(cudaError_t e)
    {
        if (e == cudaErrorMemoryAllocation) (void)cudaGetLastError(); // the loop may go on with other plans, and the next check of a launch would find this error again
        if (e == cudaErrorMemoryAllocation) throw NoRoom("the card has no memory left for the random numbers of the coupling");
        if (e != cudaSuccess) throw std::runtime_error(std::string("random numbers of the coupling: ") + cudaGetErrorString(e));
    }

    const CouplingSettings p_;
    bool                   thermostat_ = false, barostat_ = false;
    int64_t                from_ = INT64_MAX, to_ = INT64_MIN;
    CouplingAhead*         d_ahead_ = nullptr;
};

// Writer is code of the step loop: a small struct with  __device__ void operator()(int lane, const CouplingShared& now) const,  called by the 32
// threads of warp 0 between points 4 and 6, only on steps with `record`. It may use __syncwarp() and read all of State::acc.
struct NoRecord
{
    __device__ void operator()(int, const CouplingShared&) const {}
};

template<class Writer>
__global__ void __launch_bounds__(coupling::kThreads, 1)
        couplingKernel(const Step now, const CouplingSettings p, const State st, CouplingState* __restrict__ d_state, Move* __restrict__ d_move, const CouplingAhead* __restrict__ d_ahead,
                       const Writer writer)
{
    using namespace coupling;
    __shared__ CouplingShared s;
    const CouplingStep        k    = now.couple;
    const CouplingSums&       sums = st.acc->sums;
    CouplingState&            cs   = *d_state;
    const int                 t    = threadIdx.x, lane = t & 31;
    const int64_t             step = *st.epochStart + now.offset;
    constexpr int             kinds = kMaxTcGroups * 6, words = int(offsetof(Accumulators, flags) / sizeof(double));
    static_assert(kMaxTcGroups * 8 <= kThreads && offsetof(Accumulators, flags) % sizeof(double) == 0, "too few threads");
    // 0. Ask for everything now, use it later: the reads run at the same time, and a thread waits once instead of a dozen times
    const bool front = t < 32, box = front && lane < 3, tensor = front && lane < 9 && k.pressure, moves = front && lane < kMaxComGroups * 3, heats = !front && lane < kMaxTcGroups;
    // entry for the end of this step. If the table doesn't have it, any other one: its step tells
    const auto entry = [&](int table, int period) { return min(uint32_t(step - d_ahead->first[table]) / uint32_t(period), uint32_t(kAhead - 1)); };
    const int  place = tensor ? symmetricPlace(lane) : 0;
    double     pressureBefore = 0.0, forces = 0.0, mesh = 0.0, pull = 0.0, bias = 0.0, constraints = 0.0, momentum = 0.0, mass = 0.0, edgeNow = 0.0, edgeSpeed = 0.0, barostatWork = 0.0;
    if (front && lane < 9) pressureBefore = cs.pressure[lane];
    if (tensor) forces = sums.virialForces[place], mesh = sums.virialMesh[place], pull = sums.virialPull[lane], bias = sums.virialBias[lane], constraints = sums.virialConstraints[place];
    if (moves && k.stopCom) momentum = sums.com[lane / 3][lane % 3], mass = sums.com[lane / 3][3];
    if (box) edgeNow = cs.box[lane], edgeSpeed = cs.boxVelocity[lane];
    if (t == 0) barostatWork = cs.barostatWork;
    BarostatDraw   aheadBox{ -1, 0.0, 0.0, 0.0 };
    ThermostatDraw aheadHeat{};
    if (d_ahead && box && k.scaleBox && p.barostat == Barostat::CRescale) aheadBox = d_ahead->barostat[entry(1, p.nstpcouple)][lane];
    if (d_ahead && heats && k.thermostat && lane < p.nTc) aheadHeat = d_ahead->thermostat[entry(0, p.nsttcouple)][lane];

    // 1. half steps
    if (t < kinds)
    {
        const int g = t / 6, c = t % 6;
        double    fresh = cs.half[g][c], old = cs.halfOld[g][c];
        if (k.kinetic)
        {
            old              = fresh;
            fresh            = double(float(sums.kinetic[g][c]));
            cs.half[g][c]    = fresh;
            cs.halfOld[g][c] = old;
        }
        s.half[t]    = fresh;
        s.halfOld[t] = old;
    }
    else if (t < kinds + kMaxTcGroups) s.thermostatWork[t - kinds] = cs.thermostatWork[t - kinds];
    else s.lambda[t - kinds - kMaxTcGroups] = cs.lambda[t - kinds - kMaxTcGroups];
    __syncthreads();

    if (t >= 32)
    {
        // 6. V-rescale
        if (lane < kMaxTcGroups)
        {
            const double* h      = s.half + 6 * lane;
            const double  before = s.thermostatWork[lane], kinetic = h[0] + h[1] + h[2];
            double        work   = before;
            float         lambda = 1.0f;
            if (k.thermostat && lane < p.nTc && coupled(p, lane) && kinetic > 0.0)
            {
                const ThermostatDraw r = d_ahead ? aheadHeat : thermostatDraw(p, lane, step + 1);
                if (r.step == step + 1) lambda = thermostatFactor(r, kinetic, work);
                else atomicOr(&st.acc->flags, uint32_t(kOrder));
            }
            cs.lambda[lane]               = lambda;
            cs.thermostatWorkBefore[lane] = before;
            cs.thermostatWork[lane]       = work;
        }
    }
    else
    {
        // 2. pressure
        if (lane < 3) s.box[lane] = edgeNow, s.boxVelocity[lane] = edgeSpeed;
        if (lane == 0) s.barostatWork = barostatWork;
        __syncwarp();
        const double volume = s.box[0] * s.box[1] * s.box[2];
        if (lane < 9)
        {
            double pressure = pressureBefore;
            if (k.pressure)
            {
                const int c   = place;
                double    sum = 0.0;
                for (int g = 0; g < p.nTc; ++g) sum += p.nrdf[g] > 0.0 ? 0.5 * (s.half[6 * g + c] + s.halfOld[6 * g + c]) : 0.0;
                const double virial = forces + mesh + pull + bias + (lane % 4 == 0 ? tailVirial(p, volume) : 0.0) + constraints;
                pressure            = double(float((sum - virial) * (2.0 * kPresfac / volume)));
                s.kinetic[lane]     = sum;
                s.virial[lane]      = virial;
                cs.pressure[lane]   = pressure;
                if (!isfinite(pressure)) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
            }
            s.pressure[lane] = pressure;
        }
        // 3. velocity of the centre of mass
        if (lane < kMaxComGroups * 3)
        {
            const int    g = lane / 3, d = lane % 3;
            (&d_move->vcm[g].x)[d] = k.stopCom && g < p.nCom && mass > 0.0 ? float(momentum / mass) : 0.0f;
        }
        else if (lane < kMaxComGroups * 3 + 3) (&d_move->vcm[kNoComGroup].x)[lane - kMaxComGroups * 3] = 0.0f;
        __syncwarp();

        // 4. box
        const bool rahman = p.barostat == Barostat::ParrinelloRahman;
        if (lane < 3)
        {
            const double edge = s.box[lane], period = double(p.nstpcouple) * p.dt;
            float        mu = 1.0f, inverse = 1.0f;
            double       next = edge;
            if (k.scaleBox)
            {
                BarostatDraw r{ step, 0.0, 0.0, 0.0 };
                if (p.barostat == Barostat::CRescale) r = d_ahead ? aheadBox : barostatDraw(p, lane, step);
                if (r.step != step) atomicOr(&st.acc->flags, uint32_t(kOrder));
                s.speed[lane] = rahman ? edge + period * s.boxVelocity[lane] : r.step == step ? edge * edgeScaling(p, r, s.pressure, s.box, lane) : edge;
                __syncwarp(7u);
                // stock scales the positions with the plain factor of a barostat and restores the shape of the box afterwards; for Parrinello-Rahman before
                const double kept   = keepShape(p, s.speed[0], s.speed[lane], lane);
                const double factor = (rahman ? kept : s.speed[lane]) / edge;
                s.mu[lane]          = factor;
                __syncwarp(7u);
                const double most = fmax(fmax(fabs(s.mu[0] - 1.0), fabs(s.mu[1] - 1.0)), fabs(s.mu[2] - 1.0)), sum = s.mu[0] + s.mu[1] + s.mu[2];
                if (most < kMostScaling && isfinite(sum))
                {
                    mu      = float(factor);
                    inverse = p.barostat == Barostat::CRescale ? float(1.0 / factor) : 1.0f;
                    next    = double(float(kept));
                    if (lane == 0)
                    {
                        if (!rahman)
                        {
                            const double work = s.barostatWork - 2.0 * ((s.mu[0] - 1.0) * s.virial[0] + (s.mu[1] - 1.0) * s.virial[4] + (s.mu[2] - 1.0) * s.virial[8]);
                            s.barostatWork    = work;
                            cs.barostatWork   = work;
                        }
                        if (most > 0.01) atomicOr(&st.acc->flags, uint32_t(kWarnScaling));
                    }
                }
                else if (lane == 0) atomicOr(&st.acc->flags, uint32_t(isfinite(sum) ? kBoxJump : kNonFinite));
            }
            s.nextBox[lane]          = next;
            cs.lastBox[lane]         = edge;
            cs.box[lane]             = next;
            (&d_move->mu.x)[lane]    = mu;
            (&d_move->invMu.x)[lane] = inverse;
        }
        __syncwarp();

        // 5. record
        if (k.record) writer(lane, s);
        __syncwarp();

        // 6. Parrinello-Rahman
        if (lane < 3)
        {
            double speed = s.boxVelocity[lane];
            float  rub   = 0.0f;
            cs.boxVelocityBefore[lane] = speed;
            if (k.boxSpeed)
            {
                const double period = double(p.nstpcouple) * p.dt;
                s.speed[lane] = speed + period * edgeAcceleration(p, s.pressure, s.nextBox, lane);
                __syncwarp(7u);
                const double kept = double(float(keepShape(p, s.speed[0], s.speed[lane], lane))), change = period * kept / s.nextBox[lane];
                s.mu[lane]        = change;
                __syncwarp(7u);
                const double most = fmax(fmax(fabs(s.mu[0]), fabs(s.mu[1])), fabs(s.mu[2])), sum = s.mu[0] + s.mu[1] + s.mu[2];
                if (most < kMostScaling && isfinite(sum))
                {
                    speed = kept;
                    rub   = float(change);
                }
                else if (lane == 0) atomicOr(&st.acc->flags, uint32_t(isfinite(sum) ? kBoxJump : kNonFinite));
            }
            cs.boxVelocity[lane] = speed;
            cs.friction[lane]    = rub;
        }
    }
    __syncthreads();
    for (int i = t; i < words; i += kThreads) reinterpret_cast<double*>(st.acc)[i] = 0.0; // sums, energies, constraintSum
}

// Stock leaves frozen axes out of both.
__device__ __forceinline__ void scaleBead(float4& x, float4& v, const Move* d_move)
{
    const uint32_t word = __float_as_uint(x.w);
    const float3   mu = d_move->mu, inverseMu = d_move->invMu, c = d_move->vcm[(word >> bead::kComShift) & 7u];
    if (!(word & bead::kFrozenX)) x.x *= mu.x, v.x = (v.x - c.x) * inverseMu.x;
    if (!(word & bead::kFrozenX << 1)) x.y *= mu.y, v.y = (v.y - c.y) * inverseMu.y;
    if (!(word & bead::kFrozenX << 2)) x.z *= mu.z, v.z = (v.z - c.z) * inverseMu.z;
}
// All beads, after couplingKernel on steps with couple.moves(). With nonlinear sites and a new box see also solis_v79_move.cuh
template<bool Tilted>
__global__ void __launch_bounds__(256) moveKernel(const Step now, const State st, const Move* __restrict__ d_move)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= st.n) return;
    float4 x = st.x[i], v = st.v[i];
    scaleBead(x, v, d_move);
    st.v[i] = v;
    if (now.couple.scaleBox)
    {
        st.x[i] = x;
        const uint4 p = pack<Tilted>(x, makePacker(st.box, st.tilt));
        st.p[i] = p;
        placeCharge(st, uint32_t(i), p);
    }
}
#endif // __CUDACC__

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_SOLIS_V79_COUPLING_CUH
