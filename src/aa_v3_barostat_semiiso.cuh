// AA-v3: what follows the update of a step. Thermostat for up to 8 groups, removal of centre-of-mass motion for up to 4 groups, pressure with
// the tail correction of the Lennard-Jones potential, isotropic and semi-isotropic C-rescale (SOLIS).
//
// Formulas, random numbers and order are those of stock GROMACS 2026.4 (coupling.cpp, md_support.cpp, vcm.cpp, md.cpp). V-rescale and
// C-rescale themselves come from the sealed neon_coupling_kernels.cuh, which has had groups and both box types all along.
//
// End of step s, with the positions x(s+1) and velocities v(s+1/2) of the update:
//   1. kinetic energies per group: v(s+1/2) becomes the new half step, the one before it the old
//   2. pressure of step s from both half steps, all virials of step s and the box the forces of step s saw
//   3. velocity of the centre of mass per group
//   4. C-rescale: mu from the pressure of 2, new box
//   5. all atoms: v = (v - vcm) / mu, x = x mu
// 1 to 4 are aaCoupleStep, one thread in the launch of the step loop. 5 is aaMoveKernel. Kinetic energy and pressure therefore still contain
// the motion of the centre of mass, as in stock. The step loop (aa_v3_engine.cuh) takes all of it as class AaCoupling.
//
// The virials count every force once: M sites need nothing extra, because their force acts on O and H with the same virial. The constraint
// virial is the one of the plain forces, also when PME runs every second step; a pressure step must be a step with PME.
#ifndef GMX5X_AA_V3_BAROSTAT_SEMIISO_CUH
#define GMX5X_AA_V3_BAROSTAT_SEMIISO_CUH

#include <algorithm>
#include <cmath>
#include <math.h> // isfinite without std:: in plain g++
#include <stdexcept>
#include <string>

#include "aa_integrator.cuh"
#include "aa_v3_types.hpp"
#include "neon_coupling_kernels.cuh"

namespace gmx5x
{
namespace aa
{
namespace v3
{

constexpr int   kMoveBlock   = 128;
constexpr float kMostScaling = 0.1f; // a box edge that changes by more than this in one coupling step belongs to a run that has blown up

constexpr AaLaunchInfo kCouplingLaunches[] = {
    { "move", kBufSolX | kBufWatX | kBufSolV | kBufWatV | kBufCouple, 0, kBufSolX | kBufWatX | kBufSolV | kBufWatV, kCouplingSteps },
};

// ------------------------------------------------------------------------------------------------------------ on the host
// Settings of a run in the form of the sealed functions. Throws if stock would refuse them, or if this file cannot do them.
inline gmx5x::CouplingParams aaCouplingParams(const AaSystem& s)
{
    const AaRun&    r = s.run;
    const AaGroups& g = s.groups;
    const auto      require = [](bool good, const char* what) {
        if (!good)
        {
            throw std::runtime_error(std::string("Coupling: ") + what);
        }
    };
    require(g.nTc >= 1 && g.nTc <= kMaxTcGroups && g.nTc <= gmx5x::c_maxTcGroups, "1 to 8 temperature groups are possible");
    require(g.nCom >= 0 && g.nCom <= kMaxComGroups, "at most 4 groups for the removal of centre-of-mass motion are possible");
    require(g.waterTc >= 0 && g.waterTc < g.nTc && g.waterCom >= 0 && g.waterCom < std::max(g.nCom, 1), "the water is in a group that does not exist");
    for (const uint8_t k : s.solTc)
    {
        require(k < g.nTc, "an atom is in a temperature group that does not exist");
    }
    for (const uint8_t k : s.solCom)
    {
        require(k < std::max(g.nCom, 1), "an atom is in a centre-of-mass group that does not exist");
    }

    gmx5x::CouplingParams p;
    p.ngtc          = g.nTc;
    p.nsttcouple    = r.nsttcouple;
    p.dt            = r.dt;
    p.ldSeed        = r.ldSeed;
    p.nstcomm       = r.nstcomm;
    p.nstcalcenergy = r.nstcalcenergy;
    p.nstenergy     = r.nstenergy;
    p.stopCmLinear  = g.nCom > 0;
    bool   coupled  = false;
    double ref      = 0.0;
    for (int i = 0; i < gmx5x::c_maxTcGroups; ++i)
    {
        const bool used = i < g.nTc;
        p.nrdf[i]       = used ? g.nrdf[i] : 0.0;
        p.refT[i]       = used ? g.refT[i] : 0.0;
        p.tauT[i]       = used && r.nsttcouple > 0 ? g.tauT[i] : -1.0;
        if (used && p.nrdf[i] > 0.0 && p.tauT[i] >= 0.0)
        {
            // stock's barostat takes its noise from one temperature of the whole system and has none if the groups differ
            require(!r.pressureCoupling || !coupled || p.refT[i] == ref, "pressure coupling needs the same reference temperature in all groups");
            coupled = true;
            ref     = p.refT[i];
        }
    }
    p.pcoupleType  = !r.pressureCoupling ? gmx5x::PCoupleType::None
                     : r.semiIsotropic  ? gmx5x::PCoupleType::SemiIsotropic
                                        : gmx5x::PCoupleType::Isotropic;
    p.nstpcouple   = r.nstpcouple;
    p.tauP         = r.tauP;
    p.ensembleRefT = ref;
    for (int d = 0; d < 3; ++d)
    {
        p.refP[d]     = r.refP[d];
        p.compress[d] = r.compress[d];
    }
    if (r.pressureCoupling)
    {
        require(coupled, "pressure coupling needs a thermostat");
        require(r.nstpcouple > 0 && r.tauP > 0.0, "nstpcouple and tau-p must be positive");
        require(r.nstpcouple % std::max(r.nPme, 1) == 0, "nstpcouple must be a multiple of the period of PME, the pressure needs its virial");
        require(r.compress[0] >= 0.0 && r.compress[1] >= 0.0 && r.compress[2] >= 0.0, "a compressibility is negative");
        require(r.refP[0] == r.refP[1] && r.compress[0] == r.compress[1], "x and y need the same pressure and compressibility");
        require(r.semiIsotropic || (r.refP[0] == r.refP[2] && r.compress[0] == r.compress[2]), "isotropic coupling needs the same pressure and compressibility along z");
    }
    return p;
}

// --------------------------------------------------------------------------------------------------- host and device
// The tail correction as a virial, on each diagonal element: stock adds it to the virial of the forces, so that pressure, barostat and the
// work of the barostat all see it.
AA_HD double aaTailVirial(const AaDispCorr& tail, double volume)
{
    return -0.5 * tail.pInvV2 / (volume * gmx5x::c_presfac); // -1/2 V p
}

// Points 1 to 4 above. Uses and clears CouplingState::ekinAccum and AaAccumulatorsV3::com; the virials stay for the record of the step.
// Afterwards cs has: ekinh, ekinhOld (k.kinetic), pres in bar with the tail (k.energies or k.pressure), lastBox = box of this step,
// box = box of the next one. 'move' is always valid: ones and zeros if there is nothing to do.
AA_HD void aaCoupleStep(const gmx5x::CouplingParams& p, const AaDispCorr& tail, const AaStepV3& k, gmx5x::CouplingState& cs, AaAccumulatorsV3& acc,
                        AaBoxState& box, AaMove& move)
{
    move.mu = move.invMu = make_float3(1.0f, 1.0f, 1.0f);
    for (int g = 0; g < kMaxComGroups; ++g)
    {
        move.vcm[g] = make_float3(0.0f, 0.0f, 0.0f);
    }
    for (int d = 0; d < 3; ++d)
    {
        cs.lastBox[d] = cs.box[d];
    }

    if (k.kinetic)
    {
        gmx5x::commitHalfStepEkin(cs, p.ngtc);
        for (int g = 0; g < gmx5x::c_maxTcGroups; ++g)
        {
            for (int c = 0; c < 6; ++c)
            {
                cs.ekinAccum[g][c] = 0.0;
            }
        }
    }

    double forces[6], constraints[6];
    if (k.energies || k.pressure)
    {
        const double more = aaTailVirial(tail, cs.box[0] * cs.box[1] * cs.box[2]);
        for (int c = 0; c < 6; ++c)
        {
            forces[c]      = acc.base.virialForce[c] + acc.base.virialPme[c] + (c < 3 ? more : 0.0);
            constraints[c] = acc.base.virialConstraint[c];
        }
        gmx5x::computeFullEkinAndPressure(p, cs, forces, constraints);
    }

    if (k.stopCom)
    {
        for (int g = 0; g < kMaxComGroups; ++g)
        {
            double* c = acc.com[g]; // momentum and mass
            if (c[3] > 0.0)
            {
                move.vcm[g] = make_float3(float(c[0] / c[3]), float(c[1] / c[3]), float(c[2] / c[3]));
            }
            c[0] = c[1] = c[2] = c[3] = 0.0;
        }
    }

    if (k.pressure)
    {
        const bool  scaled = gmx5x::updateCRescale<float>(p, cs, cs.currentStep, forces, constraints);
        const float most   = fmaxf(fmaxf(fabsf(cs.mu[0] - 1.0f), fabsf(cs.mu[1] - 1.0f)), fabsf(cs.mu[2] - 1.0f));
        if (!scaled || !(most < kMostScaling) || !isfinite(cs.mu[0] + cs.mu[1] + cs.mu[2]))
        {
            // The pressure is no number or absurd, or this is no coupling step at all and the step loop is wrong: keep the box and stop the run.
            acc.base.overflowFlags |= isfinite(cs.scalarPres) ? int(kFlagBoxChange) : int(kFlagNonFinite);
            for (int d = 0; d < 3; ++d)
            {
                cs.box[d] = cs.lastBox[d];
            }
            return;
        }
        box       = aaScaledBox(box, cs.mu);
        cs.box[0] = box.box.x; // the float box of the forces is the one that counts
        cs.box[1] = box.box.y;
        cs.box[2] = box.box.z;
        move.mu    = make_float3(cs.mu[0], cs.mu[1], cs.mu[2]);
        move.invMu = make_float3(1.0f / move.mu.x, 1.0f / move.mu.y, 1.0f / move.mu.z);
    }
}

// V-rescale: the factors for the update of 'step', from the kinetic energies of the half step before it. After the record of the step before,
// because it advances thermIntegral. 'step' must be a coupling step, (step - 1) % nsttcouple = 0; otherwise all factors become 1.
AA_HD void aaNextLambda(const gmx5x::CouplingParams& p, gmx5x::CouplingState& cs, int64_t step)
{
    for (int g = 0; g < gmx5x::c_maxTcGroups; ++g)
    {
        cs.prevThermIntegral[g] = cs.thermIntegral[g];
    }
    cs.precomputedTcForStep = step;
    gmx5x::updateVRescale<float>(p, cs, step);
}

// Point 5 for one atom; .w stays
AA_HD float4 aaMovePosition(const float4& x, const AaMove& m)
{
    return make_float4(x.x * m.mu.x, x.y * m.mu.y, x.z * m.mu.z, x.w);
}
AA_HD float4 aaMoveVelocity(const float4& v, const AaMove& m, int group)
{
    const float3 c = m.vcm[group];
    return make_float4((v.x - c.x) * m.invMu.x, (v.y - c.y) * m.invMu.y, (v.z - c.z) * m.invMu.z, v.w);
}

#ifdef __CUDACC__
// One thread per water or solute atom
__global__ void __launch_bounds__(kMoveBlock)
        aaMoveKernel(const AaWaterArrays W, const AaSoluteArrays S, const AaGroupsDev groups, const AaMove* __restrict__ d_move)
{
    const AaMove m = *d_move;
    const int    i = blockIdx.x * kMoveBlock + threadIdx.x;
    if (i < W.nWaters)
    {
        const int g = groups.waterCom;
        W.wO[i]  = aaMovePosition(W.wO[i], m);
        W.wH1[i] = aaMovePosition(W.wH1[i], m);
        W.wH2[i] = aaMovePosition(W.wH2[i], m);
        W.vO[i]  = aaMoveVelocity(W.vO[i], m, g);
        W.vH1[i] = aaMoveVelocity(W.vH1[i], m, g);
        W.vH2[i] = aaMoveVelocity(W.vH2[i], m, g);
    }
    else if (i < W.nWaters + S.nSolute)
    {
        const int s = i - W.nWaters;
        S.xq[s]     = aaMovePosition(S.xq[s], m);
        S.vm[s]     = aaMoveVelocity(S.vm[s], m, groups.d_com ? groups.d_com[s] : 0);
    }
}

// Only for steps with k.stopCom or k.pressure
inline void aaEnqueueMove(const AaWaterArrays& W, const AaSoluteArrays& S, const AaGroupsDev& groups, const AaMove* d_move, cudaStream_t stream)
{
    aaMoveKernel<<<(W.nWaters + S.nSolute + kMoveBlock - 1) / kMoveBlock, kMoveBlock, 0, stream>>>(W, S, groups, d_move);
}
#endif

struct AaCoupling
{
    static gmx5x::CouplingParams params(const AaSystem& s) { return aaCouplingParams(s); }
    static AA_HD void step(const gmx5x::CouplingParams& p, const AaDispCorr& tail, const AaStepV3& k, gmx5x::CouplingState& cs, AaAccumulatorsV3& acc,
                           AaBoxState& box, AaMove& move)
    {
        aaCoupleStep(p, tail, k, cs, acc, box, move);
    }
    static AA_HD void nextLambda(const gmx5x::CouplingParams& p, gmx5x::CouplingState& cs, int64_t step) { aaNextLambda(p, cs, step); }
#ifdef __CUDACC__
    static void enqueueMove(const AaWaterArrays& W, const AaSoluteArrays& S, const AaGroupsDev& groups, const AaMove* d_move, cudaStream_t stream)
    {
        aaEnqueueMove(W, S, groups, d_move, stream);
    }
#endif
};

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif
