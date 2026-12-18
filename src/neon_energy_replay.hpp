// Host-side lossless replay of GPU-recorded RawEnergySample[] into GROMACS
// origin/main (05a553da8a) EnergyOutput, yielding 100% native .edr / .log files
// (exact running averages, sum2, Density, Volume, Enthalpy, Pres-*, Vir-*, T-*,
// Conserved En., Constr. rmsd, printAverages, printEnergyConservation).
//
// Include ONLY inside GROMACS translation units (requires GROMACS headers).
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#ifndef GMX5X_NEON_ENERGY_REPLAY_HPP
#define GMX5X_NEON_ENERGY_REPLAY_HPP

#include "neon_coupling_kernels.cuh"

#include <cstdio>
#include <functional>

#include "gromacs/fileio/enxio.h"
#include "gromacs/mdlib/coupling.h"
#include "gromacs/mdlib/energyoutput.h"
#include "gromacs/mdlib/mdoutf.h"
#include "gromacs/mdtypes/enerdata.h"
#include "gromacs/mdtypes/group.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/ifunc.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/matrix.h"
#include "gromacs/utility/real.h"
#include "gromacs/utility/vec.h"

namespace gmx5x
{

inline void unpackSym6ToTensor(const double s[6], tensor out)
{
    out[XX][XX] = static_cast<real>(s[0]);
    out[YY][YY] = static_cast<real>(s[1]);
    out[ZZ][ZZ] = static_cast<real>(s[2]);
    out[XX][YY] = out[YY][XX] = static_cast<real>(s[3]);
    out[XX][ZZ] = out[ZZ][XX] = static_cast<real>(s[4]);
    out[YY][ZZ] = out[ZZ][YY] = static_cast<real>(s[5]);
}

inline void unpackSym6ToMatrix3x3(const double s[6], gmx::Matrix3x3* out)
{
    (*out)(XX, XX) = static_cast<real>(s[0]);
    (*out)(YY, YY) = static_cast<real>(s[1]);
    (*out)(ZZ, ZZ) = static_cast<real>(s[2]);
    (*out)(XX, YY) = (*out)(YY, XX) = static_cast<real>(s[3]);
    (*out)(XX, ZZ) = (*out)(ZZ, XX) = static_cast<real>(s[4]);
    (*out)(YY, ZZ) = (*out)(ZZ, YY) = static_cast<real>(s[5]);
}

inline void packMatrix3x3ToSym6(const gmx::Matrix3x3& m, double out[6])
{
    out[0] = static_cast<double>(m(XX, XX));
    out[1] = static_cast<double>(m(YY, YY));
    out[2] = static_cast<double>(m(ZZ, ZZ));
    out[3] = static_cast<double>(m(XX, YY));
    out[4] = static_cast<double>(m(XX, ZZ));
    out[5] = static_cast<double>(m(YY, ZZ));
}

// Imports CouplingParams & initial CouplingState directly from GROMACS structures
// immediately AFTER md.cpp:620-665's pre-step compute_globals(..., startStep - 1) loop
// (which already removed initial COM velocity if enabled and populated ekind->tcstat[g].ekinh
// from v(startStep - dt/2), or loaded it from checkpoint on continuation).
// Returns false if the inputrec uses an unsupported coupling mode or ngtc > c_maxTcGroups.
inline bool importInitialCouplingState(const t_inputrec*     ir,
                                       const t_state*        state,
                                       const gmx_ekindata_t* ekind,
                                       int64_t               startStep,
                                       CouplingParams&       outParams,
                                       CouplingState&        outState)
{
    const int ngtc = ir->opts.ngtc;
    if (ngtc < 1 || ngtc > c_maxTcGroups)
    {
        return false;
    }
    if (ir->etc != TemperatureCoupling::No && ir->etc != TemperatureCoupling::VRescale)
    {
        return false;
    }
    const auto& pco = ir->pressureCouplingOptions;
    if (pco.epc != PressureCoupling::No && pco.epc != PressureCoupling::CRescale)
    {
        return false;
    }

    outParams               = CouplingParams{};
    outParams.ngtc          = ngtc;
    outParams.nsttcouple    = (ir->etc == TemperatureCoupling::VRescale) ? ir->nsttcouple : 0;
    outParams.dt            = static_cast<double>(ir->delta_t);
    outParams.ldSeed        = ir->ld_seed;
    for (int g = 0; g < ngtc; ++g)
    {
        outParams.nrdf[g] = static_cast<double>(ir->opts.nrdf[g]);
        outParams.refT[g] = static_cast<double>(ekind->currentReferenceTemperature(g));
        outParams.tauT[g] = (ir->etc == TemperatureCoupling::VRescale)
                                    ? static_cast<double>(ir->opts.tau_t[g])
                                    : -1.0;
    }

    if (pco.epc == PressureCoupling::No)
    {
        outParams.pcoupleType = PCoupleType::None;
        outParams.nstpcouple  = 0;
    }
    else if (pco.epct == PressureCouplingType::Isotropic)
    {
        outParams.pcoupleType = PCoupleType::Isotropic;
        outParams.nstpcouple  = pco.nstpcouple;
    }
    else if (pco.epct == PressureCouplingType::SemiIsotropic)
    {
        outParams.pcoupleType = PCoupleType::SemiIsotropic;
        outParams.nstpcouple  = pco.nstpcouple;
    }
    else
    {
        return false;
    }
    outParams.tauP         = static_cast<double>(pco.tau_p);
    outParams.ensembleRefT = static_cast<double>(ekind->currentEnsembleTemperature());
    for (int d = 0; d < 3; ++d)
    {
        outParams.refP[d]     = static_cast<double>(pco.ref_p[d][d]);
        outParams.compress[d] = static_cast<double>(pco.compress[d][d]);
    }
    outParams.nstcomm       = (ir->comm_mode != ComRemovalAlgorithm::No) ? ir->nstcomm : 0;
    outParams.nstcalcenergy = ir->outputControl.nstcalcenergy;
    outParams.nstenergy     = ir->outputControl.nstenergy;
    outParams.stopCmLinear  = (ir->comm_mode == ComRemovalAlgorithm::Linear);

    initCouplingState(outState,
                      static_cast<double>(state->box[XX][XX]),
                      static_cast<double>(state->box[YY][YY]),
                      static_cast<double>(state->box[ZZ][ZZ]),
                      ngtc,
                      startStep);
    // Preserve exact pre-step ekinh(v(startStep - dt/2)) from md.cpp:634 (or .cpt)
    // so step 0's commitHalfStepEkin shifts it into ekinhOld (matches md.cpp identically).
    for (int g = 0; g < ngtc; ++g)
    {
        packMatrix3x3ToSym6(ekind->tcstat[g].ekinh, outState.ekinh[g]);
        packMatrix3x3ToSym6(ekind->tcstat[g].ekinh_old, outState.ekinhOld[g]);
        packMatrix3x3ToSym6(ekind->tcstat[g].ekinf, outState.ekinf[g]);
        outState.lambda[g] = 1.0f;
        if (g < static_cast<int>(state->therm_integral.size()))
        {
            outState.thermIntegral[g]     = state->therm_integral[g];
            outState.prevThermIntegral[g] = state->therm_integral[g];
        }
    }
    outState.haveEkinhOld  = 1;
    outState.barosIntegral = state->baros_integral;
    return true;
}

// Replays a contiguous batch of GPU RawEnergySamples (strictly ascending step)
// into GROMACS's native EnergyOutput and updates lastReplayedStep.
// Initialize lastReplayedStep = ir->init_step - 1 before the first call.
//
// `setConstrRmsd` is an optional callback to inject sample.constrRmsd into
// `constr` before energyOutput.addDataAtEnergyStep (energyoutput.cpp:868).
inline void replayRawEnergySamples(const RawEnergySample*            samples,
                                   int                               numSamples,
                                   int64_t&                          lastReplayedStep,
                                   const t_inputrec*                 ir,
                                   real                              totalMass,
                                   t_state*                          state,
                                   gmx_enerdata_t*                   enerd,
                                   gmx_ekindata_t*                   ekind,
                                   const gmx::Constraints*           constr,
                                   const std::function<void(float)>& setConstrRmsd,
                                   gmx::EnergyOutput&                energyOutput,
                                   gmx_mdoutf_t                      outf,
                                   FILE*                             fpLog,
                                   t_fcdata*                         fcd,
                                   gmx::Awh*                         awh,
                                   bool                              isNewSimulation = true,
                                   bool                              printLogHeader  = true)
{
    const auto& oc = ir->outputControl;
    const rvec  muTot{ 0, 0, 0 }; // neutral fast path (q==0), or 3D PME tin-foil (epsilon-surface=0, no dipole output)

    for (int i = 0; i < numSamples; ++i)
    {
        const RawEnergySample& smp = samples[i];
        // Advance non-energy step counters to preserve exact GROMACS ebin step spacing.
        while (lastReplayedStep + 1 < smp.step)
        {
            energyOutput.recordNonEnergyStep();
            lastReplayedStep += 1;
        }

#ifdef GMX5X_EWALD
        // Matches md.cpp:197,868 (t0 = ir->init_t; t = t0 + step * delta_t); preserves zero-start (init_step == 0).
        const double t             = ir->init_t + static_cast<double>(smp.step) * ir->delta_t;
#else
        const double t             = ir->init_t + static_cast<double>(smp.step - ir->init_step) * ir->delta_t;
#endif
        const bool   isFirstStep   = (smp.step == ir->init_step);
        const bool   isLastStep    = (ir->nsteps >= 0) && ((smp.step - ir->init_step) == ir->nsteps);
        // Matches md.cpp:906, 1060, 1063, 1989 verbatim: unscheduled final steps still call
        // addDataAtEnergyStep (since bCalcEner=true) but with bCalcEnerStep=false so ebin
        // running-average spacing stays exact.
        const bool   bCalcEnerStep = (oc.nstcalcenergy > 0) && ((smp.step % oc.nstcalcenergy) == 0);
        const bool   doEne         = ((oc.nstenergy > 0) && ((smp.step % oc.nstenergy) == 0)) || isLastStep;
        const bool   doFlushLog    = (oc.nstlog > 0) && ((smp.step % oc.nstlog) == 0);
        const bool   doLog         = doFlushLog || (isFirstStep && isNewSimulation) || isLastStep;

        // Populate potential terms (CoulombShortRange explicitly 0.0 when q == 0;
        // 7th double CoulombReciprocalSpace gated strictly behind -DGMX5X_EWALD).
        double epot = smp.potTerms[0] + smp.potTerms[1] + smp.potTerms[2] + smp.potTerms[3]
                      + smp.potTerms[4] + smp.potTerms[5];
        enerd->term[InteractionFunction::LennardJonesShortRange] = static_cast<real>(smp.potTerms[0]);
        enerd->term[InteractionFunction::CoulombShortRange]      = static_cast<real>(smp.potTerms[1]);
#ifdef GMX5X_EWALD
        if (usingPmeOrEwald(ir->coulombtype))
        {
            enerd->term[InteractionFunction::CoulombReciprocalSpace] = static_cast<real>(smp.coulRecip);
            epot += smp.coulRecip;
        }
#endif
        enerd->term[InteractionFunction::Bonds]                  = static_cast<real>(smp.potTerms[2]);
        enerd->term[InteractionFunction::Angles]                 = static_cast<real>(smp.potTerms[3]);
        enerd->term[InteractionFunction::ProperDihedrals]        = static_cast<real>(smp.potTerms[4]);
        enerd->term[InteractionFunction::ImproperDihedrals]      = static_cast<real>(smp.potTerms[5]);
        enerd->term[InteractionFunction::PotentialEnergy]        = static_cast<real>(epot);

        // Populate per-group kinetic energy tensors & temperatures.
        double ekinSum[6]  = { 0, 0, 0, 0, 0, 0 };
        double ekinhSum[6] = { 0, 0, 0, 0, 0, 0 };
        double totNrdf     = 0.0;
        const int ngtc     = ir->opts.ngtc;
        for (int g = 0; g < ngtc; ++g)
        {
            unpackSym6ToMatrix3x3(smp.ekinf[g], &ekind->tcstat[g].ekinf);
            unpackSym6ToMatrix3x3(smp.ekinh[g], &ekind->tcstat[g].ekinh);
            const double nd  = static_cast<double>(ir->opts.nrdf[g]);
            const double ekf = smp.ekinf[g][0] + smp.ekinf[g][1] + smp.ekinf[g][2];
            const double ekh = smp.ekinh[g][0] + smp.ekinh[g][1] + smp.ekinh[g][2];
            ekind->tcstat[g].T  = (nd > 0.0) ? static_cast<real>(2.0 * ekf / (nd * c_boltz)) : 0;
            ekind->tcstat[g].Th = (nd > 0.0) ? static_cast<real>(2.0 * ekh / (nd * c_boltz)) : 0;
            for (int k = 0; k < 6; ++k)
            {
                ekinSum[k] += smp.ekinf[g][k];
                ekinhSum[k] += smp.ekinh[g][k];
            }
            totNrdf += nd;
            if (g < static_cast<int>(state->therm_integral.size()))
            {
                state->therm_integral[g] = smp.thermIntegral[g];
            }
        }
        unpackSym6ToMatrix3x3(ekinSum, &ekind->ekin);
        unpackSym6ToMatrix3x3(ekinhSum, &ekind->ekinh);
        const double ekinScalar = ekinSum[0] + ekinSum[1] + ekinSum[2];
        enerd->term[InteractionFunction::KineticEnergy] = static_cast<real>(ekinScalar);
        enerd->term[InteractionFunction::Temperature] =
                (totNrdf > 0.0) ? static_cast<real>(2.0 * ekinScalar / (totNrdf * c_boltz)) : 0;
        enerd->term[InteractionFunction::TotalEnergy] = static_cast<real>(epot + ekinScalar);
        // Scalar pressure (bar), required by energyoutput.cpp:225 (matches md_support.cpp:595).
        // Volume, Density, pV, Enthalpy, Vir-*, Pres-*, and #Surf*SurfTen are computed inside
        // EnergyOutput::addDataAtEnergyStep from lastBox, totalMass, TotalEnergy, totalVir, and pres.
        enerd->term[InteractionFunction::Pressure] =
                static_cast<real>((smp.pres[0] + smp.pres[1] + smp.pres[2]) / 3.0);

        state->baros_integral = smp.barosIntegral;
        if (integratorHasConservedEnergyQuantity(ir))
        {
            enerd->term[InteractionFunction::ConservedEnergy] =
                    enerd->term[InteractionFunction::TotalEnergy]
                    + NPT_energy(ir->pressureCouplingOptions,
                                 ir->etc,
                                 gmx::constArrayRefFromArray(ir->opts.nrdf, ngtc),
                                 *ekind,
                                 false,
                                 state,
                                 nullptr);
        }

        matrix lastBox;
        clear_mat(lastBox);
        lastBox[XX][XX] = static_cast<real>(smp.lastBox[0]);
        lastBox[YY][YY] = static_cast<real>(smp.lastBox[1]);
        lastBox[ZZ][ZZ] = static_cast<real>(smp.lastBox[2]);

        double totVir6[6];
        for (int k = 0; k < 6; ++k) totVir6[k] = smp.forceVir[k] + smp.shakeVir[k];
        tensor totalVir, pres;
        unpackSym6ToTensor(totVir6, totalVir);
        unpackSym6ToTensor(smp.pres, pres);

        if (setConstrRmsd)
        {
            setConstrRmsd(smp.constrRmsd);
        }

        energyOutput.addDataAtEnergyStep(
                false,
                bCalcEnerStep,
                t,
                totalMass,
                enerd,
                ir->fepvals.get(),
                lastBox,
                gmx::PTCouplingArrays{ state->boxv,
                                       state->nosehoover_xi,
                                       state->nosehoover_vxi,
                                       state->nhpres_xi,
                                       state->nhpres_vxi },
                state->fep_state,
                totalVir,
                pres,
                ekind,
                muTot,
                constr);

        if (doLog && fpLog != nullptr && printLogHeader)
        {
            gmx::EnergyOutput::printHeader(fpLog, smp.step, t);
        }
        if (doEne || doLog)
        {
            energyOutput.printStepToEnergyFile(
                    mdoutf_get_fp_ene(outf),
                    doEne,
                    false,
                    false,
                    doLog ? fpLog : nullptr,
                    smp.step,
                    t,
                    fcd,
                    awh);
        }
        if (doFlushLog && fpLog != nullptr)
        {
            std::fflush(fpLog);
        }
        lastReplayedStep = smp.step;
    }
}

// Call at the very end of the simulation (or before checkpoint) after draining all
// samples up to finalStep so ebin count includes trailing non-energy steps.
inline void flushTrailingNonEnergySteps(int64_t& lastReplayedStep, int64_t finalStep, gmx::EnergyOutput& energyOutput)
{
    while (lastReplayedStep < finalStep)
    {
        energyOutput.recordNonEnergyStep();
        lastReplayedStep += 1;
    }
}

// Copies the exact therm_integral committed after `lastCompletedStep` into state->therm_integral
// (handles the case where PrecomputeNextVRescale already updated CouplingState::thermIntegral
// for lastCompletedStep + 1).
// - Before pre-update do_md_trajectory_writing at md.cpp:1369 on `step`, pass `step - 1`
//   (because md.cpp:1471 update_tcouple(step) runs AFTER line 1369).
// - After post-update completion of `step`, pass `step`.
inline void syncCommittedThermIntegral(const CouplingState& cs, int64_t lastCompletedStep, t_state* state)
{
    const bool usePrev = (cs.precomputedTcForStep == lastCompletedStep + 1);
    const int  n       = static_cast<int>(state->therm_integral.size());
    for (int g = 0; g < n && g < c_maxTcGroups; ++g)
    {
        state->therm_integral[g] = usePrev ? cs.prevThermIntegral[g] : cs.thermIntegral[g];
    }
}

// Restores GPU CouplingState back into GROMACS's t_state & gmx_ekindata_t (and optional presOut)
// for pre-update checkpointing at md.cpp:1369 or post-run exit.
// - Before pre-update do_md_trajectory_writing at md.cpp:1369 on `snapshotStep`, pass
//   `lastCompletedStep = snapshotStep - 1` (replay any samples with step < snapshotStep first,
//   call this helper, run do_md_trajectory_writing, then replay samples with step >= snapshotStep).
// - After post-update completion of the final step, pass `lastCompletedStep = completedThrough`.
inline void syncCouplingStateToGromacs(const t_inputrec*    ir,
                                       const CouplingState& cs,
                                       int64_t              lastCompletedStep,
                                       t_state*             state,
                                       gmx_ekindata_t*      ekind,
                                       tensor               presOut = nullptr)
{
    clear_mat(state->box);
    state->box[XX][XX] = static_cast<real>(cs.box[0]);
    state->box[YY][YY] = static_cast<real>(cs.box[1]);
    state->box[ZZ][ZZ] = static_cast<real>(cs.box[2]);

    syncCommittedThermIntegral(cs, lastCompletedStep, state);
    state->baros_integral = cs.barosIntegral;

    if (state->hasEntry(StateEntry::PressurePrevious))
    {
        unpackSym6ToTensor(cs.pres, state->pres_prev);
    }
    if (presOut != nullptr)
    {
        unpackSym6ToTensor(cs.pres, presOut);
    }

    if (ekind != nullptr)
    {
        const int  ngtc            = ir->opts.ngtc;
        const bool tcPrecomputed   = (cs.precomputedTcForStep == lastCompletedStep + 1);
        double     ekinSum[6]      = { 0, 0, 0, 0, 0, 0 };
        double     ekinhSum[6]     = { 0, 0, 0, 0, 0, 0 };
        for (int g = 0; g < ngtc && g < c_maxTcGroups; ++g)
        {
            unpackSym6ToMatrix3x3(cs.ekinf[g], &ekind->tcstat[g].ekinf);
            unpackSym6ToMatrix3x3(cs.ekinh[g], &ekind->tcstat[g].ekinh);
            unpackSym6ToMatrix3x3(cs.ekinhOld[g], &ekind->tcstat[g].ekinh_old);
            const double nd  = static_cast<double>(ir->opts.nrdf[g]);
            const double ekf = cs.ekinf[g][0] + cs.ekinf[g][1] + cs.ekinf[g][2];
            const double ekh = cs.ekinh[g][0] + cs.ekinh[g][1] + cs.ekinh[g][2];
            ekind->tcstat[g].T      = (nd > 0.0) ? static_cast<real>(2.0 * ekf / (nd * c_boltz)) : 0;
            ekind->tcstat[g].Th     = (nd > 0.0) ? static_cast<real>(2.0 * ekh / (nd * c_boltz)) : 0;
            ekind->tcstat[g].lambda = tcPrecomputed ? static_cast<real>(1.0) : static_cast<real>(cs.lambda[g]);
            for (int k = 0; k < 6; ++k)
            {
                ekinSum[k] += cs.ekinf[g][k];
                ekinhSum[k] += cs.ekinh[g][k];
            }
        }
        unpackSym6ToMatrix3x3(ekinSum, &ekind->ekin);
        unpackSym6ToMatrix3x3(ekinhSum, &ekind->ekinh);
        ekind->lastComputeGlobalsStep = lastCompletedStep;
    }
}

} // namespace gmx5x

#endif // GMX5X_NEON_ENERGY_REPLAY_HPP
