// GROMACS 05a553da8a only. Include after md.cpp's standard headers.
#ifndef GMX5X_ASTRA_NATIVE_HPP
#define GMX5X_ASTRA_NATIVE_HPP

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "gromacs/mdlib/calc_verletbuf.h"
#include "gromacs/utility/gmxmpi.h"
#include "astra_gmx_system.hpp"
#include "astra_md_gpu.hpp"
#include "astra_print_forces.hpp"
#include "neon_energy_replay.hpp"

namespace gmx5x
{
inline void checkNative(bool ok,const char* what)
{
    if(!ok) throw std::runtime_error(std::string("gmx5x: ")+what);
}

inline int option(const char* key,int fallback,std::initializer_list<int> supported)
{
    const char* value=std::getenv(key);
    if(!value) return fallback;
    for(int v:supported) if(std::to_string(v)==value) return v;
    throw std::invalid_argument(std::string("Unsupported gmx5x value for ")+key);
}

// Dispatch the two audited schedule families by barostat and thermostat.
// The imported topology must also match the integration path below.
// Never change ir, its pressure tolerance, or its outer search interval.
inline ScheduleConfig scheduleFor(const t_inputrec& ir,const gmx_mtop_t& top)
{
    const auto& oc=ir.outputControl;
    const bool a=ir.pressureCouplingOptions.epct==PressureCouplingType::SemiIsotropic;
    bool electrostatics=ir.coulombtype==CoulombInteractionType::RF;
#ifdef GMX5X_EWALD
    electrostatics|=!a && ir.coulombtype==CoulombInteractionType::Pme;
#endif
    checkNative(top.natoms>0 && top.natoms<=kMaxListAtoms && ir.init_step>=0 && ir.nsteps>=0
                && ir.eI==IntegrationAlgorithm::MD && ir.delta_t==0.02 && ir.pbcType==PbcType::Xyz
                && ir.efep==FreeEnergyPerturbationType::No && ir.eDispCorr==DispersionCorrectionType::No
                && ir.vdwtype==VanDerWaalsType::Cut && ir.vdw_modifier==InteractionModifiers::PotShift
                && electrostatics && ir.rvdw==1.1F && ir.rcoulomb==ir.rvdw
                && ir.verletbuf_tol>0 && ir.verletBufferPressureTolerance>0
                && ir.comm_mode==ComRemovalAlgorithm::Linear && ir.etc==TemperatureCoupling::VRescale
                && ir.pressureCouplingOptions.epc==PressureCoupling::CRescale
                && ir.pressureCouplingOptions.epct==(a ? PressureCouplingType::SemiIsotropic
                                                     : PressureCouplingType::Isotropic)
                && ir.opts.ngtc==(a?2:1) && !ir.bPull && !ir.bDoAwh && !ir.bExpanded
                && !ir.bSimTemp && !ir.bRot && ir.eSwapCoords==SwapType::No,
                "unsupported physics, boundary, group count, or integrator");
    if(a) checkNative(ir.eConstrAlg==ConstraintAlgorithm::Lincs && ir.nProjOrder==8
                      && ir.nLincsIter==2 && ir.LincsWarnAngle==90,"unexpected membrane constraints");
    const int stride=option("GMX5X_PRUNE",4,{1,2,3,4,5,6,7,8,9,10,12,13,16,17,20,25});
    auto schedule=a ? makeSystemASchedule(ir.nsteps,stride,ir.init_step)
                    : makeSystemBSchedule(ir.nsteps,stride,ir.init_step);
    checkNative(ir.nstlist==schedule.nstlist && ir.nsttcouple==schedule.nsttcouple
                && ir.pressureCouplingOptions.nstpcouple==schedule.nstpcouple
                && ir.nstcomm==schedule.nstcomm && oc.nstenergy==schedule.nstenergy
                && oc.nstcalcenergy==schedule.nstcalcenergy && oc.nstlog==schedule.nstlog
                && oc.nstxout_compressed==schedule.nstxoutCompressed
                && !oc.nstxout && !oc.nstvout && !oc.nstfout,"unexpected output or coupling interval");
    return schedule;
}

inline EngineOptions optionsFor(const t_inputrec& ir,const gmx_mtop_t& top,const t_state& state,
                                const HostSystem& h,const ScheduleConfig& schedule, FILE* log)
{
    const std::string mode=std::getenv("GMX5X_NATIVE");
    checkNative(mode=="graph" || mode=="direct","unsupported native execution mode");
    const int n=top.natoms;
    const bool isotropic=ir.pressureCouplingOptions.epct==PressureCouplingType::Isotropic;
    const bool constrained=std::any_of(h.bonded.begin(),h.bonded.end(),[](const auto& b) {
        return std::strcmp(b.name,"CONSTR")==0;
    });
    const bool vsites=std::any_of(h.bonded.begin(),h.bonded.end(),[](const auto& b) {
        return std::strcmp(b.name,"VSITE3OUT")==0;
    });
    bool validCharge=h.qAllZero && h.charge.empty() && ir.coulombtype==CoulombInteractionType::RF;
#ifdef GMX5X_EWALD
    validCharge|=isotropic && !h.qAllZero && int(h.charge.size())==n
                 && ir.coulombtype==CoulombInteractionType::Pme;
#endif
    checkNative(n==h.size() && validCharge && constrained==!isotropic && (!vsites || constrained),
                "unsupported constraints, sites or charges for the selected schedule");
    const int ci=option("GMX5X_CI",4,{1,4,8});
    const int cells=option("GMX5X_CELLS",isotropic?2:1,{1,2});
    const bool full=option("GMX5X_FULL",0,{0,1})!=0;
    // Atom masks use the conservative 1x1 Verlet estimate, irrespective
    // of the vector width of the consumer. Pressure loss due to the outer
    // list is deducted from the inner budget, as in pairlist_tuning.cpp.
    const VerletbufListSetup geometry{1,1};
    const real density=computeEffectiveAtomDensity(state.x,state.box,std::max(ir.rcoulomb,ir.rvdw),MPI_COMM_NULL);
    const int ns=ir.nstlist, stride=schedule.nstlistPrune;
    const real p=ir.verletBufferPressureTolerance;
    // Split the fixed pressure-error bound between the two lists. A
    // slightly wider outer list leaves room for the shorter-lived inner
    // list. Both radii still use the original TPR energy tolerance.
#if defined(GMX5X_PREDICT_HALF_BUDGET)
    const real share=isotropic ? 0.5F : 1.F;
#elif defined(GMX5X_LIST_V37)
    const real share=isotropic ? 0.96F : 1.F;
#elif defined(GMX5X_LIST_V36)
    const real share=isotropic && h.qAllZero ? 0.98F : 1.F;
#elif defined(GMX5X_BUFFER_99)
    const real share=isotropic ? 0.99F : 1.F;
#elif defined(GMX5X_BUFFER_SPLIT)
    const real share=isotropic ? 0.5F : 1.F;
#else
    const real share=1.F;
#endif
    const real outer=calcVerletBufferSize(top,density,ir,p*share,ns,ns-1,-1,geometry);
    const real loss=verletBufferPressureError(top,density,ir,ns,false,outer,geometry);
    // A synchronous refresh at s is used on s through s+stride-1.
    // Preserve the original (one extra step) neutral RF estimate where
    // no pressure split was used. Sparse electrostatics refreshes synchronously.
    const int lifetime=share<1 || !h.qAllZero ? stride-1 : stride;
    checkNative(lifetime>0 && loss<p,"invalid inner-list lifetime or pressure budget");
    const real inner=calcVerletBufferSize(top,density,ir,p-loss,stride,lifetime,-1,geometry);
    if(share<1 || !h.qAllZero)
    {
        const real residual=verletBufferPressureError(top,density,ir,stride,false,inner,geometry);
        checkNative(loss>=0 && loss<=p*share && residual>=0 && residual<=p-loss,
                    "combined pressure loss exceeds the TPR budget");
        std::fprintf(log,"GMX5X_NATIVE budget fraction=%.4g tolerance=%.9g inner_loss=%.9g lifetime=%d\n",
                     share,p,residual,lifetime);
    }
    checkNative(inner>=h.rvdw && outer>=inner && loss<p && outer>0,"invalid Verlet pressure budget");
#ifdef GMX5X_PREDICT_PRUNE
    if(isotropic)
    {
        checkNative(ci==4 && full && inner<=1.36F && stride>=4,"unsupported centered prune");
        std::fprintf(log,"GMX5X_NATIVE predictor fraction=%.3g shift_cap=%.9g dt=%.9g\n",
                     GMX5X_PREDICT_FRACTION,0.5F*(inner-h.rvdw)-0.001F,ir.delta_t);
    }
#endif
    const int cap=ci==1 ? 512 : (ci==4?1536:2560);
    std::fprintf(log,
                 "GMX5X_NATIVE active mode=%s n=%d ci=%d cells=%d full=%d mask=atom geometry=1x1 "
                 "nstlist=%d prune=%d outer=%.9g inner=%.9g rho=%.9g p_loss=%.9g q_all_zero=%d\n",
                 mode.c_str(),n,ci,cells,int(full),ns,stride,outer,inner,density,loss,int(h.qAllZero));
#ifdef GMX5X_EWALD
    if(!h.qAllZero)
    {
        const auto q=h.compactCharges();
        std::fprintf(log,"GMX5X_EWALD active M=%zu excl=%zu sumQ2=%.17g epsfac=%.17g beta=%.17g "
                         "rc=%.17g shift=%.17g\n",q.orig.size(),q.excluded.size(),q.sumQ2,
                         h.epsfac,h.betaStock,h.rcStock,h.shiftStock);
    }
#endif
    CgListConfig list{n,ci,outer,inner,stride,CgMaskMode::AtomExact,full,cells};
    list.planGrid(h.box.data());
#ifdef GMX5X_INITIAL_MASK
    list.waterType=h.waterType;
#endif
    return {list,cap,h.rvdw*h.rvdw,
            h.dispShift,h.repShift,mode=="graph",constrained};
}
} // namespace gmx5x
#endif
