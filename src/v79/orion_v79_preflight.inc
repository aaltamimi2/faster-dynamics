// CG-V79, in LegacySimulator::do_md in front of init_mdoutf (ORION). No file has been touched yet; on a restart the old ones are checked and open, but unchanged.
// V78's own checks come first, word by word. If they refuse the input, GMX5X_LOOP=classic ends the program as V78 does; otherwise the universal loop gets the run.
// It also gets those that V78 takes but can't keep: see orion_v79_choice.hpp.
gmx5x::v79::MdrunLoop v79(fpLog_);
v79.allAtom(topGlobal_, startingBehavior_ != StartingBehavior::NewSimulation);
v79.temperatureGroups(*ir);
#ifdef GMX5X_EWALD
v79.beforeClassic(state_->box, ftp2fn(efTPR, nFile_, fnm_), topGlobal_.natoms, usingPme(ir->coulombtype), ir->pressureCouplingOptions.epc != PressureCoupling::No, startingBehavior_ != StartingBehavior::NewSimulation,
                  runScheduleWork_->simulationWork.useGpuNonbonded);
#    define reportRefusal noReport
#    define gmx_fatal(...) v79.classicRefuses(error.what())
#    define checkBondedPlan(probe) \
        checkPlanAndLook(v79, proposed, probe, nativeEwaldPlan, ftp2fn(efTPR, nFile_, fnm_), ir->pressureCouplingOptions.epc != PressureCoupling::No, nativeHistoryRestart)
#    include "gromacs/gmx5x/astra_md_preflight.inc"
#    undef checkBondedPlan
#    undef gmx_fatal
#    undef reportRefusal
v79.afterClassic();
#endif
v79.sayRoute();
v79.startConstraints(*ir);
if (v79.wanted())
{
    try
    {
        using gmx5x::v79::demand;
        const bool plumed = bool(gmx5x::v79::plumedOfMdrun());
        demand(isMainRank && cr_->commMySim.isSerial() && !haveDDAtomOrdering(*cr_) && !isMultiSim(ms_) && !useReplicaExchange && !simulationsShareState, "ranks", "one simulation on one rank only");
        demand(ed == nullptr, "ei", "essential dynamics (mdrun -ei)");
        demand(membed_ == nullptr, "membed", "mdrun -membed");
        demand(!(fr_->print_force >= 0), "pforce", "mdrun -pforce");
        demand(fn2ftp(ftp2fn(efCOMPRESSED, nFile_, fnm_)) == efXTC && fn2ftp(ftp2fn(efTRN, nFile_, fnm_)) == efTRR, "output-format", "trajectories can only be .xtc and .trr");
        if (!gmx5x::restart::outputs().pending()) throw std::logic_error("the files of this run have been opened without the engine's guard");
        v79.prepare(ftp2fn(efTPR, nFile_, fnm_), { ir->init_step, ir->nsteps, bool(ir->bContinuation) }, *state_, startingBehavior_ == StartingBehavior::NewSimulation, topGlobal_.natoms,
                    gmx_omp_nthreads_get(ModuleMultiThread::Default));
        // Nobody calculates energies between groups, so the .edr file, which begins below, gets no columns for them. Other parts of mdrun only read these groups for its own pair forces
        auto& energyGroups = const_cast<gmx_mtop_t&>(topGlobal_).groups.groups[SimulationAtomGroupType::EnergyOutput];
        if (energyGroups.size() > 1) energyGroups.resize(1);
        demand(plumed || !fr_->forceProviders || !fr_->forceProviders->hasForceProvider(), "module", "a module of mdrun that adds forces is switched on"); // the engine has its own words for some
    }
    catch (const std::exception& e)
    {
        v79.refuse(e);
    }
}
