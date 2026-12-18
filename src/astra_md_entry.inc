// Inside LegacySimulator::do_md, after the stock initial constraints, COM
// removal, initial compute_globals, wallclock start, and handler setup.
if (std::getenv("GMX5X_NATIVE") != nullptr)
{
    try
    {
        const bool nativeFresh=startingBehavior_==StartingBehavior::NewSimulation;
        bool validStart=nativeFresh && ir->init_step==0;
#ifdef GMX5X_EWALD
        // Rebuild the spatial lists and all device caches from a complete
        // pre-update energy-boundary checkpoint. Never append over its files.
        if(!nativeFresh && startingBehavior_!=StartingBehavior::RestartWithAppending
           && ir->coulombtype==CoulombInteractionType::Pme && ir->init_step>0
           && ir->outputControl.nstenergy>0 && ir->init_step%ir->outputControl.nstenergy==0
           && hasReadEkinState && step==ir->init_step)
        {
            validStart=true;
            std::fprintf(fpLog_,"GMX5X_RESTART step=%lld ekin=1 append=0\n",static_cast<long long>(step));
        }
#endif
        gmx5x::checkNative(isMainRank && cr_->commMySim.isSerial() && !haveDDAtomOrdering(*cr_)
                           && !isMultiSim(ms_) && !useReplicaExchange && !simulationsShareState
                           && validStart
                           && useGpuForNonbonded && !useGpuForPme && !useGpuForUpdate
                           && !simulationWork.useMts && mdrunOptions_.writeConfout
                           && fr_->ic && state_->numAtoms()==topGlobal_.natoms
                           && mdAtoms_->numHomeAtoms==topGlobal_.natoms,
                           "one CUDA simulation on one PP rank with supported initial or checkpoint state required");
        gmx5x::checkNative(fr_->print_force<0 || ir->nsteps==0,
                           "force diagnostics require the isolated step-zero probe");
        auto schedule=gmx5x::scheduleFor(*ir,topGlobal_);
        schedule.isNewSimulation=nativeFresh;
        const auto host=gmx5x::importSystem(topGlobal_,*state_,*fr_->ic,*ir);
        const auto options=gmx5x::optionsFor(*ir,topGlobal_,*state_,host,schedule,fpLog_);
        gmx5x::CouplingParams cgParams{};
        gmx5x::CouplingState cgInitial{};
        gmx5x::checkNative(gmx5x::importInitialCouplingState(ir,state_,ekind_,step,cgParams,cgInitial),
                           "cannot import initial coupling state");
        gmx5x::MdGpu engine(host,cgParams,cgInitial,options);
        int64_t lastReplayedStep=step-1;
        int64_t frames=0,epochs=0;
        auto setRmsd=[&](float value){ energyOutput.setGpuConstraintRmsd(value); };
        auto replay=[&](const gmx5x::RawEnergySample* samples,int count) {
            if(count)
                gmx5x::replayRawEnergySamples(samples,count,lastReplayedStep,ir,mdAtoms_->tmass,
                                             state_,enerd_,ekind_,constr_,setRmsd,energyOutput,
                                             outf,fpLog_,fr_->fcdata.get(),awh.get(),nativeFresh,true);
        };

        // The host may queue whole NS intervals between output steps. A
        // boundary that needs coordinates always transfers a pre-update copy.
        // Write any previous energy samples before that step's checkpoint,
        // and replay the current energy only after trajectory handling.
        while(step_rel<=schedule.nsteps)
        {
            wallcycle_start(wallCycleCounters_,WallCycleCounter::Step);
            const bool stopNow=stopHandler->stoppingAfterCurrentStep(step);
            if(stopNow) schedule.nsteps=step_rel;
            const int64_t resetAt=wcycle_get_reset_counters(wallCycleCounters_);
            const int maxLen=(resetAt>step_rel && resetAt-step_rel<schedule.nstlist)
                            ? static_cast<int>(resetAt-step_rel) : 0;
            auto plan=gmx5x::buildEpochPlan(schedule,step,maxLen,step_rel==0);
            gmx5x::checkNative(plan.length>0,"empty step batch");
            const auto first=plan.steps.front();
            const bool checkpointFirst=checkpointHandler->decideIfCheckpointingThisStep(
                                           first.bNS,first.isFirstStep,first.isLastStep);
            // There is one snapshot buffer. Split a partial final epoch
            // containing two outputs, including an XTC at offset zero.
            if((checkpointFirst || first.doPreUpdateOutput) && plan.hasMidEpochOutput)
                plan=gmx5x::buildEpochPlan(schedule,step,1,step_rel==0);
            int checkpoint=checkpointFirst ? 0 : -1;
            if(plan.length>1 && plan.hasLastStep
               && checkpointHandler->decideIfCheckpointingThisStep(plan.steps.back().bNS,false,true))
                checkpoint=plan.length-1;

            const bool atReset=step_rel+plan.length==resetAt;
            // Limit submission depth so stop signals and periodic checkpoints
            // stay responsive even if the GPU is slower than the host.
            const bool flush=atReset || ((epochs+1)%32==0);
            wallcycle_start(wallCycleCounters_,WallCycleCounter::MdGpuGraph);
            const auto packet=engine.advance(plan,checkpoint,flush);
            wallcycle_stop(wallCycleCounters_,WallCycleCounter::MdGpuGraph);
            ++epochs;
            int earlier=0;
            if(packet.snapshotStep>=0)
            {
                const int64_t saved=packet.snapshotStep;
                const int offset=static_cast<int>(saved-step);
                const auto& flags=plan.steps.at(offset);
                while(earlier<packet.numSamples && packet.samples[earlier].step<saved) ++earlier;
                replay(packet.samples,earlier);
                gmx5x::flushTrailingNonEnergySteps(lastReplayedStep,saved-1,energyOutput);
                gmx5x::syncCouplingStateToGromacs(ir,packet.preUpdate,saved-1,state_,ekind_,pres);
                auto force=f.view().force();
                gmx5x::checkNative(force.ssize()>=host.size(),"missing host force storage");
                for(int i=0;i<host.size();++i)
                {
                    const auto x=packet.x[i],v=packet.v[i],fi=packet.f[i];
                    state_->x[i]=RVec(x.x,x.y,x.z);
                    state_->v[i]=RVec(v.x,v.y,v.z);
                    force[i]=RVec(fi.x,fi.y,fi.z);
                }
                if(fr_->print_force>=0)
                    print_large_forces(stderr,*mdAtoms_,cr_->dd,saved,fr_->print_force,
                                       makeConstArrayRef(state_->x),force);
                do_md_trajectory_writing(fpLog_,cr_,nFile_,fnm_,saved,saved-ir->init_step,
                                         t0+saved*ir->delta_t,ir,state_,stateGlobal_,observablesHistory_,
                                         topGlobal_,fr_,outf,energyOutput,flags.bGStat ? ekind_ : nullptr,
                                         force,virtualSites_,checkpoint==offset,bRerunMD,flags.isLastStep,
                                         mdrunOptions_.writeConfout);
                if(flags.doXtc) ++frames;
            }
            if(earlier<packet.numSamples)
                replay(packet.samples+earlier,packet.numSamples-earlier);

            // Signals are rank-local here. No md.cpp update work remains
            // outstanding when the native timing reset or a flush occurs.
            stopHandler->setSignal();
            resetHandler->setSignal(wallTimeAccounting_);
            checkpointHandler->setSignal(wallTimeAccounting_);
            SimulationSignaller signaller(&signals,cr_,ms_,false,true);
            (void)signaller.getCommunicationBuffer();
            signaller.finalizeSignals();
            wallcycle_stop(wallCycleCounters_,WallCycleCounter::Step);
            step+=plan.length;
            step_rel+=plan.length;
            bFirstStep=FALSE;
            bInitStep=FALSE;
            resetHandler->resetCounters(step,step_rel,mdLog_,fpLog_,cr_,fr_->pmePpComm.get(),
                                         fr_->nbv.get(),nrnb_,fr_->pmedata.get(),pmeLoadBal.get(),
                                         wallCycleCounters_,wallTimeAccounting_);
            if(packet.completedThrough>=0) checkPendingDeviceErrorBetweenSteps();
        }
        gmx5x::checkNative(lastReplayedStep==step-1,"missing final energy sample");
        std::fprintf(fpLog_,"GMX5X_NATIVE complete steps=%lld epochs=%lld graphs=%d replays=%lld "
                     "searches=%lld prunes=%lld samples=%lld frames=%lld\n",
                     static_cast<long long>(step_rel),static_cast<long long>(epochs),
                     engine.graphCount(),static_cast<long long>(engine.replayCount()),
                     static_cast<long long>(engine.nsCount()),static_cast<long long>(engine.pruneCount()),
                     static_cast<long long>(engine.energyCount()),static_cast<long long>(frames));
        bLastStep=TRUE;
    }
    catch (const std::exception& error)
    {
        gmx_fatal(FARGS,"gmx5x native path failed: %s",error.what());
    }
}
