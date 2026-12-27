// CG-V79, in LegacySimulator::do_md in front of its loop over steps (ORION): the whole run on the universal loop. Stock has done the first constraints, removed the
// motion of the centre of mass and set up its handlers; afterwards it writes the averages and closes the files.
//
// The engine stops where something has to be written, and now and then to look at signals. All these places are functions of the step number and of the last
// checkpoint, and a checkpoint alone doesn't make its step a special one. So a run that goes on after a checkpoint and one that starts from it do the same.
if (v79.active())
{
    bool                                begun = false; // the first steps are done: from here on the files of the run are its own
    bool                                started = false; // the engine has taken the first state
    const bool                          fresh = startingBehavior_ == StartingBehavior::NewSimulation;
    const gmx5x::v79::MdrunLoop::Output out{ ir, energyOutput, outf, enerd_, ekind_, state_, fr_->fcdata.get(), constr_, pullWork_, mdAtoms_->tmass, fresh };
    try
    {
        if (fresh && virtualSites_) virtualSites_->construct(state_->x, state_->v, state_->box, VSiteOperation::Positions); // those of a checkpoint are in place
        v79.start(*state_, *ekind_, hasReadEkinState, step, fresh);
        started = true;

        gmx5x::v79::Engine& engine = v79.engine();
        const auto    multiple = [](int64_t from, int64_t period) { return period > 0 ? (from + period - 1) / period * period : INT64_MAX; }; // the first one that isn't smaller
        const auto    due      = [](int64_t at, int period) { return period > 0 && at % period == 0; };
        const int64_t first = engine.first(), reset = wcycle_get_reset_counters(wallCycleCounters_) > 0 ? first + wcycle_get_reset_counters(wallCycleCounters_) : -1;
        const int64_t epochs = gmx5x::v79::plumedOfMdrun() ? 1 : std::clamp<int64_t>((int64_t(1) << 22) / topGlobal_.natoms, 1, 1000); // between two looks
        const auto    after  = [&](int64_t at) { return (at / engine.base() + 1) * engine.base(); }; // the next place where an epoch ends anyway; new plans can change them
        int64_t       soon = after(first), checkpointAt = -1;
        const auto    look = [&]() { // signals: SIGTERM and -maxh, -cpt, -resethway
            step = engine.step() - engine.step() % std::max(1, ir->nstlist); // -maxh looks at this variable, and only at multiples of nstlist
            stopHandler->setSignal();
            resetHandler->setSignal(wallTimeAccounting_);
            checkpointHandler->setSignal(wallTimeAccounting_);
            SimulationSignaller signaller(&signals, cr_, ms_, false, true);
            (void)signaller.getCommunicationBuffer();
            signaller.finalizeSignals();
            if (stopHandler->stoppingAfterCurrentStep(0)) engine.endAt(after(engine.step()));
            if (checkpointAt < 0 && checkpointHandler->decideIfCheckpointingThisStep(true, false, false)) checkpointAt = after(engine.step());
        };
        look();
        for (bool more = true; more;)
        {
            const int64_t now = engine.step();
            int64_t       to  = std::min({ engine.last(), multiple(now, outputControl.nstxout), multiple(now, outputControl.nstvout), multiple(now, outputControl.nstfout),
                                           multiple(now, outputControl.nstxout_compressed), multiple(now + 1, engine.base() * epochs) });
            for (int64_t place : { soon, reset }) to = place > now ? std::min(to, place) : to;
            if (checkpointAt >= now) to = std::min(to, checkpointAt);
            engine.advance(to, to == checkpointAt || to == engine.last());

            const int64_t at = engine.step();
            more             = at < engine.last(); // PLUMED can end a run early
            resetHandler->resetCounters(at, at - ir->init_step, mdLog_, fpLog_, cr_, fr_->pmePpComm.get(), fr_->nbv.get(), nrnb_, fr_->pmedata.get(), pmeLoadBal.get(), wallCycleCounters_,
                                        wallTimeAccounting_);
            const bool withX = due(at, outputControl.nstxout) || due(at, outputControl.nstxout_compressed), withV = due(at, outputControl.nstvout), withF = due(at, outputControl.nstfout);
            const bool save  = more ? at == checkpointAt : checkpointHandler->decideIfCheckpointingThisStep(true, at == first, true), show = !more || withX || withV || withF;
            std::optional<gmx5x::v79::RunState>  state;
            std::optional<gmx5x::v79::HostFrame> frame;
            if (save) state = more ? engine.checkpoint() : engine.look();
            if (show) frame = engine.output(withV || !more, withF); // does this step
            if (!std::exchange(begun, true)) gmx5x::restart::acceptOutputs();
            v79.fetch();
            v79.write(at, out);
            if (frame) v79.store(*frame, state_, f.view().force());
            if (state) v79.store(*state, state_, ekind_), soon = after(at), checkpointAt = -1;
            if (save || show)
            {
                const int64_t relative = !more && engine.endedByPlumed() ? ir->nsteps : at - ir->init_step; // stock writes the last structure only if this is nsteps
                do_md_trajectory_writing(fpLog_, cr_, nFile_, fnm_, at, relative, t0 + at * ir->delta_t, ir, state_, stateGlobal_, observablesHistory_, topGlobal_, fr_, outf,
                                         energyOutput, ekind_, f.view().force(), virtualSites_, save, bRerunMD, !more, mdrunOptions_.writeConfout);
            }
            v79.write(engine.step(), out);

            if (more) look();
            if (more && mdrunOptions_.verbose) print_time(stderr, wallTimeAccounting_, engine.step(), ir, cr_->commMySim);
        }
        step     = engine.step();
        step_rel = step - ir->init_step;
        v79.say(fpLog_, "GMX5X_PATH_END loop=universal flags=0x0 " + engine.summary());
        v79.say(fpLog_, "GMX5X_NATIVE complete steps=" + std::to_string(step_rel) + " loop=universal warnings=" + std::to_string(engine.warnings()));
        v79.say(stderr, "GMX5X_SUMMARY steps=" + std::to_string(step_rel) + " failure_flags=0x0");
        bLastStep = TRUE;
    }
    catch (const gmx5x::v79::Stop& e)
    {
        // A run that stops before its first output has files, too: the log with the reason and the last good state (LYRA). But a restart that can't even start leaves those of before alone
        if (!begun && (fresh || started))
        {
            try
            {
                gmx5x::restart::acceptOutputs();
                begun = true;
            }
            catch (const std::exception& why)
            {
                v79.say(stderr, std::string("GMX5X_V79 no files of this run: ") + why.what());
            }
        }
        if (begun) v79.writeLast(e.step, out);
        v79.fail(e, begun ? ftp2fn(efLOG, nFile_, fnm_) : nullptr, *ir);
    }
    catch (const std::exception& e)
    {
        if (begun) v79.fail(e, ftp2fn(efLOG, nFile_, fnm_), *ir);
        v79.refuse(e);
    }
}
#ifdef GMX5X_EWALD
else
{
#    include "gromacs/gmx5x/astra_md_entry.inc"
}
#endif
