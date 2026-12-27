// AA-v3: the program (ORION). Runs a GROMACS run input file, or the files that gmx grompp makes one from, on one GPU. Options and files are those of
// gmx mdrun and gmx grompp where they have them.
#include "aa_trr_io.hpp"
#include "aa_v3_command_line.hpp"
#include "aa_v3_files.hpp"
#include "aa_v3_parts.cuh"
#include "aa_xtc_io.hpp"

#include <chrono>
#include <csignal>
#include <cstdarg>
#include <ctime>
#include <future>
#include <memory>

using namespace gmx5x::aa;
using namespace gmx5x::aa::v3;

static const char* const kUsage =
    "AA-v3: all-atom molecular dynamics on one GPU\n"
    "\n"
    "  aa_v3_md -s topol.tpr -deffnm md [-cpi] [-maxh 24]\n"
    "  aa_v3_md -f md.mdp -c conf.gro -p topol.top [-n index.ndx] [-r restraint.gro] -deffnm md ...\n"
    "  aa_v3_md mdrun -deffnm md -cpi ...      the options of gmx mdrun, and files with the names that they have there\n"
    "\n"
    "  -s FILE        run input file from gmx grompp, GROMACS 2020 to 2026 [topol.tpr]\n"
    "  -f -c -p -n -r the files that gmx grompp reads, instead of -s. Force fields: $GMXLIB and $GMXDATA/top\n"
    "  -deffnm NAME   name of the files: NAME.xtc .trr .edr .log .gro .aacpt [md]\n"
    "                 The .trr always ends with the last positions and velocities, for gmx grompp -t\n"
    "  -cpi [FILE]    go on from this checkpoint if it is there, and append to the files [NAME.aacpt]\n"
    "  -cpt MINUTES   time between two checkpoints [15]\n"
    "  -maxh HOURS    write a checkpoint and stop after 0.99 of this time\n"
    "  -nsteps N      number of steps, instead of the one in the run input file\n"
    "  -npme N        PME every N steps, 1 or 2 [as in the run input file]\n"
    "  -resethway     time only the second half of the run\n"
    "  -nograph       launch every kernel on its own, without CUDA graphs\n"
    "  -keepplan      never plan the pair lists anew when the box has changed (for tests)\n"
    "  -listroom X    times the planned room for the pair lists. A list that is full gets more by itself (for tests)\n"
    "\n"
    "Exit code 0: the run is complete. 99: it stopped at a checkpoint because of a signal or -maxh and goes on with -cpi (0 for -maxh after the word mdrun, as in\n"
    "GROMACS). 1: error. GMX5X_REFUSE_EXIT=N: N instead of 1 if this program can't run the input and has written nothing, so that a launcher can start GROMACS.\n";

static volatile std::sig_atomic_t g_stop = 0;

using Clock = std::chrono::steady_clock;
static double secondsSince(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

class Log // to the screen and to NAME.log
{
public:
    Log(const std::string& path, bool append) : file_(std::fopen(path.c_str(), append ? "a" : "w"))
    {
        if (!file_) throw std::runtime_error("can't open " + path);
    }
    Log(const Log&) = delete;
    Log& operator=(const Log&) = delete;
    ~Log() { std::fclose(file_); }
    void operator()(const char* format, ...)
    {
        for (std::FILE* f : { stdout, file_ })
        {
            va_list a;
            va_start(a, format);
            std::vfprintf(f, format, a);
            va_end(a);
            std::fflush(f);
        }
    }

private:
    std::FILE* file_;
};

// The two trajectories. A frame is compressed and written in the background while the card goes on.
class Trajectories
{
public:
    // `picked`: the atoms that the .xtc holds, empty for all
    Trajectories(AaMd& md, const AaSystem& s, const std::vector<int32_t>& picked, const AaOptions& o, bool append) :
        md_(md), s_(s), picked_(picked), xtcPath_(o.xtc), trrPath_(o.trr), atoms_(int(s.inputAtom.size()))
    {
        if (s.run.nstxoutCompressed > 0)
            xtc_ = std::make_unique<AaXtcWriter>(xtcPath_, picked_.empty() ? atoms_ : int(picked_.size()), s.run.xtcPrecision, append && aaLength(xtcPath_) >= 0);
        trr_ = std::make_unique<TrrWriter>(trrPath_, append, true);
    }
    static std::vector<int> periods(const AaRun& r) { return { r.nstxoutCompressed, r.nstxout, r.nstvout, r.nstfout }; }

    // The configuration in front of `step`, if something is due. True: the forces of the step were calculated for it, md.finishStep(step) has to follow.
    bool write(int64_t step, bool last)
    {
        const auto due = [&](int every) { return AaSchedule::due(step, every); };
        const bool c = due(s_.run.nstxoutCompressed), x = due(s_.run.nstxout) || last, v = due(s_.run.nstvout) || last, f = due(s_.run.nstfout);
        if (!(c || x || v || f)) return false;
        if (f) md_.forcesOnly(step);
        const int slot = slot_;
        slot_          = (slot_ + 1) % AaMd::kSlots;
        md_.copyState(slot, step, v, f);
        wait(); // for the frame before this one
        job_ = std::async(std::launch::async, [=] {
            const AaFrame a = md_.frame(slot);
            md_.stopOn(a.flags); // nothing of a broken state gets into the files, and wait() throws this where the run can go on with new lists
            const double  t = s_.run.initTime + double(step) * s_.run.dt;
            if (c)
            {
                std::vector<float> some;
                some.reserve(3 * picked_.size());
                for (int32_t k : picked_) some.insert(some.end(), a.x.begin() + 3 * ptrdiff_t(k), a.x.begin() + 3 * ptrdiff_t(k) + 3);
                xtc_->writeFrame(step, float(t), AaBoxRows(a).v, picked_.empty() ? a.x.data() : some.data());
            }
            if (x || v || f) trr_->writeFrame(step, t, AaBoxRows(a).v, atoms_, x ? a.x.data() : nullptr, v ? a.v.data() : nullptr, f ? a.f.data() : nullptr);
        });
        return f;
    }
    void wait()
    {
        if (job_.valid()) job_.get();
    }
    void flush()
    {
        wait();
        if (xtc_) xtc_->flush();
        trr_->flush();
    }
    int                freeSlot() const { return slot_; }
    const std::string& xtcPath() const { return xtcPath_; }
    const std::string& trrPath() const { return trrPath_; }

private:
    AaMd&                        md_;
    const AaSystem&              s_;
    const std::vector<int32_t>   picked_;
    std::string                  xtcPath_, trrPath_;
    int                          atoms_, slot_ = 0;
    std::unique_ptr<AaXtcWriter> xtc_;
    std::unique_ptr<TrrWriter>   trr_;
    std::future<void>            job_;
};

static int64_t syncedLength(const std::string& path)
{
    const int64_t n = aaLength(path);
    if (n >= 0) checkpoint::Fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC)).sync();
    return n;
}

static const Clock::time_point g_started = Clock::now(); // -maxh counts from here
static int64_t                 g_saved   = -1;           // step of the last checkpoint that this process wrote

// The input is read before the first file is written. What this program can't run is refused here, and GROMACS may be able to
template<class F>
static auto input(F&& read) -> decltype(read())
{
    try
    {
        return read();
    }
    catch (const AaRefused&)
    {
        throw;
    }
    catch (const std::runtime_error& e)
    {
        throw AaRefused(e.what());
    }
}
// GROMACS's checkpoints have the same ending as this program's after the word mdrun
static bool ownCheckpoint(const std::string& path)
{
    const detail::CheckpointHead own{};
    char                         magic[sizeof(own.magic)] = {};
    return std::ifstream(path, std::ios::binary).read(magic, sizeof(magic)) && std::equal(magic, magic + sizeof(magic), own.magic);
}

static int simulate(AaOptions& o)
{
    const Clock::time_point started = Clock::now();
    const bool              resuming = !o.cpi.empty() && aaLength(o.cpi) >= 0;
    if (resuming && o.likeMdrun && !ownCheckpoint(o.cpi)) throw AaRefused(o.cpi + " isn't from this program");
    if (resuming) o.files.ldSeed = aaCheckpointSeed(o.cpi);
    std::vector<std::string> notes;
    if (!o.tpr.empty() && aaLength(o.tpr) < 0) throw std::runtime_error("can't open " + o.tpr);
    const RawSystem raw = input([&] { return o.tpr.empty() ? top::read(o.files, notes) : tpr::read(o.tpr); });
    AaSystem        s   = input([&] { return aaBuildSystem(raw); });
    s.notes.insert(s.notes.begin(), notes.begin(), notes.end());
    s.notes.insert(s.notes.end(), o.notes.begin(), o.notes.end());
    if (!o.why.empty()) s.notes.insert(s.notes.begin(), o.why);
    if (o.nsteps >= 0) s.run.nsteps = o.nsteps;
    if (o.nPme > 0) s.run.nPme = o.nPme;

    const checkpoint::WriterLock lock(o.lock);
    const std::string &          cpo = o.cpt, &gro = o.gro, &edrPath = o.edr;
    const checkpoint::Digest     signature = aaSignature(s);
    AaCheckpoint                 from;
    if (resuming)
    {
        from = aaReadCheckpoint(o.cpi, signature, s.inputAtom.size());
        if (o.last < 0) o.last = o.likeMdrun && o.nsteps >= 0 ? from.step + o.nsteps : s.run.initStep + s.run.nsteps;
        const int64_t last = o.last;
        if (from.step > last) throw std::runtime_error("the checkpoint is at step " + std::to_string(from.step) + ", behind the last step " + std::to_string(last));
        if (from.step == last && (!o.confout || aaLength(gro) >= 0))
        {
            std::printf("The run is complete (step %lld), nothing to do.\n", static_cast<long long>(last));
            return 0;
        }
        aaFromInput(from.x, from.v, s);
        s.box = makeAaBoxState(from.box[0], from.box[1], from.box[2]);
        aaCutBack(o.xtc, from.length[0]), aaCutBack(o.trr, from.length[1]), aaCutBack(edrPath, from.length[2]);
        if (o.confout) aaBackUp(gro);
    }
    else
    {
        if (o.why.empty()) // else they are from the attempt before this one
            for (const std::string* f : { &o.xtc, &o.trr, &o.edr, &o.log, &o.cpt, &o.gro })
                if (f != &o.gro || o.confout) aaBackUp(*f);
        if (!s.run.continuation) aaPrepareStart(s);
        o.last = s.run.initStep + s.run.nsteps;
    }
    const int64_t first = resuming ? from.step : s.run.initStep, last = o.last;

    Log          log(o.log, resuming);
    const AaCard card = aaThisCard();
    AaMd         md;
    md.capture   = o.graphs;
    md.followBox = !o.keepPlan;
    md.listRoom  = o.room;
    md.shrink    = o.shrink;
    md.allocate(s, card, Trajectories::periods(s.run), resuming ? &from.coupling : nullptr);
    md.start();
    auto tellSmallBox = [&, told = false]() mutable {
        if (told || md.smallBox().empty()) return;
        log("note: %s\n", md.smallBox().c_str()), told = true;
    };
    if (md.listRoom > o.room) s.notes.push_back("a pair list was full right after planning; all of them have " + std::to_string(md.listRoom / o.room) + " times the planned room now");
    {
        cudaDeviceProp p{};
        AA_V3_CHECK(cudaGetDeviceProperties(&p, 0));
        const AaRun& r = s.run;
        log("AA-v3, %s: %s\n", (o.tpr.empty() ? o.files.top : o.tpr).c_str(), raw.title.c_str());
        log("%zu sites: %d solute atoms and %d waters with %d sites; box %.4f x %.4f x %.4f nm\n", s.inputAtom.size(), s.nSolute, s.nWaters, s.water.sites, double(s.box.box.x),
            double(s.box.box.y), double(s.box.box.z));
        if (s.tilt.any()) log("tilted box: b leans over by %.4f a, c by %.4f a and %.4f b\n", double(s.tilt.xy), double(s.tilt.xz), double(s.tilt.yz));
        log("cutoff %.3f nm%s, PME mesh %d x %d x %d every %d step(s), time step %g ps, %s, %s\n", double(s.params.rc), s.params.useForceSwitch ? " (force switch)" : "", s.params.pmeNx,
            s.params.pmeNy, s.params.pmeNz, r.nPme, r.dt, r.constraintKind == kNoConstraints ? "no constraints" : r.constraintKind == kHBonds ? "constraints on hydrogen bonds" : "constraints on all bonds",
            !r.pressureCoupling ? "constant volume" : r.semiIsotropic ? "semi-isotropic C-rescale" : "isotropic C-rescale");
        for (const std::string& note : s.notes) log("note: %s\n", note.c_str());
        tellSmallBox();
        if (s.nFourier > 0 && size_t(s.nFourier) < s.ryckaerts.size()) log("note: the energy term Ryckaert-Bell. includes %d Fourier dihedrals (type 5)\n", s.nFourier);
        log("%s, sm_%d, %d SMs, %zu MB; prepared in %.1f s\n", p.name, card.arch, card.sms, md.deviceBytes() >> 20, secondsSince(started));
        log("steps %lld to %lld%s\n", static_cast<long long>(first), static_cast<long long>(last), resuming ? ", from a checkpoint" : "");
        log("%12s %12s %16s %14s %16s %10s %12s %12s\n", "step", "time/ps", "potential", "kinetic", "conserved", "T/K", "p/bar", "density");
    }

    Trajectories files(md, s, raw.run.xtcAtoms, o, resuming);
    AaEnergyFile edr(edrPath, aaEnergyTerms(s, raw.run.tcNames), s.run.dt, resuming);
    const double mass     = aaTotalMass(s);
    int          warnings = 0, earlier = 0, pending = 0; // LINCS warnings since the last plan and before it; records to fetch
    AaFrame      final;
    bool         warned = false; // about a drive that can't sync folders

    const auto energies = [&] {
        for (const AaRecordV3& r : md.records())
        {
            const AaThermo t = aaThermo(r, s, mass);
            if (!std::isfinite(t.conserved + t.pressure)) throw std::runtime_error("the energy of step " + std::to_string(t.step) + " is not finite");
            if (AaSchedule::due(t.step, s.run.nstenergy) || t.step == last) edr.write(t);
            if (AaSchedule::due(t.step, s.run.nstlog) || t.step == last || t.step == first)
                log("%12lld %12.3f %16.4f %14.4f %16.4f %10.3f %12.3f %12.3f\n", static_cast<long long>(t.step), t.time, t.potential, t.kinetic, t.conserved, t.temperature, t.pressure, t.density);
        }
        edr.flush();
        pending       = 0;
        const int now = md.checkFlags();
        if (now > warnings) log("LINCS warnings so far: %d\n", earlier + now);
        warnings = now;
    };
    const auto save = [&](int64_t step) {
        energies();
        files.flush();
        const int slot = files.freeSlot();
        md.copyState(slot, step, true, false);
        AaCheckpoint c;
        final  = md.frame(slot);
        c.step = step, c.ldSeed = uint32_t(s.run.ldSeed), c.coupling = md.coupling(), c.x = final.x, c.v = final.v;
        std::copy(std::begin(final.box), std::end(final.box), c.box);
        c.length[0] = syncedLength(files.xtcPath()), c.length[1] = syncedLength(files.trrPath()), c.length[2] = syncedLength(edrPath);
        const std::string warning = aaWriteCheckpoint(cpo, c, signature);
        if (!warning.empty() && !std::exchange(warned, true)) log("note: %s\n", warning.c_str());
        g_saved = step;
    };
    int64_t    rebuilds = 0, prunes = 0;
    const auto count    = [&] { rebuilds += md.pairs.rebuilds(md.stream()), prunes += md.pairs.prunes(md.stream()); };
    // The box has changed: records and frames first, because everything on the card goes.
    const auto planAnew = [&](int64_t step) {
        energies(), files.flush(), count();
        earlier += warnings, warnings = 0;
        md.planAnew(s, step);
        log("note: new pair lists at step %lld for a box of %.4f x %.4f x %.4f nm\n", static_cast<long long>(step), double(s.box.box.x), double(s.box.box.y), double(s.box.box.z));
        tellSmallBox();
    };
    // Where the host has something to do next: a frame, the end, or a look at clock, signals and flags.
    const auto nextStop = [&](int64_t step) {
        const int64_t base = md.schedule().segmentBase();
        int64_t       to   = std::min(last, (step / base + 16) * base);
        for (int every : Trajectories::periods(s.run))
            if (every > 0) to = std::min(to, (step / every + 1) * every);
        for (int64_t t = step; t < to; ++t)
        {
            pending += md.schedule().recorded(t);
            if (pending == md.ringSize()) return t + 1;
        }
        return to;
    };

    Clock::time_point timer = Clock::now(), saved = timer, looked = timer;
    std::clock_t      ticks = std::clock();
    double            wait  = std::min(1.0, o.cptMinutes); // minutes to the first checkpoint
    int64_t           timed = first;
    bool              reset = !o.resetHalfway, early = false;
    for (int64_t step = first;;)
    {
        const bool end = step == last;
        // The files hold the frame in front of a checkpoint already.
        const bool split = (step > first || !resuming) && files.write(step, end);
        early            = !end && (g_stop || (o.maxHours > 0.0 && secondsSince(g_started) > 0.99 * 3600.0 * o.maxHours));
        if (end || early || secondsSince(saved) > 60.0 * wait) save(step), saved = looked = Clock::now(), wait = o.cptMinutes;
        if (early) break;
        if (split) md.finishStep(step), pending += md.schedule().recorded(step);
        else if (end) md.run(step, step + 1);
        if (end) break;
        if (split) ++step;
        else
        {
            step = md.run(step, nextStop(step));
            if (md.boxMoved() && step < last && !o.keepPlan) planAnew(step);
        }
        if (pending >= md.ringSize() - 1 || secondsSince(looked) > 10.0) energies(), looked = Clock::now();
        if (!reset && step - first >= (last - first) / 2)
        {
            AA_V3_CHECK(cudaStreamSynchronize(md.stream()));
            timer = Clock::now(), ticks = std::clock(), timed = step, reset = true;
        }
    }
    if (!early) energies();
    AA_V3_CHECK(cudaStreamSynchronize(md.stream()));
    const double seconds = secondsSince(timer);
    files.flush();
    const int64_t done = (early ? md.coupling().currentStep : last + 1) - timed;
    if (seconds > 0.0 && done > 0)
        log("%lld steps in %.2f s: %.2f us per step, %.2f ns/day; %zu graphs\n", static_cast<long long>(done), seconds, 1e6 * seconds / double(done), 86.4 * s.run.dt * double(done) / seconds, md.graphs());
    count();
    log("pair lists: %lld rebuilds and %lld prunes in these %lld steps\n", static_cast<long long>(rebuilds), static_cast<long long>(prunes),
        static_cast<long long>((early ? md.coupling().currentStep : last + 1) - first));
    // The last lines of gmx mdrun, also when a run is stopped: scripts look for them
    const auto finished = [&] {
        if (!o.likeMdrun) return;
        const double wall = std::max(seconds, 1e-9), core = double(std::clock() - ticks) / CLOCKS_PER_SEC, ns = 1e-3 * s.run.dt * double(std::max<int64_t>(done, 1));
        log("\n%12s %12s %12s %10s\n%12s %12.3f %12.3f %10.1f\n", "", "Core t (s)", "Wall t (s)", "(%)", "Time:", core, wall, 100.0 * core / wall);
        log("%12s %12s %12s\n%12s %12.3f %12.3f\n", "", "(ns/day)", "(hour/ns)", "Performance:", 86400.0 * ns / wall, wall / 3600.0 / ns);
        const std::time_t now = std::time(nullptr);
        log("Finished mdrun on rank 0 %s\n", std::ctime(&now));
    };
    if (early)
    {
        log("Stopped in front of step %lld. Go on with -cpi.\n", static_cast<long long>(md.coupling().currentStep));
        finished();
        return o.likeMdrun && !g_stop ? 0 : 99;
    }
    if (o.confout)
    {
        aaMakeWhole(s, final.box, final.x);
        aaWriteGro(gro, raw, final);
    }
    log("Complete.\n");
    finished();
    return 0;
}

int main(int argc, char** argv)
{
    const std::string help = argc > 1 ? argv[argc > 2 && std::string(argv[1]) == "mdrun" ? 2 : 1] : "";
    if (help == "-h" || help == "--help")
    {
        std::fputs(kUsage, stdout);
        return 0;
    }
    for (int signal : { SIGINT, SIGTERM, SIGUSR1 }) std::signal(signal, [](int) { g_stop = 1; });
    try
    {
        int64_t before = -1; // the checkpoint that the last attempt started from
        for (AaOptions o = aaOptions(argc, argv);;)
        {
            try
            {
                return simulate(o);
            }
            catch (const AaStop& e)
            {
                // A list overflows when some place has become much denser than at the start. The last checkpoint and lists planned for it get over that, once for
                // every checkpoint, and then with more room, or with room for a smaller box: 3 %, 6 % and 12 %. A system that has blown up ends the run.
                if (!e.newListsHelp()) throw;
                const bool smaller = (e.flags & kFlagBoxTooSmall) != 0;
                if (g_saved <= before && (smaller ? e.smallBox || (o.shrink = std::max(0.03, 2.0 * o.shrink)) > 0.13 : (o.room *= 1.5f) > 3.5f)) throw; // no new checkpoint
                before     = g_saved;
                o.keepPlan = false; // the box has to be followed now
                if (g_saved >= 0) o.cpi = o.cpt;
                o.why = std::string(e.what()) + (o.cpi.empty() ? smaller ? ". Beginning again with lists for a smaller box." : ". Beginning again with larger pair lists."
                                                                 : ". Going on from the last checkpoint with new pair lists.");
            }
        }
    }
    catch (const AaRefused& e)
    {
        std::fprintf(stderr, "AA-v3 can't run this: %s\n", e.what());
        return aaRefuseExit();
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "AA-v3: %s\n", e.what());
        return 1;
    }
}
