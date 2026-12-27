// CG-V79: the universal loop inside gmx mdrun (ORION). Only mdrun/md.cpp includes this, behind its own headers. The class here turns a run of GROMACS into one of
// the engine and back: which loop, start state, checkpoint, energies, pulling. What needs the variables of do_md is in the two .inc files:
//
//   orion_v79_preflight.inc   in front of init_mdoutf: V78's checks, then this loop's
//   orion_v79_entry.inc       in front of the loop over steps: the run
#ifndef GMX5X_ORION_V79_MDRUN_HPP
#define GMX5X_ORION_V79_MDRUN_HPP

#include "orion_v79_choice.hpp"
#include "orion_v79_engine.hpp"
#include "orion_v79_hooks.hpp"

#include <unistd.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <optional>
#include <type_traits>
#include <utility>

#include "gromacs/fileio/tpxio.h"
#include "gromacs/fileio/trrio.h"
#include "gromacs/gmx5x/astra_pending_output.hpp"
#include "gromacs/math/units.h"
#include "gromacs/mdlib/energyoutput.h"
#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdlib/mdoutf.h"
#include "gromacs/mdtypes/group.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/pulling/pull_internal.h"
#include "gromacs/topology/topology.h"

namespace gmx5x
{
inline void noReport(const char*) {} // instead of V78's reportRefusal() while its checks are only asked, see orion_v79_preflight.inc

namespace v79
{

static_assert(std::is_same_v<real, float>, "the engine works in mixed precision");

class MdrunLoop
{
public:
    explicit MdrunLoop(FILE* log) : log_(log)
    {
        if (!nativeRun()) return;
        try
        {
            choice_ = loopChoice();
        }
        catch (const std::exception& e)
        {
            refuse(Refusal("loop", e.what()));
        }
        wanted_ = choice_ == LoopChoice::Universal;
        if (loopOfCheckpoint() == "universal")
        {
            if (choice_ == LoopChoice::Classic) refuse(Refusal("loop", "this checkpoint comes from the universal loop, and the run stays there: leave GMX5X_LOOP=classic out"));
            if (choice_ == LoopChoice::Auto) take("checkpoint", "the run began on this loop");
        }
#ifndef GMX5X_EWALD
        if (choice_ == LoopChoice::Classic) refuse(Refusal("loop", "this program doesn't have the loop of V78"));
        if (!wanted_) take("program", "this program doesn't have the loop of V78");
#endif
    }

    // ----------------------------------------------------------------------------------------------------- which loop
    // The image has another engine for all-atom inputs, a program of its own. A launcher that can start it sets GMX5X_ALL_ATOM_EXIT=N and gets that exit code for such an input, before any
    // output. A run that has begun here stays here
    void allAtom(const gmx_mtop_t& top, bool goesOn) const
    {
        const int exit = exitCode("GMX5X_ALL_ATOM_EXIT");
        if (!nativeRun() || !exit || goesOn || choice_ != LoopChoice::Auto) return;
        double particles = 0.0, charged = 0.0, mass = 0.0;
        for (const gmx_molblock_t& b : top.molblock)
        {
            const t_atoms& atoms = top.moltype[std::size_t(b.type)].atoms;
            for (int k = 0; k < atoms.nr; ++k) particles += b.nmol, charged += atoms.atom[k].q != 0.0f ? b.nmol : 0, mass += double(atoms.atom[k].m) * b.nmol;
        }
        if (!looksAllAtom(particles, charged, mass)) return;
        std::fprintf(stderr, "\nGMX5X_V79 REFUSE code=all-atom %.0f particles, %.0f %% of them charged, %.1f u on average: an input for the all-atom engine\n", particles, 100.0 * charged / particles, mass / particles);
        std::fflush(stderr);
        gmx_exit_on_fatal_error(ExitType_Abort, exit);
    }
    // In front of V78's checks, which don't look at this: with auto the universal loop gets the input, and refuses it
    void temperatureGroups(const t_inputrec& ir)
    {
        if (!nativeRun() || wanted_ || ir.etc == TemperatureCoupling::No) return;
        for (int g = 0; g < ir.opts.ngtc; ++g)
            if (ir.opts.tau_t[g] >= 0 && fewAndNotWhole(double(ir.opts.nrdf[g])))
            {
                const std::string text = "temperature group " + std::to_string(g + 1) + " has " + std::to_string(ir.opts.nrdf[g]) + " degrees of freedom. Below 3, v-rescale needs a whole number";
                if (choice_ == LoopChoice::Classic) refuse(Refusal("tc-grps", text + ", in GROMACS as well: put these few beads into a larger group", true));
                return take("tc-grps", text);
            }
    }
    // V78's preflight asks for GMX5X_NATIVE itself. While this loop is certain, it doesn't find it and does nothing.
    // Its bricks need a box of a certain height. With few beads its older lists, which don't need that, are faster than the universal loop, so auto takes them for lower boxes.
    // This has to be known in front of its checks, because they make a plan for one kind of lists. GMX5X_NB of the user counts more.
    void beforeClassic(const matrix box, const char* tpr, int beads, bool mesh, bool coupled, bool goesOn, bool onCard)
    {
        if (wanted_) native_ = std::getenv("GMX5X_NATIVE"), ::unsetenv("GMX5X_NATIVE");
#ifdef GMX5X_EWALD
        const char* const lists = std::getenv("GMX5X_NB");
        if (wanted_ || !nativeRun() || !onCard || choice_ != LoopChoice::Auto || (lists && std::strcmp(lists, "auto") != 0)) return;
        const Card card = Engine::card();
        if (beads > fewBeads(mesh, card.sms)) return;
        ClassicPlan p;
        for (std::size_t d = 0; d < 3; ++d) p.box[d] = p.inputBox[d] = double(box[d][d]);
        if (goesOn)
        {
            t_inputrec ir;
            gmx_mtop_t top;
            matrix     first;
            int        n = 0;
            read_tpx(tpr, &ir, first, &n, nullptr, nullptr, &top);
            for (int d = 0; d < DIM; ++d) p.inputBox[std::size_t(d)] = double(first[d][d]);
        }
        p.coupled = coupled, p.sms = card.sms; // p.inner is 0: its plan isn't there yet. Boxes that are too low only because of long inner lists go to the universal loop, see look()
        if (card.arch != 75) low_ = tooLowForBricks(p);
        if (!low_.empty()) lists_ = lists ? lists : "", ::setenv("GMX5X_NB", "i16", 1);
#else
        (void)box, (void)tpr, (void)beads, (void)mesh, (void)coupled, (void)goesOn, (void)onCard;
#endif
    }
    void afterClassic()
    {
        if (wanted_ && !native_.empty()) ::setenv("GMX5X_NATIVE", native_.c_str(), 1);
        if (low_.empty()) return;
        if (!wanted_) code_ = "low-box", reason_ = "GMX5X_NB=i16, " + low_.substr(low_.find(':') + 2);
        else if (lists_.empty()) ::unsetenv("GMX5X_NB");
        else ::setenv("GMX5X_NB", lists_.c_str(), 1);
    }
#ifdef GMX5X_EWALD
    void classicRefuses(const char* why) // stands where V78 ends the program
    {
        if (choice_ == LoopChoice::Classic)
        {
            reportRefusal(why);
            gmx_fatal(FARGS, "GMX5X_START_REFUSED before init_mdoutf: %s", why);
        }
        take("input", why);
    }
    // V78 takes the input: can it also keep the run? plan, h and ewald are its own
    template<class Plan, class Host, class Stamp>
    void look(const Plan& plan, const Host& h, const Stamp& ewald, const char* tpr, bool coupled, bool goesOn)
    {
        if (choice_ != LoopChoice::Auto) return;
        ClassicPlan p;
        for (std::size_t d = 0; d < 3; ++d) p.box[d] = p.inputBox[d] = double(h.box[d]);
        const auto look = [&p](const std::array<double, 3>& edge, const float* x, std::size_t beads, std::size_t step) {
            for (int gap : Engine::emptyParts(edge, x, beads, step)) p.gap = std::max(p.gap, gap);
        };
        look(p.box, reinterpret_cast<const float*>(h.x.data()), h.x.size(), sizeof h.x[0] / sizeof(float));
        if (goesOn)
        {
            t_inputrec ir;
            gmx_mtop_t top;
            matrix     box;
            int        beads = 0;
            std::vector<gmx::RVec> x(h.x.size());
            read_tpx(tpr, &ir, box, &beads, gmx::as_rvec_array(x.data()), nullptr, &top);
            for (int d = 0; d < DIM; ++d) p.inputBox[std::size_t(d)] = double(box[d][d]);
            look(p.inputBox, x[0], x.size(), 3);
        }
        const Card card = Engine::card();
        p.coupled = coupled, p.inner = double(plan.list.inner), p.sms = card.sms;
        p.bricks = card.arch != 75 && v77::rowFallback(plan, 1, true, 10, 1.33F).empty(); // as in V78's selectBricks(): shd::kMostStride, shd::kMostInner
        if (ewald.tier == "spme")
        {
            std::vector<int> constraints;
            for (const auto& b : h.bonded)
                if (std::strncmp(b.name, "CONSTR", 6) == 0) constraints.insert(constraints.end(), b.atoms, b.atoms + 2);
            p.charges = ewald.nCharged, p.cutoff = ewald.spmeRc;
            p.chargedBeads = chargedBeads(h.charge, h.exclStart, h.exclAtoms), p.heldPairs = heldPairs(h.charge, h.exclStart, h.exclAtoms, constraints);
        }
        const std::string why = whyNotClassic(p);
        if (!why.empty()) take(why.substr(0, why.find(':')), why.substr(why.find(':') + 2));
    }
#endif
    // One line in the log of every run: GMX5X_ROUTE asked=auto|classic|universal loop=classic|universal [code=WORD REASON]
    void sayRoute() const
    {
        if (!nativeRun()) return;
        const char* const names[] = { "auto", "classic", "universal" };
        const std::string line = std::string("GMX5X_ROUTE asked=") + names[int(choice_)] + " loop=" + (wanted_ ? "universal" : "classic") + (code_.empty() ? "" : " code=" + code_ + " " + reason_);
        say(log_, line);
        if (!code_.empty()) say(stderr, line);
    }
    // GROMACS makes the constraints of the start configuration right with its own code before this loop gets the run. In single precision its SHAKE can't reach a very small tolerance: it writes
    // step0b.pdb, which nobody expects here, and the run ends with that. So the reason is said before
    void startConstraints(const t_inputrec& ir) const
    {
        if (!wanted_ || ir.eConstrAlg != ConstraintAlgorithm::Shake || ir.bContinuation || ir.shake_tol >= 1e-5) return;
        char number[32];
        std::snprintf(number, sizeof number, "%g", double(ir.shake_tol));
        const std::string line = std::string("GMX5X_V79 note: GROMACS's own SHAKE makes the constraints of the start configuration right, and in single precision it may not reach shake-tol = ") + number
                                 + ". If this run ends with step0b.pdb, that is why, and a larger shake-tol, such as the default 1e-4, cures it. After the start the constraints are solved with LINCS";
        say(log_, line), say(stderr, line);
    }
    bool    wanted() const { return wanted_; }          // this loop shall do the run
    bool    active() const { return engine_ != nullptr; } // it has taken the input
    Engine& engine() { return *engine_; }

    // fresh: a new run, not one from a checkpoint
    void prepare(const char* tpr, const Engine::Live& live, t_state& state, bool fresh, int beads, int threads)
    {
        // Later mdrun sends the velocity of the box through init_parrinellorahman(), which can change its last bit
        for (int d = 0; d < 3 && state.hasEntry(StateEntry::BoxV); ++d) boxVelocity_[d] = double(state.boxv[d][d]);
        std::unique_ptr<Engine> engine(new Engine(tpr, live, [log = log_](const std::string& line) {
            say(log, "GMX5X_V79 " + line);
            if (line.compare(0, 10, "CARD FAULT") == 0) say(stderr, "GMX5X_V79 " + line); // whoever looks after the nodes reads the job's output, not the .log file
        }));
        if (engine->system().size() != beads) throw Refusal("size", "the .tpr has another number of beads than mdrun");
        for (const std::string& note : engine->system().notes) say(log_, "GMX5X_V79 " + note);
        // Frozen beads don't move along their frozen axes. The grompp of this line of GROMACS clears these velocities, older ones left it to mdrun, in front of the removal of COM motion.
        for (std::size_t i = 0; fresh && i < std::size_t(beads); ++i)
            for (int d = 0; d < DIM; ++d)
                if (engine->system().word[i] & (bead::kFrozenX << d)) state.v[i][d] = 0;
        if (plumedOfMdrun())
        {
            if (!std::getenv("PLUMED_NUM_THREADS")) plumedOfMdrun()("setNumOMPthreads", &threads);
            engine->usePlumed(plumedOfMdrun());
        }
        engine_        = std::move(engine);
        universalRun() = true;
    }

    static int exitCode(const char* name) // that a launcher asks for: 2 to 125, or 0 for none
    {
        const char* const own = std::getenv(name);
        const int         n   = own ? std::atoi(own) : 0;
        return n > 1 && n < 126 ? n : 0;
    }
    [[noreturn]] static void refuse(const std::exception& e) // no file has been touched
    {
        const auto*       r    = dynamic_cast<const Refusal*>(&e);
        const std::string code = r ? r->code : "input";
        std::fprintf(stderr, "\nGMX5X_V79 REFUSE code=%s %s\n", code.c_str(), e.what());
        std::fflush(stderr);
        // A launcher that goes on with GROMACS itself has to tell this end from all others, which have exit code 1: GMX5X_REFUSE_EXIT=N gives it a code of its own. Not where that
        // would only hide something: a switch with a typing error, a damaged file, a card without free memory, or an input at which GROMACS stops as well
        static constexpr const char* kStop[] = { "loop", "pairs", "ewald", "GMX5X_NUMBERS", "test", "stand-in", "plan", "settings", "topology", "coordinates", "tpr-version", "tpr-parts", "memory", "plumed-version" };
        const int exit = exitCode("GMX5X_REFUSE_EXIT");
        if (r && !r->stockToo && exit && std::find(std::begin(kStop), std::end(kStop), code) == std::end(kStop)) gmx_exit_on_fatal_error(ExitType_Abort, exit);
        gmx_fatal(FARGS, "GMX5X_START_REFUSED before any output: %s", e.what());
    }
    // In the middle of a run: the files are good up to the last step that they have. logFile: its name without the ending also names the file for the last good state; null: the run has no files
    [[noreturn]] void fail(const std::exception& e, const char* logFile, const t_inputrec& ir) const
    {
        const auto* s = dynamic_cast<const Stop*>(&e);
        for (FILE* to : { log_, stderr })
            if (to) std::fprintf(to, "\nGMX5X_V79 STOP step=%" PRId64 " failure_flags=0x%x\n", s ? s->step : int64_t(-1), s ? s->flags : 0u);
        std::fflush(nullptr); // gmx_fatal leaves with _Exit(): what is still in the buffers of .edr, pulling and PLUMED would be lost
        const std::string saved = s && logFile ? saveLastGood(logFile, ir) : std::string();
        gmx_fatal(FARGS, "The run can't go on: %s%s", e.what(), saved.c_str());
    }
    std::string saveLastGood(std::string name, const t_inputrec& ir) const // returns what to tell the user; whatever goes wrong here mustn't hide the reason of the stop
    {
        try
        {
            const HostFrame   f      = engine_->lastGood();
            const std::size_t slash  = name.rfind('/'), dot = name.rfind('.');
            const std::string folder = slash == std::string::npos ? "." : name.substr(0, slash + 1);
            if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) name.resize(dot);
            name += "_stop.trr";
            if (f.x.empty() || ::access(folder.c_str(), W_OK) != 0) return "";
            matrix edges;
            box(f.box.edge, edges);
            gmx_trr_write_single_frame(name, f.step, real(ir.init_t + double(f.step) * ir.delta_t), 0, edges, int(f.x.size()), reinterpret_cast<const rvec*>(f.x.data()), reinterpret_cast<const rvec*>(f.v.data()), nullptr);
            return "\n\n" + name + " has the positions and velocities of step " + std::to_string(f.step) + ", the last one that was still good. A run of 100 steps from there with a frame in every step\n"
                   "(nsteps = 100, nstxout = 1, gen-vel = no; gmx grompp -t " + name + ") shows what happened.";
        }
        catch (const std::exception&)
        {
            return "";
        }
    }

    // --------------------------------------------------------------------------------------------------------- states
    void start(const t_state& state, const gmx_ekindata_t& ekind, bool ekinFromCheckpoint, int64_t step, bool fresh)
    {
        const System&     s = engine_->system();
        const std::size_t n = std::size_t(s.size());
        RunState          r;
        r.step = step;
        for (std::size_t d = 0; d < 3; ++d) r.edge[d] = double(state.box[d][d]);
        r.x.resize(n), r.v.resize(n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t d = 0; d < 3; ++d) r.x[i][d] = state.x[i][int(d)], r.v[i][d] = state.v[i][int(d)];
        CouplingCheckpoint& c = r.coupling;
        c.fromCheckpoint      = ekinFromCheckpoint;
        for (int g = 0; g < s.coupling.nTc; ++g)
        {
            if (ekinFromCheckpoint)
                for (int k = 0; k < 6; ++k) c.half[g][k] = double(ekind.tcstat[g].ekinh(kRow[k], kColumn[k]));
            if (std::size_t(g) < state.therm_integral.size()) c.thermostatWork[g] = state.therm_integral[g];
        }
        c.barostatWork = state.baros_integral;
        for (int d = 0; d < 3; ++d) c.boxVelocity[d] = boxVelocity_[d];
        for (int k = 0; k < 9 && state.hasEntry(StateEntry::PressurePrevious); ++k) c.pressure[k] = double(state.pres_prev[k / 3][k % 3]);
        for (const auto& centre : state.pull_com_prev_step) r.pullCentres.push_back({ centre[0], centre[1], centre[2] });
        if (!fresh) r.plans = plansOfCheckpoint();
        engine_->start(r, fresh);
        done_ = step;
        say(log_, "GMX5X_PATH loop=universal " + engine_->path());
    }
    // What stock's checkpoint holds, for the state in front of a step. The entries that the run doesn't have stay as they are.
    void store(const RunState& r, t_state* state, gmx_ekindata_t* ekind) const
    {
        box(r.edge, state->box);
        for (std::size_t i = 0; i < r.x.size(); ++i)
            for (std::size_t d = 0; d < 3; ++d) state->x[i][int(d)] = r.x[i][d], state->v[i][int(d)] = r.v[i][d];
        plansForCheckpoint()        = r.plans;
        const CouplingCheckpoint& c = r.coupling;
        for (int g = 0; g < engine_->system().coupling.nTc; ++g)
        {
            t_grp_tcstat& t = ekind->tcstat[g];
            tensor(c.half[g], &t.ekinh);
            t.ekinh_old = t.ekinf = t.ekinh; // stock only starts from ekinh
            if (std::size_t(g) < state->therm_integral.size()) state->therm_integral[g] = c.thermostatWork[g];
        }
        state->baros_integral = c.barostatWork;
        if (state->hasEntry(StateEntry::BoxV)) box({ c.boxVelocity[0], c.boxVelocity[1], c.boxVelocity[2] }, state->boxv);
        for (int k = 0; k < 9 && state->hasEntry(StateEntry::PressurePrevious); ++k) state->pres_prev[k / 3][k % 3] = real(c.pressure[k]);
        if (state->pull_com_prev_step.size() == r.pullCentres.size())
            for (std::size_t g = 0; g < r.pullCentres.size(); ++g) state->pull_com_prev_step[g] = { r.pullCentres[g][0], r.pullCentres[g][1], r.pullCentres[g][2] };
    }
    void store(const HostFrame& f, t_state* state, gmx::ArrayRef<gmx::RVec> force) const
    {
        box(f.box.edge, state->box);
        for (std::size_t i = 0; i < f.x.size(); ++i)
            for (std::size_t d = 0; d < 3; ++d) state->x[i][int(d)] = f.x[i][d];
        for (std::size_t i = 0; i < f.v.size(); ++i)
            for (std::size_t d = 0; d < 3; ++d) state->v[i][int(d)] = f.v[i][d];
        for (std::size_t i = 0; i < f.f.size(); ++i)
            for (std::size_t d = 0; d < 3; ++d) force[i][int(d)] = f.f[i][d];
    }

    // ------------------------------------------------------------------------------------------------- energies and pulling
    struct Output // what stock's functions for .edr, .log and pulling need
    {
        const t_inputrec*   ir;
        gmx::EnergyOutput&  energies;
        gmx_mdoutf_t        files;
        gmx_enerdata_t*     enerd;
        gmx_ekindata_t*     ekind;
        t_state*            state;
        t_fcdata*           fcd;
        const gmx::Constraints* constr;
        pull_t*             pull;
        real                mass;
        bool                fresh;
    };
    void fetch() // everything that the engine has finished
    {
        std::vector<Record> more = engine_->records();
        records_.insert(records_.end(), more.begin(), more.end());
        if (engine_->system().pull) rows_.push_back(engine_->pullRows());
    }
    void write(int64_t end, const Output& to) // of all steps in front of `end` that haven't been written
    {
        std::size_t used = 0;
        for (; done_ < end; ++done_)
        {
            while (used < records_.size() && records_[used].step < done_) ++used;
            if (used < records_.size() && records_[used].step == done_) energies(records_[used], to);
            else if (engine_->recorded(done_)) throw std::logic_error("no energies of step " + std::to_string(done_));
            else to.energies.recordNonEnergyStep();
            if (to.pull && !rows_.empty()) pulling(done_, to);
        }
        records_.erase(std::remove_if(records_.begin(), records_.end(), [&](const Record& r) { return r.step < done_; }), records_.end());
        rows_.erase(std::remove_if(rows_.begin(), rows_.end(), [&](const PullRows& r) { return r.values == 0 || r.first + int64_t(r.data.size()) / r.values <= done_; }), rows_.end());
    }
    void writeLast(int64_t end, const Output& to) noexcept // after a stop: energies and pulling of the steps that were still good, they help to find the reason
    {
        try
        {
            fetch();
            write(end, to);
        }
        catch (const std::exception& e) // the stop is what the user has to read
        {
            say(log_, std::string("GMX5X_V79 the last energies couldn't be written: ") + e.what());
        }
    }

    static void say(FILE* log, const std::string& line)
    {
        if (log) std::fprintf(log, "%s\n", line.c_str()), std::fflush(log);
    }

private:
    void take(std::string code, std::string why) { wanted_ = true, code_ = std::move(code), reason_ = std::move(why); }

    static constexpr int kRow[6] = { XX, YY, ZZ, XX, XX, YY }, kColumn[6] = { XX, YY, ZZ, YY, ZZ, ZZ };

    static void tensor(const double (&from)[6], gmx::Matrix3x3* to)
    {
        for (int k = 0; k < 6; ++k) (*to)(kRow[k], kColumn[k]) = (*to)(kColumn[k], kRow[k]) = real(from[k]);
    }
    void box(const std::array<double, 3>& edge, matrix to) const // or its velocity
    {
        const auto rows = Box{ edge, engine_->system().box.tilt }.matrix();
        for (int a = 0; a < DIM; ++a)
            for (int b = 0; b < DIM; ++b) to[a][b] = real(rows[std::size_t(a)][std::size_t(b)]);
    }

    void energies(const Record& r, const Output& to)
    {
        using F = InteractionFunction;
        static constexpr std::pair<Energy, F> kTerms[] = {
            { kEnLjSr, F::LennardJonesShortRange }, { kEnCoulSr, F::CoulombShortRange }, { kEnCoulRecip, F::CoulombReciprocalSpace }, { kEnDispCorr, F::DispersionCorrection },
            { kEnLj14, F::LennardJones14 }, { kEnCoul14, F::Coulomb14 }, { kEnBond, F::Bonds }, { kEnG96Bond, F::GROMOS96Bonds }, { kEnHarmonic, F::HarmonicPotential },
            { kEnFene, F::FENEBonds }, { kEnRestraintPot, F::RestraintBonds }, { kEnAngle, F::Angles }, { kEnG96Angle, F::GROMOS96Angles }, { kEnUreyBradley, F::UreyBradleyPotential },
            { kEnRestrAngle, F::RestrictedBendingPotential }, { kEnProper, F::ProperDihedrals }, { kEnRyckaert, F::RyckaertBellemansDihedrals }, { kEnCbt, F::CombinedBendingTorsionPotential },
            { kEnFourier, F::FourierDihedrals }, { kEnImproper, F::ImproperDihedrals }, { kEnPerImproper, F::PeriodicImproperDihedrals }, { kEnPosRes, F::PositionRestraints },
            { kEnFlatBottom, F::FlatBottomedPositionRestraints }, { kEnDihRes, F::DihedralRestraints }, { kEnPull, F::CenterOfMassPullingEnergy }
        };
        static_assert(sizeof kTerms / sizeof kTerms[0] == std::size_t(kEnergies), "every energy has a place in the .edr file");
        const CouplingSettings& c      = engine_->system().coupling;
        auto&                   term   = to.enerd->term;
        double                  sum    = 0.0;
        for (const auto& t : kTerms) term[t.second] = real(r.energy[t.first]), sum += r.energy[t.first];
        const double volume                   = r.box[0] * r.box[1] * r.box[2];
        term[F::PressureDispersionCorrection] = real(c.tailPressure / (volume * volume));

        double all[6] = {}, freedom = 0.0;
        for (int g = 0; g < c.nTc; ++g)
        {
            const double (&k)[6] = r.kinetic[g];
            t_grp_tcstat& t      = to.ekind->tcstat[g];
            tensor(k, &t.ekinf);
            t.T      = c.nrdf[g] > 0.0 ? real(2.0 * (k[0] + k[1] + k[2]) / (c.nrdf[g] * gmx::c_boltz)) : 0;
            t.lambda = real(r.lambda[g]);
            for (int d = 0; d < 6; ++d) all[d] += k[d];
            freedom += c.nrdf[g];
        }
        tensor(all, &to.ekind->ekin);
        const double kinetic         = all[0] + all[1] + all[2];
        term[F::PotentialEnergy]     = real(sum);
        term[F::KineticEnergy]       = real(kinetic);
        term[F::TotalEnergy]         = real(sum + kinetic);
        term[F::Temperature]         = freedom > 0.0 ? real(2.0 * kinetic / (freedom * gmx::c_boltz)) : 0;
        term[F::Pressure]            = real((r.pressure[0] + r.pressure[4] + r.pressure[8]) / 3.0);
        if (integratorHasConservedEnergyQuantity(to.ir)) term[F::ConservedEnergy] = real(sum + kinetic + engine_->conservedPart(r));

        matrix edge;
        ::tensor virial, pressure;
        box({ r.box[0], r.box[1], r.box[2] }, edge);
        box({ r.boxVelocity[0], r.boxVelocity[1], r.boxVelocity[2] }, to.state->boxv);
        for (int k = 0; k < 9; ++k) virial[k / 3][k % 3] = real(r.virial[k]), pressure[k / 3][k % 3] = real(r.pressure[k]);
        to.energies.setGpuConstraintRmsd(r.constraintSum[1] > 0.0 ? real(std::sqrt(r.constraintSum[0] / r.constraintSum[1])) : 0);

        const auto&  o     = to.ir->outputControl;
        const auto   due   = [&](int period) { return period > 0 && r.step % period == 0; };
        const bool   ended = r.step == engine_->last(), edr = due(o.nstenergy) || ended, log = due(o.nstlog) || ended || (to.fresh && r.step == engine_->first());
        const double time  = to.ir->init_t + double(r.step) * to.ir->delta_t;
        const rvec   dipole = { 0, 0, 0 };
        to.energies.addDataAtEnergyStep(false, due(o.nstcalcenergy), time, to.mass, to.enerd, to.ir->fepvals.get(), edge,
                                        gmx::PTCouplingArrays{ to.state->boxv, to.state->nosehoover_xi, to.state->nosehoover_vxi, to.state->nhpres_xi, to.state->nhpres_vxi },
                                        to.state->fep_state, virial, pressure, to.ekind, dipole, to.constr);
        if (log && log_) gmx::EnergyOutput::printHeader(log_, r.step, time);
        if (edr || log) to.energies.printStepToEnergyFile(mdoutf_get_fp_ene(to.files), edr, false, false, log ? log_ : nullptr, r.step, time, to.fcd, nullptr);
        if (due(o.nstlog) && log_) std::fflush(log_);
    }

    void pulling(int64_t step, const Output& to) const // stock's own functions write pullx and pullf and take their averages
    {
        const auto due = [step](int period, bool mean) { return period > 0 && (mean || step % period == 0); };
        pull_t&    p   = *to.pull;
        if (!due(p.params.nstxout, p.bXOutAverage) && !due(p.params.nstfout, p.bFOutAverage)) return;
        const auto rows = std::find_if(rows_.begin(), rows_.end(), [step](const PullRows& r) { return r.values > 0 && step >= r.first && step < r.first + int64_t(r.data.size()) / r.values; });
        if (rows == rows_.end()) throw std::logic_error("no row of pulling for step " + std::to_string(step));
        const auto vector = [](const std::array<double, 3>& a) { return gmx::DVec(a[0], a[1], a[2]); };
        for (std::size_t k = 0; k < p.coord.size(); ++k)
        {
            const PullValue    v = engine_->pullValue(*rows, step, int(k));
            pull_coord_work_t& c = p.coord[k];
            c.spatialData.value = v.value, c.value_ref = v.reference, c.scalarForce = v.force;
            c.spatialData.dr01 = vector(v.d01), c.spatialData.dr23 = vector(v.d23), c.spatialData.dr45 = vector(v.d45);
            if (c.dynamicGroup0) c.dynamicGroup0->x = vector(v.cylinder);
        }
        for (std::size_t g = 0; g < p.group.size(); ++g) p.group[g].x = vector(engine_->pullCentre(*rows, step, int(g)));
        pull_print_output(&p, step, to.ir->init_t + double(step) * to.ir->delta_t);
    }

    FILE*                   log_;
    LoopChoice              choice_ = LoopChoice::Auto;
    bool                    wanted_ = false;
    std::string             code_, reason_; // why the universal loop has the run although nobody asked for it
    std::string             native_;
    std::string             low_, lists_; // the box is too low for V78's bricks, and the user's GMX5X_NB
    std::unique_ptr<Engine> engine_;
    double                  boxVelocity_[3] = {}; // of the start, as the file has it
    int64_t                 done_ = 0; // energies and pulling of all steps in front of this one are in the files
    std::vector<Record>     records_;
    std::vector<PullRows>   rows_;
};

} // namespace v79

#ifdef GMX5X_EWALD
// Stands for the last check in V78's preflight, where its plan is complete
template<class Plan, class Host, class Stamp>
void checkPlanAndLook(v79::MdrunLoop& loop, const Plan& plan, const Host& h, const Stamp& ewald, const char* tpr, bool coupled, bool goesOn)
{
    checkBondedPlan(h);
    loop.look(plan, h, ewald, tpr, coupled, goesOn);
}
#endif
} // namespace gmx5x

#endif // GMX5X_ORION_V79_MDRUN_HPP
