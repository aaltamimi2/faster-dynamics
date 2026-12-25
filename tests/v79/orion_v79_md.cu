// CG-V79: runs a .tpr on the universal loop without GROMACS, for tests (ORION). Which parts are real and which are plain stand-ins: see orion_v79_mixture.cuh.
// CPU: tests/cuda_on_cpu/build.sh. Card: nvcc -std=c++17 -O3 -arch=sm_89 -Isrc/v79 tests/v79/orion_v79_md.cu -lcufft
const char* const kUsage =
    "usage: orion_v79_md -s FILE.tpr [-deffnm NAME] [-nsteps N]\n"
    "  writes NAME.trr and NAME.edr at the steps of the .tpr, also of the last step; exit code 4: the run had to stop, NAME_stop.trr has the last good state\n"
    "  -check            only reads and checks the input; exit code 3: refused\n"
    "  -t FILE.trr       starts from the last state in there, with its step number: NAME_stop.trr of a run that had to stop leads to the same stop\n"
    "  -frames N         positions, velocities and forces every N steps\n"
    "tests:\n"
    "  -nograph          every launch by itself\n"
    "  -restart STEP     checkpoint in front of STEP; a second run starts from it, and both have to end with the same bits\n"
    "  -fail STEP BIT    a list is full (or whatever bit BIT means) at this step until the plan has more room; the results may change by rounding only\n"
    "  -fault STEP BIT TIMES EVERY LATE    short faults of the card: at STEP some beads get wrong numbers, once, and LATE steps later BIT comes up; the next one EVERY steps later\n"
    "                      EVERY 0: the same step TIMES times. BIT 5: two slots say that they hold the same bead, and the loop has to find that by itself\n"
    "                    several bits, like 0+8: at every attempt\n"
    "  -search N         new order every N steps; -renew N: new lists\n"
    "  -plumed FILE      only if built with -DWITH_PLUMED, see orion_v79_plumed.cpp; PLUMED writes NAME.plumed.log\n";

#include "orion_v79_files.hpp"
#include <sstream>
#include "orion_v79_mixture.cuh"
#include "orion_v79_tpr.hpp"

using namespace gmx5x::v79;
using Parts = Mixture;
#ifdef WITH_PLUMED
PlumedCommand loadPlumed(const char* input, const char* logFile, int beads, float timeStep, float kT, bool restart); // orion_v79_plumed.cpp
#endif

namespace
{

System import(const raw::Input& in)
{
    System s = Importer(in)(Finishers{ Parts::sortTypes, Parts::tailCorrection, Parts::pull, Parts::markBeads });
    checkCoupling(s.coupling);
    return s;
}

// What mdrun does before its first step, without constraints and sites: frozen beads don't move, the centre of mass rests, kinetic energies
HostState start(const System& s, bool continuation)
{
    HostState         h;
    const std::size_t n = std::size_t(s.size());
    h.step              = s.periods.initStep;
    h.x.resize(n), h.v.resize(n);
    std::vector<std::array<float, 3>> v = s.v;
    if (!continuation)
    {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t d = 0; d < 3; ++d)
                if (s.word[i] & (bead::kFrozenX << d)) v[i][d] = 0.0f;
        double p[kMaxComGroups][4] = {};
        for (std::size_t i = 0; i < n; ++i)
            if (const int g = bead::comGroup(s.word[i]); g < s.coupling.nCom)
            {
                for (std::size_t d = 0; d < 3; ++d) p[g][d] += double(s.mass[i]) * double(v[i][d]);
                p[g][3] += double(s.mass[i]);
            }
        for (std::size_t i = 0; i < n; ++i)
            if (const int g = bead::comGroup(s.word[i]); g < s.coupling.nCom && p[g][3] > 0.0)
                for (std::size_t d = 0; d < 3; ++d)
                    if (!(s.word[i] & (bead::kFrozenX << d))) v[i][d] -= float(p[g][d] / p[g][3]);
    }
    CouplingCheckpoint c;
    for (std::size_t i = 0; i < n; ++i)
    {
        const double m = 0.5 * double(s.mass[i]), a = double(v[i][0]), b = double(v[i][1]), e = double(v[i][2]), k[6] = { a * a, b * b, e * e, a * b, a * e, b * e };
        for (int d = 0; d < 6; ++d) c.half[bead::tcGroup(s.word[i])][d] += m * k[d];
        h.x[i] = make_float4(s.x[i][0], s.x[i][1], s.x[i][2], wordAsFloat(s.word[i]));
        h.v[i] = make_float4(v[i][0], v[i][1], v[i][2], s.mass[i] > 0.0f ? 1.0f / s.mass[i] : 0.0f);
    }
    h.coupling    = startCoupling(s.box, c);
    h.pullCentres = Parts::firstPullCentres(s);
    return h;
}

struct Outputs
{
    TrrFile    trr;
    EnergyFile edr;
    Outputs(const std::string& name, const System& s, const raw::Input& in) : trr(name + ".trr"), edr(name + ".edr", energyTerms(s, in.groupNames[raw::gTemperature]), s.periods.dt, in.run.initTime) {}
};

// Runs from the loop's step to the last one. Files get what mdrun writes.
void run(Loop<Parts>& loop, const System& s, Outputs* out, double startTime, int64_t checkpoint, HostState* saved)
{
    const Periods& p    = s.periods;
    const auto     energies = [&]() {
        const int64_t last = loop.schedule().last();
        for (const Record& r : loop.records())
        {
            const bool write = r.step == p.initStep || r.step == last || Schedule::due(r.step, p.energyOut);
            if (out && write) out->edr.write(r);
            double sum = 0.0;
            for (double e : r.energy) sum += e;
            if (out && (r.step == p.initStep || r.step == last || Schedule::due(r.step, p.log)))
                std::printf("step %8lld  potential %16.6f  pressure %12.4f  box %.6f %.6f %.6f\n", static_cast<long long>(r.step), sum, (r.pressure[0] + r.pressure[4] + r.pressure[8]) / 3.0, r.box[0], r.box[1], r.box[2]);
        }
    };
    while (loop.step() <= loop.schedule().last())
    {
        const int64_t now = loop.step();
        int64_t       last = loop.schedule().last(), next = last;
        for (int every : { p.xOut, p.vOut, p.fOut })
            if (every > 0) next = std::min(next, (now + every - 1) / every * every);
        if (checkpoint >= now && checkpoint <= next && saved)
        {
            loop.advance(checkpoint, true);
            *saved = loop.checkpoint();
            saved  = nullptr;
            continue;
        }
        loop.advance(next);
        last = loop.schedule().last(), next = std::min(next, last); // PLUMED can end the run
        const bool x = next == last || Schedule::due(next, p.xOut), v = next == last || Schedule::due(next, p.vOut), f = Schedule::due(next, p.fOut);
        if (x || v || f)
        {
            HostFrame frame = loop.output(v, f);
            if (!x) frame.x.clear();
            if (out) out->trr.write(frame, startTime + double(frame.step) * p.dt);
        }
        energies();
    }
}

} // namespace

int main(int argc, char** argv)
{
    std::string tpr, name = "md", plumed, from;
    int64_t     nsteps = -2, restart = -1;
    int         frames = 0;
    bool        graphs = true, checkOnly = false;
    for (int k = 1; k < argc; ++k)
    {
        const std::string a = argv[k];
        const auto        next = [&]() -> std::string {
            if (k + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++k];
        };
        if (a == "-s") tpr = next();
        else if (a == "-deffnm") name = next();
        else if (a == "-nsteps") nsteps = std::stoll(next());
        else if (a == "-restart") restart = std::stoll(next());
        else if (a == "-nograph") graphs = false;
        else if (a == "-check") checkOnly = true;
        else if (a == "-t") from = next();
        else if (a == "-frames") frames = std::stoi(next());
#ifdef WITH_PLUMED
        else if (a == "-plumed") plumed = next();
#endif
#ifdef REAL_PAIRS
        else if (a == "-search") setenv("GMX5X_SEARCH", next().c_str(), 1);
#else
        else if (a == "-search") plain::tests().search = std::stoi(next());
#endif
        else if (a == "-renew") plain::tests().renew = std::stoi(next());
        else if (a == "-fail")
        {
            plain::Tests& t = plain::tests();
            t.failAt = std::stoll(next()), t.failFlag = 0;
            std::stringstream bits(next());
            int               n = 0;
            for (std::string bit; std::getline(bits, bit, '+'); ++n) t.failFlag |= 1u << std::stoi(bit);
            if (n > 1) t.failRoom = 1e9f;
        }
        else if (a == "-fault")
        {
            plain::Faults& f = plain::tests().faults;
            f.first = std::stoll(next()), f.flag = 1u << std::stoi(next()), f.most = std::stoi(next()), f.every = std::stoi(next()), f.late = std::stoi(next());
        }
        else
        {
            std::fputs(kUsage, stderr);
            return 2;
        }
    }
    if (tpr.empty())
    {
        std::fputs(kUsage, stderr);
        return 2;
    }
    try
    {
        raw::Input in = tpr::read(tpr);
        if (nsteps >= 0) in.run.nsteps = nsteps;
        if (frames > 0) in.run.nstxout = in.run.nstvout = in.run.nstfout = frames;
        if (!from.empty())
        {
            const HostFrame f = lastState(from);
            if (int64_t(f.x.size()) != in.atoms()) throw std::runtime_error(from + " has another number of beads than " + tpr);
            in.run.initStep = f.step, in.run.continuation = true;
            in.x.clear(), in.v.clear();
            for (const auto& x : f.x) in.x.push_back({ x[0], x[1], x[2] });
            for (const auto& v : f.v) in.v.push_back({ v[0], v[1], v[2] });
            for (std::size_t a = 0; a < 3; ++a) // the shape of a tilted box stays the one of the .tpr
            {
                const double scale = f.box.edge[a] / in.box[a][a];
                for (std::size_t b = 0; b < 3; ++b) in.box[b][a] *= scale;
            }
        }
        const System s = import(in);
        for (const std::string& n : s.notes) std::printf("note: %s\n", n.c_str());
        if (checkOnly) return 0;
        const Card card = thisCard();
        std::printf("%d beads, %d types, %zu parameter sets, box %.5f %.5f %.5f, time step %g ps\n", s.size(), s.lj.nTypes, s.types.size(), s.box.edge[0], s.box.edge[1], s.box.edge[2], s.periods.dt);
        Outputs     out(name, s, in);
        HostState   saved;
        const auto  log = [](const std::string& line) { std::printf("%s\n", line.c_str()); };
        Loop<Parts> loop(s, card);
        loop.graphs = graphs, loop.log = log;
#ifdef WITH_PLUMED
        if (!plumed.empty())
        {
            const double t = s.coupling.ensembleT;
            loop.usePlumed(loadPlumed(plumed.c_str(), (name + ".plumed.log").c_str(), s.size(), float(s.periods.dt), t > 0.0 ? float(t) * float(coupling::kBoltz) : 0.0f, false));
        }
#endif
        loop.start(start(s, in.run.continuation), true);
        std::printf("GMX5X_PATH loop=universal %s epoch=%d\n", loop.path().c_str(), loop.schedule().base());
        try
        {
            run(loop, s, &out, in.run.initTime, restart, restart >= 0 ? &saved : nullptr);
        }
        catch (const Stop&)
        {
            const HostFrame f = loop.lastGood();
            if (!f.x.empty()) TrrFile(name + "_stop.trr").write(f, in.run.initTime + double(f.step) * s.periods.dt);
            throw;
        }
        std::printf("%zu graphs, %d new plans, %zu MB on the card, %d constraint warnings, %lld searches\n", loop.graphCount(), loop.newPlans() + loop.newBoxes(), loop.bytes() >> 20,
                    loop.counters().constraintWarnings, static_cast<long long>(loop.searches()));
        if (restart >= 0)
        {
            Loop<Parts> again(s, card);
            again.graphs = graphs, again.log = log;
            HostState h  = saved;
            h.coupling   = startCoupling(Box{ { saved.coupling.box[0], saved.coupling.box[1], saved.coupling.box[2] }, s.box.tilt }, saveCoupling(saved.coupling));
            again.start(h, false);
            run(again, s, nullptr, in.run.initTime, -1, nullptr);
            const HostState a = loop.look(), b = again.look();
            const bool      same = a.step == b.step && std::memcmp(a.x.data(), b.x.data(), a.x.size() * sizeof(float4)) == 0 && std::memcmp(a.v.data(), b.v.data(), a.v.size() * sizeof(float4)) == 0
                              && std::memcmp(a.coupling.box, b.coupling.box, sizeof a.coupling.box) == 0;
            std::printf("restart at step %lld: %s\n", static_cast<long long>(restart), same ? "same bits" : "OTHER BITS");
            if (!same) return 1;
        }
    }
    catch (const Refusal& e)
    {
        std::fprintf(stderr, "refused: %s\n", e.what());
        return 3;
    }
    catch (const Stop& e)
    {
        std::fprintf(stderr, "stopped: %s\n", e.what());
        return 4;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 5;
    }
    return 0;
}
