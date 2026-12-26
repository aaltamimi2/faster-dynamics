// CG-V79: time per step of the whole loop with PLUMED on a real card, for two or more ways in turn (ORION, after kira_steps.cu of KIRA).
//   orion_v79_plumed_turns [-rounds N] [-steps N] -s FILE.tpr FOLDER:WAY...
//   WAY: none (without PLUMED), single (the same, every kernel launched alone as with PLUMED), or settings KEY=VALUE with commas, - for none. In FOLDER lies the script plumed.dat with all it needs; every way needs a folder of its own,
//   because PLUMED writes there.
// Every way has a loop and a PLUMED of its own, all in one process, and a round goes a b b a. So neither the start of a program nor the clock of the card, which changes by up to 20 %
// under load, takes part in the comparison. Blocks have whole thousands of steps, with all that a run does now and then: energies, coupling, lists, hills.
// The CPU emulator can only prove that it works. Build as orion_v79_md.cu with -DWITH_PLUMED and all real parts.
#define main orion_v79_main // for its import(), start() and thisCard()
#include "orion_v79_md.cu"
#undef main

#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <memory>

namespace
{

struct Way
{
    std::string                                      folder, name;
    std::vector<std::pair<std::string, std::string>> settings;
    bool                                             bias = true, graphs = true;
    std::unique_ptr<Loop<Parts>>                     loop;
    std::vector<double>                              us; // per step, one number for each round
};

Way wayOf(const std::string& text)
{
    Way               w;
    const std::size_t c = text.find(':');
    if (c == std::string::npos || c == 0) throw std::runtime_error(text + ": wanted FOLDER:WAY");
    const std::string how = text.substr(c + 1);
    w.folder = text.substr(0, c), w.name = w.folder.substr(w.folder.find_last_of('/') + 1) + " " + how, w.graphs = how != "single", w.bias = w.graphs && how != "none";
    if (!w.bias || how == "-") return w;
    std::stringstream all(how);
    for (std::string one; std::getline(all, one, ',');)
    {
        const std::size_t e = one.find('=');
        if (e == std::string::npos || e == 0) throw std::runtime_error(one + ": wanted KEY=VALUE");
        w.settings.emplace_back(one.substr(0, e), one.substr(e + 1));
    }
    return w;
}
void enter(const Way& w)
{
    if (chdir(w.folder.c_str())) throw std::runtime_error("no folder " + w.folder);
}
double timed(const Way& w, int64_t steps)
{
    enter(w); // PLUMED opens the files of other walkers, and hills, by names without a folder
    Loop<Parts>& loop = *w.loop;
    const auto   a    = std::chrono::steady_clock::now();
    loop.advance(loop.step() + steps);
    const double t = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / double(steps);
    loop.records(), loop.pullRows(); // nobody needs them here, but they would fill the memory
    return t;
}
double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
}

} // namespace

int main(int argc, char** argv)
{
    std::string      tpr;
    std::vector<Way> ways;
    int              rounds = 8;
    int64_t          steps  = 1000;
    try
    {
        for (int k = 1; k < argc; ++k)
        {
            const std::string a = argv[k];
            if (a == "-rounds" && k + 1 < argc) rounds = std::max(1, std::atoi(argv[++k]));
            else if (a == "-steps" && k + 1 < argc) steps = std::max<int64_t>(1, std::atoll(argv[++k]));
            else if (a == "-s" && k + 1 < argc) tpr = argv[++k];
            else ways.push_back(wayOf(a));
        }
        if (tpr.empty() || ways.empty())
        {
            std::fputs("usage: orion_v79_plumed_turns [-rounds N] [-steps N] -s FILE.tpr FOLDER:WAY...      WAY: none, single, - or KEY=VALUE,KEY=VALUE\n", stderr);
            return 2;
        }
        for (const Way& w : ways)
            if (std::count_if(ways.begin(), ways.end(), [&](const Way& o) { return o.folder == w.folder; }) > 1) throw std::runtime_error(w.folder + ": every way needs a folder of its own");
        raw::Input in     = tpr::read(tpr);
        in.run.nsteps     = 1000000000;
        const System  s   = import(in);
        const double  t   = s.coupling.ensembleT;
        char          here[4096];
        if (!getcwd(here, sizeof here)) throw std::runtime_error("no working folder");
        for (Way& w : ways)
            if (w.folder[0] != '/') w.folder = std::string(here) + "/" + w.folder;
        std::printf("%s: %d beads\n", tpr.substr(tpr.find_last_of('/') + 1).c_str(), s.size());
        for (Way& w : ways)
        {
            enter(w);
            for (const auto& e : w.settings) setenv(e.first.c_str(), e.second.c_str(), 1); // read while the loop is made, and by PLUMED with its script
            w.loop.reset(new Loop<Parts>(s, thisCard()));
            w.loop->graphs = w.graphs;
            const std::string name = w.name;
            w.loop->log = [name](const std::string& line) { std::printf("  %s | %s\n", name.c_str(), line.c_str()); };
            if (w.bias) w.loop->usePlumed(loadPlumed("plumed.dat", "turns.plumed.log", s.size(), float(s.periods.dt), t > 0.0 ? float(t) * float(coupling::kBoltz) : 0.0f, false));
            w.loop->start(start(s, in.run.continuation), true);
            std::printf("  %s: %s\n", w.name.c_str(), w.loop->path().c_str());
            timed(w, (w.loop->step() / steps + 1) * steps - w.loop->step() + steps); // to a whole block, and one more: graphs, libraries, PLUMED's comparison in the first step
            for (const auto& e : w.settings) unsetenv(e.first.c_str());
        }
        for (int r = 0; r < rounds; ++r)
        {
            std::vector<double> sum(ways.size(), 0.0);
            for (std::size_t k = 0; k < ways.size(); ++k) sum[k] += timed(ways[k], steps);
            for (std::size_t k = ways.size(); k-- > 0;) sum[k] += timed(ways[k], steps);
            for (std::size_t k = 0; k < ways.size(); ++k) ways[k].us.push_back(0.5 * sum[k]);
        }
        for (const Way& w : ways)
        {
            std::printf("TURNS %-46s %8.2f us per step, %d rounds of 2 x %lld steps", w.name.c_str(), median(w.us), rounds, static_cast<long long>(steps));
            if (&w != &ways[0])
            {
                std::vector<double> d;
                for (std::size_t r = 0; r < w.us.size(); ++r) d.push_back(w.us[r] - ways[0].us[r]);
                std::printf(", against the first %+.2f us (%+.2f to %+.2f)", median(d), *std::min_element(d.begin(), d.end()), *std::max_element(d.begin(), d.end()));
            }
            std::printf(", %d new plans%s%s\n", w.loop->newPlans(), w.loop->plumedBack().empty() ? "" : ", forces back in ", w.loop->plumedBack().c_str());
        }
    }
    catch (const std::exception& e) // refused, stopped or no room
    {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
