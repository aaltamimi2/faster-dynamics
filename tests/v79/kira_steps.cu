// CG-V79: time per step of the whole loop on a real card, for two or more settings in turn (KIRA).
//   kira_steps [-rounds N] [-steps N] NAME=VALUE,VALUE[,...] FILE.tpr...          for example GMX5X_SITES=ride,apart
// A setting may have several switches, as in GMX5X_UNITS=on+GMX5X_BLOCK_LANES=32,apart+GMX5X_BLOCK_LANES=512. The value auto leaves a switch out.
// Each setting has a loop of its own, all in one process. A round goes a b b a, so neither the start of a program nor a card that becomes warmer or slower changes the comparison.
// The blocks have whole thousands of steps (about half a second) and with them all that a run does now and then: energies, coupling, new lists, new orders. No frames are written.
// Build as orion_v79_md.cu with all real parts: nvcc -std=c++17 -O3 -arch=sm_89 -Isrc/v79 -DREAL_PAIRS -DREAL_MESH -DREAL_TERMS -DREAL_UPDATE
#define main orion_v79_main // for its import(), start() and thisCard()
#include "orion_v79_md.cu"
#undef main

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <utility>

namespace
{

std::vector<std::pair<std::string, std::string>> switches(const std::string& name, const std::string& value)
{
    std::vector<std::pair<std::string, std::string>> all;
    const std::string                                text = name + "=" + value;
    for (std::size_t from = 0; from != std::string::npos;)
    {
        const std::size_t to = text.find('+', from), e = text.find('=', from);
        if (e >= to) throw std::runtime_error("a switch without a value in " + text);
        all.push_back({ text.substr(from, e - from), text.substr(e + 1, to == std::string::npos ? to : to - e - 1) });
        from = to == std::string::npos ? to : to + 1;
    }
    return all;
}

struct Variant
{
    std::string                  value;
    System                       system;
    std::unique_ptr<Loop<Parts>> loop;
    std::vector<double>          us; // per step, one number for each round
};

double timed(Loop<Parts>& loop, int64_t steps)
{
    const auto   a = std::chrono::steady_clock::now();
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

void measure(const std::string& file, const std::string& name, const std::vector<std::string>& values, int rounds, int64_t steps)
{
    raw::Input in = tpr::read(file);
    in.run.nsteps = 1000000000;
    std::vector<Variant> all(values.size());
    for (std::size_t k = 0; k < all.size(); ++k)
    {
        Variant& v = all[k];
        v.value    = values[k];
        for (const std::string& other : values)
            for (const auto& s : switches(name, other)) unsetenv(s.first.c_str());
        for (const auto& s : switches(name, v.value)) // read by the planners, while the input is taken in and the loop is made
            if (s.second != "auto") setenv(s.first.c_str(), s.second.c_str(), 1);
        v.system = import(in);
        v.loop.reset(new Loop<Parts>(v.system, thisCard()));
        v.loop->start(start(v.system, in.run.continuation), true);
        if (k == 0) std::printf("%s: %d beads\n", file.substr(file.find_last_of('/') + 1).c_str(), v.system.size());
        std::printf("  %s=%s: %s\n", name.c_str(), v.value.c_str(), v.loop->path().c_str());
        const int64_t unit = steps > 0 ? steps : 1000;
        v.loop->advance((v.loop->step() / unit + 1) * unit); // to a whole thousand, then one block for the graphs
        timed(*v.loop, unit);
    }
    if (steps <= 0) steps = 1000 * std::min<int64_t>(50, std::max<int64_t>(1, std::llround(500.0 / timed(*all[0].loop, 1000))));
    for (Variant& v : all) v.loop->advance((v.loop->step() / steps + 1) * steps), v.loop->records(), v.loop->pullRows();
    for (int r = 0; r < rounds; ++r)
    {
        std::vector<double> sum(all.size(), 0.0);
        for (std::size_t k = 0; k < all.size(); ++k) sum[k] += timed(*all[k].loop, steps);
        for (std::size_t k = all.size(); k-- > 0;) sum[k] += timed(*all[k].loop, steps);
        for (std::size_t k = 0; k < all.size(); ++k) all[k].us.push_back(0.5 * sum[k]);
    }
    for (Variant& v : all)
    {
        std::printf("  %s=%-10s %9.2f us per step, %d rounds of 2 x %lld steps", name.c_str(), v.value.c_str(), median(v.us), rounds, static_cast<long long>(steps));
        if (&v != &all[0])
        {
            std::vector<double> d;
            for (int r = 0; r < rounds; ++r) d.push_back(v.us[std::size_t(r)] - all[0].us[std::size_t(r)]);
            std::printf(", against the first %+.2f us (%+.2f to %+.2f)", median(d), *std::min_element(d.begin(), d.end()), *std::max_element(d.begin(), d.end()));
        }
        std::printf(", %d new plans\n", v.loop->newPlans());
    }
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv)
{
    std::string              name;
    std::vector<std::string> values, files;
    int                      rounds = 6;
    int64_t                  steps  = 0;
    for (int k = 1; k < argc; ++k)
    {
        const std::string a = argv[k];
        if (a == "-rounds" && k + 1 < argc) rounds = std::max(1, std::atoi(argv[++k]));
        else if (a == "-steps" && k + 1 < argc) steps = std::atoll(argv[++k]);
        else if (const std::size_t e = a.find('='); name.empty() && e != std::string::npos)
        {
            name = a.substr(0, e);
            for (std::size_t from = e + 1; from != std::string::npos;)
            {
                const std::size_t to = a.find(',', from);
                values.push_back(a.substr(from, to == std::string::npos ? to : to - from));
                from = to == std::string::npos ? to : to + 1;
            }
        }
        else files.push_back(a);
    }
    if (values.empty() || files.empty())
    {
        std::fputs("usage: kira_steps [-rounds N] [-steps N] NAME=VALUE,VALUE[,...] FILE.tpr...\n", stderr);
        return 2;
    }
    bool good = true;
    for (const std::string& f : files)
    {
        try
        {
            measure(f, name, values, rounds, steps);
        }
        catch (const std::exception& e) // refused, stopped or no room
        {
            std::printf("%s: FAIL %s\n", f.c_str(), e.what()), good = false;
        }
    }
    std::puts(good ? "done" : "PROBLEMS");
    return !good;
}
