// The turns of several runs on one card (orion_v79_turns.hpp), with processes instead of runs and no card at all (ORION): is only one at work, are the turns fair, and does the rest go on if one
// of them is killed or hangs in its turn? About 10 s.
//
//   g++ -std=c++17 -O2 -Wall -Wextra -I src/v79 tests/v79/orion_v79_turns_check.cpp -o turns_check && ./turns_check
#include "orion_v79_turns.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>
#include <string>
#include <vector>

#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>

using gmx5x::v79::Turns;
using namespace std::chrono_literals;
using Clock = Turns::Clock;

namespace
{
constexpr int kMost = 8;
struct Shared
{
    std::atomic<int>     at{ -1 }, both{ 0 };              // who works now; how often two did
    std::atomic<int64_t> steps[kMost], without[kMost], got[kMost], last[kMost]; // without: steps without a turn. last: time of the last step, ns
    std::atomic<bool>    end{ false };
};
Shared* shared = nullptr;
int     failed = 0;

double  seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }
int64_t now() { return Clock::now().time_since_epoch().count(); }
void    moment(Clock::duration d)
{
    const auto     ns = std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
    const timespec t{ time_t(ns / 1000000000), long(ns % 1000000000) };
    nanosleep(&t, nullptr);
}
void say(bool good, const std::string& what, const std::string& found)
{
    std::printf("%s %-84s %s\n", good ? "ok  " : "FAIL", what.c_str(), found.c_str());
    failed += !good;
}
// One run: steps of 0.1 ms. A break of 1 ms (`output`) after so many steps, as for a frame. planted: it works on after it has given the turn away.
void work(int me, const std::string& name, Clock::duration turn, Clock::duration patience, int output, bool planted)
{
    Turns turns(name, turn, patience);
    for (int64_t n = 1; !shared->end; ++n)
    {
        turns.take();
        const bool alone = turns.mine() || planted;
        if (alone && shared->at.exchange(me) != -1) ++shared->both;
        moment(100us);
        if (alone) shared->at = -1;
        ++shared->steps[me], shared->without[me] += !turns.mine();
        shared->last[me] = now(), shared->got[me] = turns.got();
        if (turns.over()) turns.pass();
        if (output && n % output == 0)
        {
            if (turns.over(true)) turns.pass();
            turns.leave();
            moment(1ms);
        }
    }
}
std::vector<pid_t> start(int runs, const std::string& name, Clock::duration turn, Clock::duration patience, int output = 0, bool planted = false)
{
    new (shared) Shared;
    for (int i = 0; i < kMost; ++i) shared->steps[i] = shared->without[i] = shared->got[i] = shared->last[i] = 0;
    std::vector<pid_t> all;
    std::fflush(stdout);
    for (int i = 0; i < runs; ++i)
        if (const pid_t p = fork()) all.push_back(p);
        else work(i, name, turn, patience, output, planted), _exit(0);
    return all;
}
void stop(const std::vector<pid_t>& all)
{
    shared->end = true;
    for (const pid_t p : all) kill(p, SIGCONT), waitpid(p, nullptr, 0);
}
int64_t sum(const std::atomic<int64_t>* a)
{
    int64_t s = 0;
    for (int i = 0; i < kMost; ++i) s += a[i];
    return s;
}
std::string list(const std::atomic<int64_t>* a, int n)
{
    std::string s;
    for (int i = 0; i < n; ++i) s += (i ? " " : "") + std::to_string(a[i].load());
    return s;
}
int holder() // the run that made the last step
{
    int who = 0;
    for (int i = 1; i < kMost; ++i)
        if (shared->last[i] > shared->last[who]) who = i;
    return who;
}
} // namespace

int main()
{
    shared = static_cast<Shared*>(mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    if (shared == MAP_FAILED) return 2;
    const std::string name = "check-" + std::to_string(getpid());

    for (const int output : { 0, 40 })
    {
        const auto all = start(4, name + "a", 10ms, 1s, output);
        moment(2s);
        stop(all);
        int64_t least = INT64_MAX, most = 0;
        for (int i = 0; i < 4; ++i) least = std::min<int64_t>(least, shared->steps[i]), most = std::max<int64_t>(most, shared->steps[i]);
        say(shared->both == 0 && sum(shared->without) == 0, std::string("four runs, only one at a time") + (output ? ", with a break after every 40 steps" : ""),
            std::to_string(sum(shared->steps)) + " steps, " + std::to_string(shared->both) + " times two at once, " + std::to_string(sum(shared->without)) + " steps without a turn");
        say(least > 0.7 * most && least > 0, "all get the same time", "steps " + list(shared->steps, 4) + ", turns " + list(shared->got, 4));
    }
    {
        const auto all = start(1, name + "b", 10ms, 1s);
        moment(300ms);
        stop(all);
        const int64_t alone = shared->steps[0];
        const auto four = start(4, name + "c", 10ms, 1s);
        moment(1200ms);
        stop(four);
        const double part = double(sum(shared->steps)) / (4.0 * alone);
        say(part > 0.9, "four together do as much as one alone", std::to_string(part).substr(0, 5) + " of it");
        say(shared->got[0] > 0, "they really change", std::to_string(sum(shared->got)) + " turns taken over");
    }
    {
        const auto all = start(3, name + "d", 10ms, 1s);
        double     longest = 0.0;
        for (int k = 0; k < 2; ++k) // two of the three are killed in their turn, one after the other
        {
            moment(200ms);
            const int     who  = holder();
            kill(all[who], SIGSTOP); // it can't give the turn away between these lines
            const int64_t from = now();
            kill(all[who], SIGKILL);
            moment(100ms);
            int64_t next = INT64_MAX;
            for (int i = 0; i < 3; ++i)
                if (i != who && shared->last[i] > from) next = std::min<int64_t>(next, shared->last[i]);
            longest = next == INT64_MAX ? 1e9 : std::max(longest, seconds(Clock::duration(now() - from)) - 0.1);
            shared->at = -1; // it was at work when it was killed
        }
        moment(200ms);
        const int64_t before = sum(shared->steps);
        moment(200ms);
        const int64_t after = sum(shared->steps);
        stop(all);
        say(longest < 0.1 && after - before > 500, "a run is killed in its turn: the others go on", std::to_string(after - before) + " steps in the last 0.2 s");
    }
    {
        const auto all = start(3, name + "e", 10ms, 100ms);
        moment(300ms);
        const int who = holder();
        kill(all[who], SIGSTOP);
        const int64_t none = sum(shared->without), before = sum(shared->steps);
        moment(1500ms);
        const int64_t during = sum(shared->steps) - before, alone = sum(shared->without) - none;
        shared->at = -1, shared->both = 0;
        kill(all[who], SIGCONT);
        moment(2500ms); // the pauses of the others have ended by then
        const int64_t late = sum(shared->without);
        moment(300ms);
        const int64_t rest = sum(shared->without) - late, turns = sum(shared->got);
        stop(all);
        say(during > 5000 && alone > 5000, "a run hangs in its turn: the others go on without turns", std::to_string(during) + " steps in 1.5 s, " + std::to_string(alone) + " of them without a turn");
        say(rest == 0, "it is back: turns as before", std::to_string(rest) + " steps without a turn in the last 0.3 s, " + std::to_string(turns) + " turns taken over");
    }
    {
        Turns a(name + "f", 10ms, 100ms), b(name + "f", 10ms, 100ms);
        a.take();
        const bool first = a.mine();
        for (int i = 0; i < 100; ++i) a.hostTime(1ms);
        const bool given = !a.mine();
        a.take();
        const auto from = Clock::now();
        b.take();
        const bool second = !a.mine() && b.mine() && Clock::now() - from < 5ms;
        for (int i = 0; i < 500; ++i) a.hostTime(20us);
        b.leave(), a.take();
        say(first && given && second && a.mine() && !b.mine(), "a run that spends much time on the CPU takes no turns, until that has changed", "");
    }
    {
        Turns none, longer(std::string(200, 'x'));
        none.take(), longer.take();
        say(!none.mine() && !longer.mine() && !none.over() && !longer.over(true), "no name: no turns", "");
    }
    {
        const auto all = start(3, name + "g", 10ms, 1s, 0, true);
        moment(300ms);
        const int both = shared->both;
        // the planted runs ask for a turn like all others, but work on without one
        stop(all);
        const auto two = start(2, "", 10ms, 1s, 0, true);
        moment(300ms);
        stop(two);
        say(shared->both > 0, "planted mistake: runs that don't wait are seen", std::to_string(shared->both) + " times two at once (with turns " + std::to_string(both) + ")");
    }
    std::printf("%s: %d failed\n", failed ? "FAIL" : "PASS", failed);
    return failed != 0;
}
