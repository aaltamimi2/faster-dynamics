// What the planner tries for the beads after a full list, and how long that takes. t_walk "x tpr=FILE room=1.5 trials=2 sms=76 arch=89 shared=101376"  (mixtures: keys of bench79.cuh)
#include <chrono>
#include <cstdio>
inline double seconds() { static const auto t0 = std::chrono::steady_clock::now(); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
#ifndef QUIET
#define ATLAS_PLANNED(...) (std::printf("%7.1f s ", seconds()), std::printf(__VA_ARGS__), std::fflush(stdout))
#endif
#include "forces79.cuh"
#include "tpr79.cuh"
int main(int argc, char** argv)
{
    int bad = 0;
    for (int a = 1; a < argc; ++a)
        try
        {
            const Options o(argv[a]);
            System        s = o.text("tpr", "") != "" ? systemOfTpr(o) : systemOf(Mix(o), o);
            Card          card;
            card.arch = o.whole("arch", 89), card.sms = o.whole("sms", 76), card.sharedBytes = o.whole("shared", 101376), card.memory = std::size_t(1) << 34;
            lists::Planner::origins() = o.whole("trials", 2);
            Room room;
            room.lists = float(o.num("room", 1.5)), room.charges = float(o.num("roomq", 1));
            Frame frame;
            frame.box = s.box, frame.x = &s.x;
            const auto     all = periodsFor(s);
            if (o.whole("periods", 0)) for (const PairPeriods& q : all) std::printf("  period: renew %d, search %d, radius %.4f, cost %.4f\n", q.renew, q.search, q.radius, q.cost);
            if (o.whole("only", 0) > 0) s.buffers.lj = [far = s.buffers.lj, one = o.whole("only", 0)](int k) { return k == one ? far(k) : 5.0f; };
            const double   t   = seconds();
            const PairPlan p   = planPairs(s, frame, chargePlanOf(s, o), card, room);
            std::printf("%s\n  %d beads, %zu periods, room %.2f: %s in %.1f s; all pairs of the beads: %.0f cycles\n", argv[a], s.size(), all.size(), double(room.lists),
                        p.direct ? "all pairs" : (std::to_string(p.beads.nBricks) + " bricks, r " + std::to_string(p.radius) + ", every " + std::to_string(p.renew) + ", weight " + std::to_string(p.beads.other) + ", rows "
                                                  + std::to_string(p.beads.groupRows) + "; charges " + (p.directCharges ? std::string("all pairs") : std::to_string(p.charges.nBricks) + " bricks, every " + std::to_string(p.renewCharges))).c_str(),
                        seconds() - t, directCycles(s.size(), card.sms, card.arch));
        }
        catch (const std::exception& e)
        {
            std::printf("%s: %s after %.1f s\n", argv[a], e.what(), seconds()), ++bad;
        }
    return bad;
}
