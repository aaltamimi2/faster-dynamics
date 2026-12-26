// Which way does the planner take, and what does it think that costs? renew=N: with lists that live N steps. Nothing is launched but the counting of the planner itself.
//   t_plan CASES [name part]   or   t_plan - "name key=value ..."     keys: see bench79.cuh and forces79.cuh; arch sms shared: the card (89, 66, 101376)
//   GMX5X_CHARGES=bricks shows what the lists would cost where the planner takes all pairs of charges.
#include "forces79.cuh"
#include "tpr79.cuh"

#include <cstdlib>
#include <fstream>

int main(int argc, char** argv)
{
    std::vector<std::string> cases;
    if (argc > 2 && std::string(argv[1]) == "-") cases.assign(argv + 2, argv + argc);
    else if (argc > 1)
    {
        std::ifstream in(argv[1]);
        for (std::string l; std::getline(in, l);)
            if (!l.empty() && l[0] != '#' && (argc < 3 || l.substr(0, l.find(' ')).find(argv[2]) != std::string::npos)) cases.push_back(l);
    }
    for (const auto& line : cases)
        try
        {
            const Options o(line);
            const auto    file = o.text("tpr", "") != "" ? std::make_unique<System>(systemOfTpr(o)) : nullptr;
            const auto    mix  = file ? std::make_unique<Mix>(*file) : std::make_unique<Mix>(o);
            System        s    = file ? *file : systemOf(*mix, o);
            onlyPeriod(s, o);
            Card          card;
            card.arch = o.whole("arch", 89), card.sms = o.whole("sms", 66), card.sharedBytes = o.whole("shared", 101376), card.memory = std::size_t(1) << 34;
            lists::Planner::origins() = o.whole("trials", 2);
            Frame frame;
            frame.box = s.box, frame.x = &s.x;
            const PairPlan p  = planPairs(s, frame, chargePlanOf(s, o), card, Room{});
            const int      nQ = int(std::count_if(s.charge.begin(), s.charge.end(), [](float q) { return q != 0; }));
            std::printf("%-12s %8d beads %6d charges on %3d SMs: beads %s", line.substr(0, line.find(' ')).c_str(), s.size(), nQ, card.sms,
                        p.direct ? "all pairs" : (std::to_string(p.beads.nBricks) + " bricks, r " + std::to_string(p.radius) + ", every " + std::to_string(p.renew) + " of " + std::to_string(p.search)).c_str());
            if (nQ)
                std::printf("; charges %s; all pairs would be %.0f cycles", p.directCharges ? "all pairs" : (std::to_string(p.charges.nBricks) + " bricks, r " + std::to_string(p.chargeRadius) + ", every " + std::to_string(p.renewCharges)).c_str(),
                            directCycles(nQ, card.sms, card.arch));
            long excluded = 0;
            for (int i = 0; nQ && i < s.size(); ++i)
                for (int e = s.exclStart[size_t(i)]; e < s.exclStart[size_t(i) + 1]; ++e) excluded += s.exclBead[size_t(e)] > i && s.charge[size_t(i)] != 0 && s.charge[size_t(s.exclBead[size_t(e)])] != 0;
            if (nQ) std::printf("; %ld excluded pairs of charges", excluded);
            std::printf("\n"), std::fflush(stdout);
        }
        catch (const std::exception& e)
        {
            std::printf("%s: %s\n", line.c_str(), e.what());
        }
    return 0;
}
