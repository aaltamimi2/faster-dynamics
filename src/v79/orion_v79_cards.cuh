// CG-V79: the variables that PLUMED leaves to the card, for the loop (ORION): Centres of KIRA and Contacts of ORION behind the numbers of the CardBoard.
// All that PLUMED needs from the card in a step comes from one launch, and its forces go back in one (KIRA, SOLIS): a small launch takes some microseconds, whatever it does.
#ifndef GMX5X_ORION_V79_CARDS_CUH
#define GMX5X_ORION_V79_CARDS_CUH

#include "kira_v79_centres.cuh"
#include "orion_v79_bias.cuh"
#include "orion_v79_contacts.cuh"
#include "orion_v79_cv.hpp"

namespace gmx5x
{
namespace v79
{

#ifdef __CUDACC__

struct SumsAndPositions // two pieces of work for blocks of 128 threads as one
{
    kira::CentreSums sums;
    GivePositions    give;
    V79_HD int       blocks() const { return sums.blocks() + give.blocks(); }
    __device__ __forceinline__ void run(int block) const
    {
        const int first = sums.blocks(); // the sums first: with an offset in their block number they need one register too many on sm_70
        if (block < first) sums.run(block);
        else give.run(block - first);
    }
};
class CardSums
{
public:
    // GMX5X_PLUMED_BACK=apart: a test. The slopes of the contacts come after PLUMED, and the forces on centres and contacts in a launch each. =launch: forces on centres never ride in the update.
    // All bits are the same
    CardSums(const System& s, CardBoard& board, cudaStream_t q)
        : board_(board), apart_(asked() == "apart"), centres_(s, board.centres, board.contacts, q), contacts_(s, board.contacts, q, !apart_)
    {
        if (contacts_.together()) numbers_ = arrays_.make<Two>(centres_.numbers());
    }
    std::size_t bytes() const { return centres_.bytes() + contacts_.bytes() + arrays_.bytes(); }
    void        renew() { centres_.renew(), contacts_.renew(); }          // all lists of beads go to the card again
    void        good(int64_t step) { contacts_.good(step); }              // the loop never goes back further than to this step
    void        carriedBy(const std::vector<int>& places) { centres_.carriedBy(asked().empty() ? places : std::vector<int>()); } // a new update, see Update::places()
    void        back(int64_t step) { contacts_.back(step); }              // and now it goes on from this one again

    // Queues all that PLUMED needs, in front of launch 1 of a step. wrap: this step makes a new order; box: it calculates a pressure. give: BiasDevice::give(), for the same launch
    void ask(const State& st, const std::vector<CardNeed>& needs, int64_t step, bool wrap, bool box, const GivePositions& give)
    {
        needs_ = needs;
        std::vector<int>      which;
        std::vector<CardNeed> pairs;
        for (const CardNeed& n : needs)
        {
            if (board_.kindOf(n.number) == 0) which.push_back(board_.indexOf(n.number));
            else pairs.push_back({ board_.indexOf(n.number), n.fresh });
        }
        std::sort(which.begin(), which.end());
        which.erase(std::unique(which.begin(), which.end()), which.end());
        kira::CentreSums sums = centres_.sums(st, which, wrap);
        Parcel::Part     numbers;
        if (sums.asked.n && numbers_)
        {
            const kira::CentreList &a = sums.asked.list[0], &z = sums.asked.list[sums.asked.n - 1];
            numbers  = Parcel::part(numbers_, sums.out, std::size_t(a.out), std::size_t(z.out) + std::size_t(z.chunks) * std::size_t(z.place < 0 ? kira::kFirstSums : kira::kAllSums));
            sums.out = numbers_;
        }
        contacts_.ask(st, pairs, step, wrap, box, SumsAndPositions{ sums, give }, numbers);
    }
    // When the stream has passed ask(), in front of launch 10 of the same step: the values go onto the board
    void settle(const State& st)
    {
        contacts_.settle(st);
        for (const CardNeed& n : needs_)
        {
            std::array<double, 10>& to = board_.values[std::size_t(n.number)];
            if (board_.kindOf(n.number) == 0) to = centres_.value(board_.indexOf(n.number));
            else
            {
                const std::array<double, 7> v = contacts_.value(board_.indexOf(n.number));
                to.fill(0.0), std::copy(v.begin(), v.end(), to.begin());
            }
        }
    }
    std::vector<double> numbers() const { return board_.numbers(needs_); }
    std::string back() const // for the log
    {
        const auto n = contacts_.counts();
        return (apart_ ? "launches of their own (GMX5X_PLUMED_BACK=apart), " : "one launch, ") + std::to_string(n.first) + " forces on contacts with the pairs of the sums, "
               + std::to_string(n.second) + " with the pairs once more, " + std::to_string(rode_) + " times forces on centres in the update";
    }
    // Queues PLUMED's forces on these variables, with launch 7: one launch, unless a contact has no slopes yet. rides: launch 10 can take forces on centres along. Then they come back for it
    GroupForces push(const State& st, const std::vector<CardNeed>& needs, const std::vector<std::array<double, 9>>& on, bool rides)
    {
        std::vector<std::pair<int, std::array<double, 9>>> centres;
        std::vector<std::pair<int, double>>                contacts;
        for (std::size_t k = 0; k < needs.size(); ++k)
        {
            if (std::all_of(on[k].begin(), on[k].end(), [](double f) { return f == 0.0; })) continue;
            const int index = board_.indexOf(needs[k].number);
            if (board_.kindOf(needs[k].number) == 0)
            {
                auto same = std::find_if(centres.begin(), centres.end(), [&](const auto& c) { return c.first == index; });
                if (same == centres.end()) centres.emplace_back(index, on[k]);
                else
                    for (std::size_t i = 0; i < 9; ++i) same->second[i] += on[k][i];
            }
            else contacts.emplace_back(index, on[k][0]);
        }
        std::sort(contacts.begin(), contacts.end());
        GroupForces riding;
        if (rides && !centres.empty() && contacts.empty() && centres_.ride(centres, riding)) return rode_ += riding.shares != nullptr, riding;
        if (apart_)
        {
            if (!centres.empty()) centres_.push(st, centres, {}, nullptr);
            contacts_.push(st, contacts);
            return riding;
        }
        contacts_.slopesFor(st, contacts);
        if (!centres.empty() || !contacts.empty()) centres_.push(st, centres, contacts, contacts_.slopes());
        return riding;
    }

private:
    static std::string asked()
    {
        const char* set = std::getenv("GMX5X_PLUMED_BACK");
        return set ? set : "";
    }
    CardBoard&            board_;
    bool                  apart_;
    Centres               centres_;
    Contacts              contacts_;
    kira::Arrays          arrays_;
    Two*                  numbers_ = nullptr; // what the sums of the centres leave on the card for the host, see Parcel
    std::vector<CardNeed> needs_;
    int64_t               rode_ = 0; // steps with forces on centres in the update
};

#endif // __CUDACC__

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_CARDS_CUH
