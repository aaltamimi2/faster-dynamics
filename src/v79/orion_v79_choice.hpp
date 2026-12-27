// CG-V79: which inputs GMX5X_LOOP=auto doesn't leave to the loop of V78, although V78 takes them (ORION). Neither CUDA nor GROMACS in here.
//
// V78 has two lists that can run full in the middle of a run. It then stops, cleanly but for good (docs/validation/V78-UNIFIED.md):
//   flag 0x400000   a brick is wider than its frame: happens in small boxes, about once in 10,000 to 100,000 lists at 5.5 nm, and soon where a part of the box is
//                   nearly empty, because a brick at the end of a strip reaches across it: a slab with half of the box empty stopped after 1,049 and 1,599 steps
//   flag 0x80000    more than 4,095 charges with their images around a quarter of a brick: many charged molecules that gather in one aggregate
// The second flag has also stopped runs with far fewer charges, and nobody knows why yet (2026-12-25): 3 of 11 runs of V77, whose lists of charges V78 has as well, in
// boxes where constraints join an excluded pair of charges, against none of 414 others. Such boxes don't stay with V78 either.
// The first frame shows only the empty part, so the choice follows from the run input, and is the same at every start of a run. A run that began on the universal loop stays
// there in any case: its checkpoints say so (loopOfCheckpoint() in orion_v79_hooks.hpp).
#ifndef GMX5X_ORION_V79_CHOICE_HPP
#define GMX5X_ORION_V79_CHOICE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

namespace gmx5x
{
namespace v79
{

// Below three degrees of freedom v-rescale adds up single random numbers, so there has to be a whole number of them. GROMACS stops there. V78 takes the nearest one without a word, and
// such a group, one bead alone for instance, gets the wrong temperature (LYRA, 2026-12-26). The same limit as in checkCoupling(), which refuses the input for the universal loop (SOLIS)
inline bool fewAndNotWhole(double degrees)
{
    const float others = float(degrees) - 1.0f;
    return degrees > 0.0 && others < 2.0f + 0.0001f && std::fabs(others - std::rint(others)) > 0.0001f;
}

// An all-atom input: light particles, hydrogens among them, and most of them with a charge. 28 such inputs have 75 to 100 % charged particles of 4.5 to 6.5 u on average, 68 coarse-grained
// ones 0 to 21 % (one melt of ions: 96 %) of 37 to 72 u. mass: of all particles together
inline bool looksAllAtom(double particles, double charged, double mass) { return particles > 0.0 && 2.0 * charged >= particles && mass < 20.0 * particles; }

struct ClassicPlan // what V78 would do with the run
{
    std::array<double, 3> box{};      // now, nm
    std::array<double, 3> inputBox{}; // of the run input; a run that goes on can have another one by now
    bool                  coupled      = false; // to a pressure
    bool                  bricks       = true;  // it uses them; not with GMX5X_NB=i16, on sm_75, or with long inner lists
    double                inner        = 0.0;   // radius of its inner lists, nm
    int                   sms          = 0;     // of the card
    int                   charges      = 0;
    int                   chargedBeads = 0;   // of all molecules that carry a charge
    int                   heldPairs    = 0;   // excluded pairs of charges that constraints join
    double                cutoff       = 0.0; // of its lists of charges, nm; 0: it has none
    int                   gap          = 0;   // longest nearly empty part of the box along an axis, in 1/256 of it, now or in the run input: Engine::emptyParts()
};

// Shortest box height for V78's bricks: at most 4 failures in 1e9 lists, counted by ATLAS on 871 frames for six cards with 48 to 132 SMs. Fewer SMs mean fewer
// and wider bricks; that nobody has counted.
inline double floorOfBricks(int sms, double inner)
{
    return (sms >= 76 ? 8.0 : sms >= 48 ? 10.0 : 13.0) + 2.7 * std::max(0.0, inner - 1.29);
}
constexpr double kShrink   = 0.02;  // a box under pressure coupling may get that much shorter before the floor counts
// Up to so many beads V78's lists without bricks (GMX5X_NB=i16) are faster than the universal loop. Measured on the 48 SMs of an RTX 4000 SFF Ada (2026-12-26): with a reaction field
// they win at 2,969 beads (10 %) and lose at 5,356 (12 %). With PME and SOLIS's faster direct sum they win at 9,839 (6 %) and lose at 17,798 (15 %). Taken as proportional to the SMs,
// because the beads per SM decide.
inline int fewBeads(bool mesh, int sms) { return (mesh ? 250 : 83) * sms; }
constexpr int    kMostGap = 95;  // of 256: ATLAS's limit for V78's bricks

// Beads that something joins, directly or through others
class Groups
{
public:
    explicit Groups(std::size_t beads) : up_(beads) { std::iota(up_.begin(), up_.end(), 0); }
    void join(int i, int j) { up_[std::size_t(of(i))] = of(j); }
    int  of(int i) // the bead that stands for the group of i
    {
        while (up_[std::size_t(i)] != i) i = up_[std::size_t(i)] = up_[std::size_t(up_[std::size_t(i)])];
        return i;
    }

private:
    std::vector<int> up_;
};

// Beads of all molecules that carry a charge, ions as well. The exclusions connect the beads of a molecule: start[size + 1], partners behind it.
inline int chargedBeads(const std::vector<float>& charge, const std::vector<int>& start, const std::vector<int>& excluded)
{
    Groups            molecule(charge.size());
    std::vector<char> charged(charge.size());
    for (std::size_t i = 0; i + 1 < start.size(); ++i)
        for (int k = start[i]; k < start[i + 1]; ++k) molecule.join(int(i), excluded[std::size_t(k)]);
    for (std::size_t i = 0; i < charge.size(); ++i)
        if (charge[i] != 0.0f) charged[std::size_t(molecule.of(int(i)))] = 1;
    int beads = 0;
    for (std::size_t i = 0; i < charge.size(); ++i) beads += charged[std::size_t(molecule.of(int(i)))];
    return beads;
}

// Excluded pairs of charges that constraints join. constraints: two beads for each of them.
inline int heldPairs(const std::vector<float>& charge, const std::vector<int>& start, const std::vector<int>& excluded, const std::vector<int>& constraints)
{
    Groups rigid(charge.size());
    for (std::size_t c = 0; c + 1 < constraints.size(); c += 2) rigid.join(constraints[c], constraints[c + 1]);
    int pairs = 0;
    for (std::size_t i = 0; i + 1 < start.size(); ++i)
        for (int k = start[i]; k < start[i + 1]; ++k)
        {
            const int j = excluded[std::size_t(k)];
            pairs += j > int(i) && charge[i] != 0.0f && charge[std::size_t(j)] != 0.0f && rigid.of(int(i)) == rigid.of(j);
        }
    return pairs;
}

// Empty if the box is high enough for V78's bricks, otherwise "box-height: text"
inline std::string tooLowForBricks(const ClassicPlan& p)
{
    char         text[320];
    const double now = *std::min_element(p.box.begin(), p.box.end()), input = *std::min_element(p.inputBox.begin(), p.inputBox.end()), least = floorOfBricks(p.sms, p.inner);
    if (now >= least && !(p.coupled && input < least * (1.0 + kShrink))) return {};
    std::snprintf(text, sizeof text, "box-height: %.2f nm now and %.2f nm in the run input; the bricks of V78 need %.2f nm on a card with %d SMs%s", now, input, least, p.sms,
                  p.coupled ? ", and 2 % more with pressure coupling" : "");
    return text;
}
// Empty if V78 can keep the run. Otherwise a word and the reason: "word: text".
inline std::string whyNotClassic(const ClassicPlan& p)
{
    char text[320];
    if (p.bricks)
        if (const std::string low = tooLowForBricks(p); !low.empty()) return low;
    if (p.bricks && p.gap > kMostGap)
    {
        std::snprintf(text, sizeof text, "empty-part: %d %% of the box are nearly empty along one axis; the bricks of V78 reach across that and stop", (100 * p.gap + 128) / 256);
        return text;
    }
    // ATLAS's rule for V78.1: the middle of an aggregate has about 12.5 beads of charged molecules per nm^3, at most 13.5. A quarter of a brick is about 1 nm in
    // radius and its list reaches 0.85 nm beyond the cutoff; that of a single charge at most 0.55 nm, and it has less room the more charges there are.
    if (p.cutoff > 0.0 && p.charges > 0)
    {
        const double perVolume = 12.5 * p.charges / std::max(1, p.chargedBeads) * (4.0 / 3.0) * 3.14159265358979;
        const auto   within    = [&](double r) { return std::min(double(p.charges), perVolume * r * r * r); };
        const double brick = within(p.cutoff + 1.85), single = within(p.cutoff + 0.55), places = std::min(4096.0, std::max(1024.0, 16777216.0 / p.charges));
        if (brick > 3700.0 || single > 0.9 * places)
        {
            std::snprintf(text, sizeof text, "charges: if the charged molecules gather, %.0f of %d charges are around a quarter of a brick, where V78 has places for 4095, and %.0f around one charge, places for %.0f",
                          brick, p.charges, single, places);
            return text;
        }
    }
    if (p.cutoff > 0.0 && p.heldPairs > 0)
    {
        std::snprintf(text, sizeof text, "held-charges: constraints join %d excluded pairs of charges; runs of such boxes have stopped in the lists of charges of V77, which V78 has as well, and the reason isn't known yet",
                      p.heldPairs);
        return text;
    }
    return {};
}

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_CHOICE_HPP
