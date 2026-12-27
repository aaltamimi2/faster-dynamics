// CG-V79: what the planner would want today for the bricks of an old plan (ORION), for the line GMX5X_NEW_PLAN. If a list was full because beads or charges have crowded together, that is
// more than the old plan has, whatever cutoff and radius the new one takes (VERA).
#ifndef GMX5X_ORION_V79_ASKS_CUH
#define GMX5X_ORION_V79_ASKS_CUH

#include "atlas_v79_pairs.cuh"

namespace gmx5x
{
namespace v79
{

// The limits that the planner would set for these bricks at these positions without extra room, by the names in Pairs::limits(). As for a new plan the real kernels make the lists from 13
// origins of the box, or from 39 if those say no, and the rules are those of Planner::hasRoom() and rowsFor(). So for the frame that a plan was made for no number is above that of the plan.
// Builds lists of its own: not between the builder of lists that are in use and their next renewal, because the kernel may then have less shared memory than those need.
inline std::vector<Limit> asksOf(const lists::Points& h, double radius, const lists::Layout& y, bool charges)
{
    using lists::Planner;
    lists::Builder           b(h, radius, y, charges, true); // a trial: without the rows themselves, up to 4 MB for a brick
    Planner::Needs           needs;
    std::vector<lists::Need> need;
    const auto               trials = [&](int from, int upTo) {
        for (int k = from; k < upTo; ++k)
        {
            b.fits(h, Planner::kLeafRoom, k, Planner::kSpread, Planner::kFrameRoom, &need);
            needs.add(need, b.fullest, h.heights(), b.radius());
        }
    };
    const auto enough = [](const std::vector<int>& most, double slope) { // the least limit that is hardly ever passed in a long run
        int low = 0, high = 1 << 24;
        while (low < high)
        {
            const int m = (low + high) / 2;
            if (Planner::fullLists(most, m, slope, Planner::kLists) <= Planner::kMost) high = m;
            else low = m + 1;
        }
        return low;
    };
    // own: by the spread of this box alone, with 39 trials. A brick is also full if it has no room for the raw records or the tiles of its halo: here both count as slots
    const auto limits = [&](bool own) -> std::array<int, 4> {
        const double slots = std::max({ 1.0 * enough(needs.slots, own ? 0.0 : 57.3), 1.0 * enough(needs.raw, own ? 0.0 : 26.0) * y.slotStride / y.rawStride, 1.0 * enough(needs.tiles, own ? 0.0 : 7.4) * y.slotStride / lists::kHaloTiles });
        return { (enough(needs.columns, 16 * 0.7) + 31) / 32, static_cast<int>(std::ceil(slots)), std::max(1, (enough(needs.rows, 0.7) + 7) / 8) * 8, Planner::countsGroups(needs, 1.0) ? enough(needs.groups, own ? 0.0 : 1.0) : 0 };
    };
    const int few = std::max(1, Planner::origins());
    trials(0, few);
    std::array<int, 4> all = limits(false);
    if (few == Planner::kOrigins && (all[0] > lists::kLeaf || all[1] > y.slotStride || all[2] > y.groupRows || all[3] > 64))
    {
        trials(few, Planner::kMostOrigins);
        const std::array<int, 4> more = limits(true);
        for (std::size_t i = 0; i < all.size(); ++i) all[i] = std::min(all[i], more[i]);
    }
    if (charges) return { { "slots of a charge brick", 0, all[1] }, { "rows of a charge group", 0, all[2] } };
    return { { "beads of a leaf", 0, all[0] }, { "slots of a brick", 0, all[1] }, { "rows of a group", 0, all[2] }, { "groups of a brick", 0, all[3] } };
}
// For the lists of the beads or of the charges of an old plan at the positions of now; empty if it has no such lists
inline std::vector<Limit> asksOf(const System& s, const Frame& f, const PairPlan& p, bool charges)
{
    if (p.direct || (charges && p.charges.nBricks == 0)) return {};
    lists::Points h = pointsOf(s, f);
    h.waterType     = p.waterType;
    if (!charges) return asksOf(h, double(p.radius), p.beads, false);
    const ChargedBeads q(s); // as in planPairs()
    lists::Points      e;
    e.at.reserve(q.bead.size());
    for (const int i : q.bead) e.at.push_back(h.at[std::size_t(i)]), e.at.back().w = 0u;
    for (std::size_t d = 0; d < 3; ++d) e.box[d] = h.box[d];
    e.tilt = h.tilt, e.waterType = -1, e.exclStart = &q.exclStart, e.exclAtoms = &q.exclCharge;
    findGaps(e);
    return asksOf(e, double(p.chargeRadius), p.charges, true);
}

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_ASKS_CUH
