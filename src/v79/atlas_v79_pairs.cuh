// CG-V79 (ATLAS): the part of the step loop that belongs to pairs of beads within a cutoff.
//   planPairs()     sizes of all lists and how often they are renewed: plain data, a function of its arguments alone
//   Pairs::order    order of the beads                      at search steps
//   Pairs::rows     new inner lists                         every PairPlan::renew steps
//   Pairs::forces   Lennard-Jones, then charges, then pairs of charges that are excluded
// Pairs come from brick lists (atlas_v79_lists.cuh). If they are full, a flag goes up, and the loop comes back for a plan with more room. Small systems and few
// charges need no lists: one kernel looks at all pairs.
#ifndef GMX5X_ATLAS_V79_PAIRS_CUH
#define GMX5X_ATLAS_V79_PAIRS_CUH

#include "atlas_v79_nb.cuh"
#include "orion_v79_half.cuh"

#include <cstddef>
#include <limits>
#include <memory>
#include <tuple>
#include <utility>

#ifndef ATLAS_PLANNED
#    define ATLAS_PLANNED(...) (void)0 // tests print here what the planner has tried
#endif

namespace gmx5x
{
namespace v79
{

// ================================================================================================================ plan
struct PairPlan
{
    int           renew = 0, search = 0;       // steps between two inner lists and between two orders of the beads
    int           renewCharges = 0;            // the same for the lists of the charges: a multiple of renew that divides search
    int           waterType = -1;              // the type of the solvent, whose rows need no table
    bool          direct = false, directCharges = false; // all pairs without lists. direct: the charges as well
    float         radius = 0, chargeRadius = 0; // of the inner lists, nm
    lists::Layout beads, charges;              // charges.nBricks = 0: no lists of charges. charges.kx is DirectArgs::split then, 0 = 1
    ChargePlan    charge{};

    bool operator==(const PairPlan& o) const
    {
        return renew == o.renew && search == o.search && renewCharges == o.renewCharges && waterType == o.waterType && direct == o.direct && directCharges == o.directCharges
               && radius == o.radius && chargeRadius == o.chargeRadius && beads == o.beads && charges == o.charges && charge == o.charge;
    }
};

// The charged beads by themselves: charge c is bead `bead[c]` of the input order.
struct ChargedBeads
{
    std::vector<int>  bead;
    std::vector<int>  exclStart{ 0 }, exclCharge; // excluded partners among the charges
    std::vector<int2> pairs;                      // the same pairs once, numbers of beads; { i, ~j } if constraints hold the pair

    explicit ChargedBeads(const System& s)
    {
        std::vector<int> number(s.charge.size(), -1);
        for (std::size_t i = 0; i < s.charge.size(); ++i)
            if (s.charge[i] != 0.0f) number[i] = static_cast<int>(bead.size()), bead.push_back(static_cast<int>(i));
        for (const int i : bead)
        {
            for (int e = s.exclStart[static_cast<std::size_t>(i)]; e < s.exclStart[static_cast<std::size_t>(i) + 1]; ++e)
            {
                const int j = s.exclBead[static_cast<std::size_t>(e)], c = number[static_cast<std::size_t>(j)];
                if (c < 0) continue;
                exclCharge.push_back(c);
                if (j > i) pairs.push_back(make_int2(i, j));
            }
            exclStart.push_back(static_cast<int>(exclCharge.size()));
        }
        markHeld(s);
    }

private:
    // Two beads that hang together over constraints are never further apart than the sum of the lengths on the shortest way. Pairs for which that is well within the
    // cutoff are marked, and the kernel takes a larger distance as a damaged table.
    void markHeld(const System& s)
    {
        const std::vector<Term>& rods = s.of(Kind::Constraint);
        if (pairs.empty() || rods.empty()) return;
        const double                        most = 0.9 * static_cast<double>(s.el.rc);
        std::vector<int>                    start(s.exclStart.size(), 0);
        std::vector<std::pair<int, double>> to(2 * rods.size()), reached; // the other bead and the way to it
        for (const Term& t : rods)
            for (int k = 0; k < 2; ++k) ++start[static_cast<std::size_t>(t.a[static_cast<std::size_t>(k)]) + 1];
        for (std::size_t i = 1; i < start.size(); ++i) start[i] += start[i - 1];
        std::vector<int> next(start.begin(), start.end() - 1);
        for (const Term& t : rods)
            for (std::size_t k = 0; k < 2; ++k)
                to[static_cast<std::size_t>(next[static_cast<std::size_t>(t.a[k])]++)] = { t.a[1 - k], static_cast<double>(s.types[static_cast<std::size_t>(t.type)].p[0]) };
        int from = -1;
        for (int2& ij : pairs)
        {
            if (ij.x != from)
            {
                from = ij.x, reached.assign(1, { from, 0.0 });
                for (std::size_t k = 0; k < reached.size(); ++k) // a bead that is reached on a shorter way comes once more
                {
                    const std::pair<int, double> at = reached[k];
                    for (int e = start[static_cast<std::size_t>(at.first)]; e < start[static_cast<std::size_t>(at.first) + 1]; ++e)
                    {
                        const int    j   = to[static_cast<std::size_t>(e)].first;
                        const double way = at.second + to[static_cast<std::size_t>(e)].second;
                        if (way < most && std::none_of(reached.begin(), reached.end(), [&](const std::pair<int, double>& r) { return r.first == j && r.second <= way; })) reached.push_back({ j, way });
                    }
                }
            }
            if (std::any_of(reached.begin(), reached.end(), [&](const std::pair<int, double>& r) { return r.first == ij.y; })) ij.y = ~ij.y;
        }
    }
};

namespace lists
{
// Makes the plans. Every size is tried with the real kernels on the frame that the plan is for.
class Planner
{
public:
    // The lists are tried from 13 origins of the box, or 39 if these do not settle it, with every bead 0.08 nm away from where the sort has seen it (water at 300 K
    // moves 0.06 nm in a picosecond). They tell what the fullest brick needs, see hasRoom(). The leaves need some percent of room as well.
    static constexpr int    kOrigins = 13, kMostOrigins = 39, kLeafRoom = 3;
    static constexpr double kSpread  = 0.08;
    // In small boxes the frame of a brick can be too tight for it, see shapeOf(). So much of its room, in nm, has to be left in every trial; the rest is up to hasRoom().
    static constexpr double kFrameRoom = 0.1;
    // Weights of the beads other than water that are tried, in 1/16 of a water bead. Rows of pure water cost less, so in a box with much of it the others may weigh
    // more. The lists of the first kRated origins tell.
    static constexpr int kWeights[] = { 16, 20, 25, 31, 37 }, kRated = 3;
    static int&          origins()
    {
#ifdef CUDA_ON_CPU // tests without a card: a trial takes seconds there
        static int n = 2;
#else
        static int n = kOrigins;
#endif
        return n;
    }
    static int  rated() { return std::max(1, std::min(kRated, origins())); } // trials that Found::cycles adds up
    static bool undivided() { return Ways::fromEnvironment().undivided; }

    // What the fullest brick of each trial needs, see Need.
    struct Needs
    {
        std::vector<int>                slots, raw, tiles, first, second, halo, columns, rows, groups; // columns: see Builder::fullest
        int                             splits = 0;                                              // most of a brick in all trials
        std::array<std::vector<int>, 3> frames;                                                  // room of the widest brick across the faces, negative, in 0.001 nm
        void                            add(const std::vector<Need>& bricks, int fullest, const std::array<double, 3>& L, double radius)
        {
            for (std::size_t d = 0; d < 3; ++d)
            {
                double wide = 0;
                for (const auto& b : bricks) wide = std::max(wide, static_cast<double>(b.wide[d]));
                frames[d].push_back(static_cast<int>(std::lround(1000 * std::max(-1000.0, radius + (wide - 0.5) * L[d]))));
            }
            columns.push_back(fullest);
            const auto most = [&bricks](auto of) {
                int m = 0;
                for (const auto& b : bricks) m = std::max(m, of(b));
                return m;
            };
            using N = const Need&;
            slots.push_back(most([](N b) { return b.slots; })), raw.push_back(most([](N b) { return b.raw; })), tiles.push_back(most([](N b) { return b.tiles; }));
            first.push_back(most([](N b) { return b.early[0]; })), second.push_back(most([](N b) { return b.early[1]; }));
            halo.push_back(most([](N b) { return b.halo; })), rows.push_back(most([](N b) { return b.rows; })), groups.push_back(most([](N b) { return b.groups; })), splits = std::max(splits, most([](N b) { return b.splits; }));
        }
    };
    // Out of `lists`, those whose fullest brick needs more than `limit`: law of Gumbel with the mean of the trials and the slope of its tail, which follows from
    // their spread. 13 trials give that slope only to 30 %, so it then counts as `least` or more. 39 trials give it to 15 %, which are added (least = 0).
    static double fullLists(const std::vector<int>& most, double limit, double least, double lists)
    {
        const double many = static_cast<double>(most.size());
        double       mean = 0, var = 0;
        for (const int x : most) mean += x / many;
        for (const int x : most) var += (x - mean) * (x - mean) / std::max(1.0, many - 1);
        const double own = std::max(1.0, std::sqrt(6 * var) / 3.141592653589793), slope = least > 0 ? std::max(own, least) : 1.15 * own;
        return lists * std::exp((mean - 0.5772156649 * slope - limit) / slope);
    }
    // The same from the largest of the trials and a given slope. For the widths of the bricks, which can have several typical values: some bricks reach into an empty region,
    // others don't, and the spread of the trials says nothing about the tail then.
    static double fullByMost(const std::vector<int>& most, double limit, double slope, double lists)
    {
        return lists / static_cast<double>(most.size()) * std::exp((*std::max_element(most.begin(), most.end()) - limit) / slope - 0.5772156649);
    }
    // Room for a run of 500 ns, which makes 500,000 lists: at most 0.01 of them may be full. The slopes are the steepest of V78's dense boxes; `own`: those of this
    // box alone. And at most one list in a hundred may need the third pass of the prune, which takes long. A full column loses beads; its tail falls by a factor e
    // in 0.2 to 0.5 beads per brick and counts as 0.7 or more. `room`: by how much everything has to be smaller, because it has been full before; not the second pass,
    // where that costs time and no pairs. `slopes` and `spare`: those of the frames across the faces, nm.
    static constexpr double kLists = 5e5, kMost = 0.01;
    // A brick has 64 groups, one for each of its tiles and more for tiles that are split. Only where tiles are split, or have been, can that be too few.
    static bool countsGroups(const Needs& n, double room) { return n.splits > 0 || room > 1; }
    static bool hasRoom(const Needs& n, const Rows& k, bool own, double room, const std::array<double, 3>& slopes, const std::array<double, 3>& spare, double lists = kLists)
    {
        constexpr double most = kMost;
        for (std::size_t d = 0; d < 3; ++d)
            if (fullLists(n.frames[d], -1000 * spare[d], own ? 0 : 1000 * slopes[d], lists) > 1 // one list may fail: often the only way to have lists in a small box
                && fullByMost(n.frames[d], -1000 * spare[d], 1000 * slopes[d], lists) > 1)
                return false;
        return fullLists(n.slots, k.slotStride / room, own ? 0 : 57.3, lists) <= most && fullLists(n.raw, k.rawStride / room, own ? 0 : 26, lists) <= most
               && fullLists(n.tiles, kHaloTiles / room, own ? 0 : 7.4, lists) <= most && fullLists(n.second, k.slotStride, own ? 0 : 57.3, 1) <= most
               && fullLists(n.columns, 16 * 2 * kLeaf / std::min(room, 1.1), 16 * 0.7, lists) <= most
               && (!countsGroups(n, room) || fullLists(n.groups, 64 / room, own ? 0 : 1, lists) <= most);
    }
    // The least number of bricks that may pass, if the trials with b.g.nBrick of them have had the needs `n`. Slots and tiles grow with the volume of a brick and
    // its halo, raw records with that of a brick and its shell, columns and groups with that of a brick alone. This asks for a quarter of the margin of
    // hasRoom(), so that it does not pass over a size that would do. Leaves with fewer than 16 beads are tiles that aren't full: with more bricks a halo has more of
    // them. If they are what is too many, no larger number of bricks will do (kNever).
    static constexpr int kNever = 1 << 29;
    static int wanted(const Needs& n, const Builder& b, double volume, double room)
    {
        const double margin = 0.25 * std::log(kLists / kMost), pi = 3.141592653589793;
        const auto   mean   = [](const std::vector<int>& v) { return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(std::max<std::size_t>(v.size(), 1)); };
        const auto   size   = [&](double r, int bricks) {
            const double a = std::cbrt(volume / bricks);
            return a * a * a + 6 * a * a * r + 3 * pi * a * r * r + 4 * pi / 3 * r * r * r;
        };
        struct Limit
        {
            double need, room, reach; // reach of the halo, nm
            bool   tiles = false;
        };
        const Limit        tiles{ mean(n.tiles), kHaloTiles / room - 7.4 * margin, b.radius(), true };
        std::vector<Limit> all{ { mean(n.slots), b.k.slotStride / room - 57.3 * margin, b.radius() },
                                { mean(n.raw), b.k.rawStride / room - 26 * margin, 0.5 },
                                tiles,
                                { mean(n.columns), 16 * 2 * kLeaf / std::min(room, 1.1) - 16 * 0.7 * margin, 0.0 } };
        if (countsGroups(n, room)) all.push_back({ mean(n.groups), 64 / room - margin, 0.0 });
        const int  nB   = b.g.nBrick, step = std::max(1, nB / 64);
        const auto full = [&](int bricks) { return std::min(1.0, static_cast<double>(b.g.n) / (16.0 * kBrickLeaf * bricks)); }; // how full the tiles are, at most
        const auto over = [&](const Limit& l, int m) { return l.need * size(l.reach, m) * (l.tiles ? full(nB) / full(m) : 1.0) > l.room * size(l.reach, nB); };
        int        m    = nB;
        while (m < 4 * nB && std::any_of(all.begin(), all.end(), [&](const Limit& l) { return over(l, m); })) m += step;
        return m >= 4 * nB && full(m) < 1 && over(tiles, m) ? kNever : m;
    }

    // Rows of a group for as many lists. The slope of 0.7 is that of the steepest box I have seen.
    static int rowsFor(const Needs& n, double room)
    {
        int rows = 8;
        while (rows < 248 && fullLists(n.rows, rows / room, 0.7, kLists) > kMost) rows += 8;
        return rows;
    }

    // Blocks of the force kernel for every brick, if the launch should have as many as there are multiprocessors: the brick with the longest blocks gets one more, again and
    // again, unless that would save less than about 0.8 us of a V100. cycles: of Builder::work(), the longest first.
    static constexpr int kShortBlock = 1000;
    static std::vector<int> divide(const std::vector<int>& cycles, int sms)
    {
        std::vector<int> blocks(cycles.size(), 1);
        const long long  least = Ways::fromEnvironment().divideMost ? 0 : kShortBlock;
        const auto       rows  = [&](std::size_t i) { return static_cast<long long>(cycles[i] - Builder::kBlockCycles); };
        for (int left = std::min(255, sms - static_cast<int>(cycles.size())); left > 0; --left) // 255: see Division
        {
            std::size_t longest = cycles.size();
            for (std::size_t i = 0; i < cycles.size(); ++i)
                if (blocks[i] < kMostBlocks && (longest == cycles.size() || rows(i) * blocks[longest] > rows(longest) * blocks[i])) longest = i;
            if (longest == cycles.size() || rows(longest) < least * blocks[longest]) break;
            ++blocks[longest];
        }
        return blocks;
    }
    // Cycles of the force kernel for lists with that work. divided: with blocks as in divide()
    static long long span(std::vector<int> cycles, int sms, bool divided)
    {
        std::sort(cycles.begin(), cycles.end(), std::greater<int>());
        if (!divided) return Builder::span(cycles, sms);
        const std::vector<int> blocks = divide(cycles, sms);
        std::vector<int>       parts;
        for (std::size_t i = 0; i < cycles.size(); ++i) parts.insert(parts.end(), static_cast<std::size_t>(blocks[i]), Builder::kBlockCycles + (cycles[i] - Builder::kBlockCycles) / blocks[i]);
        return Builder::span(parts, sms);
    }

    struct Found
    {
        Layout    layout;
        long long cycles = 0; // of the force kernel, added up over kRated origins; 0: nothing fits
        long long whole  = 0; // the same at the start with one block for each brick: new lists take a multiple of that
        bool      frame  = false; // the box was too narrow for one of the sizes
    };
    // As few bricks as pass, from `y.nBricks` on in steps of `step`, and for them the weight with the shortest force kernel. Sizes that a few trials have shown to be
    // hopeless are passed over. The choice depends on the points, the radius and the card alone. The bricks are launched in the order of their work at the start.
    // `charges`: the lists are those of the charges, whose bricks can have several blocks.
    // `worth`: from so many cycles on (as in Found) the way without lists is faster. Every further round of bricks costs about as much as the one before, so a size that
    // is full and slower than that ends the search.
    static Found choose(const Points& h, double radius, Layout y, int step, int sms, double room, double frameRoom, bool charges = false, int upTo = 1 << 30,
                        double worth = std::numeric_limits<double>::infinity())
    {
        Found f;
        for (int nB = y.nBricks, tries = 0, enough = 0; nB <= upTo; ++tries)
        {
            if (nB > h.size() || tries > 24) break;
            enough            = 0;
            long long fastest = 0;
            for (const Shape& cut : stripsFor(h.heights(), radius, h.size(), nB))
            {
                bool wide = cut.tail < 5; // the trials would only confirm it
                if (!wide && cut.kx <= 128 && cut.ky <= 128)
                {
                    Layout at  = y;
                    at.nBricks = nB, at.kx = cut.kx, at.ky = cut.ky, at.even = cut.even;
                    std::unique_ptr<Builder> b    = std::make_unique<Builder>(h, radius, at, charges, true);
                    int                      rows = 0, next = 0;
                    const long long          time = tried(h, *b, sms, room, frameRoom, wide, rows, next, fastest);
                    if (next < kNever || enough == 0) enough = next;
                    if (time > 0 && b->fits(h, 0)) // the last lists of a builder are those of the start
                    {
                        at.other = b->g.other, at.first = b->k.first, at.groupRows = rows;
                        std::vector<int> cycles = b->work();
                        b->longestFirst(cycles);
                        at.launch = b->launched();
                        std::sort(cycles.begin(), cycles.end(), std::greater<int>());
                        if (charges && !undivided())
                        {
                            const std::vector<int> blocks = divide(cycles, sms);
                            at.launch.clear();
                            for (std::size_t i = 0; i < blocks.size(); ++i) at.launch.insert(at.launch.end(), static_cast<std::size_t>(blocks[i]), b->launched()[i]);
                        }
                        f.layout = at, f.cycles = time, f.whole = undivided() ? time : rated() * Builder::span(cycles, sms);
                        b->demandRows(rows); // trials have no rows, but the lists of the run do
                        return f;
                    }
                    if (!wide && !cut.even) break; // full lists: cuts at equal distances fill them even more
                }
                f.frame = f.frame || wide;
            }
            if (nB >= sms && static_cast<double>(fastest) > worth) break;
            const int more = std::max(enough - nB, tries < 6 ? 1 : nB / 8), next = nB + (more + step - 1) / step * step;
            nB = charges && !undivided() && nB < sms && nB + more <= sms ? std::min(next, sms) : next; // no second round of blocks for a few bricks
        }
        return f;
    }

    // Whether lists with this layout, which was made for a slightly different box, have room for a long run in this one as well: by the same rules and with the same trials.
    static bool holds(const Points& h, double radius, const Layout& at, int sms, double room, double frameRoom, bool charges)
    {
        Builder   b(h, radius, at, charges, true);
        bool      frame = false;
        int       rows = 0, next = 0;
        long long fastest = 0;
        return tried(h, b, sms, room, frameRoom, frame, rows, next, fastest, at.other) > 0 && rows <= at.groupRows && b.fits(h, 0);
    }

    // Capacities. `raw`: beads have raw records in the shared memory of the force kernel, charges do not.
    static Layout layoutFor(const Points& h, double radius, double room, int sharedBytes, int nTypes, bool raw)
    {
        Layout y;
        // The force kernel has room for this many records of both kinds. Of the slots of a brick about a third need a raw one; from 1,760 on they hardly ever run out.
        const int total = (sharedBytes - static_cast<int>(nb::sharedBytes(0, 0, raw ? nTypes : 0))) / 16;
        y.threads       = rowThreadsFor(sharedBytes), y.slotStride = std::min(slotsFor(sharedBytes), total & ~15);
        if (raw && y.slotStride + 1760 > total) y.slotStride = std::min(y.slotStride, total * 17 / 25 & ~15);
        y.rawStride = raw ? std::min({ y.slotStride, 2560, (total - y.slotStride) & ~15 }) : y.slotStride, y.from = h.from;
        if (y.slotStride < 1024 || y.rawStride < 512) throw NoRoom("a block of this card has too little shared memory for a brick");
        // Rows of a group in the trials: 0.12 for each partner of a bead, counted in many mixtures, and half as many again.
        std::vector<std::array<double, 3>> at(h.at.size());
        for (std::size_t i = 0; i < at.size(); ++i) at[i] = { h.at[i].x * 0x1p-32, h.at[i].y * 0x1p-32, h.at[i].z * 0x1p-32 };
        Box box;
        for (std::size_t d = 0; d < 3; ++d) box.edge[d] = h.box[d];
        box.tilt    = h.tilt;
        y.groupRows = std::min(248, (static_cast<int>(room * (0.18 * mostPartners(at, box, radius, 20000) + 8.0)) + 7) / 8 * 8);
        return y;
    }

private:
    static bool isMixed(const Points& h)
    {
        bool water = false, other = false;
        for (std::size_t i = 0; i < h.at.size() && !(water && other); ++i) (h.water(i) ? water : other) = true;
        return water && other;
    }
    // Whether the lists of `b` fit at all origins and have room for a long run. If so its weight is now the one with the shortest force kernel, its prune starts
    // with the right pass, and the return value is the time of that kernel in cycles, added up over the first origins. Else 0, `enough` is the next number of bricks
    // that is worth a try, and `fastest` the least time that the kernel would have needed at this size (0: no trial yet), as far as lists that are full can tell it.
    // `only`: this weight and no other one.
    static long long tried(const Points& h, Builder& b, int sms, double room, double frameRoom, bool& frame, int& rows, int& enough, long long& fastest, int only = 0)
    {
        const int  few    = rated(), many = std::max(few, origins());
        // A height may shrink by 2 % before the loop asks for a new plan. After a stop for the frame: 0.1 nm more, then 0.25.
        const auto            L     = h.heights();
        const double          volume = L[0] * L[1] * L[2], apart = std::cbrt(volume / h.size());
        int                   least  = std::numeric_limits<int>::max();
        std::array<double, 3> spare;
        for (std::size_t d = 0; d < 3; ++d) spare[d] = 0.01 * L[d] + 2 * (frameRoom - kFrameRoom);
        const auto slopes = [&](int weight) { // of the frames, at least
            std::array<double, 3> s;
            for (std::size_t d = 0; d < 3; ++d) s[d] = b.g.even ? kFrameSlopeEven : kFrameSlope[d](weight) * apart;
            return s;
        };
        const auto seen   = [&fastest](long long cycles) { fastest = fastest > 0 ? std::min(fastest, cycles) : cycles; };
        const auto passes = [&](int from, int upTo, long long* cycles, Needs& needs) { // with `cycles`: from the first origin on
            std::vector<Need> need;
            for (int k = from; k < upTo; ++k)
            {
                const bool ok = b.fits(h, kLeafRoom, k, kSpread, frameRoom, &need);
                frame         = frame || (b.lastStatus & lists::kFailFrame) != 0;
                needs.add(need, b.fullest, L, b.radius());
                if (cycles) *cycles += span(b.work(), sms, b.k.fourth && !undivided());
                const int m = wanted(needs, b, volume, room);
                if (ok && m <= b.g.nBrick) continue;
                least = std::min(least, m);
                if (cycles) seen(*cycles * few / (k + 1));
                return false;
            }
            if (cycles) seen(*cycles);
            return true;
        };
        const bool mixed = isMixed(h);
        struct Rated
        {
            long long cycles;
            int       weight;
            Needs     needs;
        };
        std::vector<Rated> rated;
        for (const int w : kWeights)
        {
            Rated r{ 0, w, {} };
            b.g.other = w;
            const bool counts = mixed && !b.g.even; // cuts at equal distances don't ask for weights
            if ((only ? w == only : w == kWeights[0] || counts) && leavesHold(h, b.g.nBrick, w) && passes(0, few, &r.cycles, r.needs)) rated.push_back(std::move(r));
        }
        std::stable_sort(rated.begin(), rated.end(), [](const Rated& p, const Rated& q) { return p.cycles < q.cycles; });
        for (Rated& r : rated)
        {
            b.g.other = r.weight;
            // By the slopes of this box alone if those of the steepest boxes say no. That takes three times as many trials, which are only made if the first ones
            // come close: they have to have room for a run with a 300th of the lists.
            const auto has  = [&](bool own, double lists) { return hasRoom(r.needs, b.k, own, room, slopes(r.weight), spare, lists); };
            const bool good = passes(few, many, nullptr, r.needs)
                              && (has(false, kLists) || (many == kOrigins && has(true, kLists / 300) && passes(many, kMostOrigins, nullptr, r.needs) && has(true, kLists)));
            ATLAS_PLANNED("    %d bricks, weight %d: %s after %zu trials, %lld cycles\n", b.g.nBrick, r.weight, good ? "taken" : "too full", r.needs.slots.size(), r.cycles);
            if (!good) continue;
            // The first pass would often be in vain; or hardly ever, even with a short halo list: then one list in 20 may have a brick that takes the pass twice.
            const auto full = std::count_if(r.needs.first.begin(), r.needs.first.end(), [&b](int slots) { return slots > b.k.slotStride; });
            b.k.first       = 4 * full > static_cast<long>(r.needs.first.size()) ? 1 : !Ways::fromEnvironment().longHalo && fullLists(r.needs.halo, kShortHalo - 16, 57.3, 1) <= 0.05 ? -1 : 0;
            rows            = rowsFor(r.needs, room);
            return r.cycles;
        }
        enough = least == std::numeric_limits<int>::max() ? 0 : least;
        ATLAS_PLANNED("    %d bricks: no, %zu weights came to more trials, next %d\n", b.g.nBrick, rated.size(), enough);
        return 0;
    }
};
} // namespace lists

// How often to renew, how often to search. The periods of the run want to be multiples of the search period or the other way round, or the loop needs many graphs.
struct PairPeriods
{
    int    renew = 0, search = 0;
    double radius = 0, cost = 0; // cost: time of the forces and the lists per step, in units of the forces at a radius of 1.15 nm
};
// The best choice first, then others with a smaller radius that may save bricks.
inline std::vector<PairPeriods> periodsFor(const System& s)
{
    int often = 0; // steps between two of the rare events of the run
    for (const int p : { s.periods.energyCalc, s.periods.energyOut, s.periods.log, s.coupling.nCom > 0 ? s.coupling.nstcomm : 0, s.periods.xOut, s.periods.vOut, s.periods.fOut, s.periods.xtc })
        if (p > 0) often = std::gcd(often, p);
    const double dt   = s.periods.dt > 0 ? s.periods.dt : 0.02;
    const int    most = std::max(10, std::min(40, static_cast<int>(std::lround(0.2 / dt)))), far = std::max(20, std::min(100, static_cast<int>(std::lround(1.0 / dt))));
    std::vector<PairPeriods> all;
    for (int renew = 1; renew <= most; ++renew)
    {
        PairPeriods p;
        p.renew  = renew;
        p.radius = static_cast<double>(s.lj.rc) + static_cast<double>(s.buffers.lj(renew));
        if (!std::isfinite(p.radius)) break; // the tolerances of the run input do not allow lists to live longer
        // The forces take 1 % more time for every 0.01 nm. A new list costs as much as four force calculations, a new order as much as three.
        const double force = std::pow(p.radius / 1.15, 1.15);
        for (int search = std::max(renew, 10); search <= far; ++search)
        {
            if (search % renew || (often > 0 && often % search != 0 && search % often != 0 && often > 1)) continue;
            const double cost = force * (1 + 4.0 / renew) + 3.0 / search;
            if (p.search == 0 || cost < p.cost) p.search = search, p.cost = cost;
        }
        if (p.search > 0) all.push_back(p);
    }
    if (all.empty()) throw NoRoom("no period for the lists");
    std::stable_sort(all.begin(), all.end(), [](const PairPeriods& p, const PairPeriods& q) { return p.cost < q.cost; });
    std::vector<PairPeriods> good{ all.front() };
    for (const PairPeriods& p : all)
        if (good.size() < 4 && p.radius < good.back().radius - 0.01 && p.cost < 1.25 * all.front().cost) good.push_back(p);
    return good;
}

inline lists::Points pointsOf(const System& s, const Frame& f)
{
    lists::Points h;
    const Packer  k = makePacker(f.box.edge.data(), f.box.tilt);
    const auto&   x = *f.x;
    h.at.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        float4 r = make_float4(x[i][0], x[i][1], x[i][2], 0.0f);
        h.at[i]   = f.box.tilted() ? pack<true>(r, k) : pack<false>(r, k);
        h.at[i].w = s.word[i];
    }
    for (std::size_t d = 0; d < 3; ++d) h.box[d] = f.box.edge[d];
    h.tilt = f.box.tilt, h.exclStart = &s.exclStart, h.exclAtoms = &s.exclBead;
    findGaps(h);
    return h;
}
// The type of more than a third of all beads, if it is alone in its molecules or not: rows of this type alone need no table. It has to repel itself.
inline int waterTypeOf(const System& s)
{
    const std::size_t    n = static_cast<std::size_t>(s.lj.nTypes);
    std::vector<int64_t> beads(n, 0);
    for (const uint32_t w : s.word) ++beads[w & bead::kTypeMask];
    const std::size_t t = static_cast<std::size_t>(std::max_element(beads.begin(), beads.end()) - beads.begin());
    return 3 * beads[t] > s.size() && s.lj.table[t * (n + 1)][1] > 0.0f ? static_cast<int>(t) : -1;
}

// All pairs, 32 points and all their partners in a block: cycles of the kernel, and the most points that it is used for. Measured with 232 to 3,000 charges on an
// RTX 4070 Ti SUPER; up to sm_80 a multiprocessor has half as many FP32 units, and this kernel does nothing but calculate.
inline double directCycles(int n, int sms, int arch, int split = 1) { return std::ceil(std::ceil(n / 32.0) * split / sms) * (1500.0 + (arch < 86 ? 34.0 : 17.0) * n / split); }
// Few charges leave most multiprocessors idle, and with a mesh or waves in the launch everybody waits for their long blocks: so several blocks share 32 charges if that
// saves a tenth or more. At most 8: each of them rounds the sum of its forces.
inline int directSplit(int n, int sms, int arch)
{
    int best = 1;
    for (int k = 2; k <= 8 && 32 * k <= n; ++k) // a partner for every warp
        if (directCycles(n, sms, arch, k) < 0.9 * directCycles(n, sms, arch, best)) best = k;
    return best;
}
// What lists of the charges cost per step beyond Builder::work(), in cycles. On a V100 they took 36,000 to 57,000 with 640 to 2,400 charges, where the trials say 7,000 to
// 15,000: few warps of a brick have groups, and each waits for its rows. In boxes of up to 13,000 beads the lists also push the data of all other kernels out of the 6 MB
// of level 2 cache. sm_80, sm_89 and sm_90 have 40 MB and more; nobody has measured sm_86.
inline double chargeListsExtra(int arch) { return arch < 80 ? 30000.0 : 0.0; }
constexpr int kDirectAlways = 1024, kDirectCharges = 384, kDirectMost = 16384;
// So many charges a brick should have, if that takes fewer bricks than there are multiprocessors: with less its tiles are half empty, with more its halo grows. Half and twice
// as many cost up to 10 % (V100, 1,200 to 2,840 charges in seven boxes). One block for each brick, as in V79.1: 48.
constexpr int kBrickCharges = 64;

inline lists::Points pointsOf(const ChargedBeads& q, const lists::Points& all) // the charges alone. q has to live as long as they do
{
    lists::Points e;
    e.at.reserve(q.bead.size());
    for (const int i : q.bead) e.at.push_back(all.at[static_cast<std::size_t>(i)]);
    for (uint4& u : e.at) u.w = 0u;
    for (std::size_t d = 0; d < 3; ++d) e.box[d] = all.box[d];
    e.tilt = all.tilt, e.waterType = -1, e.exclStart = &q.exclStart, e.exclAtoms = &q.exclCharge;
    findGaps(e);
    return e;
}
inline PairPlan planPairs(const System& s, const Frame& f, const ChargePlan& c, const Card& card, const Room& room)
{
    using lists::Planner;
    PairPlan      p;
    const int     n = s.size();
    const auto    faces = f.box.heights();
    const double  width = std::min({ faces[0], faces[1], faces[2] }), frameRoom = Planner::kFrameRoom * static_cast<double>(room.box);
    p.charge = c;
    demand(static_cast<bool>(s.buffers.lj) && static_cast<bool>(s.buffers.coulomb), "pairs", "nobody has said how far the lists have to reach (System::buffers)");
    if (width < 2.0 * std::max(static_cast<double>(s.lj.rc), c.form == Coulomb::None ? 0.0 : c.rc)) throw NoRoom("the box is narrower than twice the cutoff");
    const std::vector<PairPeriods> periods = periodsFor(s);
    const auto                     inBlocks = [&](PairPlan d) { // all pairs of the charges
        const auto charges = std::count_if(s.charge.begin(), s.charge.end(), [](float q) { return q != 0.0f; });
        if (c.form == Coulomb::Ewald) d.charges.kx = directSplit(static_cast<int>(charges), card.sms, card.arch);
        return d;
    };
    const auto                     allPairs = [&]() {
        // No lists: orders and renewals would be for nothing, but they may not get in the way of the graphs.
        PairPlan d;
        d.charge = c, d.direct = d.directCharges = true, d.search = d.renew = d.renewCharges = periods.front().search;
        return inBlocks(d);
    };
    const Ways ways = Ways::fromEnvironment();
    demand(ways.pairs != 2 || n <= 4 * kDirectMost, "pairs", "too many beads for GMX5X_PAIRS=all");
    if (ways.pairs == 2 || (ways.pairs == 0 && n <= kDirectAlways)) return allPairs();
    lists::Points h = pointsOf(s, f);
    p.waterType = h.waterType = waterTypeOf(s);
    // ---- Beads. Several renewal periods compete only where a smaller radius can save bricks: with more than one brick per multiprocessor.
    lists::Layout                  y       = Planner::layoutFor(h, periods.front().radius, static_cast<double>(room.lists), card.sharedBytes, s.lj.nTypes, true);
    y.nBricks                              = std::min(lists::bricksFor(h, card.sms, y.other), std::max(1, h.size() / 16));
    const double round = card.arch < 75 ? 4200 : 0; // cycles that a round of bricks costs on Volta beyond those that Builder::work() counts
    double       best  = 0;
    bool         frame = false;
    std::string  tooBig; // why a trial ended early: with very many bricks it can need more memory than the card has left, and that says nothing about all pairs
    // In a small box one round of bricks is enough, and a second one costs far more than the next smaller radius. So there every period is tried with one round first,
    // then with fewer bricks: as long as the tiles aren't full, a halo has fewer of them then. More rounds come last.
    std::vector<int> sizes{ y.nBricks };
    if (y.nBricks <= card.sms)
    {
        const int fewest = std::max(lists::bricksFor(h, 1, y.other), (n + 127) / 128);
        for (int k = y.nBricks * 3 / 4; k >= fewest; k = k * 3 / 4) sizes.push_back(k);
        sizes.push_back(y.nBricks + card.sms);
    }
    const double direct = ways.pairs == 0 && n <= kDirectMost ? directCycles(n, card.sms, card.arch) : std::numeric_limits<double>::infinity(); // all pairs, without lists
    for (std::size_t k = 0; k < sizes.size() && best == 0; ++k)
    {
        const bool more = k + 1 == sizes.size(); // from this size on as many as it takes
        y.nBricks       = sizes[k];
        for (std::size_t i = 0; i < periods.size(); ++i)
        {
            const double each  = 1 + 4.0 / periods[i].renew;
            const int    upTo  = !more ? y.nBricks : best > 0 ? p.beads.nBricks - 1 : 1 << 30;
            Planner::Found found;
            try
            {
                found = Planner::choose(h, periods[i].radius, y, card.sms, card.sms, static_cast<double>(room.lists), frameRoom, false, upTo, Planner::rated() * direct / each);
            }
            catch (const NoRoom& e)
            {
                tooBig = std::string(": ") + e.what();
            }
            frame = frame || found.frame;
            if (found.cycles == 0) continue;
            const double cost = (static_cast<double>(found.cycles) / Planner::rated() + round * found.layout.nBricks / card.sms) * each;
            if (best > 0 && cost > 0.97 * best) continue;
            best = cost, p.beads = found.layout, p.renew = periods[i].renew, p.search = periods[i].search, p.radius = static_cast<float>(periods[i].radius);
            if (found.layout.nBricks <= card.sms || (i == 0 && found.layout.nBricks > 5 * card.sms)) break; // one round of bricks less out of many saves little
        }
    }
    if (ways.pairs == 0 && n <= kDirectMost && (best == 0 || direct < best)) return allPairs();
    if (best == 0) throw NoRoom((frame ? "the box is too small for cutoff and lists" : "no number of bricks has room for the Lennard-Jones lists") + tooBig);
    // ---- Charges
    if (c.form == Coulomb::None || s.charge.empty()) return p;
    const ChargedBeads q(s);
    if (q.bead.empty()) return p;
    const int nQ = static_cast<int>(q.bead.size());
    demand(ways.charges != 2 || nQ <= 4 * kDirectMost, "pairs", "too many charges for GMX5X_CHARGES=all");
    const bool   ewald   = c.form == Coulomb::Ewald;
    const double extra   = ewald ? chargeListsExtra(card.arch) : 0.0;
    const int    split   = ewald ? directSplit(nQ, card.sms, card.arch) : 1;
    const double directQ = ways.charges == 0 && nQ <= kDirectMost ? directCycles(nQ, card.sms, card.arch, split) : std::numeric_limits<double>::infinity();
    // Beside a direct sum the loop calculates each pair of charges once, as small work together with the waves (nb::HalfWork). By SOLIS's cost model that is always less than lists: their launch and
    // their renewal cost more than the pairs that they save. directCycles() is the price of the old kernel, both ways round. planCharges() takes a direct sum for at most 2,300 charges.
    const bool half = c.direct && ways.charges == 0 && nQ <= kDirectMost;
    p.directCharges = half || ways.charges == 2 || (ways.charges == 0 && nQ <= kDirectCharges) || directQ <= extra;
    // planCharges() takes a cutoff that chargesFit() refuses only for all pairs. Lists for it would be tried with more and more bricks, up to gigabytes on the card,
    // and given up in the end.
    if (ways.charges == 0 && c.form == Coulomb::Ewald && nQ <= kDirectMost && !p.directCharges) p.directCharges = !chargesFit(s, f, c.rc);
    if (p.directCharges) return inBlocks(p);
    const lists::Points e = pointsOf(q, h);
    // The trial lists tell what the forces cost with each radius: among few charges hardly more with a larger one. A new list costs as much as five force calculations with one
    // block for each brick.
    struct Option
    {
        int    renew;
        double radius;
    };
    std::vector<Option> options;
    tooBig.clear();
    for (int k = p.renew; k <= p.search; k += p.renew)
    {
        if (p.search % k) continue;
        const double r = c.rc + static_cast<double>(s.buffers.coulomb(k, c.rc, c.beta));
        if (!std::isfinite(r)) break;
        options.push_back({ k, r });
    }
    PairPlan     listed = p;
    double       least = 0, least5 = 0, bestQ = 0; // cycles of the forces with the smallest radius, those of new lists, and the fewest cycles per step
    for (const Option& o : options)
    {
        if (bestQ > 0 && least + least5 / o.renew > 0.97 * bestQ) continue;
        lists::Layout at = Planner::layoutFor(e, o.radius, static_cast<double>(room.charges), card.sharedBytes, 0, false);
        const int     fewest = lists::bricksFor(e, 1, at.other), wanted = std::max(1, std::min(card.sms, nQ / (ways.undivided ? 48 : kBrickCharges)));
        at.nBricks       = std::max(fewest, wanted);
        if (at.nBricks > card.sms) at.nBricks = (at.nBricks + card.sms - 1) / card.sms * card.sms;
        Planner::Found found;
        try
        {
            found = Planner::choose(e, o.radius, at, at.nBricks < card.sms ? std::max(1, card.sms / (ways.undivided ? 4 : 8)) : card.sms, card.sms, static_cast<double>(room.charges), frameRoom, true, 1 << 30,
                                    Planner::rated() * (directQ - extra));
        }
        catch (const NoRoom& e)
        {
            tooBig = std::string(": ") + e.what();
        }
        if (found.cycles == 0) continue;
        const double force = static_cast<double>(found.cycles) / Planner::rated();
        if (least5 == 0) least = force, least5 = 5.0 * static_cast<double>(found.whole) / Planner::rated();
        const double cost = force + least5 / o.renew;
        ATLAS_PLANNED("  charges every %d steps, r %.3f: %.0f cycles, with the lists %.0f per step\n", o.renew, o.radius, force, cost);
        if (bestQ > 0 && cost > 0.97 * bestQ) continue;
        bestQ = cost, listed.charges = found.layout, listed.renewCharges = o.renew, listed.chargeRadius = static_cast<float>(o.radius);
    }
    if (bestQ == 0 && (nQ > kDirectMost || ways.charges == 1)) throw NoRoomForCharges("no number of bricks has room for the lists of the charges" + tooBig);
    p.directCharges = bestQ == 0 || directQ < bestQ + extra;
    return p.directCharges ? inBlocks(p) : listed;
}

// The box has changed a little: whether the run may go on with the plan that it has, as if that had been made for the box of now. Takes one size of bricks and one weight for
// each kind of lists, where planPairs() tries many. If the answer is no, or if there is no memory for the trials, planPairs() has to look for another plan.
inline bool planHolds(const System& s, const Frame& f, const PairPlan& p, const Card& card, const Room& room)
{
    using lists::Planner;
    const auto   faces     = f.box.heights();
    const double frameRoom = Planner::kFrameRoom * static_cast<double>(room.box);
    if (std::min({ faces[0], faces[1], faces[2] }) < 2.0 * std::max(static_cast<double>(s.lj.rc), p.charge.form == Coulomb::None ? 0.0 : p.charge.rc)) return false;
    if (p.direct) return true; // all pairs, whatever the box
    lists::Points h = pointsOf(s, f);
    h.waterType     = p.waterType;
    try
    {
        if (!Planner::holds(h, static_cast<double>(p.radius), p.beads, card.sms, static_cast<double>(room.lists), frameRoom, false)) return false;
        if (p.directCharges || p.charges.nBricks == 0) return true;
        const ChargedBeads q(s);
        return Planner::holds(pointsOf(q, h), static_cast<double>(p.chargeRadius), p.charges, card.sms, static_cast<double>(room.charges), frameRoom, true);
    }
    catch (const NoRoom&) // no memory for the trials beside the lists in use
    {
        return false;
    }
}

// ============================================================================================================== kernels
constexpr int kCopyBlock = 256;
template<int = 0>
__global__ void sameOrderKernel(int* inputOfSlot, int* slotOfInput, int n)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) inputOfSlot[i] = slotOfInput[i] = i;
}
template<int = 0>
__global__ void chargeOfSlotKernel(const float* ofInput, const int* inputOfSlot, float* ofSlot, int n)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) ofSlot[i] = ofInput[inputOfSlot[i]];
}
template<int = 0>
__global__ void chargedInputKernel(const uint4* pInput, const int* beadOf, uint4* p, int n)
{
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n) return;
    const uint4 u = pInput[beadOf[c]];
    p[c]          = make_uint4(u.x, u.y, u.z, 0u);
}
template<int = 0>
__global__ void ownKernel(const int* chargeOf, const int* beadOf, const int* slotOfInput, int* own, int n) // own[place of a charge in the lists] = slot of its bead
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) own[i] = slotOfInput[beadOf[chargeOf ? chargeOf[i] : i]]; // without lists the charges stay as they are
}
// Positions of the charges for new lists. Forces from charges in wrong places would look right, too, so every table that leads to them is compared with the others: the
// numbers of the charged beads rise, each of them has a charge, and the slot of that bead is the one that the lists use. Without lists (q = nullptr) it only compares.
struct FollowArgs
{
    const uint4* p;                          // [beads] by slot
    const int *  own, *chargeOf, *placeOf;   // [n] place in the lists -> slot of the bead, -> charge, and back; without lists the place is the charge
    const int *  beadOf, *slotOfInput;
    const float *ofInput, *ofSlot;
    uint4*       q;
    uint32_t*    flags;
    int          n, beads;
};
template<int = 0>
__global__ void followKernel(const FollowArgs k)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= k.n) return;
    const int s = k.own[i], c = k.chargeOf ? k.chargeOf[i] : i;
    bool      right = s >= 0 && s < k.beads && c >= 0 && c < k.n;
    if (right)
    {
        const int b = k.beadOf[c];
        right       = b > (c > 0 ? k.beadOf[c - 1] : -1) && b < k.beads && (!k.placeOf || k.placeOf[c] == i);
        if (right) right = k.slotOfInput[b] == s && k.ofSlot[s] == k.ofInput[b] && k.ofInput[b] != 0.0f;
    }
    // After a flag of the sort the beads are in a mixed order, which is no damage: these steps don't count anyway.
    if (!right && !(*k.flags & (kFlagsStop | kFlagsRoom))) atomicOr(k.flags, static_cast<uint32_t>(kOrder));
    if (!k.q) return;
    const uint4 u = k.p[right ? s : 0];
    k.q[i]        = make_uint4(u.x, u.y, u.z, static_cast<uint32_t>(right ? s : 0));
}

// ================================================================================================================ launches
class Pairs
{
public:
    Pairs(const System& s, const PairPlan& y) : plan_(y)
    {
        const std::size_t n = static_cast<std::size_t>(s.size());
        lists::Points     h;
        for (std::size_t d = 0; d < 3; ++d) h.box[d] = s.box.edge[d];
        h.tilt = s.box.tilt, h.waterType = y.waterType, h.exclStart = &s.exclStart, h.exclAtoms = &s.exclBead;
        nBeads_ = s.size();
        if (!y.direct)
        {
            h.at.resize(n);
            for (std::size_t i = 0; i < n; ++i) h.at[i] = make_uint4(0u, 0u, 0u, s.word[i]);
            beads_ = std::make_unique<lists::Builder>(h, y.radius, y.beads);
        }
        // ---- Lennard-Jones
        const std::size_t   types = static_cast<std::size_t>(s.lj.nTypes);
        std::vector<float2> table(types * types);
        for (std::size_t i = 0; i < table.size(); ++i) table[i] = make_float2(s.lj.table[i][0], s.lj.table[i][1]);
        const bool sw = s.lj.form == Vdw::ForceSwitch;
        kind_         = (s.lj.nTypes > nb::kFast ? nb::LjWide : nb::Lj) + (sw ? nb::LjSwitch : 0);
        if (beads_) fill(lj_, *beads_);
        lj_.lj = upload(table), lj_.nTypes = s.lj.nTypes, lj_.rawStride = y.beads.rawStride, lj_.tilt = s.box.tilt, lj_.tilted = s.box.tilted();
        lj_.s  = nb::ljShape(static_cast<double>(s.lj.rc), static_cast<double>(s.lj.rSwitch), sw ? nb::Modifier::ForceSwitch : s.lj.form == Vdw::Cutoff ? nb::Modifier::None : nb::Modifier::PotentialShift);
        if (y.waterType >= 0)
        {
            const float2 c = table[static_cast<std::size_t>(y.waterType) * (types + 1)];
            lj_.c12ww = c.y, lj_.k6ww = c.x / c.y, lj_.aww = lj_.s.a12 - lj_.k6ww * lj_.s.a6, lj_.bww = lj_.s.b12 - lj_.k6ww * lj_.s.b6;
        }
        if (y.direct) allBeads_ = upload(allBut(s.exclStart, s.exclBead)), allowDirect(kind_);
        else sharedLj_ = nb::sharedBytes(y.beads.slotStride, y.beads.rawStride, s.lj.nTypes), allow(kind_, sharedLj_);
        // ---- Charges
        const ChargedBeads q(s);
        if (y.charge.form != Coulomb::None && !q.bead.empty())
        {
            const double        scale = std::sqrt(s.el.epsfac);
            std::vector<float>  charge(n, 0.0f);
            std::vector<uint4>  none(q.bead.size(), make_uint4(0u, 0u, 0u, 0u));
            double              sum2 = 0;
            for (const int i : q.bead)
            {
                const double e = static_cast<double>(s.charge[static_cast<std::size_t>(i)]);
                charge[static_cast<std::size_t>(i)] = static_cast<float>(e * scale), sum2 += e * e;
            }
            nQ_     = static_cast<int>(none.size());
            beadOf_ = upload(q.bead), chargeOfInput_ = upload(charge), chargeOfSlot_ = array<float>(n), own_ = array<int>(none.size());
            if (!y.directCharges)
            {
                lists::Points e;
                e.at = none, e.tilt = h.tilt, e.waterType = -1, e.exclStart = &q.exclStart, e.exclAtoms = &q.exclCharge;
                for (std::size_t d = 0; d < 3; ++d) e.box[d] = h.box[d];
                charges_ = std::make_unique<lists::Builder>(e, y.chargeRadius, y.charges, true);
                inputQ_ = array<uint4>(none.size()), pQ_ = array<uint4>(none.size());
                fill(q_, *charges_);
            }
            q_.charge = chargeOfSlot_, q_.own = own_, q_.rawStride = 0, q_.nTypes = 0, q_.tilt = s.box.tilt, q_.tilted = s.box.tilted();
            const bool ewald = y.charge.form == Coulomb::Ewald;
            kindQ_           = ewald ? nb::Ewald : nb::Field;
            x_.p = nullptr, x_.pairs = upload(q.pairs), x_.n = static_cast<int>(q.pairs.size()), x_.charge = chargeOfSlot_, x_.tilt = s.box.tilt;
            constexpr double perRootPi = 0.56418958354775628695;
            if (ewald)
            {
                double error = 0;
                q_.e = nb::ewaldShape(y.charge.rc, y.charge.beta, s.el.rc, s.el.beta, s.el.shift, &error);
                if (!(error < 1e-5)) throw NoRoom("the smooth part of Ewald's force has no good polynomial for this cutoff");
                x_.selfSr = -s.el.epsfac * perRootPi * s.el.beta * sum2, x_.selfRecip = -s.el.epsfac * perRootPi * (y.charge.beta - s.el.beta) * sum2;
            }
            else
            {
                q_.e      = nb::fieldShape(y.charge.rc, s.el.kRf, s.el.cRf);
                x_.selfSr = -0.5 * s.el.epsfac * s.el.cRf * sum2, x_.selfRecip = 0.0;
            }
            x_.e = q_.e;
            if (y.directCharges) allCharges_ = upload(allBut(q.exclStart, q.exclCharge)), allowDirect(kindQ_), split_ = ewald ? std::max(1, y.charges.kx) : 1;
            else
            {
                sharedQ_ = nb::sharedBytes(y.charges.slotStride, 0, 0), allow(kindQ_, sharedQ_);
                division_ = divisionOf(y.charges), listBlocks_ = std::max(y.charges.nBricks, static_cast<int>(y.charges.launch.size()));
                for (int m = 0; m < nb::kModes; ++m) check(cudaFuncSetAttribute(nb::dividedFor(kindQ_, m), cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sharedQ_)));
            }
        }
        check(cudaStreamSynchronize(nullptr));
    }
    Pairs(const Pairs&) = delete;
    Pairs& operator=(const Pairs&) = delete;

    // The order of the beads from their positions in the input order. Writes inputOfSlot and slotOfInput.
    void order(cudaStream_t stream, const uint4* pInput, const State& st)
    {
        acc_ = st.acc;
        if (beads_) beads_->order(pInput, st.box, stream, st.inputOfSlot, st.slotOfInput, report(st, *beads_, false));
        else sameOrderKernel<><<<blocks(st.n), kCopyBlock, 0, stream>>>(st.inputOfSlot, st.slotOfInput, st.n);
        if (nQ_ > 0) chargeOfSlotKernel<><<<blocks(st.n), kCopyBlock, 0, stream>>>(chargeOfInput_, st.inputOfSlot, chargeOfSlot_, st.n);
        if (nQ_ > 0 && !charges_) ownKernel<><<<blocks(nQ_), kCopyBlock, 0, stream>>>(static_cast<const int*>(nullptr), beadOf_, st.slotOfInput, own_, nQ_);
        if (charges_)
        {
            chargedInputKernel<><<<blocks(nQ_), kCopyBlock, 0, stream>>>(pInput, beadOf_, inputQ_, nQ_);
            charges_->order(inputQ_, st.box, stream, charges_->s.slotToOrig, charges_->s.origToSlot, report(st, *charges_, true));
            ownKernel<><<<blocks(nQ_), kCopyBlock, 0, stream>>>(charges_->s.slotToOrig, beadOf_, st.slotOfInput, own_, nQ_);
        }
        check(cudaGetLastError());
    }
    // New inner lists. Those of the charges may live longer, see renewsCharges(). Nothing is remembered from step to step: a graph that is launched again does not
    // call this function.
    void rows(cudaStream_t stream, const State& st, const Step& k)
    {
        if (beads_) beads_->rows(st.p, st.box, stream, report(st, *beads_, false));
        if (nQ_ > 0 && (!charges_ || renewsCharges(k, 0)))
        {
            FollowArgs a{ st.p, own_, nullptr, nullptr, beadOf_, st.slotOfInput, chargeOfInput_, chargeOfSlot_, pQ_, &st.acc->flags, nQ_, st.n };
            if (charges_) a.chargeOf = charges_->s.slotToOrig, a.placeOf = charges_->s.origToSlot;
            followKernel<><<<blocks(nQ_), kCopyBlock, 0, stream>>>(a);
            if (charges_) charges_->rows(pQ_, st.box, stream, report(st, *charges_, true));
        }
        check(cudaGetLastError());
    }
    // guest: MeshPhases inside the launch of the forces between the charges, only for steps without virial and energies. prepare() once before.
    int chargeBlocks() const { return charges_ ? listBlocks_ : (nQ_ + 31) / 32 * split_; }
    template<int K = nb::Ewald, class Guest>
    void prepare(const Guest& guest) const
    {
        const auto allowed = [&](auto* kernel, std::size_t bytes) {
            cudaFuncAttributes now{};
            check(cudaFuncGetAttributes(&now, kernel));
            if (std::size_t(now.maxDynamicSharedSizeBytes) < bytes) check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
        };
        if (charges_) allowed(nb::dividedGuestKernel<K, Guest>, std::max(sharedQ_, guest.shared()));
        else allowed(nb::directGuestKernel<K, Guest>, std::max(nb::kDirectShared, guest.shared()));
    }
    // Without a mesh, on steps without virial and energies, the excluded pairs and the forces between few charges can be small work in the launch of the terms, with the
    // same bits: small() of forces(..., small) then has to run chargeWork(). Charges with lists still get a launch of their own, behind it.
    // With a direct sum whose waves are pieces, too (sumInPieces), the same goes for Ewald, and on steps with the virial as well: small() then has to run halfWork(), which has other last bits than the
    // launches of other steps.
    bool inPieces(const Step& k) const
    {
        if (k.energies || nQ_ == 0) return false;
        if (kindQ_ == nb::Ewald) return k.couple.pressure ? halfVirial_ : half_;
        return kindQ_ == nb::Field && !k.couple.pressure && (!charges_ || x_.n > 0);
    }
    void sumInPieces(bool plain, bool virial = false)
    {
        half_ = plain && kindQ_ == nb::Ewald, halfVirial_ = virial && kindQ_ == nb::Ewald;
        const char* e = std::getenv("GMX5X_HALF"); // for measurements: 1 to 16 pieces for a row of 32 charges
        halfRows_     = e ? std::max(0, std::min(16, std::atoi(e))) : 0;
    }
    template<int M = nb::Force>
    nb::HalfWork<M> halfWork(const State& st, int perRow = 0) const // perRow: 0 as usual. M: the mode of the step, see modeOf()
    {
        nb::HalfWork<M> w;
        nb::DirectArgs d;
        d.of = q_, d.of.p = st.p, d.of.box = st.box, d.of.f = st.f, d.of.vir6 = st.acc->sums.virialForces, d.of.flags = &st.acc->flags, d.mask = allCharges_, d.n = charges_ ? 0 : nQ_; // with lists only the excluded pairs
        w.prepare(d, excluded(st), perRow > 0 ? perRow : halfRows_);
        return w;
    }
    static nb::NoGuest noGuest() { return {}; } // for forces(..., noGuest(), small)
    nb::ChargeWork chargeWork(const State& st) const
    {
        nb::ChargeWork w;
        w.d.of = q_, w.d.of.p = st.p, w.d.of.box = st.box, w.d.of.f = st.f, w.d.of.flags = &st.acc->flags, w.d.mask = allCharges_, w.d.n = nQ_, w.x = excluded(st);
        w.perRow = 8; // also for few charges: on an RTX 4000 SFF Ada that saved 0.4 to 2.8 us per step against 1 to 4 pieces with 64 to 260 charges
        w.all = charges_ ? 0 : (nQ_ + 31) / 32 * w.perRow, w.excluded = (x_.n + nb::kPiece - 1) / nb::kPiece;
        return w;
    }
    // small: launches other work between the forces of the beads, which are the first ones, and those between the charges, on steps without virial and energies. With a
    // mesh the excluded pairs have to be in there (excludedWork), with a reaction field chargeWork. They don't ride with the bricks of the
    // charges: with one on every SM their blocks come last, and on an RTX 4000 SFF Ada that saved no time in any of four boxes.
    nb::ExcludedWork excludedWork(const State& st, int threads) const
    {
        nb::ExcludedWork w;
        w.k = excluded(st), w.n = nQ_ > 0 ? (x_.n + threads - 1) / threads : 0;
        return w;
    }
    static int modeOf(const Step& k) { return k.energies ? nb::Energy : !k.couple.pressure ? nb::Force : k.couple.planar ? nb::Planar : nb::Virial; }
    template<class Guest = nb::NoGuest, class Small = std::nullptr_t>
    void forces(cudaStream_t stream, const State& st, const Step& k, const Guest& guest = {}, const Small& small = nullptr)
    {
        forcesBehind(nb::NoGuest{}, stream, st, k, guest, small);
    }
    // Lists with the wide table have no registers left for other work in the same kernel: with 64 of them every kind of card would use its memory. All pairs take their table from there anyway.
    bool narrow() const { return kind_ == nb::Lj || (kind_ == nb::LjWide && !beads_); }
    // front: other work in the first blocks of the launch for the beads, see pairBehindKernel. Only on steps without virial and energies
    bool canCarry() const { return narrow(); }
    template<class Front, class Guest = nb::NoGuest, class Small = std::nullptr_t>
    void forcesBehind(const Front& front, cudaStream_t stream, const State& st, const Step& k, const Guest& guest = {}, const Small& small = nullptr)
    {
        constexpr bool between = !std::is_same_v<Small, std::nullptr_t>;
        const int  mode = modeOf(k);
        const auto here = [&st](auto a) {
            a.p = st.p, a.box = st.box, a.f = st.f, a.vir6 = st.acc->sums.virialForces, a.energy = st.acc->energy, a.flags = &st.acc->flags;
            return a;
        };
        const auto all = [&](int kind, const nb::Args& a, const uint32_t* mask, int n, int split) {
            nb::DirectArgs d;
            d.of = here(a), d.mask = mask, d.n = n, d.split = split;
            const auto kernel = nb::directFor(kind, mode);
            kernel<<<(n + 31) / 32 * split, nb::kThreads, nb::kDirectShared, stream>>>(d);
        };
        const auto listed = [&](int kind, const nb::Args& a, std::size_t shared) {
            const auto kernel = nb::kernelFor(kind, mode);
            kernel<<<a.nBricks, nb::threadsOf(mode, kind), shared, stream>>>(here(a));
        };
        const auto divided = [&]() {
            const auto kernel = nb::dividedFor(kindQ_, mode);
            kernel<<<listBlocks_, nb::threadsOf(mode, kindQ_), sharedQ_, stream>>>(here(q_), division_);
        };
        if (between && ((mode != nb::Force && !inPieces(k)) || (kindQ_ == nb::Field && nQ_ > 0 && !inPieces(k)))) throw std::runtime_error("pairs: small work in the wrong step");
        if constexpr (!std::is_same_v<Front, nb::NoGuest>)
        {
            if (mode != nb::Force || !canCarry()) throw std::runtime_error("pairs: other work in front of the wrong forces");
            const auto go = [&](auto* kernel, const auto& a, int n, std::size_t shared) {
                const std::size_t bytes = std::max(shared, front.shared());
                if (bytes > behind_)
                {
                    cudaFuncAttributes now{};
                    check(cudaFuncGetAttributes(&now, kernel));
                    if (std::size_t(now.maxDynamicSharedSizeBytes) < bytes) check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
                    behind_ = bytes;
                }
                kernel<<<n + front.blocks(), nb::kThreads, bytes, stream>>>(a, front);
            };
            nb::DirectArgs d;
            if (!beads_) d.of = here(lj_), d.mask = allBeads_, d.n = st.n, d.split = 1, go(nb::directBehindKernel<nb::Lj, Front>, d, (st.n + 31) / 32, nb::kDirectShared);
            else go(nb::pairBehindKernel<nb::Lj, Front>, here(lj_), lj_.nBricks, sharedLj_);
        }
        else if (beads_) listed(kind_, lj_, sharedLj_);
        else all(kind_, lj_, allBeads_, st.n, 1);
        if constexpr (between) small();
        if (nQ_ > 0 && (charges_ || !(between && inPieces(k))))
        {
            const auto with = [&](const auto& g) {
                using G         = std::decay_t<decltype(g)>;
                constexpr int K = nb::Ewald;
                if (kindQ_ != K || mode != nb::Force) throw std::runtime_error("pairs: a guest in the wrong step");
                nb::DirectArgs d;
                if (charges_) nb::dividedGuestKernel<K, G><<<listBlocks_ + g.blocks(), nb::kThreads, std::max(sharedQ_, g.shared()), stream>>>(here(q_), division_, g);
                else
                {
                    d.of = here(q_), d.mask = allCharges_, d.n = nQ_, d.split = split_;
                    nb::directGuestKernel<K, G><<<chargeBlocks() + g.blocks(), nb::kThreads, std::max(nb::kDirectShared, g.shared()), stream>>>(d, g);
                }
            };
            if constexpr (!std::is_same_v<Guest, nb::NoGuest>) with(guest);
            else if (charges_ && listBlocks_ > q_.nBricks) divided();
            else if (charges_) listed(kindQ_, q_, sharedQ_);
            else all(kindQ_, q_, allCharges_, nQ_, split_);
            if (!between && (x_.n > 0 || mode == nb::Energy))
            {
                const auto kernel = nb::excludedFor(kindQ_, mode);
                kernel<<<std::max(1, (x_.n + nb::kExcludedBlock - 1) / nb::kExcludedBlock), nb::kExcludedBlock, 0, stream>>>(excluded(st));
            }
        }
        check(cudaGetLastError());
    }
    // ---- All pair forces in one launch, see togetherKernel. Not with a force switch, which would need more kernels, nor with lists and the wide table, see narrow().
    bool canGather(bool mesh) const { return nQ_ > 0 && narrow() && (kindQ_ == nb::Ewald) == mesh; }
    int  beadBlocks() const { return beads_ ? lj_.nBricks : (nBeads_ + 31) / 32; }
    nb::FieldGuest fieldGuest(const State& st) const // without a mesh
    {
        nb::FieldGuest g;
        g.k = excluded(st), g.n = (x_.n + nb::kThreads - 1) / nb::kThreads, g.others = beadBlocks() + chargeBlocks();
        return g;
    }
    // guest.place() has to count with beadBlocks() + chargeBlocks() blocks of others
    template<class Guest>
    void together(cudaStream_t stream, const State& st, const Step&, const Guest& guest) const
    {
        withKernel<Guest>([&](auto* kernel, const auto& beads, const auto& charges, std::size_t shared) {
            const auto here = [&st](auto a) {
                nb::Args& k = nb::argsOf(a);
                k.p = st.p, k.box = st.box, k.f = st.f, k.vir6 = st.acc->sums.virialForces, k.energy = st.acc->energy, k.flags = &st.acc->flags;
                return a;
            };
            kernel<<<beadBlocks() + chargeBlocks() + guest.blocks(), nb::kThreads, std::max(shared, guest.shared()), stream>>>(here(beads), here(charges), beadBlocks(), guest);
        });
        check(cudaGetLastError());
    }
    template<class Guest>
    void prepareTogether(const Guest& guest) const // once before
    {
        withKernel<Guest>([&](auto* kernel, const auto&, const auto&, std::size_t shared) {
            cudaFuncAttributes now{};
            check(cudaFuncGetAttributes(&now, kernel));
            const std::size_t bytes = std::max(shared, guest.shared());
            if (std::size_t(now.maxDynamicSharedSizeBytes) < bytes) check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
        });
    }

    const PairPlan& plan() const { return plan_; }
    std::size_t     bytes() const { return memory_.bytes() + (beads_ ? beads_->bytes() : 0) + (charges_ ? charges_->bytes() : 0); }
    std::string     path() const
    {
        const auto of = [](const lists::Layout& y, float r, int steps) {
            char t[160];
            std::snprintf(t, sizeof(t), "%d(%dx%d),r=%.3f,every=%d,slots=%d/%d,rows=%d,weight=%d,first=%d,threads=%d", y.nBricks, y.kx, y.ky, static_cast<double>(r), steps, y.slotStride, y.rawStride, y.groupRows,
                          y.other, y.first, y.threads);
            return std::string(t);
        };
        const bool  fast = lj_.nTypes <= nb::kFast; // all types in shared memory
        std::string s    = "pairs=table" + std::to_string(fast ? nb::kFast : lj_.nTypes) + (nb::switched(kind_) ? "+switch" : "") + (beads_ ? " bricks=" + of(plan_.beads, plan_.radius, plan_.renew) : std::string(" bricks=none")) + " search=" + std::to_string(plan_.search);
        if (nQ_ == 0) return s + " charges=none";
        s += " charges=" + std::to_string(nQ_) + (kindQ_ == nb::Ewald ? ",ewald" : ",field") + " chargebricks=";
        const int split = half_ || halfVirial_ ? std::max(split_, nb::HalfWork<>::partsFor(nQ_, halfRows_)) : split_; // the most of all kinds of steps
        if (!charges_) return s + (split > 1 ? "none split=" + std::to_string(split) : std::string("none"));
        // Blocks of a brick each round the force that they add: at most `parts` times.
        int parts = 1;
        for (unsigned long long more = division_.more; more; more >>= 8) ++parts;
        return s + of(plan_.charges, plan_.chargeRadius, plan_.renewCharges) + (parts > 1 ? ",blocks=" + std::to_string(listBlocks_) + ",parts=" + std::to_string(parts) : std::string());
    }
    std::vector<Limit> limits() const
    {
        int fill[kFills] = {};
        if (acc_) check(cudaMemcpy(fill, reinterpret_cast<const char*>(acc_) + offsetof(Accumulators, fill), sizeof(fill), cudaMemcpyDeviceToHost));
        std::vector<Limit> v;
        if (beads_)
            v = { { "beads of a leaf", fill[kFillColumns], lists::kLeaf }, { "slots of a brick", fill[kFillHalo], plan_.beads.slotStride },
                  { "rows of a group", fill[kFillRows], plan_.beads.groupRows }, { "groups of a brick", fill[kFillGroups], 64 } };
        if (charges_) v.push_back({ "slots of a charge brick", fill[kFillChargeHalo], plan_.charges.slotStride }), v.push_back({ "rows of a charge group", fill[kFillChargeRows], plan_.charges.groupRows });
        return v;
    }
    const lists::Builder* beads() const { return beads_.get(); } // for tests
    const lists::Builder* charges() const { return charges_.get(); }
    const int*            own() const { return own_; }

private:
    static void check(cudaError_t e)
    {
        if (e != cudaSuccess) throw std::runtime_error(std::string("pairs: ") + cudaGetErrorString(e));
    }
    static int blocks(int n) { return std::max(1, (n + kCopyBlock - 1) / kCopyBlock); }
    template<class Guest, class Go>
    void withKernel(const Go& go) const
    {
        constexpr int KQ = std::is_same_v<Guest, nb::FieldGuest> ? nb::Field : nb::Ewald;
        nb::DirectArgs all{ lj_, allBeads_, nBeads_, 1 }, few{ q_, allCharges_, nQ_, split_ };
        const auto with = [&](const auto& charges, std::size_t shared) {
            using C = std::decay_t<decltype(charges)>;
            if (!beads_) go(nb::togetherKernel<nb::Lj, KQ, nb::DirectArgs, C, Guest>, all, charges, std::max(shared, nb::kDirectShared)); // the table is in device memory anyway
            else go(nb::togetherKernel<nb::Lj, KQ, nb::Args, C, Guest>, lj_, charges, std::max(shared, sharedLj_));
        };
        if (charges_) with(nb::DividedArgs{ q_, division_ }, sharedQ_);
        else with(few, nb::kDirectShared);
    }
    static nb::Division divisionOf(const lists::Layout& y) // see Layout::launch
    {
        nb::Division d;
        for (std::size_t i = 1, blocks = 1, before = nb::Division::kMost; i < y.launch.size(); ++i)
        {
            if (y.launch[i] != y.launch[i - 1]) before = blocks, blocks = 1;
            else if (++blocks > before) throw std::runtime_error("pairs: a brick with more blocks than one in front of it, or with too many");
            else if (const int shift = 8 * static_cast<int>(blocks - 2); ((d.more >> shift) & 255) == 255) throw std::runtime_error("pairs: too many bricks with several blocks");
            else d.more += 1ull << shift;
        }
        return d;
    }
    nb::ExcludedArgs excluded(const State& st) const
    {
        nb::ExcludedArgs a = x_;
        a.p = st.p, a.box = st.box, a.f = st.f, a.vir6 = st.acc->sums.virialForces, a.energy = st.acc->energy, a.flags = &st.acc->flags, a.slotOfInput = st.slotOfInput;
        return a;
    }
    // Whether a step with `renew` also renews the lists of the charges: at a search step, and every PairPlan::renewCharges steps. A loop whose Step does not say so gets
    // new ones every time.
    template<typename S>
    static auto renewsCharges(const S& k, int) -> decltype(static_cast<bool>(k.renewCharges))
    {
        return k.search || k.renewCharges;
    }
    template<typename S>
    static bool renewsCharges(const S&, long)
    {
        return true;
    }
    template<typename T>
    T* array(std::size_t many)
    {
        return memory_.zeros<T>(many);
    }
    template<typename T>
    T* upload(const std::vector<T>& v)
    {
        return memory_.copy(v);
    }
    static void allow(int kind, std::size_t shared)
    {
        for (int m = 0; m < nb::kModes; ++m) check(cudaFuncSetAttribute(nb::kernelFor(kind, m), cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)));
    }
    static void allowDirect(int kind)
    {
        for (int m = 0; m < nb::kModes; ++m) check(cudaFuncSetAttribute(nb::directFor(kind, m), cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(nb::kDirectShared)));
    }
    // DirectArgs::mask: bit i of word [b][j] is set if 32 b + i and j are the same point or excluded, or if there is no such point.
    static std::vector<uint32_t> allBut(const std::vector<int>& start, const std::vector<int>& partner)
    {
        const std::size_t     n = start.size() - 1, groups = (n + 31) / 32;
        std::vector<uint32_t> mask(groups * n, 0u);
        for (std::size_t i = 0; i < n; ++i)
        {
            mask[i / 32 * n + i] |= 1u << (i & 31);
            for (int e = start[i]; e < start[i + 1]; ++e) mask[i / 32 * n + static_cast<std::size_t>(partner[static_cast<std::size_t>(e)])] |= 1u << (i & 31);
        }
        for (std::size_t j = 0; n % 32 != 0 && j < n; ++j) mask[(groups - 1) * n + j] |= ~0u << (n % 32);
        return mask;
    }
    static void fill(nb::Args& a, const lists::Builder& b)
    {
        const lists::Rows& k = b.k;
        a.bricks = k.desc, a.centers = k.center, a.haloIdx = k.haloIdx, a.meta = k.meta, a.words = k.words, a.haloStride = k.haloStride, a.slotStride = k.slotStride, a.nBricks = b.g.nBrick;
    }
    static lists::Report report(const State& st, const lists::Builder& b, bool charge)
    {
        lists::Report r;
        r.status = b.s.say.status; // tells more than the flags; read by nobody but tests
        r.flags = &st.acc->flags, r.fill = st.acc->fill, r.room = charge ? kRoomCharges : kRoomLists, r.box = kRoomBox;
        if (charge) r.halo = kFillChargeHalo, r.rows = kFillChargeRows;
        else r.leaf = kFillColumns, r.halo = kFillHalo, r.rows = kFillRows, r.groups = kFillGroups;
        return r;
    }

    PairPlan                        plan_;
    std::unique_ptr<lists::Builder> beads_, charges_;
    nb::Args                        lj_{}, q_{};
    nb::ExcludedArgs                x_{};
    nb::Division                    division_{};
    int                             kind_ = 0, kindQ_ = 0, nQ_ = 0, split_ = 1; // see DirectArgs::split
    int                             listBlocks_ = 0;                             // of the force kernel for the lists of the charges
    std::size_t                     sharedLj_ = 0, sharedQ_ = 0;
    int *                           beadOf_ = nullptr, *own_ = nullptr;
    float *                         chargeOfInput_ = nullptr, *chargeOfSlot_ = nullptr;
    uint4 *                         inputQ_ = nullptr, *pQ_ = nullptr;
    uint32_t *                      allBeads_ = nullptr, *allCharges_ = nullptr; // masks of the kernel for all pairs
    bool                            half_ = false, halfVirial_ = false; // Ewald without lists: each pair once, in pieces, see sumInPieces(). On plain steps, and on those with the virial
    int                             halfRows_ = 0;                      // pieces for a row of 32 charges, 0: as usual
    int                             nBeads_ = 0;
    std::size_t                     behind_ = 0; // shared memory that forcesBehind() has asked for
    const Accumulators*             acc_ = nullptr;
    lists::CardMemory               memory_;
};

} // namespace v79
} // namespace gmx5x
#endif // GMX5X_ATLAS_V79_PAIRS_CUH
