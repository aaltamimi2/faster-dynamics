// CG-V79: how the Ewald sum is split (SOLIS). Host C++17 without CUDA.
//
// Pairs within a cutoff rc get erfc(beta r) / r, the rest is a smooth sum over waves: on a mesh, or directly if there are few charges. Neither the forces nor
// the energy depend on rc as long as beta rc stays the same, so rc is free, and the box and the charges decide which one is fastest. The settings are those of
// V78: beta rc = 3.42, splines of order 6 with beta times the mesh spacing 0.285, for the direct sum all waves up to |m| = 1.125 beta. The errors of the
// forces are then about 1e-6 of their size. With stock's usual settings (rcoulomb 1.1, rtol 1e-5, order 4, 0.12 nm) they are more than a hundred times as
// large: tests/v79/solis_mesh_test.cu measures both.
//
// The answer depends on the run input and on the kind of card, see shareOf(): with few multiprocessors the mesh is faster where a large card takes the direct sum. A restart on
// another card may go on with another cutoff, which changes the forces by about 1e-6 of their size. The positions of the moment only decide whether the lists can hold a
// cutoff. So a run keeps its cutoff as long as possible.
#ifndef GMX5X_SOLIS_V79_MESH_PLAN_HPP
#define GMX5X_SOLIS_V79_MESH_PLAN_HPP

#include "orion_v79_system.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace gmx5x
{
namespace v79
{
namespace ewald
{

constexpr double kPi          = 3.14159265358979323846;
constexpr int    kOrder       = 6;
constexpr int    kLeastMesh   = 16, kMostMesh = 512, kMostMeshZ = 384; // points along a and b, and along c: a block of a T4 holds enough rows of this length
constexpr double kBetaRc      = 3.42;
constexpr double kBetaSpacing = 0.285; // of the mesh points along the box vectors
constexpr double kWavesOfBeta = 1.125; // the direct sum has all waves up to this times beta ...
constexpr double kGrowth      = 1.03;  // ... also when the box is so much larger. The loop asks chargesHold() when it has grown by growthOf()
constexpr double kStep        = 1.01;  // The waves are chosen for edges that are powers of this number (in nm), so the plan stays the same if the box breathes
constexpr double kWaste       = 1.12;  // A plan with so many times the waves that the box of now would get is given up
constexpr double kShare       = 0.45;  // cutoff / smallest height of the box, at most, if the charges have lists
constexpr double kFirstShare  = 0.43;  // the same for the box of the run input: a box that breathes by a few percent then keeps its cutoff
constexpr double kLongShare   = 0.40;  // the same for lists with cutoffs above 3.4 nm, which only save time
constexpr double kAllShare    = 0.485, kFirstAllShare = 0.475; // Without lists a longer cutoff costs nothing and saves waves or points of the mesh. The box may shrink by 2 % until the loop asks: still below one half, so no pair has two images within the cutoff
constexpr double kLongRadius  = 3.4, kLongestRadius = 7.4; // nm, with lists
constexpr int    kMostDirect  = 2300;  // charges; a block of the direct sum holds all of them in shared memory, with 96 KB up to 2,340 (WaveGuest). With more charges the mesh is faster anyway
constexpr int    kMostAlong   = 8;     // a column of waves goes so far up and down from its middle. Along the smallest height a box with the longest cutoff needs no more
// ATLAS's kernel for all pairs of charges without lists (planPairs): it always takes systems of up to so many beads or charges, and it can take so many charges.
constexpr int    kAllPairsBeads = 1024, kAllPairsCharges = 384, kMostAllPairs = 16384;

// For tests and timings: GMX5X_EWALD=mesh|direct, GMX5X_EWALD_RC=cutoff in nm. GMX5X_CHARGES and GMX5X_PAIRS belong to ATLAS's planPairs(), which also checks them
struct Wish
{
    int    method = 0; // 1: mesh, 2: direct sum
    double rc     = 0.0;
    bool   charges = false, pairs = false; // =bricks: lists, even where all pairs without lists are the better way
    bool   listsOnly(int beads) const { return charges && (pairs || beads > kAllPairsBeads); }
    static Wish fromEnvironment()
    {
        Wish        w;
        const char* m = std::getenv("GMX5X_EWALD");
        const char* r = std::getenv("GMX5X_EWALD_RC");
        const auto  bricks = [](const char* name) { const char* v = std::getenv(name); return v && !std::strcmp(v, "bricks"); };
        w.charges = bricks("GMX5X_CHARGES"), w.pairs = bricks("GMX5X_PAIRS");
        if (m && *m)
        {
            w.method = !std::strcmp(m, "mesh") ? 1 : !std::strcmp(m, "direct") ? 2 : 0;
            demand(w.method != 0, "ewald", std::string("GMX5X_EWALD must be mesh or direct, not ") + m);
        }
        if (r && *r)
        {
            w.rc = std::atof(r);
            demand(w.rc > 0.0, "ewald", std::string("GMX5X_EWALD_RC must be a cutoff in nm, not ") + r);
        }
        return w;
    }
    static Wish cutoff(double rc) // for pair forces that have only this one
    {
        Wish w = fromEnvironment();
        w.rc   = rc;
        return w;
    }
};

inline std::array<double, 3> lengths(const Box& b) // of the box vectors a, b, c
{
    const auto m = b.matrix();
    return { m[0][0], std::hypot(m[1][0], m[1][1]), std::sqrt(m[2][0] * m[2][0] + m[2][1] * m[2][1] + m[2][2] * m[2][2]) };
}
inline double smallestHeight(const Box& b)
{
    const auto h = b.heights();
    return std::min({ h[0], h[1], h[2] });
}
// The next mesh size that the transforms like: even, no factors but 2, 3, 5 and 7. 0: too many points
inline int meshSize(double least, int most)
{
    if (!(least > 0.0 && least <= most)) return 0;
    for (int n = std::max(kLeastMesh, int(std::ceil(least))); n <= most; ++n)
    {
        int rest = n;
        for (int r : { 2, 3, 5, 7 })
            while (rest % r == 0) rest /= r;
        if (n % 2 == 0 && n % 49 != 0 && rest == 1) return n;
    }
    return 0;
}
inline std::array<int, 3> meshFor(const Box& b, double beta)
{
    const auto l = lengths(b);
    return { meshSize(l[0] * beta / kBetaSpacing, kMostMesh), meshSize(l[1] * beta / kBetaSpacing, kMostMesh), meshSize(l[2] * beta / kBetaSpacing, kMostMeshZ) };
}

// ChargePlan::mesh of a direct sum: the edges of the box, rounded up to a power of kStep
inline int    sizeClass(double edge) { return int(std::ceil(std::log(edge) / std::log(kStep) - 1e-6)); }
inline double edgeOfClass(int k) { return std::pow(kStep, k); }
// So much may the heights of the box grow from where its plan was made or kept last, then the loop has to ask again. A margin of half a percent is left for the steps until it looks at the box
inline double growthOf(const ChargePlan& p) { return p.form == Coulomb::Ewald && p.direct ? kGrowth - 0.005 : 1.05; }
inline Box    boxOfWaves(const ChargePlan& p, const Tilt& tilt)
{
    Box b;
    b.tilt = tilt;
    for (size_t d = 0; d < 3; ++d) b.edge[d] = edgeOfClass(p.mesh[d]);
    return b;
}

// Time per step, only to compare the ways with each other: what they have in common is left out. m charges. In us of a Tesla V100 with its 80 multiprocessors. The numbers for the
// lists, for all pairs beside a mesh and for the mesh come from 109 whole steps of eight boxes with up to 2,400 charges, 54 on a V100 and 55 on an RTX 4000 SFF Ada with 48 multiprocessors
// (2026-12-26). In larger boxes the pairs in the lists and the points of the mesh decide: their ratio has fitted 74 times on an RTX 4070 and finds the best cutoff of 157,000 beads on the V100 as well.
// Launches take the same time on every card of a kind, the work is shared by the multiprocessors. Since sm_86 launches are twice as fast, and so is most of the work: the factor is for the rest.
struct Share
{
    double work = 1.0;
};
inline Share shareOf(const Card& card)
{
    return { 80.0 / std::max(card.sms, 1) * (card.arch >= 86 ? 1.1 : 1.0) };
}
// Partners of a charge within rc, counted from both sides. Charges sit in aggregates and on surfaces, so about twice as dense as on average.
inline double partnersOf(double m, double rc, double volume) { return std::min(0.5 * m, 2.0 * m * (4.0 / 3.0) * kPi * rc * rc * rc / volume); }
inline double pairTime(double m, double rc, double volume, const Share& c) // lists. Few charges leave most places in the bricks empty: that is the constant. ATLAS: above 170 partners in the inner list a pair takes twice as long
{
    return 10.5 + c.work * 9.0e-6 * m * partnersOf(m, rc, volume) * (partnersOf(m, rc + 0.25, volume) > 170.0 ? 2.0 : 1.0);
}
inline double allPairsTime(double m, const Share& c) { return c.work * 8.9e-6 * m * m; } // without lists the cutoff costs nothing
// A plane has to fit into the 96 KB of shared memory that all cards but the T4 have, otherwise beams do the work, with two launches more.
inline double meshTime(double m, const std::array<int, 3>& n, const Share& c)
{
    const double points = double(n[0]) * n[1] * n[2];
    const bool   planes = 8 * (n[1] * (n[2] / 2 + 4) + n[1] + n[2] + n[2] / 4) <= 97000;
    return planes ? 20.0 + c.work * 6.2e-5 * points : 26.4 + c.work * (0.0012 * m + (points > 1e7 ? 17.2e-5 : 10.3e-5) * points); // above 1e7 points the cache is too small
}
// The direct sum rides in the launch of the bonded terms as pieces of 128 threads (WaveWork), and all pairs without lists come along, each calculated once (HalfWork). These two numbers are
// only counted from the instructions so far, not timed.
inline double halfPairsTime(double m, const Share& c) { return c.work * 5.5e-6 * m * m; }
inline double wavesTime(double m, double waves, const Share& c) { return c.work * 2.4e-6 * m * waves; }
inline double wavesFor(double beta, double volume) // half of all, the others are their mirror images
{
    const double most = kWavesOfBeta * beta * kGrowth;
    return 2.0 / 3.0 * kPi * most * most * most * volume;
}

struct Way
{
    bool   direct = false, lists = true; // lists: the cutoff has to fit into the lists of the charges
    double rc = 0.0, time = 0.0;
};
// All ways for a box with n beads and m charges, the fastest first
inline std::vector<Way> ways(double n, double m, const Box& box, const Share& share, const Wish& wish)
{
    std::vector<Way> found;
    const double     height = smallestHeight(box), volume = box.volume();
    std::vector<double> radii;
    if (wish.rc > 0.0) radii.push_back(wish.rc);
    else
    {
        const double most = std::min(kLongRadius, kFirstShare * height);
        radii.push_back(most);
        for (int i = 8; 0.1 * i < most - 0.04; ++i) radii.push_back(0.1 * i);
        for (int i = 35; 0.1 * i < std::min(kLongestRadius + 0.05, kLongShare * height); ++i) radii.push_back(0.1 * i);
    }
    // Longer ones for all pairs without lists; the shorter ones among them are for a box that has shrunk
    const size_t both = radii.size();
    if (wish.rc <= 0.0)
        for (double rc = kFirstAllShare * height; rc > radii.front() && rc > 0.5 * kFirstAllShare * height; rc *= 0.98) radii.push_back(rc);
    for (size_t i = 0; i < radii.size(); ++i)
    {
        const double rc = radii[i], beta = kBetaRc / rc;
        const auto   mesh = meshFor(box, beta);
        for (const bool lists : { true, false })
        {
            if (lists ? n <= kAllPairsBeads || m <= kAllPairsCharges || i >= both : m > kMostAllPairs) continue;
            const double pairs = lists ? pairTime(m, rc, volume, share) : allPairsTime(m, share);
            if (wish.method != 2 && mesh[0] && mesh[1] && mesh[2])
                found.push_back({ false, lists, rc, pairs + meshTime(m, mesh, share) });
            if (wish.method != 1 && m <= kMostDirect)
                found.push_back({ true, lists, rc, (lists ? pairs : halfPairsTime(m, share)) + wavesTime(m, wavesFor(beta, volume), share) });
        }
    }
    std::stable_sort(found.begin(), found.end(), [](const Way& a, const Way& b) { return a.time < b.time; });
    return found;
}

} // namespace ewald

// fits(rc): can the lists of the charges take this cutoff at the positions of `now`? That is chargesFit() of ATLAS. It isn't asked where all pairs without
// lists are the better way, nor up to 16,384 charges if no cutoff fits. With GMX5X_CHARGES=bricks it is asked for every way, as each one gets lists then: all pairs without
// lists allow cutoffs that no list can take. If none fits, the first way it is, as without the switch, and planPairs() says what is wrong.
template<class Fits>
ChargePlan planCharges(const System& s, const Frame& now, Fits&& fits, const Card& card, const ewald::Wish& wish = ewald::Wish::fromEnvironment())
{
    ChargePlan p;
    p.form = s.el.form;
    p.rc   = s.el.rc;
    if (p.form != Coulomb::Ewald) return p;
    const double m = double(std::count_if(s.charge.begin(), s.charge.end(), [](float q) { return q != 0.0f; }));
    const double height = ewald::smallestHeight(now.box);
    // The order of the ways comes from the box of the run input. If that has changed so much that none of them is possible any more, from the box of now.
    for (const bool askAll : { wish.listsOnly(s.size()), false })
    {
        for (const Box& box : { s.box, now.box })
        {
            for (const ewald::Way& w : ewald::ways(double(s.size()), m, box, ewald::shareOf(card), wish))
            {
                const double beta = ewald::kBetaRc / w.rc;
                auto         mesh = ewald::meshFor(now.box, beta);
                if (w.direct) for (size_t d = 0; d < 3; ++d) mesh[d] = ewald::sizeClass(now.box.edge[d]);
                const bool possible = w.direct || (mesh[0] && mesh[1] && mesh[2]);
                const bool lists    = w.lists || askAll;
                if (w.rc > ((lists ? ewald::kShare : ewald::kAllShare) + 1e-6) * height || !possible || (lists && !fits(w.rc))) continue;
                p.direct = w.direct;
                p.rc     = w.rc;
                p.beta   = beta;
                p.mesh   = mesh;
                p.order  = w.direct ? 0 : ewald::kOrder;
                return p;
            }
        }
    }
    throw NoRoom("the Ewald sum of " + std::to_string(int(m)) + " charges: no cutoff between 0.8 nm and " + std::to_string(ewald::kShare * height)
                 + " nm fits into the lists of the charges and a mesh of at most 512 x 512 x 384 points");
}
// Do the waves or the mesh of a plan reach far enough in this box? The parts of a wave go with 1 / edge, and the spacing of the mesh with the lengths of the box vectors. The heights of a tilted
// box whose edges change by themselves say nothing about either, so the loop asks this, too, whenever it looks at the box.
inline bool chargesReach(const ChargePlan& p, const Box& box)
{
    if (p.form != Coulomb::Ewald) return true;
    const auto   length = ewald::lengths(box);
    const double growth = ewald::growthOf(p);
    for (size_t d = 0; d < 3; ++d)
        if (!(p.direct ? box.edge[d] <= ewald::edgeOfClass(p.mesh[d]) * growth : length[d] * p.beta <= ewald::kBetaSpacing * p.mesh[d] * growth)) return false;
    return true;
}
// The box has left the range that the loop watches, see growthOf(). May the run go on with the plan that it has? Then the same waves or the same mesh stay, and the range counts from this box.
template<class Fits>
bool chargesHold(const System& s, const Frame& now, const ChargePlan& p, Fits&& fits, const Card& card, const ewald::Wish& wish = ewald::Wish::fromEnvironment())
{
    ChargePlan q = planCharges(s, now, fits, card, wish);
    if (p.form == Coulomb::Ewald && p.direct && q.direct)
    {
        // Enough waves until the next question, and not many more than needed
        double more = 1.0;
        for (size_t d = 0; d < 3; ++d)
        {
            const double edge = ewald::edgeOfClass(p.mesh[d]);
            if (now.box.edge[d] * ewald::growthOf(p) > edge * ewald::kGrowth) return false;
            more *= edge / ewald::edgeOfClass(q.mesh[d]);
        }
        if (more > ewald::kWaste) return false;
        q.mesh = p.mesh;
    }
    return q == p;
}

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_SOLIS_V79_MESH_PLAN_HPP
