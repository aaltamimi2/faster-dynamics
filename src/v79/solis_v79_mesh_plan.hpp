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
constexpr double kGrowth      = 1.06;  // ... also when the box is so much larger. The loop makes a new plan when it has grown by 5 %
constexpr double kStep        = 1.02;  // The waves are chosen for edges that are powers of this number (in nm), so the plan stays the same if the box breathes
constexpr double kShare       = 0.45;  // cutoff / smallest height of the box, at most
constexpr double kFirstShare  = 0.43;  // the same for the box of the run input: a box that breathes by a few percent then keeps its cutoff
constexpr double kLongShare   = 0.40;  // the same for lists with cutoffs above 3.4 nm, which only save time. All pairs without lists may go up to kFirstShare: there a longer cutoff costs nothing
constexpr double kLongRadius  = 3.4, kLongestRadius = 7.4; // nm
constexpr int    kMostDirect  = 2300;  // charges; a block of the direct sum holds all of them in shared memory, with 96 KB up to 2,340 (WaveGuest). With more charges the mesh is faster anyway
constexpr int    kMostAlong   = 12;    // a column of waves in the kernel of the direct sum goes so far up and down from its middle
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
inline Box    boxOfWaves(const ChargePlan& p, const Tilt& tilt)
{
    Box b;
    b.tilt = tilt;
    for (size_t d = 0; d < 3; ++d) b.edge[d] = edgeOfClass(p.mesh[d]);
    return b;
}

// Time per step, only to compare the ways with each other: what they have in common is left out. m charges. In us of a Tesla V100 with its 80 multiprocessors. Up to 2,400
// charges the numbers come from 109 whole steps of eight boxes, 54 on a V100 and 55 on an RTX 4000 SFF Ada with 48 multiprocessors (2026-12-26). A fit to each card alone is good to
// 2 and 3 %. With the numbers here, which serve both, all boxes take the fastest way that their lists can hold, on both cards. In larger boxes the pairs in the lists and the
// points of the mesh decide: their ratio has fitted 74 times on an RTX 4070 and finds the best cutoff of 157,000 beads on the V100 as well.
// Launches take the same time on every card of a kind, the work is shared by the multiprocessors. Since sm_86 launches are twice as fast, and so is most of the work, but not the
// direct sum: hence the factors.
struct Share
{
    double work = 1.0, waves = 1.0, blocks = 1.0; // of pairs and mesh, of the waves, and of what a block of waves costs whatever is in it
    double sharedBytes = 98304.0;
};
inline Share shareOf(const Card& card)
{
    const double work  = 80.0 / std::max(card.sms, 1);
    const bool   newer = card.arch >= 86;
    return { work * (newer ? 1.1 : 1.0), work * (newer ? 2.3 : 1.0), work * (newer ? 1.5 : 1.0), card.sharedBytes > 0 ? double(card.sharedBytes) : 98304.0 };
}
// Partners of a charge within rc, counted from both sides. Charges sit in aggregates and on surfaces, so about twice as dense as on average.
inline double partnersOf(double m, double rc, double volume) { return std::min(0.5 * m, 2.0 * m * (4.0 / 3.0) * kPi * rc * rc * rc / volume); }
inline double pairTime(double m, double rc, double volume, const Share& c) // lists. Few charges leave most places in the bricks empty: that is the constant. ATLAS: above 170 partners in the inner list a pair takes twice as long
{
    return 10.5 + c.work * 9.0e-6 * m * partnersOf(m, rc, volume) * (partnersOf(m, rc + 0.25, volume) > 170.0 ? 2.0 : 1.0);
}
inline double allPairsTime(double m, const Share& c) { return c.work * 8.9e-6 * m * m; } // without lists the cutoff costs nothing
constexpr double kBesideWaves = 1.45; // so much more time all pairs take in the launch that also does the direct sum
// A plane has to fit into the 96 KB of shared memory that all cards but the T4 have, otherwise beams do the work, with two launches more.
inline double meshTime(double m, const std::array<int, 3>& n, const Share& c)
{
    const double points = double(n[0]) * n[1] * n[2];
    const bool   planes = 8 * (n[1] * (n[2] / 2 + 4) + n[1] + n[2] + n[2] / 4) <= 97000;
    return planes ? 20.0 + c.work * 6.2e-5 * points : 26.4 + c.work * (0.0012 * m + (points > 1e7 ? 17.2e-5 : 10.3e-5) * points); // above 1e7 points the cache is too small
}
// The direct sum. A block has all charges and some units of waves in its shared memory, and at the end it adds a force to every charge. With many charges few units have room, and
// then these additions cost more than the waves.
constexpr int kWaveHead = 805; // places of 16 bytes in front of the charges, see WaveGuest
inline double unitsAtOnce(double m, double sharedBytes)
{
    return std::min(6.0, std::max(1.0, std::floor(((sharedBytes - 1024.0 - 16.0 * kWaveHead) / std::max(m, 1.0) - 28.0) / 8.0))); // more than six gain nothing
}
inline double directTime(double m, double waves, const Share& c) { return m * waves * (c.waves * 1.6e-6 + c.blocks * 8.2e-6 / unitsAtOnce(m, c.sharedBytes)); }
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
    // The longest cutoff with lists and without them. A wish holds for both
    const double listed = wish.rc > 0.0 ? wish.rc : std::max(radii.front(), kLongShare * height), all = wish.rc > 0.0 ? wish.rc : std::min(kLongestRadius, kFirstShare * height);
    if (all > radii.front() + 0.05) radii.push_back(all);
    for (double rc : radii)
    {
        const double beta = kBetaRc / rc;
        const auto   mesh = meshFor(box, beta);
        for (const bool lists : { true, false })
        {
            if (lists ? n <= kAllPairsBeads || m <= kAllPairsCharges || rc > listed + 1e-9 : m > kMostAllPairs) continue;
            const double pairs = lists ? pairTime(m, rc, volume, share) : allPairsTime(m, share);
            if (wish.method != 2 && mesh[0] && mesh[1] && mesh[2])
                found.push_back({ false, lists, rc, pairs + meshTime(m, mesh, share) });
            if (wish.method != 1 && m <= kMostDirect)
                found.push_back({ true, lists, rc, pairs * (lists ? 1.0 : kBesideWaves) + directTime(m, wavesFor(beta, volume), share) });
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
                if (w.rc > (ewald::kShare + 1e-6) * height || !possible || ((w.lists || askAll) && !fits(w.rc))) continue;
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

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_SOLIS_V79_MESH_PLAN_HPP
