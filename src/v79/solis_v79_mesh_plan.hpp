// CG-V79: how the Ewald sum is split (SOLIS). Host C++17 without CUDA.
//
// Pairs within a cutoff rc get erfc(beta r) / r, the rest is a smooth sum over waves: on a mesh, or directly if there are few charges. Neither the forces nor
// the energy depend on rc as long as beta rc stays the same, so rc is free, and the box and the charges decide which one is fastest. The settings are those of
// V78: beta rc = 3.42, splines of order 6 with beta times the mesh spacing 0.285, for the direct sum all waves up to |m| = 1.125 beta. The errors of the
// forces are then about 1e-6 of their size. With stock's usual settings (rcoulomb 1.1, rtol 1e-5, order 4, 0.12 nm) they are more than a hundred times as
// large: tests/v79/solis_mesh_test.cu measures both.
//
// The answer doesn't depend on the card, because cutoff and mesh are part of the physics and a restart may run on another card. Which cutoff would be fastest
// follows from the run input alone; the positions of the moment only decide whether the lists can hold it. So a run keeps its cutoff as long as possible.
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
constexpr double kLongShare   = 0.40;  // the same for cutoffs above 3.4 nm, which only save time
constexpr double kLongRadius  = 3.4, kLongestRadius = 7.4; // nm
constexpr int    kMostDirect  = 3000;  // charges; a block of the direct sum holds all of them in shared memory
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

// Time per step in us, only to compare the ways with each other: the launch of the pair forces itself is left out. m charges.
// Partners of a charge within rc, counted from both sides. Charges sit in aggregates and on surfaces, so about twice as dense as on average.
inline double partnersOf(double m, double rc, double volume) { return std::min(0.5 * m, 2.0 * m * (4.0 / 3.0) * kPi * rc * rc * rc / volume); }
inline double pairTime(double m, double rc, double volume) // ATLAS: above 170 partners in the inner list a pair takes twice as long
{
    return 3.75e-6 * m * partnersOf(m, rc, volume) * (partnersOf(m, rc + 0.25, volume) > 170.0 ? 2.0 : 1.0);
}
// All pairs without lists: the cutoff costs nothing. ATLAS: 32 charges per block, 2500 + 7.5 m cycles; here for a card with 64 multiprocessors at 2.2 GHz
inline double allPairsTime(double m) { return std::max(1.0, m / 2048.0) * (2500.0 + 7.5 * m) / 2200.0; }
// Mesh and direct sum: solis_mesh_bench on an RTX 4070 (46 multiprocessors at 2.85 GHz, together as fast as 60 at 2.2 GHz), 2026-12-25. Most of the 74 times
// are met within 15 %. A plane has to fit into the 96 KB of shared memory that all cards but the T4 have, otherwise beams do the work, with two launches more.
inline double meshTime(double m, const std::array<int, 3>& n)
{
    const double points = double(n[0]) * n[1] * n[2];
    const bool   planes = 8 * (n[1] * (n[2] / 2 + 4) + n[1] + n[2] + n[2] / 4) <= 97000;
    return planes ? 10.5 + 0.0011 * m + 2.6e-5 * points : 16.0 + 0.0016 * m + (points > 1e7 ? 7.2e-5 : 4.3e-5) * points; // above 1e7 points the cache is too small
}
inline double directTime(double m, double waves) { return 3.2 + 5.3e-4 * waves + m * (0.0055 + 3.4e-6 * waves); }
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
inline std::vector<Way> ways(double n, double m, const Box& box, const Wish& wish)
{
    std::vector<Way> all;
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
    for (double rc : radii)
    {
        const double beta = kBetaRc / rc;
        const auto   mesh = meshFor(box, beta);
        for (const bool lists : { true, false })
        {
            if (lists ? n <= kAllPairsBeads || m <= kAllPairsCharges : m > kMostAllPairs) continue;
            const double pairs = lists ? pairTime(m, rc, volume) : allPairsTime(m);
            if (wish.method != 2 && mesh[0] && mesh[1] && mesh[2])
                all.push_back({ false, lists, rc, pairs + meshTime(m, mesh) });
            if (wish.method != 1 && m <= kMostDirect)
                all.push_back({ true, lists, rc, pairs + directTime(m, wavesFor(beta, volume)) });
        }
    }
    std::stable_sort(all.begin(), all.end(), [](const Way& a, const Way& b) { return a.time < b.time; });
    return all;
}

} // namespace ewald

// fits(rc): can the lists of the charges take this cutoff at the positions of `now`? That is chargesFit() of ATLAS. It isn't asked where all pairs without
// lists are the better way, nor up to 16,384 charges if no cutoff fits. With GMX5X_CHARGES=bricks it is asked for every way, as each one gets lists then: all pairs without
// lists allow cutoffs that no list can take. If none fits, the first way it is, as without the switch, and planPairs() says what is wrong.
template<class Fits>
ChargePlan planCharges(const System& s, const Frame& now, Fits&& fits, const ewald::Wish& wish = ewald::Wish::fromEnvironment())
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
            for (const ewald::Way& w : ewald::ways(double(s.size()), m, box, wish))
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
