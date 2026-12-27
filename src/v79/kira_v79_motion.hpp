// CG-V79: who moves which bead (KIRA). Plans for bonded terms, constraints and virtual sites, plain C++17. The kernels are in kira_v79_{terms,sites,update}.cuh.
//
// Beads that hang together by bonded terms, by constraints or as parents of virtual sites are moved by one block of the update, which does everything for them: bonded
// forces, forces of the sites to their parents, leap-frog, LINCS, new places of the sites. Such terms and sites "ride", and an ordinary step needs no launch for them.
// A block has 256 threads and room for 512 beads with a mass and 256 sites. Constraints that share beads have to fit into one warp: up to 32 of them, and 32 beads.
// If a whole molecule is too much, the parts that constraints and sites tie together are tried one by one, and its terms get a launch of their own; then the
// constraints without their sites. What is left are networks of more than 32 coupled constraints. They are cut into patches for a launch in front of the update.
// Restraints of positions ride with the beads that they hold. A bead that nothing else ties gets a place in a block for that.
// Few terms don't ride if there is a launch for terms anyway, see the second planMotion().
// Pull forces ride as well if the plan is simple and all pulled beads have a place in a block, see ridingPull(). For that, pulled beads that hang together with nothing get a place, too.
//
// For tests: GMX5X_CONSTRAINT_PATCH=N (8 to 512) makes patches of N constraints, sends networks of more than N / 2 there, and gives no block more than 4 N beads;
// GMX5X_SITES=apart lets no molecule with sites ride, GMX5X_TERMS=apart no bonded term, GMX5X_TERMS=ride all that can,
// GMX5X_RESTRAINTS=apart no restraint.
#ifndef GMX5X_KIRA_V79_MOTION_HPP
#define GMX5X_KIRA_V79_MOTION_HPP

#include "kira_v79_physics.hpp"
#include "kira_v79_pull.hpp"
#include "solis_v79_mesh_plan.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <numeric>
#include <string>
#include <tuple>

namespace gmx5x
{
namespace v79
{
namespace kira
{

constexpr int kUpdateBlock = 256, kNetworkBlock = 512;               // threads of a block
constexpr int kPlaces = 2 * kUpdateBlock, kAllPlaces = 3 * kUpdateBlock; // of an update block: two beads with a mass for each thread, then a virtual site
constexpr int kCouplingPlaces = 4;                                   // of a patch in shared memory, per thread
constexpr int kMaxBeadConstraints = 12;
constexpr int kLaneCouplings = 6, kLaneEntries = 10;                 // in a warp: of a constraint with others, of a bead with constraints
constexpr int kMostBundles = 64;                                     // bonded terms of a block, 32 of one kind each
constexpr int kFewHeld = 32, kMostHeld = 3 * kUpdateBlock;            // lanes of constraints plus virtual sites of an update block: where few are faster, and no limit
constexpr int kFewHeldFrom = 76;                                       // multiprocessors of the smallest card where few are faster, see fewHeld()
constexpr int kFewBundles = 256;                                     // of a system: so many have a warp each at the same time on every card
constexpr int kFewBesideMesh = 512;                                  // the same where besideMesh() or besidePieces() says yes: measured with up to 400
constexpr float kBlockForce = 1048576.0f;                            // blocks add forces as integers of 2^-11 kJ/(mol nm), so a sum reaches to 2^20

// ------------------------------------------------------------------------------------------------------- bonded terms
struct TermBundle // of the launch: rows of one kind for one warp
{
    int kind, beads, energy, count, first;
};
struct alignas(16) TermRow // of a term that rides
{
    uint16_t a[4]; // places of its beads in the block, the first one + 1024 * kind
    float    p[6]; // its numbers; of a pair: c6, c12 and the product of the charges
};
struct alignas(8) ShortRow // the same in 8 bytes, with the numbers in a table
{
    uint32_t first, last; // 10 bits for each place: three of them; the fourth, then 6 bits for the kind and 16 for the numbers
};
struct alignas(16) TermNumbers
{
    float p[6], none[2];
};
constexpr int     kNoTerm = 63; // kind of a lane that has none
constexpr TermRow kEmptyRow{ { uint16_t(kNoTerm << 10), 0, 0, 0 }, { 0, 0, 0, 0, 0, 0 } };
static_assert(kKinds <= kNoTerm && kAllPlaces <= 1024, "6 and 10 bits");
inline float pairCharge(const System& s, Kind k, const Term& t) // epsfac fudge qi qj of a pair, 0 for other terms
{
    if (k != Kind::Pair14 && k != Kind::Pair14Charges) return 0.0f;
    const auto& q = s.types[std::size_t(t.type)].p;
    const auto  c = [&](int a) { return s.charge.empty() ? 0.0 : double(s.charge[std::size_t(t.a[std::size_t(a)])]); };
    return float(k == Kind::Pair14 ? s.el.epsfac * s.el.fudgeQQ * c(0) * c(1) : s.el.epsfac * double(q[0]) * double(q[1]) * double(q[2]));
}
inline TermRow termRow(const System& s, Kind k, const Term& t) // without the places of its beads
{
    const auto& q = s.types[std::size_t(t.type)].p;
    const auto  c = std::size_t(k == Kind::Pair14Charges ? 3 : 0); // behind fqq, qi, qj
    TermRow     r{ { uint16_t(int(k) << 10), 0, 0, 0 }, { q[c], q[c + 1], q[2], q[3], q[4], q[5] } };
    if (k == Kind::Pair14 || k == Kind::Pair14Charges) r.p[2] = pairCharge(s, k, t);
    return r;
}
inline void checkTerm(const System& s, Kind k, const Term& t)
{
    demand(t.type >= 0 && t.type < int(s.types.size()) && s.types[std::size_t(t.type)].kind == k, "bonded", "a term with parameters of another kind");
    for (int a = 0; a < beadsOf(k); ++a) demand(t.a[std::size_t(a)] >= 0 && t.a[std::size_t(a)] < s.size(), "bonded", "a term with a bead number out of range");
}

struct alignas(16) Tether // restraint of the position of a bead. The reference is x0 + frac of the box vectors, see Kind, and all restraints that ride have one of the two in common
{
    float own[3]{};
    int   kind = -1; // of Kind; -1: none
    float p[3]{};    // the numbers between x0 and frac: force constants, or geometry, radius and force constant of a flat bottom
    float none = 0.0f;
};

// -------------------------------------------------------------------------------------------------------------- sites
struct SiteRow // of the launches
{
    int   kind, first, count; // place of the site in the list of beads, its parents follow; number of parents
    int   curved;             // doesn't simply move along when all positions are scaled: nonlinear, or built from such a site
    float p[3];
};
struct alignas(16) BlockSite // that rides
{
    uint16_t at[4];                      // places of its first four parents
    uint8_t  kind, level, count, curved; // level: 1 if all its parents have a mass, 2 if it is built from sites of level 1, ...
    int32_t  first;                      // more than four parents: all of them start here in MotionPlan::where and ::weights
    float    p[3];                       // SiteN with up to four parents: weights of the second to the fourth
};
static_assert(sizeof(BlockSite) == 32 && sizeof(TermRow) == 32 && sizeof(Tether) == 32, "read as a whole");
struct Site
{
    SiteRow            row;
    int                bead, level;
    std::vector<int>   parents;
    std::vector<float> weights;
};
struct SiteGroups // sites that are built from each other; one thread of a launch works on a group
{
    std::vector<Site>             all;    // in the order in which they can be built
    std::vector<std::vector<int>> groups; // places in `all`, rising
};
struct SitePlan // for the launches
{
    std::vector<SiteRow> rows;       // group by group, each site behind the sites that it is built from
    std::vector<int>     start{ 0 }; // of the groups
    std::vector<int>     beads;
    std::vector<float>   weights;    // of the parents of SiteN, at the places of `beads`; empty if there are none
    std::vector<int>     shared;     // at the places of `beads`: number of a parent with a mass that more than one site pushes, otherwise -1
    std::vector<int>     expected;   // [shared parents] how many forces each of them gets
    int                  curved = 0; // sites of this sort
    int                  riding = 0; // the first so many groups belong to blocks of the update
};
// Stock builds the kinds in the order of Kind and the sites of a kind in the order of the topology, and refuses a site that needs a later one (checkVsiteHierarchy()).
// So this order is good for every group, too.
inline SiteGroups findSites(const System& s)
{
    SiteGroups         out;
    std::vector<Site>& all = out.all;
    std::vector<int>   siteOf(std::size_t(s.size()), -1), root;
    const auto         find = [&](int a) { while (root[std::size_t(a)] != a) a = root[std::size_t(a)] = root[std::size_t(root[std::size_t(a)])]; return a; };
    for (int k = int(Kind::Site2); k <= int(Kind::SiteN); ++k)
    {
        const std::vector<Term>& terms = s.of(Kind(k));
        for (std::size_t n = 0; n < terms.size(); ++n)
        {
            const auto&       t    = s.types[std::size_t(terms[n].type)].p;
            const int         b    = terms[n].a[0];
            const std::string name = "virtual site " + std::to_string(b + 1);
            demand(b >= 0 && b < s.size(), "sites", "a virtual site with a bead number out of range");
            demand(s.mass[std::size_t(b)] == 0.0f, "sites", name + " has a mass");
            demand(siteOf[std::size_t(b)] < 0, "sites", name + " is defined twice");
            Site v{ { k, 0, 0, isNonlinear(Kind(k)), { t[0], t[1], t[2] } }, b, 1, {}, {} };
            if (Kind(k) == Kind::SiteN)
            {
                const int count = int(t[0]);
                demand(count >= 1 && count <= 64 && n + std::size_t(count) <= terms.size(), "sites", name + " needs 1 to 64 parents");
                for (int m = 0; m < count; ++m)
                {
                    const Term& part = terms[n + std::size_t(m)];
                    demand(part.a[0] == b, "sites", "the rows of " + name + " don't follow each other");
                    v.parents.push_back(part.a[1]), v.weights.push_back(s.types[std::size_t(part.type)].p[1]);
                }
                n += std::size_t(count - 1);
            }
            else
                for (int m = 1; m < beadsOf(Kind(k)); ++m) v.parents.push_back(terms[n].a[std::size_t(m)]);
            const int me = int(all.size());
            root.push_back(me);
            for (int q : v.parents)
            {
                demand(q >= 0 && q < s.size() && q != b, "sites", name + " has a parent with a wrong bead number");
                const int up = siteOf[std::size_t(q)];
                demand(up >= 0 || !(s.word[std::size_t(q)] & bead::kSite), "sites", name + " is built from virtual site " + std::to_string(q + 1) + ", which is built later");
                if (up < 0) continue;
                root[std::size_t(find(me))] = find(up);
                v.row.curved |= all[std::size_t(up)].row.curved, v.level = std::max(v.level, all[std::size_t(up)].level + 1);
            }
            siteOf[std::size_t(b)] = me;
            all.push_back(std::move(v));
        }
    }
    std::vector<int> groupOf(all.size(), -1);
    for (std::size_t n = 0; n < all.size(); ++n)
    {
        int& g = groupOf[std::size_t(find(int(n)))];
        if (g < 0) g = int(out.groups.size()), out.groups.push_back({});
        out.groups[std::size_t(g)].push_back(int(n));
    }
    return out;
}
// order: the groups as the kernels get them, the first `riding` of them in the blocks of the update
inline SitePlan laySites(const System& s, SiteGroups found, const std::vector<int>& order, int riding)
{
    SitePlan p;
    p.riding = riding;
    for (int g : order)
    {
        for (int n : found.groups[std::size_t(g)])
        {
            Site& v     = found.all[std::size_t(n)];
            v.row.first = int(p.beads.size()), v.row.count = int(v.parents.size());
            p.beads.push_back(v.bead), p.beads.insert(p.beads.end(), v.parents.begin(), v.parents.end());
            p.weights.push_back(0.0f), p.weights.insert(p.weights.end(), v.weights.begin(), v.weights.end()), p.weights.resize(p.beads.size(), 0.0f);
            p.rows.push_back(v.row), p.curved += v.row.curved;
        }
        p.start.push_back(int(p.rows.size()));
    }
    if (s.of(Kind::SiteN).empty()) p.weights.clear();
    std::vector<int> forces(std::size_t(s.size()), 0), number(std::size_t(s.size()), -1);
    const auto       parents = [&](auto what) {
        for (const SiteRow& r : p.rows)
            for (int m = r.first + 1; m <= r.first + r.count; ++m) what(m, std::size_t(p.beads[std::size_t(m)]));
    };
    parents([&](int, std::size_t b) { ++forces[b]; });
    for (const Site& v : found.all) forces[std::size_t(v.bead)] = 0; // a site that is a parent gets its forces from the thread of its own group
    p.shared.resize(p.beads.size(), -1);
    parents([&](int m, std::size_t b) {
        if (forces[b] < 2) return;
        if (number[b] < 0) number[b] = int(p.expected.size()), p.expected.push_back(forces[b]);
        p.shared[std::size_t(m)] = number[b];
    });
    return p;
}

// ----------------------------------------------------------------------------------------------- blocks of the update
struct alignas(16) BlockHead
{
    int firstLane;               // constraints, one row for each thread; -1: none
    int firstRow, nRows, levels; // sites, and the highest of their levels
    int firstBundle, nBundles;   // bonded terms, 32 rows each; warp w does the bundles w, w + 8, ... of the block
    int curved;                  // its nonlinear sites
    int firstTether;             // restraints of positions, one row for each bead with a mass; -1: none
};
namespace lane // LaneRow::bits
{
constexpr int      kSecond = 5, kTriangle = 10, kEntries = 16;                   // from bit 0 and 5: lanes of the two beads; of each coupling: inside a triangle; entries in `list`
constexpr int      kMostCouplings = 20, kMostEntries = 23;                       // these and the next two are the same in the whole warp
constexpr uint32_t kTriangles = 1u << 27, kConstraints = 1u << 28;               // there are some
constexpr uint32_t kRigid = 1u << 29;                                            // this constraint belongs to a triangle by itself: its couplings are the next side and the last one
constexpr uint32_t kRigids = 1u << 30, kSweeps = 1u << 31;                       // the warp has such ones, and coupled ones that aren't
} // namespace lane
struct alignas(16) LaneRow // of a thread: its constraint, and the constraints of its first bead
{
    float    len, sqrtmu;          // length, 1 / sqrt(1 / m_i + 1 / m_j). 0: no constraint
    uint32_t bits;                 // see above
    uint32_t coupled;              // 5 bits each: lanes of the constraints that share a bead with this one
    float    mass[kLaneCouplings]; // matrix elements without the cosine
    uint32_t list[2];              // 6 bits each, 5 in a number: constraints of the bead, lane + 32 if it is their second bead
};
static_assert(sizeof(LaneRow) == 48 && sizeof(BlockHead) == 32, "read as a whole");

// -------------------------------------------------------------------------------------------- patches of large networks
struct alignas(16) PatchCons
{
    uint16_t i, j;        // beads of the patch
    uint16_t first;       // of its couplings in those of the patch
    uint8_t  n, owned;    // number of them; 1: this patch counts its virial and warnings
    float    len, sqrtmu;
};
struct PatchCoupling
{
    uint16_t c, triangle; // coupled constraint of the patch; 1: both have a third one that closes a triangle
    float    mass;        // matrix element without the cosine
};
struct PatchBead
{
    int      out;         // place in the buffer, -1: another patch owns it
    float    im;          // 1 / mass, 0 for beads that are frozen along all axes
    uint16_t first, n;    // its constraints in the list of the patch
};
struct PatchHead
{
    int firstCons, nCons, firstBead, nBeads, firstCoupling, triangles;
};
struct NetworkPlan
{
    std::vector<PatchHead>     patches;
    std::vector<PatchCons>     cons;
    std::vector<PatchCoupling> couplings;
    std::vector<PatchBead>     beads;
    std::vector<int>           beadInput; // [beads] input number
    std::vector<uint16_t>      lists;     // [2 * cons] constraints of the beads: 2 * constraint of the patch + 1 if the bead is its second
    std::vector<int>           network;   // input numbers of the beads that the patches move, in the order of the buffer
};

// --------------------------------------------------------------------------------------------------------------- plan
struct MotionPlan
{
    std::vector<BlockHead> blocks;
    std::vector<int>       beadInput;     // [kAllPlaces * blocks] input numbers of beads and sites, -1: nobody
    std::vector<LaneRow>   lanes;         // [kUpdateBlock * blocks with constraints]
    std::vector<BlockSite> rows;
    std::vector<uint16_t>  where;         // places and weights of the parents of sites with more than four
    std::vector<float>     weights;
    std::vector<TermRow>   terms;         // [32 * bundles], or
    std::vector<ShortRow>  shortTerms;    // the first eight bundles of each block at 256 * block, then the others: bundle b >= 8 of a block at 32 * (firstBundle + b); and
    std::vector<TermNumbers> numbers;     // of all of them, each set once
    std::vector<Tether>    tethers;       // [kPlaces * blocks with restraints]
    std::array<float, 3>   common{};      // the half of the reference that is the same for all of them
    bool                   scaled = false; // that is x0, so what they have of their own are fractions of the box vectors
    int                    pushes  = 0;   // the most forces that a bead gets from terms and sites of its block
    int                    nRiding = 0, nTethers = 0; // bonded terms, and how many of them are restraints of positions
    std::vector<char>      rides[kKinds]; // terms of each kind that ride; empty if none of this kind does
    SitePlan               sites;         // for launches
    NetworkPlan            networks;
    int                    held = 0;      // constraints
    std::vector<BeadPull>  pulls;         // [kPlaces * blocks] what pulls the beads with a mass; empty: pull forces don't ride
};
// Instructions that a warp needs for a bundle of terms of this kind (nvcc 12.2, sm_89, plain steps)
inline int workOf(Kind k)
{
    switch (k)
    {
        case Kind::Bond: case Kind::HarmonicPotential: case Kind::FeneBond: case Kind::Pair14: case Kind::Pair14Charges: return 150;
        case Kind::G96Bond: return 120;
        case Kind::RestraintPotential: return 190;
        case Kind::G96Angle: return 230;
        case Kind::Angle: return 330;
        case Kind::UreyBradley: case Kind::RestrictedAngle: return 390;
        case Kind::RyckaertBellemans: case Kind::FourierDihedral: return 400;
        case Kind::CombinedBendingTorsion: return 440;
        case Kind::ImproperDihedral: case Kind::DihedralRestraint: return 470;
        default: return 570; // ProperDihedral, PeriodicImproper
    }
}
// Warp w of a block does its bundles w, w + 8, ..., and all of them wait for the last one. So each warp gets about the same work here: the dearest bundles first, always for the warp that has
// the least so far. If that saves less than a tenth, the rows stay in the order of the kinds. first: where the rows of the block begin. Returns its number of bundles, with empty ones that fill
// gaps. Forces are sums of whole numbers, so their bits don't depend on the order. It helps polymers with several kinds of dihedrals (717 -> 567 instructions), the others stay as they are.
inline int shareBundles(std::vector<TermRow>& rows, std::size_t first)
{
    constexpr int                                  kWarps = kUpdateBlock / 32;
    const int                                      n = int((rows.size() - first) / 32);
    const char*                                    test = std::getenv("GMX5X_BUNDLES"); // = kinds: for measurements
    std::vector<std::pair<int, int>>               all;                                 // work and number of each bundle
    std::array<int, kWarps>                        inTurns{}, work{};
    std::array<std::vector<int>, kWarps>           has;
    if (n <= kWarps || (test && std::string(test) == "kinds")) return n;
    for (int b = 0; b < n; ++b) all.push_back({ workOf(Kind(rows[first + std::size_t(32 * b)].a[0] >> 10)), b }), inTurns[std::size_t(b % kWarps)] += all.back().first;
    std::stable_sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& b : all)
    {
        const std::size_t w = std::size_t(std::min_element(work.begin(), work.end()) - work.begin());
        work[w] += b.first, has[w].push_back(b.second);
    }
    if (10 * *std::max_element(work.begin(), work.end()) > 9 * *std::max_element(inTurns.begin(), inTurns.end())) return n;
    std::stable_sort(has.begin(), has.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
    const std::vector<TermRow> old(rows.begin() + std::ptrdiff_t(first), rows.end());
    int                        count = 0;
    for (std::size_t w = 0; w < has.size(); ++w)
        if (!has[w].empty()) count = std::max(count, int((has[w].size() - 1) * has.size() + w) + 1);
    rows.resize(first), rows.resize(first + std::size_t(32 * count), kEmptyRow);
    for (std::size_t w = 0; w < has.size(); ++w)
        for (std::size_t r = 0; r < has[w].size(); ++r) std::copy_n(old.begin() + 32 * has[w][r], 32, rows.begin() + std::ptrdiff_t(first + 32 * (r * has.size() + w)));
    return count;
}
inline MotionPlan planMotion(const System& s, bool withTerms, int atOnce, int fewLanes) // fewLanes: lanes of constraints and sites that a block gets, if the card can move all blocks at once then. withTerms false: no bonded term rides, no restraint either. atOnce: blocks that the card moves at a time
{
    struct Held
    {
        int   i, j;
        float len;
    };
    struct Link
    {
        int other, c, sign; // +1: the bead is the first of constraint c
    };
    struct Coupling
    {
        int   c;
        float mass;
        bool  triangle;
    };
    MotionPlan        out;
    const SiteGroups  found = findSites(s);
    const std::size_t n     = std::size_t(s.size());
    const int         order = s.lincs.order, iter = s.lincs.iterations;
    std::vector<Held> held;
    for (const Term& t : s.of(Kind::Constraint))
    {
        const float len = s.types[std::size_t(t.type)].p[0];
        demand(t.a[0] >= 0 && t.a[1] >= 0 && t.a[0] < s.size() && t.a[1] < s.size() && t.a[0] != t.a[1], "constraints", "bead number out of range");
        demand(len > 0.0f, "constraints", "a constraint without a length (flexible constraints aren't available)");
        demand(s.mass[std::size_t(t.a[0])] > 0.0f && s.mass[std::size_t(t.a[1])] > 0.0f, "constraints", "a constraint of a bead without mass");
        if (holds(s, t)) held.push_back({ t.a[0], t.a[1], len });
    }
    out.held = int(held.size());
    struct Which
    {
        int kind, n;
    };
    std::vector<Which> bonded, restraints; // terms between beads, kind by kind; restraints of single beads
    const auto         apart = [](const char* name) { const char* v = std::getenv(name); return v && std::string(v) == "apart"; };
    if (withTerms)
        for (int k = 0; k < kKinds; ++k)
        {
            const bool single = beadsOf(Kind(k)) == 1;
            if (!isTerm(Kind(k)) || (single && apart("GMX5X_RESTRAINTS"))) continue;
            for (std::size_t m = 0; m < s.of(Kind(k)).size(); ++m) checkTerm(s, Kind(k), s.of(Kind(k))[m]), (single ? restraints : bonded).push_back({ k, int(m) });
        }
    const auto termAt = [&](Which w) -> const Term& { return s.of(Kind(w.kind))[std::size_t(w.n)]; };
    const auto termOf = [&](int b) -> const Term& { return termAt(bonded[std::size_t(b)]); };
    // Restraints that can ride: of beads with a mass, one for each, with the common half. With refcoord-scaling = no or all these are all of them, with com if there is one centre.
    std::vector<int> tetherOf(n, -1);
    const auto       half = [&](Which w, bool fractions) {
        const auto&       p = s.types[std::size_t(termAt(w).type)].p;
        const std::size_t c = fractions ? 6 : 0;
        return std::array<float, 3>{ p[c], p[c + 1], p[c + 2] };
    };
    if (!restraints.empty())
    {
        const auto alike = [&](bool fractions) { return std::count_if(restraints.begin(), restraints.end(), [&](Which w) { return half(w, fractions) == half(restraints[0], fractions); }); };
        out.scaled = alike(false) > alike(true), out.common = half(restraints[0], !out.scaled);
        for (std::size_t m = 0; m < restraints.size(); ++m)
            if (const std::size_t b = std::size_t(termAt(restraints[m]).a[0]); s.mass[b] > 0.0f && tetherOf[b] < 0 && half(restraints[m], !out.scaled) == out.common) tetherOf[b] = int(m);
    }
    std::vector<BeadPull> pulled = ridingPull(pullPlan(s), s.size());
    for (const Site& v : found.all) // the mass of a site is with its parents, so it only gets a force if it is a group by itself
    {
        if (pulled.empty()) break;
        BeadPull& a = pulled[std::size_t(v.bead)];
        if (a.group >= 0 && a.weight != 0.0f) pulled.clear();
        else a.group = -1;
    }
    if (held.empty() && found.groups.empty() && bonded.empty() && restraints.empty() && pulled.empty()) return out;
    demand(held.empty() || (order >= 1 && order <= 12 && iter >= 0 && iter <= 8), "lincs", "lincs-order has to be 1 to 12 and lincs-iter 0 to 8");
    const char*       test    = std::getenv("GMX5X_CONSTRAINT_PATCH");
    const std::size_t inPatch = std::size_t(test ? std::min(std::max(std::atoi(test), 8), kNetworkBlock) : kNetworkBlock), inWarp = std::min(inPatch / 2, std::size_t(32));
    const int         beadsInBlock = int(std::min(4 * inPatch, std::size_t(kPlaces)));

    // ---- constraints of every bead, and constraints that share a bead
    std::vector<int> start(n + 1, 0);
    for (const Held& c : held) ++start[std::size_t(c.i) + 1], ++start[std::size_t(c.j) + 1];
    std::partial_sum(start.begin(), start.end(), start.begin());
    std::vector<Link> link(std::size_t(start.back()));
    {
        std::vector<int> next(start.begin(), start.end() - 1);
        for (std::size_t c = 0; c < held.size(); ++c)
            link[std::size_t(next[std::size_t(held[c].i)]++)] = { held[c].j, int(c), +1 }, link[std::size_t(next[std::size_t(held[c].j)]++)] = { held[c].i, int(c), -1 };
    }
    const auto begin   = [&](int b) { return link.data() + start[std::size_t(b)]; };
    const auto end     = [&](int b) { return link.data() + start[std::size_t(b) + 1]; };
    const auto inverse = [&](int b) { return frozenWhole(s.word[std::size_t(b)]) || !(s.mass[std::size_t(b)] > 0.0f) ? 0.0 : 1.0 / double(s.mass[std::size_t(b)]); };
    const auto sqrtmu  = [&](int a, int b) { return 1.0 / std::sqrt(inverse(a) + inverse(b)); };
    std::vector<std::vector<Coupling>> coupled(held.size());
    for (std::size_t c = 0; c < held.size(); ++c)
        for (int side = 0; side < 2; ++side)
        {
            const int centre = side ? held[c].j : held[c].i, far = side ? held[c].i : held[c].j;
            demand(end(centre) - begin(centre) <= kMaxBeadConstraints, "constraints", "bead " + std::to_string(centre + 1) + " has more than 12 constraints");
            for (const Link* e = begin(centre); e != end(centre); ++e)
            {
                if (e->c == int(c)) continue;
                bool closed = false;
                for (const Link* o = begin(far); o != end(far); ++o) closed = closed || (o->c != int(c) && o->other == e->other);
                const double sign = side ? e->sign : -e->sign; // as in stock's set_lincs_matrix(): minus if the shared bead has the same place in both
                coupled[c].push_back({ e->c, float(sign * inverse(centre) * sqrtmu(held[c].i, held[c].j) * sqrtmu(centre, e->other)), closed });
            }
        }
    struct Cluster // constraints that depend on each other, both lists rising
    {
        std::vector<int> beads, cons;
        bool             fits;
        bool             rigid = false, quick = false; // a triangle by itself; that or a single constraint
    };
    std::vector<Cluster> clusters;
    std::vector<int>     clusterOf(n, -1);
    for (std::size_t b = 0; b < n; ++b)
    {
        if (start[b] == start[b + 1] || clusterOf[b] >= 0) continue;
        const int me = int(clusters.size());
        Cluster   c{ { int(b) }, {}, true };
        clusterOf[b] = me;
        for (std::size_t k = 0; k < c.beads.size(); ++k)
        {
            const int a = c.beads[k];
            for (const Link *e = begin(a), *stop = end(a); e != stop; ++e)
            {
                if (e->sign > 0) c.cons.push_back(e->c), c.fits = c.fits && coupled[std::size_t(e->c)].size() <= std::size_t(kLaneCouplings);
                if (clusterOf[std::size_t(e->other)] < 0) clusterOf[std::size_t(e->other)] = me, c.beads.push_back(e->other);
            }
            c.fits = c.fits && end(a) - begin(a) <= kLaneEntries;
        }
        c.fits = c.fits && c.cons.size() <= inWarp && c.beads.size() <= 32;
        std::sort(c.beads.begin(), c.beads.end()), std::sort(c.cons.begin(), c.cons.end());
        c.rigid = c.beads.size() == 3 && c.cons.size() == 3;
        for (int q : c.cons) c.rigid = c.rigid && coupled[std::size_t(q)].size() == 2 && coupled[std::size_t(q)][0].triangle && coupled[std::size_t(q)][1].triangle; // not the same constraint twice
        c.quick = c.rigid || c.cons.size() == 1;
        if (c.rigid)
            for (int m = 0; m < 3; ++m) // the next side first
                if (std::vector<Coupling>& q = coupled[std::size_t(c.cons[std::size_t(m)])]; q[0].c != c.cons[std::size_t((m + 1) % 3)]) std::swap(q[0], q[1]);
        clusters.push_back(std::move(c));
    }

    // ---- families
    struct Load // of a block
    {
        int                     beads = 0, sites = 0;
        std::array<int, 8>      lanes{}; // taken by constraints, of each warp
        std::array<int, kKinds> terms{};
    };
    struct Seat
    {
        int cluster, warp, lane;
    };
    struct Family
    {
        std::vector<int> beads, clusters, groups, terms; // beads with a mass
        int              sites = 0;
        bool             rides = false;
    };
    const auto add = [&](Load& to, const Family& f, int mostBundles, std::vector<Seat>* seats, int mostHeld = kMostHeld) { // false: it doesn't fit
        to.beads += int(f.beads.size()), to.sites += f.sites;
        for (int b : f.terms) ++to.terms[std::size_t(bonded[std::size_t(b)].kind)];
        int all = 0;
        for (int k : to.terms) all += (k + 31) / 32;
        if (to.beads > beadsInBlock || to.sites > kUpdateBlock || all > mostBundles) return false;
        for (int c : f.clusters)
        {
            const int   width = int(std::max(clusters[std::size_t(c)].beads.size(), clusters[std::size_t(c)].cons.size()));
            const int   last  = int(to.lanes.size()) - 1;
            int         k     = 0; // triangles and single constraints from behind, so that they don't wait in a warp for others that take longer
            const auto  warp  = [&]() { return std::size_t(clusters[std::size_t(c)].quick ? last - k : k); };
            while (k <= last && to.lanes[warp()] + width > 32) ++k;
            if (k > last) return false;
            if (seats) seats->push_back({ c, int(warp()), to.lanes[warp()] });
            to.lanes[warp()] += width;
        }
        return std::accumulate(to.lanes.begin(), to.lanes.end(), to.sites) <= mostHeld;
    };
    std::vector<int> anchor(n); // of a site: the first parent with a mass of its group, so that a term on a site ties its parents
    std::iota(anchor.begin(), anchor.end(), 0);
    {
        std::vector<char> site(n, 0);
        for (const Site& v : found.all) site[std::size_t(v.bead)] = 1;
        for (const std::vector<int>& group : found.groups)
        {
            int first = -1;
            for (int k : group)
                for (int q : found.all[std::size_t(k)].parents)
                    if (first < 0 && !site[std::size_t(q)]) first = q;
            for (int k : group) anchor[std::size_t(found.all[std::size_t(k)].bead)] = first;
        }
    }
    // Families that hang together by constraints and sites, or by bonded terms as well. Beads that nothing ties to another one have none.
    const auto gather = [&](bool byTerms, std::vector<Family>& families, std::vector<int>& familyOf) {
        std::vector<int>  root(n);
        std::vector<char> in(n, 0);
        std::iota(root.begin(), root.end(), 0);
        const auto find = [&](int a) { while (root[std::size_t(a)] != a) a = root[std::size_t(a)] = root[std::size_t(root[std::size_t(a)])]; return a; };
        const auto join = [&](int a, int b) { in[std::size_t(a)] = in[std::size_t(b)] = 1, a = find(a), b = find(b), root[std::size_t(std::max(a, b))] = std::min(a, b); };
        for (const Held& c : held) join(c.i, c.j);
        for (const std::vector<int>& group : found.groups)
            for (int k : group)
                for (int q : found.all[std::size_t(k)].parents) join(anchor[std::size_t(found.all[std::size_t(k)].bead)], anchor[std::size_t(q)]);
        for (std::size_t b = 0; byTerms && b < bonded.size(); ++b)
            for (int a = 1; a < beadsOf(Kind(bonded[b].kind)); ++a) join(anchor[std::size_t(termOf(int(b)).a[0])], anchor[std::size_t(termOf(int(b)).a[std::size_t(a)])]);
        const auto family = [&](int bead) -> Family& {
            int& f = familyOf[std::size_t(find(bead))]; // of the smallest bead, which is the first one below, too
            if (f < 0) f = int(families.size()), families.push_back({});
            return families[std::size_t(f)];
        };
        for (std::size_t b = 0; b < n; ++b)
            if (in[b]) family(int(b)).beads.push_back(int(b)), familyOf[b] = familyOf[std::size_t(find(int(b)))];
        for (std::size_t c = 0; c < clusters.size(); ++c) family(clusters[c].beads[0]).clusters.push_back(int(c));
        for (std::size_t g = 0; g < found.groups.size(); ++g)
        {
            Family& q = family(anchor[std::size_t(found.all[std::size_t(found.groups[g][0])].bead)]);
            q.groups.push_back(int(g)), q.sites += int(found.groups[g].size());
        }
        for (std::size_t b = 0; byTerms && b < bonded.size(); ++b) family(anchor[std::size_t(termOf(int(b)).a[0])]).terms.push_back(int(b));
        for (Family& q : families)
        {
            Load alone;
            q.rides = !(apart("GMX5X_SITES") && q.sites > 0) && std::all_of(q.clusters.begin(), q.clusters.end(), [&](int c) { return clusters[std::size_t(c)].fits; }) && add(alone, q, kMostBundles, nullptr);
        }
    };
    std::vector<Family> molecules, families;
    std::vector<int>    moleculeOf(n, -1), familyOf(n, -1);
    if (!bonded.empty()) gather(true, molecules, moleculeOf);
    if (!found.groups.empty()) gather(false, families, familyOf);

    // ---- blocks
    std::vector<int> placeOf(n, -1), laneOf(held.size(), -1), ordered; // ordered: groups of sites that ride
    Load             load;
    Family           block;
    std::vector<Seat> seats;
    const auto        close = [&]() {
        if (block.beads.empty()) return;
        BlockHead         h{ -1, int(out.rows.size()), 0, 0, int(out.terms.size() / 32), 0, 0, -1 };
        const std::size_t first = out.beadInput.size();
        out.beadInput.resize(first + std::size_t(kAllPlaces), -1);
        const auto sit = [&](int bead, int place) { out.beadInput[first + std::size_t(place)] = bead, placeOf[std::size_t(bead)] = place; };
        std::array<int, kAllPlaces> pushes{};
        if (!seats.empty())
        {
            h.firstLane = int(out.lanes.size());
            out.lanes.resize(out.lanes.size() + std::size_t(kUpdateBlock), LaneRow{});
            LaneRow* const lanes = out.lanes.data() + h.firstLane;
            for (const Seat& at : seats)
            {
                const Cluster& c = clusters[std::size_t(at.cluster)];
                for (std::size_t m = 0; m < c.beads.size(); ++m) sit(c.beads[m], 32 * at.warp + at.lane + int(m));
                for (std::size_t m = 0; m < c.cons.size(); ++m) laneOf[std::size_t(c.cons[m])] = at.lane + int(m);
                for (int q : c.cons)
                {
                    const Held& k = held[std::size_t(q)];
                    const int   l = laneOf[std::size_t(q)];
                    LaneRow&    r = lanes[32 * at.warp + l];
                    r.len = k.len, r.sqrtmu = float(sqrtmu(k.i, k.j));
                    r.bits |= uint32_t(placeOf[std::size_t(k.i)] & 31) | uint32_t(placeOf[std::size_t(k.j)] & 31) << lane::kSecond;
                    int e = 0;
                    for (const Coupling& o : coupled[std::size_t(q)]) r.mass[e] = o.mass, r.coupled |= uint32_t(laneOf[std::size_t(o.c)]) << 5 * e, r.bits |= uint32_t(o.triangle) << (lane::kTriangle + e), ++e;
                    for (; e < kLaneCouplings; ++e) r.coupled |= uint32_t(l) << 5 * e; // itself with weight 0, so that nothing comes from other molecules
                    if (c.rigid) r.bits |= lane::kRigid;
                }
                for (int b : c.beads)
                {
                    LaneRow& r = lanes[placeOf[std::size_t(b)]];
                    uint32_t e = 0;
                    for (const Link* o = begin(b); o != end(b); ++o, ++e) r.list[e / 5] |= uint32_t(laneOf[std::size_t(o->c)] + (o->sign < 0 ? 32 : 0)) << 6 * (e % 5);
                    r.bits |= e << lane::kEntries;
                }
            }
            for (int w = 0; w < kUpdateBlock / 32; ++w)
            {
                uint32_t couplings = 0, entries = 0, some = 0;
                for (int l = 32 * w; l < 32 * w + 32; ++l)
                {
                    const bool rigid = lanes[l].bits & lane::kRigid;
                    if (lanes[l].sqrtmu > 0.0f) some |= lane::kConstraints;
                    if (rigid) some |= lane::kRigids, couplings = std::max(couplings, 2u);
                    for (uint32_t e = 0; !rigid && e < uint32_t(kLaneCouplings); ++e)
                        if (lanes[l].mass[e] != 0.0f) some |= lane::kSweeps, couplings = std::max(couplings, e + 1);
                    if (!rigid && lanes[l].bits >> lane::kTriangle & 63u) some |= lane::kTriangles;
                    entries = std::max(entries, lanes[l].bits >> lane::kEntries & 15u);
                }
                for (int l = 32 * w; l < 32 * w + 32; ++l) lanes[l].bits |= couplings << lane::kMostCouplings | entries << lane::kMostEntries | some;
            }
        }
        int place = kUpdateBlock; // beads without constraints get the second places of the threads, then the first ones that are free
        for (int b : block.beads)
        {
            if (clusterOf[std::size_t(b)] >= 0) continue;
            while (out.beadInput[first + std::size_t(place)] >= 0) place = (place + 1) % kPlaces;
            sit(b, place);
        }
        std::vector<int> sites;
        for (int g : block.groups) sites.insert(sites.end(), found.groups[std::size_t(g)].begin(), found.groups[std::size_t(g)].end()), ordered.push_back(g);
        std::sort(sites.begin(), sites.end(), [&](int a, int b) { // equal work next to each other
            const Site &u = found.all[std::size_t(a)], &v = found.all[std::size_t(b)];
            return std::make_tuple(u.level, u.row.kind, u.parents.size(), a) < std::make_tuple(v.level, v.row.kind, v.parents.size(), b);
        });
        for (std::size_t k = 0; k < sites.size(); ++k) sit(found.all[std::size_t(sites[k])].bead, kPlaces + int(k));
        for (int k : sites)
        {
            const Site& v = found.all[std::size_t(k)];
            BlockSite   r{ { 0, 0, 0, 0 }, uint8_t(v.row.kind), uint8_t(std::min(v.level, 255)), uint8_t(v.parents.size()), uint8_t(v.row.curved), 0, { v.row.p[0], v.row.p[1], v.row.p[2] } };
            demand(v.level <= 255, "sites", "a chain of more than 255 virtual sites that are built from each other");
            for (std::size_t m = 0; m < v.parents.size(); ++m)
            {
                const int q = placeOf[std::size_t(v.parents[m])];
                ++pushes[std::size_t(q)];
                if (m < 4) r.at[m] = uint16_t(q);
                if (!v.weights.empty() && m > 0 && m < 4) r.p[m - 1] = v.weights[m];
            }
            if (v.parents.size() > 4)
            {
                r.first = int(out.where.size());
                for (int q : v.parents) out.where.push_back(uint16_t(placeOf[std::size_t(q)]));
                out.weights.insert(out.weights.end(), v.weights.begin(), v.weights.end());
            }
            out.rows.push_back(r), h.levels = std::max(h.levels, v.level), h.curved += isNonlinear(Kind(v.row.kind));
        }
        h.nRows = int(sites.size());
        const auto rides = [&](int kind, int number) {
            std::vector<char>& all = out.rides[kind];
            if (all.empty()) all.resize(s.of(Kind(kind)).size(), 0);
            all[std::size_t(number)] = 1, ++out.nRiding;
        };
        std::sort(block.terms.begin(), block.terms.end());
        for (std::size_t k = 0; k < block.terms.size(); ++k)
        {
            const Which& w    = bonded[std::size_t(block.terms[k])];
            const Term&  t    = termOf(block.terms[k]);
            if (k > 0 && bonded[std::size_t(block.terms[k - 1])].kind != w.kind) out.terms.resize((out.terms.size() + 31) / 32 * 32, kEmptyRow);
            TermRow r = termRow(s, Kind(w.kind), t);
            for (int a = 0; a < beadsOf(Kind(w.kind)); ++a)
            {
                const int q = placeOf[std::size_t(t.a[std::size_t(a)])];
                r.a[a] = uint16_t(r.a[a] + q), ++pushes[std::size_t(q)];
            }
            out.terms.push_back(r);
            rides(w.kind, w.n);
        }
        out.terms.resize((out.terms.size() + 31) / 32 * 32, kEmptyRow);
        h.nBundles = shareBundles(out.terms, std::size_t(32) * std::size_t(h.firstBundle));
        for (int b : block.beads)
        {
            const int m = tetherOf[std::size_t(b)], q = placeOf[std::size_t(b)];
            if (m < 0) continue;
            if (h.firstTether < 0) h.firstTether = int(out.tethers.size()), out.tethers.resize(out.tethers.size() + std::size_t(kPlaces), Tether{});
            const Which w   = restraints[std::size_t(m)];
            const auto& p   = s.types[std::size_t(termAt(w).type)].p;
            const auto  own = half(w, out.scaled);
            out.tethers[std::size_t(h.firstTether + q)] = { { own[0], own[1], own[2] }, w.kind, { p[3], p[4], p[5] }, 0.0f };
            rides(w.kind, w.n), ++out.nTethers, ++pushes[std::size_t(q)];
        }
        out.pushes = std::max(out.pushes, *std::max_element(pushes.begin(), pushes.end()));
        out.blocks.push_back(h);
        block = Family{}, load = Load{}, seats.clear();
    };
    std::vector<char>          done(n, 0);
    std::deque<Family>         alone; // clusters of constraints and beads that belong to no family
    std::vector<const Family*> queue; // in this order they go into the blocks
    const auto                 put = [&](const Family& f) {
        queue.push_back(&f);
        for (int b : f.beads) done[std::size_t(b)] = 1;
    };
    std::vector<int> piece, pieceStart{ 0 }; // networks, each from one end to the other
    for (std::size_t b = 0; b < n; ++b)
    {
        if (done[b]) continue;
        if (moleculeOf[b] >= 0 && molecules[std::size_t(moleculeOf[b])].rides) put(molecules[std::size_t(moleculeOf[b])]);
        else if (familyOf[b] >= 0 && families[std::size_t(familyOf[b])].rides) put(families[std::size_t(familyOf[b])]);
        else if (clusterOf[b] >= 0)
        {
            const Cluster& c = clusters[std::size_t(clusterOf[b])];
            if (c.fits)
            {
                put(alone.emplace_back(Family{ c.beads, { clusterOf[b] }, {}, {}, 0, true }));
                continue;
            }
            const auto walk = [&](int from, std::vector<int>& to, char mark) { // breadth first
                const std::size_t first = to.size();
                to.push_back(from), done[std::size_t(from)] = mark;
                for (std::size_t k = first; k < to.size(); ++k)
                    for (const Link *e = begin(to[k]), *stop = end(to[k]); e != stop; ++e)
                        if (done[std::size_t(e->other)] != mark) done[std::size_t(e->other)] = mark, to.push_back(e->other);
            };
            std::vector<int> once;
            walk(int(b), once, 1), walk(once.back(), piece, 2); // starts at an end, so neighbours in the list are neighbours in the network
            pieceStart.push_back(int(piece.size()));
        }
        else if (tetherOf[b] >= 0 || (!pulled.empty() && pulled[b].group >= 0)) put(alone.emplace_back(Family{ { int(b) }, {}, {}, {}, 0, true }));
    }
    // How many molecules may share a block, in bundles of terms? The fewer, the sooner a block is done, because a warp works on its bundles one after the other. But blocks that the card
    // can't move at once with the others only start when some of those have finished, and that takes longer than a few more bundles. If they are too many in any case, then hardly more than necessary
    const auto blocksWith = [&](int bundles, int atMost) {
        int  count = 0;
        Load now;
        for (const Family* f : queue)
        {
            Load both = now;
            if (count > 0 && add(both, *f, bundles, nullptr, atMost)) now = both;
            else ++count, now = Load{}, (void)add(now, *f, kMostBundles, nullptr);
        }
        return count;
    };
    const int fewest = blocksWith(kMostBundles, kMostHeld), most = fewest <= atOnce ? atOnce : fewest * 17 / 16;
    int       together = 8;
    while (together < kMostBundles && blocksWith(together, kMostHeld) > most) together += 4;
    while (fewLanes < kMostHeld && blocksWith(together, fewLanes) > most) fewLanes = std::min(2 * fewLanes, kMostHeld);
    for (const Family* f : queue)
    {
        Load both = load;
        if (!add(both, *f, together, nullptr, fewLanes)) close();
        (void)add(load, *f, kMostBundles, &seats);
        block.beads.insert(block.beads.end(), f->beads.begin(), f->beads.end()), block.groups.insert(block.groups.end(), f->groups.begin(), f->groups.end());
        block.terms.insert(block.terms.end(), f->terms.begin(), f->terms.end());
    }
    close();
    for (std::size_t b = 0; b < pulled.size(); ++b)
        if (pulled[b].group >= 0 && placeOf[b] < 0) pulled.clear(); // it belongs to a network
    if (!pulled.empty())
    {
        out.pulls.assign(out.blocks.size() * std::size_t(kPlaces), BeadPull{ 0.0f, -1 });
        for (std::size_t k = 0; k < out.pulls.size(); ++k)
            if (const int b = out.beadInput[k / std::size_t(kPlaces) * std::size_t(kAllPlaces) + k % std::size_t(kPlaces)]; b >= 0) out.pulls[k] = pulled[std::size_t(b)];
    }
    const int         riding = int(ordered.size());
    std::vector<int>  others;
    std::vector<char> taken(found.groups.size(), 0);
    for (int g : ordered) taken[std::size_t(g)] = 1;
    for (std::size_t g = 0; g < taken.size(); ++g)
        if (!taken[g]) others.push_back(int(g));
    std::stable_sort(others.begin(), others.end(), [&](int a, int b) { // groups with equal work next to each other let the lanes of a warp do the same
        const std::vector<int>&s = found.groups[std::size_t(a)], &t = found.groups[std::size_t(b)];
        const Site &           u = found.all[std::size_t(s[0])], &v = found.all[std::size_t(t[0])];
        return std::make_tuple(s.size(), u.row.kind, u.parents.size()) < std::make_tuple(t.size(), v.row.kind, v.parents.size());
    });
    ordered.insert(ordered.end(), others.begin(), others.end());
    out.sites = laySites(s, found, ordered, riding);
    if (piece.empty()) return out;

    // ---- patches of the networks: the beads that a patch owns, and every constraint that can still change their result
    NetworkPlan&     p = out.networks;
    std::vector<int> local(held.size(), -1), beadAt(n, -1);
    const auto       write = [&](std::size_t from, std::size_t to, const std::vector<int>& set) {
        PatchHead h{ int(p.cons.size()), int(set.size()), int(p.beads.size()), 0, int(p.couplings.size()), 0 };
        std::vector<std::vector<int>> lists;
        const auto                    place = [&](int b) {
            if (beadAt[std::size_t(b)] < 0) beadAt[std::size_t(b)] = h.nBeads++, p.beads.push_back({ -1, float(inverse(b)), 0, 0 }), p.beadInput.push_back(b), lists.push_back({});
            return beadAt[std::size_t(b)];
        };
        for (std::size_t k = from; k < to; ++k) p.beads[std::size_t(h.firstBead + place(piece[k]))].out = int(k);
        for (std::size_t k = 0; k < set.size(); ++k) local[std::size_t(set[k])] = int(k);
        for (int c : set)
        {
            const Held& k = held[std::size_t(c)];
            PatchCons   q{};
            q.i = uint16_t(place(k.i)), q.j = uint16_t(place(k.j));
            q.first = uint16_t(int(p.couplings.size()) - h.firstCoupling);
            q.owned = p.beads[std::size_t(h.firstBead + q.i)].out >= 0;
            q.len = k.len, q.sqrtmu = float(sqrtmu(k.i, k.j));
            for (const Coupling& e : coupled[std::size_t(c)])
            {
                if (local[std::size_t(e.c)] < 0) continue; // so far away that nobody asks for the result of c
                p.couplings.push_back({ uint16_t(local[std::size_t(e.c)]), uint16_t(e.triangle), e.mass });
                h.triangles |= int(e.triangle), ++q.n;
            }
            p.cons.push_back(q);
            lists[q.i].push_back(2 * local[std::size_t(c)]), lists[q.j].push_back(2 * local[std::size_t(c)] + 1);
        }
        int first = 0;
        for (int k = 0; k < h.nBeads; ++k)
        {
            beadAt[std::size_t(p.beadInput[std::size_t(h.firstBead + k)])] = -1;
            PatchBead& b = p.beads[std::size_t(h.firstBead + k)];
            b.first = uint16_t(first), b.n = uint16_t(lists[std::size_t(k)].size()), first += b.n;
            for (int code : lists[std::size_t(k)]) p.lists.push_back(uint16_t(code));
        }
        for (int c : set) local[std::size_t(c)] = -1;
        demand(h.nBeads <= 2 * kNetworkBlock, "constraints", "a patch has more beads than places");
        p.patches.push_back(h);
    };
    p.network = piece;
    bool triangles = false;
    for (const auto& c : coupled) triangles = triangles || std::any_of(c.begin(), c.end(), [](const Coupling& e) { return e.triangle; });
    std::vector<int> seen(held.size(), -1);
    int              stamp = 0;
    // Constraints of a patch that owns piece[from .. to), found from the end of the algorithm to its start; false if a block can't take them.
    const auto collect = [&](std::size_t from, std::size_t to, std::vector<int>& set) {
        set.clear(), ++stamp;
        std::size_t couplings = 0;
        const auto  room      = [&]() { return set.size() <= inPatch && couplings <= std::size_t(kNetworkBlock * kCouplingPlaces); };
        const auto  add       = [&](int c) {
            if (seen[std::size_t(c)] != stamp) seen[std::size_t(c)] = stamp, set.push_back(c), couplings += coupled[std::size_t(c)].size();
        };
        for (std::size_t k = from; k < to; ++k)
            for (const Link* e = begin(piece[k]); e != end(piece[k]); ++e) add(e->c);
        std::size_t all = 0, tri = 0; // everything in front of it has its neighbours in the list: all of them, or those in triangles
        const auto  grow = [&](bool onlyTriangles, int steps) {
            for (int r = 0; r < steps && room(); ++r)
            {
                std::size_t&      next = onlyTriangles ? tri : all;
                const std::size_t stop = set.size();
                for (next = onlyTriangles ? std::max(tri, all) : all; next < stop; ++next)
                    for (const Coupling& k : coupled[std::size_t(set[next])])
                        if (!onlyTriangles || k.triangle) add(k.c);
            }
        };
        grow(false, 1); // of the constraints from here on both beads end up at their places, so that the patch can tell how well it has held them
        for (int it = iter; it >= 0; --it)
        {
            if (triangles) grow(true, order); // the second half of an expansion
            grow(false, order);               // its first half
            if (it > 0) grow(false, 1);       // the places of its beads, moved by all their constraints in the expansion before
        }
        return room();
    };
    std::vector<int> set;
    for (std::size_t from = 0; from < piece.size();)
    {
        std::size_t good = from, bad = std::min(piece.size(), from + std::size_t(2 * kNetworkBlock)) + 1; // the most beads that fit
        while (bad - good > 1)
        {
            const std::size_t mid = good + (bad - good) / 2;
            (collect(from, mid, set) ? good : bad) = mid;
        }
        demand(good > from, "constraints", "a network with too many coupled constraints for lincs-order = " + std::to_string(order) + " and lincs-iter = " + std::to_string(iter) + " (around bead "
                                                   + std::to_string(piece[from] + 1) + "); bonds instead of constraints or a lower order help");
        const auto        after = std::upper_bound(pieceStart.begin(), pieceStart.end(), int(good)); // not across the end of a network, or both sides would need its beads
        const std::size_t cut   = std::size_t(*(after - 1)), to = cut > from ? cut : good;
        collect(from, to, set);
        std::sort(set.begin(), set.end());
        write(from, to, set);
        from = to;
    }
    return out;
}
// Short rows instead of the long ones, unless the terms have more than 65,536 different sets of numbers
inline void shorten(MotionPlan& p)
{
    const char*                                 test = std::getenv("GMX5X_ROWS"); // = long: for measurements
    const std::size_t                           most = test && std::string(test) == "long" ? 0 : 65536;
    std::map<std::array<uint32_t, 6>, uint32_t> known;
    std::vector<ShortRow>                       rows;
    std::vector<TermNumbers>                    numbers;
    rows.reserve(p.terms.size());
    for (const TermRow& r : p.terms)
    {
        std::array<uint32_t, 6> bits;
        std::memcpy(bits.data(), r.p, sizeof(bits));
        const auto at = known.emplace(bits, uint32_t(numbers.size()));
        if (at.second) numbers.push_back({ { r.p[0], r.p[1], r.p[2], r.p[3], r.p[4], r.p[5] }, { 0.0f, 0.0f } });
        if (numbers.size() > most) return;
        rows.push_back({ uint32_t(r.a[0] & 1023) | uint32_t(r.a[1]) << 10 | uint32_t(r.a[2]) << 20, uint32_t(r.a[3]) | uint32_t(r.a[0] >> 10) << 10 | at.first->second << 16 });
    }
    if (numbers.empty()) return;
    // the first row of each thread at a place that it knows before it has read the head of its block
    constexpr std::size_t kRound = std::size_t(kUpdateBlock);
    p.shortTerms.assign(kRound * p.blocks.size(), ShortRow{ 0, uint32_t(kNoTerm) << 10 });
    for (std::size_t b = 0; b < p.blocks.size(); ++b)
    {
        BlockHead&        h    = p.blocks[b];
        const auto        from = rows.begin() + 32 * std::ptrdiff_t(h.firstBundle);
        const std::size_t n    = std::size_t(32 * h.nBundles), here = std::min(n, kRound);
        std::copy_n(from, here, p.shortTerms.begin() + std::ptrdiff_t(kRound * b));
        h.firstBundle = int(p.shortTerms.size() / 32) - kUpdateBlock / 32;
        p.shortTerms.insert(p.shortTerms.end(), from + std::ptrdiff_t(here), from + std::ptrdiff_t(n));
    }
    p.numbers = std::move(numbers), p.terms.clear();
}
// Terms of molecules that are too large, restraints that can't ride and the sums over pull groups need a launch in front of the update. Where there is one, few terms add nothing to
// its time, because each bundle has a warp for itself, while the blocks of the update would work on them one after the other. So then all of them stay in that launch. Pull forces that ride are
// an exception from sm_80 on: with the terms in the update, too, a step of T13_umbrella takes 2.2 % less on an A4500, 2.5 % less on an H100 and 0.8 to 1.1 us less on an RTX 4000 SFF Ada (2026-12-26). On a
// V100 no difference was seen.
// Beside a mesh there always is such a launch, for the places of the charges on the mesh and the excluded pairs. That alone is no reason on an Ada: on an RTX 4000 SFF Ada terms that ride are 1 to 2 % of a
// step faster. But a V100 has to get the machine code of every launch from memory again, and with terms the update has a lot of it: there few terms in that launch save 4 to 10 % of a step, 1 to 4 % on
// an H100 and up to 3 % on an A4500 (three boxes with a mesh on 2026-12-26, both ways in one program). Without a mesh it's the other way round, and so it is with more than kFewBesideMesh bundles: riding is
// 1 to 5 % faster there. An A100 hasn't been measured. SOLIS's planner is asked about the box of the run input, so the answer stays the same during a run and after a
// restart. If the lists of the charges refuse that cutoff later on, there may be no mesh after all; then this only costs time.
enum class ChargeWay { None, Mesh, Direct };
inline ChargeWay chargeWay(const System& s, const Card& card)
{
    if (card.arch <= 0 || s.el.form != Coulomb::Ewald) return ChargeWay::None;
    const auto charges = std::count_if(s.charge.begin(), s.charge.end(), [](float q) { return q != 0.0f; });
    const auto found   = ewald::ways(double(s.size()), double(charges), s.box, ewald::shareOf(card), ewald::Wish::fromEnvironment());
    return found.empty() || charges == 0 ? ChargeWay::None : found.front().direct ? ChargeWay::Direct : ChargeWay::Mesh;
}
inline bool besideMesh(const System& s, const Card& card)
{
    return !(card.arch >= 80 && card.arch != 86 && card.arch != 90) && chargeWay(s, card) == ChargeWay::Mesh;
}
// Beside a direct sum in pieces there is such a launch as well. On an RTX 4080 the terms cost 0.2 us in it, but 1.9 us in the update: steps of eight boxes with 192 to 12,680 terms take 0.3 to 1.9 us less with
// the terms there, although steps with virial need one launch more (2026-12-26, state 41). The same on a V100, A4500, A100 and H100, 0.1 to 5.1 us (state 45), except in small boxes on an H100: piecesPay(). Not measured: more terms.
inline bool besidePieces(const System& s, const Card& card)
{
    const auto off = [](const char* name) { const char* e = std::getenv(name); return e && std::string(e) == "0"; };
    return piecesPay(s, card) && !off("GMX5X_MESH_JOINT") && !off("GMX5X_WAVES_PIECES") && chargeWay(s, card) == ChargeWay::Direct; // with these switches the direct sum has no pieces
}
// All blocks of the update wait for the last one, and that is one full of constraints and sites. More blocks with at most 32 lanes of them each, us per step (2026-12-26 and 27, terms beside the pieces):
//                                       W3_POPG_pme   T24_10fs   SLAB_1
//   RTX 4080 (sm_89,  76 processors)      -1.05         -0.5      -0.36
//   A100     (sm_80, 108 processors)      -1.65         -1.00     -1.36
//   H100     (sm_90, 132 processors)      -0.84         -0.56     -0.94
//   A4500    (sm_86,  56 processors)      -1.26         -0.52     +1.38    so not there
//   V100     (sm_70,  80 processors)      -0.47         +1.00     +0.76    so not there; why is not known
// Every other card, and a smaller one of the same type, keeps full blocks until it has been measured. GMX5X_BLOCK_HELD=N: N lanes, 0 no limit, for measurements
inline int fewHeld(const Card& card)
{
    if (const char* const wish = std::getenv("GMX5X_BLOCK_HELD")) return std::atoi(wish) > 0 ? std::min(std::atoi(wish), kMostHeld) : kMostHeld;
    return (card.arch == 80 || card.arch == 89 || card.arch == 90) && card.sms >= kFewHeldFrom ? kFewHeld : kMostHeld;
}
// How many molecules share a block depends on the card, too, but not which beads are in one. besideMesh() and the rule for pull forces do change that, so markBeads() has to get the same card as the parts of the loop: see marksFit()
inline MotionPlan planMotion(const System& s, const Card& card = {})
{
    const int         atOnce = 2 * (card.sms > 0 ? card.sms : 64);
    const char*       test  = std::getenv("GMX5X_TERMS");
    const std::string terms = test ? test : "";
    MotionPlan        plan  = planMotion(s, terms != "apart", atOnce, fewHeld(card));
    std::size_t       all = 0, bundles = 0;
    for (int k = 0; k < kKinds; ++k)
        if (isTerm(Kind(k))) all += s.of(Kind(k)).size(), bundles += (s.of(Kind(k)).size() + 31) / 32;
    const bool sums   = s.pull && (plan.pulls.empty() || card.arch < 80); // the launch is there because of the pull groups, and that is a reason to keep the terms in it
    const bool launch = sums || all > std::size_t(plan.nRiding);
    const bool few    = (launch && bundles <= std::size_t(kFewBundles)) || (bundles <= std::size_t(kFewBesideMesh) && (besideMesh(s, card) || besidePieces(s, card)));
    if (plan.nRiding > 0 && few && terms != "ride") plan = planMotion(s, false, atOnce, fewHeld(card));
    shorten(plan);
    return plan;
}
// The update moves a bead by itself or in a block as markBeads() has marked it (bead::owner). With marks that were made for another card, a bead would move twice or not at all
inline bool marksFit(const System& s, const MotionPlan& plan)
{
    std::vector<char> inBlock(s.word.size(), 0);
    for (int b : plan.beadInput)
        if (b >= 0) inBlock[std::size_t(b)] = 1;
    for (int b : plan.networks.network) inBlock[std::size_t(b)] = 1;
    for (std::size_t i = 0; i < s.word.size(); ++i)
        if (!(s.word[i] & bead::kSite) && (bead::owner(s.word[i]) == kOwnerPlain) == bool(inBlock[i])) return false;
    return true;
}

} // namespace kira
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_MOTION_HPP
