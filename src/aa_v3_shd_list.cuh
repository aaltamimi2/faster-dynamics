// AA-v3 pair list on the GPU (ATLAS): solute and water in one brick half list, every pair exactly once.
//
// The list is one of units. A unit is a water, or one to four bonded atoms of the solute (aaNbMakeUnits): both have about 33 units per nm^3, so
// bricks, cells and columns of the AA-V2 water list serve for everything, and nothing grows with the square of the solute. Each atom of a unit is an
// anchor or a hydrogen that swings around one. Only the ways of anchors use up the buffers of the lists: they are heavy and slow, and what the
// hydrogens do stays within the reach of the anchor (the length of the constraint).
//
//   aaNbPlanKernel     planes between the bricks, so that all bricks cost about the same; units and waters of every brick
//   aaNbSortKernel     both in order of z; units are put back into the box as a whole
//   aaNbSearchKernel   slots of a brick (units first, then waters), the outer list, and the special pairs
//   aaNbPruneKernel    inner list: columns of one unit i with up to 16 partners, in seven kinds
//   aaNbSkinKernel     longest way of an anchor since the lists were made
//
// A pair belongs to the brick that holds the midpoint of the two centres, as an integer fraction of the box (aa_v2_shd_list.cuh): nobody can list it
// twice, and no pair can be left over. In a pair of a unit with a water the unit is always i.
//
// Special pairs: two units with an excluded pair of atoms (1-4 pairs included, they are KIRA's), or with a pair of atom types that does not follow the
// combination rule (NBFIX). They have their own short list with 16 bits that say which pairs of atoms are excluded; the force kernel takes their
// Lennard-Jones constants from the full table. Excluded pairs are never dropped by distance, and every rebuild counts them: if one is out of reach the
// run stops with kFlagSoluteList. The atoms of a unit among themselves are a special pair of the unit with itself.
//
// The solute keeps its canonical order for the whole run (contract, section 2); only waters are moved, at a rebuild. A full buffer sets a bit in
// overflowFlags, and indices stay valid.
#ifndef GMX5X_AA_V3_SHD_LIST_CUH
#define GMX5X_AA_V3_SHD_LIST_CUH

#include "aa_v2_shd_list.cuh"
#include "aa_v3_tilt.hpp"
#include "aa_v3_types.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gmx5x
{
namespace aa
{
namespace v3
{

constexpr int kNbCheckSteps   = 5;  // most steps from one check of the inner list to the next
constexpr int kNbRebuildSteps = 10; // the same for the outer list

// Tilted boxes (aa_v3_tilt.hpp): the bricks cut the block ax * by * cz, and only what lies across a face of it is shifted. Without a tilt all formulas give
// the bits that they gave without these functions.
//
// A slot of a list: number of the unit or water, and above it the image in which the brick sees it, as box vectors to be added: up to two along x, one along
// y and z.
constexpr int      kNbImageBit = 26;
constexpr uint32_t kNbIdMask   = (1u << kNbImageBit) - 1u;
AA_HD uint32_t aaNbImage(int kx, int ky, int kz) { return uint32_t((kx + 2) + 5 * (ky + 1) + 15 * (kz + 1)) << kNbImageBit; }
template<class Tilt> // AaTilt, or AaNoTilt
AA_HD float3 aaNbShift(uint32_t slot, const float3& box, const Tilt& tilt)
{
    const int code = int(slot >> kNbImageBit);
    return aaTiltShift(make_float3(float(code % 5 - 2), float(code / 5 % 3 - 1), float(code / 15 - 1)), box, tilt);
}
// What the rounding took from a - b: `rounded` + this is the difference.
AA_HD float aaNbLost(float a, float b, float rounded)
{
    const float back = rounded - a;
    return (a - (rounded - back)) - (b + back);
}
// The same for the middle of a brick minus a shift. In a tilted box shifts are half an edge, too, and all atoms beyond a face would be up to 5e-7 nm off. In a rectangular one the difference
// is exact until the box changes; then this would help as well (largest single force error of `mix` in a box 1 % larger: 0.8e-5 instead of 1.5e-5), but Commit 2 has other last bits there.
AA_HD float3 aaNbLost(const float3& mid, const float3& shift, const float3& rounded, const AaTilt& tilt)
{
    if (!tilt.any()) return make_float3(0.0f, 0.0f, 0.0f);
    return make_float3(aaNbLost(mid.x, shift.x, rounded.x), aaNbLost(mid.y, shift.y, rounded.y), aaNbLost(mid.z, shift.z, rounded.z));
}
AA_HD float3 aaNbLost(const float3&, const float3&, const float3&, AaNoTilt) { return make_float3(0.0f, 0.0f, 0.0f); }
// What has to be taken from a point at the distance d of another one to get its nearest image,
AA_HD float3 aaNbTurn(const float3& d, const float3& box, const float3& inv, const AaTilt& tilt)
{
    float3 k;
    aaTiltImage(d, box, inv, tilt, k);
    return aaTiltShift(k, box, tilt);
}
// and what has to be taken from a point to put it into the block.
AA_HD float3 aaNbOutside(const float3& x, const float3& box, const float3& inv, const AaTilt& tilt)
{
    float3 k;
    k.z = floorf(x.z * inv.z);
    k.y = floorf((x.y - k.z * (tilt.yz * box.y)) * inv.y);
    k.x = floorf((x.x - k.z * (tilt.xz * box.x) - k.y * (tilt.xy * box.x)) * inv.x);
    return aaTiltShift(k, box, tilt);
}

// ------------------------------------------------------------------------------------------------ units, made once on the host
struct AaNbPartner
{
    int32_t  unit;
    uint32_t mask; // bit 4 a + b: atom a of this unit and atom b of the partner are excluded
};
struct AaNbFix // atom types that don't follow the combination rule with some other type, 32 classes
{
    uint32_t own, want;
};
enum AaNbRule : int
{
    kNbLorentz   = 0, // sigma = sum of two halves, 4 eps = product
    kNbGeometric = 1, // C6 and C12 are products (OPLS)
};
struct AaNbUnits
{
    int32_t                  n = 0;
    std::vector<int4>        atom;      // [n] canonical atoms, rising, -1: none
    std::vector<int4>        anchor;    // [n] the atoms they hang on, -1: none; nearly always atoms of the same unit
    std::vector<float4>      reach;     // [n] how far the unit reaches from each anchor
    std::vector<uint32_t>    types;     // [n] atom types, 8 bits each
    std::vector<uint32_t>    selfMask;  // [n] excluded pairs inside the unit
    std::vector<int32_t>     exclStart; // [n + 1]
    std::vector<AaNbPartner> excl;      // partners in rising order, in both directions
    std::vector<AaNbFix>     fix;       // [n], empty if all types follow the rule
    std::vector<int32_t>     anchors;   // every anchor once
    std::vector<int32_t>     unitOf, place; // [nSolute]
    int32_t                  exclPairs = 0; // pairs of units with an exclusion, each once
    AaNbRule                 rule = kNbLorentz;
    std::vector<float2>      lj;        // [nTypes] sigma / 2 and 2 sqrt(eps), or the roots of C6 and C12
    int32_t                  fixedPairs = 0; // pairs of types that don't follow the rule
};

// Does the rule give the constants of this pair of types? 1e-5 is far above the rounding of the tables and far below any real correction.
inline bool aaNbFollows(AaNbRule rule, const float2& a, const float2& b, double c6, double c12)
{
    double x6, x12;
    if (rule == kNbLorentz)
    {
        const double s = double(a.x) + double(b.x), s6 = s * s * s * s * s * s;
        x6 = double(a.y) * double(b.y) * s6, x12 = x6 * s6;
    }
    else x6 = double(a.x) * double(b.x), x12 = double(a.y) * double(b.y);
    return std::fabs(x6 - c6) <= 1.0e-5 * std::fabs(c6) + 1.0e-14 && std::fabs(x12 - c12) <= 1.0e-5 * std::fabs(c12) + 1.0e-18;
}

// Groups the solute: every heavy atom with its hydrogens, then neighbours along the bonds as long as they have at most four atoms together. Lipids and
// proteins then have 3.1 atoms per unit. Without `join` the heavy atoms stay alone with their hydrogens; such units are smaller, for very small boxes.
inline AaNbUnits aaNbMakeUnits(const AaSystem& s, bool join = true)
{
    struct Bond { int to; float r; };
    const int n = s.nSolute, nt = s.nTypes;
    AaNbUnits u;
    std::vector<std::vector<Bond>> bond(n);
    const auto tie = [&](int i, int j, float r) {
        for (int k = 0; k < 2; ++k, std::swap(i, j))
        {
            bool known = false;
            for (const Bond& b : bond[i]) known = known || b.to == j;
            if (!known) bond[i].push_back({j, r});
        }
    };
    for (const AaConstraint& c : s.constraints) tie(c.i, c.j, c.r0 + 0.001f);
    for (const AaHarmBond& b : s.bonds) tie(b.i, b.j, b.r0 + 0.02f); // a free bond swings

    // stars
    std::vector<int>   carrier(n, -1), of(n, -1);
    std::vector<float> length(n, 0.0f);
    for (int i = 0; i < n; ++i)
    {
        if (s.solHydrogen.empty() || !s.solHydrogen[i]) continue;
        for (const Bond& b : bond[i])
            if (!s.solHydrogen[b.to] && carrier[i] < 0) carrier[i] = b.to, length[i] = b.r;
    }
    std::vector<std::vector<int>> group;
    for (int i = 0; i < n; ++i)
    {
        if (carrier[i] >= 0) continue;
        std::vector<int> g(1, i);
        for (const Bond& b : bond[i])
        {
            if (carrier[b.to] != i) continue;
            if (g.size() == 4) group.push_back(g), g.clear(); // methane, ammonium: the last hydrogens are units of their own, on a foreign anchor
            g.push_back(b.to);
        }
        group.push_back(g);
    }
    for (size_t g = 0; g < group.size(); ++g)
        for (int a : group[g]) of[a] = int(g);

    // neighbours, molecule by molecule
    if (join)
    {
        const auto around = [&](int g, auto&& f) {
            for (int a : group[g])
                for (const Bond& b : bond[a])
                    if (of[b.to] != g) f(of[b.to]);
        };
        std::vector<char> done(group.size(), 0);
        for (size_t start = 0; start < group.size(); ++start)
        {
            if (done[start]) continue;
            std::vector<int> mol(1, int(start));
            done[start] = 1;
            for (size_t k = 0; k < mol.size(); ++k) around(mol[k], [&](int h) { if (!done[h]) done[h] = 1, mol.push_back(h); });
            std::sort(mol.begin(), mol.end());
            for (bool again = mol.size() > 1; again;)
            {
                again = false;
                for (size_t size = 4; size >= 2 && !again; --size)
                {
                    for (int g : mol)
                    {
                        if (group[g].empty() || group[g].size() >= size) continue;
                        int best = -1, bestFree = INT_MAX; // the partner that has the fewest others
                        around(g, [&](int h) {
                            if (group[h].size() + group[g].size() != size) return;
                            int free = 0;
                            around(h, [&](int k) { free += k != g && group[k].size() + group[h].size() <= 4 ? 1 : 0; });
                            if (free < bestFree || (free == bestFree && h < best)) best = h, bestFree = free;
                        });
                        if (best < 0) continue;
                        for (int a : group[best]) group[g].push_back(a), of[a] = g;
                        group[best].clear(), again = true;
                    }
                }
            }
        }
    }
    std::vector<std::vector<int>> kept;
    for (auto& g : group)
        if (!g.empty()) std::sort(g.begin(), g.end()), kept.push_back(std::move(g));
    std::sort(kept.begin(), kept.end()); // by the first atom, so that neighbours in a chain have neighbouring numbers

    // numbers of the types that need the table
    std::vector<char> used(nt, 0);
    for (int i = 0; i < n; ++i) used[s.solType[i]] = 1;
    std::vector<float2> lj[2];
    int                 misfits[2] = {0, 0};
    for (int r = 0; r < 2; ++r)
    {
        lj[r].resize(nt);
        for (int k = 0; k < nt; ++k)
        {
            const double c6 = s.c6[size_t(k) * nt + k], c12 = s.c12[size_t(k) * nt + k];
            const bool   some = c6 > 0.0 && c12 > 0.0;
            if (r == kNbGeometric) lj[r][k] = make_float2(float(std::sqrt(std::max(c6, 0.0))), float(std::sqrt(std::max(c12, 0.0))));
            else lj[r][k] = make_float2(some ? float(0.5 * std::pow(c12 / c6, 1.0 / 6.0)) : 0.0f, some ? float(c6 / std::sqrt(c12)) : 0.0f);
        }
        for (int i = 0; i < nt; ++i)
            for (int j = i; j < nt; ++j)
                if (used[i] && used[j] && !aaNbFollows(AaNbRule(r), lj[r][i], lj[r][j], s.c6[size_t(i) * nt + j], s.c12[size_t(i) * nt + j])) ++misfits[r];
    }
    u.rule = misfits[kNbGeometric] < misfits[kNbLorentz] ? kNbGeometric : kNbLorentz;
    u.lj = lj[u.rule], u.fixedPairs = misfits[u.rule];
    std::vector<AaNbFix> fixOf(nt, AaNbFix{0u, 0u});
    if (u.fixedPairs > 0)
    {
        std::vector<int> number(nt, -1);
        int              many = 0;
        const auto       bit  = [&](int k) { if (number[k] < 0) number[k] = many++; return 1u << (number[k] % 32); }; // two types may share a bit: then a pair is special without need
        for (int i = 0; i < nt; ++i)
            for (int j = i; j < nt; ++j)
                if (used[i] && used[j] && !aaNbFollows(u.rule, u.lj[i], u.lj[j], s.c6[size_t(i) * nt + j], s.c12[size_t(i) * nt + j]))
                {
                    const uint32_t a = bit(i), b = bit(j);
                    fixOf[i].own |= a, fixOf[j].own |= b, fixOf[i].want |= b, fixOf[j].want |= a;
                }
    }

    u.n = int32_t(kept.size());
    u.unitOf.assign(n, -1), u.place.assign(n, 0);
    u.exclStart.assign(size_t(u.n) + 1, 0);
    for (int g = 0; g < u.n; ++g)
    {
        int      atom[4] = {-1, -1, -1, -1}, anchor[4] = {-1, -1, -1, -1};
        float    reach[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t types = 0u;
        AaNbFix  fix{0u, 0u};
        int      many = 0;
        for (size_t k = 0; k < kept[g].size(); ++k)
        {
            const int i = kept[g][k], on = carrier[i] < 0 ? i : carrier[i];
            atom[k] = i, types |= uint32_t(s.solType[i]) << (8 * k), u.unitOf[i] = g, u.place[i] = int(k);
            fix.own |= fixOf[s.solType[i]].own, fix.want |= fixOf[s.solType[i]].want;
            int q = 0;
            while (q < many && anchor[q] != on) ++q;
            if (q == many) anchor[many++] = on;
            reach[q] = std::max(reach[q], length[i]);
        }
        u.atom.push_back(make_int4(atom[0], atom[1], atom[2], atom[3]));
        u.anchor.push_back(make_int4(anchor[0], anchor[1], anchor[2], anchor[3]));
        u.reach.push_back(make_float4(reach[0], reach[1], reach[2], reach[3]));
        u.types.push_back(types);
        if (u.fixedPairs > 0) u.fix.push_back(fix);
    }
    for (int i = 0; i < n; ++i)
        if (carrier[i] < 0) u.anchors.push_back(i);
    // exclusions
    u.selfMask.assign(u.n, 0u);
    std::vector<AaNbPartner> row;
    for (int g = 0; g < u.n; ++g)
    {
        row.clear();
        for (size_t k = 0; k < kept[g].size(); ++k)
        {
            const int i = kept[g][k];
            if (s.exclStart.empty()) break;
            for (int e = s.exclStart[i]; e < s.exclStart[i + 1]; ++e)
            {
                const int      j = s.exclAtom[e], w = u.unitOf[j];
                const uint32_t b = 1u << (4 * int(k) + u.place[j]);
                if (j == i) continue;
                if (w == g)
                {
                    u.selfMask[g] |= b;
                    continue;
                }
                size_t q = 0;
                while (q < row.size() && row[q].unit != w) ++q;
                if (q == row.size()) row.push_back({w, 0u});
                row[q].mask |= b;
            }
        }
        std::sort(row.begin(), row.end(), [](const AaNbPartner& a, const AaNbPartner& b) { return a.unit < b.unit; });
        u.excl.insert(u.excl.end(), row.begin(), row.end());
        u.exclStart[g + 1] = int32_t(u.excl.size());
    }
    u.exclPairs = int32_t(u.excl.size() / 2);
    return u;
}

// Middle of the anchors of a unit, beside its first one, and the radius of a sphere that holds all its atoms.
AA_HD float4 aaNbSphere(const float4* xq, const int4& anchor, const float4& reach, const float3& box, const float3& inv, const AaTilt& tilt)
{
    const int   id[4] = {anchor.x, anchor.y, anchor.z, anchor.w};
    const float far[4] = {reach.x, reach.y, reach.z, reach.w};
    const float4 p = xq[id[0]];
    float        d[4][3] = {}, c[3] = {0.0f, 0.0f, 0.0f};
    int          n = 1;
    for (; n < 4 && id[n] >= 0; ++n)
    {
        const float4 q = xq[id[n]];
        const float3 way = aaTiltImage(make_float3(q.x - p.x, q.y - p.y, q.z - p.z), box, inv, tilt);
        d[n][0] = way.x, d[n][1] = way.y, d[n][2] = way.z;
        c[0] += d[n][0], c[1] += d[n][1], c[2] += d[n][2];
    }
    if (n > 1) c[0] *= 1.0f / float(n), c[1] *= 1.0f / float(n), c[2] *= 1.0f / float(n);
    float r = 0.0f;
    for (int k = 0; k < n; ++k)
    {
        const float x = d[k][0] - c[0], y = d[k][1] - c[1], z = d[k][2] - c[2];
        r = fmaxf(r, sqrtf(x * x + y * y + z * z) + far[k]);
    }
    return make_float4(p.x + c[0], p.y + c[1], p.z + c[2], r);
}

// ------------------------------------------------------------------------------------------------------------- launches
constexpr uint32_t kNbListInput = kBufSolX | kBufWatX | kBufSolV | kBufWatV | kBufBox | kBufSkin | kBufLists;
constexpr AaLaunchInfo kAaNbLaunches[] = {
    // name, reads, adds, writes, when
    {"nb skin", kBufSolX | kBufWatX | kBufSolV | kBufWatV | kBufLists, 0u, kBufSkin, kCheckSteps},
    {"nb plan", kNbListInput, 0u, kBufLists, kRebuild},
    {"nb sort", kNbListInput, 0u, kBufLists, kRebuild},
    {"nb search", kNbListInput, 0u, kBufLists | kBufSolX | kBufWatX | kBufWatV, kRebuild},
    {"nb prune", kBufSolX | kBufWatX | kBufBox | kBufSkin | kBufLists, 0u, kBufLists | kBufSkin, kCheckSteps},
    {"nb forces", kBufSolX | kBufWatX | kBufBox | kBufLists, kBufSolFNb | kBufWatFNb | kBufAcc, 0u, kEveryStep},
};

#ifdef __CUDACC__

constexpr int kNbMaxSlots  = 2048; // units and waters that a brick sees in the outer list
constexpr int kNbCellBit   = 12;   // in AaNbView::outer.x: above the number of units
constexpr int kNbMaxActive = 1023; // units, and waters, that it sees in the inner list: 10 bits in AaNbPruneMem::head
constexpr int kNbMaxRuns   = 1024; // runs of up to 32 units or waters that a brick tests
constexpr int kNbMaxHome   = 1024; // units, and waters, of a brick
constexpr int kNbRow       = kShdRow;
constexpr int kNbGroups    = kNbMaxSlots / 32;
constexpr int kNbWays      = 6;
constexpr float kNbLeast   = 0.4f; // a brick counts for the planes with at least this share of the mean cost per volume,
constexpr float kNbMost    = 4.0f; // and at most with this one
constexpr uint32_t kNbSelfSkip = 0xf731u; // inside a unit: pairs 4 a + b with a >= b
// The search and prune kernels run with two blocks of 512 threads on a multiprocessor or, where the shared memory of only one fits, with one of 1024.
// That leaves 64 registers for a thread, too few on sm_70 and sm_75: these run single blocks of 512.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr int kNbListThreads = 512;
#else
constexpr int kNbListThreads = 1024;
#endif
static_assert(kNbMaxSlots < 65536 && kNbMaxActive < 1024, "places in a brick are kept in 16 bits, those of the inner list for a moment in 10");

// Kinds of columns. Middle and far as for AaShdKind: no two atoms come nearer than the shortest distance of the smooth polynomials before the next prune.
enum AaNbKind : int
{
    kNbUnits       = 0, // two units
    kNbUnitsSmall  = 1, // two units that have at most three atoms each: 9 pairs of atoms instead of 16
    kNbUnitWater   = 2, // a unit i and waters
    kNbSmallWater  = 3, // the same with at most three atoms in the unit
    kNbNear        = 4, // two waters
    kNbMiddle      = 5,
    kNbFar         = 6,
    kNbKinds       = 7,
};
// What one partner for each of the 32 columns of a chunk costs in the force kernel, for the planes and the order of the bricks: tens of instructions of a
// warp, counted on sm_89, with the share of what a chunk costs by itself. That kernel issues nearly as many as a multiprocessor can, so its time goes
// with them.
AA_HD constexpr uint32_t aaNbCost(int kind)
{
    return kind == kNbUnits ? 107u : kind == kNbUnitsSmall ? 58u : kind == kNbUnitWater ? 62u : kind == kNbSmallWater ? 44u : kind == kNbNear ? 36u : kind == kNbMiddle ? 29u : 12u;
}

struct AaNbView // what the kernels get
{
    int32_t nUnits, nWaters, nSolute, nAnchors, nBricks, nTypes;
    int32_t nx, ny, nz;
    int32_t capUnits, capWaters;             // of the brick itself
    int32_t capSlots, capCells, capSpecial;  // of a brick in the outer list
    int32_t capActive, capMore, capCols, capInner, capPick; // in the inner list: units and waters, further anchors, columns, pairs, special pairs
    int32_t pool;                            // bytes of shared memory that the force kernel has for units and waters
    int32_t exclPairs, hasFix;
    int32_t inside;                          // near pairs of waters are of kNbInside
    int32_t costHome[2], costSeen[2], costPairs; // what the planes balance: units and waters of a brick, those in its inner list, and its pairs (aaNbCost)
    float   rOuter, rInner;                  // cutoff and skin; the radii of the two units or the reaches of the two anchors come on top
    float   rWater, rWaterMiddle, rWaterFar; // two oxygens in the inner list, and where the kinds begin
    float   rMost, dOH;                      // largest radius of a unit or water
    float   skinOuter, skinInner, dt;
    float   slack[3];                        // how far a plane may leave its place in an even grid, in widths of a brick
    AaTilt     tilt;                         // of the box
    AaTiltBins tiltBins;                     // the same for positions as 32-bit fractions
    // topology
    const int4*        atom;
    const int4*        anchor;
    const float4*      reach;
    const uint32_t*    types;
    const uint32_t*    selfMask;
    const int32_t*     exclStart;
    const AaNbPartner* excl;
    const AaNbFix*     fix;
    const int32_t*     anchors;
    // planes in bins
    uint32_t* planeX;    // [nx + 1]; planeY and planeZ follow behind it
    uint32_t* planeY;    // [nx][ny + 1]
    uint32_t* planeZ;    // [nx * ny][nz + 1]
    uint32_t* order;     // [nBricks][capUnits + capWaters] units, then waters of each brick
    uint32_t* filled;    // [nBricks][2] how many; zero between two rebuilds
    int4*     home;      // [nBricks] first unit in unitOrder, units, first water, waters
    int32_t*  unitOrder; // [nUnits] sorted
    float4*   sphere;    // [nUnits] centre in the box and radius at the last rebuild
    // sorted copies for a moment
    float4*   tmpX;      // [nSolute]
    float4*   tmpW[6];   // [nWaters] O, H1, H2, their velocities
    int32_t*  tmpId;
    // outer list
    int4*     outer;     // [nBricks] slots with units | cells of units << 12, slots at all (waters begin at the next multiple of 32), all cells, special pairs
    uint32_t* slot;      // [nBricks][capSlots] unit or water, image above kNbImageBit
    uint4*    cell;      // [nBricks][capCells] eight 16-bit places: i, then seven partners (capSlots: none)
    uint2*    special;   // [nBricks][capSpecial] places i | j << 16; excluded pairs | pairs to be skipped << 16
    // inner list
    int4*     inner;     // [nBricks] units, waters, units and waters of its own
    uint4*    parts;     // [nBricks][2] per kind: chunks | chunks with more than 8 rows << 16; the last number: special pairs
    uint32_t* active;    // [nBricks][capActive] units, then waters
    uint32_t* head;      // [nBricks][capCols] place of i | partners << 16
    uint4*    cols;      // [nBricks][2 * capCols] chunks of 32 columns: the first 8 partners of each, then the last 8. Waters count from the first water
    uint2*    pick;      // [nBricks][capPick] as `special`, with waters and units of the inner list
    uint32_t* cost;      // [nBricks]
    uint32_t* launch;    // [nBricks] the brick that each block of the force kernel takes
    int32_t   partnerFrom; // blocks from this one on share a multiprocessor with one of the first; a number beyond all blocks: no such rule
    // guard
    float4*   refOuterW; // [nWaters]
    float4*   refInnerW;
    float4*   refOuterS; // [nSolute]
    float4*   refInnerS;
    float4*   refBox;    // [2] the box at that time: of the last rebuild and of the last prune
    uint32_t* skinFlags; // [4]: rebuild needed, prune needed, longest way since rebuild and since prune at the last check (float bits)
    uint32_t* ways;      // [kNbWays][2]
    int32_t*  stale;     // [1]
    int32_t*  done;      // [1]
    int32_t*  found;     // [1] excluded pairs of units in the outer list, of the bricks that are through
    int32_t*  made;      // [2] rebuilds and prunes since the start
};

AA_HD int aaNbPlaneCount(const AaNbView& v) { return v.nx + 1 + v.nx * (v.ny + 1) + v.nx * v.ny * (v.nz + 1); }
AA_HD size_t aaNbPlanBytes(const AaNbView& v) { return (size_t(aaNbPlaneCount(v)) + size_t(v.nx) + size_t(v.nx) * v.ny) * sizeof(uint32_t); }

// The part between two planes that x belongs to, from the place in an even grid.
AA_HD int aaNbPart(uint32_t x, const uint32_t* plane, int parts)
{
    int p = int(x * uint32_t(parts) >> (32 - kShdBinShift));
    while (p + 1 < parts && plane[p + 1] <= x) ++p;
    while (p > 0 && plane[p] > x) --p;
    return p;
}

// Brick k in bins.
AA_HD void aaNbBrickBins(const AaNbView& v, int k, uint32_t (&lo)[3], uint32_t (&hi)[3])
{
    const int    strip = k / v.nz, slab = strip / v.ny;
    const size_t y = size_t(slab) * (v.ny + 1) + strip % v.ny, z = size_t(strip) * (v.nz + 1) + k % v.nz;
    lo[0] = v.planeX[slab], hi[0] = v.planeX[slab + 1];
    lo[1] = v.planeY[y], hi[1] = v.planeY[y + 1];
    lo[2] = v.planeZ[z], hi[2] = v.planeZ[z + 1];
}

// Where plane k goes, so that all parts cost the same. cost(d, row, j): that of part j between the planes of a row in direction d. Costs are taken as
// spread evenly between the planes of before.
#ifdef __CUDACC__
#pragma nv_exec_check_disable // the planner calls it on the host with a function for the host
#endif
template<class Cost>
AA_HD uint32_t aaNbMovedPlane(const AaNbView& v, const uint32_t* planes, int k, Cost&& cost)
{
    const int             kx = v.nx + 1, ky = v.nx * (v.ny + 1), d = k < kx ? 0 : k < kx + ky ? 1 : 2, parts = d == 0 ? v.nx : d == 1 ? v.ny : v.nz;
    const int             q = k - (d > 0 ? kx : 0) - (d > 1 ? ky : 0), row = q / (parts + 1), p = q % (parts + 1);
    const uint32_t* const old = planes + (k - p);
    if (p == 0 || p == parts) return old[p];
    uint32_t all = 0u;
    for (int j = 0; j < parts; ++j) all += cost(d, row, j);
    const float want  = float(all) * float(p) / float(parts);
    uint32_t    below = 0u;
    int         j     = 0;
    for (uint32_t z; j < parts - 1 && float(below + (z = cost(d, row, j))) < want; ++j) below += z;
    const float lo = float(old[j]), hi = float(old[j + 1]), wide = float(kShdBins) / float(parts);
    const float x = lo + (hi - lo) * fminf((want - float(below)) / float(cost(d, row, j)), 1.0f);
    return uint32_t(fminf(fmaxf(x, (float(p) - v.slack[d]) * wide), (float(p) + v.slack[d]) * wide) + 0.5f);
}
// The cost of a brick for the planes: at least and at most so many times its share of the volume, so that no brick becomes too thin or too wide.
AA_HD uint32_t aaNbPlaneCost(const AaNbView& v, int brick, uint32_t cost, float perBin)
{
    uint32_t lo[3], hi[3];
    aaNbBrickBins(v, brick, lo, hi);
    const float even = perBin * float(hi[0] - lo[0]) * float(hi[1] - lo[1]) * float(hi[2] - lo[2]);
    return uint32_t(fminf(fmaxf(float(cost), kNbLeast * even), kNbMost * even)) + 1u;
}

// As aaShdScan of AA-V2: replaces x by the sum over the lower threads of the block, returns the sum over all. Here each lane looks up the sum of one of
// the warps, up to 32 of them, instead of all lanes going through all.
template<typename U>
AA_D U aaNbScan(U& x, U* __restrict__ s_warp)
{
    const int  lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nWarp = blockDim.x >> 5;
    const auto sums = [&](U y) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            const U z = __shfl_up_sync(0xffffffffu, y, o);
            if (lane >= o) y += z;
        }
        return y;
    };
    const U y = sums(x);
    if (lane == 31) s_warp[warp] = y;
    __syncthreads();
    const U all = sums(lane < nWarp ? s_warp[lane] : U(0)), below = __shfl_sync(0xffffffffu, all, warp ? warp - 1 : 0);
    x = (warp ? below : U(0)) + y - x;
    __syncthreads();
    return __shfl_sync(0xffffffffu, all, 31);
}

// Place along an edge as a 32-bit fraction. In a tilted box x has to lie in the block already.
AA_D uint32_t aaNbFraction(float x, float inv, const AaTilt& tilt) { return tilt.any() ? aaTiltFraction32(x, inv) : aaShdFraction(x, inv); }

// Puts every unit and every water into a brick. Before that the planes move to where all bricks count the same, by what the last prune has written to
// AaNbView::cost. In a large system that is what a brick holds, so that all fill the shared memory alike; in a small one it is their time in the force
// kernel, because the slowest brick decides (a membrane costs more than twice as much per volume as water). Every block finds the same planes; the last
// one keeps them.
__global__ void aaNbPlanKernel(AaWaterArrays W, AaSoluteArrays S, AaNbView v, const AaBoxState* __restrict__ d_box, int conditional, AaAccumulators* __restrict__ d_acc)
{
    if (conditional && v.skinFlags[0] == 0u) return;
    __shared__ uint32_t s_warp[kShdMostWarps];
    __shared__ uint32_t s_last;
    __shared__ unsigned long long s_all;
    const int        t = threadIdx.x, T = blockDim.x, strips = v.nx * v.ny, nPlane = aaNbPlaneCount(v), kx = v.nx + 1, ky = v.nx * (v.ny + 1);
    const AaBoxState b = *d_box;
    uint32_t* const  s_plane = reinterpret_cast<uint32_t*>(aaShdMem);
    uint32_t* const  s_slab  = s_plane + nPlane;
    uint32_t* const  s_strip = s_slab + v.nx;

    for (int k = t; k < v.nx + strips; k += T) s_slab[k] = 0u;
    if (t == 0) s_all = 0ull;
    __syncthreads();
    unsigned long long mine = 0ull;
    for (int k = t; k < v.nBricks; k += T) mine += v.cost[k];
    atomicAdd(&s_all, mine);
    __syncthreads();
    const float perBin = float(s_all) / (float(kShdBins) * float(kShdBins) * float(kShdBins)); // 0: no prune yet, the planes of the host stay
    const auto  cost   = [&](int k) { return aaNbPlaneCost(v, k, v.cost[k], perBin); };
    for (int k = t; k < v.nBricks; k += T)
    {
        const uint32_t n = cost(k);
        atomicAdd(&s_strip[k / v.nz], n), atomicAdd(&s_slab[k / (v.ny * v.nz)], n);
    }
    __syncthreads();
    for (int k = t; k < nPlane; k += T)
        s_plane[k] = s_all == 0ull ? v.planeX[k] : aaNbMovedPlane(v, v.planeX, k, [&](int d, int row, int j) { return d == 0 ? s_slab[j] : d == 1 ? s_strip[row * v.ny + j] : cost(row * v.nz + j); });
    __syncthreads();

    const int w = int(blockIdx.x) * T + t, u = w - v.nWaters;
    if (u < v.nUnits)
    {
        float4 o = u < 0 ? W.wO[w] : aaNbSphere(S.xq, v.anchor[u], v.reach[u], b.box, b.invBox, v.tilt);
        if (v.tilt.any()) // all three axes at once: one by itself could round to the other side of a face
        {
            const float3 out = aaNbOutside(make_float3(o.x, o.y, o.z), b.box, b.invBox, v.tilt);
            o.x -= out.x, o.y -= out.y, o.z -= out.z;
        }
        const int      i  = aaNbPart(aaNbFraction(o.x, b.invBox.x, v.tilt) >> kShdBinShift, s_plane, v.nx);
        const int      j  = i * v.ny + aaNbPart(aaNbFraction(o.y, b.invBox.y, v.tilt) >> kShdBinShift, s_plane + kx + i * (v.ny + 1), v.ny);
        const int      k  = j * v.nz + aaNbPart(aaNbFraction(o.z, b.invBox.z, v.tilt) >> kShdBinShift, s_plane + kx + ky + j * (v.nz + 1), v.nz);
        const uint32_t at = atomicAdd(&v.filled[2 * k + (u < 0 ? 1 : 0)], 1u);
        uint32_t* const to = v.order + size_t(k) * (v.capUnits + v.capWaters);
        if (u >= 0 && at < uint32_t(v.capUnits)) to[at] = uint32_t(u);
        if (u < 0 && at < uint32_t(v.capWaters)) to[v.capUnits + at] = uint32_t(w);
    }
    __threadfence(); // the last block reads what all threads of all blocks have counted
    __syncthreads();
    if (t == 0) s_last = atomicAdd(v.done, 1) == int(gridDim.x) - 1 ? 1u : 0u;
    __syncthreads();
    if (s_last == 0u) return;

    if (t == 0) *v.done = 0;
    for (int k = t; k < nPlane; k += T) v.planeX[k] = s_plane[k];
    uint32_t baseU = 0u, baseW = 0u;
    for (int k0 = 0; k0 < v.nBricks; k0 += T)
    {
        const int      k = k0 + t;
        const uint32_t nU = k < v.nBricks ? v.filled[2 * k] : 0u, nW = k < v.nBricks ? v.filled[2 * k + 1] : 0u;
        uint32_t       xU = nU, xW = nW;
        const uint32_t allU = aaNbScan(xU, s_warp), allW = aaNbScan(xW, s_warp);
        if (k < v.nBricks)
        {
            v.home[k] = make_int4(int(baseU + xU), int(nU), int(baseW + xW), int(nW));
            v.filled[2 * k] = 0u, v.filled[2 * k + 1] = 0u;
            if (nU > uint32_t(v.capUnits) || nW > uint32_t(v.capWaters)) atomicOr(&d_acc->overflowFlags, int(kFlagCellOverflow));
        }
        baseU += allU, baseW += allW;
    }
}

__global__ void aaNbSortKernel(AaWaterArrays W, AaSoluteArrays S, AaNbView v, const AaBoxState* __restrict__ d_box, int conditional)
{
    if (conditional && v.skinFlags[0] == 0u) return;
    __shared__ uint32_t s_z[kNbMaxHome];
    __shared__ int      s_id[kNbMaxHome];
    const int        t = threadIdx.x, T = blockDim.x;
    const AaBoxState b = *d_box;
    const int4       home = v.home[blockIdx.x];
    const uint32_t* const mine = v.order + size_t(blockIdx.x) * (v.capUnits + v.capWaters);
    const auto       rank = [&](int k, int n) {
        const uint32_t z  = s_z[k];
        const int      id = s_id[k];
        int            r  = 0;
        for (int q = 0; q < n; ++q)
        {
            const uint32_t y = s_z[q];
            r += (y < z || (y == z && s_id[q] < id)) ? 1 : 0;
        }
        return r;
    };
    // units: whole, the centre in the box
    const int nU = min(home.y, v.capUnits);
    for (int k = t; k < nU; k += T)
    {
        const int    u = int(mine[k]);
        const int4   a = v.atom[u];
        const float4 p = S.xq[v.anchor[u].x], c = aaNbSphere(S.xq, v.anchor[u], v.reach[u], b.box, b.invBox, v.tilt);
        const float3 out = aaNbOutside(make_float3(c.x, c.y, c.z), b.box, b.invBox, v.tilt);
        const int    atom[4] = {a.x, a.y, a.z, a.w};
        for (int q = 0; q < 4 && atom[q] >= 0; ++q)
        {
            float4       x = S.xq[atom[q]];
            const float3 turn = aaNbTurn(make_float3(x.x - p.x, x.y - p.y, x.z - p.z), b.box, b.invBox, v.tilt);
            x.x -= turn.x + out.x, x.y -= turn.y + out.y, x.z -= turn.z + out.z;
            v.tmpX[atom[q]] = x;
        }
        v.sphere[u] = make_float4(c.x - out.x, c.y - out.y, c.z - out.z, c.w);
        s_z[k] = aaShdFraction(c.z, b.invBox.z), s_id[k] = u;
    }
    __syncthreads();
    for (int k = t; k < home.y; k += T) v.unitOrder[home.x + (k < nU ? rank(k, nU) : k)] = int(mine[min(k, nU - 1)]); // what does not fit is some other unit: the run stops
    __syncthreads();
    // waters
    const uint32_t* const water = mine + v.capUnits;
    const int             nW = min(home.w, v.capWaters);
    for (int k = t; k < nW; k += T)
    {
        const uint32_t w = water[k];
        s_z[k] = aaShdFraction(W.wO[w].z, b.invBox.z), s_id[k] = W.origIdx[w];
    }
    __syncthreads();
    for (int k = t; k < home.w; k += T)
    {
        const uint32_t w   = water[min(k, nW - 1)];
        const int      dst = home.z + (k < nW ? rank(k, nW) : k);
        float4         o = W.wO[w], h1 = W.wH1[w], h2 = W.wH2[w];
        const float3 t1 = aaNbTurn(make_float3(h1.x - o.x, h1.y - o.y, h1.z - o.z), b.box, b.invBox, v.tilt);
        const float3 t2 = aaNbTurn(make_float3(h2.x - o.x, h2.y - o.y, h2.z - o.z), b.box, b.invBox, v.tilt);
        const float3 out = aaNbOutside(make_float3(o.x, o.y, o.z), b.box, b.invBox, v.tilt);
        h1.x -= t1.x, h1.y -= t1.y, h1.z -= t1.z;
        h2.x -= t2.x, h2.y -= t2.y, h2.z -= t2.z;
        o.x -= out.x, o.y -= out.y, o.z -= out.z;
        h1.x -= out.x, h1.y -= out.y, h1.z -= out.z;
        h2.x -= out.x, h2.y -= out.y, h2.z -= out.z;
        v.tmpW[0][dst] = o, v.tmpW[1][dst] = h1, v.tmpW[2][dst] = h2;
        v.tmpW[3][dst] = W.vO[w], v.tmpW[4][dst] = W.vH1[w], v.tmpW[5][dst] = W.vH2[w];
        v.tmpId[dst] = W.origIdx[w];
    }
}

struct AaNbSearchMem
{
    float4   x[kNbMaxSlots];                // from the middle of the brick; w: radius
    float4   mid[kNbGroups], half[kNbGroups]; // boxes around 32 slots each; mid.w: their largest radius
    uint32_t first[kNbMaxRuns], mask[kNbMaxRuns], at[kNbMaxRuns];
    uint32_t warp[kShdMostWarps];
    int      next, cells, cellsW, special, excluded; // cells of units, cells of waters
    volatile uint32_t low[3], wide[3]; // the brick in bins
    volatile float    inv[3];
    volatile int      flags;
    volatile int      runs, unitRuns; // runs of candidates, and those of units among them. These and the next are read again where they are needed
    volatile int      nU, wS, ns;     // slots with units, the first slot with a water, all slots
};

// Square of the shortest way from a brick (middle, half edges) to any image of another one, or a large number if none is nearer than `halo` along an axis.
AA_D float aaNbTiltedGap(const uint32_t (&lo)[3], const uint32_t (&hi)[3], const float3& mid, const float3& half, float halo, const float3& box, const AaTilt& tilt)
{
    const float  part = 0.5f / kShdBins;
    const float3 h = make_float3(half.x + float(hi[0] - lo[0]) * part * box.x, half.y + float(hi[1] - lo[1]) * part * box.y, half.z + float(hi[2] - lo[2]) * part * box.z);
    const float3 d = make_float3(float(lo[0] + hi[0]) * part * box.x - mid.x, float(lo[1] + hi[1]) * part * box.y - mid.y, float(lo[2] + hi[2]) * part * box.z - mid.z);
    const float  far = halo + 0.02f; // the exact limit is the caller's
    float        least = 1.0e30f;
    aaTiltImages(d, make_float3(h.x + far, h.y + far, h.z + far), box, tilt, [&](int kx, int ky, int kz) {
        const float3 k = aaTiltShift(make_float3(float(kx), float(ky), float(kz)), box, tilt);
        const float  x = fmaxf(fabsf(d.x + k.x) - h.x, 0.0f), y = fmaxf(fabsf(d.y + k.y) - h.y, 0.0f), z = fmaxf(fabsf(d.z + k.z) - h.z, 0.0f);
        least = fminf(least, x * x + y * y + z * z);
    });
    return least;
}

__global__ void __launch_bounds__(kNbListThreads, 1) aaNbSearchKernel(AaWaterArrays W, AaSoluteArrays S, AaNbView v, const AaBoxState* __restrict__ d_box, int conditional, AaAccumulators* __restrict__ d_acc)
{
    if (conditional && v.skinFlags[0] == 0u) return;
    AaNbSearchMem& mem = *reinterpret_cast<AaNbSearchMem*>(aaShdMem);
    float4(&s_x)[kNbMaxSlots] = mem.x;
    uint32_t(&s_first)[kNbMaxRuns] = mem.first, (&s_mask)[kNbMaxRuns] = mem.mask, (&s_at)[kNbMaxRuns] = mem.at;
    uint32_t(&s_warp)[kShdMostWarps] = mem.warp;
    const int        brick = blockIdx.x, t = threadIdx.x, T = blockDim.x, lane = t & 31, warp = t >> 5, nWarp = T >> 5;
    const AaBoxState b = *d_box;
    const float      box[3] = {b.box.x, b.box.y, b.box.z}, inv[3] = {b.invBox.x, b.invBox.y, b.invBox.z};
    if (t == 0) mem.flags = 0;
    const auto       flag = [&](uint32_t f) { if (t == 0) mem.flags = mem.flags | int(f); }; // all threads find the same

    // sorted waters and whole units go back to their arrays; everybody else reads the copies
    const int4 mine = v.home[brick];
    for (int k = mine.z + t; k < mine.z + mine.w; k += T)
    {
        const float4 o = v.tmpW[0][k];
        W.wO[k] = o, v.refOuterW[k] = o;
        W.wH1[k] = v.tmpW[1][k], W.wH2[k] = v.tmpW[2][k];
        W.vO[k] = v.tmpW[3][k], W.vH1[k] = v.tmpW[4][k], W.vH2[k] = v.tmpW[5][k];
        W.origIdx[k] = v.tmpId[k];
    }
    for (int k = mine.x + t; k < mine.x + mine.y; k += T)
    {
        const int4 a = v.atom[v.unitOrder[k]];
        const int  atom[4] = {a.x, a.y, a.z, a.w};
        for (int q = 0; q < 4 && atom[q] >= 0; ++q)
        {
            const float4 x = v.tmpX[atom[q]];
            S.xq[atom[q]] = x, v.refOuterS[atom[q]] = x;
        }
        if (!(v.sphere[v.unitOrder[k]].w <= v.rMost)) atomicOr(&d_acc->overflowFlags, int(kFlagSoluteList)); // a molecule has come apart: the bricks don't look that far
    }
    if (brick == 0 && t == 0) v.refBox[0] = make_float4(box[0], box[1], box[2], 0.0f);

    uint32_t lo[3], hi[3];
    aaNbBrickBins(v, brick, lo, hi);
    const float reachMost = v.rOuter + 2.0f * v.rMost, halo = 0.5f * reachMost + kShdMargin, halo2 = halo * halo;
    float       mid[3], half[3];
    if (t == 0)
    {
#pragma unroll
        for (int d = 0; d < 3; ++d) mem.low[d] = lo[d], mem.wide[d] = hi[d] - lo[d], mem.inv[d] = inv[d]; // for the few pairs near a face, so that they take no registers in the loops
    }
    for (int d = 0; d < 3; ++d)
    {
        const float step = box[d] * (1.0f / kShdBins);
        mid[d]  = 0.5f * float(lo[d] + hi[d]) * step;
        half[d] = 0.5f * float(hi[d] - lo[d]) * step;
        // a unit may be near a brick in one image only, and a pair may be in range in one image only
        if (!(2.0f * (half[d] + halo) < box[d]) || !(2.0f * reachMost < box[d])) flag(kFlagBoxTooSmall);
    }

    // Runs of units to test, then runs of waters: this brick, then the bricks nearby in the order of their numbers.
    const int4 home = v.home[brick]; // read again: registers are scarce
    int nRun = 0, nUnitRun = 0;
    for (int kind = 0; kind < 2; ++kind)
    {
        const int from = kind ? home.z : home.x, many = kind ? home.w : home.y, whole = (many + 31) / 32;
        if (kind) nUnitRun = nRun;
        for (int r = t; r < whole; r += T)
            if (nRun + r < kNbMaxRuns) s_first[nRun + r] = uint32_t(from + 32 * r), s_mask[nRun + r] = uint32_t(min(32, many - 32 * r));
        nRun += whole;
        for (int q = 0; q < v.nBricks; q += T)
        {
            const int k = q + t;
            uint32_t  runs = 0u;
            int       first = 0, all = 0;
            if (k < v.nBricks && k != brick)
            {
                uint32_t lo1[3], hi1[3];
                aaNbBrickBins(v, k, lo1, hi1);
                float gap2 = 0.0f;
                if (!v.tilt.any())
                    for (int d = 0; d < 3; ++d)
                    {
                        const float step = box[d] * (1.0f / kShdBins);
                        float       x    = fabsf(0.5f * float(lo1[d] + hi1[d]) * step - mid[d]);
                        x                = fminf(x, box[d] - x) - half[d] - 0.5f * float(hi1[d] - lo1[d]) * step;
                        x                = fmaxf(x, 0.0f);
                        gap2 += x * x;
                    }
                else gap2 = aaNbTiltedGap(lo1, hi1, make_float3(mid[0], mid[1], mid[2]), make_float3(half[0], half[1], half[2]), halo, b.box, v.tilt);
                if (gap2 <= halo2 + kShdMargin)
                {
                    const int4 h = v.home[k];
                    first = kind ? h.z : h.x, all = kind ? h.w : h.y, runs = uint32_t(all + 31) / 32u;
                }
            }
            uint32_t       at   = runs;
            const uint32_t sum  = aaNbScan(at, s_warp);
            for (uint32_t r = 0; r < runs; ++r)
            {
                const uint32_t p = uint32_t(nRun) + at + r;
                if (p < uint32_t(kNbMaxRuns)) s_first[p] = uint32_t(first) + 32u * r, s_mask[p] = uint32_t(min(32, all - 32 * int(r)));
            }
            nRun += int(sum);
        }
    }
    if (nRun > kNbMaxRuns) flag(kFlagCellOverflow), nRun = kNbMaxRuns, nUnitRun = min(nUnitRun, kNbMaxRuns);
    if (t == 0) mem.runs = nRun, mem.unitRuns = nUnitRun;
    __syncthreads();

    // Centre and radius of an entry of a run, and its number.
    const auto load = [&](int r, uint32_t at, uint32_t& id) {
        if (r < mem.unitRuns)
        {
            id = uint32_t(v.unitOrder[at]);
            return v.sphere[id];
        }
        id = at;
        const float4 o = v.tmpW[0][at];
        return make_float4(o.x, o.y, o.z, v.dOH);
    };
    // those that are near enough
    for (int r = warp; r < mem.runs; r += nWarp)
    {
        const int first = r - mem.unitRuns;
        bool      ok = lane < int(s_mask[r]);
        if (ok && !(r < (home.y + 31) / 32) && !(first >= 0 && first < (home.w + 31) / 32)) // not a run of the brick itself
        {
            uint32_t     id;
            const float4 o = load(r, s_first[r] + lane, id);
            const float3 p = aaTiltImage(make_float3(o.x - mid[0], o.y - mid[1], o.z - mid[2]), b.box, b.invBox, v.tilt);
            const float  far = 0.5f * (v.rOuter + o.w + v.rMost) + kShdMargin;
            const float  x = fmaxf(fabsf(p.x) - half[0], 0.0f), y = fmaxf(fabsf(p.y) - half[1], 0.0f), z = fmaxf(fabsf(p.z) - half[2], 0.0f);
            ok = x * x + y * y + z * z <= far * far;
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (lane == 0) s_at[r] = mask;
    }
    __syncthreads();
    for (int r = t; r < mem.runs; r += T) s_mask[r] = s_at[r];
    __syncthreads();
    {
    int ns = 0, nU = 0, wS = 0;
    for (int kind = 0; kind < 2; ++kind)
    {
        const int from = kind ? mem.unitRuns : 0, to = kind ? mem.runs : mem.unitRuns;
        for (int q = from; q < to; q += T)
        {
            const int      r   = q + t;
            uint32_t       x   = r < to ? __popc(s_mask[r]) : 0u;
            const uint32_t all = aaNbScan(x, s_warp);
            if (r < to) s_at[r] = uint32_t(ns) + x;
            ns += int(all);
        }
        if (kind == 0) nU = ns, wS = ns = (ns + 31) / 32 * 32;
    }
    if (ns > v.capSlots) flag(kFlagListOverflow), ns = v.capSlots, wS = min(wS, ns), nU = min(nU, wS);
    if (t == 0) mem.nU = nU, mem.wS = wS, mem.ns = ns;
    }
    __syncthreads();
    uint32_t* const slot = v.slot + size_t(brick) * v.capSlots;
    const float4    nowhere = make_float4(1.0e18f, 1.0e18f, 1.0e18f, 0.0f); // near nobody, and no midpoint in the brick
    for (int s = mem.nU + t; s < mem.wS; s += T) s_x[s] = nowhere, slot[s] = 0u;
    for (int s = mem.ns + t; s < (mem.ns + 31) / 32 * 32; s += T) s_x[s] = nowhere;
    for (int r = warp; r < mem.runs; r += nWarp)
    {
        const uint32_t mask = s_mask[r];
        const int      s    = int(s_at[r]) + __popc(mask & ((1u << lane) - 1u));
        if (!(mask >> lane & 1u) || s >= mem.ns) continue;
        uint32_t     id;
        const float4 o = load(r, s_first[r] + lane, id);
        float3       k;
        const float3 x = aaTiltImage(make_float3(o.x - mid[0], o.y - mid[1], o.z - mid[2]), b.box, b.invBox, v.tilt, k);
        slot[s] = id | aaNbImage(-int(k.x), -int(k.y), -int(k.z));
        s_x[s]  = make_float4(x.x, x.y, x.z, o.w);
    }
    __syncthreads();
    for (int g = warp; g < (mem.ns + 31) / 32; g += nWarp)
    {
        const int    s    = 32 * g + lane;
        const float4 x    = s_x[s];
        const bool   ok   = s < mem.nU || (s >= mem.wS && s < mem.ns);
        const float  p[3] = {x.x, x.y, x.z};
        float        c[3], h[3], most = ok ? x.w : 0.0f;
#pragma unroll
        for (int d = 0; d < 3; ++d)
        {
            float low = ok ? p[d] : 1.0e30f, high = ok ? p[d] : -1.0e30f;
            for (int o = 16; o > 0; o >>= 1) low = fminf(low, __shfl_xor_sync(0xffffffffu, low, o)), high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, o));
            c[d] = 0.5f * (low + high), h[d] = 0.5f * (high - low);
        }
        for (int o = 16; o > 0; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
        if (lane == 0) mem.mid[g] = make_float4(c[0], c[1], c[2], most), mem.half[g] = make_float4(h[0], h[1], h[2], 0.0f);
    }
    if (t == 0) mem.next = 0, mem.cells = 0, mem.cellsW = 0, mem.special = 0, mem.excluded = 0;
    __syncthreads();

    // All pairs of slots once. A group of 32 with units goes with itself and half of the other such groups, half way round, and with all groups of
    // waters; a group of waters with itself and half of its kind. A warp takes one group at a time. Midpoints are judged in floats here; those within
    // kShdMargin of a face of the brick are looked at again below.
    uint4* const cell    = v.cell + size_t(brick) * v.capCells;
    uint2* const special = v.special + size_t(brick) * v.capSpecial;
    const float  out[3]  = {2.0f * (half[0] + kShdMargin), 2.0f * (half[1] + kShdMargin), 2.0f * (half[2] + kShdMargin)};
    for (;;)
    {
        int g = 0;
        if (lane == 0) g = atomicAdd(&mem.next, 1);
        g = __shfl_sync(0xffffffffu, g, 0);
        const int nGroup = (mem.ns + 31) / 32, gU = mem.wS / 32;
        if (g >= nGroup) break;
        const bool   unit = g < gU;
        const int    i = 32 * g + lane, base = unit ? 0 : gU, count = unit ? gU : nGroup - gU, me = g - base;
        const int    nOff  = (count - 1) / 2 + ((count & 1) == 0 && me < count / 2 ? 1 : 0);
        const int    nTile = nOff + 1 + (unit ? nGroup - gU : 0);
        const float4 xi    = s_x[i];
        // the partners of i in special pairs
        int      ui = 0, row = 0, end = 0, lowest = INT_MAX, highest = -1;
        uint32_t want = 0u;
        if (unit && i < mem.nU)
        {
            ui  = int(slot[i] & kNbIdMask);
            row = v.exclStart[ui], end = v.exclStart[ui + 1];
            if (end > row) lowest = v.excl[row].unit, highest = v.excl[end - 1].unit;
            if (v.hasFix) want = v.fix[ui].want;
        }
        // eight places of 16 bits enter a cell from above, i first
        const uint4 fresh = make_uint4(0u, 0u, 0u, uint32_t(i) << 16);
        uint4       e     = fresh;
        int         fill  = 1;
        const auto  push  = [&](uint32_t j) { e.x = e.x >> 16 | e.y << 16, e.y = e.y >> 16 | e.z << 16, e.z = e.z >> 16 | e.w << 16, e.w = e.w >> 16 | j << 16, ++fill; };
        int         to    = 0;
        const auto  store = [&]() { // cells of units from the front, those of waters from the back
            if (to < v.capCells) cell[unit ? to : v.capCells - 1 - to] = e;
            e = fresh, fill = 1, ++to;
        };
        // places in the list for the cells of all lanes, one request for the warp
        const auto  ask   = [&](int cells) {
            int at = cells;
#pragma unroll
            for (int q = 1; q < 32; q <<= 1)
            {
                const int z = __shfl_up_sync(0xffffffffu, at, q);
                if (lane >= q) at += z;
            }
            const int all  = __shfl_sync(0xffffffffu, at, 31);
            int       from = 0;
            if (all > 0 && lane == 0) from = atomicAdd(unit ? &mem.cells : &mem.cellsW, all);
            to = __shfl_sync(0xffffffffu, from, 0) + at - cells;
        };
        for (int o = 0; o < nTile; ++o)
        {
            const bool   same = o <= nOff; // of the kind of i
            const int    h    = same ? base + (me + o < count ? me + o : me + o - count) : gU + o - nOff - 1;
            const float4 c0 = mem.mid[g], h0 = mem.half[g], c1 = mem.mid[h], h1 = mem.half[h]; // read again for each tile: registers are scarce
            const float  sx = h0.x + h1.x, sy = h0.y + h1.y, sz = h0.z + h1.z, most = v.rOuter + c0.w + c1.w;
            const float  gx = fmaxf(fabsf(c0.x - c1.x) - sx, 0.0f), gy = fmaxf(fabsf(c0.y - c1.y) - sy, 0.0f), gz = fmaxf(fabsf(c0.z - c1.z) - sz, 0.0f);
            if (gx * gx + gy * gy + gz * gz > most * most + kShdMargin || fabsf(c0.x + c1.x) > sx + out[0] || fabsf(c0.y + c1.y) > sy + out[1] || fabsf(c0.z + c1.z) > sz + out[2]) continue;
            uint32_t    bits = 0u;
            const float ri   = v.rOuter + xi.w;
#pragma unroll 8
            for (int q = 0; q < 32; ++q)
            {
                const float4 xj = s_x[32 * h + q];
                const float  dx = xi.x - xj.x, dy = xi.y - xj.y, dz = xi.z - xj.z, r = ri + xj.w;
                const bool   ok = (dx * dx + dy * dy + dz * dz < r * r) & (fabsf(xi.x + xj.x) < out[0]) & (fabsf(xi.y + xj.y) < out[1]) & (fabsf(xi.z + xj.z) < out[2]);
                bits |= ok ? 1u << q : 0u;
            }
            if (o == 0) bits &= ~((2u << lane) - 1u); // inside a group: with the slots behind
            const int cells = ((fill - 1 + __popc(bits)) * 37) >> 8; // by 7, for less than 40
            ask(cells);
            const int last = to + cells;
            for (; bits; bits &= bits - 1u)
            {
                const int    j  = 32 * h + __ffs(int(bits)) - 1;
                const float4 xj = s_x[j];
                if (!((fabsf(xi.x + xj.x) < out[0] - 4.0f * kShdMargin) & (fabsf(xi.y + xj.y) < out[1] - 4.0f * kShdMargin) & (fabsf(xi.z + xj.z) < out[2] - 4.0f * kShdMargin)))
                {
                    // the midpoint as an integer is the same number from both ends and for every brick: x + floor((y - x) / 2)
                    const auto   centre = [&](int s) { return s < mem.wS ? v.sphere[slot[s] & kNbIdMask] : v.tmpW[0][slot[s] & kNbIdMask]; };
                    const float4 a = centre(i), c = centre(j);
                    const float  pa[3] = {a.x, a.y, a.z}, pc[3] = {c.x, c.y, c.z};
                    bool         mine  = true;
                    if (!v.tilt.any())
                    {
#pragma unroll
                        for (int d = 0; d < 3; ++d)
                        {
                            const float    f  = mem.inv[d];
                            const uint32_t ua = aaShdFraction(pa[d], f), uc = aaShdFraction(pc[d], f);
                            mine = mine && ((ua + uint32_t(int32_t(uc - ua) >> 1)) >> kShdBinShift) - mem.low[d] < mem.wide[d];
                        }
                    }
                    else
                    {
                        const uint32_t ua[3] = {aaTiltFraction32(pa[0], mem.inv[0]), aaTiltFraction32(pa[1], mem.inv[1]), aaTiltFraction32(pa[2], mem.inv[2])};
                        const uint32_t uc[3] = {aaTiltFraction32(pc[0], mem.inv[0]), aaTiltFraction32(pc[1], mem.inv[1]), aaTiltFraction32(pc[2], mem.inv[2])};
                        uint32_t       m[3];
                        aaTiltMidpoint(ua, uc, v.tiltBins, m);
                        mine = (m[0] >> kShdBinShift) - mem.low[0] < mem.wide[0] && (m[1] >> kShdBinShift) - mem.low[1] < mem.wide[1] && (m[2] >> kShdBinShift) - mem.low[2] < mem.wide[2];
                    }
                    if (!mine) continue;
                }
                if (unit && same)
                {
                    const int uj = int(slot[j] & kNbIdMask);
                    uint32_t  m = 0u;
                    if (uj >= lowest && uj <= highest)
                    {
                        for (int q = row; q < end; ++q)
                            if (v.excl[q].unit == uj) m = v.excl[q].mask;
                    }
                    if (m || (want && (want & v.fix[uj].own)))
                    {
                        const int at = atomicAdd(&mem.special, 1);
                        if (at < v.capSpecial) special[at] = make_uint2(uint32_t(i) | uint32_t(j) << 16, m);
                        if (m) atomicAdd(&mem.excluded, 1);
                        continue;
                    }
                }
                push(uint32_t(j));
                if (fill == 8) store();
            }
            while (to < last) // pairs of other bricks and special ones were among them
            {
                while (fill < 8) push(uint32_t(v.capSlots)); // nobody
                store();
            }
        }
        ask(fill > 1 ? 1 : 0);
        if (fill > 1)
        {
            while (fill < 8) push(uint32_t(v.capSlots));
            store();
        }
    }
    __syncthreads();
    // the atoms inside each unit of this brick, which has the first slots
    for (int s = t; s < min(v.home[brick].y, mem.nU); s += T)
    {
        const int u = int(slot[s] & kNbIdMask);
        if (v.atom[u].y < 0) continue;
        const int at = atomicAdd(&mem.special, 1);
        if (at < v.capSpecial) special[at] = make_uint2(uint32_t(s) | uint32_t(s) << 16, (v.selfMask[u] & ~kNbSelfSkip) | kNbSelfSkip << 16);
    }
    __syncthreads();
    if (mem.cells + mem.cellsW > v.capCells || mem.special > v.capSpecial) flag(kFlagListOverflow);
    if (t == 0)
    {
        const int flags = mem.flags;
        v.outer[brick] = (flags & kFlagListOverflow) ? make_int4(min(mem.nU, mem.ns), mem.ns, 0, 0) : make_int4(mem.nU | mem.cells << kNbCellBit, mem.ns, mem.cells + mem.cellsW, mem.special);
        if (flags) atomicOr(&d_acc->overflowFlags, flags);
        atomicAdd(v.found, mem.excluded);
        __threadfence();
        if (atomicAdd(v.done, 1) == v.nBricks - 1)
        {
            const int found = *static_cast<const volatile int32_t*>(v.found);
            if (found != v.exclPairs) atomicOr(&d_acc->overflowFlags, int(kFlagSoluteList)); // an excluded pair is further apart than the list reaches
            *v.done = 0, *v.found = 0;
        }
    }
}

// Bytes that a unit and a water take in the shared memory of the force kernel: positions, charges, types and forces.
constexpr int kNbUnitBytes  = 4 * 16 + 4 + 12 * 4;
constexpr int kNbWaterBytes = 9 * 4 + 9 * 4;
AA_HD size_t aaNbPoolBytes(size_t units, size_t waters) { return (units * kNbUnitBytes + 15) / 16 * 16 + (waters * kNbWaterBytes + 15) / 16 * 16; }

// Shared memory of aaNbPruneKernel, arrays as long as the capacities ask for. Returns its size.
struct AaNbPruneMem
{
    float4*   x;     // [capSlots + 1] the first anchor of a slot and its reach; a water: its oxygen
    float4*   more;  // [capMore] the other anchors of units
    uint16_t* pair;  // [capInner + kNbRow] partners of one slot after the other, kind by kind; in the place of x and more, which are done with by then
    uint32_t* len;   // [2 capSlots] how many partners, 16 bits for each of four kinds; then the place of the next one behind from
    uint16_t* from;  // [capSlots] the first of them in pair
    uint32_t* head;  // [capCols] a column: first partner | its unit or water << 16 | number of partners << 26
    uint16_t* to;    // [capSlots] first: is in a pair; then: place in the inner list
    uint16_t* extra; // [capSlots] first of the other anchors | their number << 14
    uint16_t* test;  // [capCells] two times seven bits, the low and the high half of a number for each partner: 0 is too far away, else 1 near, 2 middle, 3 far
};

AA_HD size_t aaNbPruneLayout(const AaNbView& v, char* at, AaNbPruneMem& m)
{
    const auto take = [&](size_t bytes) { char* const p = at; at += (bytes + 15) / 16 * 16; return p; };
    char* const start = at;
    const size_t x = (size_t(v.capSlots) + 1) * sizeof(float4), more = size_t(v.capMore) * sizeof(float4), pair = (size_t(v.capInner) + kNbRow) * sizeof(uint16_t);
    m.x     = reinterpret_cast<float4*>(take(x + more > pair ? x + more : pair));
    m.more  = m.x + v.capSlots + 1;
    m.pair  = reinterpret_cast<uint16_t*>(m.x);
    m.len   = reinterpret_cast<uint32_t*>(take(size_t(v.capSlots) * 2 * sizeof(uint32_t)));
    m.from  = reinterpret_cast<uint16_t*>(take(size_t(v.capSlots) * sizeof(uint16_t)));
    m.head  = reinterpret_cast<uint32_t*>(take(size_t(v.capCols) * sizeof(uint32_t)));
    m.to    = reinterpret_cast<uint16_t*>(take(size_t(v.capSlots) * sizeof(uint16_t)));
    m.extra = reinterpret_cast<uint16_t*>(take(size_t(v.capSlots) * sizeof(uint16_t)));
    m.test  = reinterpret_cast<uint16_t*>(take(size_t(v.capCells) * sizeof(uint16_t)));
    return size_t(at - start);
}

enum AaNbWhen : int // when the prune kernel does its work
{
    kNbAlways      = 0,
    kNbIfPrune     = 1, // if the inner list has to be renewed
    kNbIfAny       = 2, // also if the outer list has just been renewed
};

__global__ void __launch_bounds__(kNbListThreads, 1) aaNbPruneKernel(AaWaterArrays W, AaSoluteArrays S, AaNbView v, const AaBoxState* __restrict__ d_box, int when, AaAccumulators* __restrict__ d_acc)
{
    if ((when == kNbIfPrune && v.skinFlags[1] == 0u) || (when == kNbIfAny && (v.skinFlags[1] | v.skinFlags[0]) == 0u)) return;
    __shared__ uint32_t s_class[kNbKinds][kNbRow]; // columns with 16 (at 0), 1, 2, ... 15 partners; then the place of the next such column
    __shared__ uint32_t s_many[kNbKinds], s_long[kNbKinds]; // all columns of a kind, those with more than 8 partners
    __shared__ uint32_t s_rounds[kNbKinds];                 // partners that the chunks of a kind go through, one after the other
    __shared__ uint32_t s_last, s_least, s_most;
    volatile __shared__ int s_brick; // for the second look at the cells
    __shared__ uint32_t s_warp[kShdMostWarps], s_bad, s_more, s_units, s_pick;
    AaNbPruneMem        m;
    aaNbPruneLayout(v, reinterpret_cast<char*>(aaShdMem), m);
    const int             brick = blockIdx.x, t = threadIdx.x, T = blockDim.x;
    const AaBoxState      b = *d_box;
    const int4            home = v.home[brick], size = v.outer[brick];
    const int             nU = size.x & ((1 << kNbCellBit) - 1), wS = (nU + 31) / 32 * 32, ns = size.y, nCellU = size.x >> kNbCellBit, nCellW = size.z - nCellU, nSpecial = size.w;
    const uint32_t* const slot = v.slot + size_t(brick) * v.capSlots;
    const uint4* const    cell = v.cell + size_t(brick) * v.capCells;

    if (t < kNbKinds * kNbRow) s_class[t / kNbRow][t % kNbRow] = 0u;
    if (t == 0) s_brick = brick, s_bad = 0u, s_more = 0u, s_units = 0u, s_pick = 0u, m.x[v.capSlots] = make_float4(1.0e18f, 1.0e18f, 1.0e18f, 0.0f); // nobody
    if (brick == 0 && t == 0) v.refBox[1] = make_float4(b.box.x, b.box.y, b.box.z, 0.0f);
    __syncthreads();
    for (int s = t; s < ns; s += T)
    {
        m.len[2 * s] = 0u, m.len[2 * s + 1] = 0u, m.to[s] = 0u, m.extra[s] = 0u;
        const uint32_t c = slot[s], id = c & kNbIdMask;
        const float3   k = aaNbShift(c, b.box, v.tilt);
        if (s >= wS)
        {
            const float4 o = W.wO[id];
            m.x[s] = make_float4(o.x + k.x, o.y + k.y, o.z + k.z, v.dOH);
            if (s - wS < home.w) v.refInnerW[id] = o, m.to[s] = 1u;
        }
        else if (s < nU)
        {
            const int4   an = v.anchor[id], at4 = v.atom[id];
            const float4 re = v.reach[id], a = S.xq[at4.x]; // an atom of the unit tells its image, also for an anchor of another unit
            const int    n = 1 + (an.y >= 0 ? 1 : 0) + (an.z >= 0 ? 1 : 0) + (an.w >= 0 ? 1 : 0);
            uint32_t     at = 0u;
            if (n > 1)
            {
                at = atomicAdd(&s_more, uint32_t(n - 1));
                if (at + n - 1 > uint32_t(v.capMore)) s_bad = 1u, at = 0u;
                else m.extra[s] = uint16_t(at | uint32_t(n - 1) << 14);
            }
            for (int q = 0; q < n; ++q)
            {
                const int    atom = q == 0 ? an.x : q == 1 ? an.y : q == 2 ? an.z : an.w; // an array would need the stack
                const float4 p = S.xq[atom];
                const float3 turn = aaNbTurn(make_float3(p.x - a.x, p.y - a.y, p.z - a.z), b.box, b.invBox, v.tilt);
                const float4 x = make_float4(p.x - turn.x + k.x, p.y - turn.y + k.y, p.z - turn.z + k.z, q == 0 ? re.x : q == 1 ? re.y : q == 2 ? re.z : re.w);
                if (q == 0) m.x[s] = at4.w < 0 ? make_float4(x.x, x.y, x.z, -x.w - 1.0e-6f) : x; // a negative radius: at most three atoms
                else if (m.extra[s]) m.more[at + q - 1] = x;
                if (s < home.y) v.refInnerS[atom] = p;
            }
            if (s < home.y) m.to[s] = 1u;
        }
    }
    __syncthreads();

    // Two waters: first all seven distances, so that the loads overlap, then what they mean: 1 near, 2 middle, 3 far, as two masks.
    const float rW2 = v.rWater * v.rWater, rM2 = v.rWaterMiddle * v.rWaterMiddle, rF2 = v.rWaterFar * v.rWaterFar;
    const uint4* const cellW = cell + v.capCells - 1; // from here backwards
    uint4 next = cellW[t < nCellW ? -t : 0]; // each cell is asked for one round ahead
    for (int c = t; c < nCellW; c += T)
    {
        const uint4 e = next;
        next          = cellW[c + T < nCellW ? -c - T : -c];
        const uint32_t p[8] = {e.x & 0xffffu, e.x >> 16, e.y & 0xffffu, e.y >> 16, e.z & 0xffffu, e.z >> 16, e.w & 0xffffu, e.w >> 16};
        const float4   xi   = m.x[p[0]];
        float          r2[7];
#pragma unroll
        for (int k = 0; k < 7; ++k)
        {
            const float4 xj = m.x[p[k + 1]];
            const float  dx = xi.x - xj.x, dy = xi.y - xj.y, dz = xi.z - xj.z;
            r2[k]           = dx * dx + dy * dy + dz * dz;
        }
        uint32_t low = 0u, high = 0u, in = 0u;
#pragma unroll
        for (int k = 0; k < 7; ++k)
        {
            low |= r2[k] < rM2 || r2[k] >= rF2 ? 1u << k : 0u, high |= r2[k] >= rM2 ? 1u << k : 0u; // rM2 <= rF2 <= rW2
            if (r2[k] < rW2) in |= 1u << k, m.to[p[k + 1]] = 1u;
        }
        low &= in, high &= in;
        m.test[v.capCells - 1 - c] = uint16_t(low | high << 7);
        if (!in) continue;
        m.to[p[0]]         = 1u;
        const uint32_t far = __popc(low & high);
        atomicAdd(&m.len[2 * p[0]], uint32_t(__popc(low & ~high)) | uint32_t(__popc(high & ~low)) << 16);
        if (far) atomicAdd(&m.len[2 * p[0] + 1], far);
    }
    // With a unit all anchors of both count: 1 in reach, 2 in reach and small.
    const auto near = [&](const float4& x, const float4& y) {
        const float dx = x.x - y.x, dy = x.y - y.y, dz = x.z - y.z, r = v.rInner + fabsf(x.w) + fabsf(y.w);
        return dx * dx + dy * dy + dz * dz < r * r;
    };
    next = cell[t < nCellU ? t : 0];
    for (int c = t; c < nCellU; c += T)
    {
        const uint4 e = next;
        next          = cell[c + T < nCellU ? c + T : c];
        const uint32_t p[8] = {e.x & 0xffffu, e.x >> 16, e.y & 0xffffu, e.y >> 16, e.z & 0xffffu, e.z >> 16, e.w & 0xffffu, e.w >> 16};
        const uint32_t ei   = m.extra[p[0]];
        const bool     smallI = m.x[p[0]].w < 0.0f;
        uint32_t       in = 0u, small = 0u, water = 0u; // which partners are waters
        float4         y1[7];
#pragma unroll
        for (int k = 0; k < 7; ++k) y1[k] = m.x[p[k + 1]];
#pragma unroll
        for (int k = 0; k < 7; ++k) water |= int(p[k + 1]) >= wS ? 1u << k : 0u, small |= y1[k].w < 0.0f ? 1u << k : 0u;
        for (uint32_t a = 0u; a <= ei >> 14; ++a) // the first anchors of the partners with all of i
        {
            const float4 x = a ? m.more[(ei & 16383u) + a - 1u] : m.x[p[0]];
#pragma unroll
            for (int k = 0; k < 7; ++k) in |= near(x, y1[k]) ? 1u << k : 0u;
        }
#pragma unroll
        for (int k = 0; k < 7; ++k)
        {
            const uint32_t j = p[k + 1], ej = water >> k & 1u ? 0u : m.extra[j];
            for (uint32_t b1 = 0u; b1 < ej >> 14 && !(in >> k & 1u); ++b1)
            {
                const float4 y = m.more[(ej & 16383u) + b1];
                for (uint32_t a = 0u; a <= ei >> 14; ++a) in |= near(a ? m.more[(ei & 16383u) + a - 1u] : m.x[p[0]], y) ? 1u << k : 0u;
            }
            if (in >> k & 1u) m.to[j] = 1u;
        }
        const uint32_t high = smallI ? in & (small | water) : 0u, low = in & ~high;
        m.test[c] = uint16_t(low | high << 7);
        if (!in) continue;
        m.to[p[0]] = 1u;
        const uint32_t withU = uint32_t(__popc(low & ~water)) | uint32_t(__popc(high & ~water)) << 16, withW = uint32_t(__popc(low & water)) | uint32_t(__popc(high & water)) << 16;
        if (withU) atomicAdd(&m.len[2 * p[0]], withU);
        if (withW) atomicAdd(&m.len[2 * p[0] + 1], withW);
    }
    // Special pairs: all with an exclusion; the others by distance. For a moment `pick` holds places of the outer list.
    uint2* const       pick    = v.pick + size_t(brick) * v.capPick;
    const uint2* const special = v.special + size_t(brick) * v.capSpecial;
    for (int k = t; k < nSpecial; k += T)
    {
        const uint2    e = special[k];
        const uint32_t i = e.x & 0xffffu, j = e.x >> 16;
        if (e.y == 0u) // two units
        {
            const uint32_t ei = m.extra[i], ej = m.extra[j];
            bool           hit = false;
            for (uint32_t b1 = 0u; b1 <= ej >> 14 && !hit; ++b1)
            {
                const float4 y = b1 ? m.more[(ej & 16383u) + b1 - 1u] : m.x[j];
                for (uint32_t a = 0u; a <= ei >> 14; ++a) hit = hit || near(a ? m.more[(ei & 16383u) + a - 1u] : m.x[i], y);
            }
            if (!hit) continue;
        }
        m.to[i] = 1u, m.to[j] = 1u;
        const uint32_t at = atomicAdd(&s_pick, 1u);
        if (at < uint32_t(v.capPick)) pick[at] = e;
    }
    __syncthreads();
    uint32_t units = 0u;
    for (int s = t; s < ns; s += T)
    {
        const int first = s < wS ? 0 : kNbNear;
        if (s < wS && m.to[s]) ++units;
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const uint32_t n = m.len[2 * s + (k >> 1)] >> (16 * (k & 1)) & 0xffffu;
            if (first + k >= kNbKinds) break; // waters have three kinds
            if (n / kNbRow) atomicAdd(&s_class[first + k][0], n / kNbRow);
            if (n % kNbRow) atomicAdd(&s_class[first + k][n % kNbRow], 1u);
        }
    }
    if (units) atomicAdd(&s_units, units);
    __syncthreads();
    if (t < kNbKinds)
    {
        uint32_t at = 0u, rounds = 0u;
        for (int q = 0; q < kNbRow; ++q)
        {
            const int      c = q == 0 ? 0 : kNbRow - q; // the longest first
            const uint32_t n = s_class[t][c];
            s_class[t][c] = at, at += n;
            rounds += (at + 31u) / 32u; // so many chunks have a column that is at least this long
            if (q == kNbRow / 2 - 1) s_long[t] = at;
        }
        s_many[t] = at, s_rounds[t] = rounds;
    }

    // places in the order of the slots: units and waters in 12 bits, pairs in 20
    const uint32_t nActU = s_units;
    uint32_t       sum = 0u;
    for (int s0 = 0; s0 < ns; s0 += T)
    {
        const int      s    = s0 + t;
        const uint32_t a    = s < ns ? m.len[2 * s] : 0u, c = s < ns ? m.len[2 * s + 1] : 0u;
        const bool     used = s < ns && m.to[s] != 0u;
        uint32_t       x    = (used ? 1u : 0u) + (((a & 0xffffu) + (a >> 16) + (c & 0xffffu) + (c >> 16)) << 12);
        const uint32_t all  = aaNbScan(x, s_warp);
        x += sum, sum += all;
        if (s < ns)
        {
            const uint32_t me = x & 4095u;
            m.to[s] = uint16_t(s < wS ? me : me - nActU), m.from[s] = uint16_t(x >> 12);
            if (used && me < uint32_t(v.capActive)) v.active[size_t(brick) * v.capActive + me] = slot[s];
        }
    }
    __syncthreads();
    // columns: whole chunks for each kind, the last of them with empty columns
    const uint32_t nActW = (sum & 4095u) - nActU, nPair = sum >> 12, nPick = s_pick;
    uint32_t       start[kNbKinds + 1];
    start[0] = 0u;
#pragma unroll
    for (int k = 0; k < kNbKinds; ++k) start[k + 1] = start[k] + (s_many[k] + 31u) / 32u * 32u;
    const uint32_t nCol = start[kNbKinds];
    const auto     begin = [&](bool unit, int k) { return unit ? start[k] : start[kNbNear + min(k, kNbKinds - kNbNear)]; }; // no variable index, which would need the stack
    const bool     fits = s_bad == 0u && nActU + nActW <= uint32_t(v.capActive) && nActU <= uint32_t(kNbMaxActive) && nActW <= uint32_t(kNbMaxActive) && nCol <= uint32_t(v.capCols)
        && nPair <= uint32_t(v.capInner) && nPick <= uint32_t(v.capPick) && aaNbPoolBytes(nActU, nActW) <= size_t(v.pool);
    if (fits)
    {
#pragma unroll
        for (int k = 0; k < kNbKinds; ++k)
        {
            const uint32_t c = start[k] + s_many[k] + uint32_t(t);
            if (c < start[k + 1]) m.head[c] = 0u;
        }
        for (int s = t; s < ns; s += T)
        {
            const int      first = s < wS ? 0 : kNbNear;
            const uint32_t me = uint32_t(m.to[s]) << 16, len[2] = {m.len[2 * s], m.len[2 * s + 1]};
            uint32_t       from = m.from[s], before = 0u, places[2] = {0u, 0u};
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const uint32_t n = len[k >> 1] >> (16 * (k & 1)) & 0xffffu, full = n / kNbRow, rest = n % kNbRow;
                if (first + k >= kNbKinds) break;
                if (full)
                {
                    const uint32_t c = begin(first == 0, k) + atomicAdd(&s_class[first + k][0], full);
                    for (uint32_t q = 0u; q < full; ++q) m.head[c + q] = (from + kNbRow * q) | me | uint32_t(kNbRow) << 26;
                }
                if (rest) m.head[begin(first == 0, k) + atomicAdd(&s_class[first + k][rest], 1u)] = (from + kNbRow * full) | me | rest << 26;
                places[k >> 1] |= before << (16 * (k & 1));
                from += n, before += n;
            }
            m.len[2 * s] = places[0], m.len[2 * s + 1] = places[1];
        }
        __syncthreads();
        // the same cells again: each partner goes to its place
        const auto put = [&](const uint4& e, uint32_t mask, uint32_t water) { // `water`: which partners are waters if i is a unit
            const uint32_t p[8] = {e.x & 0xffffu, e.x >> 16, e.y & 0xffffu, e.y >> 16, e.z & 0xffffu, e.z >> 16, e.w & 0xffffu, e.w >> 16};
            const uint32_t low = mask & 127u, high = mask >> 7, in = low | high, from = m.from[p[0]];
            uint32_t       to[7];
#pragma unroll
            for (int k = 0; k < 7; ++k) to[k] = m.to[p[k + 1]];
            // four lists of i; which of them a partner goes to: `upper` 1, `other` 2
            const uint32_t upper = high & ~(water ? 0u : low), other = water ? water : low & high;
            const uint32_t n0 = __popc(in & ~upper & ~other), n1 = __popc(in & upper & ~other), n2 = __popc(in & ~upper & other), n3 = __popc(in & upper & other);
            const uint32_t lo = n0 | n1 ? atomicAdd(&m.len[2 * p[0]], n0 | n1 << 16) : 0u, hi = n2 | n3 ? atomicAdd(&m.len[2 * p[0] + 1], n2 | n3 << 16) : 0u;
            uint32_t       at0 = from + (lo & 0xffffu), at1 = from + (lo >> 16), at2 = from + (hi & 0xffffu), at3 = from + (hi >> 16);
#pragma unroll
            for (int k = 0; k < 7; ++k)
            {
                const uint32_t bit = 1u << k;
                if (!(in & bit)) continue;
                const uint32_t at = other & bit ? (upper & bit ? at3++ : at2++) : (upper & bit ? at1++ : at0++);
                m.pair[at] = uint16_t(to[k]);
            }
        };
        const uint4* const cellU2 = v.cell + size_t(s_brick) * v.capCells; // as `cell`, which would take two registers all the time
        const uint4* const cellW2 = cellU2 + v.capCells - 1;
        next = cellW2[t < nCellW ? -t : 0];
        for (int c = t; c < nCellW; c += T)
        {
            const uint4 e = next;
            next          = cellW2[c + T < nCellW ? -c - T : -c];
            const uint32_t mask = m.test[v.capCells - 1 - c];
            if (mask) put(e, mask, 0u);
        }
        next = cellU2[t < nCellU ? t : 0];
        for (int c = t; c < nCellU; c += T)
        {
            const uint4 e = next;
            next          = cellU2[c + T < nCellU ? c + T : c];
            const uint32_t mask = m.test[c];
            if (!mask) continue;
            const uint32_t w = uint32_t(wS), water = 128u | (e.x >> 16 >= w ? 1u : 0u) | ((e.y & 0xffffu) >= w ? 2u : 0u) | (e.y >> 16 >= w ? 4u : 0u) | ((e.z & 0xffffu) >= w ? 8u : 0u)
                | (e.z >> 16 >= w ? 16u : 0u) | ((e.w & 0xffffu) >= w ? 32u : 0u) | (e.w >> 16 >= w ? 64u : 0u);
            put(e, mask, water); // the bit 128 says: i is a unit
        }
        for (uint32_t k = t; k < nPick; k += T)
        {
            const uint2 e = pick[k];
            pick[k] = make_uint2(uint32_t(m.to[e.x & 0xffffu]) | uint32_t(m.to[e.x >> 16]) << 16, e.y);
        }
        __syncthreads();
        uint32_t* const head = v.head + size_t(brick) * v.capCols;
        uint4* const    cols = v.cols + size_t(brick) * 2u * v.capCols;
        for (uint32_t c = t; c < nCol; c += T)
        {
            const uint32_t        h = m.head[c];
            const uint16_t* const q = m.pair + (h & 0xffffu); // behind the partners of the column others follow, which nobody reads
            uint32_t              w[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) w[k] = uint32_t(q[2 * k]) | uint32_t(q[2 * k + 1]) << 16;
            const size_t at = size_t(c >> 5) * 64u + (c & 31u);
            head[c]       = (h >> 16 & 1023u) | h >> 26 << 16;
            cols[at]      = make_uint4(w[0], w[1], w[2], w[3]);
            cols[at + 32] = make_uint4(w[4], w[5], w[6], w[7]);
        }
    }
    if (t == 0)
    {
        uint32_t part[8], pairs = nPick * 5u / 2u; // cost of the special pairs, then of the columns
#pragma unroll
        for (int k = 0; k < kNbKinds; ++k)
        {
            part[k] = fits ? (s_many[k] + 31u) / 32u | (s_long[k] + 31u) / 32u << 16 : 0u;
            pairs += aaNbCost(k) * s_rounds[k];
        }
        part[7]          = fits ? nPick : 0u;
        const int4 own   = v.home[brick]; // read again: registers are scarce
        v.inner[brick]   = fits ? make_int4(int(nActU), int(nActW), own.y, own.w) : make_int4(0, 0, 0, 0);
        v.cost[brick]    = uint32_t(v.costHome[0] * own.y + v.costHome[1] * own.w + v.costSeen[0] * int(nActU) + v.costSeen[1] * int(nActW)) + uint32_t(v.costPairs) * pairs;
        v.parts[2 * brick]     = make_uint4(part[0], part[1], part[2], part[3]);
        v.parts[2 * brick + 1] = make_uint4(part[4], part[5], part[6], part[7]);
        if (!fits) atomicOr(&d_acc->overflowFlags, int(kFlagListOverflow));
        __threadfence();
        s_last = atomicAdd(v.done, 1) == v.nBricks - 1 ? 1u : 0u, s_least = 0xffffffffu, s_most = 0u;
        if (s_last)
        {
            // the last block clears the flags: all others have read them by now
            *v.done = 0;
            v.made[0] = when == kNbAlways ? 0 : v.made[0] + (when == kNbIfAny && v.skinFlags[0] ? 1 : 0), v.made[1] = when == kNbAlways ? 0 : v.made[1] + 1;
            if (when != kNbIfPrune) v.skinFlags[0] = 0u, v.skinFlags[2] = 0u; // else the rebuild is still to come
            v.skinFlags[1] = 0u, v.skinFlags[3] = 0u;
            if (*v.stale) *v.stale = 0, atomicOr(&d_acc->overflowFlags, int(kFlagListStale));
        }
    }
    __syncthreads();
    if (s_last == 0u) return;
    // The last block also knows what all bricks cost. The force kernel gets the costly ones first; if it launches all at once, two for a multiprocessor,
    // then the cheapest go where the costliest are. A sort by 256 classes of cost, any order inside a class.
    __threadfence();
    constexpr int                  kClass  = 256;
    uint32_t* const                s_place = reinterpret_cast<uint32_t*>(aaShdMem);
    const volatile uint32_t* const cost    = v.cost;
    if (t < kClass) s_place[t] = 0u;
    uint32_t least = 0xffffffffu, most = 0u;
    for (int b = t; b < v.nBricks; b += T)
    {
        const uint32_t c = cost[b];
        least = min(least, c), most = max(most, c);
    }
    atomicMin(&s_least, least), atomicMax(&s_most, most);
    __syncthreads();
    most = s_most;
    const float per     = float(kClass - 1) / fmaxf(float(most - s_least), 1.0f);
    const auto  classOf = [&](int b) { return min(int(float(most - cost[b]) * per), kClass - 1); };
    for (int b = t; b < v.nBricks; b += T) atomicAdd(&s_place[classOf(b)], 1u);
    __syncthreads();
    if (t == 0)
    {
        uint32_t at = 0u;
#pragma unroll 8
        for (int q = 0; q < kClass; ++q)
        {
            const uint32_t n = s_place[q];
            s_place[q] = at, at += n;
        }
    }
    __syncthreads();
    for (int b = t; b < v.nBricks; b += T)
    {
        const int r = int(atomicAdd(&s_place[classOf(b)], 1u));
        v.launch[r < v.partnerFrom ? r : v.nBricks - 1 - (r - v.partnerFrom)] = uint32_t(b);
    }
}

// Do the lists still last? The rule and its margins are those of aaShdSkinKernel (AA-V2), with one number for all anchors, water or solute: the two
// longest ways, forecast for the last step before the next check, must not add up to the skin. What the barostat does to all positions alike is no way:
// the references are scaled with the box. In a smaller box all pairs have come nearer, though, by the same share of their distance. In a larger one they
// are further apart, which matters for the inner list alone: pairs of kNbInside have to stay within the cutoff.
__global__ void aaNbSkinKernel(AaWaterArrays W, AaSoluteArrays S, AaNbView v, const AaBoxState* __restrict__ d_box)
{
    const float3 box = d_box->box;
    const float4 was[2] = {v.refBox[0], v.refBox[1]};
    const float  sx[2] = {box.x / was[0].x, box.x / was[1].x}, sy[2] = {box.y / was[0].y, box.y / was[1].y}, sz[2] = {box.z / was[0].z, box.z / was[1].z};
    __shared__ float s_two[kNbWays][2][kShdBlock / 32];
    const int   t = threadIdx.x, lane = t & 31, warp = t >> 5, k = int(blockIdx.x * blockDim.x) + t;
    const float ahead[2] = {v.dt * float(kNbRebuildSteps - 1), v.dt * float(kNbCheckSteps - 1)};
    float       way[kNbWays] = {}; // forecast, at the last forces, now; each since the rebuild and since the prune
    if (k < v.nWaters + v.nAnchors)
    {
        const bool   water = k < v.nWaters;
        const int    a = water ? k : v.anchors[k - v.nWaters];
        const float4 x = water ? W.wO[a] : S.xq[a], u = water ? W.vO[a] : S.vm[a], ref[2] = {water ? v.refOuterW[a] : v.refOuterS[a], water ? v.refInnerW[a] : v.refInnerS[a]};
#pragma unroll
        for (int q = 0; q < 2; ++q)
        {
            const float dx = x.x - ref[q].x * sx[q], dy = x.y - ref[q].y * sy[q], dz = x.z - ref[q].z * sz[q];
            way[4 + q]     = aaShdWay(dx, dy, dz);
            way[q]         = fmaxf(way[4 + q], aaShdWay(dx + u.x * ahead[q], dy + u.y * ahead[q], dz + u.z * ahead[q]));
            way[2 + q]     = aaShdWay(dx - u.x * v.dt, dy - u.y * v.dt, dz - u.z * v.dt);
        }
    }
#pragma unroll
    for (int d = 0; d < kNbWays; ++d)
    {
        float second = 0.0f;
        aaShdTwo(way[d], second);
        if (lane == 0) s_two[d][0][warp] = way[d], s_two[d][1][warp] = second;
    }
    __syncthreads();
    if (t < kNbWays)
    {
        float a = 0.0f, b = 0.0f;
        for (int q = 0; q < int(blockDim.x >> 5); ++q)
        {
            const float c = s_two[t][0][q], d = s_two[t][1][q];
            b = fmaxf(fminf(a, c), fmaxf(b, d));
            a = fmaxf(a, c);
        }
        // what is not the longest of all goes on to the second place, whichever block comes first
        const uint32_t bits = __float_as_uint(a), was = atomicMax(&v.ways[2 * t], bits);
        atomicMax(&v.ways[2 * t + 1], max(min(was, bits), __float_as_uint(b)));
        __threadfence();
    }
    __syncthreads();
    if (t == 0 && atomicAdd(v.done, 1) == int(gridDim.x) - 1)
    {
        *v.done = 0;
        __threadfence();
        float first[kNbWays], second[kNbWays];
        for (int d = 0; d < kNbWays; ++d)
        {
            const volatile uint32_t* const w = v.ways + 2 * d;
            first[d] = __uint_as_float(w[0]), second[d] = __uint_as_float(w[1]);
            v.ways[2 * d] = 0u, v.ways[2 * d + 1] = 0u;
        }
        const float skinOuter = v.skinOuter - (v.rOuter + 2.0f * v.rMost) * fmaxf(1.0f - fminf(sx[0], fminf(sy[0], sz[0])), 0.0f);
        const float skinInner = v.skinInner - (v.rInner + 2.0f * v.rMost) * fmaxf(1.0f - fminf(sx[1], fminf(sy[1], sz[1])), fmaxf(sx[1], fmaxf(sy[1], sz[1])) - 1.0f);
        const bool  late = first[2] + second[2] > skinOuter + kShdLate || first[3] + second[3] > skinInner + kShdLate;
        if (first[0] + second[0] + 2.0f * kShdHaste * ahead[0] >= skinOuter) v.skinFlags[0] = 1u;
        if (late || first[1] + second[1] + 2.0f * kShdHaste * ahead[1] >= skinInner) v.skinFlags[1] = 1u;
        v.skinFlags[2] = __float_as_uint(first[4]), v.skinFlags[3] = __float_as_uint(first[5]);
        if (late) *v.stale = 1; // the prune that follows tells
    }
}

#endif // __CUDACC__

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_SHD_LIST_CUH
