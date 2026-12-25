// CG-V79: the update (KIRA). New velocities and places, LINCS for any network of constraints, sites, and the sums that the couplings need.
//
//   launch "networks"  only for networks of more than 256 coupled constraints. Each block solves a patch: beads that it owns and around them every constraint that can
//                      still change their result. It reads the state and writes the new places of its own beads into a buffer, so no block reads what another one writes.
//   launch "update"    blocks over all slots move the plain beads | blocks with whole groups of coupled constraints solve and move them | blocks that copy the buffer
//   launch "sites"     builds the virtual sites
//
// LINCS is stock's (lincs.cpp, do_lincs): expansion of any order, the second half of it inside triangles, any number of iterations, warnings beyond lincs-warnangle.
// A patch gives the same numbers as the whole network: with order n and k iterations a result depends on constraints up to n + k (n + 1) steps away, twice n inside triangles.
//
// Frozen axes (stock: update.cpp, constr.cpp, mdatoms.cpp): velocity 0, place unchanged. LINCS takes a bead that is frozen along some axes with its full mass and its
// motion along those axes is dropped afterwards; a bead frozen along all of them doesn't give way at all.
//
// For tests: GMX5X_CONSTRAINT_PATCH=N (at most 512) makes patches of N constraints and cuts networks with more than N / 2, so that small systems reach this way, too.
#ifndef GMX5X_KIRA_V79_UPDATE_CUH
#define GMX5X_KIRA_V79_UPDATE_CUH

#include "kira_v79_common.cuh"
#include "kira_v79_sites.cuh"

#include <cstdlib>
#include <numeric>
#include <string>

namespace gmx5x
{
namespace v79
{
namespace kira
{

constexpr int kUpdateBlock = 256, kNetworkBlock = 512; // threads of a block; one constraint and two beads each
constexpr int kCouplingPlaces = 4;                     // of a block in shared memory, per thread
constexpr int kMaxBeadConstraints = 12;

// --------------------------------------------------------------------------------------------------------------- plan
struct alignas(16) PatchCons
{
    uint16_t i, j;         // beads of the patch
    uint16_t first;        // of its couplings in those of the patch
    uint8_t  n, owned;     // number of them; 1: this patch counts its virial and warnings
    float    len, sqrtmu;  // length, 1 / sqrt(1 / m_i + 1 / m_j)
};
struct PatchCoupling
{
    uint16_t c, triangle;  // coupled constraint of the patch; 1: both have a third one that closes a triangle
    float    mass;         // matrix element without the cosine
};
struct alignas(16) PatchBead
{
    int   out;             // place in the buffer, -1: another patch owns it. 0 in groups that are solved as a whole
    float im;              // 1 / mass, 0 for beads that are frozen along all axes
    int   first, n;        // its constraints in the list of the patch
};
static_assert(sizeof(PatchCons) == 16 && sizeof(PatchBead) == 16, "read as a whole");
struct PatchHead
{
    int firstCons, nCons, firstBead, nBeads, firstCoupling;
};
struct ConstraintPlan
{
    std::vector<PatchHead>     clusters, patches; // whole groups for the update; parts of larger networks
    std::vector<PatchCons>     cons;
    std::vector<PatchCoupling> couplings;
    std::vector<PatchBead>     beads;
    std::vector<int>           beadInput;         // [beads] input number
    std::vector<uint16_t>      lists;             // [2 * cons] constraints of the beads: 2 * constraint of the patch + 1 if the bead is its second
    std::vector<int>           network;           // input numbers of the beads that the patches move, in the order of the buffer
    int                        held = 0;          // constraints
    bool                       triangles = false;
};

inline ConstraintPlan planConstraints(const System& s)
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
    ConstraintPlan    p;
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
    p.held = int(held.size());
    if (held.empty()) return p;
    demand(order >= 1 && order <= 12 && iter >= 0 && iter <= 8, "lincs", "lincs-order has to be 1 to 12 and lincs-iter 0 to 8");
    const char*       test    = std::getenv("GMX5X_CONSTRAINT_PATCH");
    const std::size_t inPatch = std::size_t(test ? std::min(std::max(std::atoi(test), 8), kNetworkBlock) : kNetworkBlock), inBlock = std::min(inPatch / 2, std::size_t(kUpdateBlock));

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
    const auto inverse = [&](int b) { return frozenWhole(s.word[std::size_t(b)]) ? 0.0 : 1.0 / double(s.mass[std::size_t(b)]); };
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
                p.triangles = p.triangles || closed;
            }
        }

    // ---- a patch: the beads that it owns and its constraints, in rising order
    std::vector<int> local(held.size(), -1), beadAt(n, -1);
    const auto       write = [&](const int* own, std::size_t owned, int firstOut, const std::vector<int>& set) {
        PatchHead                     h{ int(p.cons.size()), int(set.size()), int(p.beads.size()), 0, int(p.couplings.size()) };
        std::vector<std::vector<int>> lists;
        const auto                    place = [&](int b) {
            if (beadAt[std::size_t(b)] < 0) beadAt[std::size_t(b)] = h.nBeads++, p.beads.push_back({ -1, float(inverse(b)), 0, 0 }), p.beadInput.push_back(b), lists.push_back({});
            return beadAt[std::size_t(b)];
        };
        for (std::size_t k = 0; k < owned; ++k) p.beads[std::size_t(h.firstBead + place(own[k]))].out = firstOut + int(k);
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
                ++q.n;
            }
            p.cons.push_back(q);
            lists[q.i].push_back(2 * local[std::size_t(c)]), lists[q.j].push_back(2 * local[std::size_t(c)] + 1);
        }
        int first = 0;
        for (int k = 0; k < h.nBeads; ++k)
        {
            PatchBead& b = p.beads[std::size_t(h.firstBead + k)];
            b.first = first, b.n = int(lists[std::size_t(k)].size()), first += b.n;
            for (int code : lists[std::size_t(k)]) p.lists.push_back(uint16_t(code));
            beadAt[std::size_t(p.beadInput[std::size_t(h.firstBead + k)])] = -1;
        }
        for (int c : set) local[std::size_t(c)] = -1;
        return h;
    };

    // ---- groups of coupled constraints. Small ones share blocks of the update, larger ones wait in `piece`, each from one end to the other
    std::vector<char> mark(n, 0);
    std::vector<int>  piece, pieceStart{ 0 }, blockBeads, blockCons;
    std::size_t       blockCouplings = 0;
    const auto        close = [&]() {
        if (blockCons.empty()) return;
        std::sort(blockCons.begin(), blockCons.end());
        p.clusters.push_back(write(blockBeads.data(), blockBeads.size(), 0, blockCons));
        blockBeads.clear(), blockCons.clear(), blockCouplings = 0;
    };
    const auto walk = [&](int from, std::vector<int>& out, char m) { // breadth first
        const std::size_t first = out.size();
        out.push_back(from), mark[std::size_t(from)] = m;
        for (std::size_t k = first; k < out.size(); ++k)
            for (const Link *e = begin(out[k]), *stop = end(out[k]); e != stop; ++e)
                if (mark[std::size_t(e->other)] != m) mark[std::size_t(e->other)] = m, out.push_back(e->other);
    };
    for (std::size_t b = 0; b < n; ++b)
    {
        if (mark[b] || start[b] == start[b + 1]) continue;
        std::vector<int> beads, cons;
        walk(int(b), beads, 1);
        std::size_t couplings = 0;
        for (int a : beads)
            for (const Link* e = begin(a); e != end(a); ++e)
                if (e->sign > 0) cons.push_back(e->c), couplings += coupled[std::size_t(e->c)].size();
        if (cons.size() > inBlock || couplings > std::size_t(kUpdateBlock * kCouplingPlaces))
        {
            walk(beads.back(), piece, 2); // starts at an end, so neighbours in the list are neighbours in the network
            pieceStart.push_back(int(piece.size()));
            continue;
        }
        if (blockCons.size() + cons.size() > inBlock || blockCouplings + couplings > std::size_t(kUpdateBlock * kCouplingPlaces)) close();
        blockBeads.insert(blockBeads.end(), beads.begin(), beads.end()), blockCons.insert(blockCons.end(), cons.begin(), cons.end()), blockCouplings += couplings;
    }
    close();
    if (piece.empty()) return p;

    // ---- patches of the larger networks
    p.network = piece;
    std::vector<int> seen(held.size(), -1);
    int              stamp = 0;
    // Constraints of a patch that owns piece[from .. to), found from the end of the algorithm to its start; false if a block can't take them.
    const auto collect = [&](std::size_t from, std::size_t to, std::vector<int>& out) {
        out.clear(), ++stamp;
        std::size_t couplings = 0;
        const auto  fits      = [&]() { return out.size() <= inPatch && couplings <= std::size_t(kNetworkBlock * kCouplingPlaces); };
        const auto  add       = [&](int c) {
            if (seen[std::size_t(c)] != stamp) seen[std::size_t(c)] = stamp, out.push_back(c), couplings += coupled[std::size_t(c)].size();
        };
        for (std::size_t k = from; k < to; ++k)
            for (const Link* e = begin(piece[k]); e != end(piece[k]); ++e) add(e->c);
        std::size_t all = 0, tri = 0; // everything in front of it has its neighbours in the list: all of them, or those in triangles
        const auto  grow = [&](bool onlyTriangles, int steps) {
            for (int r = 0; r < steps && fits(); ++r)
            {
                std::size_t&      next = onlyTriangles ? tri : all;
                const std::size_t stop = out.size();
                for (next = onlyTriangles ? std::max(tri, all) : all; next < stop; ++next)
                    for (const Coupling& k : coupled[std::size_t(out[next])])
                        if (!onlyTriangles || k.triangle) add(k.c);
            }
        };
        grow(false, 1); // of the constraints from here on both beads end up at their places, so that the patch can tell how well it has held them
        for (int it = iter; it >= 0; --it)
        {
            if (p.triangles) grow(true, order); // the second half of an expansion
            grow(false, order);                 // its first half
            if (it > 0) grow(false, 1);         // the places of its beads, moved by all their constraints in the expansion before
        }
        return fits();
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
        const PatchHead h = write(piece.data() + from, to - from, int(from), set);
        demand(h.nBeads <= 2 * kNetworkBlock, "constraints", "a patch has more beads than places");
        p.patches.push_back(h);
        from = to;
    }
    return p;
}

struct UpdateDev
{
    const PatchHead *    clusters = nullptr, *patches = nullptr;
    const PatchCons*     cons      = nullptr;
    const PatchCoupling* couplings = nullptr;
    const PatchBead*     beads     = nullptr;
    const uint16_t*      lists     = nullptr;
    const int *          slots = nullptr, *network = nullptr; // of ConstraintPlan::beadInput and ::network, from the table of the owner
    float4 *             newX = nullptr, *newV = nullptr;     // [network beads]
    int                  nClusters = 0, nPatches = 0, nNetwork = 0, nTc = 1, nCom = 0;
    int                  order = 4, iter = 1;
    bool                 triangles = false;
    float                dt = 0.0f, invdt = 0.0f, warn = 0.75f; // warn: cos^2 of lincs-warnangle

    void upload(Arrays& a, const ConstraintPlan& p)
    {
        nClusters = int(p.clusters.size()), nPatches = int(p.patches.size()), nNetwork = int(p.network.size()), triangles = p.triangles;
        clusters = a.upload(p.clusters), patches = a.upload(p.patches), cons = a.upload(p.cons), couplings = a.upload(p.couplings), beads = a.upload(p.beads), lists = a.upload(p.lists);
        newX = a.make<float4>(p.network.size()), newV = a.make<float4>(p.network.size());
    }
};

// ----------------------------------------------------------------------------------------------------------- one step
#ifdef __CUDACC__
struct Moved // beads that a thread has moved, for the sums; tc -1: none
{
    Vec<float> v[2];
    float      mass[2];
    int        tc[2], com[2];
};
__device__ __forceinline__ void take(Moved& m, int a, Vec<float> v, float inverseMass, uint32_t word)
{
    m.v[a] = v, m.mass[a] = inverseMass > 0.0f ? 1.0f / inverseMass : 0.0f, m.tc[a] = bead::tcGroup(word), m.com[a] = bead::comGroup(word);
}
// v' = lambda v - friction v + dt f / m, then x' = x + dt v'
template<bool Full>
__device__ __forceinline__ void leap(Vec<float>& x, Vec<float>& v, Vec<float> f, float im, uint32_t word, const Step& k, float dt, const float* __restrict__ lambda, const float* __restrict__ friction)
{
    Vec<float> s{ 1.0f, 1.0f, 1.0f };
    if (Full)
    {
        if (k.scaleV) s.x = s.y = s.z = lambda[bead::tcGroup(word)];
        if (k.friction) s.x -= friction[0], s.y -= friction[1], s.z -= friction[2];
    }
    const float h = dt * im;
    v = { fmaf(h, f.x, s.x * v.x), fmaf(h, f.y, s.y * v.y), fmaf(h, f.z, s.z * v.z) };
    if (word & (7u * bead::kFrozenX))
    {
        if (word & bead::kFrozenX) v.x = 0.0f;
        if (word & (bead::kFrozenX << 1)) v.y = 0.0f;
        if (word & (bead::kFrozenX << 2)) v.z = 0.0f;
    }
    x = { fmaf(dt, v.x, x.x), fmaf(dt, v.y, x.y), fmaf(dt, v.z, x.z) };
}
__device__ __forceinline__ bool usable(Vec<float> x) { return fabsf(x.x) < 1.0e6f && fabsf(x.y) < 1.0e6f && fabsf(x.z) < 1.0e6f; } // false for NaN, too
template<bool Tilted>
__device__ __forceinline__ void store(const State& st, int slot, const float4& x, const float4& v, const Packer& packer)
{
    st.x[slot] = x, st.v[slot] = v, st.p[slot] = pack<Tilted>(x, packer);
}

template<int Threads>
struct PatchShared
{
    Vec<float> x[2 * Threads];
    Vec<float> rc[Threads];                       // directions of the constraints
    float      rhs[2][Threads];
    float      matrix[Threads * kCouplingPlaces];
    uint16_t   other[Threads * kCouplingPlaces];  // coupled constraint, highest bit: in a triangle
    uint16_t   list[2 * Threads];                 // constraints of the beads
};
struct PatchBeads // the two beads of a thread
{
    int    slot[2], out[2]; // slot -1: none
    float4 x[2], v[2];
};
// Leap-frog and LINCS for one patch; all threads of the block. Adds the virial of the owned constraints and their squared relative deviations.
template<int Threads, bool Full>
__device__ __forceinline__ void solvePatch(const PatchHead& h, const State& st, const Step& k, const UpdateDev& U, const float* __restrict__ lambda, const float* __restrict__ friction,
                                           PatchShared<Threads>& sm, PatchBeads& own, float (&vir)[6], float (&deviation)[2])
{
    const int  t    = int(threadIdx.x);
    const bool mine = t < h.nCons;
    PatchCons  c{};
    if (mine)
    {
        c = U.cons[h.firstCons + t];
        for (int n = c.first; n < c.first + c.n; ++n)
        {
            const PatchCoupling q = U.couplings[h.firstCoupling + n];
            sm.matrix[n] = q.mass, sm.other[n] = uint16_t(q.c | q.triangle << 15);
        }
        sm.list[2 * t] = U.lists[2 * (h.firstCons + t)], sm.list[2 * t + 1] = U.lists[2 * (h.firstCons + t) + 1];
    }
    PatchBead  b[2] = {};
    Vec<float> x[2], v[2];
    uint32_t   word[2] = { 0u, 0u };
    KIRA_UNROLL
    for (int e = 0; e < 2; ++e)
    {
        const int place = t + e * Threads;
        x[e] = v[e] = { 0.0f, 0.0f, 0.0f };
        own.slot[e] = own.out[e] = -1, own.x[e] = own.v[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (place >= h.nBeads) continue;
        b[e]           = U.beads[h.firstBead + place];
        const int slot = U.slots[h.firstBead + place];
        own.slot[e] = slot, own.out[e] = b[e].out;
        own.x[e] = st.x[slot], own.v[e] = st.v[slot];
        x[e] = xyz(own.x[e]), v[e] = xyz(own.v[e]), word[e] = __float_as_uint(own.x[e].w);
        sm.x[place] = x[e];
        leap<Full>(x[e], v[e], xyz(st.f[slot]), own.v[e].w, word[e], k, U.dt, lambda, friction);
    }
    const float3 len = edges(st.box), inv = inverse(len);
    const auto   between = [&]() { return xyz(nearestImage(make_float3(sm.x[c.i].x - sm.x[c.j].x, sm.x[c.i].y - sm.x[c.j].y, sm.x[c.i].z - sm.x[c.j].z), len, inv, st.tilt)); };
    __syncthreads();
    Vec<float> rc{ 0.0f, 0.0f, 0.0f };
    if (mine)
    {
        const Vec<float> d = between();
        sm.rc[t] = rc = inverseRoot(dot(d, d)) * d;
    }
    __syncthreads();
    if (mine)
        for (int n = c.first; n < c.first + c.n; ++n) sm.matrix[n] *= dot(rc, sm.rc[sm.other[n] & 0x7fff]);
    KIRA_UNROLL
    for (int e = 0; e < 2; ++e)
        if (own.slot[e] >= 0) sm.x[t + e * Threads] = x[e]; // from here on the new places
    __syncthreads();
    float     lagrange = 0.0f;
    bool      warned   = false;
    const int most     = U.triangles ? 2 * U.order : U.order;
    for (int it = 0; it <= U.iter; ++it)
    {
        float sol = 0.0f;
        if (mine)
        {
            const Vec<float> d = between();
            if (it == 0) sol = c.sqrtmu * (dot(rc, d) - c.len);
            else // the constraint has turned: what is left along its new direction
            {
                const float len2 = c.len * c.len, rest = 2.0f * len2 - dot(d, d);
                warned = warned || rest < U.warn * len2;
                sol    = c.sqrtmu * (rest > 0.0f ? c.len - rest * inverseRoot(rest) : c.len);
            }
            sm.rhs[0][t] = sol;
        }
        for (int r = 0; r < most; ++r) // powers of the coupling matrix, the second half only inside triangles
        {
            __syncthreads();
            if (!mine) continue;
            float next = 0.0f;
            for (int n = c.first; n < c.first + c.n; ++n)
            {
                const int o = sm.other[n];
                if (r < U.order || (o & 0x8000)) next = fmaf(sm.matrix[n], sm.rhs[r & 1][o & 0x7fff], next);
            }
            sm.rhs[(r + 1) & 1][t] = next;
            sol += next;
        }
        __syncthreads();
        if (mine) lagrange += c.sqrtmu * sol, sm.rhs[0][t] = c.sqrtmu * sol;
        __syncthreads();
        KIRA_UNROLL
        for (int e = 0; e < 2; ++e)
        {
            if (own.slot[e] < 0) continue;
            for (int n = b[e].first; n < b[e].first + b[e].n; ++n)
            {
                const int   code = sm.list[n];
                const float s    = (code & 1 ? b[e].im : -b[e].im) * sm.rhs[0][code >> 1];
                x[e]             = x[e] + s * sm.rc[code >> 1];
            }
            sm.x[t + e * Threads] = x[e];
        }
        __syncthreads();
    }
    if (mine)
    {
        if (c.owned)
        {
            const Vec<float> d   = between();
            const float      off = dot(d, d) * inverseRoot(dot(d, d)) / c.len - 1.0f;
            if (Full && k.couple.pressure) addVirial(vir, rc, (-c.len * lagrange * U.invdt * U.invdt) * rc); // 1/2 len lagrange rc rc / dt^2
            if (Full && k.energies) deviation[0] += off * off, deviation[1] += 1.0f;
            uint32_t flags = fabsf(off) < 0.5f ? 0u : uint32_t(kConstraint); // stock stops there, too
            if (warned) flags |= atomicAdd(&st.acc->constraintWarnings, 1) >= 999 ? uint32_t(kWarnConstraint) | uint32_t(kConstraint) : uint32_t(kWarnConstraint);
            if (flags) atomicOr(&st.acc->flags, flags);
        }
        sm.rhs[0][t] = lagrange * U.invdt;
    }
    __syncthreads();
    KIRA_UNROLL
    for (int e = 0; e < 2; ++e)
    {
        if (own.slot[e] < 0) continue;
        for (int n = b[e].first; n < b[e].first + b[e].n; ++n)
        {
            const int code = sm.list[n];
            v[e]           = v[e] + ((code & 1 ? b[e].im : -b[e].im) * sm.rhs[0][code >> 1]) * sm.rc[code >> 1];
        }
        const uint32_t w = word[e];
        if (w & bead::kFrozenX) x[e].x = own.x[e].x, v[e].x = 0.0f;
        if (w & (bead::kFrozenX << 1)) x[e].y = own.x[e].y, v[e].y = 0.0f;
        if (w & (bead::kFrozenX << 2)) x[e].z = own.x[e].z, v[e].z = 0.0f;
        own.x[e] = make_float4(x[e].x, x[e].y, x[e].z, own.x[e].w), own.v[e] = make_float4(v[e].x, v[e].y, v[e].z, own.v[e].w);
    }
}
template<int Threads>
__device__ __forceinline__ void constraintSums(const State& st, const Step& k, const float (&vir)[6], const float (&deviation)[2])
{
    if (k.couple.pressure) blockSum<6, Threads>(vir, [&](int n, float s) { addExactly(&st.acc->sums.virialConstraints[n], double(s)); });
    if (k.energies) blockSum<2, Threads>(deviation, [&](int n, float s) { atomicAdd(&st.acc->constraintSum[n], rint(double(s) * 0x1p50) * 0x1p-50); }); // like addExactly(), but 1e-7 squared is a usual size here
}

template<bool Full>
__global__ void __launch_bounds__(kNetworkBlock) networkKernel(const State st, const Step k, const UpdateDev U, const float* __restrict__ lambda, const float* __restrict__ friction)
{
    __shared__ PatchShared<kNetworkBlock> sm;
    PatchBeads own;
    float      vir[6] = {}, deviation[2] = {};
    solvePatch<kNetworkBlock, Full>(U.patches[blockIdx.x], st, k, U, lambda, friction, sm, own, vir, deviation);
    KIRA_UNROLL
    for (int e = 0; e < 2; ++e)
        if (own.slot[e] >= 0 && own.out[e] >= 0) U.newX[own.out[e]] = own.x[e], U.newV[own.out[e]] = own.v[e];
    if (Full) constraintSums<kNetworkBlock>(st, k, vir, deviation);
}

template<bool Full, bool Tilted, bool Constraints>
__global__ void __launch_bounds__(kUpdateBlock) updateKernel(const State st, const Step k, const UpdateDev U, const float* __restrict__ lambda, const float* __restrict__ friction)
{
    const int plain = (st.n + kUpdateBlock - 1) / kUpdateBlock, block = int(blockIdx.x), t = int(threadIdx.x);
    Moved     m;
    bool      good = true;
    m.tc[0] = m.tc[1] = -1;
    if (block < plain)
    {
        const int i = block * kUpdateBlock + t;
        if (i < st.n)
        {
            const float4   x4 = st.x[i], v4 = st.v[i];
            const uint32_t w  = __float_as_uint(x4.w);
            if (bead::owner(w) == kOwnerPlain)
            {
                Vec<float> x = xyz(x4), v = xyz(v4);
                leap<Full>(x, v, xyz(st.f[i]), v4.w, w, k, U.dt, lambda, friction);
                const Packer packer = makePacker(st.box, st.tilt);
                store<Tilted>(st, i, make_float4(x.x, x.y, x.z, x4.w), make_float4(v.x, v.y, v.z, v4.w), packer);
                good = usable(x);
                if (Full) take(m, 0, v, v4.w, w);
            }
        }
    }
    else if constexpr (Constraints)
    {
        const int  copy = block - plain - U.nClusters;
        PatchBeads own;
        if (copy < 0)
        {
            __shared__ PatchShared<kUpdateBlock> sm;
            float vir[6] = {}, deviation[2] = {};
            solvePatch<kUpdateBlock, Full>(U.clusters[block - plain], st, k, U, lambda, friction, sm, own, vir, deviation);
            if (Full) constraintSums<kUpdateBlock>(st, k, vir, deviation);
        }
        else
        {
            const int i = copy * kUpdateBlock + t;
            own.slot[0] = own.slot[1] = -1;
            if (i < U.nNetwork) own.slot[0] = U.network[i], own.x[0] = U.newX[i], own.v[0] = U.newV[i];
        }
        const Packer packer = makePacker(st.box, st.tilt); // not before the solver: three registers more there spill on sm_70
        KIRA_UNROLL
        for (int e = 0; e < 2; ++e)
        {
            if (own.slot[e] < 0) continue;
            store<Tilted>(st, own.slot[e], own.x[e], own.v[e], packer);
            good = good && usable(xyz(own.x[e]));
            if (Full) take(m, e, xyz(own.v[e]), own.v[e].w, __float_as_uint(own.x[e].w));
        }
        if (Full) __syncthreads(); // blockSum below may have been used above
    }
    if (!good) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
    if constexpr (Full)
    {
        for (int g = 0; k.couple.kinetic && g < U.nTc; ++g)
        {
            float sum[6] = {};
            KIRA_UNROLL
            for (int a = 0; a < 2; ++a)
                if (m.tc[a] == g) addVirial(sum, m.v[a], (-m.mass[a]) * m.v[a]); // 1/2 m v v
            blockSum<6, kUpdateBlock>(sum, [&](int n, float s) { addExactly(&st.acc->sums.kinetic[g][n], double(s)); });
            __syncthreads();
        }
        for (int g = 0; k.couple.stopCom && g < U.nCom; ++g)
        {
            float sum[4] = {};
            KIRA_UNROLL
            for (int a = 0; a < 2; ++a)
                if (m.tc[a] >= 0 && m.com[a] == g) sum[0] = fmaf(m.mass[a], m.v[a].x, sum[0]), sum[1] = fmaf(m.mass[a], m.v[a].y, sum[1]), sum[2] = fmaf(m.mass[a], m.v[a].z, sum[2]), sum[3] += m.mass[a];
            blockSum<4, kUpdateBlock>(sum, [&](int n, float s) { addExactly(&st.acc->sums.com[g][n], double(s)); });
            __syncthreads();
        }
    }
}
#endif // __CUDACC__

} // namespace kira

// ---------------------------------------------------------------------------------------------------------- the part
class Update
{
public:
    Update(const System& s, const Card& card)
    {
        const kira::ConstraintPlan held  = kira::planConstraints(s);
        const kira::SitePlan       sites = kira::planSites(s);
        dev_.upload(arrays_, held), sites_.upload(arrays_, sites);
        const std::size_t beads = slots_.add(held.beadInput), network = slots_.add(held.network), parents = slots_.add(sites.beads);
        slots_.upload(arrays_);
        dev_.slots = slots_.at(beads), dev_.network = slots_.at(network), sites_.slots = slots_.at(parents);
        demand(s.periods.dt > 0.0, "dt", "the time step has to be positive");
        dev_.dt = float(s.periods.dt), dev_.invdt = float(1.0 / s.periods.dt);
        dev_.order = s.lincs.order, dev_.iter = s.lincs.iterations;
        const double turned = std::cos(double(s.lincs.warnAngle) * 0.017453292519943295769);
        dev_.warn = float(turned * turned);
        dev_.nTc = s.coupling.nTc, dev_.nCom = s.coupling.nCom;
        blocks_     = (s.size() + kira::kUpdateBlock - 1) / kira::kUpdateBlock + dev_.nClusters + (dev_.nNetwork + kira::kUpdateBlock - 1) / kira::kUpdateBlock;
        siteBlocks_ = kira::blocksFor(std::size_t(sites_.groups), 128, 16 * std::max(1, card.sms));
        path_       = "update=" + std::to_string(held.held) + " constraints in " + std::to_string(dev_.nClusters) + " blocks and " + std::to_string(dev_.nPatches) + " patches";
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("the constraints didn't get to the device");
    }
    void remap(cudaStream_t q, const State& st) { slots_.remap(q, st); }
    // lambda: [T groups], friction: [3], both on the device; read if the step asks for them
    void step(cudaStream_t q, const State& st, const Step& k, const float* lambda, const float* friction)
    {
        const bool full = k.scaleV || k.friction || k.energies || k.couple.kinetic || k.couple.pressure || k.couple.stopCom;
        if (dev_.nPatches)
        {
            if (full) kira::networkKernel<true><<<dev_.nPatches, kira::kNetworkBlock, 0, q>>>(st, k, dev_, lambda, friction);
            else kira::networkKernel<false><<<dev_.nPatches, kira::kNetworkBlock, 0, q>>>(st, k, dev_, lambda, friction);
        }
        if (st.tilted) launch<true>(q, st, k, full, lambda, friction);
        else launch<false>(q, st, k, full, lambda, friction);
        build<false>(q, st);
    }
    bool hasNonlinearSites() const { return sites_.curved > 0; }
    void sites(cudaStream_t q, const State& st, const Step&) // after a change of the box: the other sites have moved along
    {
        if (sites_.curved) build<true>(q, st);
    }
    std::size_t        bytes() const { return arrays_.bytes(); }
    std::string        path() const { return path_; }
    std::vector<Limit> limits() const { return {}; } // nothing here can overflow

private:
    template<bool Tilted>
    void launch(cudaStream_t q, const State& st, const Step& k, bool full, const float* lambda, const float* friction)
    {
        const bool held = dev_.nClusters + dev_.nNetwork > 0;
        if (full && held) kira::updateKernel<true, Tilted, true><<<blocks_, kira::kUpdateBlock, 0, q>>>(st, k, dev_, lambda, friction);
        else if (full) kira::updateKernel<true, Tilted, false><<<blocks_, kira::kUpdateBlock, 0, q>>>(st, k, dev_, lambda, friction);
        else if (held) kira::updateKernel<false, Tilted, true><<<blocks_, kira::kUpdateBlock, 0, q>>>(st, k, dev_, lambda, friction);
        else kira::updateKernel<false, Tilted, false><<<blocks_, kira::kUpdateBlock, 0, q>>>(st, k, dev_, lambda, friction);
    }
    template<bool OnlyCurved>
    void build(cudaStream_t q, const State& st)
    {
        if (sites_.groups == 0) return;
        if (st.tilted) kira::buildSitesKernel<true, OnlyCurved><<<siteBlocks_, 128, 0, q>>>(st, sites_);
        else kira::buildSitesKernel<false, OnlyCurved><<<siteBlocks_, 128, 0, q>>>(st, sites_);
    }

    kira::Arrays    arrays_;
    kira::SlotTable slots_;
    kira::UpdateDev dev_{};
    kira::SiteDev   sites_{};
    int             blocks_ = 0, siteBlocks_ = 0;
    std::string     path_;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_UPDATE_CUH
