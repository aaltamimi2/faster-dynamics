// CG-V79: virtual sites (KIRA): places after an update or a change of the box, forces to the parents, velocities for output.
//
// Sites that depend on each other form a group, and one thread works on a whole group: forwards when it builds them, backwards when it spreads their forces. So sites of
// sites need no launches of their own. Up to eight sites that share parents are put into one group, too, and most parents then get forces from one thread only.
// The others (long chains of sites) add up in 64-bit integers, which gives the same bits in any order. Formulas: kira_v79_physics.hpp.
#ifndef GMX5X_KIRA_V79_SITES_CUH
#define GMX5X_KIRA_V79_SITES_CUH

#include "kira_v79_common.cuh"

#include <tuple>

namespace gmx5x
{
namespace v79
{
namespace kira
{

struct SiteRow
{
    int   kind, first, count; // place of the site in the list of beads, its parents follow; number of parents
    int   curved;             // doesn't simply move along when all positions are scaled: nonlinear, or built from such a site
    float p[3];
};
struct SitePlan
{
    std::vector<SiteRow> rows;       // group by group, each site behind the sites that it is built from
    std::vector<int>     start{ 0 }; // of the groups
    std::vector<int>     beads;
    std::vector<float>   weights;    // of the parents of SiteN, at the places of `beads`; empty if there are none
    std::vector<int>     sum;        // at the places of `beads`: number of the parent in `shared`, -1 if only this group pushes it; empty if nothing is shared
    std::vector<int>     shared;     // beads that get forces from more than one group
    int                  curved = 0, longest = 0;
};
constexpr int kSitesOfThread = 8;    // sites that share parents are put together up to this number
// Stock builds the kinds in the order of Kind and the sites of a kind in the order of the topology, and refuses a site that needs a later one (checkVsiteHierarchy()).
// So this order is good for every group, too.
inline SitePlan planSites(const System& s)
{
    struct Site
    {
        SiteRow            row;
        int                bead;
        std::vector<int>   parents;
        std::vector<float> weights;
    };
    SitePlan          p;
    std::vector<Site> all;
    std::vector<int>  siteOf(std::size_t(s.size()), -1), root;
    const auto        find = [&](int a) { while (root[std::size_t(a)] != a) a = root[std::size_t(a)] = root[std::size_t(root[std::size_t(a)])]; return a; };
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
            Site v{ { k, 0, 0, isNonlinear(Kind(k)), { t[0], t[1], t[2] } }, b, {}, {} };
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
                v.row.curved |= all[std::size_t(up)].row.curved;
            }
            siteOf[std::size_t(b)] = me;
            p.curved += v.row.curved;
            all.push_back(std::move(v));
        }
    }
    // Sites with the same parents go together if the group stays short.
    std::vector<int> size(all.size(), 0), first(std::size_t(s.size()), -1);
    for (std::size_t n = 0; n < all.size(); ++n) ++size[std::size_t(find(int(n)))];
    for (std::size_t n = 0; n < all.size(); ++n)
        for (int q : all[n].parents)
        {
            int& other = first[std::size_t(q)];
            if (other < 0) other = int(n);
            const int a = find(other), b = find(int(n));
            if (a == b) continue;
            if (size[std::size_t(a)] + size[std::size_t(b)] > kSitesOfThread) other = int(n); // the next ones may fit to this one
            else root[std::size_t(b)] = a, size[std::size_t(a)] += size[std::size_t(b)];
        }
    std::vector<std::vector<int>> groups; // sites that are connected with each other, each group in the order from above
    std::vector<int>              groupOf(all.size(), -1);
    for (std::size_t n = 0; n < all.size(); ++n)
    {
        int& g = groupOf[std::size_t(find(int(n)))];
        if (g < 0) g = int(groups.size()), groups.push_back({});
        groups[std::size_t(g)].push_back(int(n));
    }
    // equal work next to each other, so that the lanes of a warp do the same
    std::stable_sort(groups.begin(), groups.end(), [&](const std::vector<int>& a, const std::vector<int>& b) {
        const Site &u = all[std::size_t(a[0])], &v = all[std::size_t(b[0])];
        return std::make_tuple(a.size(), u.row.kind, u.parents.size()) < std::make_tuple(b.size(), v.row.kind, v.parents.size());
    });
    for (const auto& g : groups)
    {
        for (int n : g)
        {
            Site& v     = all[std::size_t(n)];
            v.row.first = int(p.beads.size()), v.row.count = int(v.parents.size());
            p.beads.push_back(v.bead), p.beads.insert(p.beads.end(), v.parents.begin(), v.parents.end());
            p.weights.push_back(0.0f), p.weights.insert(p.weights.end(), v.weights.begin(), v.weights.end()), p.weights.resize(p.beads.size(), 0.0f);
            p.rows.push_back(v.row);
        }
        p.start.push_back(int(p.rows.size())), p.longest = std::max(p.longest, int(g.size()));
    }
    if (s.of(Kind::SiteN).empty()) p.weights.clear();
    // Which parents does more than one group push?
    std::vector<int> pusher(std::size_t(s.size()), -1), number(std::size_t(s.size()), -1);
    const auto       eachParent = [&](auto&& f) {
        for (std::size_t g = 0; g + 1 < p.start.size(); ++g)
            for (int n = p.start[g]; n < p.start[g + 1]; ++n)
                for (int m = 1; m <= p.rows[std::size_t(n)].count; ++m) f(int(g), std::size_t(p.rows[std::size_t(n)].first + m));
    };
    eachParent([&](int g, std::size_t place) {
        const std::size_t b = std::size_t(p.beads[place]);
        if (pusher[b] >= 0 && pusher[b] != g && number[b] < 0) number[b] = int(p.shared.size()), p.shared.push_back(int(b));
        pusher[b] = g;
    });
    if (p.shared.empty()) return p;
    p.sum.assign(p.beads.size(), -1);
    eachParent([&](int, std::size_t place) { p.sum[place] = number[std::size_t(p.beads[place])]; });
    return p;
}

struct SiteDev
{
    const SiteRow* rows    = nullptr;
    const int*     start   = nullptr;
    const float*   weights = nullptr;
    const int*     slots   = nullptr; // SitePlan::beads, translated; from the table of the owner
    const int*     sum     = nullptr;
    const int*     sharedSlots = nullptr;     // SitePlan::shared, translated
    unsigned long long* sums = nullptr;       // [3 * shared] forces in units of 2^-40, 0 between two launches
    int            groups = 0, curved = 0, shared = 0;

    void upload(Arrays& a, const SitePlan& p)
    {
        groups = int(p.start.size()) - 1, curved = p.curved;
        if (groups) rows = a.upload(p.rows), start = a.upload(p.start), weights = a.upload(p.weights);
    }
    void uploadSums(Arrays& a, const SitePlan& p) // only for whoever spreads forces
    {
        shared = int(p.shared.size());
        if (shared) sum = a.upload(p.sum), sums = a.upload(std::vector<unsigned long long>(3 * p.shared.size(), 0ULL));
    }
};

#ifdef __CUDACC__
struct SiteFrame // vectors from parent 1 to the others
{
    Vec<float> a, b, c;
};
__device__ __forceinline__ SiteFrame siteFrame(const SiteRow& r, const int* slots, const float4* x, const Cell<float>& cell)
{
    const Vec<float> o = xyz(x[slots[1]]), none{ 0, 0, 0 };
    return { r.count > 1 ? nearest(xyz(x[slots[2]]) - o, cell) : none, r.count > 2 ? nearest(xyz(x[slots[3]]) - o, cell) : none, r.count > 3 ? nearest(xyz(x[slots[4]]) - o, cell) : none };
}
// Builds the sites of one group. x of the parents is complete. A site stays in the periodic image where it was, as in stock.
template<bool Tilted, bool OnlyCurved>
__device__ __forceinline__ void buildSites(const int group, const SiteDev& d, const State& st, const Cell<float>& cell, const Packer& packer)
{
    for (int n = d.start[group]; n < d.start[group + 1]; ++n)
    {
        const SiteRow r     = d.rows[n];
        const int*    slots = d.slots + r.first;
        const int     site  = slots[0];
        const Kind    kind  = Kind(r.kind);
        if (OnlyCurved && !r.curved) continue;
        const float4     o4 = st.x[slots[1]];
        const Vec<float> o = xyz(o4);
        Vec<float>       place;
        bool             ok = true;
        if (kind == Kind::SiteN)
        {
            Vec<float> s{ 0, 0, 0 };
            for (int m = 1; m < r.count; ++m) s = s + d.weights[r.first + 1 + m] * nearest(xyz(st.x[slots[1 + m]]) - o, cell);
            place = o + s;
        }
        else
        {
            const SiteFrame q = siteFrame(r, slots, st.x, cell);
            place = o + placeSite(kind, r.p, q.a, q.b, q.c, ok);
        }
        if (!ok) atomicOr(&st.acc->flags, uint32_t(kGeometry));
        const float4     old = st.x[site];
        const Vec<float> k   = imageOf(place - xyz(old), cell);
        if (k.x != 0.0f || k.y != 0.0f || k.z != 0.0f) place = place - fromFraction(k, cell);
        const float4 now = make_float4(place.x, place.y, place.z, old.w);
        st.x[site]       = now;
        st.p[site]       = pack<Tilted>(now, packer);
    }
}
template<bool Tilted, bool OnlyCurved> // OnlyCurved: after a change of the box, when all positions have been scaled
__global__ void __launch_bounds__(128) buildSitesKernel(const State st, const SiteDev d)
{
    const Cell<float> cell   = cellOf(st);
    const Packer      packer = makePacker(st.box, st.tilt);
    for (int g = int(blockIdx.x) * 128 + int(threadIdx.x); g < d.groups; g += int(gridDim.x) * 128) buildSites<Tilted, OnlyCurved>(g, d, st, cell, packer);
}

// Force on the parent at `place` of the list
__device__ __forceinline__ void pushParent(const SiteDev& d, const State& st, int place, Vec<float> v)
{
    const int n = d.shared ? d.sum[place] : -1;
    if (n < 0) // nobody else adds to it
    {
        const int    slot = d.slots[place];
        const float4 old  = st.f[slot];
        st.f[slot]        = make_float4(old.x + v.x, old.y + v.y, old.z + v.z, old.w);
        return;
    }
    if (!(fabsf(v.x) + fabsf(v.y) + fabsf(v.z) < 0x1p22f)) atomicOr(&st.acc->flags, uint32_t(kNonFinite)); // an integer would hide it
    const auto whole = [](float c) { return (unsigned long long)(llrint(double(c) * 0x1p40)); };
    atomicAdd(&d.sums[3 * n], whole(v.x)), atomicAdd(&d.sums[3 * n + 1], whole(v.y)), atomicAdd(&d.sums[3 * n + 2], whole(v.z));
}
template<int = 0>
__global__ void __launch_bounds__(128) sharedParentsKernel(const State st, const SiteDev d)
{
    for (int n = int(blockIdx.x) * 128 + int(threadIdx.x); n < d.shared; n += int(gridDim.x) * 128)
    {
        const auto   part = [&](int c) { const double v = double((long long)(d.sums[3 * n + c])) * 0x1p-40; d.sums[3 * n + c] = 0ULL; return float(v); };
        const int    slot = d.sharedSlots[n];
        const float4 old  = st.f[slot];
        const float  x = part(0), y = part(1), z = part(2);
        st.f[slot] = make_float4(old.x + x, old.y + y, old.z + z, old.w);
    }
}

// Forces of the sites to their parents, f of a site is 0 afterwards. Linear sites leave the virial alone, the others change it by -1/2 (sum of d f over the parents - d F).
template<bool Virial, bool Velocities>
__global__ void __launch_bounds__(128) spreadSitesKernel(const State st, const SiteDev d)
{
    const Cell<float> cell   = cellOf(st);
    float             vir[6] = {};
    for (int g = int(blockIdx.x) * 128 + int(threadIdx.x); g < d.groups; g += int(gridDim.x) * 128)
    {
        for (int n = d.start[g + 1] - 1; n >= d.start[g]; --n)
        {
            const SiteRow    r     = d.rows[n];
            const int*       slots = d.slots + r.first;
            const Kind       kind  = Kind(r.kind);
            const float4     f4    = st.f[slots[0]];
            const Vec<float> F     = xyz(f4);
            st.f[slots[0]]         = make_float4(0.0f, 0.0f, 0.0f, f4.w);
            if (kind == Kind::SiteN)
            {
                Vec<float> rest = F; // the first parent gets what is left, so that nothing is lost
                for (int m = 1; m < r.count; ++m)
                {
                    const Vec<float> part = d.weights[r.first + 1 + m] * F;
                    rest                  = rest - part;
                    pushParent(d, st, r.first + 1 + m, part);
                }
                pushParent(d, st, r.first + 1, rest);
                continue;
            }
            const SiteFrame q = siteFrame(r, slots, st.x, cell);
            Vec<float>      f[4];
            spreadSite(kind, r.p, q.a, q.b, q.c, F, f);
            KIRA_UNROLL
            for (int m = 0; m < 4; ++m)
                if (m < r.count) pushParent(d, st, r.first + 1 + m, f[m]);
            if (Virial && isNonlinear(kind)) // the others leave it alone
            {
                bool             ok = true;
                const Vec<float> s  = placeSite(kind, r.p, q.a, q.b, q.c, ok);
                addVirial(vir, q.a, f[1]), addVirial(vir, q.b, f[2]), addVirial(vir, q.c, f[3]), addVirial(vir, s, -F);
            }
        }
        if (Velocities)
            for (int n = d.start[g]; n < d.start[g + 1]; ++n)
            {
                const SiteRow    r     = d.rows[n];
                const int*       slots = d.slots + r.first;
                const Kind       kind  = Kind(r.kind);
                const Vec<float> v0    = xyz(st.v[slots[1]]), none{ 0, 0, 0 };
                Vec<float>       v     = v0;
                if (kind == Kind::SiteN)
                    for (int m = 1; m < r.count; ++m) v = v + d.weights[r.first + 1 + m] * (xyz(st.v[slots[1 + m]]) - v0);
                else
                {
                    const SiteFrame q = siteFrame(r, slots, st.x, cell);
                    v = v0 + siteVelocity(kind, r.p, q.a, q.b, q.c, r.count > 1 ? xyz(st.v[slots[2]]) - v0 : none, r.count > 2 ? xyz(st.v[slots[3]]) - v0 : none, r.count > 3 ? xyz(st.v[slots[4]]) - v0 : none);
                }
                st.v[slots[0]] = make_float4(v.x, v.y, v.z, 0.0f);
            }
    }
    if (Virial && d.curved) blockSum<6, 128>(vir, [&](int k, float s) { addExactly(&st.acc->sums.virialForces[k], double(s)); });
}
#endif // __CUDACC__

} // namespace kira
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_SITES_CUH
