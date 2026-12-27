// CG-V79.2: after a change of the box, scale all beads and build the nonlinear sites in one launch (SOLIS).
//
// moveKernel scales every bead, then KIRA's launch builds the nonlinear sites anew from their scaled parents. In one launch a site could read a parent before or after its
// scaling. So here a warp owns whole bundles, sites with all beads that they are built from: it scales them and hands the scaled parents over by shuffles. All other threads take
// the beads that no warp owns. Same functions on the same numbers as in the two launches: same bits.
// A bundle needs at most 32 beads, a site in it at most four parents. If one input has more, MovePlan is empty and the loop keeps the two launches.
// GMX5X_MOVE=apart: always the two launches.
#ifndef GMX5X_SOLIS_V79_MOVE_CUH
#define GMX5X_SOLIS_V79_MOVE_CUH

#include "kira_v79_common.cuh"
#include "kira_v79_motion.hpp"
#include "kira_v79_sites.cuh"
#include "solis_v79_coupling.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gmx5x
{
namespace v79
{
namespace moving
{
using kira::Vec;
constexpr int kThreads = 256, kWarp = 32;

struct MovePlan // one row and one bead (input order, -1: none) for each thread of the blocks in front
{
    std::vector<kira::BlockSite> rows; // `at`: lanes of the parents. level 0: a bead that is only scaled
    std::vector<int>             beads;
    int                          levels = 0, sites = 0, bundles = 0;
};
inline MovePlan planMove(const System& s)
{
    MovePlan               none, p;
    const kira::SiteGroups found = kira::findSites(s);
    std::vector<int>       root(std::size_t(s.size())), level(std::size_t(s.size()), 0), siteOf(std::size_t(s.size()), -1);
    std::iota(root.begin(), root.end(), 0);
    const auto find = [&](int a) { while (root[std::size_t(a)] != a) a = root[std::size_t(a)] = root[std::size_t(root[std::size_t(a)])]; return a; };
    std::vector<int> members; // in the order in which they are met, so neighbours in the input stay neighbours
    std::vector<char> known(std::size_t(s.size()), 0);
    const auto       meet = [&](int b) { if (!known[std::size_t(b)]) known[std::size_t(b)] = 1, members.push_back(b); };
    for (std::size_t n = 0; n < found.all.size(); ++n) // parents come before the sites that are built from them
    {
        const kira::Site& v = found.all[n];
        if (!v.row.curved) continue; // it moves along with the others
        if (v.parents.empty() || v.parents.size() > 4) return none;
        int deepest = 0;
        meet(v.bead);
        for (int q : v.parents) meet(q), root[std::size_t(find(q))] = find(v.bead), deepest = std::max(deepest, level[std::size_t(q)]);
        level[std::size_t(v.bead)] = deepest + 1, siteOf[std::size_t(v.bead)] = int(n), p.levels = std::max(p.levels, deepest + 1), ++p.sites;
    }
    std::vector<std::vector<int>> bundles;
    std::vector<int>              number(std::size_t(s.size()), -1), lane(std::size_t(s.size()), -1);
    for (int b : members)
    {
        int& g = number[std::size_t(find(b))];
        if (g < 0) g = int(bundles.size()), bundles.push_back({});
        bundles[std::size_t(g)].push_back(b);
    }
    for (const std::vector<int>& bundle : bundles)
    {
        if (bundle.size() > std::size_t(kWarp)) return none;
        if (p.beads.size() % std::size_t(kWarp) + bundle.size() > std::size_t(kWarp) || (p.beads.size() % std::size_t(kWarp) == 0 && !p.beads.empty())) p.beads.resize((p.beads.size() + kWarp - 1) / kWarp * kWarp, -1);
        for (int b : bundle) lane[std::size_t(b)] = int(p.beads.size() % std::size_t(kWarp)), p.beads.push_back(b);
    }
    p.bundles = int(bundles.size());
    p.beads.resize((p.beads.size() + kThreads - 1) / kThreads * kThreads, -1);
    for (int b : p.beads)
    {
        kira::BlockSite r{};
        if (b >= 0 && siteOf[std::size_t(b)] >= 0)
        {
            const kira::Site& v = found.all[std::size_t(siteOf[std::size_t(b)])];
            r.kind = uint8_t(v.row.kind), r.level = uint8_t(std::min(level[std::size_t(b)], 255)), r.count = uint8_t(v.parents.size()), r.curved = 1;
            for (std::size_t m = 0; m < v.parents.size(); ++m) r.at[m] = uint16_t(lane[std::size_t(v.parents[m])]);
            for (std::size_t m = 0; m < 3; ++m) r.p[m] = Kind(v.row.kind) != Kind::SiteN ? v.row.p[m] : m + 1 < v.weights.size() ? v.weights[m + 1] : 0.0f;
        }
        p.rows.push_back(r);
    }
    return p.levels > 255 ? none : p;
}

struct MoveDev
{
    const kira::BlockSite* rows  = nullptr;
    const int*             beads = nullptr;
    int*                   slots = nullptr; // of `beads`
    uint8_t*               owned = nullptr; // [slots of the system] 1: a warp in front moves this bead
    int                    n = 0, blocks = 0, levels = 0;
};

#ifdef __CUDACC__
// After a new order; `owned` is 0 everywhere
template<class = void>
__global__ void __launch_bounds__(kThreads) bundleSlotsKernel(const MoveDev d, const int* __restrict__ slotOfInput)
{
    const int i = int(blockIdx.x) * kThreads + int(threadIdx.x);
    if (i >= d.n) return;
    const int b = d.beads[i], slot = b < 0 ? -1 : slotOfInput[b];
    d.slots[i] = slot;
    if (slot >= 0) d.owned[slot] = 1;
}
struct SiteInWarp : kira::BlockSite // as KIRA's SiteInBlock, with up to four parents
{
    const Vec<float>* from;
    __device__ __forceinline__ SiteInWarp(const kira::BlockSite& row, const Vec<float>* parents) : kira::BlockSite(row), from(parents) {}
    __device__ __forceinline__ Vec<float> x(int m) const { return m == 1 ? from[0] : m == 2 ? from[1] : m == 3 ? from[2] : from[3]; }
    __device__ __forceinline__ float      w(int m) const { return m == 2 ? p[0] : m == 3 ? p[1] : p[2]; }
};
template<bool Tilted>
__global__ void __launch_bounds__(kThreads) moveWithSitesKernel(const State st, const Move* __restrict__ d_move, const MoveDev d)
{
    const int block = int(blockIdx.x), t = int(threadIdx.x);
    int       slot;
    float4    x = make_float4(0.0f, 0.0f, 0.0f, 0.0f), v = x;
    if (block < d.blocks)
    {
        const int             n   = block * kThreads + t;
        const kira::BlockSite row = d.rows[n];
        slot                      = d.slots[n];
        if (slot >= 0) x = st.x[slot], v = st.v[slot], scaleBead(x, v, d_move);
        const kira::Around box = kira::aroundOf(st);
        for (int level = 1; level <= d.levels; ++level)
        {
            Vec<float> from[4];
#pragma unroll
            for (int m = 0; m < 4; ++m)
            {
                const int lane = row.at[m];
                from[m]        = { __shfl_sync(0xffffffffU, x.x, lane), __shfl_sync(0xffffffffU, x.y, lane), __shfl_sync(0xffffffffU, x.z, lane) };
            }
            if (row.level != level) continue;
            bool             ok    = true;
            const Vec<float> place = kira::newPlace(SiteInWarp(row, from), kira::xyz(x), box, ok);
            if (!ok) atomicOr(&st.acc->flags, uint32_t(kGeometry));
            x = make_float4(place.x, place.y, place.z, x.w);
        }
        if (slot < 0) return;
    }
    else
    {
        slot = (block - d.blocks) * kThreads + t;
        if (slot >= st.n) return;
        x = st.x[slot], v = st.v[slot];
        if (d.owned[slot]) return;
        scaleBead(x, v, d_move);
    }
    const uint4 p = pack<Tilted>(x, makePacker(st.box, st.tilt));
    st.v[slot] = v, st.x[slot] = x, st.p[slot] = p;
    placeCharge(st, uint32_t(slot), p);
}

class Mover // for a box with nonlinear sites and a barostat
{
public:
    Mover(const System& s, const MovePlan& p) : text_(", " + std::to_string(p.sites) + " sites built with the scaling")
    {
        d_.n = int(p.beads.size()), d_.blocks = d_.n / kThreads, d_.levels = p.levels, all_ = std::size_t(s.size());
        d_.rows = arrays_.upload(p.rows), d_.beads = arrays_.upload(p.beads), d_.slots = arrays_.make<int>(p.beads.size()), d_.owned = arrays_.make<uint8_t>(all_);
        others_ = (s.size() + kThreads - 1) / kThreads;
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("the tables of the moved beads didn't get to the device"); // a copy may return before it has arrived, and the loop's stream doesn't wait for it
    }
    void remap(cudaStream_t q, const State& st)
    {
        if (cudaMemsetAsync(d_.owned, 0, all_, q) != cudaSuccess) throw std::runtime_error("the marks of the moved beads can't be cleared");
        bundleSlotsKernel<><<<d_.blocks, kThreads, 0, q>>>(d_, st.slotOfInput);
    }
    void move(cudaStream_t q, const State& st, const Move* move) // on steps that scale the box
    {
        if (st.tilted) moveWithSitesKernel<true><<<d_.blocks + others_, kThreads, 0, q>>>(st, move, d_);
        else moveWithSitesKernel<false><<<d_.blocks + others_, kThreads, 0, q>>>(st, move, d_);
    }
    std::size_t        bytes() const { return arrays_.bytes(); }
    const std::string& path() const { return text_; }
    // null: no such sites, no barostat, too large a bundle, or GMX5X_MOVE=apart
    static Mover* make(const System& s, bool nonlinear, bool barostat)
    {
        const char* const e = std::getenv("GMX5X_MOVE");
        if (!nonlinear || !barostat || (e && !std::strcmp(e, "apart"))) return nullptr;
        const MovePlan p = planMove(s);
        return p.rows.empty() ? nullptr : new Mover(s, p);
    }

private:
    kira::Arrays arrays_;
    MoveDev      d_{};
    std::string  text_;
    std::size_t  all_    = 0;
    int          others_ = 0;
};
#endif // __CUDACC__

} // namespace moving
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_SOLIS_V79_MOVE_CUH
