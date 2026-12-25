// CG-V79: virtual sites (KIRA): places after an update or a change of the box, forces to the parents, velocities for output.
//
// Most sites ride in the blocks of the update (kira_v79_motion.hpp), which use the functions of this file. The launches here are left for the others, and for the forces of
// all sites on steps with output. Sites that are built from each other form a group, and one thread of a launch works on a whole group: forwards when it builds them,
// backwards when it spreads their forces. These are rounded to the grid of onGrid(), and the first parent gets what the others leave, so nothing is lost. What several sites
// give to one parent is added up as whole numbers before it meets the other forces of that bead, which needn't be on the grid (mesh, pulling, PLUMED): so no order matters.
// Formulas: kira_v79_physics.hpp.
#ifndef GMX5X_KIRA_V79_SITES_CUH
#define GMX5X_KIRA_V79_SITES_CUH

#include "kira_v79_common.cuh"
#include "kira_v79_motion.hpp"

namespace gmx5x
{
namespace v79
{
namespace kira
{

struct SiteDev // SitePlan
{
    const SiteRow* rows    = nullptr;
    const int*     start   = nullptr;
    const float*   weights = nullptr;
    const int*     slots   = nullptr; // SitePlan::beads, translated; from the table of the owner
    const int *    shared = nullptr, *expected = nullptr;
    int*           arrived = nullptr; // [shared parents] forces of the present step, and their sums [3 * shared parents] in units of 2^-11 kJ/(mol nm); 0 between launches
    unsigned long long* sums = nullptr;
    int            groups = 0, riding = 0, curved = 0;

    void upload(Arrays& a, const SitePlan& p)
    {
        groups = int(p.start.size()) - 1, riding = p.riding, curved = p.curved;
        if (!groups) return;
        rows = a.upload(p.rows), start = a.upload(p.start), weights = a.upload(p.weights), shared = a.upload(p.shared), expected = a.upload(p.expected);
        arrived = a.upload(std::vector<int>(p.expected.size(), 0)), sums = a.upload(std::vector<unsigned long long>(3 * p.expected.size(), 0));
    }
};
// What the blocks of the update do themselves, with the virial: forces of sites unless they are written to a file, bonded terms unless somebody needs their energy or
// the complete forces before, as PLUMED does.
V79_HD bool forcesRide(const Step& k) { return !k.output; }
V79_HD bool termsRide(const Step& k) { return !k.output && !k.energies && !k.bias; }
// How many Updates exist that do so. A program may run Terms with another update, which knows nothing of all this: then Terms has to do everything.
inline int updatesThatCarry = 0;

#ifdef __CUDACC__
// ----------------------------------------------------------------------------------------------------------- one site
struct Around // box for nearest images
{
    float3 len, inv;
    Tilt   tilt;
    __device__ __forceinline__ Vec<float> nearest(Vec<float> d) const { return xyz(nearestImage(make_float3(d.x, d.y, d.z), len, inv, tilt)); }
};
__device__ __forceinline__ Around aroundOf(const State& st)
{
    const float3 len = edges(st.box);
    return { len, inverse(len), st.tilt };
}
// The force of PLUMED or of the mesh on a site isn't on the grid. Its rest is rounded up or down by chance: many small equal ones would otherwise all be wrong by the same.
// x: any numbers that are different from step to step and from site to site
__device__ __forceinline__ Vec<float> onGridByChance(Vec<float> f, Vec<float> x)
{
    const uint32_t seed  = (__float_as_uint(x.x) ^ __float_as_uint(x.y) * 0x9e3779b1U ^ __float_as_uint(x.z) * 0x85ebca77U) * 0xc2b2ae3dU;
    const auto     round = [](float v, uint32_t h) {
        const float whole = rintf(v * 2048.0f), rest = v * 2048.0f - whole, chance = float(((h ^ h >> 15) * 0x2c1b3c6dU) >> 8) * 0x1p-24f;
        return (chance < fabsf(rest) ? whole + copysignf(1.0f, rest) : whole) * 0.00048828125f; // a force on the grid has no rest and stays as it is
    };
    return { round(f.x, seed), round(f.y, seed + 0x9e3779b9U), round(f.z, seed + 0x3c6ef372U) };
}
// s.kind, s.count (parents), s.p (numbers of its type); s.x(m), s.w(m): place and weight of its parent m = 1 .. count
struct SiteFrame // vectors from parent 1 to the others
{
    Vec<float> a, b, c;
};
template<class Site>
__device__ __forceinline__ SiteFrame siteFrame(const Site& s, const Around& box)
{
    const Vec<float> o = s.x(1), none{ 0, 0, 0 };
    return { s.count > 1 ? box.nearest(s.x(2) - o) : none, s.count > 2 ? box.nearest(s.x(3) - o) : none, s.count > 3 ? box.nearest(s.x(4) - o) : none };
}
// Its new place. A site stays in the periodic image where it was, as in stock.
template<class Site>
__device__ __forceinline__ Vec<float> newPlace(const Site& s, Vec<float> old, const Around& box, bool& ok)
{
    const Vec<float> o = s.x(1);
    Vec<float>       d{ 0, 0, 0 };
    if (Kind(s.kind) == Kind::SiteN)
        for (int m = 2; m <= s.count; ++m) d = d + s.w(m) * box.nearest(s.x(m) - o);
    else
    {
        const SiteFrame q = siteFrame(s, box);
        d = placeSite(Kind(s.kind), s.p, q.a, q.b, q.c, ok);
    }
    const Vec<float> place = o + d, away = place - old;
    float3           k;
    (void)nearestImage(make_float3(away.x, away.y, away.z), box.len, box.inv, box.tilt, k);
    return k.x != 0.0f || k.y != 0.0f || k.z != 0.0f ? place - xyz(fromFraction(k, box.len, box.tilt)) : place;
}
// The force F of the site, which is at `here`, goes to the parents: push(m, force)
template<bool Virial, class Site, class Push>
__device__ __forceinline__ void spreadForce(const Site& s, Vec<float> F, Vec<float> here, const Around& box, Push push, float (&vir)[6])
{
    const Kind kind = Kind(s.kind);
    Vec<float> rest = F;
    if (kind == Kind::SiteN)
        for (int m = 2; m <= s.count; ++m)
        {
            const Vec<float> f = onGrid(s.w(m) * F);
            rest = rest - f, push(m, f);
        }
    else
    {
        const SiteFrame q = siteFrame(s, box);
        Vec<float>      f[4];
        spreadSite(kind, s.p, q.a, q.b, q.c, F, f);
        KIRA_UNROLL
        for (int m = 1; m < 4; ++m)
            if (m < s.count) f[m] = onGrid(f[m]), rest = rest - f[m], push(m + 1, f[m]);
        if (Virial && isNonlinear(kind)) // the others leave it alone
        {
            bool             ok = true;
            const Vec<float> d  = placeSite(kind, s.p, q.a, q.b, q.c, ok);
            addVirial(vir, q.a, f[1]), addVirial(vir, q.b, f[2]), addVirial(vir, q.c, f[3]), addVirial(vir, d, -F);
        }
    }
    push(1, onGridByChance(rest, here));
}
template<class Site, class Speed>
__device__ __forceinline__ Vec<float> newVelocity(const Site& s, Speed v, const Around& box)
{
    const Vec<float> v0 = v(1), none{ 0, 0, 0 };
    if (Kind(s.kind) == Kind::SiteN)
    {
        Vec<float> sum = v0;
        for (int m = 2; m <= s.count; ++m) sum = sum + s.w(m) * (v(m) - v0);
        return sum;
    }
    const SiteFrame q = siteFrame(s, box);
    return v0 + siteVelocity(Kind(s.kind), s.p, q.a, q.b, q.c, s.count > 1 ? v(2) - v0 : none, s.count > 2 ? v(3) - v0 : none, s.count > 3 ? v(4) - v0 : none);
}

// ---------------------------------------------------------------------------------------- launches, groups from `from` on
struct SiteOnCard : SiteRow
{
    const State& st;
    const int*   slots;
    const float* weights;
    __device__ __forceinline__ SiteOnCard(const State& state, const SiteDev& d, int row) : SiteRow(d.rows[row]), st(state), slots(d.slots + first), weights(d.weights + first) {}
    __device__ __forceinline__ Vec<float> x(int m) const { return xyz(st.x[slots[m]]); }
    __device__ __forceinline__ float      w(int m) const { return weights[m]; }
};
// Places. x of the parents is complete. OnlyCurved: after a change of the box, when all positions have been scaled
template<bool Tilted, bool OnlyCurved>
__global__ void __launch_bounds__(128) buildSitesKernel(const State st, const SiteDev d, const int from)
{
    const Around box    = aroundOf(st);
    const Packer packer = makePacker(st.box, st.tilt);
    for (int g = from + int(blockIdx.x) * 128 + int(threadIdx.x); g < d.groups; g += int(gridDim.x) * 128)
        for (int n = d.start[g]; n < d.start[g + 1]; ++n)
        {
            const SiteOnCard s(st, d, n);
            if (OnlyCurved && !s.curved) continue;
            bool             ok    = true;
            const int        slot  = s.slots[0];
            const float4     old   = st.x[slot];
            const Vec<float> place = newPlace(s, xyz(old), box, ok);
            if (!ok) atomicOr(&st.acc->flags, uint32_t(kGeometry));
            const float4 now = make_float4(place.x, place.y, place.z, old.w);
            st.x[slot]       = now;
            st.p[slot]       = pack<Tilted>(now, packer);
        }
}

// The last one of those that push a shared parent adds the sum to its force.
__device__ __forceinline__ void pushParent(const State& st, const SiteDev& d, int slot, int parent, Vec<float> f)
{
    float4& to = st.f[slot];
    if (parent < 0) // nobody else touches this bead
    {
        to.x += f.x, to.y += f.y, to.z += f.z;
        return;
    }
    if (!(fabsf(f.x) < 1e12f && fabsf(f.y) < 1e12f && fabsf(f.z) < 1e12f)) atomicOr(&st.acc->flags, uint32_t(kNonFinite)); // a whole number would hide it
    unsigned long long* const s = d.sums + 3 * std::size_t(parent);
    atomicAdd(s, (unsigned long long)(long long)(f.x * 2048.0f)), atomicAdd(s + 1, (unsigned long long)(long long)(f.y * 2048.0f)), atomicAdd(s + 2, (unsigned long long)(long long)(f.z * 2048.0f));
    __threadfence();
    if (atomicAdd(d.arrived + parent, 1) + 1 < d.expected[parent]) return;
    __threadfence();
    to.x += float((long long)s[0]) * 0x1p-11f, to.y += float((long long)s[1]) * 0x1p-11f, to.z += float((long long)s[2]) * 0x1p-11f;
    s[0] = s[1] = s[2] = 0, d.arrived[parent] = 0;
}
// Forces of the sites to their parents, f of a site is 0 afterwards. Linear sites leave the virial alone, the others change it by -1/2 (sum of d f over the parents - d F).
template<bool Virial, bool Velocities>
__global__ void __launch_bounds__(128) spreadSitesKernel(const State st, const SiteDev d, const int from)
{
    const Around box    = aroundOf(st);
    float        vir[6] = {};
    for (int g = from + int(blockIdx.x) * 128 + int(threadIdx.x); g < d.groups; g += int(gridDim.x) * 128)
    {
        for (int n = d.start[g + 1] - 1; n >= d.start[g]; --n)
        {
            const SiteOnCard s(st, d, n);
            const float4     F = st.f[s.slots[0]]; // complete, because only this thread pushes sites of its group
            st.f[s.slots[0]]   = make_float4(0.0f, 0.0f, 0.0f, F.w);
            spreadForce<Virial>(s, xyz(F), xyz(st.x[s.slots[0]]), box, [&](int m, Vec<float> f) { pushParent(st, d, s.slots[m], d.shared[s.first + m], f); }, vir);
        }
        if (Velocities)
            for (int n = d.start[g]; n < d.start[g + 1]; ++n)
            {
                const SiteOnCard s(st, d, n);
                const Vec<float> v = newVelocity(s, [&](int m) { return xyz(st.v[s.slots[m]]); }, box);
                st.v[s.slots[0]]   = make_float4(v.x, v.y, v.z, 0.0f);
            }
    }
    if (Virial && d.curved) blockSum<6, 128>(vir, [&](int k, float s) { addExactly(&st.acc->sums.virialForces[k], double(s)); });
}
#endif // __CUDACC__

} // namespace kira
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_SITES_CUH
