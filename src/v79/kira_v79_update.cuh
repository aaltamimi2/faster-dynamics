// CG-V79: the update (KIRA). New velocities and places, LINCS for any network of constraints, sites, and the sums that the couplings need.
//
//   launch "networks"  only for networks of more than 32 coupled constraints. Each block solves a patch: beads that it owns and around them every constraint that can
//                      still change their result. It reads the state and writes the new places of its own beads into a buffer, so no block reads what another one writes.
//   launch "update"    blocks with whole molecules do everything for them | blocks over all slots move the beads that nothing ties | blocks that copy the buffer
//   launch "sites"     builds the virtual sites of families that are too large for a block
//
// What belongs into a block: kira_v79_motion.hpp. There, on ordinary steps, 32 lanes do 32 bonded terms of one kind, then each lane one virtual site, and forces are added
// in shared memory as whole numbers of the grid of onGrid(): the sum is the same in any order, and the same as in Terms, which does the bonded terms on steps with energies,
// and all of it on steps with output. Restraints of positions come behind the terms, each from the thread that moves the bead. Constraints that are coupled share a warp, so LINCS needs neither shared memory nor barriers: lanes ask each other for places, directions and
// right-hand sides with shuffles.
//
// LINCS is stock's (lincs.cpp, do_lincs): expansion of any order, the second half of it inside triangles, any number of iterations, warnings beyond lincs-warnangle.
// A patch gives the same numbers as the whole network: with order n and k iterations a result depends on constraints up to n + k (n + 1) steps away, twice n inside triangles.
//
// Frozen axes (stock: update.cpp, constr.cpp, mdatoms.cpp): velocity 0, place unchanged. LINCS takes a bead that is frozen along some axes with its full mass and its
// motion along those axes is dropped afterwards; a bead frozen along all of them doesn't give way at all.
#ifndef GMX5X_KIRA_V79_UPDATE_CUH
#define GMX5X_KIRA_V79_UPDATE_CUH

#include "kira_v79_common.cuh"
#include "kira_v79_motion.hpp"
#include "kira_v79_pull.cuh"
#include "kira_v79_restraints.cuh"
#include "kira_v79_sites.cuh"
#include "kira_v79_tie.cuh"

#include <string>

namespace gmx5x
{
namespace v79
{
namespace kira
{

struct UpdateDev
{
    // blocks, MotionPlan
    const BlockHead* blocks  = nullptr;
    const LaneRow*   lanes   = nullptr;
    const BlockSite* rows    = nullptr;
    const TermRow*   terms   = nullptr; // or
    const ShortRow*    shortTerms = nullptr;
    const TermNumbers* numbers    = nullptr;
    const Tether*    tethers = nullptr;
    const uint16_t*  where   = nullptr;
    const float*     weights = nullptr;
    const BeadPull*  pulls   = nullptr; // [kPlaces] for each block
    const float4*    onGroup = nullptr; // forces on the pull groups, see pullForces()
    // networks, NetworkPlan
    const PatchHead*     patches   = nullptr;
    const PatchCons*     cons      = nullptr;
    const PatchCoupling* couplings = nullptr;
    const PatchBead*     beads     = nullptr;
    const uint16_t*      lists     = nullptr;
    float4 *             newX = nullptr, *newV = nullptr;                              // [network beads]
    const int *          slots = nullptr, *patchSlots = nullptr, *network = nullptr;   // of MotionPlan::beadInput, NetworkPlan::beadInput, ::network, from the table of the owner
    int                  nBlocks = 0, nPlain = 0, nPatches = 0, nNetwork = 0, nTc = 1, nCom = 0; // nPlain: blocks over all slots
    int                  order = 4, iter = 1;
    bool                 triangles = false;                                            // in networks
    float                dt = 0.0f, invdt = 0.0f, warn = 0.75f;                        // warn: cos^2 of lincs-warnangle
    float                most = 0.0f;                                                  // the largest force that a block may add as a whole number
    float                common[3] = {};                                               // MotionPlan::common and ::scaled
    bool                 scaled    = false;

    void upload(Arrays& a, const MotionPlan& p)
    {
        nBlocks = int(p.blocks.size()), nPatches = int(p.networks.patches.size()), nNetwork = int(p.networks.network.size());
        most = kBlockForce / float(p.pushes + 1);
        blocks = a.upload(p.blocks), lanes = a.upload(p.lanes), rows = a.upload(p.rows), terms = a.upload(p.terms), shortTerms = a.upload(p.shortTerms), numbers = a.upload(p.numbers), tethers = a.upload(p.tethers), where = a.upload(p.where), weights = a.upload(p.weights), pulls = a.upload(p.pulls);
        patches = a.upload(p.networks.patches), cons = a.upload(p.networks.cons), couplings = a.upload(p.networks.couplings), beads = a.upload(p.networks.beads), lists = a.upload(p.networks.lists);
        for (const PatchHead& h : p.networks.patches) triangles = triangles || h.triangles > 0;
        for (std::size_t d = 0; d < 3; ++d) common[d] = p.common[d];
        scaled = p.scaled;
        newX = a.make<float4>(p.networks.network.size()), newV = a.make<float4>(p.networks.network.size());
    }
};

#ifdef __CUDACC__
// ----------------------------------------------------------------------------------------------------------- one bead
constexpr uint32_t kFrozenAny = 7u * bead::kFrozenX;
constexpr int kBeadsEach = 2;                                    // plain beads that a thread moves in a launch that has blocks of molecules, too. With 4 some small boxes were 1 to 3 % slower (RTX 4000 SFF Ada)
constexpr int kMostMoved = kBeadsEach > 2 ? kBeadsEach : 2;      // a thread of a block of molecules moves two
template<int N>
struct Moved // beads that a thread has moved, for the sums; tc -1: none
{
    Vec<float> v[N];
    float      mass[N];
    int        tc[N], com[N];
};
template<int N>
__device__ __forceinline__ void take(Moved<N>& m, int a, Vec<float> v, float inverseMass, uint32_t word)
{
    m.v[a] = v, m.mass[a] = inverseMass > 0.0f ? 1.0f / inverseMass : 0.0f, m.tc[a] = bead::tcGroup(word), m.com[a] = bead::comGroup(word);
}
// v' = lambda v - friction v + dt f / m, then x' = x + dt v'
template<bool Full>
__device__ __forceinline__ void leap(Vec<float>& x, Vec<float>& v, Vec<float> f, float im, uint32_t word, const Step& k, float dt, const float* __restrict__ lambda, const float* __restrict__ friction)
{
    if (Full)
    {
        Vec<float> s{ 1.0f, 1.0f, 1.0f };
        if (k.scaleV) s.x = s.y = s.z = lambda[bead::tcGroup(word)];
        if (k.friction) s.x -= friction[0], s.y -= friction[1], s.z -= friction[2];
        v = { times(s.x, v.x), times(s.y, v.y), times(s.z, v.z) };
    }
    v = fused(dt * im, f, v);
    if (word & kFrozenAny)
    {
        if (word & bead::kFrozenX) v.x = 0.0f;
        if (word & (bead::kFrozenX << 1)) v.y = 0.0f;
        if (word & (bead::kFrozenX << 2)) v.z = 0.0f;
    }
    x = fused(dt, v, x);
}
__device__ __forceinline__ void keepFrozen(Vec<float>& x, Vec<float>& v, Vec<float> old, uint32_t word)
{
    if (word & bead::kFrozenX) x.x = old.x, v.x = 0.0f;
    if (word & (bead::kFrozenX << 1)) x.y = old.y, v.y = 0.0f;
    if (word & (bead::kFrozenX << 2)) x.z = old.z, v.z = 0.0f;
}
__device__ __forceinline__ bool usable(Vec<float> x) { return fabsf(x.x) < 1.0e6f && fabsf(x.y) < 1.0e6f && fabsf(x.z) < 1.0e6f; } // false for NaN, too
__device__ __forceinline__ int        chargeAt(const State& st, uint32_t slot) { return st.handed ? st.chargeOfSlot[slot] : -1; }
__device__ __forceinline__ Vec<float> withHanded(const State& st, int charge, Vec<float> f) // multiples of 2^-11, so the sum has the bits of f if everything were there
{
    if (charge < 0) return f;
    const std::size_t s = std::size_t(st.handedStride);
    return { f.x + st.handed[charge], f.y + st.handed[charge + s], f.z + st.handed[charge + 2 * s] };
}
__device__ __forceinline__ Vec<float> forceOn(const State& st, uint32_t slot) // with what State::handed has for the bead
{
    const Vec<float> f = xyz(st.f[slot]);
    return withHanded(st, chargeAt(st, slot), f);
}
template<bool Tilted>
__device__ __forceinline__ bool store(const State& st, uint32_t slot, Vec<float> x, uint32_t word, Vec<float> v, float im, const Packer& packer) // false: there is no such place
{
    const float4 x4 = make_float4(x.x, x.y, x.z, __uint_as_float(word));
    st.x[slot] = x4, st.v[slot] = make_float4(v.x, v.y, v.z, im);
    const uint4 p = pack<Tilted>(x4, packer);
    st.p[slot] = p;
    const int c = placeCharge(st, slot, p); // the number of its charge or -1
    if (st.handed && c >= 0) st.handed[c] = 0.0f, st.handed[c + std::size_t(st.handedStride)] = 0.0f, st.handed[c + 2 * std::size_t(st.handedStride)] = 0.0f;
    if (st.clear) st.f[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); // nobody reads it any more: a block does so for its own beads only, and before it moves them
    return usable(x);
}

// ------------------------------------------------------------------------------------------------------ one constraint
// What a constraint does in LINCS, whoever brings it the numbers of the others: networks and blocks have to agree to the last bit.
struct Hold
{
    Vec<float> rc;                    // its direction
    float      len, sqrtmu, lagrange;
    bool       warned;

    __device__ __forceinline__ Hold(Vec<float> d, float length, float mu) : rc(inverseRoot(dot(d, d)) * d), len(length), sqrtmu(mu), lagrange(0.0f), warned(false) {}
    __device__ __forceinline__ float start(Vec<float> d, int iteration, float warn) // right-hand side; d: from its second bead to the first
    {
        if (iteration == 0) return times(sqrtmu, dot(rc, d) - len);
        // it has turned: what is left along its new direction
        const float len2 = len * len, rest = fused(2.0f, len2, -dot(d, d));
        warned = warned || rest < warn * len2;
        return times(sqrtmu, rest > 0.0f ? fused(-rest, inverseRoot(rest), len) : len);
    }
    __device__ __forceinline__ Vec<float> pull(float solution) // times the inverse mass of a bead: how far that one goes, the first one backwards
    {
        const float s = times(sqrtmu, solution);
        lagrange += s;
        return s * rc;
    }
    __device__ __forceinline__ Vec<float> kick(float invdt) const { return (lagrange * invdt) * rc; }
    template<bool Full>
    __device__ __forceinline__ void count(Vec<float> d, const State& st, const Step& k, float invdt, float (&vir)[6], float (&deviation)[2]) const
    {
        const float off = dot(d, d) * inverseRoot(dot(d, d)) / len - 1.0f;
        if (Full && k.couple.pressure) addVirial(vir, rc, (-len * lagrange * invdt * invdt) * rc); // 1/2 len lagrange rc rc / dt^2
        if (Full && k.energies) deviation[0] = fused(off, off, deviation[0]), deviation[1] += 1.0f;
        uint32_t flags = fabsf(off) < 0.5f ? 0u : uint32_t(kConstraint); // stock stops there, too
        if (warned) flags |= atomicAdd(&st.acc->constraintWarnings, 1) >= 999 ? uint32_t(kWarnConstraint) | uint32_t(kConstraint) : uint32_t(kWarnConstraint);
        if (flags) atomicOr(&st.acc->flags, flags);
    }
};
template<int Threads>
__device__ __forceinline__ void constraintSums(const State& st, const Step& k, const float (&vir)[6], const float (&deviation)[2])
{
    if (k.couple.pressure) blockSum<6, Threads>(vir, [&](int n, float s) { addExactly(&st.acc->sums.virialConstraints[n], double(s)); });
    if (k.energies) blockSum<2, Threads>(deviation, [&](int n, float s) { atomicAdd(&st.acc->constraintSum[n], rint(double(s) * 0x1p50) * 0x1p-50); }); // like addExactly(), but 1e-7 squared is a usual size here
}

// ---------------------------------------------------------------------------------------------------- networks, patch by patch
struct PatchShared
{
    Vec<float> x[2 * kNetworkBlock];
    Vec<float> rc[kNetworkBlock], pull[kNetworkBlock];
    float      rhs[2][kNetworkBlock];
    float      matrix[kNetworkBlock * kCouplingPlaces];
    uint16_t   other[kNetworkBlock * kCouplingPlaces]; // coupled constraint, highest bit: in a triangle
    uint16_t   list[2 * kNetworkBlock];                // constraints of the beads
};
template<bool Full>
__global__ void __launch_bounds__(kNetworkBlock, 1) networkKernel(const State st, const Step k, const UpdateDev U, const float* __restrict__ lambda, const float* __restrict__ friction)
{
    __shared__ PatchShared sm;
    const PatchHead h    = U.patches[blockIdx.x];
    const int       t    = int(threadIdx.x);
    const bool      mine = t < h.nCons;
    PatchBead       b[2] = { { -1, 0.0f, 0, 0 }, { -1, 0.0f, 0, 0 } };
    Vec<float>      x[2], v[2];
    KIRA_UNROLL
    for (int e = 0; e < 2; ++e)
    {
        const int place = t + e * kNetworkBlock;
        x[e] = v[e] = { 0.0f, 0.0f, 0.0f };
        if (place >= h.nBeads) continue;
        b[e]            = U.beads[h.firstBead + place];
        const int    s  = U.patchSlots[h.firstBead + place];
        const float4 x4 = st.x[s], v4 = st.v[s];
        x[e] = xyz(x4), v[e] = xyz(v4);
        sm.x[place] = x[e];
        leap<Full>(x[e], v[e], forceOn(st, uint32_t(s)), v4.w, __float_as_uint(x4.w), k, U.dt, lambda, friction);
    }
    PatchCons       c{};
    constexpr int   kNear = 4;       // of the couplings stay in registers, most constraints have no more
    float           near[kNear];     // their matrix elements
    uint32_t        at[kNear];       // the other constraint, bit 15: in a triangle. Without a coupling itself, with weight 0
    KIRA_UNROLL
    for (int e = 0; e < kNear; ++e) near[e] = 0.0f, at[e] = uint32_t(t);
    if (mine)
    {
        c = U.cons[h.firstCons + t];
        KIRA_UNROLL
        for (int e = 0; e < kNear; ++e)
            if (e < c.n)
            {
                const PatchCoupling q = U.couplings[h.firstCoupling + c.first + e];
                near[e] = q.mass, at[e] = uint32_t(q.c | q.triangle << 15);
            }
        for (int n = c.first + kNear; n < c.first + c.n; ++n)
        {
            const PatchCoupling q = U.couplings[h.firstCoupling + n];
            sm.matrix[n] = q.mass, sm.other[n] = uint16_t(q.c | q.triangle << 15);
        }
        sm.list[2 * t] = U.lists[2 * (h.firstCons + t)], sm.list[2 * t + 1] = U.lists[2 * (h.firstCons + t) + 1];
    }
    const Around box     = aroundOf(st);
    const auto   between = [&]() { return box.nearest(sm.x[c.i] - sm.x[c.j]); };
    __syncthreads();
    Hold hold(mine ? between() : Vec<float>{ 1.0f, 0.0f, 0.0f }, c.len, c.sqrtmu);
    if (mine) sm.rc[t] = hold.rc;
    __syncthreads();
    if (mine)
    {
        KIRA_UNROLL
        for (int e = 0; e < kNear; ++e)
            if (e < c.n) near[e] *= dot(hold.rc, sm.rc[at[e] & 0x7fffu]);
        for (int n = c.first + kNear; n < c.first + c.n; ++n) sm.matrix[n] *= dot(hold.rc, sm.rc[sm.other[n] & 0x7fff]);
    }
    sm.x[t] = x[0], sm.x[t + kNetworkBlock] = x[1]; // from here on the new places, only there: that saves registers. A place without a bead has no constraints, and nobody reads it
    const int most = U.triangles ? 2 * U.order : U.order;
    for (int it = 0; it <= U.iter; ++it)
    {
        __syncthreads();
        float sol = 0.0f;
        if (mine) sm.rhs[0][t] = sol = hold.start(between(), it, U.warn);
        for (int r = 0; r < most; ++r) // powers of the coupling matrix, the second half only inside triangles
        {
            __syncthreads();
            if (!mine) continue;
            float o4[kNear], next = 0.0f;
            KIRA_UNROLL
            for (int e = 0; e < kNear; ++e) o4[e] = sm.rhs[r & 1][at[e] & 0x7fffu];
            KIRA_UNROLL
            for (int e = 0; e < kNear; ++e) next = r < U.order || (at[e] & 0x8000u) ? fmaf(near[e], o4[e], next) : next;
            for (int n = c.first + kNear; n < c.first + c.n; ++n)
            {
                const int o = sm.other[n];
                if (r < U.order || (o & 0x8000)) next = fmaf(sm.matrix[n], sm.rhs[r & 1][o & 0x7fff], next);
            }
            sm.rhs[(r + 1) & 1][t] = next;
            sol += next;
        }
        if (mine) sm.pull[t] = hold.pull(sol);
        __syncthreads();
        KIRA_UNROLL
        for (int e = 0; e < 2; ++e)
        {
            Vec<float> to = sm.x[t + e * kNetworkBlock];
            for (int n = b[e].first; n < b[e].first + b[e].n; ++n) to = fused(sm.list[n] & 1 ? b[e].im : -b[e].im, sm.pull[sm.list[n] >> 1], to);
            sm.x[t + e * kNetworkBlock] = to;
        }
    }
    __syncthreads();
    float vir[6] = {}, deviation[2] = {};
    if (mine)
    {
        if (c.owned) hold.count<Full>(between(), st, k, U.invdt, vir, deviation);
        sm.pull[t] = hold.kick(U.invdt);
    }
    __syncthreads();
    KIRA_UNROLL
    for (int e = 0; e < 2; ++e)
    {
        const int place = t + e * kNetworkBlock, out = place < h.nBeads ? U.beads[h.firstBead + place].out : -1; // read again, like word, mass and old place: that saves registers
        if (out < 0) continue;
        for (int n = b[e].first; n < b[e].first + b[e].n; ++n) v[e] = fused(sm.list[n] & 1 ? b[e].im : -b[e].im, sm.pull[sm.list[n] >> 1], v[e]);
        const int      s    = U.patchSlots[h.firstBead + place];
        const float4   old  = st.x[s];
        const uint32_t word = __float_as_uint(old.w);
        Vec<float>     to   = sm.x[place];
        if (word & kFrozenAny) keepFrozen(to, v[e], xyz(old), word);
        U.newX[out] = make_float4(to.x, to.y, to.z, old.w), U.newV[out] = make_float4(v[e].x, v[e].y, v[e].z, st.v[s].w);
    }
    if (Full) constraintSums<kNetworkBlock>(st, k, vir, deviation);
}

// --------------------------------------------------------------------------------------------------- blocks of the update
struct BlockShared
{
    union
    {
        Vec<float> x[kAllPlaces];
        uint32_t   p[3][kAllPlaces]; // the same as fractions of the box, for the bonded terms
    };
    union
    {
        int   force[3][kAllPlaces];  // in units of 2^-11 kJ/(mol nm)
        float kept[5][kUpdateBlock]; // when nobody needs them any more: velocity, inverse mass and bead word of the second bead of each thread, for the sums at the end
    };
    int     wide;                    // 1: some forces were too large for that and have gone to State::f
};
__device__ __forceinline__ const int* slotsOfBlock(const UpdateDev& U) { return U.slots + std::size_t(blockIdx.x) * kAllPlaces; } // -1: nobody
// On plain steps a thread keeps the row and the bead word of its site where the forces on its own three places were: once it has read them, nobody else needs those
__device__ __forceinline__ void keepSite(BlockShared& sm, int t, const BlockSite& r, float word)
{
    const uint32_t all[8] = { r.at[0] | uint32_t(r.at[1]) << 16, r.at[2] | uint32_t(r.at[3]) << 16, r.kind | uint32_t(r.level) << 8 | uint32_t(r.count) << 16 | uint32_t(r.curved) << 24, uint32_t(r.first),
                              __float_as_uint(r.p[0]), __float_as_uint(r.p[1]), __float_as_uint(r.p[2]), __float_as_uint(word) };
    KIRA_UNROLL
    for (int n = 0; n < 8; ++n) sm.force[n / 3][t + n % 3 * kUpdateBlock] = int(all[n]);
}
__device__ __forceinline__ float keptSite(const BlockShared& sm, int t, BlockSite& r) // returns the bead word
{
    uint32_t all[8];
    KIRA_UNROLL
    for (int n = 0; n < 8; ++n) all[n] = uint32_t(sm.force[n / 3][t + n % 3 * kUpdateBlock]);
    r.at[0] = uint16_t(all[0]), r.at[1] = uint16_t(all[0] >> 16), r.at[2] = uint16_t(all[1]), r.at[3] = uint16_t(all[1] >> 16);
    r.kind = uint8_t(all[2]), r.level = uint8_t(all[2] >> 8), r.count = uint8_t(all[2] >> 16), r.curved = uint8_t(all[2] >> 24);
    r.first = int32_t(all[3]), r.p[0] = __uint_as_float(all[4]), r.p[1] = __uint_as_float(all[5]), r.p[2] = __uint_as_float(all[6]);
    return __uint_as_float(all[7]);
}
struct PushInBlock
{
    BlockShared&     sm;
    const State&     st;
    const UpdateDev& U;
    __device__ __forceinline__ void operator()(int place, Vec<float> f) const // f is on the grid
    {
        if (fabsf(f.x) < U.most && fabsf(f.y) < U.most && fabsf(f.z) < U.most)
            atomicAdd(&sm.force[0][place], int(f.x * 2048.0f)), atomicAdd(&sm.force[1][place], int(f.y * 2048.0f)), atomicAdd(&sm.force[2][place], int(f.z * 2048.0f));
        else // no number, too
            addForce(st.f, slotsOfBlock(U)[place], f), sm.wide = 1;
    }
};
template<bool Tilted>
struct BeadsInBlock // of a term
{
    const BlockShared& sm;
    const State&       st;
    const float3       step;
    const TermRow&     row;
    const PushInBlock& give;
    __device__ __forceinline__ uint4 at(int m) const { return make_uint4(sm.p[0][row.a[m]], sm.p[1][row.a[m]], sm.p[2][row.a[m]], 0u); }
    __device__ __forceinline__ Vec<float> apart(uint4 a, uint4 b) const { return unpacked<Tilted>(a, b, step, st.tilt); }
    __device__ __forceinline__ void push(int m, Vec<float> f) const { give(row.a[m], f); }
};
__device__ __forceinline__ TermRow longRow(const UpdateDev& U, const ShortRow& r)
{
    const TermNumbers& n = U.numbers[r.last >> 16];
    const float4       a = *reinterpret_cast<const float4*>(n.p);
    const float2       b = *reinterpret_cast<const float2*>(n.p + 4);
    return { { uint16_t((r.first & 1023u) | (r.last >> 10 & 63u) << 10), uint16_t(r.first >> 10 & 1023u), uint16_t(r.first >> 20 & 1023u), uint16_t(r.last & 1023u) }, { a.x, a.y, a.z, a.w, b.x, b.y } };
}
struct SiteInBlock : BlockSite
{
    const BlockShared& sm;
    const uint16_t*    where;
    const float*       weights;
    __device__ __forceinline__ SiteInBlock(const BlockSite& row, const BlockShared& shared, const UpdateDev& U) : BlockSite(row), sm(shared), where(U.where + row.first), weights(U.weights + row.first) {}
    __device__ __forceinline__ int        place(int m) const { return count > 4 ? where[m - 1] : m == 1 ? at[0] : m == 2 ? at[1] : m == 3 ? at[2] : at[3]; }
    __device__ __forceinline__ Vec<float> x(int m) const { return sm.x[place(m)]; }
    __device__ __forceinline__ float      w(int m) const { return count > 4 ? weights[m - 1] : m == 2 ? p[0] : m == 3 ? p[1] : p[2]; }
};
template<class T>
__device__ __forceinline__ T ask(T v, int lane) { return __shfl_sync(0xffffffffU, v, lane); }
__device__ __forceinline__ Vec<float> ask(Vec<float> v, int lane) { return { ask(v.x, lane), ask(v.y, lane), ask(v.z, lane) }; }
// LINCS's expansion: rhs, the first `order` powers of the coupling matrix times it, and as many again with the couplings inside triangles only. C: room for the couplings of a constraint.
// A lane with fewer of them asks itself and multiplies by 0. That way no shuffle waits for the one before, which costs less than finding out how many there are.
template<int C>
__device__ __forceinline__ float expand(const LaneRow& L, const float (&matrix)[kLaneCouplings], float rhs, int order)
{
    int   from[C];
    bool  closed[C];
    float sol = rhs;
    KIRA_UNROLL
    for (int e = 0; e < C; ++e) from[e] = int(L.coupled >> 5 * e & 31u), closed[e] = L.bits >> (lane::kTriangle + e) & 1u;
    for (int r = 0; r < order; ++r)
    {
        float o[C], next = 0.0f;
        KIRA_UNROLL
        for (int e = 0; e < C; ++e) o[e] = ask(rhs, from[e]);
        KIRA_UNROLL
        for (int e = 0; e < C; ++e) next = fmaf(matrix[e], o[e], next);
        rhs = next, sol += next;
    }
    if (L.bits & lane::kTriangles)
        for (int r = 0; r < order; ++r)
        {
            float o[C], next = 0.0f;
            KIRA_UNROLL
            for (int e = 0; e < C; ++e) o[e] = ask(rhs, from[e]);
            KIRA_UNROLL
            for (int e = 0; e < C; ++e) next = closed[e] ? fmaf(matrix[e], o[e], next) : next;
            rhs = next, sol += next;
        }
    return sol;
}
// The same for a triangle by itself. Its matrix M is symmetric with zeros on the diagonal, so M^3 = p M + q, and all powers up to n together are c0 + c1 M + c2 M^2.
// The row of a side in that sum. next, last: its elements of M with the other two sides, far: the element between these two.
struct TriangleRow
{
    float own, next, last;
};
__device__ __forceinline__ TriangleRow triangleRow(float next, float last, float far, int n)
{
    const float near = fused(next, next, times(last, last)), p = fused(far, far, near), q = 2.0f * next * last * far;
    float       a0 = 1.0f, a1 = 0.0f, a2 = 0.0f, c0 = 1.0f, c1 = 0.0f, c2 = 0.0f; // one power, a0 + a1 M + a2 M^2, and the sum
    for (int r = 0; r < n; ++r)
    {
        const float up = a1;
        a1 = fused(p, a2, a0), a0 = times(q, a2), a2 = up;
        c0 += a0, c1 += a1, c2 += a2;
    }
    return { fused(c2, near, c0), fused(c1, next, times(c2 * last, far)), fused(c1, last, times(c2 * next, far)) };
}
// LINCS in a warp, all 32 lanes. old, x, v: of the bead at the lane's first place
template<bool Full>
__device__ __forceinline__ void holdWarp(const LaneRow& L, const State& st, const Step& k, const UpdateDev& U, const Around& box, Vec<float> old, Vec<float>& x, Vec<float>& v, float im, float (&vir)[6], float (&deviation)[2])
{
    const int    first = int(L.bits & 31u), second = int(L.bits >> lane::kSecond & 31u);
    const int    entries = int(L.bits >> lane::kEntries & 15u), couplings = int(L.bits >> lane::kMostCouplings & 7u), most = int(L.bits >> lane::kMostEntries & 15u);
    const auto   between = [&](Vec<float> q) { return box.nearest(ask(q, first) - ask(q, second)); };
    Hold  hold(between(old), L.len, L.sqrtmu);
    float matrix[kLaneCouplings];
    KIRA_UNROLL
    for (int e = 0; e < kLaneCouplings; e += 2) // two at a time, both shuffles in front
    {
        matrix[e] = matrix[e + 1] = 0.0f;
        if (e >= couplings) continue;
        const Vec<float> a = ask(hold.rc, int(L.coupled >> 5 * e & 31u)), b = ask(hold.rc, int(L.coupled >> 5 * (e + 1) & 31u));
        matrix[e] = times(L.mass[e], dot(hold.rc, a)), matrix[e + 1] = times(L.mass[e + 1], dot(hold.rc, b));
    }
    TriangleRow row{ 1.0f, 0.0f, 0.0f };
    if (L.bits & lane::kRigids) row = triangleRow(matrix[0], matrix[1], ask(matrix[0], int(L.coupled & 31u)), 2 * U.order);
    // the bead moves along the constraints that it belongs to
    const auto move = [&](Vec<float> to, Vec<float> pull) {
        KIRA_UNROLL
        for (int e = 0; e < kLaneEntries; e += 2)
        {
            if (e >= most) break;
            const uint32_t   one = L.list[e / 5] >> 6 * (e % 5), two = L.list[(e + 1) / 5] >> 6 * ((e + 1) % 5);
            const Vec<float> a = ask(pull, int(one & 31u)), b = ask(pull, int(two & 31u));
            if (e < entries) to = fused(one & 32u ? im : -im, a, to);
            if (e + 1 < entries) to = fused(two & 32u ? im : -im, b, to);
        }
        return to;
    };
    for (int it = 0; it <= U.iter; ++it)
    {
        const float rhs = hold.start(between(x), it, U.warn);
        float       sol = rhs;
        if (L.bits & lane::kSweeps) sol = couplings > 4 ? expand<kLaneCouplings>(L, matrix, rhs, U.order) : couplings > 2 ? expand<4>(L, matrix, rhs, U.order) : expand<2>(L, matrix, rhs, U.order);
        if (L.bits & lane::kRigids)
        {
            const float a = ask(rhs, int(L.coupled & 31u)), b = ask(rhs, int(L.coupled >> 5 & 31u));
            if (L.bits & lane::kRigid) sol = fused(row.own, rhs, fused(row.next, a, times(row.last, b)));
        }
        x = move(x, hold.pull(sol));
    }
    const Vec<float> d = between(x);
    if (L.sqrtmu > 0.0f) hold.count<Full>(d, st, k, U.invdt, vir, deviation);
    v = move(v, hold.kick(U.invdt));
}
// A bead's force and its share of the force on its group, as centreForcesKernel adds it
__device__ __forceinline__ Vec<float> pushed(const GroupShare& a, const GroupForces& G, Vec<float> f)
{
    if (a.group < 0 || !(G.some >> a.group & 1U)) return f;
    const Two none{ 0.0f, 0.0f };
    return { f.x + (none + a.weight * G.force[a.group][0]).hi, f.y + (none + a.weight * G.force[a.group][1]).hi, f.z + (none + a.weight * G.force[a.group][2]).hi };
}

// Everything that a step does for the molecules of a block; all its threads. A thread has a bead at its first place, which may have constraints, one without constraints at the
// second and a site at the third. m: what the sums need of the first two. Returns false if a new place can't be right.
// Full: with everything that some steps want on top. The order saves registers: bonded terms before anything else is loaded, and what the sites need is read again after the constraints.
// Pulled: it adds the forces of pulling, too, which the launch of the terms has left for each group. Pushed: and those on groups of beads that the host has sent along
template<bool Full, bool Tilted, bool Ties, bool Pulled, bool Pushed>
__device__ __forceinline__ bool moveBlock(const State& st, const Step& k, const UpdateDev& U, const GroupForces& G, const float* __restrict__ lambda, const float* __restrict__ friction, Moved<kMostMoved>& m)
{
    __shared__ BlockShared sm;
    const int         t = int(threadIdx.x);
    const PushInBlock push{ sm, st, U };
    float             vir[6] = {}; // of the forces here
    constexpr uint32_t kNobody = ~0u;
    uint32_t           slot[3];
    const auto         find = [&]() {
        KIRA_UNROLL
        for (int e = 0; e < 3; ++e) slot[e] = uint32_t(slotsOfBlock(U)[t + e * kUpdateBlock]);
    };

    // ---- forces of bonded terms
    find(); // before anything that waits for the head
    KIRA_UNROLL
    for (int e = 0; e < 3; ++e) sm.force[0][t + e * kUpdateBlock] = sm.force[1][t + e * kUpdateBlock] = sm.force[2][t + e * kUpdateBlock] = 0;
    if (t == 0) sm.wide = 0;
    if constexpr (Ties)
    {
        const bool brief = U.numbers != nullptr;
        ShortRow   now{}, next{}; // next: of the round after this one, so that nobody waits for it then
        if (brief) now = U.shortTerms[std::size_t(blockIdx.x) * kUpdateBlock + t];
        const int first = U.blocks[blockIdx.x].firstBundle, count = U.blocks[blockIdx.x].nBundles;
        // The slots, the first row and the head shall be on their way together. ptxas would move the first two into the branch, where they'd wait for the head, so the branch asks for them, too
        constexpr uint32_t kNever = ~1u; // no slot and no row is that
        if ((count > 0) | (slot[0] == kNever) | (slot[1] == kNever) | (slot[2] == kNever) | (now.last == kNever))
        {
            const int end = 32 * (first + count);
            int       n   = 32 * (first + (t >> 5)) + (t & 31);
            if (brief && n + kUpdateBlock < end) next = U.shortTerms[n + kUpdateBlock];
            uint4 p[3];
            KIRA_UNROLL
            for (int e = 0; e < 3; ++e)
                if (slot[e] != kNobody) p[e] = st.p[slot[e]];
            TermRow q = kEmptyRow;
            if (n < end) q = brief ? longRow(U, now) : U.terms[n];
            KIRA_UNROLL
            for (int e = 0; e < 3; ++e)
                if (slot[e] != kNobody) sm.p[0][t + e * kUpdateBlock] = p[e].x, sm.p[1][t + e * kUpdateBlock] = p[e].y, sm.p[2][t + e * kUpdateBlock] = p[e].z;
            const float3 len = edges(st.box), step = make_float3(len.x * 0x1p-32f, len.y * 0x1p-32f, len.z * 0x1p-32f);
            TermSums     sums = {};
            __syncthreads();
            while (n < end)
            {
                const int kind = q.a[0] >> 10;
                q.a[0] &= 1023;
                if (kind != kNoTerm) tie<Full, false>(Kind(kind), beadsOf(Kind(kind)), q.p, BeadsInBlock<Tilted>{ sm, st, step, q, push }, sums, Full && k.couple.pressure);
                n += kUpdateBlock;
                if (n >= end) break;
                now = next;
                if (brief && n + kUpdateBlock < end) next = U.shortTerms[n + kUpdateBlock];
                q = brief ? longRow(U, now) : U.terms[n];
            }
            if (Full)
            {
                KIRA_UNROLL
                for (int e = 0; e < 6; ++e) vir[e] = sums.vir[e];
            }
            if (sums.flags) atomicOr(&st.acc->flags, uint32_t(kGeometry));
        }
    }
    if (Ties) __syncthreads(); // in blocks without terms, too: the head must not be merged with the one above

    // ---- the beads, and the forces of the sites on their parents
    const BlockHead h     = U.blocks[blockIdx.x];
    const bool      tied   = Ties && h.firstTether >= 0;
    const bool      spread = h.levels > 0 && forcesRide(k), held = h.firstLane >= 0, given = spread || tied || (Ties && h.nBundles > 0); // given: there are forces in sm.force
    const bool      booked = Full && k.couple.pressure && (tied || (Ties && h.nBundles > 0) || (spread && h.curved));
    if (Ties) find(); // again, instead of keeping them in registers
    float4     x4[3], v4[2];
    Vec<float> f[3], onGroup[2];
    int        charge[2] = { -1, -1 }; // all numbers first, so that a thread waits only once before it can ask for the forces
    BeadPull   share[2];
    Tether     tether[2];
    if constexpr (Pulled)
    {
        KIRA_UNROLL
        for (int e = 0; e < 2; ++e) share[e] = U.pulls[std::size_t(blockIdx.x) * kPlaces + t + e * kUpdateBlock];
    }
    GroupShare part[2];
    if constexpr (Pushed)
    {
        KIRA_UNROLL
        for (int e = 0; e < 2; ++e) part[e] = G.shares[std::size_t(blockIdx.x) * kPlaces + t + e * kUpdateBlock];
    }
    KIRA_UNROLL
    for (int e = 0; e < 3; ++e)
    {
        x4[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f), f[e] = { 0.0f, 0.0f, 0.0f };
        if (e < 2) v4[e] = x4[e], tether[e] = Tether{};
        if (slot[e] == kNobody || (e == 2 && !spread)) continue;
        x4[e] = st.x[slot[e]], f[e] = xyz(st.f[slot[e]]);
        if (e < 2) v4[e] = st.v[slot[e]], charge[e] = chargeAt(st, slot[e]);
        if (e < 2 && tied) tether[e] = U.tethers[h.firstTether + t + e * kUpdateBlock];
    }
    if constexpr (Pulled)
    {
        KIRA_UNROLL
        for (int e = 0; e < 2; ++e) onGroup[e] = share[e].group >= 0 ? xyz(U.onGroup[share[e].group]) : Vec<float>{ 0.0f, 0.0f, 0.0f };
    }
    LaneRow   L{};
    BlockSite row{};
    if (held && !Full) L = U.lanes[h.firstLane + t];
    if (spread && t < h.nRows) row = U.rows[h.firstRow + t];
    KIRA_UNROLL
    for (int e = 0; e < 2; ++e) f[e] = withHanded(st, charge[e], f[e]);
    if constexpr (Pulled) // the first force on top of what comes from memory, as in pullKernel
    {
        KIRA_UNROLL
        for (int e = 0; e < 2; ++e)
            if (share[e].group >= 0) f[e] = fused(share[e].weight, onGroup[e], f[e]);
    }
    if constexpr (Pushed) // the same: launch 7 comes before the forces that ride here
    {
        KIRA_UNROLL
        for (int e = 0; e < 2; ++e) f[e] = pushed(part[e], G, f[e]);
    }
    const Around box   = aroundOf(st);
    const auto   show  = [&](int e, Vec<float> x) { sm.x[t + e * kUpdateBlock] = x; };
    const auto   sumOf = [&](int e) { // from all sides
        const int  place = t + e * kUpdateBlock;
        Vec<float> own   = f[e];
        if (sm.wide)
        {
            own = forceOn(st, slot[e]);
            if constexpr (Pulled)
                if (const BeadPull a = e < 2 ? U.pulls[std::size_t(blockIdx.x) * kPlaces + place] : BeadPull{ 0.0f, -1 }; a.group >= 0) own = fused(a.weight, xyz(U.onGroup[a.group]), own);
            if constexpr (Pushed)
                if (e < 2) own = pushed(G.shares[std::size_t(blockIdx.x) * kPlaces + place], G, own);
        }
        return fused(0x1p-11f, Vec<float>{ float(sm.force[0][place]), float(sm.force[1][place]), float(sm.force[2][place]) }, own);
    };
    if (tied)
    {
        KIRA_UNROLL
        for (int e = 0; e < 2; ++e)
        {
            const Tether& q = tether[e];
            if (q.kind < 0) continue;
            const float(&own)[3] = q.own, (&one)[3] = U.common;
            const float  p[9] = { U.scaled ? one[0] : own[0], U.scaled ? one[1] : own[1], U.scaled ? one[2] : own[2], q.p[0], q.p[1], q.p[2], U.scaled ? own[0] : one[0], U.scaled ? own[1] : one[1], U.scaled ? own[2] : one[2] };
            Vec<float>   g;
            restrain(Kind(q.kind), p, xyz(x4[e]), box, Full, g, vir);
            push(t + e * kUpdateBlock, g);
        }
    }
    if (spread)
    {
        KIRA_UNROLL
        for (int e = 0; e < 3; ++e)
            if (slot[e] != kNobody) show(e, xyz(x4[e]));
        __syncthreads();
        for (int level = h.levels; level > 0; --level) // from the sites that are built last to those whose parents all have a mass
        {
            if (row.level == level)
            {
                const SiteInBlock s(row, sm, U);
                spreadForce<Full>(s, sumOf(2), xyz(x4[2]), box, [&](int m, Vec<float> g) { push(s.place(m), g); }, vir);
            }
            __syncthreads();
        }
    }
    if (held && Full) L = U.lanes[h.firstLane + t]; // later, because it would need registers all the way
    bool books = booked, gets = given;
    if constexpr (Full && Pulled) // asked again: the answers would need registers all the way
    {
        const BlockHead& b     = U.blocks[blockIdx.x];
        const bool       rides = b.levels > 0 && forcesRide(k), bound = Ties && (b.firstTether >= 0 || b.nBundles > 0);
        books = k.couple.pressure && (bound || (rides && b.curved)), gets = rides || bound;
    }
    if (books) blockSum<6, kUpdateBlock>(vir, [&](int n, float s) { addExactly(&st.acc->sums.virialForces[n], double(s)); });

    // ---- the step: first of the bead without constraints
    bool good = true;
    KIRA_UNROLL
    for (int e = 0; e < 2; ++e)
        if (slot[e] != kNobody && gets) f[e] = sumOf(e);
    const bool keeps = !Full && spread; // with sums their places are taken
    if (keeps && t < h.nRows) keepSite(sm, t, row, x4[2].w);
    if (slot[1] != kNobody)
    {
        const uint32_t word = __float_as_uint(x4[1].w);
        Vec<float>     x = xyz(x4[1]), v = xyz(v4[1]);
        leap<Full>(x, v, f[1], v4[1].w, word, k, U.dt, lambda, friction);
        if (h.levels) show(1, x);
        good = store<Tilted>(st, slot[1], x, word, v, v4[1].w, makePacker(st.box, st.tilt));
        if (Full) sm.kept[0][t] = v.x, sm.kept[1][t] = v.y, sm.kept[2][t] = v.z, sm.kept[3][t] = v4[1].w, sm.kept[4][t] = x4[1].w;
    }
    const uint32_t word = __float_as_uint(x4[0].w);
    const float    im   = v4[0].w;
    Vec<float>     x = xyz(x4[0]), v = xyz(v4[0]);
    leap<Full>(x, v, f[0], im, word, k, U.dt, lambda, friction);
    float held6[6] = {}, deviation[2] = {}; // virial of the constraints
    if (L.bits & lane::kConstraints) // the same in the whole warp
    {
        if (word & kFrozenAny) show(0, xyz(x4[0]));
        holdWarp<Full>(L, st, k, U, box, xyz(x4[0]), x, v, (word & kFrozenAny) == kFrozenAny ? 0.0f : im, held6, deviation);
        if (word & kFrozenAny) keepFrozen(x, v, sm.x[t], word);
    }
    if (Full && held) constraintSums<kUpdateBlock>(st, k, held6, deviation);

    // ---- new places of the sites
    const Packer packer = makePacker(st.box, st.tilt);
    if (h.levels > 0)
    {
        if (slot[0] != kNobody) show(0, x);
        __syncthreads();
        row       = BlockSite{};
        float4 at = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const bool mine = t < (Full && Pulled ? U.blocks[blockIdx.x].nRows : h.nRows); // a site; asked again for the same reason
        if (mine && keeps)
        {
            const Vec<float> old = sm.x[t + 2 * kUpdateBlock];
            at = make_float4(old.x, old.y, old.z, keptSite(sm, t, row));
        }
        else if (mine) row = U.rows[h.firstRow + t], at = st.x[slot[2]];
        for (int level = 1;; ++level)
        {
            if (row.level == level)
            {
                bool             ok    = true;
                const Vec<float> place = newPlace(SiteInBlock(row, sm, U), xyz(at), box, ok);
                if (!ok) atomicOr(&st.acc->flags, uint32_t(kGeometry));
                at = make_float4(place.x, place.y, place.z, at.w);
                if (h.levels > 1) show(2, place);
            }
            if (level == h.levels) break;
            __syncthreads();
        }
        if (mine)
        {
            const uint4 there = pack<Tilted>(at, packer);
            st.x[slot[2]] = at, st.p[slot[2]] = there, good = usable(xyz(at)) && good;
            placeCharge(st, slot[2], there);
        }
        if (mine && st.clear) st.f[slot[2]] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); // sites that don't ride: spreadSitesKernel has done it
    }
    if (slot[0] != kNobody) good = store<Tilted>(st, slot[0], x, word, v, im, packer) && good;
    if (Full)
    {
        if (slot[0] != kNobody) take(m, 0, v, im, word);
        if (slot[1] != kNobody) take(m, 1, { sm.kept[0][t], sm.kept[1][t], sm.kept[2][t] }, sm.kept[3][t], __float_as_uint(sm.kept[4][t]));
    }
    return good;
}

// Beads that nothing holds, and those of large networks, which networkKernel has moved already. All blocks of a launch get the registers that blocks of molecules need, so only two of them fit on a
// multiprocessor at a time. With one bead for each thread they would do little but wait for memory and keep others out: all beads of a thread are on their way together
template<bool Full, bool Tilted, int Each, int N>
__device__ __forceinline__ bool plainBlock(const State& st, const Step& k, const UpdateDev& U, int block, const float* __restrict__ lambda, const float* __restrict__ friction, Moved<N>& m)
{
    const bool network = block >= U.nPlain;
    const int  first   = (network ? block - U.nPlain : block) * (kUpdateBlock * Each) + int(threadIdx.x);
    int        slot[Each]; // -1: none, or another block moves it
    float4     x4[Each], v4[Each];
    Vec<float> f[Each];
    KIRA_UNROLL
    for (int e = 0; e < Each; ++e)
    {
        const int i = first + e * kUpdateBlock;
        slot[e] = -1, x4[e] = v4[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f), f[e] = { 0.0f, 0.0f, 0.0f };
        if (network && i < U.nNetwork) slot[e] = U.network[i], x4[e] = U.newX[i], v4[e] = U.newV[i];
        if (!network && i < st.n) slot[e] = i, x4[e] = st.x[i];
    }
    if (!network)
    {
        KIRA_UNROLL
        for (int e = 0; e < Each; ++e)
        {
            if (slot[e] >= 0 && bead::owner(__float_as_uint(x4[e].w)) != kOwnerPlain) slot[e] = -1;
            if (slot[e] >= 0) v4[e] = st.v[slot[e]], f[e] = forceOn(st, uint32_t(slot[e]));
        }
    }
    const Packer packer = makePacker(st.box, st.tilt);
    bool         good   = true;
    KIRA_UNROLL
    for (int e = 0; e < Each; ++e)
    {
        if (slot[e] < 0) continue;
        const uint32_t word = __float_as_uint(x4[e].w);
        Vec<float>     x = xyz(x4[e]), v = xyz(v4[e]);
        if (!network) leap<Full>(x, v, f[e], v4[e].w, word, k, U.dt, lambda, friction);
        good = store<Tilted>(st, uint32_t(slot[e]), x, word, v, v4[e].w, packer) && good;
        if (Full) take(m, e, v, v4[e].w, word);
    }
    return good;
}

enum Blocks : int // that a launch has
{
    kNoBlocks,       // every bead moves by itself
    kWholeMolecules, // and blocks for constraints and sites
    kWithTerms,      // that do their bonded terms as well
    kWithPull,       // and add the forces of pulling
    kWithGroups      // or those on groups of beads
};
template<bool Full, bool Tilted, int With>
__device__ __forceinline__ void updateBlock(const State& st, const Step& k, const UpdateDev& U, const GroupForces& G, const float* __restrict__ lambda, const float* __restrict__ friction)
{
    constexpr int kEach = With == kNoBlocks ? 1 : kBeadsEach, kMoved = With == kNoBlocks ? 1 : kMostMoved;
    const int     block = int(blockIdx.x);
    Moved<kMoved> m;
    bool          good = true;
    KIRA_UNROLL
    for (int a = 0; a < kMoved; ++a) m.tc[a] = -1;
    if (With != kNoBlocks && block < U.nBlocks)
    {
        if constexpr (With != kNoBlocks) good = moveBlock<Full, Tilted, (With >= kWithTerms), With == kWithPull, With == kWithGroups>(st, k, U, G, lambda, friction, m);
    }
    else
    {
        good = plainBlock<Full, Tilted, kEach>(st, k, U, block - U.nBlocks, lambda, friction, m);
    }
    if (!good) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
    if constexpr (Full)
    {
        __syncthreads(); // blockSum below may have been used above
        for (int g = 0; k.couple.kinetic && g < U.nTc; ++g)
        {
            float sum[6] = {};
            KIRA_UNROLL
            for (int a = 0; a < kMoved; ++a)
                if (m.tc[a] == g) addVirial(sum, m.v[a], (-m.mass[a]) * m.v[a]); // 1/2 m v v
            blockSum<6, kUpdateBlock>(sum, [&](int n, float s) { addExactly(&st.acc->sums.kinetic[g][n], double(s)); });
            __syncthreads();
        }
        for (int g = 0; k.couple.stopCom && g < U.nCom; ++g)
        {
            float sum[4] = {};
            KIRA_UNROLL
            for (int a = 0; a < kMoved; ++a)
                if (m.tc[a] >= 0 && m.com[a] == g) sum[0] = fmaf(m.mass[a], m.v[a].x, sum[0]), sum[1] = fmaf(m.mass[a], m.v[a].y, sum[1]), sum[2] = fmaf(m.mass[a], m.v[a].z, sum[2]), sum[3] += m.mass[a];
            blockSum<4, kUpdateBlock>(sum, [&](int n, float s) { addExactly(&st.acc->sums.com[g][n], double(s)); });
            __syncthreads();
        }
    }
}
template<bool Full, bool Tilted, int With>
__global__ void __launch_bounds__(kUpdateBlock) updateKernel(const State st, const Step k, const UpdateDev U, const float* __restrict__ lambda, const float* __restrict__ friction)
{
    updateBlock<Full, Tilted, With>(st, k, U, GroupForces{}, lambda, friction);
}
template<bool Full>
__global__ void __launch_bounds__(kUpdateBlock) updateAndPushKernel(const State st, const Step k, const UpdateDev U, const GroupForces G, const float* __restrict__ lambda, const float* __restrict__ friction)
{
    updateBlock<Full, false, kWithGroups>(st, k, U, G, lambda, friction);
}
#endif // __CUDACC__

} // namespace kira

// ---------------------------------------------------------------------------------------------------------- the part
class Update
{
public:
    Update(const System& s, const Card& card)
    {
        const kira::MotionPlan plan = kira::planMotion(s, card);
        if (!kira::marksFit(s, plan)) throw std::logic_error("the beads are marked for another card: markBeads() has to get the card of the loop");
        dev_.upload(arrays_, plan), sites_.upload(arrays_, plan.sites);
        const std::size_t beads = slots_.add(plan.beadInput), inPatches = slots_.add(plan.networks.beadInput), network = slots_.add(plan.networks.network), parents = slots_.add(plan.sites.beads);
        slots_.upload(arrays_);
        dev_.slots = slots_.at(beads), dev_.patchSlots = slots_.at(inPatches), dev_.network = slots_.at(network), sites_.slots = slots_.at(parents);
        demand(s.periods.dt > 0.0, "dt", "the time step has to be positive");
        dev_.dt = float(s.periods.dt), dev_.invdt = float(1.0 / s.periods.dt);
        dev_.order = s.lincs.order, dev_.iter = s.lincs.iterations;
        const double turned = std::cos(double(s.lincs.warnAngle) * 0.017453292519943295769);
        dev_.warn = float(turned * turned);
        dev_.nTc = s.coupling.nTc, dev_.nCom = s.coupling.nCom;
        const bool plain = std::any_of(s.word.begin(), s.word.end(), [](uint32_t w) { return bead::owner(w) == kira::kOwnerPlain; });
        const int perBlock = kira::kUpdateBlock * (dev_.nBlocks ? kira::kBeadsEach : 1); // as in updateKernel
        dev_.nPlain      = plain ? (s.size() + perBlock - 1) / perBlock : 0;
        blocks_          = dev_.nBlocks + dev_.nPlain + (dev_.nNetwork + perBlock - 1) / perBlock;
        siteBlocks_      = kira::blocksFor(std::size_t(sites_.groups), 128, 16 * std::max(1, card.sms));
        otherBlocks_     = kira::blocksFor(std::size_t(sites_.groups - sites_.riding), 128, 16 * std::max(1, card.sms));
        ties_            = plan.nRiding > 0;
        pulls_           = !plan.pulls.empty();
        // Sites that no block moves give their forces to their parents before the update, but after PLUMED's: with those in the update the sums would round in another order
        if (!s.box.tilted() && !pulls_ && !otherBlocks_)
            for (std::size_t k = 0; k < plan.blocks.size() * std::size_t(kira::kPlaces); ++k) places_.push_back(plan.beadInput[k / std::size_t(kira::kPlaces) * std::size_t(kira::kAllPlaces) + k % std::size_t(kira::kPlaces)]);
        if (pulls_) dev_.onGroup = kira::pullForces(*s.pull);
        path_ = "update=" + std::to_string(plan.held) + " constraints, " + std::to_string(dev_.nBlocks) + " blocks of molecules and " + std::to_string(dev_.nPatches) + " patches";
        if (sites_.groups) path_ += ", " + std::to_string(plan.rows.size()) + " sites ride";
        if (ties_) path_ += ", " + std::to_string(plan.nRiding) + " bonded terms ride" + (plan.shortTerms.empty() ? "" : " in short rows");
        if (pulls_) path_ += ", pull forces ride";
        if (plan.nTethers) path_ += ", " + std::to_string(plan.nTethers) + " of them restraints";
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("the constraints didn't get to the device");
        ++kira::updatesThatCarry; // last, because an Update that throws has no destructor
    }
    ~Update() { --kira::updatesThatCarry; }
    static constexpr bool kClears = true; // State::clear
    static constexpr bool kTakesHanded = true; // State::handed: adds them with forceOn() or withHanded(), and store() clears them
    static constexpr bool kPlacesCharges = true; // calls placeCharge() with every new position: State::pointOfCharge
    void remap(cudaStream_t q, const State& st) { slots_.remap(q, st); }
    // GroupForces, forces on groups of beads that step() adds: the bead (input order) at each place that may have a share, -1: none. Empty: this update can't add any. And: does it on this step?
    const std::vector<int>& places() const { return places_; }
    bool                    carries(const Step& k) const { return !places_.empty() && kira::termsRide(k); }
    // lambda: [T groups], friction: [3], both on the device; read if the step asks for them
    void step(cudaStream_t q, const State& st, const Step& k, const float* lambda, const float* friction, const GroupForces& groups = {})
    {
        const bool full = k.scaleV || k.friction || k.energies || k.couple.kinetic || k.couple.pressure || k.couple.stopCom;
        if (dev_.nPatches)
        {
            if (full) kira::networkKernel<true><<<dev_.nPatches, kira::kNetworkBlock, 0, q>>>(st, k, dev_, lambda, friction);
            else kira::networkKernel<false><<<dev_.nPatches, kira::kNetworkBlock, 0, q>>>(st, k, dev_, lambda, friction);
        }
        if (groups.shares)
        {
            if (!carries(k)) throw std::logic_error("this step of the update can't take forces on groups of beads");
            if (full) kira::updateAndPushKernel<true><<<blocks_, kira::kUpdateBlock, 0, q>>>(st, k, dev_, groups, lambda, friction);
            else kira::updateAndPushKernel<false><<<blocks_, kira::kUpdateBlock, 0, q>>>(st, k, dev_, groups, lambda, friction);
        }
        else if (st.tilted) launch<true>(q, st, k, full, lambda, friction);
        else launch<false>(q, st, k, full, lambda, friction);
        if (otherBlocks_) build<false>(q, st, sites_.riding, otherBlocks_);
    }
    bool hasNonlinearSites() const { return sites_.curved > 0; }
    void sites(cudaStream_t q, const State& st, const Step&) // after a change of the box: the other sites have moved along
    {
        if (sites_.curved) build<true>(q, st, 0, siteBlocks_);
    }
    std::size_t        bytes() const { return arrays_.bytes(); }
    std::string        path() const { return path_; }
    std::vector<Limit> limits() const { return {}; } // nothing here can overflow

private:
    template<bool Tilted>
    void launch(cudaStream_t q, const State& st, const Step& k, bool full, const float* lambda, const float* friction)
    {
        if (dev_.nBlocks == 0) launch<Tilted, kira::kNoBlocks>(q, st, k, full, lambda, friction);
        else if (pulls_ && kira::termsRide(k)) launch<Tilted, kira::kWithPull>(q, st, k, full, lambda, friction);
        else if (ties_ && kira::termsRide(k)) launch<Tilted, kira::kWithTerms>(q, st, k, full, lambda, friction);
        else launch<Tilted, kira::kWholeMolecules>(q, st, k, full, lambda, friction);
    }
    template<bool Tilted, int With>
    void launch(cudaStream_t q, const State& st, const Step& k, bool full, const float* lambda, const float* friction)
    {
        if (full) kira::updateKernel<true, Tilted, With><<<blocks_, kira::kUpdateBlock, 0, q>>>(st, k, dev_, lambda, friction);
        else kira::updateKernel<false, Tilted, With><<<blocks_, kira::kUpdateBlock, 0, q>>>(st, k, dev_, lambda, friction);
    }
    template<bool OnlyCurved>
    void build(cudaStream_t q, const State& st, int from, int blocks)
    {
        if (st.tilted) kira::buildSitesKernel<true, OnlyCurved><<<blocks, 128, 0, q>>>(st, sites_, from);
        else kira::buildSitesKernel<false, OnlyCurved><<<blocks, 128, 0, q>>>(st, sites_, from);
    }

    kira::Arrays    arrays_;
    kira::SlotTable slots_;
    kira::UpdateDev dev_{};
    kira::SiteDev   sites_{};
    int             blocks_ = 0, siteBlocks_ = 0, otherBlocks_ = 0; // of the update; for all groups of sites; for those that don't ride
    bool            ties_ = false;                                  // some bonded terms ride
    bool            pulls_ = false;                                 // pull forces ride
    std::vector<int> places_;
    std::string     path_;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_UPDATE_CUH
