// CG-V79: the update (KIRA). New velocities and places, LINCS for any network of constraints, sites, and the sums that the couplings need.
//
//   launch "networks"  only for networks of more than 32 coupled constraints. Each block solves a patch: beads that it owns and around them every constraint that can
//                      still change their result. It reads the state and writes the new places of its own beads into a buffer, so no block reads what another one writes.
//   launch "update"    blocks with whole molecules do everything for them | blocks over all slots move the beads that nothing ties | blocks that copy the buffer
//   launch "sites"     builds the virtual sites of families that are too large for a block
//
// What belongs into a block: kira_v79_motion.hpp. There, on ordinary steps, 32 lanes do 32 bonded terms of one kind, then each lane one virtual site, and forces are added
// in shared memory as whole numbers of the grid of onGrid(): the sum is the same in any order, and the same as in Terms, which does the bonded terms on steps with energies,
// and all of it on steps with output. Constraints that are coupled share a warp, so LINCS needs neither shared memory nor barriers: lanes ask each other for places, directions and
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
    const TermRow*   terms   = nullptr;
    const uint16_t*  where   = nullptr;
    const float*     weights = nullptr;
    const float4*    params  = nullptr; // [3 * types]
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

    void upload(Arrays& a, const MotionPlan& p, const System& s)
    {
        nBlocks = int(p.blocks.size()), nPatches = int(p.networks.patches.size()), nNetwork = int(p.networks.network.size());
        most = kBlockForce / float(p.pushes + 1);
        blocks = a.upload(p.blocks), lanes = a.upload(p.lanes), rows = a.upload(p.rows), terms = a.upload(p.terms), where = a.upload(p.where), weights = a.upload(p.weights);
        if (p.nRiding)
        {
            std::vector<float> all;
            for (const TermType& t : s.types) all.insert(all.end(), t.p.begin(), t.p.end());
            static_assert(kMaxParams == 12, "three float4 per type");
            params = reinterpret_cast<const float4*>(a.upload(all));
        }
        patches = a.upload(p.networks.patches), cons = a.upload(p.networks.cons), couplings = a.upload(p.networks.couplings), beads = a.upload(p.networks.beads), lists = a.upload(p.networks.lists);
        for (const PatchHead& h : p.networks.patches) triangles = triangles || h.triangles > 0;
        newX = a.make<float4>(p.networks.network.size()), newV = a.make<float4>(p.networks.network.size());
    }
};

#ifdef __CUDACC__
// ----------------------------------------------------------------------------------------------------------- one bead
constexpr uint32_t kFrozenAny = 7u * bead::kFrozenX;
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
    if (word & kFrozenAny)
    {
        if (word & bead::kFrozenX) v.x = 0.0f;
        if (word & (bead::kFrozenX << 1)) v.y = 0.0f;
        if (word & (bead::kFrozenX << 2)) v.z = 0.0f;
    }
    x = { fmaf(dt, v.x, x.x), fmaf(dt, v.y, x.y), fmaf(dt, v.z, x.z) };
}
__device__ __forceinline__ void keepFrozen(Vec<float>& x, Vec<float>& v, Vec<float> old, uint32_t word)
{
    if (word & bead::kFrozenX) x.x = old.x, v.x = 0.0f;
    if (word & (bead::kFrozenX << 1)) x.y = old.y, v.y = 0.0f;
    if (word & (bead::kFrozenX << 2)) x.z = old.z, v.z = 0.0f;
}
__device__ __forceinline__ bool usable(Vec<float> x) { return fabsf(x.x) < 1.0e6f && fabsf(x.y) < 1.0e6f && fabsf(x.z) < 1.0e6f; } // false for NaN, too
template<bool Tilted>
__device__ __forceinline__ bool store(const State& st, uint32_t slot, Vec<float> x, uint32_t word, Vec<float> v, float im, const Packer& packer) // false: there is no such place
{
    const float4 x4 = make_float4(x.x, x.y, x.z, __uint_as_float(word));
    st.x[slot] = x4, st.v[slot] = make_float4(v.x, v.y, v.z, im), st.p[slot] = pack<Tilted>(x4, packer);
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
        if (iteration == 0) return sqrtmu * (dot(rc, d) - len);
        // it has turned: what is left along its new direction
        const float len2 = len * len, rest = 2.0f * len2 - dot(d, d);
        warned = warned || rest < warn * len2;
        return sqrtmu * (rest > 0.0f ? len - rest * inverseRoot(rest) : len);
    }
    __device__ __forceinline__ Vec<float> pull(float solution) // times the inverse mass of a bead: how far that one goes, the first one backwards
    {
        const float s = sqrtmu * solution;
        lagrange += s;
        return s * rc;
    }
    __device__ __forceinline__ Vec<float> kick(float invdt) const { return (lagrange * invdt) * rc; }
    template<bool Full>
    __device__ __forceinline__ void count(Vec<float> d, const State& st, const Step& k, float invdt, float (&vir)[6], float (&deviation)[2]) const
    {
        const float off = dot(d, d) * inverseRoot(dot(d, d)) / len - 1.0f;
        if (Full && k.couple.pressure) addVirial(vir, rc, (-len * lagrange * invdt * invdt) * rc); // 1/2 len lagrange rc rc / dt^2
        if (Full && k.energies) deviation[0] += off * off, deviation[1] += 1.0f;
        uint32_t flags = fabsf(off) < 0.5f ? 0u : uint32_t(kConstraint); // stock stops there, too
        if (warned) flags |= atomicAdd(&st.acc->constraintWarnings, 1) >= 999 ? uint32_t(kWarnConstraint) | uint32_t(kConstraint) : uint32_t(kWarnConstraint);
        if (flags) atomicOr(&st.acc->flags, flags);
    }
};
__device__ __forceinline__ Vec<float> along(Vec<float> x, float m, Vec<float> d) { return { fmaf(m, d.x, x.x), fmaf(m, d.y, x.y), fmaf(m, d.z, x.z) }; }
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
__global__ void __launch_bounds__(kNetworkBlock) networkKernel(const State st, const Step k, const UpdateDev U, const float* __restrict__ lambda, const float* __restrict__ friction)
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
        leap<Full>(x[e], v[e], xyz(st.f[s]), v4.w, __float_as_uint(x4.w), k, U.dt, lambda, friction);
    }
    PatchCons c{};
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
    const float3 len = edges(st.box), inv = inverse(len);
    const auto   between = [&]() { return xyz(nearestImage(make_float3(sm.x[c.i].x - sm.x[c.j].x, sm.x[c.i].y - sm.x[c.j].y, sm.x[c.i].z - sm.x[c.j].z), len, inv, st.tilt)); };
    __syncthreads();
    Hold hold(mine ? between() : Vec<float>{ 1.0f, 0.0f, 0.0f }, c.len, c.sqrtmu);
    if (mine) sm.rc[t] = hold.rc;
    __syncthreads();
    if (mine)
        for (int n = c.first; n < c.first + c.n; ++n) sm.matrix[n] *= dot(hold.rc, sm.rc[sm.other[n] & 0x7fff]);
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
            float next = 0.0f;
            for (int n = c.first; n < c.first + c.n; ++n)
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
            for (int n = b[e].first; n < b[e].first + b[e].n; ++n) to = along(to, sm.list[n] & 1 ? b[e].im : -b[e].im, sm.pull[sm.list[n] >> 1]);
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
        for (int n = b[e].first; n < b[e].first + b[e].n; ++n) v[e] = along(v[e], sm.list[n] & 1 ? b[e].im : -b[e].im, sm.pull[sm.list[n] >> 1]);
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
    __device__ __forceinline__ Vec<float> apart(uint4 a, uint4 b) const { return xyz(unpackDifference<Tilted>(a, b, step, st.tilt)); }
    __device__ __forceinline__ void push(int m, Vec<float> f) const { give(row.a[m], f); }
};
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
// LINCS in a warp, all 32 lanes. old, x, v: of the bead at the lane's first place
template<bool Full>
__device__ __forceinline__ void holdWarp(const LaneRow& L, const State& st, const Step& k, const UpdateDev& U, Vec<float> old, Vec<float>& x, Vec<float>& v, float im, float (&vir)[6], float (&deviation)[2])
{
    const int    first = int(L.bits & 31u), second = int(L.bits >> lane::kSecond & 31u);
    const int    entries = int(L.bits >> lane::kEntries & 15u), couplings = int(L.bits >> lane::kMostCouplings & 7u), most = int(L.bits >> lane::kMostEntries & 15u);
    const float3 len = edges(st.box), inv = inverse(len);
    const auto   between = [&](Vec<float> q) {
        const Vec<float> d = ask(q, first) - ask(q, second);
        return xyz(nearestImage(make_float3(d.x, d.y, d.z), len, inv, st.tilt));
    };
    Hold  hold(between(old), L.len, L.sqrtmu);
    float matrix[kLaneCouplings];
    KIRA_UNROLL
    for (int e = 0; e < kLaneCouplings; ++e)
    {
        matrix[e] = 0.0f;
        if (e < couplings) matrix[e] = L.mass[e] * dot(hold.rc, ask(hold.rc, int(L.coupled >> 5 * e & 31u)));
    }
    // the bead moves along the constraints that it belongs to
    const auto move = [&](Vec<float> to, Vec<float> pull) {
        KIRA_UNROLL
        for (int e = 0; e < kLaneEntries; ++e)
        {
            if (e >= most) break;
            const uint32_t   code = (e < 5 ? L.list[0] : L.list[1]) >> 6 * (e % 5);
            const Vec<float> d    = ask(pull, int(code & 31u));
            if (e < entries) to = along(to, code & 32u ? im : -im, d);
        }
        return to;
    };
    const auto power = [&](float rhs, uint32_t which) { // the coupling matrix times rhs, with the couplings that `which` has a bit for
        float next = 0.0f;
        KIRA_UNROLL
        for (int e = 0; e < kLaneCouplings; ++e)
        {
            if (e >= couplings) break;
            const float o = ask(rhs, int(L.coupled >> 5 * e & 31u));
            if (which >> e & 1u) next = fmaf(matrix[e], o, next);
        }
        return next;
    };
    for (int it = 0; it <= U.iter; ++it)
    {
        float rhs = hold.start(between(x), it, U.warn), sol = rhs;
        if (couplings > 0)
        {
            for (int r = 0; r < U.order; ++r) rhs = power(rhs, 63u), sol += rhs;
            if (L.bits & lane::kTriangles)
                for (int r = 0; r < U.order; ++r) rhs = power(rhs, L.bits >> lane::kTriangle), sol += rhs;
        }
        x = move(x, hold.pull(sol));
    }
    const Vec<float> d = between(x);
    if (L.sqrtmu > 0.0f) hold.count<Full>(d, st, k, U.invdt, vir, deviation);
    v = move(v, hold.kick(U.invdt));
}
// Everything that a step does for the molecules of a block; all its threads. A thread has a bead at its first place, which may have constraints, one without constraints at the
// second and a site at the third. m: what the sums need of the first two. Returns false if a new place can't be right.
// The order saves registers: bonded terms before anything else is loaded, the second bead from start to end before the constraints of the first one.
template<bool Full, bool Tilted, bool Ties>
__device__ __forceinline__ bool moveBlock(const State& st, const Step& k, const UpdateDev& U, const float* __restrict__ lambda, const float* __restrict__ friction, Moved& m)
{
    __shared__ BlockShared sm;
    const int         t = int(threadIdx.x);
    const PushInBlock push{ sm, st, U };
    float             vir[6] = {}; // of the forces here

    // ---- forces of bonded terms. Head and slots are read once for this and again afterwards, because the terms need the registers
    KIRA_UNROLL
    for (int e = 0; e < 3; ++e) sm.force[0][t + e * kUpdateBlock] = sm.force[1][t + e * kUpdateBlock] = sm.force[2][t + e * kUpdateBlock] = 0;
    if (t == 0) sm.wide = 0;
    if constexpr (Ties)
        if (const int first = U.blocks[blockIdx.x].firstBundle, count = U.blocks[blockIdx.x].nBundles; count > 0)
        {
            KIRA_UNROLL
            for (int e = 0; e < 3; ++e)
                if (const int s = slotsOfBlock(U)[t + e * kUpdateBlock]; s >= 0)
                {
                    const uint4 p = st.p[s];
                    sm.p[0][t + e * kUpdateBlock] = p.x, sm.p[1][t + e * kUpdateBlock] = p.y, sm.p[2][t + e * kUpdateBlock] = p.z;
                }
            __syncthreads();
            const float3 len = edges(st.box), step = make_float3(len.x * 0x1p-32f, len.y * 0x1p-32f, len.z * 0x1p-32f);
            TermSums     sums = {};
            for (int n = 32 * (first + (t >> 5)) + (t & 31); n < 32 * (first + count); n += kUpdateBlock)
            {
                const TermRow q = U.terms[n];
                if (q.type < 0) continue;
                const Kind kind = Kind(q.type >> 24);
                tie<Full, false>(kind, beadsOf(kind), U.params + 3 * (q.type & 0xffffff), q.charge, BeadsInBlock<Tilted>{ sm, st, step, q, push }, sums);
            }
            if (Full)
            {
                KIRA_UNROLL
                for (int n = 0; n < 6; ++n) vir[n] = sums.vir[n];
            }
            if (sums.flags) atomicOr(&st.acc->flags, uint32_t(kGeometry));
        }
    if (Ties) __syncthreads(); // in blocks without terms, too: the head must not be merged with the one above

    // ---- the beads, and the forces of the sites on their parents
    const BlockHead h     = U.blocks[blockIdx.x];
    const bool      spread = h.levels > 0 && forcesRide(k), held = h.firstLane >= 0, given = spread || (Ties && h.nBundles > 0); // given: there are forces in sm.force
    const bool      booked = Full && k.couple.pressure && ((Ties && h.nBundles > 0) || (spread && h.curved));
    const uint32_t  slot[3] = { uint32_t(slotsOfBlock(U)[t]), uint32_t(slotsOfBlock(U)[t + kUpdateBlock]), uint32_t(slotsOfBlock(U)[t + 2 * kUpdateBlock]) };
    constexpr uint32_t kNobody = ~0u;
    float4          x4[3], v4[2];
    Vec<float>      f[3];
    KIRA_UNROLL
    for (int e = 0; e < 3; ++e)
    {
        x4[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f), f[e] = { 0.0f, 0.0f, 0.0f };
        if (e < 2) v4[e] = x4[e];
        if (slot[e] == kNobody || (e == 2 && !spread)) continue;
        x4[e] = st.x[slot[e]], f[e] = xyz(st.f[slot[e]]);
        if (e < 2) v4[e] = st.v[slot[e]];
    }
    LaneRow   L{};
    BlockSite row{};
    if (held) L = U.lanes[h.firstLane + t];
    if (spread && t < h.nRows) row = U.rows[h.firstRow + t];
    const Around box   = aroundOf(st);
    const auto   show  = [&](int e, Vec<float> x) { sm.x[t + e * kUpdateBlock] = x; };
    const auto   sumOf = [&](int e) { // from all sides
        const int        place = t + e * kUpdateBlock;
        const Vec<float> own   = sm.wide ? xyz(st.f[slot[e]]) : f[e];
        return own + Vec<float>{ float(sm.force[0][place]) * 0x1p-11f, float(sm.force[1][place]) * 0x1p-11f, float(sm.force[2][place]) * 0x1p-11f };
    };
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
    if (booked) blockSum<6, kUpdateBlock>(vir, [&](int n, float s) { addExactly(&st.acc->sums.virialForces[n], double(s)); });

    // ---- the step: first of the bead without constraints
    bool good = true;
    KIRA_UNROLL
    for (int e = 0; e < 2; ++e)
        if (slot[e] != kNobody && given) f[e] = sumOf(e);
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
        holdWarp<Full>(L, st, k, U, xyz(x4[0]), x, v, (word & kFrozenAny) == kFrozenAny ? 0.0f : im, held6, deviation);
        if (word & kFrozenAny) keepFrozen(x, v, sm.x[t], word);
    }
    if (Full && held) constraintSums<kUpdateBlock>(st, k, held6, deviation);

    // ---- new places of the sites. Their rows and old places are read again: the constraints needed the registers
    const Packer packer = makePacker(st.box, st.tilt);
    if (h.levels > 0)
    {
        if (slot[0] != kNobody) show(0, x);
        __syncthreads();
        float4 at = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        row       = BlockSite{};
        if (t < h.nRows) row = U.rows[h.firstRow + t], at = st.x[slot[2]];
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
        if (t < h.nRows) st.x[slot[2]] = at, st.p[slot[2]] = pack<Tilted>(at, packer), good = usable(xyz(at)) && good;
    }
    if (slot[0] != kNobody) good = store<Tilted>(st, slot[0], x, word, v, im, packer) && good;
    if (Full)
    {
        if (slot[0] != kNobody) take(m, 0, v, im, word);
        if (slot[1] != kNobody) take(m, 1, { sm.kept[0][t], sm.kept[1][t], sm.kept[2][t] }, sm.kept[3][t], __float_as_uint(sm.kept[4][t]));
    }
    return good;
}

enum Blocks : int // that a launch has
{
    kNoBlocks,       // every bead moves by itself
    kWholeMolecules, // and blocks for constraints and sites
    kWithTerms       // that do their bonded terms as well
};
template<bool Full, bool Tilted, int With>
__global__ void __launch_bounds__(kUpdateBlock) updateKernel(const State st, const Step k, const UpdateDev U, const float* __restrict__ lambda, const float* __restrict__ friction)
{
    const int block = int(blockIdx.x), t = int(threadIdx.x);
    Moved     m;
    bool      good = true;
    m.tc[0] = m.tc[1] = -1;
    if (With != kNoBlocks && block < U.nBlocks)
    {
        if constexpr (With != kNoBlocks) good = moveBlock<Full, Tilted, With == kWithTerms>(st, k, U, lambda, friction, m);
    }
    else
    {
        const int  rest = block - U.nBlocks, i = (rest < U.nPlain ? rest : rest - U.nPlain) * kUpdateBlock + t;
        int        slot = -1;
        float4     x4, v4;
        Vec<float> x, v;
        if (rest < U.nPlain)
        {
            if (i < st.n)
            {
                x4 = st.x[i];
                if (bead::owner(__float_as_uint(x4.w)) == kOwnerPlain)
                {
                    slot = i, v4 = st.v[i];
                    x = xyz(x4), v = xyz(v4);
                    leap<Full>(x, v, xyz(st.f[i]), v4.w, __float_as_uint(x4.w), k, U.dt, lambda, friction);
                }
            }
        }
        else if (i < U.nNetwork) slot = U.network[i], x4 = U.newX[i], v4 = U.newV[i], x = xyz(x4), v = xyz(v4);
        if (slot >= 0)
        {
            good = store<Tilted>(st, slot, x, __float_as_uint(x4.w), v, v4.w, makePacker(st.box, st.tilt));
            if (Full) take(m, 0, v, v4.w, __float_as_uint(x4.w));
        }
    }
    if (!good) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
    if constexpr (Full)
    {
        __syncthreads(); // blockSum below may have been used above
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
        const kira::MotionPlan plan = kira::planMotion(s);
        dev_.upload(arrays_, plan, s), sites_.upload(arrays_, plan.sites);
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
        dev_.nPlain      = plain ? (s.size() + kira::kUpdateBlock - 1) / kira::kUpdateBlock : 0;
        blocks_          = dev_.nBlocks + dev_.nPlain + (dev_.nNetwork + kira::kUpdateBlock - 1) / kira::kUpdateBlock;
        siteBlocks_      = kira::blocksFor(std::size_t(sites_.groups), 128, 16 * std::max(1, card.sms));
        otherBlocks_     = kira::blocksFor(std::size_t(sites_.groups - sites_.riding), 128, 16 * std::max(1, card.sms));
        ties_            = plan.nRiding > 0;
        path_ = "update=" + std::to_string(plan.held) + " constraints, " + std::to_string(dev_.nBlocks) + " blocks of molecules and " + std::to_string(dev_.nPatches) + " patches";
        if (sites_.groups) path_ += ", " + std::to_string(plan.rows.size()) + " sites ride";
        if (ties_) path_ += ", " + std::to_string(plan.nRiding) + " bonded terms ride";
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("the constraints didn't get to the device");
        ++kira::updatesThatCarry; // last, because an Update that throws has no destructor
    }
    ~Update() { --kira::updatesThatCarry; }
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
    std::string     path_;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_UPDATE_CUH
