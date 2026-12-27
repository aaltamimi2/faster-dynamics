// AA-v3: the end of a step (KIRA). Kick with fNb + weight * mesh force, drift, SETTLE, LINCS, and fNb back to zero.
//
//   launch "coupled constraints"  only if the system has constraints outside of stars (aa_v3_lincs_general.cuh)
//   launch "update"               blocks of 128 threads: stars and free atoms | atoms of the coupled constraints | waters
//
// A star is a centre with up to four partners, each held by one constraint. It gets one lane per constraint: small systems have less than one block per SM, and there
// a launch lasts as long as its longest thread. One thread for a whole star would run 2,000 instructions in a row, a water needs 500.
//
// The update is the only one that writes positions and velocities and the only one that clears fNb. What a step has to sum up is known on the
// host (AaStepV3), so a plain step has a kernel without any sums. Kinetic energies and momenta go to the groups of the atoms: the items are
// sorted by group, and a block loops over the few groups it really has.
#ifndef GMX5X_AA_V3_UPDATE_CUH
#define GMX5X_AA_V3_UPDATE_CUH

#include "aa_v3_block_sum.cuh"
#include "aa_v3_lincs_general.cuh"
#include "aa_v3_settle4.cuh"

#include <map>

namespace gmx5x
{
namespace aa
{
#ifdef __CUDACC__
extern __shared__ float4 aaShdMem[]; // the shared memory that a launch asks for, as in aa_v2_shd_list.cuh
#endif
namespace v3
{

constexpr int kUpdateBlock = 128;

// First and last group of the solute atoms in a block.
struct AaBlockGroups
{
    uint8_t tcFirst = 255, tcLast = 0, comFirst = 255, comLast = 0;
    void    take(int tc, int com) // host
    {
        tcFirst = uint8_t(std::min<int>(tcFirst, tc)), tcLast = uint8_t(std::max<int>(tcLast, tc));
        comFirst = uint8_t(std::min<int>(comFirst, com)), comLast = uint8_t(std::max<int>(comLast, com));
    }
};

// Work of one lane: a constraint of a star or a free atom. The constraints of a star lie side by side in one warp.
struct alignas(16) AaArmRow
{
    int32_t  centre, partner; // solute atoms; no partner (-1): free atom; no centre: nothing to do
    float    len;
    uint32_t info;            // constraints of the star | own place among them << 3 | bits "the centre is atom 2" << 5 | most constraints of a star in this warp << 9
                              // | place in AaUpdatePlan::mu << 12
};

struct AaUpdatePlan
{
    AaConstraintPlan           constraints;
    AaWaterMotion              water{};
    std::vector<AaArmRow>      arms;                            // whole warps
    std::vector<float>         mu;                              // 1 / sqrt(1 / m1 + 1 / m2) of the constraints in stars, every value once
    std::vector<AaBlockGroups> groups;                          // [starBlocks + coupledBlocks]
    int                        starBlocks = 0, coupledBlocks = 0, waterBlocks = 0;
    int                        nWaters = 0, nSolute = 0;
    int blocks() const { return starBlocks + coupledBlocks + waterBlocks; }
};

inline AaUpdatePlan aaPlanUpdate(const AaSystem& s)
{
    AaUpdatePlan p;
    p.nWaters = s.nWaters, p.nSolute = s.nSolute;
    if (!(s.run.dt > 0.0)) throw std::runtime_error("AA-v3 update: the time step has to be positive");
    if (s.nWaters) p.water = aaWaterMotion(s.water, float(s.run.dt));
    p.constraints       = aaPlanConstraints(s);
    const auto& c       = p.constraints;
    const auto  blocks  = [](size_t n) { return int((n + kUpdateBlock - 1) / kUpdateBlock); };
    std::map<float, uint32_t> known;
    const AaArmRow            idle{ -1, -1, 0.0f, 0 };
    for (size_t k = 0; k < c.stars.atoms.size(); ++k)
    {
        const int4   a = c.stars.atoms[k], b = c.stars.more[k];
        const float4 l = c.stars.len[k], m = c.stars.mu[k];
        const int    partner[] = { a.y, a.z, a.w, b.x }, n = b.y, lanes = std::max(1, n);
        const float  len[] = { l.x, l.y, l.z, l.w }, mu[] = { m.x, m.y, m.z, m.w };
        while (p.arms.size() % 32 + size_t(lanes) > 32) p.arms.push_back(idle);
        for (int j = 0; j < lanes; ++j)
        {
            const auto [it, isNew] = known.try_emplace(mu[j], uint32_t(p.mu.size()));
            if (isNew) p.mu.push_back(mu[j]);
            p.arms.push_back({ a.x, j < n ? partner[j] : -1, len[j], uint32_t(n | j << 3 | b.z << 5) | it->second << 12 });
        }
    }
    while (p.arms.size() % 32) p.arms.push_back(idle);
    for (size_t k = 0; k < p.arms.size(); k += 32)
    {
        uint32_t most = 0;
        for (size_t j = k; j < k + 32; ++j) most = std::max(most, p.arms[j].info & 7);
        for (size_t j = k; j < k + 32; ++j) p.arms[j].info |= most << 9;
    }
    if (p.mu.size() >= size_t(1) << 20) throw std::runtime_error("AA-v3 update: too many different masses in constraints");
    p.starBlocks        = blocks(p.arms.size());
    p.coupledBlocks     = blocks(c.coupledAtom.size());
    p.waterBlocks       = blocks(size_t(s.nWaters));
    p.groups.resize(size_t(p.starBlocks) + size_t(p.coupledBlocks));
    const auto take = [&](size_t block, int atom) {
        if (atom >= 0) p.groups[block].take(s.solTc[size_t(atom)], s.solCom[size_t(atom)]);
    };
    for (size_t k = 0; k < p.arms.size(); ++k) take(k / kUpdateBlock, p.arms[k].centre), take(k / kUpdateBlock, p.arms[k].partner);
    for (size_t k = 0; k < c.coupledAtom.size(); ++k) take(size_t(p.starBlocks) + k / kUpdateBlock, c.coupledAtom[k]);
    return p;
}

constexpr AaLaunchInfo kUpdateLaunches[] = {
    // writes only buffers of its own, which the update reads
    { "coupled constraints", kBufSolX | kBufSolV | kBufSolFNb | kBufPot | kBufBox | kBufCouple, kBufAcc, 0, kEveryStep },
    { "update", kBufSolX | kBufSolV | kBufWatX | kBufWatV | kBufSolFNb | kBufWatFNb | kBufPot | kBufBox | kBufCouple, kBufAcc | kBufCouple,
      kBufSolX | kBufSolV | kBufWatX | kBufWatV | kBufSolFNb | kBufWatFNb, kEveryStep },
};

inline size_t aaUpdateDeviceBytes(const AaUpdatePlan& p)
{
    return aaConstraintDeviceBytes(p.constraints) + p.arms.size() * sizeof(AaArmRow) + p.mu.size() * sizeof(float) + p.groups.size() * sizeof(AaBlockGroups)
           + size_t(p.nSolute) * sizeof(float) + 2 * sizeof(int) + sizeof(float4);
}

#ifdef __CUDACC__
struct AaUpdateDev
{
    int                  nArms = 0, nCoupled = 0, starBlocks = 0, coupledBlocks = 0, nPme = 1;
    int                  order = 4, iter = 1;     // LINCS
    float                warnFac = 0.75f, dt = 0.0f, invdt = 0.0f;
    AaWaterMotion        water{};
    AaTilt               tilt;                    // of the box
    const AaArmRow*      d_arms   = nullptr;
    const float*         d_mu     = nullptr;
    const AaBlockGroups* d_groups = nullptr;
    const float*         d_mass   = nullptr;      // [solute atoms]
    const int32_t*       d_coupledAtom = nullptr;
    const float4*        d_newX = nullptr;
    const float4*        d_newV = nullptr;
    int*                 d_done = nullptr;        // [2] AaUpdateLast: blocks that have finished | blocks of the update that know it
    float4*              d_nowhere = nullptr;     // [1] written, never read
};

// What a thread has moved, for the sums of a full step: up to three atoms, those with a group below 0 don't count.
struct AaMoved
{
    float3 v[3];
    float  mass[3];
    int    tc[3] = { -1, -1, -1 }, com[3] = { -1, -1, -1 };
    float  virial[6] = {};
};

AA_D void aaKeepWarnings(AaAccumulatorsV3* __restrict__ acc, int warnings, bool finite, bool off)
{
    if (warnings) atomicAdd(&acc->base.constraintWarnings, warnings);
    if (!finite) aaRaiseNonFinite(&acc->base);
    if (off) atomicOr(&acc->base.overflowFlags, int(kFlagConstraint));
}
// Where a thread keeps places and velocities, together with charge and inverse mass, while it works on others: in registers, or, in a kernel that has only 64 for a thread, in
// shared memory.
constexpr int kKept = 7; // float4 per thread in shared memory
struct AaInRegisters
{
    float4      a[11];
    AA_D void   put(int n, const float4& v) { a[n] = v; }
    AA_D float4 get(int n) const { return a[n]; }
};
struct AaInShared
{
    float4*     s; // [kKept][threads] of the thread
    int         threads;
    AA_D void   put(int n, const float4& v) { s[n * threads] = v; }
    AA_D float4 get(int n) const { return s[n * threads]; }
};
AA_D float4 aaWith(const float3& v, float w) { return make_float4(v.x, v.y, v.z, w); }
template<class Mesh>
AA_D float3 aaMeshOf(const Mesh& mesh, int atom, bool wanted) { return wanted ? mesh.solute(atom) : make_float3(0.0f, 0.0f, 0.0f); }
AA_D float3 aaKickOf(const float4& f, const float3& m, float w) { return make_float3(fmaf(w, m.x, f.x), fmaf(w, m.y, f.y), fmaf(w, m.z, f.z)); }

AA_D float4 aaRowInFloats(const AaArmRow& r) { return make_float4(__int_as_float(r.centre), __int_as_float(r.partner), r.len, __uint_as_float(r.info)); }

// One constraint of a star or a free atom. LINCS statement for statement as in aaStarLincs; what that adds up over the constraints of a star comes from the neighbouring
// lanes in the same order, so all lanes of a star find the same place for its centre, and lane 0 writes it. All 32 lanes of a warp have to come here.
// Written for little machine code, with loops that are not unrolled: on cards with a small L2 cache the pair forces of a step displace it, and a V100 then waits longer for
// the instructions than it takes to run them. And for few registers: the forces come first and are used up at once.
// load = false: `keep` has everything already that doesn't depend on the forces. real = false: everything goes to U.d_nowhere, see AaUpdateLast.
template<bool Full, class Mesh, class Keep>
AA_D void aaMoveArm(const int item, const AaStepV3& k, float weight, const AaUpdateDev& U, const AaSoluteArrays& S, const AaGroupsDev& G, const Mesh& mesh, const AaBoxState* __restrict__ d_box,
                    const gmx5x::CouplingState* __restrict__ cs, AaAccumulatorsV3* __restrict__ acc, AaMoved& moved, Keep& keep, const bool load = true, const bool real = true)
{
    // in `keep`: 0, 1 old places | 2, 3 old velocities and inverse masses | 4 direction of the constraint and sqrtmu | 5 matrix with the other constraints of the star | 6 the row |
    // new places and velocities instead of the old ones, only with Full in places of their own: 7, 8 | 9, 10
    constexpr int New = Full ? 7 : 0;
    if (load) keep.put(6, aaRowInFloats(aaLoadWhole(&U.d_arms[item])));
    const float3   box   = d_box->box, invBox = d_box->invBox; // see aaMoveOneWater
    const uint32_t info  = __float_as_uint(keep.get(6).w);
    const int      arms  = info & 7, own = info >> 3 & 3, flips = info >> 5 & 15, most = info >> 9 & 7, first = int(threadIdx.x & 31) - own;
    const bool     flip  = flips >> own & 1, twice = Full && k.energies && weight != 1.0f;
    const float3   zero  = make_float3(0.0f, 0.0f, 0.0f);
    const auto     atom  = [&](int a) { const float4 r = keep.get(6); return __float_as_int(a ? r.y : r.x); };
    const auto     from  = [&](float value, int place) { return __shfl_sync(0xffffffffU, value, first + place); }; // of constraint `place` of the star
    const auto     apart = [&](const float3& a, const float3& b) { return aaTiltImage(flip ? aaSub(b, a) : aaSub(a, b), box, invBox, U.tilt); };
    const bool     arm   = atom(1) >= 0;
    const float    mu    = load ? U.d_mu[info >> 12] : 0.0f;
    float3         f[2], m[2];
    float          lambda[2];
#    pragma unroll
    for (int a = 0; a < 2; ++a)
    {
        const int g = atom(a);
        f[a] = m[a] = zero, lambda[a] = 1.0f;
        if (load) keep.put(a, g >= 0 ? S.xq[g] : aaWith(zero, 0.0f)), keep.put(2 + a, g >= 0 ? S.vm[g] : aaWith(zero, 0.0f));
        if (g >= 0)
        {
            f[a] = aaXyz(S.fNb[g]), m[a] = aaMeshOf(mesh, g, weight != 0.0f || twice);
            if (Full)
            {
                const int tc = G.d_tc ? G.d_tc[g] : 0;
                if (k.scaleV) lambda[a] = cs->lambda[tc];
                if (a || own == 0) moved.tc[a] = tc, moved.com[a] = G.d_com ? G.d_com[g] : 0, moved.mass[a] = U.d_mass[g];
            }
        }
    }
    if (load)
    {
        float4 rc = aaWith(zero, 0.0f);
        float  A[c_starMaxArms - 1];
        if (arm)
        {
            const float3 dx   = apart(aaXyz(keep.get(0)), aaXyz(keep.get(1)));
            const float  rlen = aaStockRsqrt(dx.x * dx.x + dx.y * dx.y + dx.z * dx.z);
            rc                = make_float4(rlen * dx.x, rlen * dx.y, rlen * dx.z, aaStockRsqrt(keep.get(2).w + keep.get(3).w));
        }
        const float im = keep.get(2).w;
#    pragma unroll
        for (int j = 0; j < c_starMaxArms - 1; ++j)
        {
            const int    l     = j < own ? j : j + 1;
            const float3 other = make_float3(from(rc.x, l), from(rc.y, l), from(rc.z, l));
            const float  muOther = from(mu, l), sim = (flips >> own ^ flips >> l) & 1 ? im : -im; // stock: minus if the centre has the same place in both
            A[j] = l < arms ? sim * mu * muOther * (rc.x * other.x + rc.y * other.y + rc.z * other.z) : 0.0f;
        }
        keep.put(4, rc), keep.put(5, make_float4(A[0], A[1], A[2], 0.0f));
    }
    float3 y[2]; // what the constraints change: the places, in the last round the velocities
    bool   warned = false;
    for (int turn = twice ? 0 : 1; turn < 2; ++turn) // turn 0: only the virial, with the plain mesh force
    {
        const float w = turn ? weight : 1.0f;
        float       rhs = 0.0f, sol = 0.0f, lagrange = 0.0f;
#    pragma unroll
        for (int a = 0; a < 2; ++a)
        {
            const float4 old = keep.get(2 + a);
            float3       v   = aaXyz(old);
            y[a]             = aaXyz(keep.get(a));
            if (atom(a) >= 0) aaLeapFrogAtom(y[a], v, aaKickOf(make_float4(f[a].x, f[a].y, f[a].z, 0.0f), m[a], w), old.w, U.dt, lambda[a], Full && k.scaleV);
            if (real) keep.put(New + 2 + a, aaWith(v, old.w));
        }
        warned = false;
        const float4 along = keep.get(4), matrix = keep.get(5);
        const float3 rc    = aaXyz(along);
        const float  sqrtmu = along.w, A[3] = { matrix.x, matrix.y, matrix.z }, im[2] = { keep.get(2).w, keep.get(3).w }, len = keep.get(6).z;
#    pragma unroll 1
        for (int round = most ? -1 : U.iter; round <= U.iter; ++round) // -1: along the old directions; then U.iter times for the turning; at last the velocities
        {
            float3 t;
            if (round < U.iter)
            {
                if (arm)
                {
                    const float3 dx = apart(y[0], y[1]);
                    if (round < 0) rhs = sqrtmu * ((rc.x * dx.x + rc.y * dx.y + rc.z * dx.z) - len);
                    else
                    {
                        const float len2 = len * len, dlen2 = 2.0f * len2 - aaNorm2(dx);
                        warned           = warned || dlen2 < U.warnFac * len2;
                        rhs              = dlen2 > 0.0f ? sqrtmu * (len - dlen2 * aaStockRsqrt(dlen2)) : sqrtmu * len;
                    }
                    sol = rhs;
                }
#    pragma unroll 1
                for (int o = 0; o < U.order; ++o) // the matrix expansion
                {
                    float mvb = 0.0f;
#    pragma unroll
                    for (int j = 0; j < c_starMaxArms - 1; ++j)
                    {
                        const int   l     = j < own ? j : j + 1;
                        const float other = from(rhs, l);
                        if (l < arms) mvb = mvb + A[j] * other;
                    }
                    rhs = mvb;
                    sol = sol + mvb;
                }
                const float step = sqrtmu * sol;
                lagrange         = lagrange + step;
                t                = make_float3(rc.x * step, rc.y * step, rc.z * step);
            }
            else
            {
                t = make_float3((rc.x * U.invdt) * lagrange, (rc.y * U.invdt) * lagrange, (rc.z * U.invdt) * lagrange);
#    pragma unroll
                for (int a = 0; a < 2; ++a)
                {
                    const float3 v = aaXyz(keep.get(New + 2 + a));
                    if (real) keep.put(New + a, aaWith(y[a], keep.get(a).w));
                    y[a] = v;
                }
            }
            // the atoms along the constraints
#    pragma unroll 1
            for (int l = 0; l < most; ++l)
            {
                const float3 part = make_float3(from(t.x, l), from(t.y, l), from(t.z, l));
                if (l < arms) aaPatchPull(y[0], part, flips >> l & 1, im[0]);
            }
            if (arm) aaPatchPull(y[1], t, !flip, im[1]);
        }
        if (Full && k.energies && (turn == 0 || !twice))
        {
            const float mult = -len * lagrange * U.invdt * U.invdt; // 1/2 len lagrange rc_a rc_b / dt^2
            aaAddVirial(moved.virial, rc, make_float3(mult * rc.x, mult * rc.y, mult * rc.z));
        }
    }
    bool finite = true;
#    pragma unroll
    for (int a = 0; a < 2; ++a)
    {
        const int g = atom(a);
        if (g < 0 || (a == 0 && own != 0)) continue; // lane 0 of a star writes the centre
        // the forces are cleared here, after the lanes have exchanged numbers: before that another lane of the star might not have read them yet
        const float4 x = keep.get(New + a), v = aaWith(y[a], keep.get(2 + a).w);
        finite                            = finite && aaFinite3(aaXyz(x)) && aaFinite3(y[a]);
        *(real ? S.xq + g : U.d_nowhere)  = x;
        *(real ? S.vm + g : U.d_nowhere)  = v;
        *(real ? S.fNb + g : U.d_nowhere) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (Full) moved.v[a] = y[a];
    }
    if (real) aaKeepWarnings(acc, warned, finite, Full && arm && aaConstraintOff(aaXyz(keep.get(New)), aaXyz(keep.get(New + 1)), keep.get(6).z, box, invBox, U.tilt));
}

// An atom whose new place the launch in front has found.
template<bool Full>
AA_D void aaMoveCoupled(int item, const AaUpdateDev& U, const AaSoluteArrays& S, const AaGroupsDev& G, AaAccumulatorsV3* __restrict__ acc, AaMoved& moved)
{
    const int    g = U.d_coupledAtom[item];
    const float4 x = U.d_newX[item], v = U.d_newV[item];
    S.xq[g] = x, S.vm[g] = v;
    S.fNb[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (Full)
    {
        moved.v[0] = aaXyz(v), moved.mass[0] = U.d_mass[g];
        moved.tc[0] = G.d_tc ? G.d_tc[g] : 0, moved.com[0] = G.d_com ? G.d_com[g] : 0;
    }
    aaKeepWarnings(acc, 0, aaFinite3(aaXyz(x)) && aaFinite3(aaXyz(v)), false);
}

template<bool Full, class Mesh, class Keep>
AA_D void aaMoveOneWater(int w, const AaStepV3& k, float weight, const AaUpdateDev& U, const AaWaterArrays& W, const AaGroupsDev& G, const Mesh& mesh, const AaBoxState* __restrict__ d_box,
                         const gmx5x::CouplingState* __restrict__ cs, AaAccumulatorsV3* __restrict__ acc, AaMoved& moved, Keep& keep, const bool load = true, const bool real = true)
{
    const bool    twice = Full && k.energies && weight != 1.0f;
    const float4  zero  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4* const d_x[3] = { W.wO, W.wH1, W.wH2 }, *const d_v[3] = { W.vO, W.vH1, W.vH2 }, *const d_f[3] = { W.fNbO, W.fNbH1, W.fNbH2 };
#    pragma unroll
    for (int a = 0; a < 3; ++a)
        if (load) keep.put(a, d_x[a][w]), keep.put(3 + a, d_v[a][w]);
    const float4 f[3] = { W.fNbO[w], W.fNbH1[w], W.fNbH2[w] };
    float3       m[3] = { aaXyz(zero), aaXyz(zero), aaXyz(zero) };
    if (weight != 0.0f || twice) mesh.water(w, m);
    // After the other loads: the compiler keeps the box in registers that all threads share, and there a kernel waits for a load before it goes on.
    const float3 box = d_box->box, invBox = d_box->invBox;
    bool         warned = false;
    if constexpr (Full)
    {
        const float  lambda  = k.scaleV ? cs->lambda[G.waterTc] : 1.0f;
        const float3 kick[3] = { aaKickOf(f[0], m[0], weight), aaKickOf(f[1], m[1], weight), aaKickOf(f[2], m[2], weight) };
        float3       y[3] = { aaXyz(keep.get(0)), aaXyz(keep.get(1)), aaXyz(keep.get(2)) }, u[3] = { aaXyz(keep.get(3)), aaXyz(keep.get(4)), aaXyz(keep.get(5)) };
        float        unused[6];
        if (twice)
        {
            const float3 plain[3] = { aaKickOf(f[0], m[0], 1.0f), aaKickOf(f[1], m[1], 1.0f), aaKickOf(f[2], m[2], 1.0f) };
            float3       z[3] = { y[0], y[1], y[2] }, t[3] = { u[0], u[1], u[2] };
            aaMoveWater<true>(U.water, box, invBox, lambda, k.scaleV, z, t, plain, moved.virial);
        }
        if (k.energies && !twice) warned = aaMoveWater<true>(U.water, box, invBox, lambda, k.scaleV, y, u, kick, moved.virial);
        else warned = aaMoveWater<false>(U.water, box, invBox, lambda, k.scaleV, y, u, kick, unused);
#    pragma unroll
        for (int a = 0; a < 3; ++a)
        {
            keep.put(a, aaWith(y[a], keep.get(a).w)), keep.put(3 + a, aaWith(u[a], 0.0f));
            moved.v[a] = u[a], moved.mass[a] = a ? U.water.settle.mH : U.water.settle.mO, moved.tc[a] = G.waterTc, moved.com[a] = G.waterCom;
        }
    }
    else // the same bits with fewer numbers alive at a time
    {
        const float3 o = aaXyz(keep.get(0)), old[2] = { aaPbcDxRect(aaXyz(keep.get(1)), o, box, invBox), aaPbcDxRect(aaXyz(keep.get(2)), o, box, invBox) };
        float3       y[3], shift[3];
#    pragma unroll
        for (int a = 0; a < 3; ++a)
        {
            const float4 x = keep.get(a);
            float3       u = aaXyz(keep.get(3 + a));
            y[a]           = aaXyz(x);
            aaLeapFrogAtom(y[a], u, aaKickOf(f[a], m[a], weight), a ? U.water.invMH : U.water.invMO, U.water.dt, 1.0f, false);
            if (real) keep.put(a, aaWith(y[a], x.w)), keep.put(3 + a, aaWith(u, 0.0f));
        }
        const float3 now[2] = { aaPbcDxRect(y[1], y[0], box, invBox), aaPbcDxRect(y[2], y[0], box, invBox) };
        warned = !aaSettleShifts(U.water, old, now, shift);
#    pragma unroll
        for (int a = 0; a < 3; ++a)
        {
            const float4 z = keep.get(a), u = keep.get(3 + a);
            if (!real) continue;
            keep.put(a, aaWith(aaAdd(aaXyz(z), shift[a]), z.w));
            keep.put(3 + a, make_float4(fmaf(shift[a].x, U.water.invdt, u.x), fmaf(shift[a].y, U.water.invdt, u.y), fmaf(shift[a].z, U.water.invdt, u.z), 0.0f));
        }
    }
    bool finite = true;
#    pragma unroll
    for (int a = 0; a < 3; ++a)
    {
        const float4 x = keep.get(a), v = keep.get(3 + a);
        finite                             = finite && aaFinite3(aaXyz(x)) && aaFinite3(aaXyz(v));
        *(real ? d_x[a] + w : U.d_nowhere) = x;
        *(real ? d_v[a] + w : U.d_nowhere) = v;
        *(real ? d_f[a] + w : U.d_nowhere) = zero;
    }
    bool off = false;
    if (Full)
    {
        const float3 y[3] = { aaXyz(keep.get(0)), aaXyz(keep.get(1)), aaXyz(keep.get(2)) };
        off               = aaWaterOff(U.water, y);
    }
    if (real) aaKeepWarnings(acc, warned || !finite, finite, off);
}

// One thread per step
AA_D void aaEndPlainStep(const AaStepV3& k, float weight, const AaUpdateDev& U, gmx5x::CouplingState* cs, AaAccumulatorsV3* acc)
{
    const int64_t step = cs->currentStep;
    // a captured graph played at the wrong step would give the mesh force a wrong weight
    if (U.nPme > 1 && weight != (step % U.nPme ? 0.0f : float(U.nPme))) atomicOr(&acc->base.overflowFlags, int(kFlagPmePhase));
    if (!k.tail()) cs->currentStep = step + 1;
}

template<bool Full, class Mesh>
__global__ void __launch_bounds__(kUpdateBlock) aaUpdateV3Kernel(const AaStepV3 k, const AaUpdateDev U, const AaWaterArrays W, const AaSoluteArrays S, const AaGroupsDev G, const Mesh mesh,
                                                                 const AaBoxState* __restrict__ d_box, gmx5x::CouplingState* __restrict__ cs, AaAccumulatorsV3* __restrict__ acc)
{
    const float  weight = k.mesh ? k.meshWeight : 0.0f;
    const int    block = blockIdx.x, coupled = block - U.starBlocks, water = coupled - U.coupledBlocks;
    AaMoved      moved;
    AaInRegisters keep;
    if (coupled < 0)
    {
        const int item = block * kUpdateBlock + threadIdx.x;
        if (item < U.nArms) // whole warps
        {
            aaMoveArm<Full>(item, k, weight, U, S, G, mesh, d_box, cs, acc, moved, keep);
        }
    }
    else if (water < 0)
    {
        const int item = coupled * kUpdateBlock + threadIdx.x;
        if (item < U.nCoupled) aaMoveCoupled<Full>(item, U, S, G, acc, moved);
    }
    else
    {
        const int w = water * kUpdateBlock + threadIdx.x;
        if (w < W.nWaters) aaMoveOneWater<Full>(w, k, weight, U, W, G, mesh, d_box, cs, acc, moved, keep);
    }
    if (Full)
    {
        AaBlockGroups g;
        if (water < 0) g = U.d_groups[block];
        else g.tcFirst = g.tcLast = uint8_t(G.waterTc), g.comFirst = g.comLast = uint8_t(G.waterCom);
        if (k.energies)
        {
            aaBlockSum<6, kUpdateBlock>(moved.virial, [&](int n, double sum) { aaAtomicAddDouble(&acc->base.virialConstraint[n], sum); });
            __syncthreads();
        }
        for (int group = g.tcFirst; k.kinetic && group <= g.tcLast; ++group)
        {
            float sum[6] = {};
#    pragma unroll
            for (int a = 0; a < 3; ++a)
                if (moved.tc[a] == group) aaAddVirial(sum, moved.v[a], make_float3(-moved.mass[a] * moved.v[a].x, -moved.mass[a] * moved.v[a].y, -moved.mass[a] * moved.v[a].z)); // 1/2 m v v
            aaBlockSum<6, kUpdateBlock>(sum, [&](int n, double all) { aaAtomicAddDouble(&cs->ekinAccum[group][n], all); });
            __syncthreads();
        }
        for (int group = g.comFirst; k.stopCom && group <= g.comLast && group < kMaxComGroups; ++group)
        {
            float sum[4] = {};
#    pragma unroll
            for (int a = 0; a < 3; ++a)
            {
                if (moved.com[a] != group) continue;
                const float m = moved.mass[a];
                sum[0] = fmaf(m, moved.v[a].x, sum[0]), sum[1] = fmaf(m, moved.v[a].y, sum[1]), sum[2] = fmaf(m, moved.v[a].z, sum[2]), sum[3] = sum[3] + m;
            }
            aaBlockSum<4, kUpdateBlock>(sum, [&](int n, double all) { aaAtomicAddDouble(&acc->com[group][n], all); });
            __syncthreads();
        }
    }
    if (blockIdx.x + 1 == gridDim.x && threadIdx.x == 0) aaEndPlainStep(k, weight, U, cs, acc); // the last block: with water it has the least to do
}

// The update as the last blocks of the launch of the pair forces, for plain steps without coupled constraints: it then doesn't wait for the end of one launch and the start of
// the next. The force kernel calls place() at the start of every block and done() at the end of those with a brick. First: the guest that would be there without the update,
// SOLIS's mesh; its blocks and those with bricks have smaller numbers and so start earlier.
// A block of the update does its part twice. The first time others are still adding to the forces, and what it finds goes to U.d_nowhere: this brings the machine code back
// into the caches, from which the pair forces have displaced it, and places and velocities into shared memory. Then it waits until all others have finished.
template<class First, class Mesh>
struct AaUpdateLast
{
    First                 first{};
    AaStepV3              k{};
    AaUpdateDev           U{};
    AaWaterArrays         W{};
    AaSoluteArrays        S{};
    AaGroupsDev           G{};
    Mesh                  mesh{};
    const AaBoxState*     d_box   = nullptr;
    gmx5x::CouplingState* cs      = nullptr;
    AaAccumulatorsV3*     acc     = nullptr;
    int                   others  = 0; // blocks in front of those of the update
    int                   updates = 0; // blocks of the update; 0: it is a launch of its own
    int                   items   = 0; // threads per block that have something to do, whole warps

    __host__ __device__ int blocks() const { return first.blocks() + updates; }
    template<int Out>
    AA_D int place(int n) const
    {
        if constexpr (Out == 0)
        {
            if (updates > 0 && n >= others)
            {
                move(n - others);
                return -1;
            }
        }
        n = first.template place<Out>(n);
        if (n < 0) done<Out>();
        return n;
    }
    template<int Out>
    AA_D void done() const // every thread, behind the last store of the block
    {
        if constexpr (Out == 0)
        {
            if (updates == 0) return;
            __syncthreads();
            if (threadIdx.x == 0)
            {
                __threadfence();
                atomicAdd(U.d_done, 1);
            }
        }
    }

private:
    AA_D void move(int block) const
    {
        const float weight = k.mesh ? k.meshWeight : 0.0f;
        const int   thread = threadIdx.x, item = block * items + thread, w = item - U.nArms;
        AaMoved     unused;
        AaInShared  keep{ aaShdMem + thread, items };
#    pragma unroll 1
        for (int pass = 0; pass < 2; ++pass)
        {
            if (pass) await();
            if (thread >= items) continue;
            if (w < 0) aaMoveArm<false>(item, k, weight, U, S, G, mesh, d_box, cs, acc, unused, keep, pass == 0, pass > 0); // whole warps
            else if (w < W.nWaters) aaMoveOneWater<false>(w, k, weight, U, W, G, mesh, d_box, cs, acc, unused, keep, pass == 0, pass > 0);
        }
        if (block + 1 == updates && thread == 0) aaEndPlainStep(k, weight, U, cs, acc);
    }
    AA_D void await() const // every thread, before the first load that depends on the other blocks
    {
        if (threadIdx.x == 0)
        {
            const volatile int* done = U.d_done;
            for (int i = 0; *done < others; ++i)
            {
                if (i == 1 << 20) // about 0.2 s: a block has left without done()
                {
                    atomicOr(&acc->base.overflowFlags, int(kFlagPmePhase));
                    break;
                }
                __nanosleep(100);
            }
            __threadfence(); // the loads of all threads behind the barrier see what those blocks have written
            if (atomicAdd(U.d_done + 1, 1) + 1 == updates) U.d_done[0] = U.d_done[1] = 0; // the last one to see it: ready for the next step
        }
        __syncthreads();
    }
};

class AaUpdate
{
public:
    AaUpdate() = default;
    AaUpdate(const AaUpdate&) = delete;
    AaUpdate& operator=(const AaUpdate&) = delete;
    ~AaUpdate() { release(); }

    // Everything the update will ever need. Waits for its copies; the pointers never change afterwards. Throws.
    void allocate(const AaSystem& s, const AaCard& card)
    {
        release();
        plan_ = aaPlanUpdate(s);
        const AaConstraintPlan& c = plan_.constraints;
        if (!c.patches.empty() && card.sharedBytes && card.sharedBytes < sizeof(AaPatchShared) + 1024) throw std::runtime_error("AA-v3 update: this card has too little shared memory for coupled constraints");
        const float dt = float(s.run.dt);
        U_.nArms = int(plan_.arms.size()), U_.nCoupled = int(c.coupledAtom.size());
        U_.starBlocks = plan_.starBlocks, U_.coupledBlocks = plan_.coupledBlocks;
        U_.water = plan_.water, U_.tilt = s.tilt, U_.dt = dt, U_.invdt = 1.0f / dt, U_.nPme = s.run.nPme;
        U_.order = s.run.lincsOrder, U_.iter = s.run.lincsIter, U_.warnFac = aaLincsWarnFac(s.run.lincsWarnAngle);
        U_.d_arms = put(plan_.arms), U_.d_mu = put(plan_.mu);
        U_.d_groups = put(plan_.groups), U_.d_mass = put(s.solMass), U_.d_done = room<int>(2), U_.d_nowhere = room<float4>(1);
        check(cudaMemset(U_.d_done, 0, 2 * sizeof(int)));
        if (!c.patches.empty())
        {
            P_.nPatches = int(c.patches.size()), P_.order = s.run.lincsOrder, P_.iter = s.run.lincsIter, P_.triangles = c.triangles;
            P_.warnFac = U_.warnFac, P_.tilt = s.tilt, P_.dt = dt, P_.invdt = U_.invdt;
            P_.d_head = put(c.patches), P_.d_cons = put(c.cons), P_.d_atom = put(c.atoms);
            P_.d_newX = room<float4>(c.coupledAtom.size()), P_.d_newV = room<float4>(c.coupledAtom.size());
            U_.d_coupledAtom = put(c.coupledAtom), U_.d_newX = P_.d_newX, U_.d_newV = P_.d_newV;
        }
    }
    void release()
    {
        for (void* p : owned_) cudaFree(p);
        owned_.clear();
        U_ = AaUpdateDev{}, P_ = AaPatchDev{}, plan_ = AaUpdatePlan{}, bytes_ = 0;
    }

    bool                hasCoupled() const { return P_.nPatches > 0; }
    // Can the update of this step be the last blocks of the launch of the pair forces? The mesh has to be in there, too, or not to run at all.
    bool                canBeLast(const AaStepV3& k, size_t shared) const { return !hasCoupled() && !k.scaleV && !k.energies && !k.virial && !k.tail() && shared >= 32 * kKept * sizeof(float4); }
    size_t              deviceBytes() const { return bytes_; }
    const AaUpdatePlan& plan() const { return plan_; }

    // In front of enqueue() in every step if hasCoupled()
    template<class Mesh>
    void enqueueCoupled(const AaStepV3& k, const AaWaterArrays&, const AaSoluteArrays& S, const AaGroupsDev& groups, const Mesh& mesh, const AaBoxState* d_box, gmx5x::CouplingState* d_state,
                        AaAccumulatorsV3* d_acc, cudaStream_t stream) const
    {
        if (!P_.nPatches) return;
        if (k.energies || k.scaleV || k.tail()) aaCoupledConstraintsKernel<true, Mesh><<<P_.nPatches, kPatchBlock, 0, stream>>>(k, P_, S, groups, mesh, d_box, d_state, d_acc);
        else aaCoupledConstraintsKernel<false, Mesh><<<P_.nPatches, kPatchBlock, 0, stream>>>(k, P_, S, groups, mesh, d_box, d_state, d_acc);
        check(cudaGetLastError());
    }
    // The guest for the launch of the pair forces with `bricks` blocks of `threads` threads and `shared` bytes of shared memory, of which the card runs `slots` at a time.
    // inside = false: only `first`, and enqueue() has to follow.
    template<class First, class Mesh>
    AaUpdateLast<First, Mesh> last(bool inside, const First& first, int bricks, int threads, size_t shared, int slots, const AaStepV3& k, const AaWaterArrays& W, const AaSoluteArrays& S, const AaGroupsDev& groups,
                                   const Mesh& mesh, const AaBoxState* d_box, gmx5x::CouplingState* d_state, AaAccumulatorsV3* d_acc) const
    {
        AaUpdateLast<First, Mesh> g;
        g.first = first, g.others = bricks + first.blocks();
        if (!inside) return g;
        g.k = k, g.U = U_, g.W = W, g.S = S, g.G = groups, g.mesh = mesh, g.d_box = d_box, g.cs = d_state, g.acc = d_acc;
        const int all = U_.nArms + W.nWaters, most = std::min(threads, int(shared / (kKept * sizeof(float4))) & ~31);
        for (g.items = std::min(128, most); 2 * g.items <= most && all > g.items * slots; g.items *= 2) {}
        g.updates = (all + g.items - 1) / g.items;
        return g;
    }
    template<class Mesh>
    void enqueue(const AaStepV3& k, const AaWaterArrays& W, const AaSoluteArrays& S, const AaGroupsDev& groups, const Mesh& mesh, const AaBoxState* d_box, gmx5x::CouplingState* d_state,
                 AaAccumulatorsV3* d_acc, cudaStream_t stream) const
    {
        const int blocks = plan_.blocks();
        if (k.scaleV || k.tail()) aaUpdateV3Kernel<true, Mesh><<<blocks, kUpdateBlock, 0, stream>>>(k, U_, W, S, groups, mesh, d_box, d_state, d_acc);
        else aaUpdateV3Kernel<false, Mesh><<<blocks, kUpdateBlock, 0, stream>>>(k, U_, W, S, groups, mesh, d_box, d_state, d_acc);
        check(cudaGetLastError());
    }

private:
    static void check(cudaError_t e)
    {
        if (e != cudaSuccess) throw std::runtime_error(std::string("AA-v3 update: ") + cudaGetErrorString(e));
    }
    template<class T>
    T* room(size_t n)
    {
        void* d = nullptr;
        check(cudaMalloc(&d, std::max<size_t>(1, n) * sizeof(T)));
        owned_.push_back(d), bytes_ += n * sizeof(T);
        return static_cast<T*>(d);
    }
    template<class T>
    const T* put(const std::vector<T>& h)
    {
        T* d = room<T>(h.size());
        if (!h.empty()) check(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
        return d;
    }

    AaUpdatePlan       plan_;
    AaUpdateDev        U_{};
    AaPatchDev         P_{};
    std::vector<void*> owned_;
    size_t             bytes_ = 0;
};
#endif // __CUDACC__

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_UPDATE_CUH
