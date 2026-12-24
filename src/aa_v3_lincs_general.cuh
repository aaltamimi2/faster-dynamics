// AA-v3: constraints of everything that isn't water, any molecule (KIRA).
//
// Stars (constraints = h-bonds: an atom with up to four hydrogens) have one thread each and no shared memory, with the sealed aaStarLincs of AA-V2.
// They are solved inside the update (aa_v3_update.cuh).
//
// All other coupled constraints (all-bonds, rings, triangles) are solved in a launch in front of the update, one thread per constraint, with the
// arithmetic of stock's LINCS on the GPU, triangles included. A block takes a patch: atoms it owns, and around them every constraint that can
// still change their result (LINCS of order n with k iterations looks n + k (n + 1) constraints far, further along triangles). So a molecule of
// any size is cut into patches and gets the same bits as in one piece. A patch writes its own atoms only, into buffers of its own; the update
// copies them. So no block reads what another one writes.
#ifndef GMX5X_AA_V3_LINCS_GENERAL_CUH
#define GMX5X_AA_V3_LINCS_GENERAL_CUH

#include "aa_lincs.cuh"
#include "aa_v3_types.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmx5x
{
namespace aa
{
namespace v3
{

constexpr int kPatchBlock   = 512; // threads of a block, one constraint each; two atoms each
constexpr int kMaxCouplings = 8;   // constraints that share an atom with a constraint
constexpr int kMaxAtomCons  = 8;   // constraints of one atom

struct alignas(16) AaPatchCons
{
    uint16_t i, j;                 // atoms of the patch
    uint8_t  n, owned;             // couplings; 1: this patch counts its virial and warnings
    uint8_t  triangle, pad;        // bit k: coupling k closes a triangle
    float    len, sqrtmu;          // length, 1 / sqrt(1/m_i + 1/m_j)
    uint16_t c[kMaxCouplings];     // coupled constraints of the patch
    float    mass[kMaxCouplings];  // matrix elements without the cosine
};
struct alignas(16) AaPatchAtom
{
    int32_t  atom, out;            // canonical number; place in the output, -1: another patch owns it
    uint32_t n, pad;
    uint16_t cons[kMaxAtomCons];   // 2 * constraint of the patch + (1 if the atom is its second), in the order of the constraints
};
static_assert(sizeof(AaPatchCons) == 64 && sizeof(AaPatchAtom) == 32, "read with whole 16 byte loads");
struct AaPatchHead
{
    int32_t firstCons, nCons, firstAtom, nAtoms;
};

struct AaConstraintPlan
{
    // stars and free atoms, sorted by their groups
    AaStarTable stars;
    // patches
    std::vector<AaPatchHead> patches;
    std::vector<AaPatchCons> cons;
    std::vector<AaPatchAtom> atoms;
    std::vector<int32_t>     coupledAtom;     // [atoms the patches move] canonical number
    bool                     triangles = false;
    size_t                   nCoupled  = 0;   // constraints outside of stars
};

namespace lincs
{
struct Link
{
    int32_t other, c;
    int32_t sign; // +1: the atom is the first of constraint c
};
struct Graph // constraints of every atom, in constraint order
{
    std::vector<int32_t> start;
    std::vector<Link>    link;

    int         degree(int a) const { return start[size_t(a) + 1] - start[size_t(a)]; }
    const Link* begin(int a) const { return link.data() + start[size_t(a)]; }
    const Link* end(int a) const { return link.data() + start[size_t(a) + 1]; }
};
inline Graph graphOf(const AaSystem& s)
{
    Graph g;
    g.start.assign(size_t(s.nSolute) + 1, 0);
    for (const AaConstraint& c : s.constraints)
    {
        if (c.i < 0 || c.j < 0 || c.i >= s.nSolute || c.j >= s.nSolute || c.i == c.j || !(c.r0 > 0.0f)) throw std::runtime_error("AA-v3 constraints: atoms or length out of range");
        ++g.start[size_t(c.i) + 1], ++g.start[size_t(c.j) + 1];
    }
    std::partial_sum(g.start.begin(), g.start.end(), g.start.begin());
    g.link.resize(size_t(g.start.back()));
    std::vector<int32_t> next(g.start.begin(), g.start.end() - 1);
    for (size_t c = 0; c < s.constraints.size(); ++c)
    {
        const AaConstraint& k = s.constraints[c];
        g.link[size_t(next[size_t(k.i)]++)] = { k.j, int32_t(c), +1 };
        g.link[size_t(next[size_t(k.j)]++)] = { k.i, int32_t(c), -1 };
    }
    return g;
}

// Coupling of constraint c with another one, in stock's order: through its first atom, then through its second.
struct Coupling
{
    int32_t c;
    float   mass;
    bool    triangle;
};
inline float sqrtmuOf(const AaSystem& s, int a, int b) { return float(1.0 / std::sqrt(s.solVM[size_t(a)].w + s.solVM[size_t(b)].w)); }
inline std::vector<Coupling> couplingsOf(const AaSystem& s, const Graph& g, int c)
{
    std::vector<Coupling> out;
    const AaConstraint&   k = s.constraints[size_t(c)];
    const float           mu = sqrtmuOf(s, k.i, k.j);
    for (int side = 0; side < 2; ++side)
    {
        const int centre = side ? k.j : k.i, far = side ? k.i : k.j;
        for (const Link* e = g.begin(centre); e != g.end(centre); ++e)
        {
            if (e->c == c) continue;
            const float sign = float(side ? e->sign : -e->sign); // as in lincs_gpu.cpp
            bool        closed = false;
            for (const Link* o = g.begin(far); o != g.end(far); ++o) closed = closed || (o->c != c && o->other == e->other);
            out.push_back({ e->c, sign * s.solVM[size_t(centre)].w * mu * sqrtmuOf(s, centre, e->other), closed });
        }
    }
    return out;
}
} // namespace lincs

inline AaConstraintPlan aaPlanConstraints(const AaSystem& s)
{
    using namespace lincs;
    AaConstraintPlan p;
    const int        n = s.nSolute, order = s.run.lincsOrder, iter = s.run.lincsIter;
    const Graph      g = graphOf(s);
    const auto       fail = [](const std::string& why) { throw std::runtime_error("AA-v3 constraints: " + why); };
    if (order < 1 || iter < 0 || order > 16 || iter > 8) fail("lincs-order has to be 1 to 16 and lincs-iter 0 to 8");
    if (!s.constraints.empty() && s.run.dt > 0.003 && (order < 6 || iter < 2))
        fail("a time step above 3 fs needs lincs-order = 6 and lincs-iter = 2, or the constraints heat the molecules");

    // ---- groups of coupled constraints: stars, free atoms, and the rest
    std::vector<char>    done(size_t(n), 0);
    std::vector<int32_t> starCentre, piece, start{ 0 }; // atoms of the coupled groups, group by group, each from one end to the other
    const auto           walk = [&](int from, std::vector<int32_t>& out, char mark) { // breadth first
        const size_t first = out.size();
        out.push_back(from), done[size_t(from)] = mark;
        for (size_t k = first; k < out.size(); ++k)
            for (const Link* e = g.begin(out[k]); e != g.end(out[k]); ++e)
                if (done[size_t(e->other)] != mark) done[size_t(e->other)] = mark, out.push_back(e->other);
    };
    for (int a = 0; a < n; ++a)
    {
        if (done[size_t(a)]) continue;
        int centre = a;
        if (g.degree(a) == 1 && g.degree(g.begin(a)->other) > 1) centre = g.begin(a)->other;
        bool star = g.degree(centre) <= c_starMaxArms;
        for (const Link* e = g.begin(centre); e != g.end(centre); ++e) star = star && g.degree(e->other) == 1;
        if (star)
        {
            starCentre.push_back(centre);
            done[size_t(centre)] = 2;
            for (const Link* e = g.begin(centre); e != g.end(centre); ++e) done[size_t(e->other)] = 2;
            continue;
        }
        std::vector<int32_t> once;
        walk(a, once, 1);
        walk(once.back(), piece, 2); // starts at an end, so neighbours in the list are neighbours in the molecule
        start.push_back(int32_t(piece.size()));
    }

    // ---- stars, as aaBuildStarTable makes them
    const auto group = [&](int a) { return int(s.solTc[size_t(a)]) << 8 | int(s.solCom[size_t(a)]); };
    std::stable_sort(starCentre.begin(), starCentre.end(), [&](int a, int b) { return group(a) < group(b); });
    for (int centre : starCentre)
    {
        int   partner[c_starMaxArms] = { -1, -1, -1, -1 }, flip = 0, k = 0;
        float len[c_starMaxArms] = {}, mu[c_starMaxArms] = {};
        for (const Link* e = g.begin(centre); e != g.end(centre); ++e, ++k)
        {
            partner[k] = e->other, len[k] = s.constraints[size_t(e->c)].r0;
            mu[k] = sqrtmuOf(s, s.constraints[size_t(e->c)].i, s.constraints[size_t(e->c)].j);
            flip |= e->sign > 0 ? 0 : 1 << k;
        }
        p.stars.atoms.push_back(make_int4(centre, partner[0], partner[1], partner[2]));
        p.stars.more.push_back(make_int4(partner[3], k, flip, 0));
        p.stars.len.push_back(make_float4(len[0], len[1], len[2], len[3]));
        p.stars.mu.push_back(make_float4(mu[0], mu[1], mu[2], mu[3]));
    }
    if (piece.empty()) return p;

    // ---- patches
    p.coupledAtom = piece;
    std::vector<std::vector<Coupling>> coupled(s.constraints.size()); // of the constraints outside of stars
    for (int a : piece)
    {
        if (g.degree(a) > kMaxAtomCons) fail("atom " + std::to_string(a + 1) + " has " + std::to_string(g.degree(a)) + " constraints, at most " + std::to_string(kMaxAtomCons) + " are possible");
        for (const Link* e = g.begin(a); e != g.end(a); ++e)
        {
            if (e->sign < 0) continue;
            ++p.nCoupled;
            coupled[size_t(e->c)] = couplingsOf(s, g, e->c);
            const auto& q         = coupled[size_t(e->c)];
            if (q.size() > size_t(kMaxCouplings))
                fail("the constraint between atoms " + std::to_string(a + 1) + " and " + std::to_string(e->other + 1) + " shares atoms with " + std::to_string(q.size()) + " others, at most " + std::to_string(kMaxCouplings) + " are possible");
            for (const Coupling& k : q) p.triangles = p.triangles || k.triangle;
        }
    }
    std::vector<int32_t> seen(s.constraints.size(), -1), local(s.constraints.size(), -1), atomAt(size_t(n), -1);
    int32_t              stamp = 0;
    // Constraints of a patch that owns piece[from .. to), found from the end of the algorithm to its start; false if a block can't take them.
    const auto collect = [&](size_t from, size_t to, std::vector<int32_t>& out) {
        out.clear(), ++stamp;
        const auto add = [&](int c) {
            if (seen[size_t(c)] != stamp) seen[size_t(c)] = stamp, out.push_back(c);
        };
        for (size_t k = from; k < to; ++k)
            for (const Link* e = g.begin(piece[k]); e != g.end(piece[k]); ++e) add(e->c);
        size_t     all = 0, tri = 0; // everything before has its neighbours in the list: all of them, or those in triangles
        const auto grow = [&](bool onlyTriangles, int steps) {
            for (int r = 0; r < steps && out.size() <= size_t(kPatchBlock); ++r)
            {
                size_t&      next = onlyTriangles ? tri : all;
                const size_t end  = out.size();
                for (next = onlyTriangles ? std::max(tri, all) : all; next < end; ++next)
                    for (const Coupling& k : coupled[size_t(out[next])])
                        if (!onlyTriangles || k.triangle) add(k.c);
            }
        };
        for (int it = iter; it >= 0; --it)
        {
            if (p.triangles) grow(true, order);  // the second half of an expansion
            grow(false, order);                  // its first half
            if (it > 0) grow(false, 1);          // the places of its atoms, moved by all their constraints in the expansion before
        }
        return out.size() <= size_t(kPatchBlock);
    };
    std::vector<int32_t> set;
    for (size_t from = 0; from < piece.size();)
    {
        size_t good = from, bad = std::min(piece.size(), from + 2 * size_t(kPatchBlock)) + 1; // the most atoms that fit
        while (bad - good > 1)
        {
            const size_t mid = good + (bad - good) / 2;
            (collect(from, mid, set) ? good : bad) = mid;
        }
        if (good == from)
            fail("too many coupled constraints for lincs-order = " + std::to_string(order) + " and lincs-iter = " + std::to_string(iter) + "; use constraints = h-bonds or a lower order");
        // end at the end of a molecule if one lies inside, or both sides would need its atoms
        const auto after = std::upper_bound(start.begin(), start.end(), int32_t(good));
        const size_t cut = size_t(*(after - 1));
        const size_t to  = cut > from ? cut : good;
        collect(from, to, set);
        std::sort(set.begin(), set.end());

        AaPatchHead h{ int32_t(p.cons.size()), int32_t(set.size()), int32_t(p.atoms.size()), 0 };
        for (size_t k = 0; k < set.size(); ++k) local[size_t(set[k])] = int32_t(k);
        const auto place = [&](int a) { // number of the atom inside the patch
            if (atomAt[size_t(a)] < 0)
            {
                atomAt[size_t(a)] = h.nAtoms++;
                AaPatchAtom t{};
                t.atom = a, t.out = -1;
                p.atoms.push_back(t);
            }
            return atomAt[size_t(a)];
        };
        for (size_t k = from; k < to; ++k) p.atoms[size_t(h.firstAtom + place(piece[k]))].out = int32_t(k);
        for (int c : set)
        {
            const AaConstraint& k = s.constraints[size_t(c)];
            AaPatchCons         q{};
            q.i = uint16_t(place(k.i)), q.j = uint16_t(place(k.j));
            q.owned = p.atoms[size_t(h.firstAtom + q.i)].out >= 0;
            q.len = k.r0, q.sqrtmu = aaStockRsqrt(s.solVM[size_t(k.i)].w + s.solVM[size_t(k.j)].w);
            for (const Coupling& e : coupled[size_t(c)])
            {
                if (seen[size_t(e.c)] != stamp) continue; // so far away that nobody asks for this constraint's result
                q.c[q.n] = uint16_t(local[size_t(e.c)]), q.mass[q.n] = e.mass, q.triangle |= uint8_t(int(e.triangle) << q.n);
                ++q.n;
            }
            p.cons.push_back(q);
            for (int end = 0; end < 2; ++end)
            {
                AaPatchAtom& t = p.atoms[size_t(h.firstAtom + (end ? q.j : q.i))];
                t.cons[t.n++]  = uint16_t(2 * local[size_t(c)] + end);
            }
        }
        if (h.nAtoms > 2 * kPatchBlock) fail("a patch has more atoms than places");
        for (int k = 0; k < h.nAtoms; ++k) atomAt[size_t(p.atoms[size_t(h.firstAtom + k)].atom)] = -1;
        p.patches.push_back(h);
        from = to;
    }
    return p;
}

// --------------------------------------------------------------------------------------------------- steps of one constraint
// The arithmetic of aa_lincs.cuh (aaLincsSetup, Matrix, Rhs, Mvb, Proj, Gather) with the constraint and its neighbours from a patch.
AA_HD float3 aaPatchDirection(float3 xi, float3 xj, float3 box, float3 invBox)
{
    const float3 dx   = aaPbcDxRect(xi, xj, box, invBox);
    const float  rlen = aaStockRsqrt(dx.x * dx.x + dx.y * dx.y + dx.z * dx.z);
    return make_float3(rlen * dx.x, rlen * dx.y, rlen * dx.z);
}
AA_HD float aaPatchRhs(const AaPatchCons& c, float3 rc, float3 xi, float3 xj, float3 box, float3 invBox)
{
    const float3 dx = aaPbcDxRect(xi, xj, box, invBox);
    return c.sqrtmu * ((rc.x * dx.x + rc.y * dx.y + rc.z * dx.z) - c.len);
}
AA_HD float aaPatchProjection(const AaPatchCons& c, float3 xi, float3 xj, float3 box, float3 invBox, float warnFac, bool& warned)
{
    const float3 dx    = aaPbcDxRect(xi, xj, box, invBox);
    const float  len2  = c.len * c.len;
    const float  dlen2 = 2.0F * len2 - aaNorm2(dx);
    warned             = warned || dlen2 < warnFac * len2;
    return dlen2 > 0.0F ? c.sqrtmu * (c.len - dlen2 * aaStockRsqrt(dlen2)) : c.sqrtmu * c.len;
}
// Displacement t = rc * multiplier of every constraint of an atom, times its inverse mass: minus at the first atom, plus at the second.
AA_HD void aaPatchPull(float3& x, float3 t, bool second, float im)
{
    const float3 s = second ? t : make_float3(-t.x, -t.y, -t.z);
    x.x            = aaAddProdNoFma(x.x, s.x, im);
    x.y            = aaAddProdNoFma(x.y, s.y, im);
    x.z            = aaAddProdNoFma(x.z, s.z, im);
}
// Is a constraint more than 1 % off?
AA_HD bool aaConstraintOff(float3 xi, float3 xj, float len, float3 box, float3 invBox)
{
    const float r2 = aaNorm2(aaPbcDxRect(xi, xj, box, invBox)), l2 = len * len;
    return !(r2 < 1.0201f * l2 && r2 > 0.9801f * l2);
}

inline size_t aaConstraintDeviceBytes(const AaConstraintPlan& p)
{
    return p.stars.atoms.size() * (2 * sizeof(int4) + 2 * sizeof(float4)) + p.patches.size() * sizeof(AaPatchHead) + p.cons.size() * sizeof(AaPatchCons)
           + p.atoms.size() * sizeof(AaPatchAtom) + p.coupledAtom.size() * (sizeof(int32_t) + 2 * sizeof(float4));
}

#ifdef __CUDACC__
// What the patches need on the device.
struct AaPatchDev
{
    int                nPatches = 0, order = 4, iter = 1;
    bool               triangles = false;
    float              warnFac = 0.75f, dt = 0.0f, invdt = 0.0f;
    const AaPatchHead* d_head  = nullptr;
    const AaPatchCons* d_cons  = nullptr;
    const AaPatchAtom* d_atom  = nullptr;
    float4*            d_newX  = nullptr; // [coupled atoms] new positions and velocities, charge and inverse mass in w
    float4*            d_newV  = nullptr;
};
struct AaPatchShared
{
    float3 x[2 * kPatchBlock];
    float3 rc[kPatchBlock];
    float  rhs[2][kPatchBlock];
};

template<class T>
AA_D T aaLoadWhole(const T* p) // 16 bytes at a time
{
    static_assert(sizeof(T) % 16 == 0 && alignof(T) == 16, "whole 16 byte pieces");
    union
    {
        T    t;
        int4 w[sizeof(T) / 16];
    } u;
#    pragma unroll
    for (size_t k = 0; k < sizeof(T) / 16; ++k) u.w[k] = reinterpret_cast<const int4*>(p)[k];
    return u.t;
}

// One patch per block. Weighted: energies with a split time step, then the virial comes from a pass of its own with the plain mesh force.
template<bool Full, class Mesh>
__global__ void __launch_bounds__(kPatchBlock) aaCoupledConstraintsKernel(const AaStepV3 k, const AaPatchDev P, const AaSoluteArrays S, const AaGroupsDev G, const Mesh mesh,
                                                                          const AaBoxState* __restrict__ d_box, const gmx5x::CouplingState* __restrict__ cs,
                                                                          AaAccumulatorsV3* __restrict__ acc)
{
    __shared__ AaPatchShared sm;
    const AaPatchHead        h   = P.d_head[blockIdx.x];
    const int                t   = threadIdx.x;
    const float3             box = d_box->box, invBox = d_box->invBox;
    const bool               mine = t < h.nCons;
    AaPatchCons              c{};
    AaPatchAtom              a[2] = {};
    if (mine) c = aaLoadWhole(P.d_cons + h.firstCons + t);
    const float weight  = k.mesh ? k.meshWeight : 0.0f;
    const bool  twice   = Full && k.energies && weight != 1.0f;
    double      vir[6]  = {};
    bool        warned  = false;
    int         slot[2] = { t, t + kPatchBlock };
#    pragma unroll
    for (int e = 0; e < 2; ++e)
    {
        if (slot[e] < h.nAtoms) a[e] = aaLoadWhole(P.d_atom + h.firstAtom + slot[e]);
        else slot[e] = -1;
    }
    for (int pass = twice ? 0 : 1; pass < 2; ++pass) // pass 0: only the virial, with the plain mesh force
    {
        const float w = pass ? weight : 1.0f;
        float4      x0[2], v0[2];
        float3      x[2], v[2];
#    pragma unroll
        for (int e = 0; e < 2; ++e)
        {
            x0[e] = v0[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            x[e] = v[e] = make_float3(0.0f, 0.0f, 0.0f);
            if (slot[e] >= 0)
            {
                const int    i = a[e].atom;
                const float4 f = S.fNb[i];
                float3       m = make_float3(0.0f, 0.0f, 0.0f);
                if (w != 0.0f) m = mesh.solute(i);
                x0[e] = S.xq[i], v0[e] = S.vm[i];
                x[e] = aaXyz(x0[e]), v[e] = aaXyz(v0[e]);
                sm.x[slot[e]] = x[e];
                const float lambda = Full && k.scaleV ? cs->lambda[G.d_tc ? G.d_tc[i] : 0] : 1.0f;
                aaLeapFrogAtom(x[e], v[e], make_float3(fmaf(w, m.x, f.x), fmaf(w, m.y, f.y), fmaf(w, m.z, f.z)), v0[e].w, P.dt, lambda, Full && k.scaleV);
            }
        }
        __syncthreads();
        float3 rc = make_float3(0.0f, 0.0f, 0.0f);
        float  A[kMaxCouplings], sol = 0.0f, lagrange = 0.0f;
        if (mine) sm.rc[t] = rc = aaPatchDirection(sm.x[c.i], sm.x[c.j], box, invBox);
        __syncthreads();
#    pragma unroll
        for (int n = 0; n < kMaxCouplings; ++n)
        {
            A[n] = 0.0f;
            if (n < c.n)
            {
                const float3 r = sm.rc[c.c[n]];
                A[n]           = c.mass[n] * (rc.x * r.x + rc.y * r.y + rc.z * r.z);
            }
        }
#    pragma unroll
        for (int e = 0; e < 2; ++e)
            if (slot[e] >= 0) sm.x[slot[e]] = x[e]; // from here on the new positions
        __syncthreads();
        for (int it = 0; it <= P.iter; ++it)
        {
            if (mine)
            {
                sol = it == 0 ? aaPatchRhs(c, rc, sm.x[c.i], sm.x[c.j], box, invBox) : aaPatchProjection(c, sm.x[c.i], sm.x[c.j], box, invBox, P.warnFac, warned);
                sm.rhs[0][t] = sol;
            }
            const int most = P.triangles ? 2 * P.order : P.order; // the second half only inside triangles, as in stock
            for (int rec = 0; rec < most; ++rec)
            {
                __syncthreads();
                if (mine)
                {
                    float mvb = 0.0f;
#    pragma unroll
                    for (int n = 0; n < kMaxCouplings; ++n)
                        if (n < c.n && (rec < P.order || (c.triangle >> n & 1))) mvb = mvb + A[n] * sm.rhs[rec & 1][c.c[n]];
                    sm.rhs[(rec + 1) & 1][t] = mvb;
                    sol                      = sol + mvb;
                }
            }
            __syncthreads();
            const float step = c.sqrtmu * sol;
            if (mine) lagrange = lagrange + step, sm.rhs[0][t] = step;
            __syncthreads();
#    pragma unroll
            for (int e = 0; e < 2; ++e)
            {
                if (slot[e] < 0) continue;
                for (unsigned n = 0; n < a[e].n; ++n)
                {
                    const unsigned code = a[e].cons[n];
                    const float3   r    = sm.rc[code >> 1];
                    const float    m    = sm.rhs[0][code >> 1];
                    aaPatchPull(x[e], make_float3(r.x * m, r.y * m, r.z * m), code & 1, v0[e].w);
                }
                sm.x[slot[e]] = x[e];
            }
            __syncthreads();
        }
        if (Full && k.energies && (pass == 0 || !twice) && mine && c.owned)
        {
            const float mult = c.len * lagrange;
            vir[0] = double(mult * rc.x * rc.x), vir[1] = double(mult * rc.y * rc.y), vir[2] = double(mult * rc.z * rc.z);
            vir[3] = double(mult * rc.x * rc.y), vir[4] = double(mult * rc.x * rc.z), vir[5] = double(mult * rc.y * rc.z);
        }
        if (pass == 1)
        {
            if (mine) sm.rhs[0][t] = lagrange;
            if (Full && mine && c.owned && aaConstraintOff(sm.x[c.i], sm.x[c.j], c.len, box, invBox)) atomicOr(&acc->base.overflowFlags, int(kFlagConstraint));
            __syncthreads();
#    pragma unroll
            for (int e = 0; e < 2; ++e)
            {
                if (slot[e] < 0 || a[e].out < 0) continue;
                for (unsigned n = 0; n < a[e].n; ++n)
                {
                    const unsigned code = a[e].cons[n];
                    const float3   r    = sm.rc[code >> 1];
                    const float    m    = sm.rhs[0][code >> 1];
                    aaPatchPull(v[e], make_float3((r.x * P.invdt) * m, (r.y * P.invdt) * m, (r.z * P.invdt) * m), code & 1, v0[e].w);
                }
                P.d_newX[a[e].out] = make_float4(x[e].x, x[e].y, x[e].z, x0[e].w);
                P.d_newV[a[e].out] = make_float4(v[e].x, v[e].y, v[e].z, v0[e].w);
            }
            if (warned && c.owned) atomicAdd(&acc->base.constraintWarnings, 1);
        }
        else warned = false; // the motion itself is counted
    }
    if (Full && k.energies)
    {
        const double scale = double(0.5F / (P.dt * P.dt)); // stock's float
#    pragma unroll
        for (double& q : vir) q *= scale;
        aaBlockReduce<6, kPatchBlock>(vir, [&](int n, double sum) { aaAtomicAddDouble(&acc->base.virialConstraint[n], sum); });
    }
}
#endif // __CUDACC__

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_LINCS_GENERAL_CUH
