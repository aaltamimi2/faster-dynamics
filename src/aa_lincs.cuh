// K6: solute leap-frog + LINCS for h-bond constraints (VERA 0.3; AA-V2 one-thread-per-star form: KIRA 0.7).
// With constraints = h-bonds every group of coupled constraints is a star: one atom with 1-4 constrained partners
// (CH3, CH2, CH, NH, OH, ...). On the device one thread owns one star (or one unconstrained atom) and keeps its atoms in
// registers, as SETTLE does for a water, so any number of solute atoms, constraints and molecules works, without shared
// memory or barriers. The arithmetic is stock's lincs_gpu, statement for statement and in the same order:
// Stock references (upstream 05a553da8a, read-only extracts): mdlib/lincs_gpu_internal.cu (lincsKernel),
// mdlib/lincs_gpu.cpp (mass factors, coupling order), LYRA's checklist inbox/vera/20261220_0151 section D.
//   directions  rc = rsqrtf(|dx|^2) dx, dx = pbcDxAiuc(x0_i, x0_j) from the pre-update positions
//   matrix      A[c,c1] = massFactor * (rc . rc1); massFactor = (-/+ sign) im_center sqrtmu1 sqrtmu2 (host, float)
//   rhs         sol = sqrtmu ((rc . dx') - len), dx' from the unconstrained positions; sqrtmu = rsqrt(im_i + im_j)
//   expansion   lincs-order recursions mvb = mvb + A rhs[c1] (coupling order), sol += mvb
//   update      xp_i -= rc (sqrtmu sol) im_i, xp_j += ...   (stock: float atomicAdd, any order; here: constraint
//               order per atom, product rounded before the sum exactly like an atomicAdd of a precomputed value)
//   iteration   dlen2 = 2 len^2 - |dx|^2; proj = sqrtmu (len - dlen2 rsqrt(dlen2)) or sqrtmu len; same expansion
//   velocities  v_i -= (rc invdt) lagrangeScaled im_i (from the multiplier, not dx/dt)
//   virial      mult = len lagrangeScaled; mult rc_a rc_b, scaled by stock's float 0.5F/(dt*dt)
//   rmsd        cconerr on the final positions: d = |len_now / len - 1| (G0 C1, G1 T4: stock -update gpu reports 0)
// aaSoluteStepHost (whole molecule, constraint by constraint) stays the reference for both the star solver and the GPU.
#ifndef GMX5X_AA_LINCS_CUH
#define GMX5X_AA_LINCS_CUH

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "aa_integrator.cuh"

namespace gmx5x
{
namespace aa
{

constexpr int c_lincsMaxCoupled = 8;  // per constraint in the host reference (h-bonds stars need <= 3)
constexpr int c_starMaxArms     = 4;  // constrained partners of one atom (CH4, NH4+)

// Host-built topology in stock order (TPR constraint order; coupling through atom 1 then atom 2, constraint order).
struct AaLincsTopology
{
    int                nCons  = 0;
    int                nAtoms = 0;
    std::vector<int>   consI, consJ;
    std::vector<float> len;
    std::vector<int>   coupledStart;   // [nCons + 1]
    std::vector<int>   coupledIdx;     // coupled constraint index
    std::vector<float> massFactor;     // stock float formula
    std::vector<float> sqrtmu;         // [nCons] host value inside massFactor: float(1 / sqrt(im_i + im_j))
    std::vector<int>   atomConsStart;  // [nAtoms + 1]
    std::vector<int>   atomCons;       // +(c + 1): the atom is atom 1 of c; -(c + 1): atom 2; constraint order
};

inline AaLincsTopology aaBuildLincsTopology(int                       nAtoms,
                                            const std::vector<int>&   ci,
                                            const std::vector<int>&   cj,
                                            const std::vector<float>& len,
                                            const std::vector<float>& invMass)
{
    const int n = int(ci.size());
    if (int(cj.size()) != n || int(len.size()) != n || int(invMass.size()) != nAtoms)
    {
        throw std::runtime_error("lincs: inconsistent topology arrays");
    }
    struct Adj
    {
        int other, c, sign;
    };
    std::vector<std::vector<Adj>> adj(static_cast<size_t>(nAtoms));  // lincs_gpu.cpp constructAtomsAdjacencyList
    for (int c = 0; c < n; ++c)
    {
        if (ci[c] < 0 || ci[c] >= nAtoms || cj[c] < 0 || cj[c] >= nAtoms || ci[c] == cj[c] || !(len[c] > 0.0F))
        {
            throw std::runtime_error("lincs: bad constraint " + std::to_string(c));
        }
        adj[size_t(ci[c])].push_back({ cj[c], c, +1 });
        adj[size_t(cj[c])].push_back({ ci[c], c, -1 });
    }
    auto bonded = [&](int a, int b) {
        for (const Adj& e : adj[size_t(a)])
        {
            if (e.other == b)
            {
                return true;
            }
        }
        return false;
    };
    AaLincsTopology t;
    t.nCons  = n;
    t.nAtoms = nAtoms;
    t.consI  = ci;
    t.consJ  = cj;
    t.len    = len;
    t.coupledStart.push_back(0);
    for (int c1 = 0; c1 < n; ++c1)
    {
        const int   a1      = ci[c1];
        const int   a2      = cj[c1];
        const float sqrtmu1 = static_cast<float>(1.0 / std::sqrt(invMass[size_t(a1)] + invMass[size_t(a2)]));
        t.sqrtmu.push_back(sqrtmu1);
        for (int side = 0; side < 2; ++side)
        {
            const int center = side == 0 ? a1 : a2;
            const int other1 = side == 0 ? a2 : a1;
            for (const Adj& e : adj[size_t(center)])
            {
                if (e.c == c1)
                {
                    continue;
                }
                if (bonded(other1, e.other))
                {
                    throw std::runtime_error("lincs: triangle constraints are not supported (DDAO has none)");
                }
                const float sqrtmu2 =
                        static_cast<float>(1.0 / std::sqrt(invMass[size_t(center)] + invMass[size_t(e.other)]));
                const int sgn = side == 0 ? -e.sign : e.sign;  // lincs_gpu.cpp:416 (-sign) and :443 (+sign)
                t.coupledIdx.push_back(e.c);
                t.massFactor.push_back(sgn * invMass[size_t(center)] * sqrtmu1 * sqrtmu2);
            }
        }
        if (int(t.coupledIdx.size()) - t.coupledStart.back() > c_lincsMaxCoupled)
        {
            throw std::runtime_error("lincs: more than 8 couplings on constraint " + std::to_string(c1));
        }
        t.coupledStart.push_back(int(t.coupledIdx.size()));
    }
    t.atomConsStart.push_back(0);
    for (int a = 0; a < nAtoms; ++a)
    {
        for (const Adj& e : adj[size_t(a)])
        {
            t.atomCons.push_back(e.sign > 0 ? e.c + 1 : -(e.c + 1));
        }
        t.atomConsStart.push_back(int(t.atomCons.size()));
    }
    return t;
}

// Work list of the update: one entry per star or unconstrained atom, every solute atom in exactly one entry, in the
// order of the first atom. Arms are in constraint order, which is also the coupling order of the reference.
struct AaStarTable
{
    std::vector<int4>   atoms;  // centre, partner 0, 1, 2 (-1: none)
    std::vector<int4>   more;   // partner 3 (-1: none), number of arms, bit k: the centre is atom 2 of constraint k, 0
    std::vector<float4> len;    // constraint lengths
    std::vector<float4> mu;     // host sqrtmu (AaLincsTopology::sqrtmu)
};

inline AaStarTable aaBuildStarTable(const AaLincsTopology& t)
{
    AaStarTable       s;
    std::vector<char> done(static_cast<size_t>(t.nAtoms), 0);
    const auto        degree = [&](int a) { return t.atomConsStart[size_t(a) + 1] - t.atomConsStart[size_t(a)]; };
    for (int a0 = 0; a0 < t.nAtoms; ++a0)
    {
        if (done[size_t(a0)])
        {
            continue;
        }
        int centre = a0;
        if (degree(a0) == 1)  // a partner, or one end of a single bond: the other atom is the centre if it has more
        {
            const int code  = t.atomCons[size_t(t.atomConsStart[size_t(a0)])];
            const int c     = (code > 0 ? code : -code) - 1;
            const int other = code > 0 ? t.consJ[size_t(c)] : t.consI[size_t(c)];
            centre          = degree(other) > 1 ? other : a0;
        }
        const int first = t.atomConsStart[size_t(centre)], n = degree(centre);
        if (n > c_starMaxArms)
        {
            throw std::runtime_error("lincs: atom " + std::to_string(centre + 1) + " has more than 4 constraints");
        }
        int   partner[c_starMaxArms] = { -1, -1, -1, -1 }, flip = 0;
        float len[c_starMaxArms] = { 0.F, 0.F, 0.F, 0.F }, mu[c_starMaxArms] = { 0.F, 0.F, 0.F, 0.F };
        done[size_t(centre)] = 1;
        for (int k = 0; k < n; ++k)
        {
            const int code = t.atomCons[size_t(first + k)];
            const int c    = (code > 0 ? code : -code) - 1;
            const int p    = code > 0 ? t.consJ[size_t(c)] : t.consI[size_t(c)];
            if (degree(p) != 1 || done[size_t(p)])
            {
                throw std::runtime_error("lincs: atoms " + std::to_string(centre + 1) + " and " + std::to_string(p + 1)
                                         + " are both part of further constraints; only constraints = h-bonds is "
                                           "supported (one atom with up to 4 partners)");
            }
            done[size_t(p)] = 1;
            partner[k]      = p;
            len[k]          = t.len[size_t(c)];
            mu[k]           = t.sqrtmu[size_t(c)];
            flip |= code > 0 ? 0 : 1 << k;
        }
        s.atoms.push_back(make_int4(centre, partner[0], partner[1], partner[2]));
        s.more.push_back(make_int4(partner[3], n, flip, 0));
        s.len.push_back(make_float4(len[0], len[1], len[2], len[3]));
        s.mu.push_back(make_float4(mu[0], mu[1], mu[2], mu[3]));
    }
    return s;
}

// Pointer view of the topology: the host reference reads the constraint arrays, the device reads the star table.
struct AaLincsView
{
    int          nCons, nAtoms, order, iter;
    const int*   consI;
    const int*   consJ;
    const float* len;
    const int*   coupledStart;
    const int*   coupledIdx;
    const float* massFactor;
    const int*   atomConsStart;
    const int*   atomCons;
    const float* mass;     // topology masses (float), for KE and momentum
    float        warnFac;  // cos^2(lincs-warnangle), see aaLincsWarnFac
    int           nStars    = 0;
    const int4*   starAtoms = nullptr;
    const int4*   starMore  = nullptr;
    const float4* starLen   = nullptr;
    const float4* starMu    = nullptr;
};

// stock do_lincs: real wfac = std::cos(gmx::c_deg2Rad * wangle); wfac = wfac * wfac; (real = float, c_deg2Rad double)
inline float aaLincsWarnFac(float warnAngleDeg)
{
    const float wfac = float(std::cos((3.14159265358979323846 / 180.0) * double(warnAngleDeg)));
    return wfac * wfac;
}

inline AaLincsView aaLincsHostView(const AaLincsTopology& t, const std::vector<float>& mass, int order = 4, int iter = 1,
                                   float warnAngleDeg = 30.0F)
{
    return { t.nCons,           t.nAtoms,          order,          iter,
             t.consI.data(),    t.consJ.data(),    t.len.data(),   t.coupledStart.data(),
             t.coupledIdx.data(), t.massFactor.data(), t.atomConsStart.data(), t.atomCons.data(), mass.data(),
             aaLincsWarnFac(warnAngleDeg) };
}

// x + (y * z) with the product rounded first: stock adds precomputed products with atomicAdd (never an FMA).
AA_HD float aaAddProdNoFma(float x, float y, float z)
{
#ifdef __CUDA_ARCH__
    return __fadd_rn(x, __fmul_rn(y, z));
#else
    const volatile float p = y * z;
    return x + p;
#endif
}

AA_HD float aaNorm2(float3 a) { return a.x * a.x + a.y * a.y + a.z * a.z; }  // gmxDeviceNorm2 text

// One constraint's private LINCS state (a lane on the device, a loop index on the host).
struct AaLincsLane
{
    int    i = 0, j = 0, nCoupled = 0;
    float  len = 0.F, sqrtmu = 0.F, lagrangeScaled = 0.F;
    float3 rc  = { 0.F, 0.F, 0.F };
    int    cIdx[c_lincsMaxCoupled];
    float  A[c_lincsMaxCoupled];
};

AA_HD void aaLincsSetup(AaLincsLane& c, const AaLincsView& L, int k, const float* im, const float3* x0, float3 box,
                        float3 invBox)
{
    c.i                = L.consI[k];
    c.j                = L.consJ[k];
    c.len              = L.len[k];
    c.sqrtmu           = aaStockRsqrt(im[c.i] + im[c.j]);
    c.lagrangeScaled   = 0.F;
    const float3 dx    = aaPbcDxRect(x0[c.i], x0[c.j], box, invBox);
    const float  rlen  = aaStockRsqrt(dx.x * dx.x + dx.y * dx.y + dx.z * dx.z);
    c.rc               = make_float3(rlen * dx.x, rlen * dx.y, rlen * dx.z);
    const int b        = L.coupledStart[k];
    c.nCoupled         = L.coupledStart[k + 1] - b;
    for (int n = 0; n < c.nCoupled; ++n)
    {
        c.cIdx[n] = L.coupledIdx[b + n];
    }
}

AA_HD void aaLincsMatrix(AaLincsLane& c, const AaLincsView& L, int k, const float3* rcAll)
{
    const int b = L.coupledStart[k];
    for (int n = 0; n < c.nCoupled; ++n)
    {
        const float3 rc1 = rcAll[c.cIdx[n]];
        c.A[n]           = L.massFactor[b + n] * (c.rc.x * rc1.x + c.rc.y * rc1.y + c.rc.z * rc1.z);
    }
}

AA_HD float aaLincsRhs(const AaLincsLane& c, const float3* xp, float3 box, float3 invBox)
{
    const float3 dx = aaPbcDxRect(xp[c.i], xp[c.j], box, invBox);
    return c.sqrtmu * ((c.rc.x * dx.x + c.rc.y * dx.y + c.rc.z * dx.z) - c.len);
}

AA_HD float aaLincsMvb(const AaLincsLane& c, const float* rhs)
{
    float mvb = 0.0F;
    for (int n = 0; n < c.nCoupled; ++n)
    {
        mvb = mvb + c.A[n] * rhs[c.cIdx[n]];
    }
    return mvb;
}

// warn: stock calc_dist_iter's LINCS warning, dlen2 < wfac * len2 (a bond rotated past lincs-warnangle); the GPU
// kernel has no such check. The flag changes no arithmetic.
AA_HD float aaLincsProj(const AaLincsLane& c, const float3* xp, float3 box, float3 invBox, float warnFac, bool& warn)
{
    const float3 dx    = aaPbcDxRect(xp[c.i], xp[c.j], box, invBox);
    const float  len2  = c.len * c.len;
    const float  dlen2 = 2.0F * len2 - aaNorm2(dx);
    if (dlen2 < warnFac * len2)
    {
        warn = true;
    }
    return dlen2 > 0.0F ? c.sqrtmu * (c.len - dlen2 * aaStockRsqrt(dlen2)) : c.sqrtmu * c.len;
}

// Apply the per-constraint displacements t[c] (already rc * multiplier) to one atom in constraint order.
AA_HD float3 aaLincsGather(const AaLincsView& L, int a, float im, const float3* t, float3 xa)
{
    for (int k = L.atomConsStart[a]; k < L.atomConsStart[a + 1]; ++k)
    {
        const int    code = L.atomCons[k];
        const float3 tc   = t[(code > 0 ? code : -code) - 1];
        const float3 s    = code > 0 ? make_float3(-tc.x, -tc.y, -tc.z) : tc;  // atom 1: -tmp * im; atom 2: +tmp * im
        xa.x              = aaAddProdNoFma(xa.x, s.x, im);
        xa.y              = aaAddProdNoFma(xa.y, s.y, im);
        xa.z              = aaAddProdNoFma(xa.z, s.z, im);
    }
    return xa;
}

// Constraint virial terms of one constraint in SETTLE/LINCS thread order (xx, xy, xz, yy, yz, zz), float like stock.
AA_HD void aaLincsVirTerms(const AaLincsLane& c, float out[6])
{
    const float mult = c.len * c.lagrangeScaled;
    out[0]           = mult * c.rc.x * c.rc.x;
    out[1]           = mult * c.rc.x * c.rc.y;
    out[2]           = mult * c.rc.x * c.rc.z;
    out[3]           = mult * c.rc.y * c.rc.y;
    out[4]           = mult * c.rc.y * c.rc.z;
    out[5]           = mult * c.rc.z * c.rc.z;
}

// ------------------------------------------------------------------------------------------------ one star
#if defined(__CUDA_ARCH__)
#    define AA_STAR_UNROLL _Pragma("unroll")
#else
#    define AA_STAR_UNROLL
#endif

struct AaStar
{
    int   atom[1 + c_starMaxArms];  // centre, partners
    int   n;                        // arms
    int   flip;                     // bit k: the centre is atom 2 of constraint k
    float len[c_starMaxArms];
    float mu[c_starMaxArms];
};

AA_HD AaStar aaLoadStar(const AaLincsView& L, int s)
{
    const int4   a = L.starAtoms[s], b = L.starMore[s];
    const float4 l = L.starLen[s], m = L.starMu[s];
    return { { a.x, a.y, a.z, a.w, b.x }, b.y, b.z, { l.x, l.y, l.z, l.w }, { m.x, m.y, m.z, m.w } };
}

// LINCS of one star: positions x0 before and xp after the unconstrained update, velocities v, inverse masses im, each
// [0] = centre, [1 + k] = partner k. Statement for statement the reference functions above with arm k for constraint k
// (aaLincsSetup, Matrix, Rhs, Mvb, Proj, Gather), so x and v are those of aaSoluteStepHost bit for bit. Returns the
// number of arms that turned past lincs-warnangle; rc and lagrange feed the virial.
AA_HD int aaStarLincs(const AaStar& s, int order, int iter, float warnFac, float invdt, float3 box, float3 invBox,
                      const float3 (&x0)[1 + c_starMaxArms], float3 (&xp)[1 + c_starMaxArms],
                      float3 (&v)[1 + c_starMaxArms], const float (&im)[1 + c_starMaxArms],
                      float3 (&rc)[c_starMaxArms], float (&lagrange)[c_starMaxArms])
{
    float sqrtmu[c_starMaxArms], A[c_starMaxArms][c_starMaxArms], rhs[c_starMaxArms], sol[c_starMaxArms];
    int   warned = 0;
    const auto dxArm = [&](const float3 (&y)[1 + c_starMaxArms], int k) {  // atom 1 - atom 2 of constraint k
        return ((s.flip >> k) & 1) ? aaPbcDxRect(y[1 + k], y[0], box, invBox) : aaPbcDxRect(y[0], y[1 + k], box, invBox);
    };
    // displacement mult_k rc_k of every arm: atom 1 gets -t im, atom 2 gets +t im (centre in constraint order)
    const auto gather = [&](float3 (&y)[1 + c_starMaxArms], const float3 (&t)[c_starMaxArms]) {
        AA_STAR_UNROLL
        for (int k = 0; k < c_starMaxArms; ++k)
        {
            if (k < s.n)
            {
                const bool   flip = ((s.flip >> k) & 1) != 0;
                const float3 neg  = make_float3(-t[k].x, -t[k].y, -t[k].z);
                const float3 c = flip ? t[k] : neg, p = flip ? neg : t[k];
                y[0].x     = aaAddProdNoFma(y[0].x, c.x, im[0]);
                y[0].y     = aaAddProdNoFma(y[0].y, c.y, im[0]);
                y[0].z     = aaAddProdNoFma(y[0].z, c.z, im[0]);
                y[1 + k].x = aaAddProdNoFma(y[1 + k].x, p.x, im[1 + k]);
                y[1 + k].y = aaAddProdNoFma(y[1 + k].y, p.y, im[1 + k]);
                y[1 + k].z = aaAddProdNoFma(y[1 + k].z, p.z, im[1 + k]);
            }
        }
    };
    AA_STAR_UNROLL
    for (int k = 0; k < c_starMaxArms; ++k)
    {
        sqrtmu[k] = lagrange[k] = rhs[k] = sol[k] = 0.0F;
        rc[k]                                     = make_float3(0.F, 0.F, 0.F);
        if (k < s.n)
        {
            sqrtmu[k]         = aaStockRsqrt(im[0] + im[1 + k]);
            const float3 dx   = dxArm(x0, k);
            const float  rlen = aaStockRsqrt(dx.x * dx.x + dx.y * dx.y + dx.z * dx.z);
            rc[k]             = make_float3(rlen * dx.x, rlen * dx.y, rlen * dx.z);
        }
    }
    AA_STAR_UNROLL
    for (int k = 0; k < c_starMaxArms; ++k)
    {
        AA_STAR_UNROLL
        for (int l = 0; l < c_starMaxArms; ++l)
        {
            // stock's sign: minus when the centre has the same slot in both constraints
            const float sim    = (((s.flip >> k) ^ (s.flip >> l)) & 1) ? im[0] : -im[0];
            const float factor = sim * s.mu[k] * s.mu[l];
            A[k][l] = factor * (rc[k].x * rc[l].x + rc[k].y * rc[l].y + rc[k].z * rc[l].z);  // 0 for missing arms
        }
        if (k < s.n)
        {
            const float3 dx = dxArm(xp, k);
            rhs[k] = sol[k] = sqrtmu[k] * ((rc[k].x * dx.x + rc[k].y * dx.y + rc[k].z * dx.z) - s.len[k]);
        }
    }
    const auto expand = [&]() {
        for (int rec = 0; rec < order; ++rec)
        {
            float mvb[c_starMaxArms];
            AA_STAR_UNROLL
            for (int k = 0; k < c_starMaxArms; ++k)
            {
                mvb[k] = 0.0F;
                AA_STAR_UNROLL
                for (int l = 0; l < c_starMaxArms; ++l)
                {
                    if (l != k)
                    {
                        mvb[k] = mvb[k] + A[k][l] * rhs[l];
                    }
                }
            }
            AA_STAR_UNROLL
            for (int k = 0; k < c_starMaxArms; ++k)
            {
                rhs[k] = mvb[k];
                sol[k] = sol[k] + mvb[k];
            }
        }
    };
    const auto apply = [&]() {
        float3 t[c_starMaxArms];
        AA_STAR_UNROLL
        for (int k = 0; k < c_starMaxArms; ++k)
        {
            const float step = sqrtmu[k] * sol[k];
            lagrange[k]      = lagrange[k] + step;
            t[k]             = make_float3(rc[k].x * step, rc[k].y * step, rc[k].z * step);
        }
        gather(xp, t);
    };
    expand();
    apply();
    for (int it = 0; it < iter; ++it)
    {
        AA_STAR_UNROLL
        for (int k = 0; k < c_starMaxArms; ++k)
        {
            if (k < s.n)
            {
                const float3 dx    = dxArm(xp, k);
                const float  len2  = s.len[k] * s.len[k];
                const float  dlen2 = 2.0F * len2 - aaNorm2(dx);
                if (dlen2 < warnFac * len2)
                {
                    warned |= 1 << k;
                }
                rhs[k] = dlen2 > 0.0F ? sqrtmu[k] * (s.len[k] - dlen2 * aaStockRsqrt(dlen2)) : sqrtmu[k] * s.len[k];
                sol[k] = rhs[k];
            }
        }
        expand();
        apply();
    }
    float3 t[c_starMaxArms];
    AA_STAR_UNROLL
    for (int k = 0; k < c_starMaxArms; ++k)
    {
        t[k] = make_float3((rc[k].x * invdt) * lagrange[k], (rc[k].y * invdt) * lagrange[k],
                           (rc[k].z * invdt) * lagrange[k]);
    }
    gather(v, t);
    int nWarn = 0;
    AA_STAR_UNROLL
    for (int k = 0; k < c_starMaxArms; ++k)
    {
        nWarn += (warned >> k) & 1;
    }
    return nWarn;
}

// Constraint virial terms of a star in SETTLE/LINCS thread order (xx, xy, xz, yy, yz, zz), added in double.
AA_HD void aaStarVirial(const AaStar& s, const float3 (&rc)[c_starMaxArms], const float (&lagrange)[c_starMaxArms],
                        double (&sum)[6])
{
    AA_STAR_UNROLL
    for (int k = 0; k < c_starMaxArms; ++k)
    {
        const float mult = s.len[k] * lagrange[k];  // 0 for missing arms
        sum[0] += double(mult * rc[k].x * rc[k].x);
        sum[1] += double(mult * rc[k].x * rc[k].y);
        sum[2] += double(mult * rc[k].x * rc[k].z);
        sum[3] += double(mult * rc[k].y * rc[k].y);
        sum[4] += double(mult * rc[k].y * rc[k].z);
        sum[5] += double(mult * rc[k].z * rc[k].z);
    }
}

// Host reference of one solute step (tests and the CPU fallback): leap-frog, LINCS, velocity correction, virial.
// Returns the per-constraint mass-scaled multipliers; vir6abi gets the scaled constraint virial in ABI order;
// *warnings (if given) gains the constraints that raised the LINCS warning plus the atoms left non-finite.
inline std::vector<float> aaSoluteStepHost(const AaLincsView&        L,
                                           float                     dt,
                                           float                     invdt,
                                           float                     lambda,
                                           bool                      doTC,
                                           float3                    box,
                                           float3                    invBox,
                                           std::vector<float3>&      x,
                                           std::vector<float3>&      v,
                                           const std::vector<float3>& f,
                                           const std::vector<float>& im,
                                           double                    vir6abi[6],
                                           int*                      warnings = nullptr)
{
    const int           na = L.nAtoms, nc = L.nCons;
    std::vector<float3> x0 = x;
    for (int a = 0; a < na; ++a)
    {
        aaLeapFrogAtom(x[size_t(a)], v[size_t(a)], f[size_t(a)], im[size_t(a)], dt, lambda, doTC);
    }
    std::vector<AaLincsLane> lane(static_cast<size_t>(nc));
    std::vector<float3>      rcAll(static_cast<size_t>(nc)), t(static_cast<size_t>(nc));
    for (int k = 0; k < nc; ++k)
    {
        aaLincsSetup(lane[size_t(k)], L, k, im.data(), x0.data(), box, invBox);
        rcAll[size_t(k)] = lane[size_t(k)].rc;
    }
    for (int k = 0; k < nc; ++k)
    {
        aaLincsMatrix(lane[size_t(k)], L, k, rcAll.data());
    }
    std::vector<float> rhs[2] = { std::vector<float>(static_cast<size_t>(nc)), std::vector<float>(static_cast<size_t>(nc)) };
    std::vector<float> sol(static_cast<size_t>(nc));
    auto expand = [&]() {
        for (int rec = 0; rec < L.order; ++rec)
        {
            std::vector<float> mvb(static_cast<size_t>(nc));
            for (int k = 0; k < nc; ++k)
            {
                mvb[size_t(k)] = aaLincsMvb(lane[size_t(k)], rhs[rec % 2].data());
            }
            for (int k = 0; k < nc; ++k)
            {
                rhs[(rec + 1) % 2][size_t(k)] = mvb[size_t(k)];
                sol[size_t(k)]                = sol[size_t(k)] + mvb[size_t(k)];
            }
        }
    };
    auto applyPositions = [&](const std::vector<float>& mult) {
        for (int k = 0; k < nc; ++k)
        {
            const float3 rc = lane[size_t(k)].rc;
            t[size_t(k)]    = make_float3(rc.x * mult[size_t(k)], rc.y * mult[size_t(k)], rc.z * mult[size_t(k)]);
        }
        for (int a = 0; a < na; ++a)
        {
            x[size_t(a)] = aaLincsGather(L, a, im[size_t(a)], t.data(), x[size_t(a)]);
        }
    };
    for (int k = 0; k < nc; ++k)
    {
        sol[size_t(k)] = rhs[0][size_t(k)] = aaLincsRhs(lane[size_t(k)], x.data(), box, invBox);
    }
    expand();
    std::vector<float> step(static_cast<size_t>(nc));
    std::vector<char>  warned(static_cast<size_t>(nc), 0);
    for (int k = 0; k < nc; ++k)
    {
        lane[size_t(k)].lagrangeScaled = step[size_t(k)] = lane[size_t(k)].sqrtmu * sol[size_t(k)];
    }
    applyPositions(step);
    for (int it = 0; it < L.iter; ++it)
    {
        for (int k = 0; k < nc; ++k)
        {
            bool w = false;
            sol[size_t(k)] = rhs[0][size_t(k)] = aaLincsProj(lane[size_t(k)], x.data(), box, invBox, L.warnFac, w);
            warned[size_t(k)] = char(warned[size_t(k)] | (w ? 1 : 0));
        }
        expand();
        for (int k = 0; k < nc; ++k)
        {
            step[size_t(k)] = lane[size_t(k)].sqrtmu * sol[size_t(k)];
            lane[size_t(k)].lagrangeScaled += step[size_t(k)];
        }
        applyPositions(step);
    }
    std::vector<float> out(static_cast<size_t>(nc));
    for (int k = 0; k < nc; ++k)
    {
        const AaLincsLane& c = lane[size_t(k)];
        t[size_t(k)] = make_float3((c.rc.x * invdt) * c.lagrangeScaled, (c.rc.y * invdt) * c.lagrangeScaled,
                                   (c.rc.z * invdt) * c.lagrangeScaled);
        out[size_t(k)] = c.lagrangeScaled;
    }
    for (int a = 0; a < na; ++a)
    {
        v[size_t(a)] = aaLincsGather(L, a, im[size_t(a)], t.data(), v[size_t(a)]);
    }
    float  terms[6];
    double sum[6] = { 0, 0, 0, 0, 0, 0 };
    for (int k = 0; k < nc; ++k)
    {
        aaLincsVirTerms(lane[size_t(k)], terms);
        for (int m = 0; m < 6; ++m)
        {
            sum[m] += double(terms[m]);
        }
    }
    const double scale = double(0.5F / (dt * dt));
    vir6abi[0]         = scale * sum[0];
    vir6abi[1]         = scale * sum[3];
    vir6abi[2]         = scale * sum[5];
    vir6abi[3]         = scale * sum[1];
    vir6abi[4]         = scale * sum[2];
    vir6abi[5]         = scale * sum[4];
    if (warnings)
    {
        for (int k = 0; k < nc; ++k)
        {
            *warnings += warned[size_t(k)] ? 1 : 0;
        }
        for (int a = 0; a < na; ++a)
        {
            *warnings += (aaFinite3(x[size_t(a)]) && aaFinite3(v[size_t(a)])) ? 0 : 1;
        }
    }
    return out;
}

// The same step star by star, i.e. what the device does (tests): x, v and the virial of aaSoluteStepHost.
inline void aaSoluteStepStarsHost(const AaStarTable&         tab,
                                  int                        order,
                                  int                        iter,
                                  float                      warnFac,
                                  float                      dt,
                                  float                      invdt,
                                  float                      lambda,
                                  bool                       doTC,
                                  float3                     box,
                                  float3                     invBox,
                                  std::vector<float3>&       x,
                                  std::vector<float3>&       v,
                                  const std::vector<float3>& f,
                                  const std::vector<float>&  im,
                                  double                     vir6abi[6],
                                  int*                       warnings = nullptr)
{
    AaLincsView view{};
    view.nStars    = int(tab.atoms.size());
    view.starAtoms = tab.atoms.data();
    view.starMore  = tab.more.data();
    view.starLen   = tab.len.data();
    view.starMu    = tab.mu.data();
    double sum[6]  = { 0, 0, 0, 0, 0, 0 };
    for (int st = 0; st < view.nStars; ++st)
    {
        const AaStar s = aaLoadStar(view, st);
        float3       x0[1 + c_starMaxArms] = {}, xp[1 + c_starMaxArms] = {}, vs[1 + c_starMaxArms] = {};
        float3       rc[c_starMaxArms];
        float        ims[1 + c_starMaxArms] = {}, lagrange[c_starMaxArms];
        for (int a = 0; a <= s.n; ++a)
        {
            const size_t g = size_t(s.atom[a]);
            x0[a] = xp[a] = x[g];
            vs[a]         = v[g];
            ims[a]        = im[g];
            aaLeapFrogAtom(xp[a], vs[a], f[g], ims[a], dt, lambda, doTC);
        }
        const int w = aaStarLincs(s, order, iter, warnFac, invdt, box, invBox, x0, xp, vs, ims, rc, lagrange);
        aaStarVirial(s, rc, lagrange, sum);
        for (int a = 0; a <= s.n; ++a)
        {
            const size_t g = size_t(s.atom[a]);
            x[g]           = xp[a];
            v[g]           = vs[a];
            if (warnings)
            {
                *warnings += (aaFinite3(xp[a]) && aaFinite3(vs[a])) ? 0 : 1;
            }
        }
        if (warnings)
        {
            *warnings += w;
        }
    }
    const double scale = double(0.5F / (dt * dt));
    vir6abi[0]         = scale * sum[0];
    vir6abi[1]         = scale * sum[3];
    vir6abi[2]         = scale * sum[5];
    vir6abi[3]         = scale * sum[1];
    vir6abi[4]         = scale * sum[2];
    vir6abi[5]         = scale * sum[4];
}

// Relative deviation statistics of the constraints on positions x (stock cconerr): rms and max of |len_now/len - 1|.
inline void aaLincsDeviationHost(const AaLincsView& L, const std::vector<float3>& x, float3 box, float3 invBox,
                                 double* rms, double* maxDev)
{
    double ssd2 = 0.0, mx = 0.0;
    for (int k = 0; k < L.nCons; ++k)
    {
        const float3 dx  = aaPbcDxRect(x[size_t(L.consI[k])], x[size_t(L.consJ[k])], box, invBox);
        const float  r2  = aaNorm2(dx);
        const float  len = r2 * aaStockRsqrt(r2);
        const float  d   = std::fabs(len / L.len[k] - 1.0F);
        ssd2 += double(d) * double(d);
        mx = std::fmax(mx, double(d));
    }
    *rms    = L.nCons > 0 ? std::sqrt(ssd2 / L.nCons) : 0.0;
    *maxDev = mx;
}

#ifdef __CUDACC__
// ------------------------------------------------------------------------------------------- device (K6, M2)
#    define AA_LINCS_CHECK(call)                                                                          \
        do                                                                                               \
        {                                                                                                \
            const cudaError_t aaLincsErr_ = (call);                                                      \
            if (aaLincsErr_ != cudaSuccess)                                                              \
            {                                                                                            \
                throw std::runtime_error(std::string("lincs: ") + cudaGetErrorString(aaLincsErr_));     \
            }                                                                                            \
        } while (0)

// Device copy of the star table; upload is stream-ordered and synchronized (lab stream upload race).
struct AaLincsDevice
{
    AaLincsView        view{};  // the constraint arrays of the host reference stay null here
    std::vector<void*> owned;

    template<typename T>
    const T* put(const std::vector<T>& h, cudaStream_t s)
    {
        void*        d     = nullptr;
        const size_t bytes = (h.empty() ? 1 : h.size()) * sizeof(T);
        AA_LINCS_CHECK(cudaMalloc(&d, bytes));
        owned.push_back(d);
        if (!h.empty())
        {
            AA_LINCS_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice, s));
        }
        return static_cast<const T*>(d);
    }

    void upload(const AaLincsTopology& t, const std::vector<float>& mass, int order, int iter, float warnAngleDeg,
                cudaStream_t s)
    {
        if (int(mass.size()) != t.nAtoms || order < 1 || iter < 0)
        {
            throw std::runtime_error("lincs: device upload needs one mass per solute atom, order >= 1, iter >= 0");
        }
        const AaStarTable tab = aaBuildStarTable(t);  // throws for anything but h-bonds stars
        destroy();
        view.nCons     = t.nCons;
        view.nAtoms    = t.nAtoms;
        view.order     = order;
        view.iter      = iter;
        view.warnFac   = aaLincsWarnFac(warnAngleDeg);
        view.mass      = put(mass, s);
        view.nStars    = int(tab.atoms.size());
        view.starAtoms = put(tab.atoms, s);
        view.starMore  = put(tab.more, s);
        view.starLen   = put(tab.len, s);
        view.starMu    = put(tab.mu, s);
        AA_LINCS_CHECK(cudaStreamSynchronize(s));
    }

    void destroy()
    {
        for (void* p : owned)
        {
            cudaFree(p);
        }
        owned.clear();
        view = AaLincsView{};
    }
};

constexpr int c_lincsThreads = 32;

// Passes of the split time step (SOLIS, notes/AA_V2_PME_RESPA_CONTRACT.md section 6)
constexpr int c_solutePassFull   = 0;  // force fNb + wPme fPme; writes everything, constraint virial on calcVir steps
constexpr int c_solutePassVirial = 1;  // force fNb + fPme; adds the constraint virial, writes nothing else
constexpr int c_solutePassUpdate = 2;  // force fNb + wPme fPme; writes everything except the virial

// One solute step, one thread per star or free atom: leap-frog (lambda on doTC steps), LINCS, velocity correction from
// the multipliers; on calcVir steps the scaled constraint virial (ABI order) and on needKE steps the half-step KE +
// momentum go to the same accumulators as the water kernel. Runs beside aaWaterUpdateSettleKernel (disjoint atoms);
// both must finish before aaCommitKineticKernel. aaSoluteStepHost is the oracle.
// The body is shared by the general kernel (Plain false: flags from the table) and the M5 plain kernel (Plain true: the
// plain-step flags, all zero, as constants, so neither the table nor cs->currentStep nor cs->lambda is read and the KE /
// virial code is dead).
// st: the star of this thread, none from L.nStars on. first: one thread of the launch, which has room for `capacity` stars.
// mesh: the mesh forces of the star's atoms, if the caller has just gathered them (aa_v2_finish.cuh); else S.fPme is read.
template<bool Plain, bool IncStep>
__device__ __forceinline__ void aaSoluteUpdateLincsBody(const int st,
                                                        const bool first,
                                                        const size_t capacity,
                                                        AaSoluteArrays S,
                                                        const AaLincsView L,
                                                        const float dt,
                                                        const float invdt,
                                                        const AaBoxState* __restrict__ d_box,
                                                        const AaStepFlags* __restrict__ d_flags,
                                                        const int64_t initStep,
                                                        gmx5x::CouplingState* __restrict__ cs,
                                                        AaAccumulators* __restrict__ acc,
                                                        const int zeroNb,
                                                        const float wPme,
                                                        const int pass,
                                                        const float3* mesh = nullptr)
{
    constexpr int     nAt   = 1 + c_starMaxArms;
    const AaStepFlags fl    = Plain ? AaStepFlags{} : aaFlagsNow(d_flags, cs, initStep);
    const bool        write = pass != c_solutePassVirial;
    const bool        doVir = fl.calcVir && pass != c_solutePassUpdate;
    const bool        doKE  = fl.needKE && write;
    if (!write && !doVir)
    {
        return;  // the same decision in every thread
    }
    if (first && capacity < size_t(L.nStars))
    {
        atomicOr(&acc->overflowFlags, int(kFlagListOverflow));  // launched with too few blocks: atoms would stand still
    }
    double red[16];
#pragma unroll
    for (int k = 0; k < 16; ++k)
    {
        red[k] = 0.0;
    }
    if (st < L.nStars)
    {
        const AaStar s      = aaLoadStar(L, st);
        const float  lambda = fl.doTC ? cs->lambda[0] : 1.0f;
        const float  w      = write ? wPme : 1.0F;
        const float3 box    = d_box->box;
        const float3 invBox = d_box->invBox;
        float3       x0[nAt], xp[nAt], v[nAt], f[nAt];
        float        im[nAt], q[nAt];
#pragma unroll
        for (int a = 0; a < nAt; ++a)
        {
            x0[a] = v[a] = f[a] = make_float3(0.f, 0.f, 0.f);
            im[a] = q[a] = 0.f;
            if (a <= s.n)
            {
                const int    g  = s.atom[a];
                const float4 xq = S.xq[g], vm = S.vm[g];
                f[a] = mesh ? aaKickForce(S.fNb[g], make_float4(mesh[a].x, mesh[a].y, mesh[a].z, 0.f), w)
                            : aaLoadKick(S.fNb, S.fPme, g, w);  // fNb + w fPme, as for the water
                x0[a]           = aaXyz(xq);
                q[a]            = xq.w;
                v[a]            = aaXyz(vm);
                im[a]           = vm.w;
            }
        }
#pragma unroll
        for (int a = 0; a < nAt; ++a)
        {
            xp[a] = x0[a];
            if (a <= s.n)
            {
                if (zeroNb && write)
                {
                    S.fNb[s.atom[a]] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
                aaLeapFrogAtom(xp[a], v[a], f[a], im[a], dt, lambda, fl.doTC != 0);
            }
        }
        float3    rc[c_starMaxArms];
        float     lagrange[c_starMaxArms];
        const int nWarn = aaStarLincs(s, L.order, L.iter, L.warnFac, invdt, box, invBox, x0, xp, v, im, rc, lagrange);
        if (write)
        {
            int bad = 0;
#pragma unroll
            for (int a = 0; a < nAt; ++a)
            {
                if (a <= s.n)
                {
                    const int g = s.atom[a];
                    bad += (aaFinite3(xp[a]) && aaFinite3(v[a])) ? 0 : 1;
                    S.xq[g] = make_float4(xp[a].x, xp[a].y, xp[a].z, q[a]);  // keep the charge
                    S.vm[g] = make_float4(v[a].x, v[a].y, v[a].z, im[a]);    // keep invMass
                    if (doKE)
                    {
                        aaAddKinetic(red, v[a], double(L.mass[g]), fl.stopCM != 0);
                    }
                }
            }
            // sticky G1 constraint_warnings: constraints past lincs-warnangle + non-finite atoms (as aaSoluteStepHost)
            if (nWarn + bad)
            {
                atomicAdd(&acc->constraintWarnings, nWarn + bad);
            }
            if (bad)
            {
                aaRaiseNonFinite(acc);  // LYRA 1617 sec 5.6: a non-finite solute x or v also raises kFlagNonFinite
            }
        }
        if (doVir)
        {
            double sum[6] = { 0, 0, 0, 0, 0, 0 };
            aaStarVirial(s, rc, lagrange, sum);
            const double scale = double(0.5F / (dt * dt));  // stock's float scaleFactor
            red[10]            = scale * sum[0];
            red[11]            = scale * sum[3];
            red[12]            = scale * sum[5];
            red[13]            = scale * sum[1];
            red[14]            = scale * sum[2];
            red[15]            = scale * sum[4];
        }
    }
    if (doKE || doVir)  // the same in every thread
    {
        aaBlockReduce<16, c_lincsThreads>(red, [&](int k, double t) {
            if (k < 6)
            {
                aaAtomicAddDouble(&cs->ekinAccum[0][k], t);
            }
            else if (k < 10)
            {
                aaAtomicAddDouble(&cs->vcmAccum[k - 6], t);
            }
            else
            {
                aaAtomicAddDouble(&acc->virialConstraint[k - 10], t);
            }
        });
    }
    if (IncStep && first)
    {
        aaAdvancePlainStep(cs, wPme, acc);  // step counter, fused into the last kernel of a plain step
    }
}

// Start these two only through launchSoluteUpdate / launchSoluteUpdatePlain, which choose the number of blocks.
__global__ void __launch_bounds__(c_lincsThreads)
        aaSoluteUpdateLincsKernel(AaSoluteArrays S,
                                  const AaLincsView L,
                                  const float dt,
                                  const float invdt,
                                  const AaBoxState* __restrict__ d_box,
                                  const AaStepFlags* __restrict__ d_flags,
                                  const int64_t initStep,
                                  gmx5x::CouplingState* __restrict__ cs,
                                  AaAccumulators* __restrict__ acc,
                                  const int zeroNb,
                                  const float wPme = 1.0F,
                                  const int pass = c_solutePassFull)
{
    aaSoluteUpdateLincsBody<false, false>(blockIdx.x * c_lincsThreads + threadIdx.x, blockIdx.x == 0 && threadIdx.x == 0,
                                          size_t(gridDim.x) * size_t(c_lincsThreads), S, L, dt, invdt, d_box, d_flags,
                                          initStep, cs, acc, zeroNb, wPme, pass);
}

// M5 Pillar 1 (VERA 0910 / NOVA 0911): the solute update on plain steps only (AaMdIntegrator::plainStepOk), bitwise
// identical to aaSoluteUpdateLincsKernel there; zeroes the solute fNb (K2_SW / K2_SS / K4 accumulate into it).
// IncStep: it advances the step counter (the last kernel of the plain step; concurrent with the water plain kernel,
// which does not read the counter).
template<bool IncStep>
__global__ void __launch_bounds__(c_lincsThreads)
        aaSoluteUpdateLincsPlainKernel(AaSoluteArrays S,
                                       const AaLincsView L,
                                       const float dt,
                                       const float invdt,
                                       const AaBoxState* __restrict__ d_box,
                                       gmx5x::CouplingState* __restrict__ cs,
                                       AaAccumulators* __restrict__ acc,
                                       const float wPme = 1.0F)
{
    aaSoluteUpdateLincsBody<true, IncStep>(blockIdx.x * c_lincsThreads + threadIdx.x, blockIdx.x == 0 && threadIdx.x == 0,
                                           size_t(gridDim.x) * size_t(c_lincsThreads), S, L, dt, invdt, d_box, nullptr, 0,
                                           cs, acc, 1, wPme, c_solutePassFull);
}

inline int aaSoluteUpdateBlocks(const AaLincsDevice& L)
{
    if (L.view.nStars <= 0)
    {
        throw std::runtime_error("lincs: solute update without an uploaded star table (AaLincsDevice::upload first)");
    }
    return (L.view.nStars - 1) / c_lincsThreads + 1;
}

inline void launchSoluteUpdate(const AaSoluteArrays&  S,
                               const AaLincsDevice&   L,
                               float                  dt,
                               float                  invdt,
                               const AaBoxState*      d_box,
                               const AaStepFlags*     d_flags,
                               int64_t                initStep,
                               gmx5x::CouplingState*  cs,
                               AaAccumulators*        acc,
                               cudaStream_t           stream,
                               int                    zeroNb = 1,
                               float                  wPme   = 1.0F,
                               int                    pass   = c_solutePassFull)
{
    if (S.nSolute > 0)
    {
        aaSoluteUpdateLincsKernel<<<aaSoluteUpdateBlocks(L), c_lincsThreads, 0, stream>>>(
                S, L.view, dt, invdt, d_box, d_flags, initStep, cs, acc, zeroNb, wPme, pass);
    }
}

template<bool IncStep>
inline void launchSoluteUpdatePlain(const AaSoluteArrays& S,
                                    const AaLincsDevice&  L,
                                    float                 dt,
                                    float                 invdt,
                                    const AaBoxState*     d_box,
                                    gmx5x::CouplingState* cs,
                                    AaAccumulators*       acc,
                                    cudaStream_t          stream,
                                    float                 wPme = 1.0F)
{
    if (S.nSolute > 0)
    {
        aaSoluteUpdateLincsPlainKernel<IncStep><<<aaSoluteUpdateBlocks(L), c_lincsThreads, 0, stream>>>(
                S, L.view, dt, invdt, d_box, cs, acc, wPme);
    }
}
#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_LINCS_CUH
