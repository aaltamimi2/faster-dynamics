// K6 (VERA 0.3): solute leap-frog + LINCS for the DDAO h-bond constraints, a stock lincs_gpu mirror on one warp
// (one lane per constraint, <= 32 constraints; DDAO has 22 and no triangles).
// Stock references (upstream 05a553da8a, read-only extracts): mdlib/lincs_gpu_internal.cu (lincsKernel),
// mdlib/lincs_gpu.cpp (mass factors, coupling order), LYRA's checklist inbox/vera/20261220_0151 section D.
//   directions  rc = rsqrtf(|dx|^2) dx, dx = pbcDxAiuc(x0_i, x0_j) from the pre-update positions
//   matrix      A[c,c1] = massFactor * (rc . rc1); massFactor = (-/+ sign) im_center sqrtmu1 sqrtmu2 (host, float)
//   rhs         sol = sqrtmu ((rc . dx') - len), dx' from the unconstrained positions; sqrtmu = rsqrt(im_i + im_j)
//   expansion   lincs-order recursions mvb = mvb + A rhs[c1] (coupling order), ping-pong buffers, sol += mvb
//   update      xp_i -= rc (sqrtmu sol) im_i, xp_j += ...   (stock: float atomicAdd, any order; here: constraint
//               order per atom, product rounded before the sum exactly like an atomicAdd of a precomputed value)
//   iteration   dlen2 = 2 len^2 - |dx|^2; proj = sqrtmu (len - dlen2 rsqrt(dlen2)) or sqrtmu len; same expansion
//   velocities  v_i -= (rc invdt) lagrangeScaled im_i (from the multiplier, not dx/dt)
//   virial      mult = len lagrangeScaled; mult rc_a rc_b, scaled by stock's float 0.5F/(dt*dt)
//   rmsd        cconerr on the final positions: d = |len_now / len - 1| (G0 C1, G1 T4: stock -update gpu reports 0)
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

constexpr int c_lincsMaxCons    = 32;   // one warp, one lane per constraint
constexpr int c_lincsMaxCoupled = 8;    // per constraint (DDAO: <= 2)
constexpr int c_lincsMaxAtoms   = 256;  // shared-memory staging of the solute (DDAO: 35)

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
    if (n > c_lincsMaxCons || nAtoms > c_lincsMaxAtoms)
    {
        throw std::runtime_error("lincs: one-warp LINCS takes <= 32 constraints and <= 256 solute atoms");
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

// Pointer view of the topology (host vectors or device copies).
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
    const float* mass;  // topology masses (float), for KE and momentum
};

inline AaLincsView aaLincsHostView(const AaLincsTopology& t, const std::vector<float>& mass, int order = 4, int iter = 1)
{
    return { t.nCons,           t.nAtoms,          order,          iter,
             t.consI.data(),    t.consJ.data(),    t.len.data(),   t.coupledStart.data(),
             t.coupledIdx.data(), t.massFactor.data(), t.atomConsStart.data(), t.atomCons.data(), mass.data() };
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

AA_HD float aaLincsProj(const AaLincsLane& c, const float3* xp, float3 box, float3 invBox)
{
    const float3 dx    = aaPbcDxRect(xp[c.i], xp[c.j], box, invBox);
    const float  len2  = c.len * c.len;
    const float  dlen2 = 2.0F * len2 - aaNorm2(dx);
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

// Host reference of one solute step (tests and the CPU fallback): leap-frog, LINCS, velocity correction, virial.
// Returns the per-constraint mass-scaled multipliers; vir6abi gets the scaled constraint virial in ABI order.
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
                                           double                    vir6abi[6])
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
    for (int k = 0; k < nc; ++k)
    {
        lane[size_t(k)].lagrangeScaled = step[size_t(k)] = lane[size_t(k)].sqrtmu * sol[size_t(k)];
    }
    applyPositions(step);
    for (int it = 0; it < L.iter; ++it)
    {
        for (int k = 0; k < nc; ++k)
        {
            sol[size_t(k)] = rhs[0][size_t(k)] = aaLincsProj(lane[size_t(k)], x.data(), box, invBox);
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
    return out;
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

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_LINCS_CUH
