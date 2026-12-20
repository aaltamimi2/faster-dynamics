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
    const float* mass;     // topology masses (float), for KE and momentum
    float        warnFac;  // cos^2(lincs-warnangle), see aaLincsWarnFac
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

// Device copy of the topology; upload is stream-ordered and synchronized (lab stream upload race).
struct AaLincsDevice
{
    AaLincsView        view{};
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
        destroy();
        view = { t.nCons,          t.nAtoms,          order,
                 iter,             put(t.consI, s),   put(t.consJ, s),
                 put(t.len, s),    put(t.coupledStart, s), put(t.coupledIdx, s),
                 put(t.massFactor, s), put(t.atomConsStart, s), put(t.atomCons, s),
                 put(mass, s),       aaLincsWarnFac(warnAngleDeg) };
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

// One solute step on one warp (launch <<<1, 32>>>): leap-frog of every solute atom (f = fNb + fPme, lambda on doTC
// steps), LINCS (lane k = constraint k; every per-constraint and per-atom expression is the host reference's
// function, so aaSoluteStepHost is the oracle), velocity correction from the multipliers; on calcVir steps the
// scaled constraint virial (lane-0 double sums in constraint order, ABI order) and on needKE steps the half-step
// KE + momentum go to the same accumulators as the water kernel. Runs beside aaWaterUpdateSettleKernel (disjoint
// atoms); both must finish before aaCommitKineticKernel.
// The kernel body, shared by the general kernel (Plain false: flags from the table) and the M5 plain kernel (Plain
// true: the plain-step flags, all zero, as constants, so neither the table nor cs->currentStep nor cs->lambda is read
// and the KE / virial code is dead; the per-atom and per-constraint arithmetic is the same code).
template<bool Plain, bool IncStep>
__device__ __forceinline__ void aaSoluteUpdateLincsBody(AaSoluteArrays S,
                                                        const AaLincsView L,
                                                        const float dt,
                                                        const float invdt,
                                                        const AaBoxState* __restrict__ d_box,
                                                        const AaStepFlags* __restrict__ d_flags,
                                                        const int64_t initStep,
                                                        gmx5x::CouplingState* __restrict__ cs,
                                                        AaAccumulators* __restrict__ acc,
                                                        const int zeroNb)
{
    __shared__ float3 sx0[c_lincsMaxAtoms];
    __shared__ float3 sxp[c_lincsMaxAtoms];
    __shared__ float3 sv[c_lincsMaxAtoms];
    __shared__ float  sim[c_lincsMaxAtoms];
    __shared__ float3 src[c_lincsMaxCons];
    __shared__ float3 st[c_lincsMaxCons];
    __shared__ float  srhs[2][c_lincsMaxCons];
    __shared__ float  svir[c_lincsMaxCons][6];

    const AaStepFlags fl     = Plain ? AaStepFlags{} : aaFlagsNow(d_flags, cs, initStep);
    const float       lambda = fl.doTC ? cs->lambda[0] : 1.0f;
    const int         lane   = threadIdx.x;
    const float3      box    = d_box->box;
    const float3      invBox = d_box->invBox;

    for (int a = lane; a < L.nAtoms; a += c_lincsThreads)
    {
        const float4 xq = S.xq[a], vm = S.vm[a];
        float3       x = aaXyz(xq), v = aaXyz(vm);
        const float3 f = aaAdd(aaXyz(S.fNb[a]), aaXyz(S.fPme[a]));
        if (zeroNb)
        {
            S.fNb[a] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        sx0[a] = x;
        sim[a] = vm.w;
        aaLeapFrogAtom(x, v, f, vm.w, dt, lambda, fl.doTC != 0);
        sxp[a] = x;
        sv[a]  = v;
    }
    __syncwarp();

    const bool  on = lane < L.nCons;
    AaLincsLane c;
    float       sol  = 0.0F;
    bool        warn = false;
    if (on)
    {
        aaLincsSetup(c, L, lane, sim, sx0, box, invBox);
        src[lane] = c.rc;
    }
    __syncwarp();
    if (on)
    {
        aaLincsMatrix(c, L, lane, src);
        sol             = aaLincsRhs(c, sxp, box, invBox);
        srhs[0][lane]   = sol;
    }
    __syncwarp();

    auto expand = [&]() {
        for (int rec = 0; rec < L.order; ++rec)
        {
            const float mvb = on ? aaLincsMvb(c, srhs[rec % 2]) : 0.0F;
            __syncwarp();
            if (on)
            {
                srhs[(rec + 1) % 2][lane] = mvb;
                sol                       = sol + mvb;
            }
            __syncwarp();
        }
    };
    auto apply = [&](float step) {
        if (on)
        {
            st[lane] = make_float3(c.rc.x * step, c.rc.y * step, c.rc.z * step);
        }
        __syncwarp();
        for (int a = lane; a < L.nAtoms; a += c_lincsThreads)
        {
            sxp[a] = aaLincsGather(L, a, sim[a], st, sxp[a]);
        }
        __syncwarp();
    };

    expand();
    float step = on ? c.sqrtmu * sol : 0.0F;
    if (on)
    {
        c.lagrangeScaled = step;
    }
    apply(step);
    for (int it = 0; it < L.iter; ++it)
    {
        if (on)
        {
            sol           = aaLincsProj(c, sxp, box, invBox, L.warnFac, warn);
            srhs[0][lane] = sol;
        }
        __syncwarp();
        expand();
        step = on ? c.sqrtmu * sol : 0.0F;
        if (on)
        {
            c.lagrangeScaled += step;
        }
        apply(step);
    }

    if (on)
    {
        st[lane] = make_float3((c.rc.x * invdt) * c.lagrangeScaled, (c.rc.y * invdt) * c.lagrangeScaled,
                               (c.rc.z * invdt) * c.lagrangeScaled);
    }
    __syncwarp();
    double red[16];
#pragma unroll
    for (int k = 0; k < 16; ++k)
    {
        red[k] = 0.0;
    }
    int bad = 0;
    for (int a = lane; a < L.nAtoms; a += c_lincsThreads)
    {
        const float3 v = aaLincsGather(L, a, sim[a], st, sv[a]);
        const float3 x = sxp[a];
        bad += (aaFinite3(x) && aaFinite3(v)) ? 0 : 1;
        S.xq[a]        = make_float4(x.x, x.y, x.z, S.xq[a].w);  // keep the charge
        S.vm[a]        = make_float4(v.x, v.y, v.z, sim[a]);     // keep invMass
        if (fl.needKE)
        {
            aaAddKinetic(red, v, double(L.mass[a]), fl.stopCM != 0);
        }
    }
    // sticky G1 constraint_warnings: constraints past lincs-warnangle + non-finite atoms (as aaSoluteStepHost)
    const unsigned warnMask = __ballot_sync(0xffffffffu, on && warn);
    if (bad)
    {
        atomicAdd(&acc->constraintWarnings, bad);
        aaRaiseNonFinite(acc);  // LYRA 1617 sec 5.6: a non-finite solute x or v also raises kFlagNonFinite
    }
    if (lane == 0 && warnMask)
    {
        atomicAdd(&acc->constraintWarnings, __popc(warnMask));
    }
    if (fl.calcVir)
    {
        if (on)
        {
            float t[6];
            aaLincsVirTerms(c, t);
#pragma unroll
            for (int m = 0; m < 6; ++m)
            {
                svir[lane][m] = t[m];
            }
        }
        __syncwarp();
        if (lane == 0)
        {
            double sum[6] = { 0, 0, 0, 0, 0, 0 };
            for (int k = 0; k < L.nCons; ++k)
            {
#pragma unroll
                for (int m = 0; m < 6; ++m)
                {
                    sum[m] += double(svir[k][m]);
                }
            }
            const double scale = double(0.5F / (dt * dt));  // stock's float scaleFactor
            red[10]            = scale * sum[0];
            red[11]            = scale * sum[3];
            red[12]            = scale * sum[5];
            red[13]            = scale * sum[1];
            red[14]            = scale * sum[2];
            red[15]            = scale * sum[4];
        }
    }
    if (fl.needKE || fl.calcVir)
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
    if (IncStep && lane == 0)
    {
        cs->currentStep += 1;  // advanceStepKernel, fused into the last kernel of a plain step
    }
}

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
                                  const int zeroNb)
{
    aaSoluteUpdateLincsBody<false, false>(S, L, dt, invdt, d_box, d_flags, initStep, cs, acc, zeroNb);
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
                                       AaAccumulators* __restrict__ acc)
{
    aaSoluteUpdateLincsBody<true, IncStep>(S, L, dt, invdt, d_box, nullptr, 0, cs, acc, 1);
}
#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_LINCS_CUH
