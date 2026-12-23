// VERA (0.3) K6 LINCS device test v2 (LYRA 0657 §5), VM only: the device step is compared with an algorithm-matched
// FP64 replay of the same step, never with the exact constraint solution (the truncation of order 4 + 1 iteration
// cancels; only rounding remains). v1 (aa_lincs_device_test.cu) stays the tight device-vs-host-mirror test.
//
// Replay: the same float32 inputs (x, v, f, invMass, lambda, dt), LINCS order 4 with 1 iteration, lambda before the
// kick (stock coupling order), leap-frog in double, v from the multipliers, virial 0.5/dt^2 (ABI order).
//   (R) per KE component m: |KE_dev[m] - KE_64(v_dev)[m]| <= gamma_{n+2} * sum_a |t_a,m|, gamma_k = k u64/(1 - k u64),
//       KE_64 summed with exact products and compensated summation (its own error stays inside the +2).
//   (A) q in {x', v', Xi}: e_dev(q) <= max(4 e_hostfloat(q), floor(q)), e = max over atoms/components vs the replay;
//       u = ULP32(max|x'|) of the case, floor(x') = (2 c_max + 2) u, floor(v') = floor(x') invdt,
//       floor(Xi) = 1/2 invdt^2 floor(x') sqrt(sum_c (m_red,c b_c)^2).
//   KE accuracy (KE_dev - KE_64(v_64)) is descriptive: given (R) it is the image of the v' errors (A) checks.
// Negative controls; each must exceed its limit by >= 2x, else v2 is not of record (LYRA: tighten the floors first):
//   N-a one constraint length x (1 + 1e-3) in the device table only: x', v' and Xi FAIL;
//   N-b the doTC case with lambda forced to 1 on the device: x' and v' FAIL;
//   N-c the KE reduction skipping one constrained atom (emulated on the host from the device's own terms): (R) FAILs.
// Output: one JSON line per case and per control, then a summary line. Exit 0 iff every case passes and v2 is of
// record; 1 otherwise; 3 on a CUDA error.
//
// Device build (VM, as the suites): nvcc -std=c++17 -O3 -arch=sm_89 -Isrc src/tests/aa_lincs_fp64_device_test.cu -o ..
// Host emulation (offline, CPU only): g++ -std=c++17 -O2 -x c++ -DAA_LINCS_V2_HOST_EMU <this file> -o ..
//   The "device" is then aaSoluteStepHost, so the positive cases pass trivially; the controls are real checks of the
//   limits. Every JSON line says which backend produced it.
// Replay mode (either build, host only): `--replay` reads the aa_lincs_host_test.cpp stdin format and prints the
// replay; test_aa_lincs_fp64.py compares it with LYRA's lincs_gmx and constraint virial.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "../aa_lincs.cuh"

#if defined(AA_LINCS_V2_HOST_EMU)
#    define AA_V2_BACKEND "host-emulation"
#elif defined(__CUDACC__)
#    define AA_V2_BACKEND "device"
#else
#    error "build with nvcc (device) or define AA_LINCS_V2_HOST_EMU (host emulation)"
#endif

using namespace gmx5x::aa;

namespace
{
// ------------------------------------------------------------------------------------------------ FP64 replay
struct D3
{
    double x = 0.0, y = 0.0, z = 0.0;
};
D3     d3(float3 a) { return { double(a.x), double(a.y), double(a.z) }; }
double dot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Minimum image in double for a rectangular box (bond vectors are far from half a box, so the shift is unique).
D3 pbc64(D3 a, D3 b, const double L[3])
{
    D3 d{ a.x - b.x, a.y - b.y, a.z - b.z };
    d.z -= L[2] * std::nearbyint(d.z / L[2]);
    d.y -= L[1] * std::nearbyint(d.y / L[1]);
    d.x -= L[0] * std::nearbyint(d.x / L[0]);
    return d;
}

struct Replay64
{
    std::vector<D3>     xu, x, v;   // unconstrained positions, x', v'
    std::vector<double> lagrange;   // mass-scaled multipliers, both stages summed (stock mlambda)
    double              vir[6] = { 0, 0, 0, 0, 0, 0 };  // ABI order xx yy zz xy xz yz, scaled 0.5/dt^2
};

// The atom constraints k and c share (the topology refuses triangles, so there is exactly one).
int sharedAtom(const AaLincsTopology& t, int k, int c)
{
    const int a = t.consI[size_t(k)];
    return (a == t.consI[size_t(c)] || a == t.consJ[size_t(c)]) ? a : t.consJ[size_t(k)];
}

Replay64 replay64(const AaLincsTopology&     t,
                  const std::vector<float3>& x,
                  const std::vector<float3>& v,
                  const std::vector<float3>& f,
                  const std::vector<float>&  im,
                  float                      lambda,
                  bool                       doTC,
                  float                      dt,
                  const double               L[3],
                  int                        order,
                  int                        iter)
{
    const int    na = t.nAtoms, nc = t.nCons;
    const double h = double(dt), invdt = 1.0 / h;
    Replay64     r;
    std::vector<D3> x0(static_cast<size_t>(na)), xp(static_cast<size_t>(na)), vu(static_cast<size_t>(na));
    for (int a = 0; a < na; ++a)
    {
        const double ima = double(im[size_t(a)]);
        D3           vv  = d3(v[size_t(a)]);
        if (doTC)
        {
            vv = { double(lambda) * vv.x, double(lambda) * vv.y, double(lambda) * vv.z };
        }
        const D3 fa = d3(f[size_t(a)]);
        vv          = { vv.x + fa.x * ima * h, vv.y + fa.y * ima * h, vv.z + fa.z * ima * h };
        x0[size_t(a)] = d3(x[size_t(a)]);
        xp[size_t(a)] = { x0[size_t(a)].x + vv.x * h, x0[size_t(a)].y + vv.y * h, x0[size_t(a)].z + vv.z * h };
        vu[size_t(a)] = vv;
    }
    r.xu = xp;
    std::vector<D3>     rc(static_cast<size_t>(nc));
    std::vector<double> sqrtmu(static_cast<size_t>(nc)), len(static_cast<size_t>(nc));
    for (int k = 0; k < nc; ++k)
    {
        const int i = t.consI[size_t(k)], j = t.consJ[size_t(k)];
        sqrtmu[size_t(k)] = 1.0 / std::sqrt(double(im[size_t(i)]) + double(im[size_t(j)]));
        const D3     d    = pbc64(x0[size_t(i)], x0[size_t(j)], L);
        const double n    = std::sqrt(dot(d, d));
        rc[size_t(k)]     = { d.x / n, d.y / n, d.z / n };
        len[size_t(k)]    = double(t.len[size_t(k)]);
    }
    // coupling coefficients in double: the sign of stock's float mass factor, the magnitude recomputed
    std::vector<double> A(t.coupledIdx.size());
    for (int k = 0; k < nc; ++k)
    {
        for (int n = t.coupledStart[size_t(k)]; n < t.coupledStart[size_t(k) + 1]; ++n)
        {
            const int    c   = t.coupledIdx[size_t(n)];
            const float  mf  = t.massFactor[size_t(n)];
            const double mag = double(im[size_t(sharedAtom(t, k, c))]) * sqrtmu[size_t(k)] * sqrtmu[size_t(c)];
            if (!(std::fabs(std::fabs(double(mf)) - mag) <= 1e-6 * mag))
            {
                std::printf("{\"error\": \"replay mass factor %d/%d disagrees with the topology\"}\n", k, c);
                std::exit(2);
            }
            A[size_t(n)] = (mf < 0.0F ? -mag : mag) * dot(rc[size_t(k)], rc[size_t(c)]);
        }
    }
    auto expand = [&](std::vector<double>& sol) {
        std::vector<double> cur = sol, nxt(static_cast<size_t>(nc));
        for (int rec = 0; rec < order; ++rec)
        {
            for (int k = 0; k < nc; ++k)
            {
                double m = 0.0;
                for (int n = t.coupledStart[size_t(k)]; n < t.coupledStart[size_t(k) + 1]; ++n)
                {
                    m += A[size_t(n)] * cur[size_t(t.coupledIdx[size_t(n)])];
                }
                nxt[size_t(k)] = m;
            }
            for (int k = 0; k < nc; ++k)
            {
                sol[size_t(k)] += nxt[size_t(k)];
            }
            cur.swap(nxt);
        }
    };
    auto gather = [&](std::vector<D3>& y, const std::vector<double>& s) {  // y_a += -/+ rc_c s_c im_a (atom 1 / 2)
        for (int a = 0; a < na; ++a)
        {
            const double ima = double(im[size_t(a)]);
            for (int kk = t.atomConsStart[size_t(a)]; kk < t.atomConsStart[size_t(a) + 1]; ++kk)
            {
                const int    code = t.atomCons[size_t(kk)];
                const int    c    = (code > 0 ? code : -code) - 1;
                const double g    = (code > 0 ? -1.0 : 1.0) * s[size_t(c)] * ima;
                y[size_t(a)].x += rc[size_t(c)].x * g;
                y[size_t(a)].y += rc[size_t(c)].y * g;
                y[size_t(a)].z += rc[size_t(c)].z * g;
            }
        }
    };
    std::vector<double> sol(static_cast<size_t>(nc)), step(static_cast<size_t>(nc));
    r.lagrange.assign(size_t(nc), 0.0);
    for (int k = 0; k < nc; ++k)
    {
        const D3 d     = pbc64(xp[size_t(t.consI[size_t(k)])], xp[size_t(t.consJ[size_t(k)])], L);
        sol[size_t(k)] = sqrtmu[size_t(k)] * (dot(rc[size_t(k)], d) - len[size_t(k)]);
    }
    expand(sol);
    for (int k = 0; k < nc; ++k)
    {
        step[size_t(k)] = r.lagrange[size_t(k)] = sqrtmu[size_t(k)] * sol[size_t(k)];
    }
    gather(xp, step);
    for (int it = 0; it < iter; ++it)
    {
        for (int k = 0; k < nc; ++k)
        {
            const D3     d     = pbc64(xp[size_t(t.consI[size_t(k)])], xp[size_t(t.consJ[size_t(k)])], L);
            const double dlen2 = 2.0 * len[size_t(k)] * len[size_t(k)] - dot(d, d);
            sol[size_t(k)]     = sqrtmu[size_t(k)] * (dlen2 > 0.0 ? len[size_t(k)] - std::sqrt(dlen2) : len[size_t(k)]);
        }
        expand(sol);
        for (int k = 0; k < nc; ++k)
        {
            step[size_t(k)] = sqrtmu[size_t(k)] * sol[size_t(k)];
            r.lagrange[size_t(k)] += step[size_t(k)];
        }
        gather(xp, step);
    }
    r.x = xp;
    r.v = vu;
    std::vector<double> vs(static_cast<size_t>(nc));
    for (int k = 0; k < nc; ++k)
    {
        vs[size_t(k)] = invdt * r.lagrange[size_t(k)];
    }
    gather(r.v, vs);
    double s6[6] = { 0, 0, 0, 0, 0, 0 };  // xx xy xz yy yz zz
    for (int k = 0; k < nc; ++k)
    {
        const double m = len[size_t(k)] * r.lagrange[size_t(k)];
        const D3     e = rc[size_t(k)];
        s6[0] += m * e.x * e.x;
        s6[1] += m * e.x * e.y;
        s6[2] += m * e.x * e.z;
        s6[3] += m * e.y * e.y;
        s6[4] += m * e.y * e.z;
        s6[5] += m * e.z * e.z;
    }
    const double scale = 0.5 / (h * h);
    r.vir[0] = scale * s6[0];
    r.vir[1] = scale * s6[3];
    r.vir[2] = scale * s6[5];
    r.vir[3] = scale * s6[1];
    r.vir[4] = scale * s6[2];
    r.vir[5] = scale * s6[4];
    return r;
}

// ------------------------------------------------------------------------------------------------ the KE reference
const double c_u64 = std::ldexp(1.0, -53);
double       gammaK(int k) { return double(k) * c_u64 / (1.0 - double(k) * c_u64); }

struct Neumaier
{
    double s = 0.0, c = 0.0;
    void   add(double x)
    {
        const double t = s + x;
        c += std::fabs(s) >= std::fabs(x) ? (s - t) + x : (x - t) + s;
        s = t;
    }
    double value() const { return s + c; }
};

const int c_keI[6] = { 0, 1, 2, 0, 0, 1 }, c_keJ[6] = { 0, 1, 2, 1, 2, 2 };  // xx yy zz xy xz yz
double    comp(D3 a, int e) { return e == 0 ? a.x : (e == 1 ? a.y : a.z); }

// KE tensor of velocities w with float masses: exact products (0.5 m v_i is exact; v_j by TwoProduct), compensated
// sum. term[a][m] = the rounded per-atom term, sumAbs[m] = sum_a |term|.
void keReference(const std::vector<D3>& w, const std::vector<float>& mass, double ke[6], double sumAbs[6],
                 std::vector<std::vector<double>>* term = nullptr)
{
    Neumaier acc[6];
    for (int m = 0; m < 6; ++m)
    {
        sumAbs[m] = 0.0;
    }
    if (term)
    {
        term->assign(w.size(), std::vector<double>(6, 0.0));
    }
    for (size_t a = 0; a < w.size(); ++a)
    {
        const double hm = 0.5 * double(mass[a]);
        for (int m = 0; m < 6; ++m)
        {
            const double p    = hm * comp(w[a], c_keI[m]);
            const double prod = p * comp(w[a], c_keJ[m]);
            acc[m].add(prod);
            acc[m].add(std::fma(p, comp(w[a], c_keJ[m]), -prod));
            sumAbs[m] += std::fabs(prod);
            if (term)
            {
                (*term)[a][size_t(m)] = prod;
            }
        }
    }
    for (int m = 0; m < 6; ++m)
    {
        ke[m] = acc[m].value();
    }
}

// ------------------------------------------------------------------------------------------------ the test molecule
struct Mol
{
    std::vector<float3> x;
    std::vector<float>  m;
    std::vector<int>    ci, cj;
    std::vector<float>  len;
};

// v1's CH3-(CH2)7-NH-OH-CH3 zig-zag (same seeds give the same molecule): 11 heavy atoms, 22 X-H constraints.
// xoff shifts the chain in x; atoms past the box edge are wrapped, so bonds cross the periodic boundary.
Mol molecule(std::mt19937_64& rng, double xoff, float L)
{
    const double MC = 12.011, MN = 14.007, MO = 15.999, MH = 1.008;
    struct Heavy
    {
        double m;
        int    nh;
        double d;
    };
    std::vector<Heavy> heavy = { { MC, 3, 0.109 } };
    for (int k = 0; k < 7; ++k)
    {
        heavy.push_back({ MC, 2, 0.109 });
    }
    heavy.push_back({ MN, 1, 0.101 });
    heavy.push_back({ MO, 1, 0.096 });
    heavy.push_back({ MC, 3, 0.109 });
    const double tet[4][3] = { { 1, 1, 1 }, { 1, -1, -1 }, { -1, 1, -1 }, { -1, -1, 1 } };
    std::normal_distribution<double> g(0.0, 1.0);
    Mol M;
    for (size_t k = 0; k < heavy.size(); ++k)
    {
        const double c[3] = { 1.0 + 0.126 * double(k) + 0.002 * g(rng), 3.0 + 0.044 * double(k % 2) + 0.002 * g(rng),
                              3.0 + 0.002 * g(rng) };
        const int hi = int(M.x.size());
        M.x.push_back(make_float3(float(c[0] + xoff), float(c[1]), float(c[2])));
        M.m.push_back(float(heavy[k].m));
        double q[3][3];
        for (auto& r : q)
        {
            for (double& e : r)
            {
                e = g(rng);
            }
        }
        for (int a = 0; a < 3; ++a)
        {
            for (int b = 0; b < a; ++b)
            {
                const double p = q[a][0] * q[b][0] + q[a][1] * q[b][1] + q[a][2] * q[b][2];
                for (int e = 0; e < 3; ++e)
                {
                    q[a][e] -= p * q[b][e];
                }
            }
            const double n = std::sqrt(q[a][0] * q[a][0] + q[a][1] * q[a][1] + q[a][2] * q[a][2]);
            for (int e = 0; e < 3; ++e)
            {
                q[a][e] /= n;
            }
        }
        for (int h = 0; h < heavy[k].nh; ++h)
        {
            double u[3];
            for (int e = 0; e < 3; ++e)
            {
                u[e] = (tet[h][0] * q[0][e] + tet[h][1] * q[1][e] + tet[h][2] * q[2][e]) / std::sqrt(3.0);
            }
            M.x.push_back(make_float3(float(c[0] + xoff + heavy[k].d * u[0]), float(c[1] + heavy[k].d * u[1]),
                                      float(c[2] + heavy[k].d * u[2])));
            M.m.push_back(float(MH));
            M.ci.push_back(hi);
            M.cj.push_back(int(M.x.size()) - 1);
            M.len.push_back(float(heavy[k].d));
        }
    }
    for (float3& p : M.x)
    {
        if (p.x >= L)
        {
            p.x -= L;  // exact (Sterbenz)
        }
    }
    return M;
}

// ------------------------------------------------------------------------------------------------ one "device" step
struct StepOut
{
    std::vector<float3> x, v;
    double              ke[6]  = { 0, 0, 0, 0, 0, 0 };
    double              vir[6] = { 0, 0, 0, 0, 0, 0 };
    int                 warn   = 0;
};

#if !defined(AA_LINCS_V2_HOST_EMU)
#    define CK(call)                                                                                   \
        do                                                                                             \
        {                                                                                              \
            const cudaError_t e_ = (call);                                                             \
            if (e_ != cudaSuccess)                                                                     \
            {                                                                                          \
                std::printf("{\"error\": \"%s at line %d\"}\n", cudaGetErrorString(e_), __LINE__);     \
                std::exit(3);                                                                          \
            }                                                                                          \
        } while (0)

template<typename T>
T* dcopy(const std::vector<T>& h)
{
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// One aaSoluteUpdateLincsKernel step, set up as v1 (plain launch, needKE + calcVir, no COM removal, fPme = 0).
StepOut deviceStep(const Mol& M, const AaLincsTopology& topo, const std::vector<float>& im, const std::vector<float3>& v,
                   const std::vector<float3>& f, float lambda, int doTC, float dt, float invdt, float L)
{
    const int          n = int(M.x.size());
    std::vector<float4> xq(static_cast<size_t>(n)), vm(static_cast<size_t>(n)), fn(static_cast<size_t>(n)), fp(static_cast<size_t>(n), make_float4(0.f, 0.f, 0.f, 0.f));
    for (int a = 0; a < n; ++a)
    {
        xq[size_t(a)] = make_float4(M.x[size_t(a)].x, M.x[size_t(a)].y, M.x[size_t(a)].z, 0.f);
        vm[size_t(a)] = make_float4(v[size_t(a)].x, v[size_t(a)].y, v[size_t(a)].z, im[size_t(a)]);
        fn[size_t(a)] = make_float4(f[size_t(a)].x, f[size_t(a)].y, f[size_t(a)].z, 0.f);
    }
    AaSoluteArrays S{};
    S.nSolute = n;
    S.xq      = dcopy(xq);
    S.vm      = dcopy(vm);
    S.fNb     = dcopy(fn);
    S.fPme    = dcopy(fp);
    AaBoxState hb{};
    hb.box              = make_float3(L, L, L);
    hb.volume           = L * L * L;
    hb.invBox           = make_float3(1.0F / L, 1.0F / L, 1.0F / L);
    AaBoxState* db      = dcopy(std::vector<AaBoxState>{ hb });
    AaStepFlags fl{};
    fl.doTC             = int8_t(doTC);
    fl.needKE           = 1;
    fl.stopCM           = 0;
    fl.calcVir          = 1;
    fl.doEne            = 1;
    AaFlagsTable flagsTable;  // every slot = fl
    flagsTable.slots = { fl, fl, fl, fl };
    AaStepFlags* dfl    = dcopy(flagsTable.deviceImage());
    gmx5x::CouplingState hcs;
    std::memset(&hcs, 0, sizeof(hcs));
    hcs.lambda[0]       = lambda;
    hcs.currentStep     = 0;
    gmx5x::CouplingState* dcs = dcopy(std::vector<gmx5x::CouplingState>{ hcs });
    AaAccumulators hacc;
    std::memset(&hacc, 0, sizeof(hacc));
    AaAccumulators* dacc = dcopy(std::vector<AaAccumulators>{ hacc });
    cudaStream_t    s;
    CK(cudaStreamCreate(&s));
    AaLincsDevice dev;
    dev.upload(topo, M.m, 4, 1, 30.0F, s);
    aaSoluteUpdateLincsKernel<<<1, c_lincsThreads, 0, s>>>(S, dev.view, dt, invdt, db, dfl, 0, dcs, dacc, 1);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(xq.data(), S.xq, xq.size() * sizeof(float4), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vm.data(), S.vm, vm.size() * sizeof(float4), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&hcs, dcs, sizeof(hcs), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&hacc, dacc, sizeof(hacc), cudaMemcpyDeviceToHost));
    StepOut o;
    o.x.resize(static_cast<size_t>(n));
    o.v.resize(static_cast<size_t>(n));
    for (int a = 0; a < n; ++a)
    {
        o.x[size_t(a)] = make_float3(xq[size_t(a)].x, xq[size_t(a)].y, xq[size_t(a)].z);
        o.v[size_t(a)] = make_float3(vm[size_t(a)].x, vm[size_t(a)].y, vm[size_t(a)].z);
    }
    for (int m = 0; m < 6; ++m)
    {
        o.ke[m]  = hcs.ekinAccum[0][m];
        o.vir[m] = hacc.virialConstraint[m];
    }
    o.warn = hacc.constraintWarnings;
    dev.destroy();
    cudaFree(S.xq);
    cudaFree(S.vm);
    cudaFree(S.fNb);
    cudaFree(S.fPme);
    cudaFree(db);
    cudaFree(dfl);
    cudaFree(dcs);
    cudaFree(dacc);
    cudaStreamDestroy(s);
    return o;
}
#else
// Host emulation: the host mirror stands in for the kernel; KE as aaAddKinetic in 32 lane partials, then a tree.
StepOut deviceStep(const Mol& M, const AaLincsTopology& topo, const std::vector<float>& im, const std::vector<float3>& v,
                   const std::vector<float3>& f, float lambda, int doTC, float dt, float invdt, float L)
{
    StepOut o;
    o.x = M.x;
    o.v = v;
    const float3      box = make_float3(L, L, L), invBox = make_float3(1.0F / L, 1.0F / L, 1.0F / L);
    const AaLincsView view = aaLincsHostView(topo, M.m);
    aaSoluteStepHost(view, dt, invdt, lambda, doTC != 0, box, invBox, o.x, o.v, f, im, o.vir, &o.warn);
    double lanes[32][6] = {};
    for (size_t a = 0; a < o.v.size(); ++a)
    {
        const double hm = 0.5 * double(M.m[a]), vx = o.v[a].x, vy = o.v[a].y, vz = o.v[a].z;
        double*      r  = lanes[a % 32];
        r[0] += hm * vx * vx;
        r[1] += hm * vy * vy;
        r[2] += hm * vz * vz;
        r[3] += hm * vx * vy;
        r[4] += hm * vx * vz;
        r[5] += hm * vy * vz;
    }
    for (int w = 16; w >= 1; w /= 2)
    {
        for (int l = 0; l < w; ++l)
        {
            for (int m = 0; m < 6; ++m)
            {
                lanes[l][m] += lanes[l + w][m];
            }
        }
    }
    for (int m = 0; m < 6; ++m)
    {
        o.ke[m] = lanes[0][m];
    }
    return o;
}
#endif

// ------------------------------------------------------------------------------------------------ checks
double ulp32(double y)
{
    int e = 0;
    std::frexp(std::fabs(y), &e);
    return std::ldexp(1.0, e - 24);
}

struct Quantity
{
    const char* name;
    double      eDev = 0, eHost = 0, floor = 0, unit = 0;  // unit = the floor's value per u
    double      limit() const { return std::max(4.0 * eHost, floor); }
    const char* setBy() const { return 4.0 * eHost > floor ? "4*host" : "floor"; }
    bool        pass() const { return eDev <= limit(); }
    double      factor() const { return eDev / limit(); }
};

// Everything one case compares device outputs against.
struct Reference
{
    long long           seed  = 0;
    float               lambda = 1.0F;
    int                 doTC  = 0;
    float               kick  = 0.0F;
    double              xoff  = 0.0;
    Mol                 M;
    std::vector<float>  im;
    std::vector<float3> v, f;
    AaLincsTopology     topo;
    Replay64            R;
    double              u = 0, floorX = 0, floorV = 0, floorVir = 0;
    int                 cMax = 0, hostWarn = 0;
    double              eHost[3] = { 0, 0, 0 };  // x', v', Xi
    double              ke64[6]  = { 0, 0, 0, 0, 0, 0 };
    float               dt = 0.002F, invdt = 0.0F, L = 6.0F;
};

double maxDiff3(const std::vector<float3>& a, const std::vector<D3>& b)
{
    double e = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        e = std::max({ e, std::fabs(double(a[i].x) - b[i].x), std::fabs(double(a[i].y) - b[i].y),
                       std::fabs(double(a[i].z) - b[i].z) });
    }
    return e;
}

double maxDiff6(const double a[6], const double b[6])
{
    double e = 0.0;
    for (int m = 0; m < 6; ++m)
    {
        e = std::max(e, std::fabs(a[m] - b[m]));
    }
    return e;
}

Reference makeCase(long long seed, float lambda, int doTC, float kick, double xoff)
{
    Reference C;
    C.seed   = seed;
    C.lambda = lambda;
    C.doTC   = doTC;
    C.kick   = kick;
    C.xoff   = xoff;
    C.invdt  = float(1.0 / double(C.dt));
    std::mt19937_64 rng(static_cast<unsigned long long>(seed));
    C.M             = molecule(rng, xoff, C.L);
    const int n     = int(C.M.x.size());
    C.im.resize(static_cast<size_t>(n));
    for (int a = 0; a < n; ++a)
    {
        C.im[size_t(a)] = float(1.0 / double(C.M.m[size_t(a)]));  // stock invmass
    }
    std::normal_distribution<double> g(0.0, 1.0);
    C.v.resize(static_cast<size_t>(n));
    C.f.resize(static_cast<size_t>(n));
    for (int a = 0; a < n; ++a)
    {
        const double s = std::sqrt(2.494 / double(C.M.m[size_t(a)]));
        C.v[size_t(a)] = make_float3(float(s * g(rng)), float(s * g(rng)), float(s * g(rng)));
        C.f[size_t(a)] = make_float3(float(600.0 * g(rng)), float(600.0 * g(rng)), float(600.0 * g(rng)));
    }
    if (kick > 0.0F)  // v1 seed 14: only the first X-H hydrogen moves, tangentially, past lincs-warnangle
    {
        const float3 a = C.M.x[size_t(C.M.ci[0])], b = C.M.x[size_t(C.M.cj[0])];
        const double bx = b.x - a.x, by = b.y - a.y;
        const double tn = std::sqrt(by * by + bx * bx);
        for (int a2 = 0; a2 < n; ++a2)
        {
            C.v[size_t(a2)] = make_float3(0.f, 0.f, 0.f);
            C.f[size_t(a2)] = make_float3(0.f, 0.f, 0.f);
        }
        C.v[size_t(C.M.cj[0])] = make_float3(float(kick * by / tn), float(kick * -bx / tn), 0.f);
    }
    C.topo           = aaBuildLincsTopology(n, C.M.ci, C.M.cj, C.M.len, C.im);
    const double L3[3] = { C.L, C.L, C.L };
    C.R              = replay64(C.topo, C.M.x, C.v, C.f, C.im, lambda, doTC != 0, C.dt, L3, 4, 1);
    // host float mirror
    std::vector<float3> hx = C.M.x, hv = C.v;
    double              hvir[6];
    const float3        box = make_float3(C.L, C.L, C.L), invBox = make_float3(1.0F / C.L, 1.0F / C.L, 1.0F / C.L);
    aaSoluteStepHost(aaLincsHostView(C.topo, C.M.m), C.dt, C.invdt, lambda, doTC != 0, box, invBox, hx, hv, C.f, C.im,
                     hvir, &C.hostWarn);
    C.eHost[0] = maxDiff3(hx, C.R.x);
    C.eHost[1] = maxDiff3(hv, C.R.v);
    C.eHost[2] = maxDiff6(hvir, C.R.vir);
    // floors
    double xmax = 0.0;
    for (const D3& p : C.R.x)
    {
        xmax = std::max({ xmax, std::fabs(p.x), std::fabs(p.y), std::fabs(p.z) });
    }
    C.u = ulp32(xmax);
    for (int a = 0; a < n; ++a)
    {
        C.cMax = std::max(C.cMax, C.topo.atomConsStart[size_t(a) + 1] - C.topo.atomConsStart[size_t(a)]);
    }
    const double invdt64 = 1.0 / double(C.dt);
    double       s2      = 0.0;
    for (int c = 0; c < C.topo.nCons; ++c)
    {
        const double mi = C.M.m[size_t(C.M.ci[size_t(c)])], mj = C.M.m[size_t(C.M.cj[size_t(c)])];
        const double mb = mi * mj / (mi + mj) * double(C.topo.len[size_t(c)]);
        s2 += mb * mb;
    }
    C.floorX   = double(2 * C.cMax + 2) * C.u;
    C.floorV   = C.floorX * invdt64;
    C.floorVir = 0.5 * invdt64 * invdt64 * C.floorX * std::sqrt(s2);
    double sa[6];
    keReference(C.R.v, C.M.m, C.ke64, sa);
    return C;
}

void quantities(const Reference& C, const StepOut& o, Quantity q[3])
{
    q[0]       = { "x" };
    q[1]       = { "v" };
    q[2]       = { "vir" };
    q[0].eDev  = maxDiff3(o.x, C.R.x);
    q[1].eDev  = maxDiff3(o.v, C.R.v);
    q[2].eDev  = maxDiff6(o.vir, C.R.vir);
    q[0].floor = C.floorX;
    q[1].floor = C.floorV;
    q[2].floor = C.floorVir;
    for (int i = 0; i < 3; ++i)
    {
        q[i].eHost = C.eHost[i];
        q[i].unit  = q[i].floor / double(2 * C.cMax + 2);
    }
}

// (R): max over components of |ke[m] - KE_64(v)[m]| / (gamma_{n+2} sum_a |t_a,m|); <= 1 passes.
double reductionRatio(const std::vector<float3>& v, const std::vector<float>& mass, const double ke[6])
{
    std::vector<D3> w(v.size());
    for (size_t a = 0; a < v.size(); ++a)
    {
        w[a] = d3(v[a]);
    }
    double ref[6], sa[6];
    keReference(w, mass, ref, sa);
    const double g     = gammaK(int(v.size()) + 2);
    double       ratio = 0.0;
    for (int m = 0; m < 6; ++m)
    {
        const double bound = g * sa[m];
        const double d     = std::fabs(ke[m] - ref[m]);
        ratio              = std::max(ratio, bound > 0.0 ? d / bound : (d > 0.0 ? INFINITY : 0.0));
    }
    return ratio;
}

void printQuantity(const Quantity& q, bool last)
{
    std::printf("\"%s\": {\"e_dev\": %.3e, \"e_host\": %.3e, \"floor\": %.3e, \"limit\": %.3e, \"set_by\": \"%s\", "
                "\"e_dev_u\": %.2f, \"e_host_u\": %.2f, \"factor\": %.3f, \"pass\": %s}%s",
                q.name, q.eDev, q.eHost, q.floor, q.limit(), q.setBy(), q.eDev / q.unit, q.eHost / q.unit, q.factor(),
                q.pass() ? "true" : "false", last ? "" : ", ");
}

bool positiveCase(const Reference& C, StepOut* keep)
{
    const StepOut o = deviceStep(C.M, C.topo, C.im, C.v, C.f, C.lambda, C.doTC, C.dt, C.invdt, C.L);
    Quantity      q[3];
    quantities(C, o, q);
    const double r  = reductionRatio(o.v, C.M.m, o.ke);
    double       kd = 0.0, ks = 0.0;
    for (int m = 0; m < 6; ++m)
    {
        kd = std::max(kd, std::fabs(o.ke[m] - C.ke64[m]));
        ks = std::max(ks, std::fabs(C.ke64[m]));
    }
    int pbcCross = 0;  // constraints whose raw float coordinates are more than L/2 apart: the step must use the PBC
    for (size_t k = 0; k < C.M.ci.size(); ++k)
    {
        const float3 a = C.M.x[size_t(C.M.ci[k])], b = C.M.x[size_t(C.M.cj[k])];
        const double h = 0.5 * double(C.L);
        pbcCross += (std::fabs(double(a.x) - double(b.x)) > h || std::fabs(double(a.y) - double(b.y)) > h ||
                     std::fabs(double(a.z) - double(b.z)) > h) ? 1 : 0;
    }
    const bool pbcOk = C.xoff == 0.0 || pbcCross > 0;  // a shifted case that crosses nothing would not test the PBC
    const bool ok    = q[0].pass() && q[1].pass() && q[2].pass() && r <= 1.0 && pbcOk;
    std::printf("{\"backend\": \"%s\", \"case\": %lld, \"lambda\": %.3f, \"doTC\": %d, \"kick\": %.1f, \"xoff\": %.2f, "
                "\"nAtoms\": %d, \"nCons\": %d, \"pbc_crossings\": %d, \"pbc_ok\": %s, \"c_max\": %d, \"u\": %.3e, ",
                AA_V2_BACKEND, C.seed, double(C.lambda), C.doTC, double(C.kick), C.xoff, C.topo.nAtoms, C.topo.nCons,
                pbcCross, pbcOk ? "true" : "false", C.cMax, C.u);
    printQuantity(q[0], false);
    printQuantity(q[1], false);
    printQuantity(q[2], true);
    std::printf(", \"R_ratio\": %.3e, \"R_pass\": %s, \"ke_acc_abs\": %.3e, \"ke_acc_rel\": %.3e, \"warn_host\": %d, "
                "\"warn_device\": %d, \"pass\": %s}\n",
                r, r <= 1.0 ? "true" : "false", kd, ks > 0.0 ? kd / ks : 0.0, C.hostWarn, o.warn, ok ? "true" : "false");
    if (keep)
    {
        *keep = o;
    }
    return ok;
}

// A control is of record when every listed quantity exceeds its limit by >= 2x.
bool controlLine(const char* name, const Reference& C, const Quantity* q, int nq, double rRatio)
{
    bool   ofRecord = true;
    double weakest  = INFINITY;
    std::printf("{\"backend\": \"%s\", \"control\": \"%s\", \"case\": %lld, ", AA_V2_BACKEND, name, C.seed);
    for (int i = 0; i < nq; ++i)
    {
        printQuantity(q[i], false);
        weakest  = std::min(weakest, q[i].factor());
        ofRecord = ofRecord && q[i].factor() >= 2.0;
    }
    if (rRatio >= 0.0)
    {
        std::printf("\"R_ratio\": %.3e, ", rRatio);
        weakest  = std::min(weakest, rRatio);
        ofRecord = ofRecord && rRatio >= 2.0;
    }
    std::printf("\"weakest_factor\": %.3e, \"fails_by_2x\": %s}\n", weakest, ofRecord ? "true" : "false");
    return ofRecord;
}

// ------------------------------------------------------------------------------------------------ --replay
int replayMain()
{
    int   na = 0, nc = 0, doTC = 0;
    float dt = 0, lambda = 1, Lf[3];
    std::cin >> na >> nc >> dt >> lambda >> doTC >> Lf[0] >> Lf[1] >> Lf[2];
    if (!std::cin || na <= 0 || nc < 0)
    {
        std::printf("bad header\n");
        return 2;
    }
    std::vector<float3> x(static_cast<size_t>(na)), v(static_cast<size_t>(na)), f(static_cast<size_t>(na));
    std::vector<float>  im(static_cast<size_t>(na)), mass(static_cast<size_t>(na));
    for (int a = 0; a < na; ++a)
    {
        std::cin >> x[size_t(a)].x >> x[size_t(a)].y >> x[size_t(a)].z >> v[size_t(a)].x >> v[size_t(a)].y >>
                v[size_t(a)].z >> f[size_t(a)].x >> f[size_t(a)].y >> f[size_t(a)].z >> im[size_t(a)] >> mass[size_t(a)];
    }
    std::vector<int>   ci(static_cast<size_t>(nc)), cj(static_cast<size_t>(nc));
    std::vector<float> len(static_cast<size_t>(nc));
    for (int c = 0; c < nc; ++c)
    {
        std::cin >> ci[size_t(c)] >> cj[size_t(c)] >> len[size_t(c)];
    }
    if (!std::cin)
    {
        std::printf("bad body\n");
        return 2;
    }
    const AaLincsTopology t   = aaBuildLincsTopology(na, ci, cj, len, im);
    const double          L[3] = { Lf[0], Lf[1], Lf[2] };
    const Replay64        R   = replay64(t, x, v, f, im, lambda, doTC != 0, dt, L, 4, 1);
    for (int a = 0; a < na; ++a)
    {
        std::printf("XU %d %.17g %.17g %.17g\n", a, R.xu[size_t(a)].x, R.xu[size_t(a)].y, R.xu[size_t(a)].z);
        std::printf("X %d %.17g %.17g %.17g\n", a, R.x[size_t(a)].x, R.x[size_t(a)].y, R.x[size_t(a)].z);
        std::printf("V %d %.17g %.17g %.17g\n", a, R.v[size_t(a)].x, R.v[size_t(a)].y, R.v[size_t(a)].z);
    }
    for (int c = 0; c < nc; ++c)
    {
        std::printf("LAMBDA %d %.17g\n", c, R.lagrange[size_t(c)]);
    }
    std::printf("VIRABI %.17g %.17g %.17g %.17g %.17g %.17g\n", R.vir[0], R.vir[1], R.vir[2], R.vir[3], R.vir[4],
                R.vir[5]);
    return 0;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "--replay")
    {
        return replayMain();
    }
    bool ok = true;
    // v1's four cases (same seeds, same molecule and state), plus a chain wrapped across the x boundary
    const Reference c11 = makeCase(11, 1.0F, 0, 0.0F, 0.0);
    const Reference c12 = makeCase(12, 0.97F, 1, 0.0F, 0.0);
    const Reference c13 = makeCase(13, 1.0F, 0, 0.0F, 0.0);
    const Reference c14 = makeCase(14, 1.0F, 0, 40.0F, 0.0);
    const Reference c15 = makeCase(15, 1.0F, 0, 0.0F, 4.80);  // 2 C-H constraints straddle x = L (pbc_crossings)
    StepOut         o11;
    ok = positiveCase(c11, &o11) && ok;
    ok = positiveCase(c12, nullptr) && ok;
    ok = positiveCase(c13, nullptr) && ok;
    ok = positiveCase(c14, nullptr) && ok;
    ok = positiveCase(c15, nullptr) && ok;

    bool ofRecord = true;
    {  // N-a: constraint 0 is 0.1% long in the device table only
        AaLincsTopology bad = c11.topo;
        bad.len[0]          = float(double(bad.len[0]) * (1.0 + 1e-3));
        const StepOut o     = deviceStep(c11.M, bad, c11.im, c11.v, c11.f, c11.lambda, c11.doTC, c11.dt, c11.invdt, c11.L);
        Quantity      q[3];
        quantities(c11, o, q);
        ofRecord = controlLine("N-a len0x1.001", c11, q, 3, -1.0) && ofRecord;
    }
    {  // N-b: the doTC case with lambda forced to 1 on the device
        const StepOut o = deviceStep(c12.M, c12.topo, c12.im, c12.v, c12.f, 1.0F, c12.doTC, c12.dt, c12.invdt, c12.L);
        Quantity      q[3];
        quantities(c12, o, q);
        ofRecord = controlLine("N-b lambda1", c12, q, 2, -1.0) && ofRecord;
    }
    {  // N-c: the KE reduction skipping the constrained atom with the largest KE (from the device's own terms)
        std::vector<D3> w(o11.v.size());
        for (size_t a = 0; a < w.size(); ++a)
        {
            w[a] = d3(o11.v[a]);
        }
        double                           ref[6], sa[6];
        std::vector<std::vector<double>> term;
        keReference(w, c11.M.m, ref, sa, &term);
        int    skip = -1;
        double best = -1.0;
        for (int a = 0; a < c11.topo.nAtoms; ++a)
        {
            const double tr = term[size_t(a)][0] + term[size_t(a)][1] + term[size_t(a)][2];
            if (c11.topo.atomConsStart[size_t(a) + 1] > c11.topo.atomConsStart[size_t(a)] && tr > best)
            {
                best = tr;
                skip = a;
            }
        }
        double ke[6];
        for (int m = 0; m < 6; ++m)
        {
            ke[m] = o11.ke[m] - term[size_t(skip)][size_t(m)];
        }
        ofRecord = controlLine("N-c ke_skip_atom", c11, nullptr, 0, reductionRatio(o11.v, c11.M.m, ke)) && ofRecord;
    }
    std::printf("{\"backend\": \"%s\", \"summary\": true, \"cases_pass\": %s, \"of_record\": %s, \"pass\": %s}\n",
                AA_V2_BACKEND, ok ? "true" : "false", ofRecord ? "true" : "false", ok && ofRecord ? "true" : "false");
    return ok && ofRecord ? 0 : 1;
}
