// VERA (0.3) K6 device check, VM only (never run locally): one aaSoluteUpdateLincsKernel step against the host
// oracle aaSoluteStepHost (itself 6/6 vs LYRA's FP64 lincs_gmx) on DDAO-like solutes (22 X-H constraints).
// Cases: plain step, and a doTC step (lambda 0.97). Prints one JSON line per case; exit 0 iff every check passes.
// Tolerances: nvcc may contract the LINCS dot products into FMAs (stock's kernel is compiled the same way), so the
// device differs from the host at the float-ULP level only.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../aa_lincs.cuh"

using namespace gmx5x::aa;

namespace
{
struct Mol
{
    std::vector<float3> x;
    std::vector<float>  m;
    std::vector<int>    ci, cj;
    std::vector<float>  len;
};

// CH3-(CH2)7-NH-OH-CH3 zig-zag: 11 heavy atoms, 22 X-H constraints (the DDAO count), exact FP64 bond lengths.
Mol molecule(std::mt19937_64& rng)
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
        M.x.push_back(make_float3(float(c[0]), float(c[1]), float(c[2])));
        M.m.push_back(float(heavy[k].m));
        // random rotation via Gram-Schmidt of a gaussian 3x3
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
            M.x.push_back(make_float3(float(c[0] + heavy[k].d * u[0]), float(c[1] + heavy[k].d * u[1]),
                                      float(c[2] + heavy[k].d * u[2])));
            M.m.push_back(float(MH));
            M.ci.push_back(hi);
            M.cj.push_back(int(M.x.size()) - 1);
            M.len.push_back(float(heavy[k].d));
        }
    }
    return M;
}

#define CK(call)                                                                                   \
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

bool runCase(uint64_t seed, float lambda, int doTC, float kick = 0.0F)
{
    std::mt19937_64 rng(seed);
    Mol             M = molecule(rng);
    const int       n = int(M.x.size()), nc = int(M.ci.size());
    std::vector<float> im(static_cast<size_t>(n));
    for (int a = 0; a < n; ++a)
    {
        im[size_t(a)] = float(1.0 / double(M.m[size_t(a)]));  // stock invmass (NOVA K5/K7 ask)
    }
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<float3>              v(static_cast<size_t>(n)), f(static_cast<size_t>(n));
    for (int a = 0; a < n; ++a)
    {
        const double s = std::sqrt(2.494 / double(M.m[size_t(a)]));
        v[size_t(a)]   = make_float3(float(s * g(rng)), float(s * g(rng)), float(s * g(rng)));
        f[size_t(a)]   = make_float3(float(600.0 * g(rng)), float(600.0 * g(rng)), float(600.0 * g(rng)));
    }
    if (kick > 0.0F)  // first X-H bond: H moved tangentially by kick*dt (40 nm/ps: past lincs-warnangle)
    {
        const float3 a = M.x[size_t(M.ci[0])], b = M.x[size_t(M.cj[0])];
        const double bx = b.x - a.x, by = b.y - a.y, bz = b.z - a.z;
        double       tx = by, ty = -bx, tz = 0.0;  // bond x z-axis
        const double tn = std::sqrt(tx * tx + ty * ty + tz * tz);
        tx /= tn;
        ty /= tn;
        for (int a2 = 0; a2 < n; ++a2)
        {
            v[size_t(a2)] = make_float3(0.f, 0.f, 0.f);
            f[size_t(a2)] = make_float3(0.f, 0.f, 0.f);
        }
        v[size_t(M.cj[0])] = make_float3(float(kick * tx), float(kick * ty), float(kick * tz));
        (void)bz;
    }
    const float  L = 6.0F, dt = 0.002F, invdt = float(1.0 / double(dt));
    const float3 box = make_float3(L, L, L), invBox = make_float3(1.0F / L, 1.0F / L, 1.0F / L);

    const AaLincsTopology topo = aaBuildLincsTopology(n, M.ci, M.cj, M.len, im);
    // host oracle
    std::vector<float3> hx = M.x, hv = v;
    double              hvir[6];
    int                 hwarn = 0;
    const AaLincsView   hview = aaLincsHostView(topo, M.m);
    aaSoluteStepHost(hview, dt, invdt, lambda, doTC != 0, box, invBox, hx, hv, f, im, hvir, &hwarn);
    double hke[6] = { 0, 0, 0, 0, 0, 0 };
    for (int a = 0; a < n; ++a)
    {
        const double hm = 0.5 * double(M.m[size_t(a)]), x = hv[size_t(a)].x, y = hv[size_t(a)].y, z = hv[size_t(a)].z;
        hke[0] += hm * x * x;
        hke[1] += hm * y * y;
        hke[2] += hm * z * z;
        hke[3] += hm * x * y;
        hke[4] += hm * x * z;
        hke[5] += hm * y * z;
    }
    // device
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
    hb.box    = box;
    hb.volume = L * L * L;
    hb.invBox = invBox;
    AaBoxState* db = dcopy(std::vector<AaBoxState>{ hb });
    AaStepFlags fl{};
    fl.doTC    = int8_t(doTC);
    fl.needKE  = 1;
    fl.stopCM  = 0;
    fl.calcVir = 1;
    fl.doEne   = 1;
    AaFlagsTable flagsTable;  // every slot = fl
    flagsTable.slots = { fl, fl, fl, fl };
    AaStepFlags* dfl = dcopy(flagsTable.deviceImage());
    gmx5x::CouplingState hcs;
    std::memset(&hcs, 0, sizeof(hcs));
    hcs.lambda[0]   = lambda;
    hcs.currentStep = 0;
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
    CK(cudaMemcpy(fn.data(), S.fNb, fn.size() * sizeof(float4), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&hcs, dcs, sizeof(hcs), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&hacc, dacc, sizeof(hacc), cudaMemcpyDeviceToHost));
    double dx = 0, dv = 0, vmax = 0, bitx = 0, bitv = 0, dvir = 0, vir = 0, dke = 0, ke = 0, fz = 0, imOk = 1;
    for (int a = 0; a < n; ++a)
    {
        const float3 X = hx[size_t(a)], V = hv[size_t(a)];
        const float  gx[3] = { xq[size_t(a)].x, xq[size_t(a)].y, xq[size_t(a)].z };
        const float  gv[3] = { vm[size_t(a)].x, vm[size_t(a)].y, vm[size_t(a)].z };
        const float  rx[3] = { X.x, X.y, X.z }, rv[3] = { V.x, V.y, V.z };
        for (int e = 0; e < 3; ++e)
        {
            dx = std::fmax(dx, std::fabs(double(gx[e]) - double(rx[e])));
            dv = std::fmax(dv, std::fabs(double(gv[e]) - double(rv[e])));
            vmax = std::fmax(vmax, std::fabs(double(rv[e])));
            bitx += gx[e] != rx[e];
            bitv += gv[e] != rv[e];
        }
        fz = std::fmax(fz, std::fabs(double(fn[size_t(a)].x)) + std::fabs(double(fn[size_t(a)].y)) +
                                   std::fabs(double(fn[size_t(a)].z)));
        imOk = imOk && vm[size_t(a)].w == im[size_t(a)];
    }
    for (int m = 0; m < 6; ++m)
    {
        dvir = std::fmax(dvir, std::fabs(hacc.virialConstraint[m] - hvir[m]));
        vir  = std::fmax(vir, std::fabs(hvir[m]));
        dke  = std::fmax(dke, std::fabs(hcs.ekinAccum[0][m] - hke[m]));
        ke   = std::fmax(ke, std::fabs(hke[m]));
    }
    double rms0, max0, rms1, max1;
    std::vector<float3> gxv(static_cast<size_t>(n));
    for (int a = 0; a < n; ++a)
    {
        gxv[size_t(a)] = make_float3(xq[size_t(a)].x, xq[size_t(a)].y, xq[size_t(a)].z);
    }
    aaLincsDeviationHost(hview, hx, box, invBox, &rms0, &max0);
    aaLincsDeviationHost(hview, gxv, box, invBox, &rms1, &max1);
    const bool ok = hacc.constraintWarnings == hwarn && (kick > 0.0F) == (hwarn > 0) && nc == 22 && dx < (kick > 0.0F ? 2e-6 : 1e-6) && dv < 1e-5 * vmax + 1e-6 && dvir < 1e-5 * vir + 1e-9 &&
                    dke < 1e-6 * ke + 1e-12 && fz == 0.0 && imOk && max1 < max0 + 1e-6;
    std::printf("{\"seed\": %llu, \"lambda\": %.3f, \"doTC\": %d, \"nAtoms\": %d, \"nCons\": %d, \"max_dx_nm\": %.3e, "
                "\"max_dv\": %.3e, \"vmax\": %.3e, \"x_bits_differ\": %d, \"v_bits_differ\": %d, \"max_dvir\": %.3e, "
                "\"vir_scale\": %.3e, \"max_dke\": %.3e, \"ke_scale\": %.3e, \"dev_max_host\": %.3e, "
                "\"dev_max_device\": %.3e, \"fNb_zeroed\": %s, \"invmass_kept\": %s, \"warn_host\": %d, "
                "\"warn_device\": %d, \"pass\": %s}\n",
                (unsigned long long)seed, double(lambda), doTC, n, nc, dx, dv, vmax, int(bitx), int(bitv), dvir, vir,
                dke, ke, max0, max1, fz == 0.0 ? "true" : "false", imOk ? "true" : "false", hwarn, hacc.constraintWarnings,
                ok ? "true" : "false");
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
    return ok;
}
} // namespace

int main()
{
    bool ok = true;
    ok      = runCase(11, 1.0F, 0) && ok;
    ok      = runCase(12, 0.97F, 1) && ok;
    ok      = runCase(13, 1.0F, 0) && ok;
    ok      = runCase(14, 1.0F, 0, 40.0F) && ok;  // the LINCS warning: device count == host count == 1
    return ok ? 0 : 1;
}
