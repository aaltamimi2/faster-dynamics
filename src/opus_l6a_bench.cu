// [OPUS] L6 System-A validation + timing against an independent FP64 host implementation, random slot permutation.
//  T1 VS3OUT construct (same-image rule; analytic velocities on refresh steps, kept otherwise: md.cpp % 1000 rule)
//  T2 VS3OUT spread (+ -1/2 dxdf virial)
//  T3 unfused leap-frog (stock: every atom incl. vsites) + triangle LINCS: warp, register and triangle paths
//  T4 fused register/triangle paths: spread + leap-frog + LINCS + construct (+ analytic v for the next step), fresh flag,
//     construct no-op after it, epoch-dependent velocity refresh, step-flag predicates
//  Timing of every launcher variant.
// Build: nvcc -std=c++17 -O3 -arch=sm_89 -I src src/opus_l6a_bench.cu -o opus_build/l6/bench_a
// Run:   opus_build/l6/bench_a build/list/A.cgl [iters]
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "opus_bonded.cuh"

#define CK(call)                                                                                            \
    do                                                                                                      \
    {                                                                                                       \
        cudaError_t e_ = (call);                                                                            \
        if (e_ != cudaSuccess)                                                                              \
        {                                                                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                   \
        }                                                                                                   \
    } while (0)

using D3 = std::array<double, 3>;
static D3     sub(D3 a, D3 b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
static D3     add(D3 a, D3 b) { return { a[0] + b[0], a[1] + b[1], a[2] + b[2] }; }
static D3     mul(double s, D3 a) { return { s * a[0], s * a[1], s * a[2] }; }
static double dot(D3 a, D3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static D3     cross(D3 a, D3 b)
{
    return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s A.cgl [iters]\n", argv[0]);
        return 2;
    }
    const int         iters = argc > 2 ? std::atoi(argv[2]) : 500;
    gmx5x::HostSystem s     = gmx5x::HostSystem::load(argv[1]);
    const int         n     = s.size();
    const D3          box   = { s.box[0], s.box[1], s.box[2] };
    for (auto& a : s.x) // put_atoms_in_box as at an NS step
    {
        float* c[3] = { &a.x, &a.y, &a.z };
        for (int d = 0; d < 3; d++)
        {
            while (*c[d] < 0.0F) *c[d] += float(box[d]);
            while (*c[d] >= float(box[d])) *c[d] -= float(box[d]);
        }
    }
    auto minimg = [&](D3 d) {
        for (int k = 0; k < 3; k++) d[k] -= box[k] * std::nearbyint(d[k] / box[k]);
        return d;
    };
    const float dt   = 0.02F;
    bool        pass = true;
    auto        gate = [&](bool ok, const char* what) {
        if (!ok) std::printf("  ** FAIL: %s\n", what);
        pass = pass && ok;
    };

    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    gmx5x::CgBondedTopology* topo = gmx5x::createBondedTopology(s, st);
    std::printf("topology: bonds %d angles %d idihs %d vsites %d constraints %d (%d warps; %d small components), "
                "triangles %d, fuseVsites %d, triPath %d, order %d iter %d\n",
                topo->nBonds, topo->nAngles, topo->nIdihs, topo->nVsites, topo->nConstraints, topo->nConWarps,
                topo->nSmall, int(topo->hasTriangles), int(topo->fuseVsites), int(topo->triPath), topo->lincsOrder,
                topo->lincsIter);

    std::vector<std::array<int, 4>> vs;
    std::vector<D3>                 vsp;
    std::vector<std::array<int, 2>> con;
    std::vector<double>             conL;
    for (const auto& b : s.bonded)
    {
        const std::string name(b.name);
        if (name == "VSITE3OUT")
        {
            vs.push_back({ b.atoms[0], b.atoms[1], b.atoms[2], b.atoms[3] });
            vsp.push_back({ b.p[0], b.p[1], b.p[2] });
        }
        else if (name == "CONSTR")
        {
            con.push_back({ b.atoms[0], b.atoms[1] });
            conL.push_back(b.p[0]);
        }
    }
    const int nv = int(vs.size()), nc = int(con.size());

    // Random slot permutation
    std::vector<int> origOfSlot(n), slotOfOrig(n);
    std::iota(origOfSlot.begin(), origOfSlot.end(), 0);
    std::mt19937 rng(2026);
    std::shuffle(origOfSlot.begin(), origOfSlot.end(), rng);
    for (int sl = 0; sl < n; sl++) slotOfOrig[origOfSlot[sl]] = sl;
    std::vector<double> im(n);
    for (int o = 0; o < n; o++) im[o] = s.v[o].invMass;

    // Device state
    float4 *dx, *dv, *df;
    int *   dOos, *dSoo, *dFail;
    double *dBox, *dFv, *dSv, *dPot;
    float * dLam, *dRmsd;
    unsigned short* dTc;
    std::int64_t*   dEpoch;
    CK(cudaMalloc(&dx, n * sizeof(float4)));
    CK(cudaMalloc(&dv, n * sizeof(float4)));
    CK(cudaMalloc(&df, n * sizeof(float4)));
    CK(cudaMalloc(&dOos, n * sizeof(int)));
    CK(cudaMalloc(&dSoo, n * sizeof(int)));
    CK(cudaMalloc(&dFail, sizeof(int)));
    CK(cudaMalloc(&dBox, 3 * sizeof(double)));
    CK(cudaMalloc(&dFv, 6 * sizeof(double)));
    CK(cudaMalloc(&dSv, 6 * sizeof(double)));
    CK(cudaMalloc(&dPot, 6 * sizeof(double)));
    CK(cudaMalloc(&dLam, 8 * sizeof(float)));
    CK(cudaMalloc(&dRmsd, sizeof(float)));
    CK(cudaMalloc(&dTc, n * sizeof(unsigned short)));
    CK(cudaMalloc(&dEpoch, sizeof(std::int64_t)));
    std::vector<unsigned short> tc(s.tcGroup.begin(), s.tcGroup.end());
    const float                 lam[8] = { 1.01F, 0.995F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F };
    CK(cudaMemcpy(dOos, origOfSlot.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSoo, slotOfOrig.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dBox, s.box.data(), 3 * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dLam, lam, sizeof lam, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dTc, tc.data(), n * sizeof(unsigned short), cudaMemcpyHostToDevice));
    gmx5x::CgStep step{};
    step.nAtoms           = n;
    step.slots.x          = dx;
    step.slots.v          = dv;
    step.slots.f          = df;
    step.slots.origOfSlot = dOos;
    step.slots.slotOfOrig = dSoo;
    step.box              = dBox;
    step.lambda           = dLam;
    step.tcGroup          = dTc;
    step.forceVir6        = dFv;
    step.shakeVir6        = dSv;
    step.potTerms6        = dPot;
    step.constrRmsd       = dRmsd;
    step.failure          = dFail;
    step.dt               = dt;

    // Host state in ORIGINAL order (w components: type bits for x, invMass for v)
    struct State
    {
        std::vector<D3> x, v, f;
    };
    std::vector<float> xw(n);
    for (int o = 0; o < n; o++) std::memcpy(&xw[o], &s.x[o].type, sizeof(float));
    auto put = [&](const State& S) {
        std::vector<float4> hx(n), hv(n), hf(n);
        for (int o = 0; o < n; o++)
        {
            const int sl = slotOfOrig[o];
            hx[sl]       = make_float4(float(S.x[o][0]), float(S.x[o][1]), float(S.x[o][2]), xw[o]);
            hv[sl]       = make_float4(float(S.v[o][0]), float(S.v[o][1]), float(S.v[o][2]), float(im[o]));
            hf[sl]       = make_float4(float(S.f[o][0]), float(S.f[o][1]), float(S.f[o][2]), 0.0F);
        }
        CK(cudaMemcpy(dx, hx.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv, hv.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(df, hf.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    };
    std::vector<float4> rawx(n), rawv(n), rawf(n);
    auto                get = [&]() {
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
        CK(cudaMemcpy(rawx.data(), dx, n * sizeof(float4), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rawv.data(), dv, n * sizeof(float4), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rawf.data(), df, n * sizeof(float4), cudaMemcpyDeviceToHost));
        State S;
        S.x.resize(n);
        S.v.resize(n);
        S.f.resize(n);
        for (int o = 0; o < n; o++)
        {
            const int sl = slotOfOrig[o];
            S.x[o]       = { rawx[sl].x, rawx[sl].y, rawx[sl].z };
            S.v[o]       = { rawv[sl].x, rawv[sl].y, rawv[sl].z };
            S.f[o]       = { rawf[sl].x, rawf[sl].y, rawf[sl].z };
        }
        return S;
    };

    // ---------------- FP64 references (ORIGINAL indices) ----------------
    auto refConstruct = [&](State& S, bool refreshV) {
        for (int q = 0; q < nv; q++)
        {
            const auto [a0, ai, aj, ak] = vs[q];
            const D3 xi = S.x[ai], xij = minimg(sub(S.x[aj], xi)), xik = minimg(sub(S.x[ak], xi));
            const D3 xn  = add(add(add(xi, mul(vsp[q][0], xij)), mul(vsp[q][1], xik)), mul(vsp[q][2], cross(xij, xik)));
            const D3 old = S.x[a0];
            S.x[a0]      = add(old, minimg(sub(xn, old)));
            if (refreshV)
            {
                const D3 vi = S.v[ai], vij = sub(S.v[aj], vi), vik = sub(S.v[ak], vi);
                S.v[a0] = add(add(add(vi, mul(vsp[q][0], vij)), mul(vsp[q][1], vik)),
                              mul(vsp[q][2], add(cross(vij, xik), cross(xij, vik))));
            }
        }
    };
    auto refSpread = [&](const State& S, std::vector<D3>& F, double (&vcorr)[6]) {
        double dxdf[3][3] = { { 0 } };
        for (int q = 0; q < nv; q++)
        {
            const auto [a0, ai, aj, ak] = vs[q];
            const D3 xi = S.x[ai], xij = minimg(sub(S.x[aj], xi)), xik = minimg(sub(S.x[ak], xi));
            const D3 xiv = minimg(sub(S.x[a0], xi));
            const D3 fv = F[a0], cf = mul(vsp[q][2], fv);
            const D3 fj = add(mul(vsp[q][0], fv), cross(xik, cf));
            const D3 fk = sub(mul(vsp[q][1], fv), cross(xij, cf));
            F[ai]       = add(F[ai], sub(sub(fv, fj), fk));
            F[aj]       = add(F[aj], fj);
            F[ak]       = add(F[ak], fk);
            F[a0]       = { 0, 0, 0 };
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) dxdf[i][j] += -xiv[i] * fv[j] + xij[i] * fj[j] + xik[i] * fk[j];
        }
        const int ij[6][2] = { { 0, 0 }, { 1, 1 }, { 2, 2 }, { 0, 1 }, { 0, 2 }, { 1, 2 } };
        for (int k = 0; k < 6; k++) vcorr[k] = -0.5 * dxdf[ij[k][0]][ij[k][1]];
    };
    // couplings, mass factors, triangle bits rebuilt from CONSTR (lincs.cpp / lincs_gpu semantics)
    std::vector<std::vector<int>> atomCons(n);
    for (int c = 0; c < nc; c++)
    {
        atomCons[con[c][0]].push_back(c);
        atomCons[con[c][1]].push_back(c);
    }
    struct Coup
    {
        int    c;
        double mf;
        bool   tri;
    };
    std::vector<std::vector<Coup>> cp(nc);
    std::vector<double>            blc(nc);
    bool                           hasTri = false;
    for (int b = 0; b < nc; b++) blc[b] = 1.0 / std::sqrt(im[con[b][0]] + im[con[b][1]]);
    for (int b = 0; b < nc; b++)
        for (int e = 0; e < 2; e++)
        {
            const int center = con[b][e], other = con[b][1 - e], s1 = e == 0 ? 1 : -1;
            for (int c : atomCons[center])
            {
                if (c == b) continue;
                const int s2  = con[c][0] == center ? 1 : -1;
                bool      tri = false;
                for (int a : { con[c][0], con[c][1] })
                    for (int c3 : atomCons[a])
                        tri = tri || (c3 != b && c3 != c && (con[c3][0] == other || con[c3][1] == other));
                cp[b].push_back({ c, -s1 * s2 * im[center] * blc[b] * blc[c], tri });
                hasTri = hasTri || tri;
            }
        }
    const int order = s.lincsOrder, nIter = s.lincsIter;
    // stock leap-frog for every atom (vsites: v = lambda v + f*0*dt, x += v dt) + LINCS; shake virial, rmsd
    auto refUpdate = [&](State& S, const std::vector<D3>& F, bool doTC, double (&vir)[6], double& rmsd) {
        const std::vector<D3> xo = S.x;
        for (int o = 0; o < n; o++)
        {
            const double l = doTC ? lam[s.tcGroup[o]] : 1.0;
            S.v[o]         = add(mul(l, S.v[o]), mul(im[o] * dt, F[o]));
            S.x[o]         = add(xo[o], mul(dt, S.v[o]));
        }
        std::vector<D3>                  r(nc);
        std::vector<double>              sol(nc), rhs1(nc), rhs2(nc), ml(nc, 0.0);
        std::vector<std::vector<double>> coef(nc);
        for (int b = 0; b < nc; b++)
        {
            const D3 d = minimg(sub(xo[con[b][0]], xo[con[b][1]]));
            r[b]       = mul(1.0 / std::sqrt(dot(d, d)), d);
        }
        for (int b = 0; b < nc; b++)
            for (const auto& q : cp[b]) coef[b].push_back(q.mf * dot(r[b], r[q.c]));
        auto expand = [&]() {
            for (int p2 = 0; p2 < (hasTri ? 2 : 1); p2++)
                for (int rec = 0; rec < order; rec++)
                {
                    for (int b = 0; b < nc; b++)
                    {
                        double mvb = 0;
                        for (size_t q = 0; q < cp[b].size(); q++)
                            if (p2 == 0 || cp[b][q].tri) mvb += coef[b][q] * rhs1[cp[b][q].c];
                        rhs2[b] = mvb;
                        sol[b] += mvb;
                    }
                    std::swap(rhs1, rhs2);
                }
        };
        auto applyX = [&](const std::vector<double>& lm) {
            for (int b = 0; b < nc; b++)
            {
                S.x[con[b][0]] = sub(S.x[con[b][0]], mul(lm[b] * im[con[b][0]], r[b]));
                S.x[con[b][1]] = add(S.x[con[b][1]], mul(lm[b] * im[con[b][1]], r[b]));
            }
        };
        for (int b = 0; b < nc; b++)
        {
            const D3 d = minimg(sub(S.x[con[b][0]], S.x[con[b][1]]));
            rhs1[b] = sol[b] = blc[b] * (dot(r[b], d) - conL[b]);
        }
        expand();
        for (int b = 0; b < nc; b++) ml[b] = blc[b] * sol[b];
        applyX(ml);
        for (int it = 0; it < nIter; it++)
        {
            for (int b = 0; b < nc; b++)
            {
                const D3     d     = minimg(sub(S.x[con[b][0]], S.x[con[b][1]]));
                const double dlen2 = 2 * conL[b] * conL[b] - dot(d, d);
                rhs1[b] = sol[b] = dlen2 > 0 ? blc[b] * (conL[b] - std::sqrt(dlen2)) : blc[b] * conL[b];
            }
            expand();
            std::vector<double> bs(nc);
            for (int b = 0; b < nc; b++)
            {
                bs[b] = blc[b] * sol[b];
                ml[b] += bs[b];
            }
            applyX(bs);
        }
        double    ssd      = 0;
        const int ij[6][2] = { { 0, 0 }, { 1, 1 }, { 2, 2 }, { 0, 1 }, { 0, 2 }, { 1, 2 } };
        for (int k = 0; k < 6; k++) vir[k] = 0;
        for (int b = 0; b < nc; b++)
        {
            S.v[con[b][0]] = sub(S.v[con[b][0]], mul(ml[b] * im[con[b][0]] / dt, r[b]));
            S.v[con[b][1]] = add(S.v[con[b][1]], mul(ml[b] * im[con[b][1]] / dt, r[b]));
            const double m = 0.5 / (double(dt) * dt) * conL[b] * ml[b];
            for (int k = 0; k < 6; k++) vir[k] += m * r[b][ij[k][0]] * r[b][ij[k][1]];
            const D3     d  = minimg(sub(S.x[con[b][0]], S.x[con[b][1]]));
            const double dd = std::sqrt(dot(d, d)) / conL[b] - 1.0;
            ssd += dd * dd;
        }
        rmsd = std::sqrt(ssd / nc);
    };
    auto maxErr = [&](const std::vector<D3>& a, const std::vector<D3>& b, bool vsitesOnly, bool massiveOnly) {
        double e = 0;
        for (int o = 0; o < n; o++)
        {
            if ((vsitesOnly && im[o] != 0) || (massiveOnly && im[o] == 0)) continue;
            for (int k = 0; k < 3; k++) e = std::max(e, std::fabs(a[o][k] - b[o][k]));
        }
        return e;
    };
    auto relVirErr = [](const double* g, const double* r) {
        double sc = 0, e = 0;
        for (int k = 0; k < 6; k++) sc = std::max(sc, std::fabs(r[k]));
        for (int k = 0; k < 6; k++) e = std::max(e, std::fabs(g[k] - r[k]));
        return e / std::max(sc, 1e-30);
    };

    // Initial state: fixture x/v; 10 vsites' OLD positions shifted by +Lx (same-image test)
    State S0;
    S0.x.resize(n);
    S0.v.resize(n);
    S0.f.assign(n, D3{ 0, 0, 0 });
    for (int o = 0; o < n; o++)
    {
        S0.x[o] = { s.x[o].x, s.x[o].y, s.x[o].z };
        S0.v[o] = { s.v[o].x, s.v[o].y, s.v[o].z };
    }
    for (int q = 0; q < std::min(10, nv); q++) S0.x[vs[q][0]][0] += box[0];
    CK(cudaMemsetAsync(topo->d_vsFresh, 0, sizeof(int), st));

    // ---------------- T1: construct (standalone: analytic velocities every call) ----------------
    put(S0);
    gmx5x::launchConstructVsitesA(step, topo, st);
    State G1 = get();
    {
        State R = S0;
        refConstruct(R, true);
        int img = 0;
        for (int q = 0; q < std::min(10, nv); q++)
            img += std::fabs(G1.x[vs[q][0]][0] - S0.x[vs[q][0]][0]) > 0.5 * box[0] ? 1 : 0;
        const double ex = maxErr(G1.x, R.x, true, false), ev = maxErr(G1.v, R.v, true, false);
        std::printf("T1 construct: max|x-ref| %.3e nm, analytic max|v-ref| %.3e nm/ps, same-image violations %d\n", ex, ev,
                    img);
        gate(ex < 1e-5 && ev < 1e-3 && img == 0, "T1 construct");
        // epoch rule: step 1001 keeps v, step 2000 refreshes
        std::int64_t e0 = 1000;
        CK(cudaMemcpy(dEpoch, &e0, sizeof e0, cudaMemcpyHostToDevice));
        State Sv = G1;
        for (int q = 0; q < nv; q++) Sv.v[vs[q][0]] = { 0.125, -0.5, 0.75 };
        put(Sv);
        step.epochStartStep = dEpoch;
        step.epochOffset    = 1;
        gmx5x::launchConstructVsitesA(step, topo, st);
        State        Gk   = get();
        const double keep = maxErr(Gk.v, Sv.v, true, false);
        step.epochOffset  = 1000;
        gmx5x::launchConstructVsitesA(step, topo, st);
        State Gr = get();
        State Rr = Sv;
        refConstruct(Rr, true);
        const double refr   = maxErr(Gr.v, Rr.v, true, false);
        step.epochStartStep = nullptr;
        step.epochOffset    = 0;
        std::printf("T1 epoch rule: step 1001 v kept (max change %.1e), step 2000 analytic (max|v-ref| %.3e)\n", keep, refr);
        gate(keep == 0.0 && refr < 1e-3, "T1 epoch rule");
    }

    // ---------------- T2: spread kernel ----------------
    std::normal_distribution<double> gauss(0.0, 200.0);
    State                            S1 = G1; // vsites constructed, analytic velocities
    for (auto& f : S1.f) f = { gauss(rng), gauss(rng), gauss(rng) };
    {
        put(S1);
        CK(cudaMemset(dFv, 0, 6 * sizeof(double)));
        gmx5x::opus_bonded::spreadVs3OutKernel<true>
                <<<(nv + 255) / 256, 256, 0, st>>>(dx, df, dSoo, topo->d_vsAtoms, topo->d_vsParams, nv, dBox, dFv);
        State  G = get();
        double gv[6], rv[6];
        CK(cudaMemcpy(gv, dFv, sizeof gv, cudaMemcpyDeviceToHost));
        std::vector<D3> F = S1.f;
        refSpread(S1, F, rv);
        double fe = 0, fm = 0;
        for (int o = 0; o < n; o++)
            for (int k = 0; k < 3; k++)
            {
                fe = std::max(fe, std::fabs(G.f[o][k] - F[o][k]));
                fm = std::max(fm, std::fabs(F[o][k]));
            }
        std::printf("T2 spread: max|f err|/max|f| %.3e; -1/2 dxdf err/scale %.3e\n", fe / fm, relVirErr(gv, rv));
        gate(fe / fm < 1e-5 && relVirErr(gv, rv) < 1e-5, "T2 spread");
    }

    gmx5x::StepFlags fl{};
    fl.doTC          = true;
    fl.bCalcVir      = true;
    fl.bCalcEner     = true;
    auto runUpdate   = [&](const char* label, int path, int fuse, bool expectFused, std::int64_t* epochPtr, int epochOff,
                         bool expectRefresh) {
        gmx5x::opus_bonded::g_lincsPath  = path;
        gmx5x::opus_bonded::g_fuseVsites = fuse;
        // GPU input: unfused steps get vsite forces already spread & cleared by launchBonded
        State Sin = S1;
        if (!expectFused)
        {
            double          dummy[6];
            std::vector<D3> F = S1.f;
            refSpread(S1, F, dummy);
            Sin.f = F;
        }
        put(Sin);
        CK(cudaMemset(dFv, 0, 6 * sizeof(double)));
        CK(cudaMemset(dSv, 0x7f, 6 * sizeof(double))); // must be zeroed by the launcher on bCalcVir
        CK(cudaMemset(dFail, 0, sizeof(int)));
        CK(cudaMemset(topo->d_vsFresh, 0x7f, sizeof(int)));
        step.epochStartStep    = epochPtr;
        step.epochOffset       = epochOff;
        const bool fusedSpread = gmx5x::fusedSpreadThisStep(fl, topo);
        const bool fusedCon    = gmx5x::updateConstructsVsites(fl, topo);
        gmx5x::launchConstrainedUpdateA(step, fl, topo, st);
        State  G = get();
        double shake[6], fvir[6];
        float  rmsd = 0;
        int    fail = 0, fresh = -1;
        CK(cudaMemcpy(shake, dSv, sizeof shake, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(fvir, dFv, sizeof fvir, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&rmsd, dRmsd, sizeof rmsd, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&fail, dFail, sizeof fail, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&fresh, topo->d_vsFresh, sizeof fresh, cudaMemcpyDeviceToHost));
        // reference: [spread] -> leap-frog all atoms + LINCS -> [construct for the next step]
        State           R = S1;
        std::vector<D3> F = Sin.f;
        double          vcorr[6] = { 0, 0, 0, 0, 0, 0 }, vir[6], rmsdRef = 0;
        if (expectFused)
        {
            refSpread(S1, F, vcorr);
        }
        refUpdate(R, F, true, vir, rmsdRef);
        if (expectFused)
        {
            refConstruct(R, expectRefresh);
        }
        double fLeft = 0;
        for (const auto& q : rawf) fLeft = std::max(fLeft, double(std::fabs(q.x) + std::fabs(q.y) + std::fabs(q.z)));
        const double ex = maxErr(G.x, R.x, false, true), evv = maxErr(G.v, R.v, false, true);
        const double exv = maxErr(G.x, R.x, true, false), evs = maxErr(G.v, R.v, true, false);
        const double svE = relVirErr(shake, vir), fvE = expectFused ? relVirErr(fvir, vcorr) : 0.0;
        double       fvAbs = 0;
        for (double q : fvir) fvAbs = std::max(fvAbs, std::fabs(q));
        std::printf("%s: fusedSpread %d fusedConstruct %d | massive x %.2e v %.2e | vsite x %.2e v %.2e | f left %.0e "
                    "fail %d fresh %d | shake vir %.2e | spread vir %.2e%s | rmsd %.3e (ref %.3e)\n",
                    label, int(fusedSpread), int(fusedCon), ex, evv, exv, evs, fLeft, fail, fresh, svE, fvE,
                    expectFused ? "" : (fvAbs == 0 ? " (untouched)" : " (TOUCHED!)"), rmsd, rmsdRef);
        const bool ok = fusedSpread == expectFused && fusedCon == expectFused && ex < 2e-5 && evv < 2e-3 && exv < 2e-5
                        && evs < 2e-3 && fLeft == 0 && fail == 0 && fresh == int(expectFused) && svE < 1e-3
                        && (expectFused ? fvE < 1e-4 : fvAbs == 0) && std::fabs(rmsd - rmsdRef) <= 0.05 * rmsdRef + 1e-6;
        gate(ok, label);
        return G;
    };
    // ---------------- T3: unfused update, warp path and register path ----------------
    runUpdate("T3 warp path        ", 1, 0, false, nullptr, 0, false);
    runUpdate("T3 register path    ", 2, 0, false, nullptr, 0, false);
    runUpdate("T3 triangle path    ", 3, 0, false, nullptr, 0, false);
    gate(topo->triPath, "triangle path available for A");
    // ---------------- T4: fused register and triangle paths ----------------
    runUpdate("T4 fused register   ", 2, 1, true, nullptr, 0, true);
    State GF = runUpdate("T4 fused triangle   ", 0, 1, true, nullptr, 0, true);
    {
        const std::vector<float4> bx = rawx, bv = rawv; // construct right after a fused update: device no-op
        gmx5x::launchConstructVsitesA(step, topo, st);
        get();
        const bool same = std::memcmp(bx.data(), rawx.data(), n * sizeof(float4)) == 0
                          && std::memcmp(bv.data(), rawv.data(), n * sizeof(float4)) == 0;
        std::printf("T4 construct after a fused update: %s\n", same ? "no-op (bitwise)" : "MODIFIED STATE");
        gate(same, "T4 no-op construct");
    }
    std::int64_t e1 = 1000;
    CK(cudaMemcpy(dEpoch, &e1, sizeof e1, cudaMemcpyHostToDevice));
    runUpdate("T4 fused step 1000  ", 0, 1, true, dEpoch, 0, false);  // next step 1001: vsite v kept (lambda-scaled)
    runUpdate("T4 fused step 1999  ", 0, 1, true, dEpoch, 999, true); // next step 2000: analytic refresh
    runUpdate("T4 reg. step 1000   ", 2, 1, true, dEpoch, 0, false);
    {
        gmx5x::StepFlags pc = fl, out = fl, cm = fl;
        pc.doPC               = true;
        out.doPreUpdateOutput = true;
        cm.bStopCM            = true;
        const bool ok = !gmx5x::updateConstructsVsites(pc, topo) && gmx5x::fusedSpreadThisStep(pc, topo)
                        && !gmx5x::fusedSpreadThisStep(out, topo) && gmx5x::updateConstructsVsites(out, topo)
                        && !gmx5x::updateConstructsVsites(cm, topo);
        std::printf("T4 predicates (doPC/bStopCM -> separate construct, doPreUpdateOutput -> spread in launchBonded): %s\n",
                    ok ? "OK" : "WRONG");
        gate(ok, "T4 predicates");
    }
    step.epochStartStep = nullptr;
    step.epochOffset    = 0;

    // ---------------- Timing (back-to-back stream launches incl. launch gaps) ----------------
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    auto timeIt = [&](auto&& fn) {
        for (int w = 0; w < 20; w++) fn();
        CK(cudaEventRecord(ev0, st));
        for (int it = 0; it < iters; it++) fn();
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        return 1000.0 * ms / iters;
    };
    put(GF);
    gmx5x::StepFlags plain{};
    gmx5x::opus_bonded::g_lincsPath  = 0;
    gmx5x::opus_bonded::g_fuseVsites = 1;
    CK(cudaMemset(topo->d_vsFresh, 0, sizeof(int)));
    const double tCon = timeIt([&] { gmx5x::launchConstructVsitesA(step, topo, st); });
    CK(cudaMemset(topo->d_vsFresh, 1, 1));
    const double tNoop = timeIt([&] { gmx5x::launchConstructVsitesA(step, topo, st); });
    double    tu[5][2];
    const int modePath[5] = { 1, 2, 2, 3, 3 }, modeFuse[5] = { 0, 0, 1, 0, 1 };
    for (int mode = 0; mode < 5; mode++)
    {
        gmx5x::opus_bonded::g_lincsPath  = modePath[mode];
        gmx5x::opus_bonded::g_fuseVsites = modeFuse[mode];
        tu[mode][0]                      = timeIt([&] { gmx5x::launchConstrainedUpdateA(step, plain, topo, st); });
        tu[mode][1]                      = timeIt([&] { gmx5x::launchConstrainedUpdateA(step, fl, topo, st); });
    }
    // kernel-only estimate: the same launch inside a CUDA graph of 50 back-to-back updates (no host launch gaps)
    double tGraph[2] = { 0, 0 };
    for (int mode = 0; mode < 2; mode++)
    {
        gmx5x::opus_bonded::g_lincsPath  = mode == 0 ? 2 : 3;
        gmx5x::opus_bonded::g_fuseVsites = 1;
        cudaGraph_t     g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int q = 0; q < 50; q++) gmx5x::launchConstrainedUpdateA(step, plain, topo, st);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        const int keep = iters;
        tGraph[mode]   = timeIt([&] { CK(cudaGraphLaunch(ge, st)); }) / 50.0;
        (void)keep;
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    }
    gmx5x::opus_bonded::g_lincsPath  = 0;
    gmx5x::opus_bonded::g_fuseVsites = 0;
    const double tBondSpread         = timeIt([&] { gmx5x::launchBonded(step, plain, topo, st); });
    gmx5x::opus_bonded::g_fuseVsites = 1;
    const double tBondOnly           = timeIt([&] { gmx5x::launchBonded(step, plain, topo, st); });
    CK(cudaGetLastError());
    std::printf("timing (us, back-to-back): construct %.2f | construct no-op after a fused update %.2f\n", tCon, tNoop);
    std::printf("  update+LINCS plain / tc+vir+ener: warp %.2f / %.2f | register %.2f / %.2f | register fused %.2f / %.2f"
                " | triangle %.2f / %.2f | triangle fused %.2f / %.2f\n",
                tu[0][0], tu[0][1], tu[1][0], tu[1][1], tu[2][0], tu[2][1], tu[3][0], tu[3][1], tu[4][0], tu[4][1]);
    std::printf("  in-graph per update (fused, plain): register %.2f | triangle %.2f\n", tGraph[0], tGraph[1]);
    std::printf("  bonded+spread %.2f | bonded only (fused step) %.2f\n", tBondSpread, tBondOnly);
    std::printf("  L6 chain per plain step (construct + bonded[/spread] + update): unfused warp %.2f -> fused triangle "
                "%.2f (construct launch skipped) / %.2f (no-op launch kept)\n",
                tCon + tBondSpread + tu[0][0], tBondOnly + tu[4][0], tNoop + tBondOnly + tu[4][0]);
    std::printf("L6-A %s\n", pass ? "PASS" : "FAIL");
    gmx5x::destroyBondedTopology(topo);
    return pass ? 0 : 1;
}
