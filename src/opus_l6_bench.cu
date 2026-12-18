// [OPUS] L6 bonded validation + timing on real TPR fixtures (Astra's CGL4 .cgl exports).
// FP64 host reference transcribes GROMACS main listed_forces/bonded.cpp (bonds, angles, idihs; A-state).
// GPU path: createBondedTopology -> remapBondedToSlots under a random slot permutation -> launchBonded.
// Build (VM, GPU slot):  nvcc -std=c++17 -O3 -arch=sm_89 -I src src/opus_l6_bench.cu -o opus_build/l6/bench
// Run:                   opus_build/l6/bench build/list/B.cgl [iters]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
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

using gmx5x::HostSystem;
using V3 = std::array<double, 3>;

static V3     sub(V3 a, V3 b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
static double dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static V3     cross(V3 a, V3 b)
{
    return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
static V3 scale(double s, V3 a) { return { s * a[0], s * a[1], s * a[2] }; }

struct Ref
{
    std::vector<double> f;
    double              eBond = 0, eAngle = 0, eIdih = 0;
    double              vir[6] = { 0, 0, 0, 0, 0, 0 };
    int                 counts[3] = { 0, 0, 0 };
};

static Ref reference(const HostSystem& s)
{
    const int n = s.size();
    Ref       r;
    r.f.assign(3 * n, 0.0);
    auto pos = [&](int a) { return V3{ s.x[a].x, s.x[a].y, s.x[a].z }; };
    auto dx  = [&](int a, int b) {
        V3 d = sub(pos(a), pos(b));
        for (int k = 0; k < 3; k++) d[k] -= s.box[k] * std::nearbyint(d[k] / s.box[k]);
        return d;
    };
    auto add = [&](int a, V3 v) {
        for (int k = 0; k < 3; k++) r.f[3 * a + k] += v[k];
    };
    auto vir = [&](V3 d, V3 fv) {
        r.vir[0] += -0.5 * d[0] * fv[0];
        r.vir[1] += -0.5 * d[1] * fv[1];
        r.vir[2] += -0.5 * d[2] * fv[2];
        r.vir[3] += -0.5 * d[0] * fv[1];
        r.vir[4] += -0.5 * d[0] * fv[2];
        r.vir[5] += -0.5 * d[1] * fv[2];
    };
    const double deg2rad = M_PI / 180.0;
    for (const auto& b : s.bonded)
    {
        const std::string name(b.name);
        const int*        a = b.atoms;
        if (name == "BONDS")
        {
            const V3     d  = dx(a[0], a[1]);
            const double r2 = dot(d, d);
            if (r2 == 0) continue;
            const double rr = std::sqrt(r2), ddr = rr - b.p[0];
            r.eBond += 0.5 * b.p[1] * ddr * ddr;
            const V3 fi = scale(-b.p[1] * ddr / rr, d);
            add(a[0], fi);
            add(a[1], scale(-1, fi));
            vir(d, fi);
            r.counts[0]++;
        }
        else if (name == "ANGLES")
        {
            const V3     rij = dx(a[0], a[1]), rkj = dx(a[2], a[1]);
            const double ipa = dot(rij, rij), ipb = dot(rkj, rkj);
            double       c   = dot(rij, rkj) / std::sqrt(ipa * ipb);
            c                = std::min(1.0, std::max(-1.0, c));
            const double th = std::acos(c), dth = th - b.p[0] * deg2rad;
            r.eAngle += 0.5 * b.p[1] * dth * dth;
            const double dVdt = -b.p[1] * dth;
            if (c * c < 1)
            {
                const double st = dVdt / std::sqrt(1 - c * c), sth = st * c;
                const double cik = st / std::sqrt(ipa * ipb), cii = sth / ipa, ckk = sth / ipb;
                const V3     fi = scale(-1, sub(scale(cik, rkj), scale(cii, rij)));
                const V3     fk = scale(-1, sub(scale(cik, rij), scale(ckk, rkj)));
                add(a[0], fi);
                add(a[1], scale(-1, V3{ fi[0] + fk[0], fi[1] + fk[1], fi[2] + fk[2] }));
                add(a[2], fk);
                vir(rij, fi);
                vir(rkj, fk);
            }
            r.counts[1]++;
        }
        else if (name == "IDIHS")
        {
            const V3 rij = dx(a[0], a[1]), rkj = dx(a[2], a[1]), rkl = dx(a[2], a[3]);
            const V3 m = cross(rij, rkj), nn = cross(rkj, rkl);
            double   phi = std::atan2(std::sqrt(dot(cross(m, nn), cross(m, nn))), dot(m, nn));
            if (dot(rij, nn) < 0) phi = -phi;
            double dp = phi - b.p[0] * deg2rad;
            dp -= 2 * M_PI * std::floor((dp + M_PI) / (2 * M_PI));
            r.eIdih += 0.5 * b.p[1] * dp * dp;
            const double ddphi = b.p[1] * dp;
            const double iprm = dot(m, m), iprn = dot(nn, nn), nrkj2 = dot(rkj, rkj);
            const double nrkj = std::sqrt(nrkj2);
            const V3     fi = scale(-ddphi * nrkj / iprm, m), fl = scale(ddphi * nrkj / iprn, nn);
            const double p = dot(rij, rkj) / nrkj2, q = dot(rkl, rkj) / nrkj2;
            const V3     sv = sub(scale(p, fi), scale(q, fl));
            const V3     fj = sub(fi, sv), fk = { fl[0] + sv[0], fl[1] + sv[1], fl[2] + sv[2] };
            add(a[0], fi);
            add(a[1], scale(-1, fj));
            add(a[2], scale(-1, fk));
            add(a[3], fl);
            vir(rij, fi);
            vir(rkj, scale(-1, fk));
            vir(sub(rkj, rkl), fl);
            r.counts[2]++;
        }
    }
    return r;
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s fixture.cgl [iters]\n", argv[0]);
        return 2;
    }
    const int        iters = argc > 2 ? std::atoi(argv[2]) : 500;
    HostSystem       s     = HostSystem::load(argv[1]);
    for (auto& a : s.x) // put_atoms_in_box as at an NS step
    {
        float* c[3] = { &a.x, &a.y, &a.z };
        for (int d = 0; d < 3; d++)
        {
            const float L = float(s.box[d]);
            while (*c[d] < 0.0F) *c[d] += L;
            while (*c[d] >= L) *c[d] -= L;
        }
    }
    const int        n     = s.size();
    int              shown[64] = { 0 };
    for (const auto& b : s.bonded)
    {
        const int k = std::min(63, b.ftype);
        if (shown[k]++ < 2)
            std::printf("  sample ftype=%d %-10s nAtoms=%d nParams=%d atoms=%d,%d,%d,%d p=%.5g %.5g %.5g %.5g\n", b.ftype,
                        b.name, b.nAtoms, b.nParams, b.atoms[0], b.atoms[1], b.atoms[2], b.atoms[3], b.p[0], b.p[1],
                        b.p[2], b.p[3]);
    }
    const Ref ref = reference(s);
    std::printf("reference: bonds %d angles %d idihs %d  E_bond %.6f E_angle %.6f E_idih %.6f\n", ref.counts[0],
                ref.counts[1], ref.counts[2], ref.eBond, ref.eAngle, ref.eIdih);

    // Random slot permutation exercises remapBondedToSlots exactly like a post-NS Morton sort.
    std::vector<int> origOfSlot(n), slotOfOrig(n);
    std::iota(origOfSlot.begin(), origOfSlot.end(), 0);
    std::mt19937 rng(12345);
    std::shuffle(origOfSlot.begin(), origOfSlot.end(), rng);
    for (int sl = 0; sl < n; sl++) slotOfOrig[origOfSlot[sl]] = sl;
    std::vector<float4> hx(n);
    for (int sl = 0; sl < n; sl++)
    {
        const auto& p = s.x[origOfSlot[sl]];
        hx[sl]        = make_float4(p.x, p.y, p.z, 0.0F);
    }

    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    gmx5x::CgStep step{};
    float4 *      dx, *df;
    int*          dSlotOfOrig;
    double *      dBox, *dVir, *dPot;
    CK(cudaMalloc(&dx, n * sizeof(float4)));
    CK(cudaMalloc(&df, n * sizeof(float4)));
    CK(cudaMalloc(&dSlotOfOrig, n * sizeof(int)));
    CK(cudaMalloc(&dBox, 3 * sizeof(double)));
    CK(cudaMalloc(&dVir, 6 * sizeof(double)));
    CK(cudaMalloc(&dPot, 6 * sizeof(double)));
    CK(cudaMemcpy(dx, hx.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSlotOfOrig, slotOfOrig.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dBox, s.box.data(), 3 * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemset(df, 0, n * sizeof(float4)));
    CK(cudaMemset(dVir, 0, 6 * sizeof(double)));
    CK(cudaMemset(dPot, 0, 6 * sizeof(double)));
    step.nAtoms     = n;
    step.slots.x    = dx;
    step.slots.f    = df;
    step.box        = dBox;
    step.forceVir6  = dVir;
    step.potTerms6  = dPot;
    gmx5x::StepFlags flags{};
    flags.bCalcVir  = true;
    flags.bCalcEner = true;

    gmx5x::CgBondedTopology* topo = gmx5x::createBondedTopology(s, st);
    gmx5x::remapBondedToSlots(topo, dSlotOfOrig, st);
    gmx5x::launchBonded(step, flags, topo, st);
    CK(cudaStreamSynchronize(st));
    CK(cudaGetLastError());
    std::vector<float4> hf(n);
    double              hv[6], hp[6];
    CK(cudaMemcpy(hf.data(), df, n * sizeof(float4), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv, dVir, sizeof hv, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hp, dPot, sizeof hp, cudaMemcpyDeviceToHost));

    double fmax = 0, maxErr = 0, se = 0, sr = 0;
    for (double v : ref.f) fmax = std::max(fmax, std::fabs(v));
    for (int o = 0; o < n; o++)
        for (int k = 0; k < 3; k++)
        {
            const float  g = k == 0 ? hf[slotOfOrig[o]].x : k == 1 ? hf[slotOfOrig[o]].y : hf[slotOfOrig[o]].z;
            const double d = g - ref.f[3 * o + k];
            maxErr         = std::max(maxErr, std::fabs(d));
            se += d * d;
            sr += ref.f[3 * o + k] * ref.f[3 * o + k];
        }
    double vs = 0, ve = 0;
    for (int k = 0; k < 6; k++) vs = std::max(vs, std::fabs(ref.vir[k]));
    for (int k = 0; k < 6; k++) ve = std::max(ve, std::fabs(hv[k] - ref.vir[k]));
    auto rel = [](double a, double b) { return std::fabs(a - b) / std::max(1e-30, std::fabs(b)); };
    std::printf("forces: max|err|/max|f| %.3e  rms rel %.3e   (max|f| %.3f)\n", maxErr / fmax, std::sqrt(se / std::max(1e-300, sr)), fmax);
    std::printf("energy rel err: bond %.3e angle %.3e idih %.3e  (GPU %.6f %.6f %.6f)\n", rel(hp[2], ref.eBond),
                rel(hp[3], ref.eAngle), ref.counts[2] ? rel(hp[5], ref.eIdih) : 0.0, hp[2], hp[3], hp[5]);
    std::printf("virial: ref (%.5f %.5f %.5f %.5f %.5f %.5f) gpu (%.5f %.5f %.5f %.5f %.5f %.5f) max err/scale %.3e\n",
                ref.vir[0], ref.vir[1], ref.vir[2], ref.vir[3], ref.vir[4], ref.vir[5], hv[0], hv[1], hv[2], hv[3],
                hv[4], hv[5], ve / vs);
    const bool pass = maxErr / fmax < 1e-4 && rel(hp[2], ref.eBond) < 1e-4 && rel(hp[3], ref.eAngle) < 1e-4
                      && (ref.counts[2] == 0 || rel(hp[5], ref.eIdih) < 1e-3) && ve / vs < 1e-4;

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto timeIt = [&](bool vir, bool ener) {
        gmx5x::StepFlags fl{};
        fl.bCalcVir  = vir;
        fl.bCalcEner = ener;
        for (int w = 0; w < 20; w++) gmx5x::launchBonded(step, fl, topo, st);
        CK(cudaEventRecord(e0, st));
        for (int it = 0; it < iters; it++) gmx5x::launchBonded(step, fl, topo, st);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return 1000.0 * ms / iters;
    };
    const double tPlain = timeIt(false, false), tVE = timeIt(true, true);
    CK(cudaEventRecord(e0, st));
    for (int it = 0; it < iters; it++) gmx5x::remapBondedToSlots(topo, dSlotOfOrig, st);
    CK(cudaEventRecord(e1, st));
    CK(cudaEventSynchronize(e1));
    float msRemap = 0;
    CK(cudaEventElapsedTime(&msRemap, e0, e1));
    std::printf("timing (back-to-back launches, includes launch gaps): plain %.2f us  vir+ener %.2f us  remap %.2f us\n",
                tPlain, tVE, 1000.0 * msRemap / iters);
    std::printf("L6 BONDED %s\n", pass ? "PASS" : "FAIL");
    gmx5x::destroyBondedTopology(topo);
    return pass ? 0 : 1;
}
