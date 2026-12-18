// [OPUS] L5 microbenchmark: CG LJ-only nonbonded kernels (src/opus_nonbonded.cuh) on real TPR fixtures
// (Astra's .cgl exports), with lists from Astra's DeviceList, checked against an FP64 host reference.
//
// Build on the VM inside a GPU slot (list.o from Astra's L3 build):
//   nvcc -std=c++17 -O3 -arch=sm_89 -I src src/opus_l5_bench.cu build/list/list.o -o opus_build/l5/bench
// Run:
//   opus_build/l5/bench build/list/B.cgl --tsv results/opus_l5_B.tsv
// Options: --ci 8,4,1  --modes exact,cluster  --full 0,1  --exact R_OUT,R_IN  --cluster R_OUT,R_IN
//          --stride S --cells 1|2 --iters N --bps BLOCKS_PER_SM [--rc R: override TPR rvdw/shifts]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "astra_device_list.cuh"
#include "astra_system.hpp"
#include "opus_nonbonded.cuh"

#define CK(call)                                                                                  \
    do                                                                                            \
    {                                                                                             \
        cudaError_t e_ = (call);                                                                  \
        if (e_ != cudaSuccess)                                                                    \
        {                                                                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

using gmx5x::HostSystem;

struct Reference
{
    std::vector<double> f; // 3n, original order
    double              energy = 0;
    double              vir[6] = { 0, 0, 0, 0, 0, 0 }; // xx yy zz xy xz yz
    long long           pairs  = 0;
};

static bool excluded(const HostSystem& s, int i, int j)
{
    const int* b = s.exclAtoms.data() + s.exclStart[i];
    const int* e = s.exclAtoms.data() + s.exclStart[i + 1];
    return std::binary_search(b, e, j);
}

// FP64 reference: cell list, minimum image, potential-shift LJ, exclusions, half pairs.
static Reference hostReference(const HostSystem& s, double rc, double dispShift, double repShift)
{
    const int    n = s.size();
    const double L[3] = { s.box[0], s.box[1], s.box[2] };
    int          nc[3];
    for (int d = 0; d < 3; d++)
    {
        nc[d] = static_cast<int>(std::floor(L[d] / rc));
        if (nc[d] < 3)
        {
            std::fprintf(stderr, "box too small for the reference cell list\n");
            std::exit(2);
        }
    }
    std::vector<int> cellOf(n), head(nc[0] * nc[1] * nc[2], -1), next(n, -1);
    for (int i = 0; i < n; i++)
    {
        int c[3];
        const double p[3] = { s.x[i].x, s.x[i].y, s.x[i].z };
        for (int d = 0; d < 3; d++)
        {
            double w = p[d] - L[d] * std::floor(p[d] / L[d]);
            c[d]     = std::min(nc[d] - 1, static_cast<int>(w / L[d] * nc[d]));
        }
        cellOf[i]    = (c[0] * nc[1] + c[1]) * nc[2] + c[2];
        next[i]      = head[cellOf[i]];
        head[cellOf[i]] = i;
    }
    Reference ref;
    ref.f.assign(3 * n, 0.0);
    const double rc2 = rc * rc;
    for (int i = 0; i < n; i++)
    {
        const int ci  = cellOf[i];
        const int cx = ci / (nc[1] * nc[2]), cy = (ci / nc[2]) % nc[1], cz = ci % nc[2];
        for (int ox = -1; ox <= 1; ox++)
            for (int oy = -1; oy <= 1; oy++)
                for (int oz = -1; oz <= 1; oz++)
                {
                    const int c2 = (((cx + ox + nc[0]) % nc[0]) * nc[1] + (cy + oy + nc[1]) % nc[1]) * nc[2]
                                   + (cz + oz + nc[2]) % nc[2];
                    for (int j = head[c2]; j >= 0; j = next[j])
                    {
                        if (j <= i)
                        {
                            continue;
                        }
                        double dx[3] = { double(s.x[i].x) - s.x[j].x, double(s.x[i].y) - s.x[j].y,
                                         double(s.x[i].z) - s.x[j].z };
                        for (int d = 0; d < 3; d++)
                        {
                            dx[d] -= L[d] * std::nearbyint(dx[d] / L[d]);
                        }
                        const double r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                        if (r2 >= rc2 || excluded(s, i, j))
                        {
                            continue;
                        }
                        const auto&  c     = s.lj[s.x[i].type * s.nTypes + s.x[j].type];
                        const double rinv2 = 1.0 / r2, rinv6 = rinv2 * rinv2 * rinv2;
                        const double fs    = (double(c.c12x12) * rinv6 - double(c.c6x6)) * rinv6 * rinv2;
                        for (int d = 0; d < 3; d++)
                        {
                            ref.f[3 * i + d] += fs * dx[d];
                            ref.f[3 * j + d] -= fs * dx[d];
                        }
                        ref.energy += double(c.c12x12) / 12.0 * (rinv6 * rinv6 + repShift)
                                      - double(c.c6x6) / 6.0 * (rinv6 + dispShift);
                        const double fv[3] = { fs * dx[0], fs * dx[1], fs * dx[2] };
                        ref.vir[0] += -0.5 * dx[0] * fv[0];
                        ref.vir[1] += -0.5 * dx[1] * fv[1];
                        ref.vir[2] += -0.5 * dx[2] * fv[2];
                        ref.vir[3] += -0.5 * dx[0] * fv[1];
                        ref.vir[4] += -0.5 * dx[0] * fv[2];
                        ref.vir[5] += -0.5 * dx[1] * fv[2];
                        ref.pairs++;
                    }
                }
    }
    return ref;
}

static std::vector<std::string> split(const std::string& s)
{
    std::vector<std::string> out;
    size_t                   b = 0;
    while (b <= s.size())
    {
        size_t e = s.find(',', b);
        if (e == std::string::npos)
        {
            e = s.size();
        }
        if (e > b)
        {
            out.push_back(s.substr(b, e - b));
        }
        b = e + 1;
    }
    return out;
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s fixture.cgl [options]\n", argv[0]);
        return 2;
    }
    const std::string fixture = argv[1];
    std::string       cis = "8,4,1", modes = "exact,cluster", fulls = "0,1", tsv, tprs = "1,2,4,8";
    double            rc = -1, exactOut = -1, exactIn = -1, clusterOut = -1, clusterIn = -1;
    int               stride = 4, cells = 2, iters = 200, bps = 4;
    for (int a = 2; a + 1 < argc; a += 2)
    {
        const std::string k = argv[a], v = argv[a + 1];
        if (k == "--ci") cis = v;
        else if (k == "--modes") modes = v;
        else if (k == "--full") fulls = v;
        else if (k == "--tpr") tprs = v;
        else if (k == "--tsv") tsv = v;
        else if (k == "--rc") rc = std::atof(v.c_str());
        else if (k == "--stride") stride = std::atoi(v.c_str());
        else if (k == "--cells") cells = std::atoi(v.c_str());
        else if (k == "--iters") iters = std::atoi(v.c_str());
        else if (k == "--bps") bps = std::atoi(v.c_str());
        else if (k == "--exact") { auto p = split(v); exactOut = std::atof(p.at(0).c_str()); exactIn = std::atof(p.at(1).c_str()); }
        else if (k == "--cluster") { auto p = split(v); clusterOut = std::atof(p.at(0).c_str()); clusterIn = std::atof(p.at(1).c_str()); }
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }

    HostSystem s = HostSystem::load(fixture);
    // put_atoms_in_box as at a GROMACS NS step (sim_util.cpp), per Astra's PBC parity note.
    for (auto& a : s.x)
    {
        float* c[3] = { &a.x, &a.y, &a.z };
        for (int d = 0; d < 3; d++)
        {
            const float L = float(s.box[d]);
            while (*c[d] < 0.0F) *c[d] += L;
            while (*c[d] >= L) *c[d] -= L;
        }
    }
    const int        n = s.size();
    if (!s.qAllZero)
    {
        std::fprintf(stderr, "refusing: the LJ-only kernel is exact only if every TPR charge is zero\n");
        return 3;
    }
    // Verlet radii from Astra's calcVerletBufferSize probe (results/astra_verlet_{A,B}.tsv), prune stride 4.
    const bool isA = (n == 5259);
    if (exactOut < 0) { exactOut = isA ? 1.411 : 1.841; exactIn = isA ? 1.153 : 1.170; }
    if (clusterOut < 0) { clusterOut = isA ? 1.366 : 1.758; clusterIn = exactIn; } // conservative inner
    // Cutoff and potential shifts exactly as GROMACS computed them (interaction_const_t, via the TPR).
    const bool   tprLj     = rc < 0;
    if (tprLj) rc = s.rvdw;
    const double dispShift = tprLj ? double(s.dispShift) : -1.0 / std::pow(rc, 6);
    const double repShift  = tprLj ? double(s.repShift) : -1.0 / std::pow(rc, 12);
    std::printf("fixture %s: n=%d nTypes=%d waterType=%d box=%.4f %.4f %.4f excl=%zu rc=%.3f\n", fixture.c_str(),
                n, s.nTypes, s.waterType, s.box[0], s.box[1], s.box[2], s.exclAtoms.size(), rc);

    const Reference ref = hostReference(s, rc, dispShift, repShift);
    double          fmax = 0;
    for (double v : ref.f) fmax = std::max(fmax, std::fabs(v));
    std::printf("reference: %lld pairs within rc, E_LJ=%.6f kJ/mol, vir=(%.4f %.4f %.4f %.4f %.4f %.4f), |f|max=%.3f\n",
                ref.pairs, ref.energy, ref.vir[0], ref.vir[1], ref.vir[2], ref.vir[3], ref.vir[4], ref.vir[5], fmax);

    // Host copies of the original-order particle data.
    std::vector<float4> hx(n), hv(n);
    for (int i = 0; i < n; i++)
    {
        int t = s.x[i].type;
        float tf;
        std::memcpy(&tf, &t, sizeof tf);
        hx[i] = make_float4(s.x[i].x, s.x[i].y, s.x[i].z, tf);
        hv[i] = make_float4(s.v[i].x, s.v[i].y, s.v[i].z, s.v[i].invMass);
    }
    std::vector<int>    ident(n);
    for (int i = 0; i < n; i++) ident[i] = i;
    std::vector<float2> hlj(s.nTypes * s.nTypes);
    for (size_t k = 0; k < hlj.size(); k++) hlj[k] = make_float2(s.lj[k].c6x6, s.lj[k].c12x12);

    gmx5x::CgSlots slots;
    CK(cudaMalloc(&slots.x, n * sizeof(float4)));
    CK(cudaMalloc(&slots.v, n * sizeof(float4)));
    CK(cudaMalloc(&slots.f, n * sizeof(float4)));
    CK(cudaMalloc(&slots.origOfSlot, n * sizeof(int)));
    CK(cudaMalloc(&slots.slotOfOrig, n * sizeof(int)));
    double *dBox, *dVir, *dPot;
    int *   dFail, *dExclStart, *dExclAtoms = nullptr;
    float2* dLj;
    CK(cudaMalloc(&dBox, 3 * sizeof(double)));
    CK(cudaMalloc(&dVir, 6 * sizeof(double)));
    CK(cudaMalloc(&dPot, 6 * sizeof(double)));
    CK(cudaMalloc(&dFail, sizeof(int)));
    CK(cudaMalloc(&dLj, hlj.size() * sizeof(float2)));
    CK(cudaMalloc(&dExclStart, (n + 1) * sizeof(int)));
    if (!s.exclAtoms.empty()) CK(cudaMalloc(&dExclAtoms, s.exclAtoms.size() * sizeof(int)));
    CK(cudaMemcpy(dBox, s.box.data(), 3 * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dLj, hlj.data(), hlj.size() * sizeof(float2), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dExclStart, s.exclStart.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    if (dExclAtoms) CK(cudaMemcpy(dExclAtoms, s.exclAtoms.data(), s.exclAtoms.size() * sizeof(int), cudaMemcpyHostToDevice));
    const gmx5x::CgExclusions excl{ dExclStart, dExclAtoms };

    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    FILE* out = tsv.empty() ? nullptr : std::fopen(tsv.c_str(), "w");
    const char* header =
            "system\tci\tmode\tfull\trlist_out\trlist_in\tnGroups\tnEntries\tlaneSlots\tactiveBits\tusefulPairVisits"
            "\tlaneEff\tbitEff\tus_plain\tus_virener\tus_prune\tGpairs_per_s\tmaxAbsErr_rel_fmax\trmsErr_rel\tE_relErr\tvir_maxRelErr\tfailure\n";
    if (out) std::fputs(header, out);
    std::printf("%s", header);

    for (const auto& ciS : split(cis))
        for (const auto& mode : split(modes))
            for (const auto& fullS : split(fulls))
            {
                const int  ci   = std::atoi(ciS.c_str());
                const bool full = fullS == "1";
                const bool exact = mode == "exact";
                gmx5x::CgListConfig cfg{ n,
                                         ci,
                                         float(exact ? exactOut : clusterOut),
                                         float(exact ? exactIn : clusterIn),
                                         stride,
                                         exact ? gmx5x::CgMaskMode::AtomExact : gmx5x::CgMaskMode::Cluster,
                                         full,
                                         cells };
                const int capacity = (ci == 8 ? 2048 : ci == 4 ? 1024 : 512) * (full ? 2 : 1);
                CK(cudaMemcpy(slots.x, hx.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(slots.v, hv.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
                CK(cudaMemset(slots.f, 0, n * sizeof(float4)));
                CK(cudaMemcpy(slots.origOfSlot, ident.data(), n * sizeof(int), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(slots.slotOfOrig, ident.data(), n * sizeof(int), cudaMemcpyHostToDevice));
                gmx5x::DeviceList list(cfg, capacity);
                list.rebuild(slots, dBox, excl, st);
                list.prune(slots.x, dBox, st);
                const int lerr = list.getError(st);
                if (lerr != 0)
                {
                    std::printf("%s\t%d\t%s\t%d\tLIST_ERROR %d\n", isA ? "A" : "B", ci, mode.c_str(), int(full), lerr);
                    continue;
                }
                gmx5x::CgPairList hl;
                CK(cudaMemcpy(&hl, list.inner(), sizeof hl, cudaMemcpyDeviceToHost));
                std::vector<int>      rowStart(hl.nGroups + 1);
                std::vector<uint32_t> entries(hl.nEntries);
                CK(cudaMemcpy(rowStart.data(), hl.rowStart, rowStart.size() * sizeof(int), cudaMemcpyDeviceToHost));
                if (hl.nEntries) CK(cudaMemcpy(entries.data(), hl.entries, entries.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                long long bits = 0;
                for (uint32_t e : entries) bits += __builtin_popcount(e & 0xffU);
                const long long laneSlots = static_cast<long long>(hl.nEntries) * ci;
                const long long useful    = ref.pairs * (full ? 2 : 1);

                gmx5x::opus_nb::NbParams p{};
                p.x = slots.x; p.f = slots.f; p.list = list.inner(); p.box = dBox; p.lj = dLj;
                p.forceVir6 = dVir; p.potTerms6 = dPot; p.failure = dFail; p.nAtoms = n; p.nTypes = s.nTypes;
                p.cutoff2 = float(rc * rc); p.dispShift = float(dispShift); p.repShift = float(repShift);

                // Correctness (energy + virial variant).
                CK(cudaMemsetAsync(slots.f, 0, n * sizeof(float4), st));
                CK(cudaMemsetAsync(dVir, 0, 6 * sizeof(double), st));
                CK(cudaMemsetAsync(dPot, 0, 6 * sizeof(double), st));
                CK(cudaMemsetAsync(dFail, 0, sizeof(int), st));
                gmx5x::opus_nb::launchNbLj(p, ci, full, true, true, st, bps);
                CK(cudaStreamSynchronize(st));
                CK(cudaGetLastError());
                std::vector<float4> hf(n);
                std::vector<int>    orig(n);
                double              hvir[6], hpot[6];
                int                 hfail = 0;
                CK(cudaMemcpy(hf.data(), slots.f, n * sizeof(float4), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(orig.data(), slots.origOfSlot, n * sizeof(int), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hvir, dVir, sizeof hvir, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hpot, dPot, sizeof hpot, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&hfail, dFail, sizeof hfail, cudaMemcpyDeviceToHost));
                double maxAbs = 0, se = 0, sr = 0;
                for (int sl = 0; sl < n; sl++)
                {
                    const int    o    = orig[sl];
                    const double d[3] = { hf[sl].x - ref.f[3 * o], hf[sl].y - ref.f[3 * o + 1], hf[sl].z - ref.f[3 * o + 2] };
                    for (int k = 0; k < 3; k++)
                    {
                        maxAbs = std::max(maxAbs, std::fabs(d[k]));
                        se += d[k] * d[k];
                        sr += ref.f[3 * o + k] * ref.f[3 * o + k];
                    }
                }
                double virErr = 0, virScale = 0;
                for (int k = 0; k < 6; k++) virScale = std::max(virScale, std::fabs(ref.vir[k]));
                for (int k = 0; k < 6; k++) virErr = std::max(virErr, std::fabs(hvir[k] - ref.vir[k]) / virScale);
                const double eErr = std::fabs(hpot[0] - ref.energy) / std::max(1e-30, std::fabs(ref.energy));

                // Timing: kernel only (forces keep accumulating; irrelevant for timing).
                auto timeIt = [&](bool vir, bool ener) {
                    for (int w = 0; w < 10; w++) gmx5x::opus_nb::launchNbLj(p, ci, full, vir, ener, st, bps);
                    CK(cudaEventRecord(ev0, st));
                    for (int it = 0; it < iters; it++) gmx5x::opus_nb::launchNbLj(p, ci, full, vir, ener, st, bps);
                    CK(cudaEventRecord(ev1, st));
                    CK(cudaEventSynchronize(ev1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return 1000.0 * ms / iters;
                };
                const double tPlain = timeIt(false, false);
                const double tVE    = timeIt(true, true);
                for (int w = 0; w < 5; w++) list.prune(slots.x, dBox, st);
                CK(cudaEventRecord(ev0, st));
                for (int it = 0; it < iters; it++) list.prune(slots.x, dBox, st);
                CK(cudaEventRecord(ev1, st));
                CK(cudaEventSynchronize(ev1));
                float msPrune = 0;
                CK(cudaEventElapsedTime(&msPrune, ev0, ev1));
                const double tPrune = 1000.0 * msPrune / iters;
                CK(cudaGetLastError());

                char line[1024];
                std::snprintf(line, sizeof line,
                              "%s\t%d\t%s\t%d\t%.3f\t%.3f\t%d\t%d\t%lld\t%lld\t%lld\t%.3f\t%.3f\t%.2f\t%.2f\t%.2f\t%.1f\t%.2e\t%.2e\t%.2e\t%.2e\t%d\n",
                              isA ? "A" : "B", ci, mode.c_str(), int(full), cfg.outer, cfg.inner, hl.nGroups,
                              hl.nEntries, laneSlots, bits, useful, double(useful) / std::max(1LL, laneSlots),
                              double(useful) / std::max(1LL, bits), tPlain, tVE, tPrune,
                              double(laneSlots) / (tPlain * 1e3), maxAbs / fmax, std::sqrt(se / sr), eErr, virErr, hfail);
                std::fputs(line, stdout);
                if (out) std::fputs(line, out);

                // Thread-group-per-row kernel variants (Ci=1 full lists only): correctness + timing.
                if (ci == 1 && full)
                    for (const auto& tS : split(tprs))
                    {
                        const int tpr = std::atoi(tS.c_str());
                        CK(cudaMemsetAsync(slots.f, 0, n * sizeof(float4), st));
                        CK(cudaMemsetAsync(dVir, 0, 6 * sizeof(double), st));
                        CK(cudaMemsetAsync(dPot, 0, 6 * sizeof(double), st));
                        CK(cudaMemsetAsync(dFail, 0, sizeof(int), st));
                        gmx5x::opus_nb::launchNbLjRow(p, hl.nGroups, tpr, true, true, st);
                        CK(cudaStreamSynchronize(st));
                        CK(cudaGetLastError());
                        CK(cudaMemcpy(hf.data(), slots.f, n * sizeof(float4), cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(hvir, dVir, sizeof hvir, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(hpot, dPot, sizeof hpot, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(&hfail, dFail, sizeof hfail, cudaMemcpyDeviceToHost));
                        double mx = 0, ve = 0;
                        for (int sl = 0; sl < n; sl++)
                        {
                            const int o = orig[sl];
                            mx = std::max({ mx, std::fabs(hf[sl].x - ref.f[3 * o]), std::fabs(hf[sl].y - ref.f[3 * o + 1]),
                                            std::fabs(hf[sl].z - ref.f[3 * o + 2]) });
                        }
                        for (int k = 0; k < 6; k++) ve = std::max(ve, std::fabs(hvir[k] - ref.vir[k]) / virScale);
                        auto timeRow = [&](bool vir, bool ener) {
                            for (int w = 0; w < 10; w++) gmx5x::opus_nb::launchNbLjRow(p, hl.nGroups, tpr, vir, ener, st);
                            CK(cudaEventRecord(ev0, st));
                            for (int it = 0; it < iters; it++) gmx5x::opus_nb::launchNbLjRow(p, hl.nGroups, tpr, vir, ener, st);
                            CK(cudaEventRecord(ev1, st));
                            CK(cudaEventSynchronize(ev1));
                            float ms = 0;
                            CK(cudaEventElapsedTime(&ms, ev0, ev1));
                            return 1000.0 * ms / iters;
                        };
                        const double rp = timeRow(false, false), rv = timeRow(true, true);
                        std::snprintf(line, sizeof line, "%s\t1\t%s-row%d\t1\tplain %.2f us\tvirener %.2f us\tmaxAbsErr_rel_fmax %.2e\tE_relErr %.2e\tvir %.2e\tfailure %d\n",
                                      isA ? "A" : "B", mode.c_str(), tpr, rp, rv, mx / fmax,
                                      std::fabs(hpot[0] - ref.energy) / std::fabs(ref.energy), ve, hfail);
                        std::fputs(line, stdout);
                        if (out) std::fputs(line, out);
                    }
            }
    if (out) std::fclose(out);
    return 0;
}
