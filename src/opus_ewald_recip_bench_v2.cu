// Standalone parity + latency bench for src/opus_ewald_recip_v2.cuh (OPUS). No GROMACS, no mdrun.
// v2 bench = v1 bench (c15861bf99e2) with the v2 header; gates UNCHANGED (E/F rel_rms/vir/trace <= 1e-6, rel_max <= 1e-5).
//
// Build (no -use_fast_math):
//   nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -Wall,-Wextra,-Werror src/opus_ewald_recip_bench_v2.cu -o opus_recip_bench_v2
// Run:
//   ./opus_recip_bench results/astra_sysC/reference/charges.tsv --gro benchmarks/sp2_surf762_pme/prod.gro
//        [--tol 1e-6] [--alpha A --mmax M] [--iters 20000] [--splits 2,4,8] [--dump forces_gpu.f64]
//
// Accuracy check: GPU FP32 kernels vs FP64 direct sum over the SAME frozen k-set (isolates arithmetic error;
// truncation vs exact Ewald is the oracle's job). Exit 0 iff E_rel <= 1e-6, F rel_rms <= 1e-6, F rel_max <= 1e-5,
// virial rel <= 1e-6, trace consistent, and no failure bits. Timing: CUDA-graph replay of the 3-kernel sequence.
#include "opus_ewald_recip_v2.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace gmx5x::ewald;

static void ck(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
    {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

static bool readChargesTsv(const std::string& path, std::vector<int>& ids, std::vector<double>& q, std::vector<double>& x3)
{
    std::ifstream in(path);
    if (!in)
    {
        return false;
    }
    std::string line;
    std::getline(in, line); // header: id q x y z ...
    while (std::getline(in, line))
    {
        if (line.empty())
        {
            continue;
        }
        std::istringstream ss(line);
        int                id;
        double             qq, x, y, z;
        if (!(ss >> id >> qq >> x >> y >> z))
        {
            return false;
        }
        ids.push_back(id);
        q.push_back(qq);
        x3.push_back(x);
        x3.push_back(y);
        x3.push_back(z);
    }
    return !ids.empty();
}

static bool readGroBox(const std::string& path, double box[3])
{
    std::ifstream in(path);
    if (!in)
    {
        return false;
    }
    std::string line, last;
    while (std::getline(in, line))
    {
        if (!line.empty())
        {
            last = line;
        }
    }
    std::istringstream ss(last);
    std::vector<double> v;
    double              t;
    while (ss >> t)
    {
        v.push_back(t);
    }
    if (v.size() != 3 && v.size() != 9)
    {
        return false;
    }
    for (int d = 0; d < 9 && d < static_cast<int>(v.size()); ++d)
    {
        if (d >= 3 && v[d] != 0.0)
        {
            return false; // triclinic not supported by this kernel
        }
    }
    // GROMACS stores the box in float: mimic TPR precision
    for (int d = 0; d < 3; ++d)
    {
        box[d] = static_cast<double>(static_cast<float>(v[d]));
    }
    return true;
}

template<bool CalcEner, bool CalcVir, bool TraceOnly>
static float timeGraph(const RecipPlan& plan, const uint4* dU, const double* dBox, float4* dF, double* dScr, double* dVir,
                       int* dFail, int iters, cudaStream_t st)
{
    cudaGraph_t     g;
    cudaGraphExec_t ge;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "capture begin");
    launchRecip<CalcEner, CalcVir, TraceOnly, true>(plan, dU, dBox, nullptr, dF, dScr, dVir, dFail, st);
    ck(cudaStreamEndCapture(st, &g), "capture end");
    ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate");
    for (int i = 0; i < 200; ++i)
    {
        ck(cudaGraphLaunch(ge, st), "warm");
    }
    ck(cudaStreamSynchronize(st), "warm sync");
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "ev");
    ck(cudaEventCreate(&t1), "ev");
    ck(cudaEventRecord(t0, st), "rec");
    for (int i = 0; i < iters; ++i)
    {
        ck(cudaGraphLaunch(ge, st), "launch");
    }
    ck(cudaEventRecord(t1, st), "rec");
    ck(cudaEventSynchronize(t1), "sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1000.0f / iters;
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s charges.tsv --gro prod.gro | --box Lx Ly Lz [--tol T] [--alpha A --mmax M] "
                             "[--iters N] [--splits 2,4,8] [--dump out.f64] [--epsfac KE]\n", argv[0]);
        return 2;
    }
    std::string chargesPath = argv[1], groPath, dumpPath, splitsArg = "2,4,8";
    double      box[3] = { 0.0, 0.0, 0.0 }, tol = 1e-6, alphaArg = 0.0, mmaxArg = 0.0;
    double      ke    = static_cast<double>(static_cast<float>(c_one4PiEps0 / 15.0)); // overridden by --epsfac
    bool        keSet = false;
    int         iters = 20000;
    for (int i = 2; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--gro" && i + 1 < argc) groPath = argv[++i];
        else if (a == "--box" && i + 3 < argc) { box[0] = std::atof(argv[++i]); box[1] = std::atof(argv[++i]); box[2] = std::atof(argv[++i]); }
        else if (a == "--tol" && i + 1 < argc) tol = std::atof(argv[++i]);
        else if (a == "--alpha" && i + 1 < argc) alphaArg = std::atof(argv[++i]);
        else if (a == "--mmax" && i + 1 < argc) mmaxArg = std::atof(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--splits" && i + 1 < argc) splitsArg = argv[++i];
        else if (a == "--dump" && i + 1 < argc) dumpPath = argv[++i];
        else if (a == "--epsfac" && i + 1 < argc) { ke = std::atof(argv[++i]); keSet = true; }
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (!keSet)
    {
        std::printf("note: --epsfac not given; using float(ONE_4PI_EPS0/15) = %.10f (System C epsilon-r)\n", ke);
    }
    std::vector<int>    ids;
    std::vector<double> q, x3;
    if (!readChargesTsv(chargesPath, ids, q, x3))
    {
        std::fprintf(stderr, "cannot read %s\n", chargesPath.c_str());
        return 2;
    }
    if (!groPath.empty() && !readGroBox(groPath, box))
    {
        std::fprintf(stderr, "cannot read rectangular box from %s\n", groPath.c_str());
        return 2;
    }
    if (!(box[0] > 0 && box[1] > 0 && box[2] > 0))
    {
        std::fprintf(stderr, "box not set (use --gro or --box)\n");
        return 2;
    }
    const int M    = static_cast<int>(q.size());
    double    qsum = 0.0, q2 = 0.0;
    for (double v : q)
    {
        qsum += v;
        q2 += v * v;
    }
    if (std::fabs(qsum) > 1e-5)
    {
        std::fprintf(stderr, "net charge %.3e: tin-foil neutral contract violated\n", qsum);
        return 2;
    }
    const double lMin = std::min(box[0], std::min(box[1], box[2]));
    RecipParams  prm  = chooseRecipParams(lMin, tol);
    if (alphaArg > 0.0)
    {
        prm.alpha = alphaArg;
    }
    if (mmaxArg > 0.0)
    {
        prm.mMax = mmaxArg;
    }
    std::printf("opus_ewald_recip v%d\n", GMX5X_OPUS_EWALD_RECIP_VERSION);
    std::printf("M=%d sumq=%.1e sumq2=%.3f box=%.9f %.9f %.9f ke=%.10f\n", M, qsum, q2, box[0], box[1], box[2], ke);
    std::printf("params: alpha=%.6f rcElec=%.6f mMax=%.6f margin=%.3f (tol %.1e)\n", prm.alpha, prm.rcElec, prm.mMax,
                prm.margin, tol);

    std::vector<uint4> hU(M);
    for (int j = 0; j < M; ++j)
    {
        const float qf = static_cast<float>(q[j]);
        uint32_t    qb;
        std::memcpy(&qb, &qf, 4);
        hU[j] = make_uint4(coordToU32(x3[3 * j], 1.0 / box[0]), coordToU32(x3[3 * j + 1], 1.0 / box[1]),
                           coordToU32(x3[3 * j + 2], 1.0 / box[2]), qb);
    }
    // host reference uses the same quantized fractional coordinates as the GPU
    std::vector<double> xq(3 * M);
    for (int j = 0; j < M; ++j)
    {
        xq[3 * j]     = (static_cast<double>(hU[j].x) * c_invTwo32) * box[0];
        xq[3 * j + 1] = (static_cast<double>(hU[j].y) * c_invTwo32) * box[1];
        xq[3 * j + 2] = (static_cast<double>(hU[j].z) * c_invTwo32) * box[2];
    }
    const RecipKSet ks = buildRecipKSet(prm.mMax, box);
    std::printf("k-set: cols=%zu K_padded=%d K_valid=%d pairs=%zu tiles=%zu nzMax=%d\n", ks.cols.size(), ks.numK,
                ks.numKValid, ks.pairs.size(), ks.tileCols.size(), ks.nzMax);
    std::vector<double> fRef(3 * M, 0.0), vRef(6, 0.0), vTr(6, 0.0);
    const double        eRef = recipHostReferenceFP64(ks, prm.alpha, ke, box, M, xq.data(), q.data(), fRef.data(), vRef.data());
    recipHostReferenceFP64(ks, prm.alpha, ke, box, M, xq.data(), q.data(), nullptr, vTr.data(), true);
    double fRms = 0.0;
    for (int i = 0; i < 3 * M; ++i)
    {
        fRms += fRef[i] * fRef[i];
    }
    fRms = std::sqrt(fRms / M);
    std::printf("FP64 ref: E_recip_raw=%.10f vir=[%.6f %.6f %.6f %.6f %.6f %.6f] trace=%.6f F_rms=%.6f\n", eRef, vRef[0],
                vRef[1], vRef[2], vRef[3], vRef[4], vRef[5], vTr[0], fRms);

    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    uint4*  dU;
    double *dBox, *dScr, *dVir;
    float4* dF;
    int*    dFail;
    ck(cudaMalloc(&dU, sizeof(uint4) * M), "malloc");
    ck(cudaMalloc(&dBox, sizeof(double) * 3), "malloc");
    ck(cudaMalloc(&dScr, sizeof(double) * c_numScratchEner), "malloc");
    ck(cudaMalloc(&dVir, sizeof(double) * 6), "malloc");
    ck(cudaMalloc(&dF, sizeof(float4) * M), "malloc");
    ck(cudaMalloc(&dFail, sizeof(int)), "malloc");
    ck(cudaMemcpy(dU, hU.data(), sizeof(uint4) * M, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(dBox, box, sizeof(double) * 3, cudaMemcpyHostToDevice), "h2d");

    bool allOk = true;
    std::vector<int> splits;
    {
        std::stringstream ss(splitsArg);
        std::string       tok;
        while (std::getline(ss, tok, ','))
        {
            splits.push_back(std::max(1, std::atoi(tok.c_str())));
        }
    }
    for (int sp : splits)
    {
        RecipPlan plan;
        ck(createRecipPlan(&plan, M, ke, prm, box, sp), "createRecipPlan");
        // accuracy: full virial + energy
        ck(cudaMemset(dScr, 0, sizeof(double) * c_numScratchEner), "memset");
        ck(cudaMemset(dVir, 0, sizeof(double) * 6), "memset");
        ck(cudaMemset(dF, 0, sizeof(float4) * M), "memset");
        ck(cudaMemset(dFail, 0, sizeof(int)), "memset");
        launchRecip<true, true, false, true>(plan, dU, dBox, nullptr, dF, dScr, dVir, dFail, st);
        ck(cudaStreamSynchronize(st), "run");
        std::vector<float4> hF(M);
        double              hScr[c_numScratchEner], hVir[6];
        int                 hFail = 0;
        ck(cudaMemcpy(hF.data(), dF, sizeof(float4) * M, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(hScr, dScr, sizeof(hScr), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(hVir, dVir, sizeof(hVir), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(&hFail, dFail, sizeof(int), cudaMemcpyDeviceToHost), "d2h");
        double dRms = 0.0, dMax = 0.0;
        for (int j = 0; j < M; ++j)
        {
            const double dx = hF[j].x - fRef[3 * j], dy = hF[j].y - fRef[3 * j + 1], dz = hF[j].z - fRef[3 * j + 2];
            const double d2 = dx * dx + dy * dy + dz * dz;
            dRms += d2;
            dMax = std::max(dMax, std::sqrt(d2));
        }
        dRms               = std::sqrt(dRms / M);
        const double eRel  = std::fabs(hScr[3] - eRef) / std::fabs(eRef);
        double       vNorm = 0.0, vErr = 0.0;
        for (int c = 0; c < 6; ++c)
        {
            vNorm = std::max(vNorm, std::fabs(vRef[c]));
            vErr  = std::max(vErr, std::fabs(hVir[c] - vRef[c]));
        }
        // trace-only run
        ck(cudaMemset(dVir, 0, sizeof(double) * 6), "memset");
        launchRecip<false, true, true, true>(plan, dU, dBox, nullptr, dF, nullptr, dVir, dFail, st);
        ck(cudaStreamSynchronize(st), "run trace");
        double hTr[6];
        ck(cudaMemcpy(hTr, dVir, sizeof(hTr), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(&hFail, dFail, sizeof(int), cudaMemcpyDeviceToHost), "d2h");
        const double trErr = std::fabs(hTr[0] - vTr[0]) / std::fabs(vTr[0]);
        const bool   ok    = eRel <= 1e-6 && dRms / fRms <= 1e-6 && dMax / fRms <= 1e-5 && vErr / vNorm <= 1e-6
                        && trErr <= 1e-6 && hFail == 0 && hTr[1] == 0.0;
        allOk = allOk && ok;
        std::printf("[splits=%d x4] GPU vs FP64 same k-set: E=%.10f rel=%.2e | F rel_rms=%.2e rel_max=%.2e | vir rel=%.2e "
                    "| trace rel=%.2e | fail=0x%x -> %s\n",
                    sp, hScr[3], eRel, dRms / fRms, dMax / fRms, vErr / vNorm, trErr, hFail, ok ? "PASS" : "FAIL");
        if (!dumpPath.empty() && sp == splits.front())
        {
            // full-step forces (compact, original-id order of charges.tsv) as little-endian double [M][3]
            ck(cudaMemset(dF, 0, sizeof(float4) * M), "memset");
            launchRecip<false, false, false, true>(plan, dU, dBox, nullptr, dF, nullptr, nullptr, dFail, st);
            ck(cudaStreamSynchronize(st), "run dump");
            ck(cudaMemcpy(hF.data(), dF, sizeof(float4) * M, cudaMemcpyDeviceToHost), "d2h");
            std::vector<double> out(3 * M);
            for (int j = 0; j < M; ++j)
            {
                out[3 * j]     = hF[j].x;
                out[3 * j + 1] = hF[j].y;
                out[3 * j + 2] = hF[j].z;
            }
            std::ofstream fo(dumpPath, std::ios::binary);
            fo.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(sizeof(double) * out.size()));
            std::printf("dumped GPU recip forces to %s (%d x 3 doubles, alpha=%.6f mMax=%.6f)\n", dumpPath.c_str(), M,
                        prm.alpha, prm.mMax);
        }
        const float tF = timeGraph<false, false, false>(plan, dU, dBox, dF, dScr, dVir, dFail, iters, st);
        const float tT = timeGraph<false, true, true>(plan, dU, dBox, dF, dScr, dVir, dFail, iters, st);
        const float tE = timeGraph<true, true, false>(plan, dU, dBox, dF, dScr, dVir, dFail, iters, st);
        std::printf("[splits=%d x4] graph replay us/step: forces %.3f | +trace vir %.3f | +energy+full vir %.3f\n", sp, tF,
                    tT, tE);
        destroyRecipPlan(&plan);
    }
    cudaFree(dU);
    cudaFree(dBox);
    cudaFree(dScr);
    cudaFree(dVir);
    cudaFree(dF);
    cudaFree(dFail);
    cudaStreamDestroy(st);
    std::printf("%s\n", allOk ? "ALL PASS" : "SOME FAIL");
    return allOk ? 0 : 1;
}
