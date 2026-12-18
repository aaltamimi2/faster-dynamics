// Standalone end-to-end GPU parity, exclusion, bounds-guard, CUDA-graph, and latency test
// for src/neon_ewald_plan.cuh (combining neon_sparse_ewald.cuh + opus_ewald_recip.cuh).
//
// Compile WITHOUT -use_fast_math:
//   nvcc -O3 -std=c++17 -arch=sm_89 -DGMX5X_EWALD -DGMX5X_LIST_V10 -DGMX5X_LIST_V12
//        -DGMX5X_DIRECT_ROWS -Isrc -Xcompiler -Wall,-Wextra,-Werror
//        src/neon_ewald_plan_test.cu -o neon_ewald_plan_test
#include "neon_ewald_plan.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace gmx5x;

static void ck(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
    {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct ChargeRow
{
    int    orig;
    float  q;
    double x, y, z;
};

static std::vector<ChargeRow> loadChargesTsv(const std::string& path)
{
    std::ifstream in(path);
    if (!in.good())
    {
        std::fprintf(stderr, "Cannot open %s\n", path.c_str());
        std::exit(2);
    }
    std::string            line;
    std::getline(in, line); // header
    std::vector<ChargeRow> rows;
    while (std::getline(in, line))
    {
        if (line.empty()) continue;
        std::istringstream iss(line);
        ChargeRow          r{};
        double             mass = 0.0;
        int                type = 0;
        if (iss >> r.orig >> r.q >> r.x >> r.y >> r.z >> mass >> type)
        {
            rows.push_back(r);
        }
    }
    return rows;
}

static std::vector<double> loadF64(const std::string& path, size_t count)
{
    std::ifstream in(path, std::ios::binary);
    if (!in.good()) return {};
    std::vector<double> v(count);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(double)));
    return in.good() ? v : std::vector<double>{};
}

int main(int argc, char** argv)
{
    const std::string chargesPath = (argc > 1) ? argv[1] : "results/astra_sysC/reference/charges.tsv";
    const std::string oracleFPath = (argc > 2) ? argv[2] : "results/opus_sysC/coul_forces_exact.f64";
    const int         iters       = (argc > 3) ? std::atoi(argv[3]) : 500;
    const auto        rows        = loadChargesTsv(chargesPath);
    const int         M           = static_cast<int>(rows.size());
    const int         N           = 90483;
    const double      boxH[3]     = { 21.998029708862305, 21.998029708862305, 21.998029708862305 };
    const double      ke          = static_cast<double>(static_cast<float>(138.93545764438198 / 15.0));
    const double      rcStock     = static_cast<double>(static_cast<float>(1.1));
    const double      betaStock   = static_cast<double>(static_cast<float>(2.839466613037109));
    const double      shiftStock  = std::erfc(betaStock * rcStock) / rcStock;

    std::vector<int>    orig(M);
    std::vector<float>  q(M);
    std::vector<int>    exclStart(M + 1, 0);
    std::vector<int>    slotOfOrig(N);
    std::vector<float4> xSlot(N, make_float4(0, 0, 0, 0));
    for (int i = 0; i < N; ++i)
    {
        // Deterministic non-trivial permutation (coprime stride mod N; gcd(7919, 90483) = 1).
        slotOfOrig[i] = static_cast<int>((static_cast<long long>(i) * 7919LL + 13LL) % N);
    }
    double sumQ2 = 0.0;
    for (int m = 0; m < M; ++m)
    {
        orig[m]             = rows[m].orig;
        q[m]                = rows[m].q;
        sumQ2 += static_cast<double>(q[m]) * static_cast<double>(q[m]);
        const int sl        = slotOfOrig[orig[m]];
        xSlot[sl]           = make_float4(static_cast<float>(rows[m].x),
                                          static_cast<float>(rows[m].y),
                                          static_cast<float>(rows[m].z),
                                          0.0f);
    }

    int*    dOrig = nullptr;
    int*    dSlot = nullptr;
    int*    dExSt = nullptr;
    int*    dFail = nullptr;
    float*  dQ    = nullptr;
    float4* dX    = nullptr;
    float4* dF    = nullptr;
    double* dBox  = nullptr;
    double* dVir  = nullptr;
    double* dPot  = nullptr;
    ck(cudaMalloc(&dOrig, M * sizeof(int)), "mOrig");
    ck(cudaMalloc(&dSlot, N * sizeof(int)), "mSlot");
    ck(cudaMalloc(&dExSt, (M + 1) * sizeof(int)), "mExSt");
    ck(cudaMalloc(&dFail, sizeof(int)), "mFail");
    ck(cudaMalloc(&dQ, M * sizeof(float)), "mQ");
    ck(cudaMalloc(&dX, N * sizeof(float4)), "mX");
    ck(cudaMalloc(&dF, N * sizeof(float4)), "mF");
    ck(cudaMalloc(&dBox, 3 * sizeof(double)), "mBox");
    ck(cudaMalloc(&dVir, 6 * sizeof(double)), "mVir");
    ck(cudaMalloc(&dPot, 7 * sizeof(double)), "mPot");
    ck(cudaMemcpy(dOrig, orig.data(), M * sizeof(int), cudaMemcpyHostToDevice), "cOrig");
    ck(cudaMemcpy(dSlot, slotOfOrig.data(), N * sizeof(int), cudaMemcpyHostToDevice), "cSlot");
    ck(cudaMemcpy(dExSt, exclStart.data(), (M + 1) * sizeof(int), cudaMemcpyHostToDevice), "cExSt");
    ck(cudaMemcpy(dQ, q.data(), M * sizeof(float), cudaMemcpyHostToDevice), "cQ");
    ck(cudaMemcpy(dX, xSlot.data(), N * sizeof(float4), cudaMemcpyHostToDevice), "cX");
    ck(cudaMemcpy(dBox, boxH, 3 * sizeof(double), cudaMemcpyHostToDevice), "cBox");

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "stream");

    CgEwaldInput e{};
    e.nCharged    = M;
    e.chargedOrig = dOrig;
    e.chargedQ    = dQ;
    e.exclStart   = dExSt;
    e.exclAtoms   = nullptr;
    e.nExcl       = 0;
    e.epsfac      = ke;
    e.betaStock   = betaStock;
    e.rcStock     = rcStock;
    e.shiftStock  = shiftStock;
    e.sumQ2       = sumQ2;
    e.plan        = createSparseEwaldPlan(e, boxH, stream);
    if (!e.plan)
    {
        std::fprintf(stderr, "FAIL: createSparseEwaldPlan returned nullptr\n");
        return 1;
    }
    const auto info = getSparseEwaldPlanInfo(e.plan);
    std::printf("PLAN M=%d alpha=%.6f rcElec=%.6f mMax=%.6f margin=%.3f K_valid=%d K=%d cols=%d nzMax=%d splitJ=%d rSplit=%d\n",
                info.numCharged, info.alpha, info.rcElec, info.mMax, info.margin, info.numKValid, info.numK,
                info.numCols, info.nzMax, info.splitJ, info.recipSplitBlocks);

    CgStep s{};
    s.nAtoms           = N;
    s.slots.x          = dX;
    s.slots.f          = dF;
    s.slots.slotOfOrig = dSlot;
    s.box              = dBox;
    s.forceVir6        = dVir;
    s.potTerms6        = dPot;
    s.failure          = dFail;
    s.isotropic        = true;

    int fails = 0;
    auto check = [&](bool ok, const char* msg) {
        std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", msg);
        if (!ok) ++fails;
    };

    // 1. Full energy + virial + forces parity vs Opus FP64 oracle (plus repeat to verify scratch reset).
    // Supports either full-system [N*3] (indexed by orig[m]) or compact [M*3] binary .f64 dumps.
    std::vector<double> fRef = loadF64(oracleFPath, static_cast<size_t>(N) * 3U);
    const bool          fRefIsFull = !fRef.empty();
    if (!fRefIsFull)
    {
        fRef = loadF64(oracleFPath, static_cast<size_t>(M) * 3U);
    }
    StepFlags  fFull{};
    fFull.bCalcEner = true;
    fFull.bCalcVir  = true;
    for (int rep = 0; rep < 2; ++rep)
    {
        ck(cudaMemsetAsync(dF, 0, N * sizeof(float4), stream), "zF");
        ck(cudaMemsetAsync(dVir, 0, 6 * sizeof(double), stream), "zV");
        ck(cudaMemsetAsync(dPot, 0, 7 * sizeof(double), stream), "zP");
        ck(cudaMemsetAsync(dFail, 0, sizeof(int), stream), "zFail");
        launchSparseEwald(s, fFull, e, stream);
        ck(cudaStreamSynchronize(stream), "syncFull");
        double hPot[7], hVir[6];
        int    hFail = -1;
        ck(cudaMemcpy(hPot, dPot, 7 * sizeof(double), cudaMemcpyDeviceToHost), "gP");
        ck(cudaMemcpy(hVir, dVir, 6 * sizeof(double), cudaMemcpyDeviceToHost), "gV");
        ck(cudaMemcpy(&hFail, dFail, sizeof(int), cudaMemcpyDeviceToHost), "gFail");
        const double cSr  = hPot[1];
        const double cRec = hPot[6];
        const double cTot = cSr + cRec;
        std::printf("  rep=%d fail=%d CoulSR=%.6f CoulRec=%.6f CoulTot=%.6f vir=[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f]\n",
                    rep, hFail, cSr, cRec, cTot, hVir[0], hVir[1], hVir[2], hVir[3], hVir[4], hVir[5]);
        check(hFail == 0, "System C failure == 0");
        check(std::fabs(cSr - (-18220.799543)) < 0.01, "CoulSR matches Opus oracle within 0.01 kJ/mol");
        check(std::fabs(cTot - (-11229.514016 + 0.039070)) < 0.01, "CoulTot (shifted) matches Opus oracle within 0.01 kJ/mol");
        const double vRef[6] = { 1756.787604, 2015.705570, 1842.263833, 34.389574, 7.595648, 116.989224 };
        double       maxDv   = 0.0;
        for (int k = 0; k < 6; ++k) maxDv = std::fmax(maxDv, std::fabs(hVir[k] - vRef[k]));
        std::printf("  max |dVir| = %.6f kJ/mol\n", maxDv);
        check(maxDv < 0.02, "Virial6 matches Opus oracle within 0.02 kJ/mol");
        if (rep == 0 && !fRef.empty())
        {
            std::vector<float4> hF(N);
            ck(cudaMemcpy(hF.data(), dF, N * sizeof(float4), cudaMemcpyDeviceToHost), "gF");
            double sum2 = 0.0, ref2 = 0.0, maxC = 0.0;
            for (int m = 0; m < M; ++m)
            {
                const float4 fm = hF[slotOfOrig[orig[m]]];
                const size_t ri = static_cast<size_t>(fRefIsFull ? orig[m] : m) * 3U;
                const double dx = fm.x - fRef[ri + 0];
                const double dy = fm.y - fRef[ri + 1];
                const double dz = fm.z - fRef[ri + 2];
                sum2 += dx * dx + dy * dy + dz * dz;
                ref2 += fRef[ri] * fRef[ri] + fRef[ri + 1] * fRef[ri + 1] + fRef[ri + 2] * fRef[ri + 2];
                maxC = std::fmax(maxC, std::fmax(std::fabs(dx), std::fmax(std::fabs(dy), std::fabs(dz))));
            }
            // Verify untouched neutral slot stayed zero
            std::vector<char> isC(N, 0);
            for (int m = 0; m < M; ++m) isC[slotOfOrig[orig[m]]] = 1;
            double maxN = 0.0;
            for (int i = 0; i < N; ++i)
            {
                if (!isC[i])
                {
                    maxN = std::fmax(maxN, std::fmax(std::fabs(hF[i].x), std::fmax(std::fabs(hF[i].y), std::fabs(hF[i].z))));
                }
            }
            const double relL2 = std::sqrt(sum2 / ref2);
            const double rmsC  = std::sqrt(sum2 / M);
            std::printf("  FORCE vs oracle: relL2=%.3e rmsC=%.3e maxComp=%.3e maxNeutral=%.3e\n", relL2, rmsC, maxC, maxN);
            check(relL2 < 1e-5 && maxC < 1e-3 && maxN == 0.0, "Charged forces match FP64 oracle & neutral slots untouched");
        }
    }

    // 2. TraceOnly virial parity + CUDA graph capture & replay
    StepFlags fTr{};
    fTr.bCalcVir = true;
    ck(cudaMemsetAsync(dVir, 0, 6 * sizeof(double), stream), "zVtr");
    ck(cudaMemsetAsync(dF, 0, N * sizeof(float4), stream), "zFtr");
    cudaGraph_t     g = nullptr;
    cudaGraphExec_t ge = nullptr;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capBeg");
    launchSparseEwald(s, fTr, e, stream);
    ck(cudaStreamEndCapture(stream, &g), "capEnd");
    ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "capInst");
    ck(cudaGraphLaunch(ge, stream), "capRun");
    ck(cudaStreamSynchronize(stream), "capSync");
    double hVtr[6];
    ck(cudaMemcpy(hVtr, dVir, 6 * sizeof(double), cudaMemcpyDeviceToHost), "gVtr");
    const double trRef = 1756.787604 + 2015.705570 + 1842.263833;
    std::printf("  TraceOnly graph: v0=%.6f ref=%.6f diff=%.6f\n", hVtr[0], trRef, hVtr[0] - trRef);
    check(std::fabs(hVtr[0] - trRef) < 0.02, "TraceOnly CUDA graph virial matches trace");
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);

    // 3. Synthetic nExcl > 0 test (M=6, box=10, 2 bonded charged pairs: (0,1) and (2,3))
    {
        const int    ms      = 6;
        const double bs[3]   = { 10.0, 10.0, 10.0 };
        const double xs[18]  = { 1.0, 1.0, 1.0, 1.4, 1.0, 1.0, 5.0, 2.0, 3.0, 5.0, 2.5, 3.0, 8.0, 7.0, 2.0, 2.0, 8.0, 7.0 };
        const float  qs[6]   = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
        const double qd[6]   = { 1.0, -1.0, 1.0, -1.0, 1.0, -1.0 };
        const int    os[6]   = { 0, 1, 2, 3, 4, 5 };
        const int    exS[7]  = { 0, 1, 2, 3, 4, 4, 4 };
        const int    exA[4]  = { 1, 0, 3, 2 };
        const int    exP[4]  = { 0, 1, 2, 3 };
        float4       xhs[6];
        for (int i = 0; i < ms; ++i) xhs[i] = make_float4(float(xs[3 * i]), float(xs[3 * i + 1]), float(xs[3 * i + 2]), 0.0f);
        int *oD, *esD, *eaD, *flD;
        float* qD;
        float4 *xD, *fD;
        double *bD, *vD, *pD;
        ck(cudaMalloc(&oD, 6 * 4), "so"); ck(cudaMalloc(&esD, 7 * 4), "ses"); ck(cudaMalloc(&eaD, 4 * 4), "sea"); ck(cudaMalloc(&flD, 4), "sfl");
        ck(cudaMalloc(&qD, 6 * 4), "sq"); ck(cudaMalloc(&xD, 6 * 16), "sx"); ck(cudaMalloc(&fD, 6 * 16), "sf");
        ck(cudaMalloc(&bD, 24), "sb"); ck(cudaMalloc(&vD, 48), "sv"); ck(cudaMalloc(&pD, 56), "sp");
        ck(cudaMemcpy(oD, os, 24, cudaMemcpyHostToDevice), "co");
        ck(cudaMemcpy(esD, exS, 28, cudaMemcpyHostToDevice), "ces");
        ck(cudaMemcpy(eaD, exA, 16, cudaMemcpyHostToDevice), "cea");
        ck(cudaMemcpy(qD, qs, 24, cudaMemcpyHostToDevice), "cq");
        ck(cudaMemcpy(xD, xhs, 96, cudaMemcpyHostToDevice), "cx");
        ck(cudaMemcpy(bD, bs, 24, cudaMemcpyHostToDevice), "cb");
        ck(cudaMemset(fD, 0, 96), "zf"); ck(cudaMemset(vD, 0, 48), "zv"); ck(cudaMemset(pD, 0, 56), "zp"); ck(cudaMemset(flD, 0, 4), "zfl");
        CgEwaldInput ei{};
        ei.nCharged = ms; ei.chargedOrig = oD; ei.chargedQ = qD; ei.exclStart = esD; ei.exclAtoms = eaD; ei.nExcl = 4;
        ei.epsfac = ke; ei.betaStock = 2.839467; ei.rcStock = 1.1; ei.shiftStock = 1e-5 / 1.1; ei.sumQ2 = 6.0;
        ei.plan = createSparseEwaldPlan(ei, bs, stream);
        check(ei.plan != nullptr, "Synthetic nExcl>0 plan created");
        if (ei.plan)
        {
            CgStep ss{};
            ss.nAtoms = ms; ss.slots.x = xD; ss.slots.f = fD; ss.slots.slotOfOrig = oD;
            ss.box = bD; ss.forceVir6 = vD; ss.potTerms6 = pD; ss.failure = flD; ss.isotropic = true;
            launchSparseEwald(ss, fFull, ei, stream);
            ck(cudaStreamSynchronize(stream), "ssync");
            const auto pi = getSparseEwaldPlanInfo(ei.plan);
            ewald::SparseEwaldParams sp{};
            sp.numCharged = ms; sp.numExcl = 2; sp.ke = ke; sp.alpha = pi.alpha; sp.rcElec = pi.rcElec;
            sp.betaStock = ei.betaStock; sp.rcStock = ei.rcStock; sp.shiftStock = ei.shiftStock; sp.sumQ2 = 6.0;
            double fH[18] = {}, vH[6] = {}, scrH[6] = {};
            ewald::evalRealSpaceAndExclHostFP64(sp, xs, qd, exP, bs, fH, vH, scrH);
            const auto   ks   = ewald::buildRecipKSet(pi.mMax, bs);
            const double eRec = ewald::recipHostReferenceFP64(ks, pi.alpha, ke, bs, ms, xs, qd, fH, vH, false);
            const double eTot = scrH[0] + eRec - ewald::computeSelfEnergy(sp) - scrH[1] - scrH[4];
            float4       fG[6]; double vG[6], pG[7];
            ck(cudaMemcpy(fG, fD, 96, cudaMemcpyDeviceToHost), "gf");
            ck(cudaMemcpy(vG, vD, 48, cudaMemcpyDeviceToHost), "gv");
            ck(cudaMemcpy(pG, pD, 56, cudaMemcpyDeviceToHost), "gp");
            double mf = 0.0, mv = 0.0;
            for (int i = 0; i < 6; ++i)
            {
                mf = std::fmax(mf, std::fabs(fG[i].x - fH[3 * i]));
                mf = std::fmax(mf, std::fabs(fG[i].y - fH[3 * i + 1]));
                mf = std::fmax(mf, std::fabs(fG[i].z - fH[3 * i + 2]));
                mv = std::fmax(mv, std::fabs(vG[i] - vH[i]));
            }
            const double dE = std::fabs((pG[1] + pG[6]) - eTot);
            std::printf("  EXCL test: dE=%.3e maxdF=%.3e maxdV=%.3e\n", dE, mf, mv);
            check(dE < 1e-4 && mf < 1e-4 && mv < 1e-4, "Synthetic nExcl>0 CSR exclusion parity");
            destroySparseEwaldPlan(ei.plan);
        }
        cudaFree(oD); cudaFree(esD); cudaFree(eaD); cudaFree(flD); cudaFree(qD); cudaFree(xD); cudaFree(fD); cudaFree(bD); cudaFree(vD); cudaFree(pD);
    }

    // 4. Bounds guards (box shrink & box growth)
    auto testBoxGuard = [&](double scale, int expectBit, const char* label) {
        const double b2[3] = { boxH[0] * scale, boxH[1] * scale, boxH[2] * scale };
        ck(cudaMemcpyAsync(dBox, b2, 24, cudaMemcpyHostToDevice, stream), "cb2");
        ck(cudaMemsetAsync(dFail, 0, 4, stream), "zfl2");
        ck(cudaMemsetAsync(dF, 0, N * sizeof(float4), stream), "zf2");
        StepFlags fp{};
        launchSparseEwald(s, fp, e, stream);
        ck(cudaStreamSynchronize(stream), "sb2");
        int fl = 0;
        ck(cudaMemcpy(&fl, dFail, 4, cudaMemcpyDeviceToHost), "gfl2");
        std::printf("  GUARD %s (scale=%.3f): fail=0x%x\n", label, scale, fl);
        check((fl & expectBit) != 0, label);
    };
    testBoxGuard(0.85, 0x10000, "Box shrink guard (0.5*L <= rcElec)");
    testBoxGuard(1.05, 0x10000, "Box growth guard (L > 1.03*L_setup)");
    ck(cudaMemcpyAsync(dBox, boxH, 24, cudaMemcpyHostToDevice, stream), "cbr");
    ck(cudaStreamSynchronize(stream), "sbr");

    // 5. Standalone latency (plain, trace-virial, full ener+vir)
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "e0");
    ck(cudaEventCreate(&t1), "e1");
    auto timeMode = [&](const char* lbl, StepFlags fl) {
        for (int i = 0; i < 50; ++i) launchSparseEwald(s, fl, e, stream);
        ck(cudaStreamSynchronize(stream), "wu");
        ck(cudaEventRecord(t0, stream), "r0");
        for (int i = 0; i < iters; ++i) launchSparseEwald(s, fl, e, stream);
        ck(cudaEventRecord(t1, stream), "r1");
        ck(cudaEventSynchronize(t1), "ts");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, t0, t1), "el");
        std::printf("  BENCH %-18s splitJ=%d rSplit=%d : %.3f us/step\n", lbl, info.splitJ, info.recipSplitBlocks, (ms * 1000.0) / iters);
    };
    StepFlags fPlain{};
    timeMode("plain (F)", fPlain);
    timeMode("traceVir (F+Vtr)", fTr);
    timeMode("full (F+V6+E)", fFull);

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    destroySparseEwaldPlan(e.plan);
    cudaStreamDestroy(stream);
    cudaFree(dOrig); cudaFree(dSlot); cudaFree(dExSt); cudaFree(dFail); cudaFree(dQ);
    cudaFree(dX); cudaFree(dF); cudaFree(dBox); cudaFree(dVir); cudaFree(dPot);
    std::printf("SUMMARY: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
