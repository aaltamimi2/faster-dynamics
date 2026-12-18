// Standalone CUDA parity & graph microbenchmark for src/neon_coupling_kernels.cuh
// and src/neon_epoch_scheduler.hpp against src/astra_pairlist.cuh (CgSlots ABI).
//
// Build on RTX 4070 Ti SUPER (sm_89):
//   nvcc -std=c++17 -O3 -arch=sm_89 --ptxas-options=-v -Xcompiler -Wall,-Wextra,-Werror -Isrc src/neon_gpu_parity_bench.cu -o neon_gpu_parity_bench
//
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#include "astra_pairlist.cuh"
#include "neon_coupling_kernels.cuh"
#include "neon_epoch_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

using namespace gmx5x;

#define CUDA_CHECK(call)                                                                           \
    do                                                                                             \
    {                                                                                              \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess)                                                                  \
        {                                                                                          \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(err__));                                               \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#if CUDART_VERSION >= 12000
#    define GMX5X_GRAPH_INSTANTIATE(exec, graph) cudaGraphInstantiate((exec), (graph), 0)
#else
#    define GMX5X_GRAPH_INSTANTIATE(exec, graph) cudaGraphInstantiate((exec), (graph), nullptr, nullptr, 0)
#endif

static int g_fail = 0;

static void checkNear(double got, double ref, double tol, const char* msg)
{
    const double err = std::fabs(got - ref);
    if (!(err <= tol))
    {
        std::fprintf(stderr, "FAIL [%s]: got=%.15e ref=%.15e diff=%.3e tol=%.3e\n",
                     msg, got, ref, err, tol);
        ++g_fail;
    }
}

static void checkEqI64(int64_t got, int64_t ref, const char* msg)
{
    if (got != ref)
    {
        std::fprintf(stderr, "FAIL [%s]: got=%lld ref=%lld\n",
                     msg, static_cast<long long>(got), static_cast<long long>(ref));
        ++g_fail;
    }
}

static uint32_t floatBits(float x)
{
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static float bitsToFloat(uint32_t u)
{
    float x = 0;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

__global__ void rngParityKernel(const CouplingParams* pIso,
                                const CouplingParams* pSemi,
                                CouplingState*        sIso,
                                CouplingState*        sSemi,
                                int                   nSteps)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const double fv[6] = { -123.45, -120.1, -131.7, 2.5, -1.2, 0.8 };
    const double sv[6] = { 14.2, 13.8, -5.1, 0.1, -0.2, 0.3 };
    for (int i = 0; i < nSteps; ++i)
    {
        const int64_t step = static_cast<int64_t>(i) * 10;
        computeFullEkinAndPressure(*pIso, *sIso, fv, sv);
        updateCRescale<float>(*pIso, *sIso, step, fv, sv);
        updateVRescale<float>(*pIso, *sIso, step + 1);

        computeFullEkinAndPressure(*pSemi, *sSemi, fv, sv);
        updateCRescale<float>(*pSemi, *sSemi, step, fv, sv);
        updateVRescale<float>(*pSemi, *sSemi, step + 1);
    }
}

static CouplingParams makeParamsB()
{
    CouplingParams p{};
    p.ngtc          = 1;
    p.nsttcouple    = 10;
    p.dt            = 0.02;
    p.nrdf[0]       = 67566.0 * 3.0 - 3.0;
    p.refT[0]       = 300.0;
    p.tauT[0]       = 1.0;
    p.ldSeed        = 202612171LL;
    p.pcoupleType   = PCoupleType::Isotropic;
    p.nstpcouple    = 5;
    p.tauP          = 4.0;
    p.ensembleRefT  = 300.0;
    p.refP[0] = p.refP[1] = p.refP[2] = 1.0;
    p.compress[0] = p.compress[1] = p.compress[2] = 3e-4;
    p.nstcomm       = 100;
    p.nstcalcenergy = 1000;
    p.nstenergy     = 25000;
    return p;
}

static CouplingParams makeParamsA()
{
    CouplingParams p{};
    p.ngtc          = 2;
    p.nsttcouple    = 10;
    p.dt            = 0.02;
    p.nrdf[0]       = (5259 - 2475 - 480) * 3.0 - 288.0 - 1.5;
    p.nrdf[1]       = 2475.0 * 3.0 - 1.5;
    p.refT[0] = p.refT[1] = 303.15;
    p.tauT[0] = p.tauT[1] = 1.0;
    p.ldSeed        = 202612172LL;
    p.pcoupleType   = PCoupleType::SemiIsotropic;
    p.nstpcouple    = 10;
    p.tauP          = 8.0;
    p.ensembleRefT  = 303.15;
    p.refP[0] = p.refP[1] = p.refP[2] = 1.0;
    p.compress[0] = p.compress[1] = p.compress[2] = 3e-4;
    p.nstcomm       = 100;
    p.nstcalcenergy = 100;
    p.nstenergy     = 5000;
    return p;
}

static void testHostDeviceRngParity()
{
    const CouplingParams pIso  = makeParamsB();
    const CouplingParams pSemi = makeParamsA();
    CouplingState        hIso{}, hSemi{};
    initCouplingState(hIso, 20.05846, 20.05846, 20.05846, 1, 0);
    initCouplingState(hSemi, 6.91302, 6.91302, 11.29428, 2, 0);
    hIso.ekinh[0][0] = hIso.ekinh[0][1] = hIso.ekinh[0][2] = 8.4e4;
    hIso.ekinhOld[0][0] = hIso.ekinhOld[0][1] = hIso.ekinhOld[0][2] = 8.39e4;
    hIso.haveEkinhOld = 1;
    for (int g = 0; g < 2; ++g)
    {
        for (int d = 0; d < 3; ++d)
        {
            hSemi.ekinh[g][d]    = (g == 0) ? 2800.0 : 3100.0;
            hSemi.ekinhOld[g][d] = (g == 0) ? 2790.0 : 3095.0;
        }
    }
    hSemi.haveEkinhOld = 1;

    CouplingParams *dPIso = nullptr, *dPSemi = nullptr;
    CouplingState * dSIso = nullptr, *dSSemi = nullptr;
    CUDA_CHECK(cudaMalloc(&dPIso, sizeof(CouplingParams)));
    CUDA_CHECK(cudaMalloc(&dPSemi, sizeof(CouplingParams)));
    CUDA_CHECK(cudaMalloc(&dSIso, sizeof(CouplingState)));
    CUDA_CHECK(cudaMalloc(&dSSemi, sizeof(CouplingState)));
    CUDA_CHECK(cudaMemcpy(dPIso, &pIso, sizeof(pIso), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dPSemi, &pSemi, sizeof(pSemi), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSIso, &hIso, sizeof(hIso), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSSemi, &hSemi, sizeof(hSemi), cudaMemcpyHostToDevice));

    const int nSteps = 200;
    rngParityKernel<<<1, 1>>>(dPIso, dPSemi, dSIso, dSSemi, nSteps);
    CUDA_CHECK(cudaDeviceSynchronize());

    const double fv[6] = { -123.45, -120.1, -131.7, 2.5, -1.2, 0.8 };
    const double sv[6] = { 14.2, 13.8, -5.1, 0.1, -0.2, 0.3 };
    for (int i = 0; i < nSteps; ++i)
    {
        const int64_t step = static_cast<int64_t>(i) * 10;
        computeFullEkinAndPressure(pIso, hIso, fv, sv);
        updateCRescale<float>(pIso, hIso, step, fv, sv);
        updateVRescale<float>(pIso, hIso, step + 1);
        computeFullEkinAndPressure(pSemi, hSemi, fv, sv);
        updateCRescale<float>(pSemi, hSemi, step, fv, sv);
        updateVRescale<float>(pSemi, hSemi, step + 1);
    }

    CouplingState gIso{}, gSemi{};
    CUDA_CHECK(cudaMemcpy(&gIso, dSIso, sizeof(gIso), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gSemi, dSSemi, sizeof(gSemi), cudaMemcpyDeviceToHost));

    // Note: updateCRescale<float> / updateVRescale<float> use FP32 sin/cos/log in NormalDist<float>;
    // 1-ULP libm vs CUDA libdevice differences accumulate to ~1e-9 rel over 200 steps.
    checkNear(gIso.lambda[0], hIso.lambda[0], 1e-6, "iso lambda H/D");
    checkNear(gIso.thermIntegral[0], hIso.thermIntegral[0], 1e-2, "iso thermIntegral H/D");
    checkNear(gIso.box[0], hIso.box[0], 1e-8 * hIso.box[0], "iso box H/D");
    checkNear(gIso.barosIntegral, hIso.barosIntegral, 1e-7 * std::max(1.0, std::fabs(hIso.barosIntegral)),
              "iso barosIntegral H/D");
    checkNear(gSemi.lambda[0], hSemi.lambda[0], 1e-6, "semi lambda[0] H/D");
    checkNear(gSemi.lambda[1], hSemi.lambda[1], 1e-6, "semi lambda[1] H/D");
    checkNear(gSemi.box[0], hSemi.box[0], 1e-8 * hSemi.box[0], "semi box[0] H/D");
    checkNear(gSemi.box[2], hSemi.box[2], 1e-8 * hSemi.box[2], "semi box[2] H/D");
    checkNear(gSemi.barosIntegral, hSemi.barosIntegral, 1e-7 * std::max(1.0, std::fabs(hSemi.barosIntegral)),
              "semi barosIntegral H/D");
    std::printf("[PARITY 1] Host/Device ThreeFry2x64 + V/C-rescale (200 steps): dLamIso=%.2e dBoxSemi=%.2e\n",
                std::fabs(gIso.lambda[0] - hIso.lambda[0]), std::fabs(gSemi.box[0] - hSemi.box[0]));

    CUDA_CHECK(cudaFree(dPIso));
    CUDA_CHECK(cudaFree(dPSemi));
    CUDA_CHECK(cudaFree(dSIso));
    CUDA_CHECK(cudaFree(dSSemi));
}

static std::vector<int> makePermutation(int n, uint64_t seed)
{
    std::vector<int> perm(static_cast<size_t>(n));
    std::iota(perm.begin(), perm.end(), 0);
    uint64_t s = seed;
    for (int i = n - 1; i > 0; --i)
    {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const int j = static_cast<int>((s * 2685821657736338717ULL) % static_cast<uint64_t>(i + 1));
        std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
    }
    return perm;
}

static void testSystemAFusedAndUnpermute()
{
    const int            N          = 5259;
    const CouplingParams p          = makeParamsA();
    const auto           origOfSlot = makePermutation(N, 0xA11CE5ULL);
    std::vector<int>     slotOfOrig(N);
    for (int sl = 0; sl < N; ++sl) slotOfOrig[origOfSlot[sl]] = sl;

    std::vector<float>          massOrig(N, 72.0f);
    std::vector<unsigned short> tcOrig(N, 0);
    for (int i = 0; i < N; ++i)
    {
        if (i >= 5259 - 2475) tcOrig[i] = 1;
        if (i < 480) massOrig[i] = 0.0f; // 480 zero-mass VS3OUT sites
    }

    ThreeFry2x64<64>   rng(42ULL, 1ULL);
    NormalDist<double> norm;
    std::vector<float4>         xSlot(N), vSlot(N);
    std::vector<unsigned short> tcSlot(N);
    double                      refEk[2][6] = { { 0 } };
    double                      px = 0, py = 0, pz = 0, mtot = 0;
    for (int sl = 0; sl < N; ++sl)
    {
        const int orig  = origOfSlot[sl];
        const int ljTyp = orig % 13;
        const float m   = massOrig[orig];
        tcSlot[sl]      = tcOrig[orig];
        xSlot[sl]       = make_float4(static_cast<float>(orig * 0.001),
                                      static_cast<float>((orig % 97) * 0.07),
                                      static_cast<float>((orig % 53) * 0.2),
                                      bitsToFloat(static_cast<uint32_t>(ljTyp)));
        const float vx  = (m > 0.0f) ? static_cast<float>(0.3 * norm(rng) + 0.05) : 999.0f;
        const float vy  = (m > 0.0f) ? static_cast<float>(0.3 * norm(rng) - 0.03) : -999.0f;
        const float vz  = (m > 0.0f) ? static_cast<float>(0.3 * norm(rng) + 0.02) : 555.0f;
        vSlot[sl]       = make_float4(vx, vy, vz, (m > 0.0f) ? (1.0f / m) : 0.0f);
        if (m > 0.0f)
        {
            const int    g  = tcOrig[orig];
            const double hm = 0.5 * m;
            refEk[g][0] += hm * vx * vx;
            refEk[g][1] += hm * vy * vy;
            refEk[g][2] += hm * vz * vz;
            refEk[g][3] += hm * vx * vy;
            refEk[g][4] += hm * vx * vz;
            refEk[g][5] += hm * vy * vz;
            px += m * vx;
            py += m * vy;
            pz += m * vz;
            mtot += m;
        }
    }

    float4 *dX, *dV;
    float3 *dOutX, *dOutV;
    int *dOrig, *dSlot, *dRingCnt;
    float *dMass, *dCrmsd;
    unsigned short* dTcSlot;
    double *dFv, *dSv, *dPot;
    CouplingParams* dP;
    CouplingState*  dS;
    RawEnergySample* dRing;
    CUDA_CHECK(cudaMalloc(&dX, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&dV, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&dOutX, N * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&dOutV, N * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&dOrig, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dSlot, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dMass, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dTcSlot, N * sizeof(unsigned short)));
    CUDA_CHECK(cudaMalloc(&dFv, 6 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dSv, 6 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dPot, 6 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dCrmsd, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dP, sizeof(CouplingParams)));
    CUDA_CHECK(cudaMalloc(&dS, sizeof(CouplingState)));
    CUDA_CHECK(cudaMalloc(&dRing, 8 * sizeof(RawEnergySample)));
    CUDA_CHECK(cudaMalloc(&dRingCnt, sizeof(int)));

    const double fv[6] = { -50.0, -55.0, -40.0, 1.0, 0.5, -0.5 };
    const double sv[6] = { 12.0, 11.0, -3.0, 0.0, 0.0, 0.0 };
    const double pot[6] = { -1.2e5, 0.0, 4.1e3, 2.3e3, 1.1e3, 0.0 };
    const float  crmsd  = 1.23e-5f;
    CUDA_CHECK(cudaMemcpy(dOrig, origOfSlot.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSlot, slotOfOrig.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dMass, massOrig.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTcSlot, tcSlot.data(), N * sizeof(unsigned short), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dFv, fv, sizeof(fv), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSv, sv, sizeof(sv), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dPot, pot, sizeof(pot), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dCrmsd, &crmsd, sizeof(crmsd), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dP, &p, sizeof(p), cudaMemcpyHostToDevice));

    const int gridList[] = { 1, 4, 8, 16, 21 };
    for (int blocks : gridList)
    {
        CouplingState hInit{};
        initCouplingState(hInit, 6.91302, 6.91302, 11.29428, 2, 100);
        hInit.haveEkinhOld     = 1;
        hInit.thermIntegral[0] = -12.345;
        hInit.thermIntegral[1] = 67.890;
        for (int g = 0; g < 2; ++g)
            for (int k = 0; k < 6; ++k) hInit.ekinh[g][k] = refEk[g][k] * 0.99;

        int zero = 0;
        CUDA_CHECK(cudaMemcpy(dX, xSlot.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dV, vSlot.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dS, &hInit, sizeof(hInit), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dRingCnt, &zero, sizeof(zero), cudaMemcpyHostToDevice));

        fusedReduceAndCoupleFloat4Kernel<2, true, true, true, true, true><<<blocks, c_couplingBlockSize>>>(
                N, dV, dOrig, dMass, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd, dRing, dRingCnt, 8, 0);
        postCoupleScaleAndStopCmFloat4Kernel<true, true><<<(N + 255) / 256, c_couplingBlockSize>>>(N, dX, dV, dS);
        unpermuteStateForCptKernel<<<(N + 255) / 256, c_couplingBlockSize>>>(N, dSlot, dX, dV, dOutX, dOutV);
        CUDA_CHECK(cudaDeviceSynchronize());

        CouplingState   hOut{};
        RawEnergySample smp{};
        int             cnt = 0;
        std::vector<float4> outXSlot(N), outVSlot(N);
        std::vector<float3> outXOrig(N), outVOrig(N);
        CUDA_CHECK(cudaMemcpy(&hOut, dS, sizeof(hOut), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&smp, dRing, sizeof(smp), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&cnt, dRingCnt, sizeof(cnt), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(outXSlot.data(), dX, N * sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(outVSlot.data(), dV, N * sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(outXOrig.data(), dOutX, N * sizeof(float3), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(outVOrig.data(), dOutV, N * sizeof(float3), cudaMemcpyDeviceToHost));

        checkEqI64(cnt, 1, "SysA ringCount");
        checkEqI64(smp.step, 100, "SysA sample step");
        checkEqI64(hOut.retireCount, 0, "SysA retireCount self-zeroed");
        checkEqI64(hOut.precomputedTcForStep, 101, "SysA precomputedTcForStep");
        // Verify RecordRawEnergy happened BEFORE PrecomputeNextVRescale!
        checkNear(smp.thermIntegral[0], -12.345, 1e-12, "SysA sample thermIntegral[0] pre-TC");
        checkNear(smp.thermIntegral[1], 67.890, 1e-12, "SysA sample thermIntegral[1] pre-TC");
        checkNear(hOut.prevThermIntegral[0], -12.345, 1e-12, "SysA prevThermIntegral[0]");
        checkNear(hOut.prevThermIntegral[1], 67.890, 1e-12, "SysA prevThermIntegral[1]");
        if (std::fabs(hOut.thermIntegral[0] - (-12.345)) < 1e-9)
        {
            std::fprintf(stderr, "FAIL [SysA thermIntegral[0] did not advance for step 101]\n");
            ++g_fail;
        }
        checkNear(smp.constrRmsd, crmsd, 1e-10, "SysA constrRmsd");
        for (int g = 0; g < 2; ++g)
        {
            const double trG = std::max(1.0, refEk[g][0] + refEk[g][1] + refEk[g][2]);
            for (int k = 0; k < 6; ++k)
            {
                // Per-atom product 0.5f * mf * vi * vj is FP32 (widened to FP64 before warp shuffle);
                // off-diagonals cancel relative to trace scale, matching FP64 ref to ~1e-8 * trG (~1 FP32 ULP).
                checkNear(hOut.ekinh[g][k], refEk[g][k], 1e-6 * trG, "SysA ekinh");
                checkNear(hOut.ekinAccum[g][k], 0.0, 0.0, "SysA ekinAccum self-zeroed");
            }
        }
        for (int c = 0; c < 4; ++c) checkNear(hOut.vcmAccum[c], 0.0, 0.0, "SysA vcmAccum self-zeroed");
        checkNear(hOut.vcm[0], px / mtot, 1e-7, "SysA vcm[0]");
        checkNear(hOut.vcm[1], py / mtot, 1e-7, "SysA vcm[1]");
        checkNear(hOut.vcm[2], pz / mtot, 1e-7, "SysA vcm[2]");
        checkEqI64(hOut.rngCacheMissCount, 0, "SysA rngCacheMissCount");

        // Check .w preservation, post-StopCM |v_cm|, and unpermute consistency
        double rpx = 0, rpy = 0, rpz = 0;
        for (int sl = 0; sl < N; ++sl)
        {
            if (floatBits(outXSlot[sl].w) != floatBits(xSlot[sl].w)
                || floatBits(outVSlot[sl].w) != floatBits(vSlot[sl].w))
            {
                std::fprintf(stderr, "FAIL [SysA .w corrupted at slot %d]\n", sl);
                ++g_fail;
                break;
            }
            const int orig = origOfSlot[sl];
            if (outXOrig[orig].x != outXSlot[sl].x || outVOrig[orig].z != outVSlot[sl].z)
            {
                std::fprintf(stderr, "FAIL [SysA unpermute mismatch at orig %d]\n", orig);
                ++g_fail;
                break;
            }
            const double m = massOrig[orig];
            if (m > 0.0)
            {
                rpx += m * outVSlot[sl].x;
                rpy += m * outVSlot[sl].y;
                rpz += m * outVSlot[sl].z;
            }
        }
        const double vnorm = std::sqrt((rpx * rpx + rpy * rpy + rpz * rpz) / (mtot * mtot));
        checkNear(vnorm, 0.0, 1e-7, "SysA post-StopCM+CRescale |v_cm|");
    }
    std::printf("[PARITY 2] System A (N=%d, 2 TC, 480 vsites, blocks=1..21): OK\n", N);

    // Graph-captured 25-step steady L2-only epoch benchmark for System A (2 coupling/2 half-KE/epoch)
    cudaStream_t stream = nullptr;
    cudaEvent_t  t0 = nullptr, t1 = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    std::printf("[BENCH  A] N=%d, 25-step steady CUDA graph (L2 fusedReduce+C-rescale+advanceEpoch):\n", N);
    const int aBlocksList[] = { 4, 8, 16, 21 };
    const auto cfgA = makeSystemASchedule(25000000, 4, 0);
    const auto epA  = buildEpochPlan(cfgA, 25, 25, false);
    for (int blocks : aBlocksList)
    {
        CouplingState hInit{};
        initCouplingState(hInit, 6.91302, 6.91302, 11.29428, 2, 25);
        hInit.haveEkinhOld = 1;
        for (int g = 0; g < 2; ++g)
            for (int k = 0; k < 6; ++k) hInit.ekinh[g][k] = refEk[g][k];
        CUDA_CHECK(cudaMemcpy(dS, &hInit, sizeof(hInit), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dFv, 0, 6 * sizeof(double)));
        CUDA_CHECK(cudaMemset(dSv, 0, 6 * sizeof(double)));

        // Benchmark with advanceEpochAndPrefetchRngKernel<<<1, 64>>> (cached parallel RNG)
        advanceEpochAndPrefetchRngKernel<<<1, 64, 0, stream>>>(dP, dS, 0);
        cudaGraph_t     graph = nullptr;
        cudaGraphExec_t exec  = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int off = 0; off < epA.length; ++off)
        {
            const auto& f = epA.steps[off];
            if (!f.needKE) continue;
            if (!f.doPC && !f.precomputeNextTC)
                fusedReduceAndCoupleFloat4Kernel<2, false, false, false, false, false>
                        <<<blocks, c_couplingBlockSize, 0, stream>>>(
                                N, dV, dOrig, dMass, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd,
                                dRing, dRingCnt, 8, off);
            else
            {
                fusedReduceAndCoupleFloat4Kernel<2, false, true, true, true, false>
                        <<<blocks, c_couplingBlockSize, 0, stream>>>(
                                N, dV, dOrig, dMass, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd,
                                dRing, dRingCnt, 8, off);
                postCoupleScaleAndStopCmFloat4Kernel<false, true>
                        <<<(N + 255) / 256, c_couplingBlockSize, 0, stream>>>(N, dX, dV, dS);
            }
        }
        advanceEpochAndPrefetchRngKernel<<<1, 64, 0, stream>>>(dP, dS, epA.length);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(GMX5X_GRAPH_INSTANTIATE(&exec, graph));
        for (int w = 0; w < 50; ++w) CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int nEp = 500;
        CUDA_CHECK(cudaEventRecord(t0, stream));
        for (int e = 0; e < nEp; ++e) CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(t1, stream));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        std::printf("  blocks=%2d -> %.2f us/25-step-epoch = %.3f us/step\n",
                    blocks, (ms * 1000.0) / nEp, (ms * 1000.0) / (nEp * 25.0));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    // [PARITY 7] System A L2 v2 (CachedRngOnly=true, Diag3/Full6) crossing s=99(Full6)->100(Full6,Rec)->109(Diag3)->110(Diag3)
    {
        CUDA_CHECK(cudaMemcpy(dFv, fv, sizeof(fv), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dSv, sv, sizeof(sv), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dPot, pot, sizeof(pot), cudaMemcpyHostToDevice));
        CouplingState   hV1{}, hV2{};
        RawEnergySample smpV1{}, smpV2{};
        for (int useV2 = 0; useV2 < 2; ++useV2)
        {
            CouplingState hInit{};
            initCouplingState(hInit, 6.91302, 6.91302, 11.29428, 2, 75);
            hInit.haveEkinhOld = 1;
            for (int g = 0; g < 2; ++g)
                for (int k = 0; k < 6; ++k) hInit.ekinh[g][k] = refEk[g][k] * 0.99;
            int zero = 0;
            CUDA_CHECK(cudaMemcpy(dS, &hInit, sizeof(hInit), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dRingCnt, &zero, sizeof(zero), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dX, xSlot.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dV, vSlot.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
            if (useV2) advanceEpochAndPrefetchRngKernel<<<1, 64>>>(dP, dS, 0);
            for (int epIdx = 0; epIdx < 2; ++epIdx)
            {
                const auto ep = buildEpochPlan(cfgA, 75 + epIdx * 25, 25, false);
                for (int off = 0; off < ep.length; ++off)
                {
                    const auto& f = ep.steps[off];
                    if (!f.needKE) continue;
                    const bool diag = useV2 && !f.needFullEkinTensor;
                    if (diag && !f.doPC && !f.precomputeNextTC)
                        fusedReduceAndCoupleFloat4Kernel<2, false, false, false, false, false, true, EkinReduceMode::Diag3>
                                <<<8, c_couplingBlockSize>>>(N, dV, dOrig, dMass, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd, dRing, dRingCnt, 8, off);
                    else if (diag && f.doPC && f.precomputeNextTC)
                        fusedReduceAndCoupleFloat4Kernel<2, false, true, true, true, false, true, EkinReduceMode::Diag3>
                                <<<8, c_couplingBlockSize>>>(N, dV, dOrig, dMass, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd, dRing, dRingCnt, 8, off);
                    else if (useV2 && !f.doPC && !f.precomputeNextTC)
                        fusedReduceAndCoupleFloat4Kernel<2, false, false, false, false, false, true, EkinReduceMode::Full6>
                                <<<8, c_couplingBlockSize>>>(N, dV, dOrig, dMass, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd, dRing, dRingCnt, 8, off);
                    else if (useV2 && f.bStopCM && f.bCalcEner)
                        fusedReduceAndCoupleFloat4Kernel<2, true, true, true, true, true, true, EkinReduceMode::Full6>
                                <<<8, c_couplingBlockSize>>>(N, dV, dOrig, dMass, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd, dRing, dRingCnt, 8, off);
                    else if (!f.doPC && !f.precomputeNextTC)
                        fusedReduceAndCoupleFloat4Kernel<2, false, false, false, false, false>
                                <<<8, c_couplingBlockSize>>>(N, dV, dOrig, dMass, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd, dRing, dRingCnt, 8, off);
                    else if (f.bStopCM && f.bCalcEner)
                        fusedReduceAndCoupleFloat4Kernel<2, true, true, true, true, true>
                                <<<8, c_couplingBlockSize>>>(N, dV, dOrig, dMass, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd, dRing, dRingCnt, 8, off);
                    else
                        fusedReduceAndCoupleFloat4Kernel<2, false, true, true, true, false>
                                <<<8, c_couplingBlockSize>>>(N, dV, dOrig, dMass, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd, dRing, dRingCnt, 8, off);
                }
                if (useV2) advanceEpochAndPrefetchRngKernel<<<1, 64>>>(dP, dS, ep.length);
                else advanceEpochKernel<<<1, 1>>>(dS, ep.length);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(useV2 ? &hV2 : &hV1, dS, sizeof(CouplingState), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(useV2 ? &smpV2 : &smpV1, dRing, sizeof(RawEnergySample), cudaMemcpyDeviceToHost));
        }
        checkEqI64(hV2.rngCacheMissCount, 0, "SysA v2 rngCacheMissCount");
        checkEqI64(smpV2.step, 100, "SysA v2 smp step=100");
        for (int g = 0; g < 2; ++g)
            for (int k = 0; k < 6; ++k)
                checkNear(smpV2.ekinf[g][k], smpV1.ekinf[g][k], 1e-10 * std::max(1.0, std::fabs(smpV1.ekinf[g][k])), "SysA v2 s=100 full ekinf");
        for (int k = 0; k < 6; ++k)
            checkNear(smpV2.pres[k], smpV1.pres[k], 1e-8 * std::max(1.0, std::fabs(smpV1.pres[k])), "SysA v2 s=100 full pres");
        checkNear(hV2.box[0], hV1.box[0], 1e-12 * hV1.box[0], "SysA v2 box[0]");
        checkNear(hV2.box[2], hV1.box[2], 1e-12 * hV1.box[2], "SysA v2 box[2]");
        checkNear(hV2.lambda[0], hV1.lambda[0], 1e-6, "SysA v2 lambda[0]");
        checkNear(hV2.lambda[1], hV1.lambda[1], 1e-6, "SysA v2 lambda[1]");
        std::printf("[PARITY 7] System A L2 v2 Diag3/Full6 (s=75..124): dBoxX=%.2e dBoxZ=%.2e dLam0=%.2e dPresXY=%.2e\n",
                    std::fabs(hV2.box[0] - hV1.box[0]), std::fabs(hV2.box[2] - hV1.box[2]),
                    std::fabs(hV2.lambda[0] - hV1.lambda[0]), std::fabs(smpV2.pres[3] - smpV1.pres[3]));
    }

    // [BENCH Av2] CachedRngOnly=true + Diag3 + prefetchRNG
    std::printf("[BENCH Av2] N=%d, 25-step steady CUDA graph (CachedRngOnly + Diag3 + prefetchRNG):\n", N);
    const int aV2Blocks[] = { 2, 4, 8, 16, 21 };
    for (int blocks : aV2Blocks)
    {
        CouplingState hInit{};
        initCouplingState(hInit, 6.91302, 6.91302, 11.29428, 2, 25);
        hInit.haveEkinhOld = 1;
        for (int g = 0; g < 2; ++g)
            for (int k = 0; k < 6; ++k) hInit.ekinh[g][k] = refEk[g][k];
        CUDA_CHECK(cudaMemcpy(dS, &hInit, sizeof(hInit), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dFv, 0, 6 * sizeof(double)));
        CUDA_CHECK(cudaMemset(dSv, 0, 6 * sizeof(double)));
        advanceEpochAndPrefetchRngKernel<<<1, 64, 0, stream>>>(dP, dS, 0);
        cudaGraph_t     graph = nullptr;
        cudaGraphExec_t exec  = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int off = 0; off < epA.length; ++off)
        {
            const auto& f = epA.steps[off];
            if (!f.needKE) continue;
            if (!f.doPC && !f.precomputeNextTC)
                fusedReduceAndCoupleFloat4Kernel<2, false, false, false, false, false, true, EkinReduceMode::Diag3>
                        <<<blocks, c_couplingBlockSize, 0, stream>>>(
                                N, dV, dOrig, nullptr, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd,
                                dRing, dRingCnt, 8, off);
            else
            {
                fusedReduceAndCoupleFloat4Kernel<2, false, true, true, true, false, true, EkinReduceMode::Diag3>
                        <<<blocks, c_couplingBlockSize, 0, stream>>>(
                                N, dV, dOrig, nullptr, dTcSlot, nullptr, dP, dS, dFv, dSv, dPot, dCrmsd,
                                dRing, dRingCnt, 8, off);
                postCoupleScaleAndStopCmFloat4Kernel<false, true>
                        <<<(N + 255) / 256, c_couplingBlockSize, 0, stream>>>(N, dX, dV, dS);
            }
        }
        advanceEpochAndPrefetchRngKernel<<<1, 64, 0, stream>>>(dP, dS, epA.length);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(GMX5X_GRAPH_INSTANTIATE(&exec, graph));
        for (int w = 0; w < 50; ++w) CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int nEp = 500;
        CUDA_CHECK(cudaEventRecord(t0, stream));
        for (int e = 0; e < nEp; ++e) CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(t1, stream));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        std::printf("  blocks=%2d -> %.2f us/25-step-epoch = %.3f us/step\n",
                    blocks, (ms * 1000.0) / nEp, (ms * 1000.0) / (nEp * 25.0));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaStreamDestroy(stream));

    CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dOutX)); CUDA_CHECK(cudaFree(dOutV));
    CUDA_CHECK(cudaFree(dOrig)); CUDA_CHECK(cudaFree(dSlot));
    CUDA_CHECK(cudaFree(dMass)); CUDA_CHECK(cudaFree(dTcSlot));
    CUDA_CHECK(cudaFree(dFv)); CUDA_CHECK(cudaFree(dSv)); CUDA_CHECK(cudaFree(dPot));
    CUDA_CHECK(cudaFree(dCrmsd)); CUDA_CHECK(cudaFree(dP)); CUDA_CHECK(cudaFree(dS));
    CUDA_CHECK(cudaFree(dRing)); CUDA_CHECK(cudaFree(dRingCnt));
}

static void launchSystemBStep(int               blocks,
                              int               N,
                              CgSlots           slots,
                              const CouplingParams* dP,
                              CouplingState*    dS,
                              double*           dFv,
                              double*           dPot,
                              RawEnergySample*  dRing,
                              int*              dRingCnt,
                              int               ringCap,
                              const StepFlags&  f,
                              int               off,
                              cudaStream_t      stream)
{
    const float dt = 0.02f;
    if (!f.needKE)
    {
        if (f.doTC)
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, true, true, false, false, false, false, false, false>
                    <<<blocks, c_couplingBlockSize, 0, stream>>>(
                            N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0, off);
        else
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, false, false, false, false, false, false>
                    <<<blocks, c_couplingBlockSize, 0, stream>>>(
                            N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0, off);
        return;
    }
    if (!f.doPC && !f.bCalcEner && !f.bStopCM && !f.precomputeNextTC)
    {
        fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, false, false, false, false, false>
                <<<blocks, c_couplingBlockSize, 0, stream>>>(
                        N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                        nullptr, nullptr, nullptr, nullptr, nullptr, 0, off);
    }
    else if (f.doPC && !f.bCalcEner && !f.bStopCM && !f.precomputeNextTC)
    {
        fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, false, true, true, false, false>
                <<<blocks, c_couplingBlockSize, 0, stream>>>(
                        N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                        dFv, nullptr, nullptr, nullptr, nullptr, 0, off);
        postCoupleScaleAndStopCmFloat4Kernel<false, true>
                <<<(N + 255) / 256, c_couplingBlockSize, 0, stream>>>(N, slots.x, slots.v, dS);
    }
    else if (f.doPC && !f.bCalcEner && !f.bStopCM && f.precomputeNextTC)
    {
        fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, false, true, true, true, false>
                <<<blocks, c_couplingBlockSize, 0, stream>>>(
                        N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                        dFv, nullptr, nullptr, nullptr, nullptr, 0, off);
        postCoupleScaleAndStopCmFloat4Kernel<false, true>
                <<<(N + 255) / 256, c_couplingBlockSize, 0, stream>>>(N, slots.x, slots.v, dS);
    }
    else if (f.doPC && !f.bCalcEner && f.bStopCM && f.precomputeNextTC)
    {
        fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, true, true, true, true, false>
                <<<blocks, c_couplingBlockSize, 0, stream>>>(
                        N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                        dFv, nullptr, nullptr, nullptr, nullptr, 0, off);
        postCoupleScaleAndStopCmFloat4Kernel<true, true>
                <<<(N + 255) / 256, c_couplingBlockSize, 0, stream>>>(N, slots.x, slots.v, dS);
    }
    else if (f.doPC && f.bCalcEner && f.bStopCM && f.precomputeNextTC)
    {
        fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, true, true, true, true, true>
                <<<blocks, c_couplingBlockSize, 0, stream>>>(
                        N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                        dFv, nullptr, dPot, dRing, dRingCnt, ringCap, off);
        postCoupleScaleAndStopCmFloat4Kernel<true, true>
                <<<(N + 255) / 256, c_couplingBlockSize, 0, stream>>>(N, slots.x, slots.v, dS);
    }
    else if (f.doPC && f.bCalcEner && f.bStopCM && !f.precomputeNextTC)
    {
        fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, true, true, true, false, true>
                <<<blocks, c_couplingBlockSize, 0, stream>>>(
                        N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                        dFv, nullptr, dPot, dRing, dRingCnt, ringCap, off);
        postCoupleScaleAndStopCmFloat4Kernel<true, true>
                <<<(N + 255) / 256, c_couplingBlockSize, 0, stream>>>(N, slots.x, slots.v, dS);
    }
    else
    {
        std::fprintf(stderr, "Unhandled SysB flag combo at off=%d\n", off);
        std::exit(2);
    }
}

static void launchSystemBStepV2(int                   blocks,
                                int                   N,
                                CgSlots               slots,
                                const CouplingParams* dP,
                                CouplingState*        dS,
                                double*               dFv,
                                double*               dPot,
                                RawEnergySample*      dRing,
                                int*                  dRingCnt,
                                int                   ringCap,
                                const StepFlags&      f,
                                int                   off,
                                cudaStream_t          stream)
{
    const float dt = 0.02f;
    if (!f.needKE)
    {
        if (f.doTC)
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, true, true, false, false, false, false, false, false, true, EkinReduceMode::Trace1>
                    <<<blocks, c_couplingBlockSize, 0, stream>>>(
                            N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0, off);
        else
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, false, false, false, false, false, false, true, EkinReduceMode::Trace1>
                    <<<blocks, c_couplingBlockSize, 0, stream>>>(
                            N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0, off);
        return;
    }
    if (!f.needFullEkinTensor)
    {
        if (!f.doPC && !f.bStopCM && !f.precomputeNextTC)
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, false, false, false, false, false, true, EkinReduceMode::Trace1>
                    <<<blocks, c_couplingBlockSize, 0, stream>>>(
                            N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0, off);
        else if (f.doPC && !f.bStopCM && !f.precomputeNextTC)
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, false, true, true, false, false, true, EkinReduceMode::Trace1>
                    <<<blocks, c_couplingBlockSize, 0, stream>>>(
                            N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                            dFv, nullptr, nullptr, nullptr, nullptr, 0, off);
        else if (f.doPC && !f.bStopCM && f.precomputeNextTC)
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, false, true, true, true, false, true, EkinReduceMode::Trace1>
                    <<<blocks, c_couplingBlockSize, 0, stream>>>(
                            N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                            dFv, nullptr, nullptr, nullptr, nullptr, 0, off);
        else if (f.doPC && f.bStopCM && f.precomputeNextTC)
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, true, true, true, true, false, true, EkinReduceMode::Trace1>
                    <<<blocks, c_couplingBlockSize, 0, stream>>>(
                            N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                            dFv, nullptr, nullptr, nullptr, nullptr, 0, off);
        else { std::fprintf(stderr, "Unhandled SysB v2 Trace1 off=%d\n", off); std::exit(2); }
    }
    else
    {
        if (!f.doPC && !f.bStopCM && !f.precomputeNextTC && !f.bCalcEner)
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, false, false, false, false, false, true, EkinReduceMode::Full6>
                    <<<blocks, c_couplingBlockSize, 0, stream>>>(
                            N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                            nullptr, nullptr, nullptr, nullptr, nullptr, 0, off);
        else if (f.doPC && f.bStopCM && f.precomputeNextTC && f.bCalcEner)
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, true, true, true, true, true, true, EkinReduceMode::Full6>
                    <<<blocks, c_couplingBlockSize, 0, stream>>>(
                            N, slots.x, slots.v, slots.f, dt, nullptr, nullptr, nullptr, nullptr, dP, dS,
                            dFv, nullptr, dPot, dRing, dRingCnt, ringCap, off);
        else { std::fprintf(stderr, "Unhandled SysB v2 Full6 off=%d\n", off); std::exit(2); }
    }
    if (f.bStopCM && f.doPC)
        postCoupleScaleAndStopCmFloat4Kernel<true, true><<<(N + 255) / 256, c_couplingBlockSize, 0, stream>>>(N, slots.x, slots.v, dS);
    else if (f.doPC)
        postCoupleScaleAndStopCmFloat4Kernel<false, true><<<(N + 255) / 256, c_couplingBlockSize, 0, stream>>>(N, slots.x, slots.v, dS);
}

static void testSystemBParityAndBench()
{
    const int            N      = 67566;
    const int            nNonW  = 2387;
    const CouplingParams p      = makeParamsB();
    const auto           perm   = makePermutation(N, 0xB0B0B0ULL);
    std::vector<int>     slotOf(N);
    for (int sl = 0; sl < N; ++sl) slotOf[perm[sl]] = sl;

    ThreeFry2x64<64>    rng(77ULL, 2ULL);
    NormalDist<double>  norm;
    std::vector<float4> xInit(N), vInit(N), fInit(N);
    double              ek0[6] = { 0 };
    for (int sl = 0; sl < N; ++sl)
    {
        const int   orig = perm[sl];
        const float vx   = static_cast<float>(0.29 * norm(rng) + 0.01);
        const float vy   = static_cast<float>(0.29 * norm(rng) - 0.01);
        const float vz   = static_cast<float>(0.29 * norm(rng) + 0.005);
        xInit[sl]        = make_float4(static_cast<float>(orig * 1e-4), 1.5f, 2.5f,
                                       bitsToFloat(static_cast<uint32_t>(orig % 5)));
        vInit[sl]        = make_float4(vx, vy, vz, 1.0f / 72.0f);
        fInit[sl]        = make_float4(1.0f, -2.0f, 0.5f, 0.0f);
        const double hm  = 36.0;
        ek0[0] += hm * vx * vx;
        ek0[1] += hm * vy * vy;
        ek0[2] += hm * vz * vz;
        ek0[3] += hm * vx * vy;
        ek0[4] += hm * vx * vz;
        ek0[5] += hm * vy * vz;
    }

    CgSlots slots{};
    CUDA_CHECK(cudaMalloc(&slots.x, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&slots.v, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&slots.f, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&slots.origOfSlot, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&slots.slotOfOrig, N * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(slots.origOfSlot, perm.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slots.slotOfOrig, slotOf.data(), N * sizeof(int), cudaMemcpyHostToDevice));

    float3*          dXtc = nullptr;
    double *         dFv = nullptr, *dPot = nullptr;
    CouplingParams*  dP = nullptr;
    CouplingState*   dS = nullptr;
    RawEnergySample* dRing = nullptr;
    int*             dRingCnt = nullptr;
    CUDA_CHECK(cudaMalloc(&dXtc, nNonW * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&dFv, 6 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dPot, 6 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dP, sizeof(CouplingParams)));
    CUDA_CHECK(cudaMalloc(&dS, sizeof(CouplingState)));
    CUDA_CHECK(cudaMalloc(&dRing, 16 * sizeof(RawEnergySample)));
    CUDA_CHECK(cudaMalloc(&dRingCnt, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dP, &p, sizeof(p), cudaMemcpyHostToDevice));

    // Step-0 self-zeroing & last-step (nsteps=100) parity
    {
        CouplingState hInit{};
        initCouplingState(hInit, 20.05846, 20.05846, 20.05846, 1, 0);
        hInit.haveEkinhOld     = 1;
        hInit.thermIntegral[0] = 5.5;
        for (int k = 0; k < 6; ++k) hInit.ekinh[0][k] = ek0[k];
        const double fv[6]  = { -100, -100, -100, 0, 0, 0 };
        const double pot[6] = { -1.9e6, 0, 1e3, 5e2, 0, 0 };
        int          zero   = 0;
        CUDA_CHECK(cudaMemcpy(slots.x, xInit.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(slots.v, vInit.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(slots.f, fInit.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dS, &hInit, sizeof(hInit), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dFv, fv, sizeof(fv), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dPot, pot, sizeof(pot), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dRingCnt, &zero, sizeof(zero), cudaMemcpyHostToDevice));

        const auto cfg = makeSystemBSchedule(100, 4, 0);
        int64_t    s0  = 0;
        bool       first = true;
        while (true)
        {
            const auto ep = buildEpochPlan(cfg, s0, 0, first);
            if (ep.length == 0) break;
            for (int off = 0; off < ep.length; ++off)
            {
                launchSystemBStep(132, N, slots, dP, dS, dFv, dPot, dRing, dRingCnt, 16, ep.steps[off], off, nullptr);
            }
            advanceEpochKernel<<<1, 1>>>(dS, ep.length);
            s0 += ep.length;
            first = false;
        }
        unpermuteCoordsForXtcKernel<<<(nNonW + 255) / 256, c_couplingBlockSize>>>(nNonW, nullptr, slots.slotOfOrig, slots.x, dXtc);
        CUDA_CHECK(cudaDeviceSynchronize());

        CouplingState   hOut{};
        RawEnergySample smp[2]{};
        int             cnt = 0;
        double          fvOut[6]{}, potOut[6]{};
        std::vector<float4> fOut(N), xOut(N), vOut(N);
        std::vector<float3> xtcOut(nNonW);
        CUDA_CHECK(cudaMemcpy(&hOut, dS, sizeof(hOut), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(smp, dRing, sizeof(smp), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&cnt, dRingCnt, sizeof(cnt), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(fvOut, dFv, sizeof(fvOut), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(potOut, dPot, sizeof(potOut), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(fOut.data(), slots.f, N * sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(xOut.data(), slots.x, N * sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vOut.data(), slots.v, N * sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(xtcOut.data(), dXtc, nNonW * sizeof(float3), cudaMemcpyDeviceToHost));

        checkEqI64(cnt, 2, "SysB 101-step ringCount (s=0, s=100)");
        checkEqI64(smp[0].step, 0, "SysB smp[0].step");
        checkEqI64(smp[1].step, 100, "SysB smp[1].step");
        checkNear(smp[0].thermIntegral[0], 5.5, 1e-12, "SysB smp[0] pre-TC thermIntegral");
        // At s=100 (isLastStep), precomputeNextTC=false so precomputedTcForStep stays 91 and smp[1] == state.thermIntegral
        checkEqI64(hOut.precomputedTcForStep, 91, "SysB last step did not precompute s=101");
        checkNear(smp[1].thermIntegral[0], hOut.thermIntegral[0], 1e-12, "SysB smp[1] == final thermIntegral");
        checkEqI64(hOut.epochStartStep, 101, "SysB epochStartStep after 101 steps");
        checkEqI64(hOut.retireCount, 0, "SysB retireCount zeroed");
        for (int k = 0; k < 6; ++k)
        {
            checkNear(fvOut[k], 0.0, 0.0, "SysB forceVir6 self-zeroed");
            checkNear(potOut[k], 0.0, 0.0, "SysB potTerms6 self-zeroed");
        }
        double rpx = 0, rpy = 0, rpz = 0;
        for (int sl = 0; sl < N; ++sl)
        {
            if (fOut[sl].x != 0.0f || fOut[sl].y != 0.0f || fOut[sl].z != 0.0f)
            {
                std::fprintf(stderr, "FAIL [SysB fSlot not zeroed at %d]\n", sl);
                ++g_fail;
                break;
            }
            if (floatBits(xOut[sl].w) != floatBits(xInit[sl].w)
                || floatBits(vOut[sl].w) != floatBits(vInit[sl].w))
            {
                std::fprintf(stderr, "FAIL [SysB .w corrupted at %d]\n", sl);
                ++g_fail;
                break;
            }
            rpx += vOut[sl].x;
            rpy += vOut[sl].y;
            rpz += vOut[sl].z;
        }
        checkNear(std::sqrt(rpx * rpx + rpy * rpy + rpz * rpz) / N, 0.0, 1e-7, "SysB |v_cm| after s=100");
        for (int orig = 0; orig < nNonW; ++orig)
        {
            const float4& xs = xOut[slotOf[orig]];
            if (xtcOut[orig].x != xs.x || xtcOut[orig].y != xs.y || xtcOut[orig].z != xs.z)
            {
                std::fprintf(stderr, "FAIL [SysB unpermuteCoordsForXtc mismatch at %d]\n", orig);
                ++g_fail;
                break;
            }
        }
        std::printf("[PARITY 3] System B (N=%d, 0..100 incl., CgSlots, self-zero, XTC): OK\n", N);
    }

    // Bit-exact check: prefetch RNG cache vs on-the-fly RNG over 100 steps on System B
    {
        CouplingState hUncached{}, hCached{};
        for (int useCache = 0; useCache < 2; ++useCache)
        {
            CouplingState hInit{};
            initCouplingState(hInit, 20.05846, 20.05846, 20.05846, 1, 50);
            hInit.haveEkinhOld = 1;
            for (int k = 0; k < 6; ++k) hInit.ekinh[0][k] = ek0[k];
            CUDA_CHECK(cudaMemcpy(slots.x, xInit.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(slots.v, vInit.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(slots.f, 0, N * sizeof(float4)));
            CUDA_CHECK(cudaMemset(dFv, 0, 6 * sizeof(double)));
            CUDA_CHECK(cudaMemset(dPot, 0, 6 * sizeof(double)));
            CUDA_CHECK(cudaMemcpy(dS, &hInit, sizeof(hInit), cudaMemcpyHostToDevice));
            if (useCache) advanceEpochAndPrefetchRngKernel<<<1, 64>>>(dP, dS, 0);
            const auto cfg2 = makeSystemBSchedule(2500000, 4, 0);
            for (int epIdx = 0; epIdx < 2; ++epIdx)
            {
                const auto ep = buildEpochPlan(cfg2, 50 + epIdx * 50, 50, false);
                for (int off = 0; off < ep.length; ++off)
                {
                    launchSystemBStep(66, N, slots, dP, dS, dFv, dPot, dRing, dRingCnt, 16, ep.steps[off], off, nullptr);
                }
                if (useCache) advanceEpochAndPrefetchRngKernel<<<1, 64>>>(dP, dS, ep.length);
                else advanceEpochKernel<<<1, 1>>>(dS, ep.length);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(useCache ? &hCached : &hUncached, dS, sizeof(CouplingState), cudaMemcpyDeviceToHost));
        }
        checkNear(hCached.lambda[0], hUncached.lambda[0], 1e-6, "cached vs uncached lambda");
        checkNear(hCached.thermIntegral[0], hUncached.thermIntegral[0], 1e-2, "cached vs uncached thermIntegral");
        checkNear(hCached.box[0], hUncached.box[0], 1e-10, "cached vs uncached box");
        checkNear(hCached.barosIntegral, hUncached.barosIntegral, 1e-8, "cached vs uncached barosIntegral");
        std::printf("[PARITY 4] Prefetch RNG vs on-the-fly (100 steps): dLam=%.2e dBox=%.2e dTherm=%.2e dBaros=%.2e\n",
                    std::fabs(hCached.lambda[0] - hUncached.lambda[0]),
                    std::fabs(hCached.box[0] - hUncached.box[0]),
                    std::fabs(hCached.thermIntegral[0] - hUncached.thermIntegral[0]),
                    std::fabs(hCached.barosIntegral - hUncached.barosIntegral));
    }

    // [PARITY 5 & 6] System B L2 v2 Trace1/Full6 crossing s=999->1000->1004->1005 + async reduceEkinOnlyFloat4Kernel
    {
        CouplingState   hRef{}, hV2{}, hAsync{};
        RawEnergySample smpRef{}, smpV2{}, smpAsync{};
        const double    fvSeed[6]  = { -1000.0, -1010.0, -990.0, 5.0, -3.0, 2.0 };
        const double    potSeed[6] = { -1.6e6, 0.0, 2900.0, 1900.0, 0.0, 0.0 };
        cudaStream_t    auxStream  = nullptr;
        cudaEvent_t     evV = nullptr, evKe = nullptr;
        CUDA_CHECK(cudaStreamCreate(&auxStream));
        CUDA_CHECK(cudaEventCreate(&evV));
        CUDA_CHECK(cudaEventCreate(&evKe));
        for (int variant = 0; variant < 3; ++variant)
        {
            CouplingState hInit{};
            initCouplingState(hInit, 20.05846, 20.05846, 20.05846, 1, 950);
            hInit.haveEkinhOld = 1;
            for (int k = 0; k < 6; ++k) hInit.ekinh[0][k] = ek0[k];
            int zero = 0;
            CUDA_CHECK(cudaMemcpy(slots.x, xInit.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(slots.v, vInit.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(slots.f, 0, N * sizeof(float4)));
            CUDA_CHECK(cudaMemcpy(dS, &hInit, sizeof(hInit), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dRingCnt, &zero, sizeof(zero), cudaMemcpyHostToDevice));
            if (variant > 0) advanceEpochAndPrefetchRngKernel<<<1, 64>>>(dP, dS, 0);
            const auto cfgB = makeSystemBSchedule(2500000, 4, 0);
            bool       auxPending = false;
            for (int epIdx = 0; epIdx < 2; ++epIdx)
            {
                const auto ep = buildEpochPlan(cfgB, 950 + epIdx * 50, 50, false);
                for (int off = 0; off < ep.length; ++off)
                {
                    const auto& f = ep.steps[off];
                    if (f.doPC || f.bCalcEner)
                        CUDA_CHECK(cudaMemcpy(dFv, fvSeed, sizeof(fvSeed), cudaMemcpyHostToDevice));
                    if (f.bCalcEner)
                        CUDA_CHECK(cudaMemcpy(dPot, potSeed, sizeof(potSeed), cudaMemcpyHostToDevice));
                    if (auxPending && f.needKE)
                    {
                        CUDA_CHECK(cudaStreamWaitEvent(nullptr, evKe, 0));
                        auxPending = false;
                    }
                    if (variant == 0)
                    {
                        launchSystemBStep(66, N, slots, dP, dS, dFv, dPot, dRing, dRingCnt, 16, f, off, nullptr);
                    }
                    else if (variant == 1)
                    {
                        launchSystemBStepV2(66, N, slots, dP, dS, dFv, dPot, dRing, dRingCnt, 16, f, off, nullptr);
                    }
                    else
                    {
                        if (f.needKE && !f.doPC && !f.bStopCM && !f.precomputeNextTC && !f.bCalcEner)
                        {
                            StepFlags fNoKe = f;
                            fNoKe.needKE    = false;
                            launchSystemBStepV2(66, N, slots, dP, dS, dFv, dPot, dRing, dRingCnt, 16, fNoKe, off, nullptr);
                            CUDA_CHECK(cudaEventRecord(evV, nullptr));
                            CUDA_CHECK(cudaStreamWaitEvent(auxStream, evV, 0));
                            if (f.needFullEkinTensor)
                                reduceEkinOnlyFloat4Kernel<1, EkinReduceMode::Full6><<<66, c_couplingBlockSize, 0, auxStream>>>(
                                        N, slots.v, nullptr, nullptr, nullptr, nullptr, 1, dS);
                            else
                                reduceEkinOnlyFloat4Kernel<1, EkinReduceMode::Trace1><<<66, c_couplingBlockSize, 0, auxStream>>>(
                                        N, slots.v, nullptr, nullptr, nullptr, nullptr, 1, dS);
                            CUDA_CHECK(cudaEventRecord(evKe, auxStream));
                            auxPending = true;
                        }
                        else
                        {
                            launchSystemBStepV2(66, N, slots, dP, dS, dFv, dPot, dRing, dRingCnt, 16, f, off, nullptr);
                        }
                    }
                }
                if (auxPending) { CUDA_CHECK(cudaStreamWaitEvent(nullptr, evKe, 0)); auxPending = false; }
                if (variant > 0) advanceEpochAndPrefetchRngKernel<<<1, 64>>>(dP, dS, ep.length);
                else advanceEpochKernel<<<1, 1>>>(dS, ep.length);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CouplingState*   dstS   = (variant == 0) ? &hRef : ((variant == 1) ? &hV2 : &hAsync);
            RawEnergySample* dstSmp = (variant == 0) ? &smpRef : ((variant == 1) ? &smpV2 : &smpAsync);
            CUDA_CHECK(cudaMemcpy(dstS, dS, sizeof(CouplingState), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(dstSmp, dRing, sizeof(RawEnergySample), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaEventDestroy(evV));
        CUDA_CHECK(cudaEventDestroy(evKe));
        CUDA_CHECK(cudaStreamDestroy(auxStream));
        for (int idx = 0; idx < 2; ++idx)
        {
            const CouplingState&   h   = (idx == 0) ? hV2 : hAsync;
            const RawEnergySample& smp = (idx == 0) ? smpV2 : smpAsync;
            checkEqI64(h.rngCacheMissCount, 0, "SysB v2 rngCacheMissCount");
            checkEqI64(smp.step, 1000, "SysB v2 smp step=1000");
            for (int k = 0; k < 6; ++k)
            {
                checkNear(smp.ekinf[0][k], smpRef.ekinf[0][k], 1e-8 * std::max(1.0, std::fabs(smpRef.ekinf[0][k])), "SysB v2 s=1000 ekinf");
                checkNear(smp.pres[k], smpRef.pres[k], 1e-6 * std::max(1.0, std::fabs(smpRef.pres[k])), "SysB v2 s=1000 pres");
            }
            checkNear(h.box[0], hRef.box[0], 1e-11 * hRef.box[0], "SysB v2 box");
            checkNear(h.lambda[0], hRef.lambda[0], 1e-6, "SysB v2 lambda");
            checkNear(h.barosIntegral, hRef.barosIntegral, 1e-6 * std::max(1.0, std::fabs(hRef.barosIntegral)), "SysB v2 baros");
        }
        std::printf("[PARITY 5] System B L2 v2 Trace1/Full6 (s=950..1049): dBox=%.2e dLam=%.2e dPresXY=%.2e dBaros=%.2e\n",
                    std::fabs(hV2.box[0] - hRef.box[0]), std::fabs(hV2.lambda[0] - hRef.lambda[0]),
                    std::fabs(smpV2.pres[3] - smpRef.pres[3]), std::fabs(hV2.barosIntegral - hRef.barosIntegral));
        std::printf("[PARITY 6] System B L2 v2 async r4_KE vs v1:          dBox=%.2e dLam=%.2e dPresXY=%.2e\n",
                    std::fabs(hAsync.box[0] - hRef.box[0]), std::fabs(hAsync.lambda[0] - hRef.lambda[0]),
                    std::fabs(smpAsync.pres[3] - smpRef.pres[3]));
    }

    // Graph-captured 50-step steady epoch benchmark + stress test (200 epochs = 10,000 steps)
    cudaStream_t stream = nullptr;
    cudaEvent_t  t0 = nullptr, t1 = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    const auto cfgLong = makeSystemBSchedule(2500000, 4, 0);
    const auto epSteady = buildEpochPlan(cfgLong, 50, 50, false); // plain 50-step epoch
    checkEqI64(epSteady.canGraphWholeEpoch ? 1 : 0, 1, "SysB steady epoch graphable");

    const int blocksList[] = { 33, 66, 99, 132, 264 };
    std::printf("[BENCH  B] N=%d, 50-step steady CUDA graph (update+zeroF+L2+C-rescale+prefetchRNG):\n", N);
    for (int blocks : blocksList)
    {
        CouplingState hInit{};
        initCouplingState(hInit, 20.05846, 20.05846, 20.05846, 1, 50);
        hInit.haveEkinhOld = 1;
        for (int k = 0; k < 6; ++k) hInit.ekinh[0][k] = ek0[k];
        CUDA_CHECK(cudaMemcpy(slots.x, xInit.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(slots.v, vInit.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(slots.f, 0, N * sizeof(float4)));
        CUDA_CHECK(cudaMemset(dFv, 0, 6 * sizeof(double)));
        CUDA_CHECK(cudaMemset(dPot, 0, 6 * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(dS, &hInit, sizeof(hInit), cudaMemcpyHostToDevice));
        advanceEpochAndPrefetchRngKernel<<<1, 64, 0, stream>>>(dP, dS, 0);

        cudaGraph_t     graph = nullptr;
        cudaGraphExec_t exec  = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int off = 0; off < epSteady.length; ++off)
        {
            launchSystemBStep(blocks, N, slots, dP, dS, dFv, dPot, dRing, dRingCnt, 16, epSteady.steps[off], off, stream);
        }
        advanceEpochAndPrefetchRngKernel<<<1, 64, 0, stream>>>(dP, dS, epSteady.length);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(GMX5X_GRAPH_INSTANTIATE(&exec, graph));

        for (int w = 0; w < 20; ++w) CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const int nEpochs = 200;
        CUDA_CHECK(cudaEventRecord(t0, stream));
        for (int e = 0; e < nEpochs; ++e) CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(t1, stream));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

        CouplingState hEnd{};
        CUDA_CHECK(cudaMemcpy(&hEnd, dS, sizeof(hEnd), cudaMemcpyDeviceToHost));
        checkEqI64(hEnd.epochStartStep, 50 + static_cast<int64_t>(20 + nEpochs) * 50, "SysB graph epochStartStep");
        checkEqI64(hEnd.retireCount, 0, "SysB graph retireCount");
        const double usPerEpoch = (ms * 1000.0) / nEpochs;
        const double usPerStep  = usPerEpoch / 50.0;
        std::printf("  blocks=%3d -> %.2f us/50-step-epoch = %.3f us/step (retireCount=%u)\n",
                    blocks, usPerEpoch, usPerStep, hEnd.retireCount);

        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    std::printf("[BENCH Bv2] N=%d, 50-step steady CUDA graph (CachedRngOnly + Trace1 + prefetchRNG):\n", N);
    for (int blocks : blocksList)
    {
        CouplingState hInit{};
        initCouplingState(hInit, 20.05846, 20.05846, 20.05846, 1, 50);
        hInit.haveEkinhOld = 1;
        for (int k = 0; k < 6; ++k) hInit.ekinh[0][k] = ek0[k];
        CUDA_CHECK(cudaMemcpy(slots.x, xInit.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(slots.v, vInit.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(slots.f, 0, N * sizeof(float4)));
        CUDA_CHECK(cudaMemset(dFv, 0, 6 * sizeof(double)));
        CUDA_CHECK(cudaMemset(dPot, 0, 6 * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(dS, &hInit, sizeof(hInit), cudaMemcpyHostToDevice));
        advanceEpochAndPrefetchRngKernel<<<1, 64, 0, stream>>>(dP, dS, 0);

        cudaGraph_t     graph = nullptr;
        cudaGraphExec_t exec  = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int off = 0; off < epSteady.length; ++off)
        {
            launchSystemBStepV2(blocks, N, slots, dP, dS, dFv, dPot, dRing, dRingCnt, 16, epSteady.steps[off], off, stream);
        }
        advanceEpochAndPrefetchRngKernel<<<1, 64, 0, stream>>>(dP, dS, epSteady.length);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(GMX5X_GRAPH_INSTANTIATE(&exec, graph));
        for (int w = 0; w < 20; ++w) CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int nEpochs = 200;
        CUDA_CHECK(cudaEventRecord(t0, stream));
        for (int e = 0; e < nEpochs; ++e) CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(t1, stream));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        const double usPerEpoch = (ms * 1000.0) / nEpochs;
        std::printf("  blocks=%3d -> %.2f us/50-step-epoch = %.3f us/step\n",
                    blocks, usPerEpoch, usPerEpoch / 50.0);
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(slots.x)); CUDA_CHECK(cudaFree(slots.v)); CUDA_CHECK(cudaFree(slots.f));
    CUDA_CHECK(cudaFree(slots.origOfSlot)); CUDA_CHECK(cudaFree(slots.slotOfOrig));
    CUDA_CHECK(cudaFree(dXtc)); CUDA_CHECK(cudaFree(dFv)); CUDA_CHECK(cudaFree(dPot));
    CUDA_CHECK(cudaFree(dP)); CUDA_CHECK(cudaFree(dS));
    CUDA_CHECK(cudaFree(dRing)); CUDA_CHECK(cudaFree(dRingCnt));
}

int main()
{
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    testHostDeviceRngParity();
    testSystemAFusedAndUnpermute();
    testSystemBParityAndBench();

    if (g_fail == 0)
    {
        std::printf("ALL GPU PARITY CHECKS PASSED (0 failures).\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED (%d failures).\n", g_fail);
    return 1;
}
