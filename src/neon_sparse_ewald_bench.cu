// Standalone CUDA parity & latency microbenchmark for src/neon_sparse_ewald.cuh
// on System C (SP2_SURF762_v21, M=1156 charged beads) or any compatible .gro file.
// Compile WITHOUT -use_fast_math:
//   nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -Wall,-Wextra,-Werror src/neon_sparse_ewald_bench.cu -o bench
#include "neon_sparse_ewald.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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

template<bool CalcVir, bool TraceOnly, bool CalcEner, bool SplitBeta>
static void runBench(const char* label, SparseEwaldParams p, int splitJ,
                     const uint4* dU32, const int* dSlot, const double* dBox,
                     float4* dF, double* dVir, double* dScr, int* dFail,
                     int iters)
{
    dim3 block(32, 4);
    dim3 grid((p.numCharged + 31) / 32, splitJ);
    for (int i = 0; i < 50; ++i)
    {
        ewaldRealSpaceKernel<CalcVir, TraceOnly, CalcEner, SplitBeta, true>
                <<<grid, block>>>(p, dU32, dSlot, dBox, dF, dVir, dScr, dFail);
    }
    ck(cudaDeviceSynchronize(), "warmup");
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "ev0");
    ck(cudaEventCreate(&t1), "ev1");
    ck(cudaEventRecord(t0), "rec0");
    for (int i = 0; i < iters; ++i)
    {
        ewaldRealSpaceKernel<CalcVir, TraceOnly, CalcEner, SplitBeta, true>
                <<<grid, block>>>(p, dU32, dSlot, dBox, dF, dVir, dScr, dFail);
    }
    ck(cudaEventRecord(t1), "rec1");
    ck(cudaEventSynchronize(t1), "sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
    std::printf("  %-26s splitJ=%d  %.3f us/launch\n", label, splitJ, (ms * 1000.0) / iters);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
}

int main(int argc, char** argv)
{
    const char* groPath = (argc > 1) ? argv[1] : "benchmarks/sp2_surf762_pme/prod.gro";
    const double alpha  = (argc > 2) ? std::atof(argv[2]) : 0.35;
    const double rcElec = (argc > 3) ? std::atof(argv[3]) : 10.5;

    std::ifstream in(groPath);
    if (!in.good())
    {
        std::fprintf(stderr, "Cannot open %s\n", groPath);
        return 1;
    }
    std::string line;
    std::getline(in, line);
    std::getline(in, line);
    const int n = std::stoi(line);
    std::vector<double> hx, hq;
    auto trim = [](const std::string& s) {
        const auto a = s.find_first_not_of(" \t");
        const auto b = s.find_last_not_of(" \t");
        return (a == std::string::npos) ? std::string() : s.substr(a, b - a + 1);
    };
    for (int i = 0; i < n; ++i)
    {
        std::getline(in, line);
        const std::string rt = trim(line.substr(5, 5));
        const std::string at = trim(line.substr(10, 5));
        double qi = 0.0;
        if (rt == "SUR" && (at == "Q05" || at == "Q10")) qi = 1.0;
        else if (rt == "CL" && at == "CL") qi = -1.0;
        else if (rt == "NA" && at == "NA") qi = 1.0;
        if (qi != 0.0)
        {
            hx.push_back(std::stod(line.substr(20, 8)));
            hx.push_back(std::stod(line.substr(28, 8)));
            hx.push_back(std::stod(line.substr(36, 8)));
            hq.push_back(qi);
        }
    }
    double box[3];
    in >> box[0] >> box[1] >> box[2];
    const int M = static_cast<int>(hq.size());

    SparseEwaldParams p{};
    p.numCharged = M;
    p.numExcl    = 0;
    p.ke         = c_one4PiEps0 / 15.0;
    p.alpha      = alpha;
    p.rcElec     = rcElec;
    p.betaStock  = 1.0 / 0.352179;
    p.rcStock    = 1.1;
    p.shiftStock = std::erfc(p.betaStock * p.rcStock) / p.rcStock;
    for (double qi : hq) p.sumQ2 += qi * qi;

    std::vector<double> refF(3 * M, 0.0);
    double refVir[6] = { 0 }, refScr[c_numScratchEner] = { 0 };
    if (!evalRealSpaceAndExclHostFP64(p, hx.data(), hq.data(), nullptr, box, refF.data(), refVir, refScr))
    {
        std::fprintf(stderr, "Host box check failed\n");
        return 1;
    }

    std::vector<float4> hX4(M);
    std::vector<float>  hQf(M);
    std::vector<int>    hSlot(M);
    for (int i = 0; i < M; ++i)
    {
        hX4[i]   = make_float4(static_cast<float>(hx[3 * i]), static_cast<float>(hx[3 * i + 1]),
                               static_cast<float>(hx[3 * i + 2]), 0.0f);
        hQf[i]   = static_cast<float>(hq[i]);
        hSlot[i] = i;
    }

    float4 *dX4 = nullptr, *dFrac = nullptr, *dF = nullptr;
    float*  dQ = nullptr;
    int *dSlot = nullptr, *dFail = nullptr;
    uint4*  dU32 = nullptr;
    double *dBox = nullptr, *dVir = nullptr, *dScr = nullptr;
    ck(cudaMalloc(&dX4, M * sizeof(float4)), "dX4");
    ck(cudaMalloc(&dFrac, M * sizeof(float4)), "dFrac");
    ck(cudaMalloc(&dF, M * sizeof(float4)), "dF");
    ck(cudaMalloc(&dQ, M * sizeof(float)), "dQ");
    ck(cudaMalloc(&dSlot, M * sizeof(int)), "dSlot");
    ck(cudaMalloc(&dFail, sizeof(int)), "dFail");
    ck(cudaMalloc(&dU32, M * sizeof(uint4)), "dU32");
    ck(cudaMalloc(&dBox, 3 * sizeof(double)), "dBox");
    ck(cudaMalloc(&dVir, 6 * sizeof(double)), "dVir");
    ck(cudaMalloc(&dScr, c_numScratchEner * sizeof(double)), "dScr");
    ck(cudaMemcpy(dX4, hX4.data(), M * sizeof(float4), cudaMemcpyHostToDevice), "cpX");
    ck(cudaMemcpy(dQ, hQf.data(), M * sizeof(float), cudaMemcpyHostToDevice), "cpQ");
    ck(cudaMemcpy(dSlot, hSlot.data(), M * sizeof(int), cudaMemcpyHostToDevice), "cpSlot");
    ck(cudaMemcpy(dBox, box, 3 * sizeof(double), cudaMemcpyHostToDevice), "cpBox");
    ck(cudaMemset(dF, 0, M * sizeof(float4)), "zF");
    ck(cudaMemset(dVir, 0, 6 * sizeof(double)), "zV");
    ck(cudaMemset(dScr, 0, c_numScratchEner * sizeof(double)), "zS");
    ck(cudaMemset(dFail, 0, sizeof(int)), "zFail");

    gatherChargedFloat4Kernel<true><<<(M + 127) / 128, 128>>>(M, dSlot, dQ, dX4, dBox, rcElec, dU32, dFrac, dFail);
    dim3 block(32, 4), grid((M + 31) / 32, 4);
    ewaldRealSpaceKernel<true, false, true, true, true><<<grid, block>>>(p, dU32, dSlot, dBox, dF, dVir, dScr, dFail);
    ck(cudaDeviceSynchronize(), "parity");

    std::vector<float4> gF(M);
    double gVir[6], gScr[c_numScratchEner];
    int gFail = 0;
    ck(cudaMemcpy(gF.data(), dF, M * sizeof(float4), cudaMemcpyDeviceToHost), "gF");
    ck(cudaMemcpy(gVir, dVir, 6 * sizeof(double), cudaMemcpyDeviceToHost), "gV");
    ck(cudaMemcpy(gScr, dScr, c_numScratchEner * sizeof(double), cudaMemcpyDeviceToHost), "gS");
    ck(cudaMemcpy(&gFail, dFail, sizeof(int), cudaMemcpyDeviceToHost), "gFail");

    double fErr2 = 0.0, fRef2 = 0.0, fMax = 0.0;
    for (int i = 0; i < M; ++i)
    {
        const double gx[3] = { gF[i].x, gF[i].y, gF[i].z };
        for (int k = 0; k < 3; ++k)
        {
            const double d = gx[k] - refF[3 * i + k];
            fErr2 += d * d;
            fRef2 += refF[3 * i + k] * refF[3 * i + k];
            fMax = std::fmax(fMax, std::fabs(d));
        }
    }
    double vMax = 0.0;
    for (int k = 0; k < 6; ++k) vMax = std::fmax(vMax, std::fabs(gVir[k] - refVir[k]));
    std::printf("PARITY M=%d alpha=%.3f rc=%.2f fail=%d\n", M, alpha, rcElec, gFail);
    std::printf("  force relL2=%.3e  maxAbs=%.3e kJ/mol/nm\n", std::sqrt(fErr2 / fRef2), fMax);
    std::printf("  E_sr(a)  got=%.6f ref=%.6f diff=%.3e\n", gScr[0], refScr[0], std::fabs(gScr[0] - refScr[0]));
    std::printf("  E_sr(b)  got=%.6f ref=%.6f diff=%.3e\n", gScr[2], refScr[2], std::fabs(gScr[2] - refScr[2]));
    std::printf("  E_shift  got=%.6f ref=%.6f diff=%.3e\n", gScr[4], refScr[4], std::fabs(gScr[4] - refScr[4]));
    std::printf("  vir maxAbs=%.3e kJ/mol\n", vMax);

    std::printf("LATENCY (iters=2000):\n");
    for (int sj : { 1, 2, 4, 8 })
    {
        runBench<false, false, false, false>("plain", p, sj, dU32, dSlot, dBox, dF, dVir, dScr, dFail, 2000);
        runBench<true, true, false, false>("vir_trace", p, sj, dU32, dSlot, dBox, dF, dVir, dScr, dFail, 2000);
        runBench<true, false, true, true>("ener_split_vir6", p, sj, dU32, dSlot, dBox, dF, dVir, dScr, dFail, 500);
    }

    cudaFree(dX4); cudaFree(dFrac); cudaFree(dF); cudaFree(dQ); cudaFree(dSlot);
    cudaFree(dFail); cudaFree(dU32); cudaFree(dBox); cudaFree(dVir); cudaFree(dScr);
    return (gFail == 0 && std::sqrt(fErr2 / fRef2) < 5e-6) ? 0 : 1;
}
