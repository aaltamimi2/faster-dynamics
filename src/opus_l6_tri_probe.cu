// [OPUS] L6-A triangle-path latency probe: where do the ~4 us of the fused update go?
//  (1) CUDA-graph per-launch time of: empty kernel (same grid), full triangle kernel, triangle block only,
//      leap-frog blocks only, and the register path for reference
//  (2) clock64 cycles of lincsTri for one block of 96 triangles, with phases removed by data
//      (no spread/construct, order 0, iter 0) and the SM clock (cycles per globaltimer ns)
// Build: nvcc -std=c++17 -O3 -arch=sm_89 -I src src/opus_l6_tri_probe.cu -o opus_build/l6/tri_probe
// Run:   opus_build/l6/tri_probe build/list/A.cgl
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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

namespace ob = gmx5x::opus_bonded;

__global__ void emptyKernel(int* p)
{
    if (p != nullptr && threadIdx.x == 1023)
    {
        p[0] = 1;
    }
}

__device__ __forceinline__ unsigned long long globalTimer()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

//! cycles of the triangle work of one block (max over threads written by thread 0 via shared max)
template<bool A, bool V, bool E>
__global__ void __launch_bounds__(128) probeTri(ob::UpdateArgs u, long long* out)
{
    __shared__ long long s_max;
    if (threadIdx.x == 0)
    {
        s_max = 0;
    }
    float red[13] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    bool  warn    = false;
    __syncthreads();
    const long long          t0 = clock64();
    const unsigned long long g0 = globalTimer();
    for (int k = threadIdx.x; k < u.nSmall; k += blockDim.x)
    {
        ob::lincsTri<A, V, E>(u, k, false, red, warn);
    }
    __threadfence_block();
    const long long          t1 = clock64();
    const unsigned long long g1 = globalTimer();
    float                    s  = 0.0F;
    for (int c = 0; c < 13; c++)
    {
        s += red[c];
    }
    atomicMax(reinterpret_cast<unsigned long long*>(&s_max), static_cast<unsigned long long>(t1 - t0));
    __syncthreads();
    if (threadIdx.x == 0)
    {
        out[0] = s_max;
        out[1] = static_cast<long long>(g1 - g0);
        out[2] = (warn || s == 1234.5F) ? 1 : 0;
    }
}

//! SM cycles per ns
__global__ void clockCal(long long* out)
{
    const long long          c0 = clock64();
    const unsigned long long g0 = globalTimer();
    while (globalTimer() - g0 < 200000ULL)
    {
    }
    out[0] = clock64() - c0;
    out[1] = static_cast<long long>(globalTimer() - g0);
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s A.cgl\n", argv[0]);
        return 2;
    }
    gmx5x::HostSystem s = gmx5x::HostSystem::load(argv[1]);
    const int         n = s.size();
    cudaStream_t      st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    gmx5x::CgBondedTopology* topo = gmx5x::createBondedTopology(s, st);
    std::printf("A: %d atoms, %d triangles, triPath %d\n", n, topo->nSmall, int(topo->triPath));
    // state: identity permutation, fixture x/v, random forces
    std::vector<float4> hx(n), hv(n), hf(n);
    std::vector<int>    ident(n);
    std::mt19937        rng(7);
    std::normal_distribution<float> g(0.0F, 100.0F);
    for (int i = 0; i < n; i++)
    {
        hx[i]    = make_float4(s.x[i].x, s.x[i].y, s.x[i].z, 0.0F);
        hv[i]    = make_float4(s.v[i].x, s.v[i].y, s.v[i].z, s.v[i].invMass);
        hf[i]    = make_float4(g(rng), g(rng), g(rng), 0.0F);
        ident[i] = i;
    }
    float4 *dx, *dv, *df;
    int *   dId, *dFail, *dFresh;
    double *dBox, *dSv, *dFv;
    float * dLam, *dRmsd;
    unsigned short* dTc;
    long long*      dOut;
    CK(cudaMalloc(&dx, n * sizeof(float4)));
    CK(cudaMalloc(&dv, n * sizeof(float4)));
    CK(cudaMalloc(&df, n * sizeof(float4)));
    CK(cudaMalloc(&dId, n * sizeof(int)));
    CK(cudaMalloc(&dFail, sizeof(int)));
    CK(cudaMalloc(&dFresh, sizeof(int)));
    CK(cudaMalloc(&dBox, 3 * sizeof(double)));
    CK(cudaMalloc(&dSv, 6 * sizeof(double)));
    CK(cudaMalloc(&dFv, 6 * sizeof(double)));
    CK(cudaMalloc(&dLam, 8 * sizeof(float)));
    CK(cudaMalloc(&dRmsd, sizeof(float)));
    CK(cudaMalloc(&dTc, n * sizeof(unsigned short)));
    CK(cudaMalloc(&dOut, 8 * sizeof(long long)));
    std::vector<unsigned short> tc(s.tcGroup.begin(), s.tcGroup.end());
    const float                 lam[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
    CK(cudaMemcpy(dx, hx.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(df, hf.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dId, ident.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dBox, s.box.data(), 3 * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dLam, lam, sizeof lam, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dTc, tc.data(), n * sizeof(unsigned short), cudaMemcpyHostToDevice));
    CK(cudaMemset(dFail, 0, sizeof(int)));

    ob::UpdateArgs u{};
    u.x = dx;
    u.v = dv;
    u.f = df;
    u.origOfSlot = dId;
    u.slotOfOrig = dId;
    u.lambda = dLam;
    u.tcGroup = dTc;
    u.shakeVir6 = dSv;
    u.constrRmsd = dRmsd;
    u.failure = dFail;
    u.box = dBox;
    u.nAtoms = n;
    u.dt = 0.02F;
    u.nConstraints = topo->nConstraints;
    u.order = topo->lincsOrder;
    u.iter = topo->lincsIter;
    u.hasTriangles = topo->hasTriangles ? 1 : 0;
    u.wfac = topo->lincsWfac;
    u.vsFresh = dFresh;
    u.forceVir6 = dFv;
    u.smAtom = topo->d_smAtom;
    u.smInfo = topo->d_smInfo;
    u.smLen = topo->d_smLen;
    u.smMf = topo->d_smMf;
    u.smSkipOrig = topo->d_smSkipOrig;
    u.smVsStart = topo->d_smVsStart;
    u.smVsOrig = topo->d_smVsOrig;
    u.smVsPar = topo->d_smVsPar;
    u.nSmall = topo->nSmall;
    u.doSpread = 1;
    u.doConstruct = 1;
    u.triAtom = topo->d_triAtom;
    u.triLen = topo->d_triLen;
    u.triMf = topo->d_triMf;
    u.triVsOrig = topo->d_triVsOrig;
    u.triVsPar = topo->d_triVsPar;
    u.nLeapBlocks = (n + ob::c_smallBlock - 1) / ob::c_smallBlock;
    const int grid = u.nLeapBlocks + 1;

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    // graph of 50 launches, replayed 200 times: per-launch microseconds
    auto graphTime = [&](auto&& launch) {
        cudaGraph_t     gr;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int q = 0; q < 50; q++) launch();
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
        for (int w = 0; w < 20; w++) CK(cudaGraphLaunch(ge, st));
        CK(cudaEventRecord(e0, st));
        for (int it = 0; it < 200; it++) CK(cudaGraphLaunch(ge, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gr));
        return 1000.0 * ms / (200 * 50);
    };
    const double tEmpty1  = graphTime([&] { emptyKernel<<<1, 128, 0, st>>>(nullptr); });
    const double tEmpty   = graphTime([&] { emptyKernel<<<grid, 128, 0, st>>>(nullptr); });
    const double tTri     = graphTime([&] { ob::constrainedUpdateTriKernel<false, false, false><<<grid, 128, 0, st>>>(u); });
    const double tTriAll  = graphTime([&] { ob::constrainedUpdateTriKernel<true, true, true><<<grid, 128, 0, st>>>(u); });
    const double tTriOnly = graphTime([&] { ob::constrainedUpdateTriKernel<false, false, false><<<1, 128, 0, st>>>(u); });
    ob::UpdateArgs ul = u;
    ul.nSmall         = 0;
    const double tLeap = graphTime([&] { ob::constrainedUpdateTriKernel<false, false, false><<<grid, 128, 0, st>>>(ul); });
    ob::UpdateArgs uns = u;
    uns.doSpread = 0;
    uns.doConstruct = 0;
    const double tTriNoVs = graphTime([&] { ob::constrainedUpdateTriKernel<false, false, false><<<1, 128, 0, st>>>(uns); });
    ob::UpdateArgs uo = u;
    uo.order          = 0;
    const double tTriO0 = graphTime([&] { ob::constrainedUpdateTriKernel<false, false, false><<<1, 128, 0, st>>>(uo); });
    ob::UpdateArgs ui = u;
    ui.iter           = 0;
    const double tTriI0 = graphTime([&] { ob::constrainedUpdateTriKernel<false, false, false><<<1, 128, 0, st>>>(ui); });
    const double tSmall = graphTime([&] { ob::constrainedUpdateSmallKernel<false, false, false><<<grid, 128, 0, st>>>(u); });
    CK(cudaGetLastError());
    std::printf("graph per launch (us): empty 1x128 %.2f | empty %dx128 %.2f | triangle full %.2f (tc+vir+ener %.2f) | "
                "triangle block only %.2f | leap-frog blocks only %.2f | register path %.2f\n",
                tEmpty1, grid, tEmpty, tTri, tTriAll, tTriOnly, tLeap, tSmall);
    std::printf("triangle block only, phases removed: no spread/construct %.2f | order 0 %.2f | iter 0 %.2f\n", tTriNoVs,
                tTriO0, tTriI0);

    // cycles inside the triangle block
    long long cal[2];
    clockCal<<<1, 1, 0, st>>>(dOut);
    CK(cudaMemcpyAsync(cal, dOut, sizeof cal, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    const double ghz = double(cal[0]) / double(cal[1]);
    auto cycles = [&](const ob::UpdateArgs& a, bool all) {
        long long best = 1LL << 60, bestNs = 0, o[3];
        for (int r = 0; r < 50; r++)
        {
            if (all)
            {
                probeTri<true, true, true><<<1, 128, 0, st>>>(a, dOut);
            }
            else
            {
                probeTri<false, false, false><<<1, 128, 0, st>>>(a, dOut);
            }
            CK(cudaMemcpyAsync(o, dOut, sizeof o, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (o[0] < best)
            {
                best   = o[0];
                bestNs = o[1];
            }
        }
        return std::make_pair(best, bestNs);
    };
    const auto cFull = cycles(u, false), cAll = cycles(u, true), cNoVs = cycles(uns, false), cO0 = cycles(uo, false),
               cI0 = cycles(ui, false);
    std::printf("SM clock %.3f GHz (clock64 / globaltimer)\n", ghz);
    std::printf("lincsTri block cycles (ns): full %lld (%lld) | tc+vir+ener %lld (%lld) | no spread/construct %lld (%lld) | "
                "order 0 %lld (%lld) | iter 0 %lld (%lld)\n",
                cFull.first, cFull.second, cAll.first, cAll.second, cNoVs.first, cNoVs.second, cO0.first, cO0.second,
                cI0.first, cI0.second);
    gmx5x::destroyBondedTopology(topo);
    return 0;
}
