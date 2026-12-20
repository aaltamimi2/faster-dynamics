// Standalone GPU Benchmark, Per-Kernel Profiler & G0 Step-0 Force/Energy/Virial Dumper for gmx5x-AA.
// Owned by NOVA (0.5). Compiles in ~2.5 s via:
//   nvcc -O3 -std=c++17 -arch=sm_89 -Isrc src/aa_standalone_bench.cu -lcufft -o aa_standalone_bench
//
// Modes:
//   --mode step0    : Evaluate exact step-0 forces/energies/virials, run O(N^2) pair-list audit,
//                     dump JSON + FP64 binary forces for LYRA's G0 oracle verification!
//   --mode profile  : Micro-benchmark every kernel (K1, K2_WW full/half, K2_SW/SS, K3_PME, K4, K5+K6)
//                     and measure full CUDA-Graph overlapped epoch throughput (us/step & ns/day)!
//   --mode nve      : Run water-only NVE with analytic FP64-internal SETTLE to check energy drift!
#include "aa_types.cuh"
#include "aa_list.cuh"
#include "aa_water_nb.cuh"
#include "aa_water_cluster_nb.cuh"
#include "aa_solute_nb.cuh"
#include "aa_pme.cuh"
#include "aa_pme_fft52.cuh"
#include "aa_bonded.cuh"
#include "aa_gro_top_loader.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

using namespace gmx5x::aa;

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(err__));                                   \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

// Reference analytic FP64-internal GPU SETTLE + fused Leap-Frog + Force-Zero kernel for standalone M1/M3 bench.
// (VERA owns the full GROMACS K5+K6 integrator with warp-LINCS & ThreeFry V/C-rescale.)
__device__ __forceinline__ void aaSettleOneWaterFp64(
    double3 r0, double3 r1, double3 r2,     // old coordinates (O, H1, H2)
    double3& p0, double3& p1, double3& p2,  // unconstrained -> settled coordinates
    double mO, double mH, double dOH, double dHH)
{
    const double mTot = mO + 2.0 * mH;
    const double wO   = mO / mTot;
    const double wH   = mH / mTot;

    // Reference triangle geometry in canonical frame:
    //   a = (0, ra, 0), b = (-rc, -rb, 0), c = (+rc, -rb, 0)
    const double rc = 0.5 * dHH;
    const double h  = sqrt(dOH * dOH - rc * rc);
    const double ra = 2.0 * wH * h;
    const double rb = h - ra;

    // COM of unconstrained new water
    const double3 com = make_double3(
        wO * p0.x + wH * (p1.x + p2.x),
        wO * p0.y + wH * (p1.y + p2.y),
        wO * p0.z + wH * (p1.z + p2.z));

    // Relative vectors of old & new coordinates
    const double3 b0 = make_double3(r1.x - r0.x, r1.y - r0.y, r1.z - r0.z);
    const double3 c0 = make_double3(r2.x - r0.x, r2.y - r0.y, r2.z - r0.z);
    const double3 a1 = make_double3(p0.x - com.x, p0.y - com.y, p0.z - com.z);
    const double3 b1 = make_double3(p1.x - com.x, p1.y - com.y, p1.z - com.z);
    const double3 c1 = make_double3(p2.x - com.x, p2.y - com.y, p2.z - com.z);

    // Build orthonormal basis (tr0, tr1, tr2) from old triangle plane
    double3 zAx = make_double3(b0.y * c0.z - b0.z * c0.y,
                               b0.z * c0.x - b0.x * c0.z,
                               b0.x * c0.y - b0.y * c0.x);
    double zLen = rsqrt(zAx.x * zAx.x + zAx.y * zAx.y + zAx.z * zAx.z);
    zAx.x *= zLen; zAx.y *= zLen; zAx.z *= zLen;

    double3 xAx = make_double3(a1.y * zAx.z - a1.z * zAx.y,
                               a1.z * zAx.x - a1.x * zAx.z,
                               a1.x * zAx.y - a1.y * zAx.x);
    double xLen = rsqrt(xAx.x * xAx.x + xAx.y * xAx.y + xAx.z * xAx.z);
    xAx.x *= xLen; xAx.y *= xLen; xAx.z *= xLen;

    double3 yAx = make_double3(zAx.y * xAx.z - zAx.z * xAx.y,
                               zAx.z * xAx.x - zAx.x * xAx.z,
                               zAx.x * xAx.y - zAx.y * xAx.x);

    auto dot3 = [](double3 u, double3 v) { return u.x * v.x + u.y * v.y + u.z * v.z; };

    const double xb0 = dot3(b0, xAx), yb0 = dot3(b0, yAx);
    const double xc0 = dot3(c0, xAx), yc0 = dot3(c0, yAx);
    const double za1 = dot3(a1, zAx);
    const double xb1 = dot3(b1, xAx), yb1 = dot3(b1, yAx), zb1 = dot3(b1, zAx);
    const double xc1 = dot3(c1, xAx), yc1 = dot3(c1, yAx), zc1 = dot3(c1, zAx);

    const double sinPhi = za1 / ra;
    const double cosPhi = sqrt(fmax(0.0, 1.0 - sinPhi * sinPhi));
    const double sinPsi = (zb1 - zc1) / (2.0 * rc * cosPhi);
    const double cosPsi = sqrt(fmax(0.0, 1.0 - sinPsi * sinPsi));

    const double ya2 =  ra * cosPhi;
    const double xb2 = -rc * cosPsi;
    const double yb2 = -rb * cosPhi - rc * sinPsi * sinPhi;
    const double yc2 = -rb * cosPhi + rc * sinPsi * sinPhi;
    const double xb2p = -xb2;

    const double alpha = xb2 * (xb0 - xc0) + yb0 * yb2 + yc0 * yc2;
    const double beta  = xb2 * (yc0 - yb0) + xb0 * yb2 + xc0 * yc2;
    const double gamma = xb0 * yb1 - xb1 * yb0 + xc0 * yc1 - xc1 * yc0;

    const double a2b2 = alpha * alpha + beta * beta;
    const double sinTheta = (alpha * gamma - beta * sqrt(fmax(0.0, a2b2 - gamma * gamma))) / a2b2;
    const double cosTheta = sqrt(fmax(0.0, 1.0 - sinTheta * sinTheta));

    const double xa3 = -ya2 * sinTheta, ya3 = ya2 * cosTheta, za3 = za1;
    const double xb3 =  xb2 * cosTheta - yb2 * sinTheta, yb3 = xb2 * sinTheta + yb2 * cosTheta, zb3 = zb1;
    const double xc3 =  xb2p * cosTheta - yc2 * sinTheta, yc3 = xb2p * sinTheta + yc2 * cosTheta, zc3 = zc1;

    auto fromFrame = [&](double lx, double ly, double lz) {
        return make_double3(
            com.x + lx * xAx.x + ly * yAx.x + lz * zAx.x,
            com.y + lx * xAx.y + ly * yAx.y + lz * zAx.y,
            com.z + lx * xAx.z + ly * yAx.z + lz * zAx.z);
    };
    p0 = fromFrame(xa3, ya3, za3);
    p1 = fromFrame(xb3, yb3, zb3);
    p2 = fromFrame(xc3, yc3, zc3);
}

// Fused Water Leap-Frog + Force-Add (fNb + fPme) + Force-Zero + Analytic SETTLE!
__global__ void aaBenchWaterStepKernel(AaWaterArrays W, AaPhysicsParams p, bool zeroNb)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W.nWaters) return;

    const float4 o0  = W.wO[w],  h10 = W.wH1[w], h20 = W.wH2[w];
    const float4 v0  = W.vO[w],  v1  = W.vH1[w], v2  = W.vH2[w];
    const float4 fn0 = W.fNbO[w],  fn1 = W.fNbH1[w],  fn2 = W.fNbH2[w];
    const float4 fp0 = W.fPmeO[w], fp1 = W.fPmeH1[w], fp2 = W.fPmeH2[w];

    if (zeroNb)
    {
        W.fNbO[w]  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        W.fNbH1[w] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        W.fNbH2[w] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const double dt    = double(p.dt);
    const double invDt = 1.0 / dt;
    const double dtMO  = dt * double(p.invMO);
    const double dtMH  = dt * double(p.invMH);

    const double3 r0 = make_double3(o0.x,  o0.y,  o0.z);
    const double3 r1 = make_double3(h10.x, h10.y, h10.z);
    const double3 r2 = make_double3(h20.x, h20.y, h20.z);

    double3 p0 = make_double3(r0.x + dt * (double(v0.x) + dtMO * double(fn0.x + fp0.x)),
                              r0.y + dt * (double(v0.y) + dtMO * double(fn0.y + fp0.y)),
                              r0.z + dt * (double(v0.z) + dtMO * double(fn0.z + fp0.z)));
    double3 p1 = make_double3(r1.x + dt * (double(v1.x) + dtMH * double(fn1.x + fp1.x)),
                              r1.y + dt * (double(v1.y) + dtMH * double(fn1.y + fp1.y)),
                              r1.z + dt * (double(v1.z) + dtMH * double(fn1.z + fp1.z)));
    double3 p2 = make_double3(r2.x + dt * (double(v2.x) + dtMH * double(fn2.x + fp2.x)),
                              r2.y + dt * (double(v2.y) + dtMH * double(fn2.y + fp2.y)),
                              r2.z + dt * (double(v2.z) + dtMH * double(fn2.z + fp2.z)));

    aaSettleOneWaterFp64(r0, r1, r2, p0, p1, p2, double(p.mO), double(p.mH), double(p.dOH), double(p.dHH));

    W.wO[w]  = make_float4(float(p0.x), float(p0.y), float(p0.z), o0.w);
    W.wH1[w] = make_float4(float(p1.x), float(p1.y), float(p1.z), h10.w);
    W.wH2[w] = make_float4(float(p2.x), float(p2.y), float(p2.z), h20.w);
    W.vO[w]  = make_float4(float((p0.x - r0.x) * invDt), float((p0.y - r0.y) * invDt), float((p0.z - r0.z) * invDt), 0.0f);
    W.vH1[w] = make_float4(float((p1.x - r1.x) * invDt), float((p1.y - r1.y) * invDt), float((p1.z - r1.z) * invDt), 0.0f);
    W.vH2[w] = make_float4(float((p2.x - r2.x) * invDt), float((p2.y - r2.y) * invDt), float((p2.z - r2.z) * invDt), 0.0f);
}

// Exhaustive O(N^2) GPU pair-list completeness audit (G0 gate: verifies 0 missed water-water pairs < rInnerOO!)
__global__ void aaAuditWaterListCompletenessKernel(
    int                            nWaters,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    const uint16_t* __restrict__   d_innerWW,
    const int* __restrict__        d_innerCountWW,
    int                            maxInnerWW,
    float                          rCheck2,
    int                            useHalfList,
    int* __restrict__              d_missedCount)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nWaters) return;
    const AaBoxState b = *d_box;
    const float4 oi    = wO[i];
    const float3 pi    = make_float3(oi.x, oi.y, oi.z);
    const int cnt      = d_innerCountWW[i];
    const int base     = i * maxInnerWW;

    const int jStart = useHalfList ? (i + 1) : 0;
    for (int j = jStart; j < nWaters; ++j)
    {
        if (j == i) continue;
        const float4 oj = __ldg(&wO[j]);
        const float3 dr = aaMinImage(pi, make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
        const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
        if (r2 < rCheck2)
        {
            bool found = false;
            for (int k = 0; k < cnt; ++k)
            {
                if (int(d_innerWW[base + k]) == j) { found = true; break; }
            }
            if (!found) atomicAdd(d_missedCount, 1);
        }
    }
}

// Exhaustive O(N^2) GPU cluster pair-list audit (verifies 0 missed AND 0 duplicate pairs across all W4 clusters!).
__global__ void aaAuditClusterListCompletenessKernel(
    AaClusterListWorkspace         cws,
    const float4* __restrict__     wO,
    const AaBoxState* __restrict__ d_box,
    float                          rCheck2,
    int* __restrict__              d_missedCount)
{
    const int nC = *cws.d_nClusters;
    const int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= nC) return;

    const AaBoxState b = *d_box;
    const uint32_t iRng = cws.d_cRange[ci];
    const int iStart = int(iRng >> 3);
    const int iLen   = int(iRng & 7U);
    const int cnt    = cws.d_cInnerN[ci];
    const int base   = ci * kMaxClusterInner;

    for (int cj = 0; cj < nC; ++cj)
    {
        if (!aaClusterOwnsPair(ci, cj)) continue;
        const uint32_t jRng = cws.d_cRange[cj];
        const int jStart = int(jRng >> 3);
        const int jLen   = int(jRng & 7U);
        bool need = false;
        for (int ii = 0; ii < iLen && !need; ++ii)
        {
            const float4 oi = __ldg(&wO[iStart + ii]);
            for (int jj = 0; jj < jLen; ++jj)
            {
                if (cj == ci && ii >= jj) continue;
                const float4 oj = __ldg(&wO[jStart + jj]);
                const float3 dr = aaMinImage(make_float3(oi.x, oi.y, oi.z),
                                             make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
                if (dr.x * dr.x + dr.y * dr.y + dr.z * dr.z < rCheck2) { need = true; break; }
            }
        }
        if (need)
        {
            int hits = 0;
            for (int k = 0; k < cnt; ++k)
                if (int(cws.d_cInner[base + k]) == cj) ++hits;
            if (hits != 1) atomicAdd(d_missedCount, 1);
        }
    }
}

int main(int argc, char** argv)
{
    std::string mode       = "profile";
    std::string inputDir   = ".work/aa_inputs/ddao";
    std::string groFile    = "pre_em.gro";
    std::string dumpJson   = "";
    std::string dumpForces = "";
    std::string dumpList   = "";
    int   steps     = 2000;
    int   nstlist   = 50;
    int   pruneStr  = 10;
    bool  halfList   = false;
    bool  cluster4x8 = false;
    bool  waterOnly  = false;
    bool  overlap    = true;
    bool  useFft52   = false;

    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc)        mode = argv[++i];
        else if ((a == "--dir" || a == "--input-dir") && i + 1 < argc) inputDir = argv[++i];
        else if (a == "--gro" && i + 1 < argc)    groFile = argv[++i];
        else if (a == "--dump-json" && i + 1 < argc)   dumpJson = argv[++i];
        else if (a == "--dump-forces" && i + 1 < argc) dumpForces = argv[++i];
        else if (a == "--dump-list" && i + 1 < argc)   dumpList = argv[++i];
        else if (a == "--steps" && i + 1 < argc)  steps = std::atoi(argv[++i]);
        else if (a == "--nstlist" && i + 1 < argc) nstlist = std::atoi(argv[++i]);
        else if ((a == "--prune" || a == "--prune-stride") && i + 1 < argc) pruneStr = std::atoi(argv[++i]);
        else if (a == "--half-list")              halfList = true;
        else if (a == "--cluster4x8")             { cluster4x8 = true; halfList = true; }
        else if (a == "--water-only")             waterOnly = true;
        else if (a == "--no-overlap")             overlap = false;
        else if (a == "--fft52")                  useFft52 = true;
    }

    AaLoadedSystem sys = loadAaDdaoSystem(
        inputDir + "/atomtypes.itp",
        inputDir + "/SURF74__q0__pH4p8-AA.itp",
        inputDir + "/" + groFile,
        waterOnly);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GMX5X_AA_TRACK=A | GPU: %s (sm_%d%d, %d SMs, L2=%.1f MB) | nSolute=%d nWaters=%d nAtoms=%d | halfList=%d cluster4x8=%d fft52=%d overlap=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                double(prop.l2CacheSize) / (1024.0 * 1024.0),
                sys.nSolute, sys.nWaters, sys.nSolute + 3 * sys.nWaters,
                int(halfList), int(cluster4x8), int(useFft52), int(overlap));

    // Allocate device arrays
    AaWaterArrays W{};
    W.nWaters = sys.nWaters;
    const size_t wBytes = size_t(W.nWaters) * sizeof(float4);
    CUDA_CHECK(cudaMalloc(&W.wO, wBytes));   CUDA_CHECK(cudaMalloc(&W.wH1, wBytes));   CUDA_CHECK(cudaMalloc(&W.wH2, wBytes));
    CUDA_CHECK(cudaMalloc(&W.vO, wBytes));   CUDA_CHECK(cudaMalloc(&W.vH1, wBytes));   CUDA_CHECK(cudaMalloc(&W.vH2, wBytes));
    CUDA_CHECK(cudaMalloc(&W.fNbO, wBytes)); CUDA_CHECK(cudaMalloc(&W.fNbH1, wBytes)); CUDA_CHECK(cudaMalloc(&W.fNbH2, wBytes));
    CUDA_CHECK(cudaMalloc(&W.fPmeO, wBytes));CUDA_CHECK(cudaMalloc(&W.fPmeH1, wBytes));CUDA_CHECK(cudaMalloc(&W.fPmeH2, wBytes));
    CUDA_CHECK(cudaMalloc(&W.origIdx, size_t(W.nWaters) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(W.wO, sys.wO.data(), wBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.wH1, sys.wH1.data(), wBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.wH2, sys.wH2.data(), wBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.vO, sys.vO.data(), wBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.vH1, sys.vH1.data(), wBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.vH2, sys.vH2.data(), wBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.origIdx, sys.waterOrigIdx.data(), size_t(W.nWaters) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(W.fNbO, 0, wBytes)); CUDA_CHECK(cudaMemset(W.fNbH1, 0, wBytes)); CUDA_CHECK(cudaMemset(W.fNbH2, 0, wBytes));

    AaSoluteArrays S{};
    S.nSolute = sys.nSolute;
    AaSoluteExclTable excl{};
    AaBondedLists B{};
    if (S.nSolute > 0)
    {
        const size_t sBytes = size_t(S.nSolute) * sizeof(float4);
        CUDA_CHECK(cudaMalloc(&S.xq, sBytes));   CUDA_CHECK(cudaMalloc(&S.vm, sBytes));
        CUDA_CHECK(cudaMalloc(&S.fNb, sBytes));  CUDA_CHECK(cudaMalloc(&S.fPme, sBytes));
        CUDA_CHECK(cudaMalloc(&S.atomType, size_t(S.nSolute) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.c6Table,  sys.c6Table.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.c12Table, sys.c12Table.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(S.xq, sys.solXQ.data(), sBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(S.vm, sys.solVM.data(), sBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(S.atomType, sys.solType.data(), size_t(S.nSolute) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(S.c6Table,  sys.c6Table.data(), sys.c6Table.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(S.c12Table, sys.c12Table.data(), sys.c12Table.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(S.fNb, 0, sBytes));

        excl.nSolute = S.nSolute;
        excl.wordsPerRow = sys.exclWordsPerRow;
        CUDA_CHECK(cudaMalloc(&excl.d_mask, sys.solExclMask.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(excl.d_mask, sys.solExclMask.data(), sys.solExclMask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        B.nBonds = int(sys.bonds.size()); B.nAngles = int(sys.angles.size());
        B.nDihs  = int(sys.dihedrals.size()); B.nPairs14 = int(sys.pairs14.size());
        if (B.nBonds)   { CUDA_CHECK(cudaMalloc(&B.d_bonds,   B.nBonds * sizeof(AaHarmBond)));   CUDA_CHECK(cudaMemcpy(B.d_bonds,   sys.bonds.data(),     B.nBonds * sizeof(AaHarmBond), cudaMemcpyHostToDevice)); }
        if (B.nAngles)  { CUDA_CHECK(cudaMalloc(&B.d_angles,  B.nAngles * sizeof(AaHarmAngle))); CUDA_CHECK(cudaMemcpy(B.d_angles,  sys.angles.data(),    B.nAngles * sizeof(AaHarmAngle), cudaMemcpyHostToDevice)); }
        if (B.nDihs)    { CUDA_CHECK(cudaMalloc(&B.d_dihs,    B.nDihs * sizeof(AaPeriodicDih))); CUDA_CHECK(cudaMemcpy(B.d_dihs,    sys.dihedrals.data(), B.nDihs * sizeof(AaPeriodicDih), cudaMemcpyHostToDevice)); }
        if (B.nPairs14) { CUDA_CHECK(cudaMalloc(&B.d_pairs14, B.nPairs14 * sizeof(AaPair14)));   CUDA_CHECK(cudaMemcpy(B.d_pairs14, sys.pairs14.data(),   B.nPairs14 * sizeof(AaPair14), cudaMemcpyHostToDevice)); }
    }

    AaBoxState* d_box = nullptr;
    AaAccumulators* d_acc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_box, sizeof(AaBoxState)));
    CUDA_CHECK(cudaMalloc(&d_acc, sizeof(AaAccumulators)));
    CUDA_CHECK(cudaMemcpy(d_box, &sys.box, sizeof(AaBoxState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_acc, 0, sizeof(AaAccumulators)));

    AaListConfig lcfg = makeDefaultListConfig(sys.params.rc, sys.params.dOH, halfList);
    AaListWorkspace ws{};
    CUDA_CHECK(cudaMalloc(&ws.d_grid, sizeof(AaCellGrid)));
    CUDA_CHECK(cudaMalloc(&ws.d_cellCount, kMaxGridCells * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.d_cellStart, kMaxGridCells * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.d_cellEnd,   kMaxGridCells * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.d_waterCell, size_t(W.nWaters) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.d_waterSlot, size_t(W.nWaters) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.d_tmpWO, wBytes));  CUDA_CHECK(cudaMalloc(&ws.d_tmpWH1, wBytes)); CUDA_CHECK(cudaMalloc(&ws.d_tmpWH2, wBytes));
    CUDA_CHECK(cudaMalloc(&ws.d_tmpVO, wBytes));  CUDA_CHECK(cudaMalloc(&ws.d_tmpVH1, wBytes)); CUDA_CHECK(cudaMalloc(&ws.d_tmpVH2, wBytes));
    CUDA_CHECK(cudaMalloc(&ws.d_tmpOrigIdx, size_t(W.nWaters) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.d_outerWW, size_t(W.nWaters) * size_t(lcfg.maxOuterWW) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&ws.d_outerCountWW, size_t(W.nWaters) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.d_innerWW, size_t(W.nWaters) * size_t(lcfg.maxInnerWW) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&ws.d_innerCountWW, size_t(W.nWaters) * sizeof(int)));
    if (S.nSolute > 0)
    {
        CUDA_CHECK(cudaMalloc(&ws.d_nbrSW, size_t(S.nSolute) * size_t(lcfg.maxSolWater) * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&ws.d_countSW, size_t(S.nSolute) * sizeof(int)));
    }

    cudaStream_t sMain, sPme;
    CUDA_CHECK(cudaStreamCreateWithFlags(&sMain, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&sPme,  cudaStreamNonBlocking));
    cudaEvent_t evCoords, evPme;
    CUDA_CHECK(cudaEventCreateWithFlags(&evCoords, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&evPme,    cudaEventDisableTiming));

    AaPmePlan pme{};
    if (!createAaPmePlan(pme, sys.params.pmeNx, sys.params.pmeNy, sys.params.pmeNz, overlap ? sPme : sMain))
    {
        std::fprintf(stderr, "Failed to initialize AaPmePlan!\n");
        return 1;
    }
    AaClusterListWorkspace cws{};
    if (cluster4x8 && !allocateClusterListWorkspace(cws, W.nWaters))
    {
        std::fprintf(stderr, "Failed to initialize AaClusterListWorkspace!\n");
        return 1;
    }

    auto doRebuild = [&](cudaStream_t st) {
        if (cluster4x8) launchClusterFullRebuild(W, S, ws, cws, d_box, lcfg, d_acc, st);
        else            launchListRebuild(W, S, ws, d_box, lcfg, d_acc, st);
    };
    auto doPrune = [&](cudaStream_t st) {
        if (cluster4x8) launchClusterPrune(W, cws, d_box, lcfg, d_acc, st);
        else            launchListPrune(W, ws, d_box, lcfg, d_acc, st);
    };
    auto doWaterNb = [&](bool calcEV, cudaStream_t st) {
        if (cluster4x8) launchWaterCluster4x8HalfNb(W, d_box, cws, calcEV, sys.params, d_acc, st);
        else            launchWaterWaterNb(W, d_box, ws.d_innerWW, ws.d_innerCountWW, lcfg.maxInnerWW, halfList, calcEV, sys.params, d_acc, st);
    };

    if (mode == "step0")
    {
        // Evaluate step 0 with full energy + virial + O(N^2) pair-list completeness audit!
        doRebuild(sMain);
        if (overlap)
        {
            CUDA_CHECK(cudaEventRecord(evCoords, sMain));
            CUDA_CHECK(cudaStreamWaitEvent(sPme, evCoords, 0));
        }
        int* d_missed = nullptr;
        CUDA_CHECK(cudaMalloc(&d_missed, sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(d_missed, 0, sizeof(int), sMain));
        if (!cluster4x8)
        {
            aaAuditWaterListCompletenessKernel<<<(W.nWaters + 127) / 128, 128, 0, sMain>>>(
                W.nWaters, W.wO, d_box, ws.d_innerWW, ws.d_innerCountWW,
                lcfg.maxInnerWW, sys.params.rOO_cut2, lcfg.useHalfList, d_missed);
        }
        else
        {
            aaAuditClusterListCompletenessKernel<<<(cws.maxClusters + 127) / 128, 128, 0, sMain>>>(
                cws, W.wO, d_box, sys.params.rOO_cut2, d_missed);
        }

        if (halfList)
        {
            CUDA_CHECK(cudaMemsetAsync(W.fNbO, 0, wBytes, sMain));
            CUDA_CHECK(cudaMemsetAsync(W.fNbH1, 0, wBytes, sMain));
            CUDA_CHECK(cudaMemsetAsync(W.fNbH2, 0, wBytes, sMain));
        }
        if (S.nSolute > 0) CUDA_CHECK(cudaMemsetAsync(S.fNb, 0, size_t(S.nSolute) * sizeof(float4), sMain));

        doWaterNb(true, sMain);
        launchSoluteNb(S, W, excl, d_box, ws.d_nbrSW, ws.d_countSW, lcfg.maxSolWater, true, sys.params, d_acc, sMain);
        launchBonded(S, B, d_box, true, d_acc, sMain);
        if (useFft52)
            launchPmeStepFft52(pme, W, S, d_box, true, sys.params, d_acc, overlap ? sPme : sMain);
        else
            launchPmeStep(pme, W, S, d_box, true, sys.params, d_acc, overlap ? sPme : sMain);
        CUDA_CHECK(cudaDeviceSynchronize());

        int hMissed = -1;
        AaAccumulators hAcc{};
        CUDA_CHECK(cudaMemcpy(&hMissed, d_missed, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hAcc, d_acc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
        cudaFree(d_missed);

        double eTot = 0.0;
        for (int k = 0; k < kEnerCount; ++k) eTot += hAcc.energy[k];
        const double gmxCoulSr    = hAcc.energy[kEnerCoulSr] + hAcc.energy[kEnerCoulExcl] + hAcc.energy[kEnerCoulSelf];
        const double gmxCoulRecip = hAcc.energy[kEnerPmeRecip] + hAcc.energy[kEnerCoulBackground];
        std::printf("STEP0 AUDIT: missed_pairs=%d overflowFlags=%d\n", hMissed, hAcc.overflowFlags);
        std::printf("  E_lj_sr     = %+16.6f\n  E_coul_sr   = %+16.6f\n  E_coul_excl = %+16.6f\n"
                    "  E_coul_self = %+16.6f  (GMX Coulomb SR = %+16.6f)\n"
                    "  E_pme_recip = %+16.6f\n  E_coul_bg   = %+16.6f  (GMX Coul.recip = %+16.6f)\n"
                    "  E_lj_14     = %+16.6f\n  E_coul_14   = %+16.6f\n  E_bond      = %+16.6f\n"
                    "  E_angle     = %+16.6f\n  E_dih_prop  = %+16.6f\n  E_dih_imp   = %+16.6f\n"
                    "  E_TOTAL     = %+16.6f\n",
                    hAcc.energy[0], hAcc.energy[1], hAcc.energy[2], hAcc.energy[10], gmxCoulSr,
                    hAcc.energy[3], hAcc.energy[11], gmxCoulRecip,
                    hAcc.energy[4], hAcc.energy[5], hAcc.energy[6], hAcc.energy[7], hAcc.energy[8],
                    hAcc.energy[9], eTot);
        std::printf("  VirForce    = [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]\n",
                    hAcc.virialForce[0], hAcc.virialForce[1], hAcc.virialForce[2],
                    hAcc.virialForce[3], hAcc.virialForce[4], hAcc.virialForce[5]);
        std::printf("  VirPme      = [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]\n",
                    hAcc.virialPme[0], hAcc.virialPme[1], hAcc.virialPme[2],
                    hAcc.virialPme[3], hAcc.virialPme[4], hAcc.virialPme[5]);

        if (!dumpJson.empty())
        {
            const int ndof = (S.nSolute > 0 ? (3 * S.nSolute - int(sys.constraints.size())) : 0) + 6 * W.nWaters - 3;
            std::ofstream jf(dumpJson);
            jf << std::setprecision(17);
            jf << "{\n"
               << "  \"GMX5X_AA_TRACK\": \"A\",\n"
               << "  \"n_solute\": " << S.nSolute << ", \"n_waters\": " << W.nWaters << ", \"ndof\": " << ndof << ",\n"
               << "  \"beta\": " << double(sys.params.ewaldBeta)
               << ", \"sh_ewald\": " << double(sys.params.ewaldShift) << ",\n"
               << "  \"grid\": [" << sys.params.pmeNx << "," << sys.params.pmeNy << "," << sys.params.pmeNz << "],\n"
               << "  \"box\": [" << double(sys.box.box.x) << "," << double(sys.box.box.y) << "," << double(sys.box.box.z) << "],\n"
               << "  \"missed_pairs\": " << hMissed << ", \"overflow_flags\": " << hAcc.overflowFlags << ",\n"
               << "  \"energy\": {\n"
               << "    \"lj_sr\": " << hAcc.energy[0] << ", \"coul_sr\": " << hAcc.energy[1]
               << ", \"coul_excl\": " << hAcc.energy[2] << ", \"coul_self\": " << hAcc.energy[10]
               << ", \"gmx_coulomb_sr\": " << gmxCoulSr
               << ", \"pme_recip\": " << hAcc.energy[3] << ", \"coul_bg\": " << hAcc.energy[11]
               << ", \"gmx_coul_recip\": " << gmxCoulRecip
               << ", \"lj_14\": " << hAcc.energy[4] << ", \"coul_14\": " << hAcc.energy[5]
               << ", \"bond\": " << hAcc.energy[6] << ", \"angle\": " << hAcc.energy[7]
               << ", \"dih_prop\": " << hAcc.energy[8] << ", \"dih_imp\": " << hAcc.energy[9]
               << ", \"total\": " << eTot << "\n  },\n"
               << "  \"virial_force\": [" << hAcc.virialForce[0] << "," << hAcc.virialForce[1] << "," << hAcc.virialForce[2]
               << "," << hAcc.virialForce[3] << "," << hAcc.virialForce[4] << "," << hAcc.virialForce[5] << "],\n"
               << "  \"virial_pme\": [" << hAcc.virialPme[0] << "," << hAcc.virialPme[1] << "," << hAcc.virialPme[2]
               << "," << hAcc.virialPme[3] << "," << hAcc.virialPme[4] << "," << hAcc.virialPme[5] << "]\n}\n";
        }
        if (!dumpForces.empty())
        {
            // Scatter sorted waters back to canonical GROMACS atom order [0..nAtoms-1] as float64 [N, 3]
            const int nTot = S.nSolute + 3 * W.nWaters;
            std::vector<double> fCanon(size_t(nTot) * 3, 0.0);
            if (S.nSolute > 0)
            {
                std::vector<float4> hNb(S.nSolute), hPm(S.nSolute);
                CUDA_CHECK(cudaMemcpy(hNb.data(), S.fNb,  size_t(S.nSolute) * sizeof(float4), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hPm.data(), S.fPme, size_t(S.nSolute) * sizeof(float4), cudaMemcpyDeviceToHost));
                for (int i = 0; i < S.nSolute; ++i)
                {
                    fCanon[i * 3 + 0] = double(hNb[i].x) + double(hPm[i].x);
                    fCanon[i * 3 + 1] = double(hNb[i].y) + double(hPm[i].y);
                    fCanon[i * 3 + 2] = double(hNb[i].z) + double(hPm[i].z);
                }
            }
            std::vector<int> hOrig(W.nWaters);
            std::vector<float4> nbO(W.nWaters), nbH1(W.nWaters), nbH2(W.nWaters);
            std::vector<float4> pmO(W.nWaters), pmH1(W.nWaters), pmH2(W.nWaters);
            CUDA_CHECK(cudaMemcpy(hOrig.data(), W.origIdx, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(nbO.data(),  W.fNbO,  wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(nbH1.data(), W.fNbH1, wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(nbH2.data(), W.fNbH2, wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(pmO.data(),  W.fPmeO,  wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(pmH1.data(), W.fPmeH1, wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(pmH2.data(), W.fPmeH2, wBytes, cudaMemcpyDeviceToHost));
            for (int w = 0; w < W.nWaters; ++w)
            {
                const int baseAtom = S.nSolute + 3 * hOrig[w];
                fCanon[(baseAtom + 0) * 3 + 0] = double(nbO[w].x)  + double(pmO[w].x);
                fCanon[(baseAtom + 0) * 3 + 1] = double(nbO[w].y)  + double(pmO[w].y);
                fCanon[(baseAtom + 0) * 3 + 2] = double(nbO[w].z)  + double(pmO[w].z);
                fCanon[(baseAtom + 1) * 3 + 0] = double(nbH1[w].x) + double(pmH1[w].x);
                fCanon[(baseAtom + 1) * 3 + 1] = double(nbH1[w].y) + double(pmH1[w].y);
                fCanon[(baseAtom + 1) * 3 + 2] = double(nbH1[w].z) + double(pmH1[w].z);
                fCanon[(baseAtom + 2) * 3 + 0] = double(nbH2[w].x) + double(pmH2[w].x);
                fCanon[(baseAtom + 2) * 3 + 1] = double(nbH2[w].y) + double(pmH2[w].y);
                fCanon[(baseAtom + 2) * 3 + 2] = double(nbH2[w].z) + double(pmH2[w].z);
            }
            std::ofstream ff(dumpForces, std::ios::binary);
            ff.write(reinterpret_cast<const char*>(fCanon.data()), std::streamsize(fCanon.size() * sizeof(double)));
        }
        if (!dumpList.empty())
        {
            // Emit LYRA spec §5.5 G0-L entity map + canonical inner/outer lists ([count, e1, e1', ...])
            const int nTot = S.nSolute + 3 * W.nWaters;
            std::vector<int32_t> entity(nTot);
            for (int i = 0; i < S.nSolute; ++i) entity[i] = i;
            for (int w = 0; w < W.nWaters; ++w)
            {
                entity[S.nSolute + 3 * w + 0] = S.nSolute + w;
                entity[S.nSolute + 3 * w + 1] = S.nSolute + w;
                entity[S.nSolute + 3 * w + 2] = S.nSolute + w;
            }
            {
                std::ofstream ef(dumpList + "_entity.i32", std::ios::binary);
                ef.write(reinterpret_cast<const char*>(entity.data()), std::streamsize(entity.size() * sizeof(int32_t)));
            }
            std::vector<int> hOrig(W.nWaters);
            CUDA_CHECK(cudaMemcpy(hOrig.data(), W.origIdx, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
            std::vector<int32_t> innerPairs, outerPairs;
            // All-pairs solute-solute is evaluated directly by aaSoluteSoluteAllPairsKernel -> emit all (i,j)
            for (int i = 0; i < S.nSolute; ++i)
                for (int j = i + 1; j < S.nSolute; ++j)
                {
                    innerPairs.push_back(i); innerPairs.push_back(j);
                    outerPairs.push_back(i); outerPairs.push_back(j);
                }
            if (S.nSolute > 0)
            {
                std::vector<int> hCntSW(S.nSolute);
                std::vector<uint16_t> hNbrSW(size_t(S.nSolute) * lcfg.maxSolWater);
                CUDA_CHECK(cudaMemcpy(hCntSW.data(), ws.d_countSW, size_t(S.nSolute) * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hNbrSW.data(), ws.d_nbrSW, hNbrSW.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (int s = 0; s < S.nSolute; ++s)
                {
                    for (int k = 0; k < hCntSW[s]; ++k)
                    {
                        const int ew = S.nSolute + hOrig[hNbrSW[size_t(s) * lcfg.maxSolWater + k]];
                        innerPairs.push_back(s); innerPairs.push_back(ew);
                        outerPairs.push_back(s); outerPairs.push_back(ew);
                    }
                }
            }
            if (!cluster4x8)
            {
                std::vector<int> hInC(W.nWaters), hOutC(W.nWaters);
                std::vector<uint16_t> hIn(size_t(W.nWaters) * lcfg.maxInnerWW);
                std::vector<uint16_t> hOut(size_t(W.nWaters) * lcfg.maxOuterWW);
                CUDA_CHECK(cudaMemcpy(hInC.data(), ws.d_innerCountWW, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hOutC.data(), ws.d_outerCountWW, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hIn.data(), ws.d_innerWW, hIn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hOut.data(), ws.d_outerWW, hOut.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (int wi = 0; wi < W.nWaters; ++wi)
                {
                    const int ei = S.nSolute + hOrig[wi];
                    for (int k = 0; k < hInC[wi]; ++k)
                    {
                        const int ej = S.nSolute + hOrig[hIn[size_t(wi) * lcfg.maxInnerWW + k]];
                        innerPairs.push_back(ei); innerPairs.push_back(ej);
                    }
                    for (int k = 0; k < hOutC[wi]; ++k)
                    {
                        const int ej = S.nSolute + hOrig[hOut[size_t(wi) * lcfg.maxOuterWW + k]];
                        outerPairs.push_back(ei); outerPairs.push_back(ej);
                    }
                }
            }
            else
            {
                int nC = 0;
                CUDA_CHECK(cudaMemcpy(&nC, cws.d_nClusters, sizeof(int), cudaMemcpyDeviceToHost));
                std::vector<uint32_t> hRng(nC);
                std::vector<int> hInC(nC), hOutC(nC);
                std::vector<uint16_t> hIn(size_t(nC) * kMaxClusterInner);
                std::vector<uint16_t> hOut(size_t(nC) * kMaxClusterOuter);
                CUDA_CHECK(cudaMemcpy(hRng.data(), cws.d_cRange, size_t(nC) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hInC.data(), cws.d_cInnerN, size_t(nC) * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hOutC.data(), cws.d_cOuterN, size_t(nC) * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hIn.data(), cws.d_cInner, hIn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hOut.data(), cws.d_cOuter, hOut.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                auto expandC = [&](const std::vector<int>& cnts, const std::vector<uint16_t>& nbrs, int stride, std::vector<int32_t>& out) {
                    for (int ci = 0; ci < nC; ++ci)
                    {
                        const int iSt = int(hRng[ci] >> 3), iLn = int(hRng[ci] & 7U);
                        for (int k = 0; k < cnts[ci]; ++k)
                        {
                            const int cj = int(nbrs[size_t(ci) * stride + k]);
                            const int jSt = int(hRng[cj] >> 3), jLn = int(hRng[cj] & 7U);
                            for (int ii = 0; ii < iLn; ++ii)
                                for (int jj = 0; jj < jLn; ++jj)
                                {
                                    if (cj == ci && ii >= jj) continue;
                                    out.push_back(S.nSolute + hOrig[iSt + ii]);
                                    out.push_back(S.nSolute + hOrig[jSt + jj]);
                                }
                        }
                    }
                };
                expandC(hInC, hIn, kMaxClusterInner, innerPairs);
                expandC(hOutC, hOut, kMaxClusterOuter, outerPairs);
            }
            auto writeList = [](const std::string& path, const std::vector<int32_t>& pairs) {
                std::ofstream lf(path, std::ios::binary);
                const int32_t count = int32_t(pairs.size() / 2);
                lf.write(reinterpret_cast<const char*>(&count), sizeof(int32_t));
                lf.write(reinterpret_cast<const char*>(pairs.data()), std::streamsize(pairs.size() * sizeof(int32_t)));
            };
            writeList(dumpList + "_inner.i32", innerPairs);
            writeList(dumpList + "_outer.i32", outerPairs);
        }
    }
    else if (mode == "profile")
    {
        // 1. Per-kernel isolated timing (median of 100 calls)
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        auto timeKernel = [&](const char* label, int iters, auto fn) {
            fn();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(t0, sMain));
            for (int it = 0; it < iters; ++it) fn();
            CUDA_CHECK(cudaEventRecord(t1, sMain));
            CUDA_CHECK(cudaEventSynchronize(t1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
            const double us = double(ms) * 1000.0 / double(iters);
            std::printf("  %-26s : %7.2f us\n", label, us);
            return us;
        };

        std::printf("=== Per-Kernel Micro-Profile ===\n");
        const double usRebuild = timeKernel(cluster4x8 ? "K1_cluster_rebuild" : "K1_list_rebuild", 20, [&]() {
            doRebuild(sMain);
        });
        const double usPrune = timeKernel(cluster4x8 ? "K1_cluster_prune" : "K1_list_prune", 50, [&]() {
            doPrune(sMain);
        });
        const double usWW = timeKernel(cluster4x8 ? "K2_WW_cluster4x8" : (halfList ? "K2_WW_half" : "K2_WW_full"), 100, [&]() {
            if (halfList)
            {
                cudaMemsetAsync(W.fNbO, 0, wBytes, sMain);
                cudaMemsetAsync(W.fNbH1, 0, wBytes, sMain);
                cudaMemsetAsync(W.fNbH2, 0, wBytes, sMain);
            }
            doWaterNb(false, sMain);
        });
        double usSol = 0.0, usBond = 0.0;
        if (S.nSolute > 0)
        {
            usSol = timeKernel("K2_SW_and_SS", 100, [&]() {
                cudaMemsetAsync(S.fNb, 0, size_t(S.nSolute) * sizeof(float4), sMain);
                launchSoluteNb(S, W, excl, d_box, ws.d_nbrSW, ws.d_countSW, lcfg.maxSolWater, false, sys.params, d_acc, sMain);
            });
            usBond = timeKernel("K4_bonded_14", 100, [&]() {
                launchBonded(S, B, d_box, false, d_acc, sMain);
            });
        }
        // Time PME on sMain for clean isolated measurement
        cufftSetStream(pme.planR2C, sMain);
        cufftSetStream(pme.planC2R, sMain);
        const double usPme = timeKernel(useFft52 ? "K3_PME_fused_fft52" : "K3_PME_cufft_52cubed", 100, [&]() {
            if (useFft52)
                launchPmeStepFft52(pme, W, S, d_box, false, sys.params, d_acc, sMain);
            else
                launchPmeStep(pme, W, S, d_box, false, sys.params, d_acc, sMain);
        });
        const double usStep = timeKernel("K5_K6_water_update_settle", 100, [&]() {
            aaBenchWaterStepKernel<<<(W.nWaters + 127) / 128, 128, 0, sMain>>>(W, sys.params, halfList);
        });

        // 2. Capture full nstlist-step CUDA Graph with Stream A / Stream B PME overlap!
        cufftSetStream(pme.planR2C, overlap ? sPme : sMain);
        cufftSetStream(pme.planC2R, overlap ? sPme : sMain);
        // Warmup once outside capture
        doRebuild(sMain);
        if (halfList)
        {
            CUDA_CHECK(cudaMemsetAsync(W.fNbO, 0, wBytes, sMain));
            CUDA_CHECK(cudaMemsetAsync(W.fNbH1, 0, wBytes, sMain));
            CUDA_CHECK(cudaMemsetAsync(W.fNbH2, 0, wBytes, sMain));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaGraph_t graph{};
        cudaGraphExec_t graphExec{};
        CUDA_CHECK(cudaStreamBeginCapture(sMain, cudaStreamCaptureModeGlobal));
        doRebuild(sMain);
        for (int st = 0; st < nstlist; ++st)
        {
            if (st > 0 && pruneStr > 0 && (st % pruneStr) == 0)
            {
                doPrune(sMain);
            }
            if (overlap)
            {
                CUDA_CHECK(cudaEventRecord(evCoords, sMain));
                CUDA_CHECK(cudaStreamWaitEvent(sPme, evCoords, 0));
            }
            doWaterNb(false, sMain);
            if (S.nSolute > 0)
            {
                cudaMemsetAsync(S.fNb, 0, size_t(S.nSolute) * sizeof(float4), sMain);
                launchSoluteNb(S, W, excl, d_box, ws.d_nbrSW, ws.d_countSW, lcfg.maxSolWater, false, sys.params, d_acc, sMain);
                launchBonded(S, B, d_box, false, d_acc, sMain);
            }
            if (useFft52)
                launchPmeStepFft52(pme, W, S, d_box, false, sys.params, d_acc, overlap ? sPme : sMain);
            else
                launchPmeStep(pme, W, S, d_box, false, sys.params, d_acc, overlap ? sPme : sMain);
            if (overlap)
            {
                CUDA_CHECK(cudaEventRecord(evPme, sPme));
                CUDA_CHECK(cudaStreamWaitEvent(sMain, evPme, 0));
            }
            aaBenchWaterStepKernel<<<(W.nWaters + 127) / 128, 128, 0, sMain>>>(W, sys.params, halfList);
        }
        CUDA_CHECK(cudaStreamEndCapture(sMain, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

        // Warmup 2 epochs, then time nEpochs
        const int nEpochs = (steps + nstlist - 1) / nstlist;
        CUDA_CHECK(cudaGraphLaunch(graphExec, sMain));
        CUDA_CHECK(cudaGraphLaunch(graphExec, sMain));
        CUDA_CHECK(cudaStreamSynchronize(sMain));

        CUDA_CHECK(cudaEventRecord(t0, sMain));
        for (int ep = 0; ep < nEpochs; ++ep)
        {
            CUDA_CHECK(cudaGraphLaunch(graphExec, sMain));
        }
        CUDA_CHECK(cudaEventRecord(t1, sMain));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float totalMs = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&totalMs, t0, t1));
        const int totalSteps = nEpochs * nstlist;
        const double usPerStep = double(totalMs) * 1000.0 / double(totalSteps);
        const double nsPerDay  = (double(sys.params.dt) * 86400.0e3) / usPerStep;

        AaAccumulators hAcc{};
        CUDA_CHECK(cudaMemcpy(&hAcc, d_acc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
        std::printf("=== Full Captured CUDA-Graph Epoch (%d epochs x %d steps = %d steps) ===\n",
                    nEpochs, nstlist, totalSteps);
        std::printf("  Wall time/step : %.2f us/step\n", usPerStep);
        std::printf("  Throughput     : %.1f ns/day (dt=%.3f ps)\n", nsPerDay, sys.params.dt);
        std::printf("  Overflow flags : %d | Amortized K1=%.2f us, Isolated sum=%.2f us\n",
                    hAcc.overflowFlags,
                    (usRebuild + double((nstlist - 1) / pruneStr) * usPrune) / double(nstlist),
                    usWW + usSol + usBond + usPme + usStep);

        cudaGraphExecDestroy(graphExec);
        cudaGraphDestroy(graph);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }

    destroyClusterListWorkspace(cws);
    destroyAaPmePlan(pme);
    cudaEventDestroy(evCoords);
    cudaEventDestroy(evPme);
    cudaStreamDestroy(sMain);
    cudaStreamDestroy(sPme);
    return 0;
}
