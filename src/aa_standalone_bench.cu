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
#include "aa_water_quad_nb.cuh"
#include "aa_water_tile16_nb.cuh"
#include "aa_water_cellslot_nb.cuh"
#include "aa_solute_nb.cuh"
#include "aa_pme.cuh"
#include "aa_pme_fft52.cuh"
#include "aa_bonded.cuh"
#include "aa_list_audit.cuh"
#include "aa_gro_top_loader.hpp"
#include "aa_trr_io.hpp"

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
    const uint32_t* __restrict__   d_innerWW,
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
    const uint32_t* const nbrRow = d_innerWW + size_t(i) * size_t(maxInnerWW);

    for (int j = 0; j < nWaters; ++j)
    {
        if (j == i) continue;
        if (useHalfList && !aaHalfOwnsWaterPair(i, j)) continue;
        const float4 oj = __ldg(&wO[j]);
        const float3 dr = aaMinImage(pi, make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
        const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
        if (r2 < rCheck2)
        {
            bool found = false;
            for (int k = 0; k < cnt; ++k)
            {
                if (int(nbrRow[k]) == j) { found = true; break; }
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
    std::string trrIn      = "";
    std::string dumpJson   = "";
    std::string dumpForces = "";
    std::string dumpList   = "";
    int   steps     = 2000;
    int   nstlist   = 50;
    int   pruneStr  = 10;
    bool  halfList   = false;
    bool  cluster4x8 = false;
    bool  quad4x8    = false;
    bool  tile16     = false;
    bool  tileK1     = false;
    bool  twoZone    = false;
    bool  coreShell  = false;
    bool  threeZone  = false;
    bool  fastK1     = false;
    bool  cellSlot   = false;
    bool  pmeFast    = false;
    bool  solFast    = false;
    bool  waterOnly  = false;
    bool  overlap    = true;
    bool  overlapSol = true;
    bool  useFft52   = false;
    int   ewaldMode  = 2; // 0=direct, 1=lut1536, 2=poly13, 3=lut1536f2, 4=cubic64
    float bufOuterArg = -1.0f, bufInnerArg = -1.0f, bufSwArg = -1.0f;

    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc)        mode = argv[++i];
        else if ((a == "--dir" || a == "--input-dir") && i + 1 < argc) inputDir = argv[++i];
        else if (a == "--gro" && i + 1 < argc)    groFile = argv[++i];
        else if (a == "--trr" && i + 1 < argc)    trrIn = argv[++i];
        else if (a == "--dump-json" && i + 1 < argc)   dumpJson = argv[++i];
        else if (a == "--dump-forces" && i + 1 < argc) dumpForces = argv[++i];
        else if (a == "--dump-list" && i + 1 < argc)   dumpList = argv[++i];
        else if (a == "--steps" && i + 1 < argc)  steps = std::atoi(argv[++i]);
        else if (a == "--nstlist" && i + 1 < argc) nstlist = std::atoi(argv[++i]);
        else if ((a == "--prune" || a == "--prune-stride") && i + 1 < argc) pruneStr = std::atoi(argv[++i]);
        else if (a == "--half-list")              halfList = true;
        else if (a == "--cluster4x8")             { cluster4x8 = true; halfList = true; }
        else if (a == "--quad4x8")                { quad4x8 = true; halfList = true; }
        else if (a == "--tile16")                 { tile16 = true; halfList = true; }
        else if (a == "--tile-k1")                tileK1 = true;
        else if (a == "--two-zone")               twoZone = true;
        else if (a == "--core-shell")             coreShell = true;
        else if (a == "--3zone")                  threeZone = true;
        else if (a == "--fast-k1")                fastK1 = true;
        else if (a == "--cellslot")               { cellSlot = true; halfList = true; }
        else if (a == "--pme-fast")               pmeFast = true;
        else if (a == "--solute-fast")            solFast = true;
        else if (a == "--water-only")             waterOnly = true;
        else if (a == "--no-overlap")             overlap = false;
        else if (a == "--overlap-solute" && i + 1 < argc) overlapSol = (std::atoi(argv[++i]) != 0);
        else if (a == "--fft52")                  useFft52 = true;
        else if (a == "--no-lut")                 ewaldMode = 0;
        else if (a == "--lut")                    ewaldMode = 1;
        else if (a == "--poly13")                 ewaldMode = 2;
        else if (a == "--lut1536f2")              ewaldMode = 3;
        else if (a == "--cubic64")                ewaldMode = 4;
        else if (a == "--buf-outer" && i + 1 < argc) bufOuterArg = float(std::atof(argv[++i]));
        else if (a == "--buf-inner" && i + 1 < argc) bufInnerArg = float(std::atof(argv[++i]));
        else if (a == "--buf-sw" && i + 1 < argc)    bufSwArg = float(std::atof(argv[++i]));
    }

    AaLoadedSystem sys = loadAaDdaoSystem(
        inputDir + "/atomtypes.itp",
        inputDir + "/SURF74__q0__pH4p8-AA.itp",
        inputDir + "/" + groFile,
        waterOnly);
    if (!trrIn.empty())
    {
        std::vector<float> tx, tv;
        float tbox[3] = {0.0f, 0.0f, 0.0f};
        readTrrFrame0(trrIn, tx, tv, tbox);
        const int nTot = sys.nSolute + 3 * sys.nWaters;
        if (int(tx.size()) == nTot * 3 && int(tv.size()) == nTot * 3)
        {
            sys.box = makeAaBoxState(tbox[0], tbox[1], tbox[2]);
            for (int i = 0; i < sys.nSolute; ++i)
            {
                sys.solXQ[i].x = tx[i*3+0]; sys.solXQ[i].y = tx[i*3+1]; sys.solXQ[i].z = tx[i*3+2];
                sys.solVM[i].x = tv[i*3+0]; sys.solVM[i].y = tv[i*3+1]; sys.solVM[i].z = tv[i*3+2];
            }
            for (int w = 0; w < sys.nWaters; ++w)
            {
                const int b = sys.nSolute + 3 * w;
                sys.wO[w]  = make_float4(tx[(b+0)*3+0], tx[(b+0)*3+1], tx[(b+0)*3+2], 0.0f);
                sys.wH1[w] = make_float4(tx[(b+1)*3+0], tx[(b+1)*3+1], tx[(b+1)*3+2], 0.0f);
                sys.wH2[w] = make_float4(tx[(b+2)*3+0], tx[(b+2)*3+1], tx[(b+2)*3+2], 0.0f);
                sys.vO[w]  = make_float4(tv[(b+0)*3+0], tv[(b+0)*3+1], tv[(b+0)*3+2], 0.0f);
                sys.vH1[w] = make_float4(tv[(b+1)*3+0], tv[(b+1)*3+1], tv[(b+1)*3+2], 0.0f);
                sys.vH2[w] = make_float4(tv[(b+2)*3+0], tv[(b+2)*3+1], tv[(b+2)*3+2], 0.0f);
            }
        }
        else if (waterOnly && int(tx.size()) > nTot * 3)
        {
            // Support loading DDAO equilibrated TRR water tail into water-only profile cleanly
            const int nOff = int(tx.size()) / 3 - nTot;
            sys.box = makeAaBoxState(tbox[0], tbox[1], tbox[2]);
            for (int w = 0; w < sys.nWaters; ++w)
            {
                const int b = nOff + 3 * w;
                sys.wO[w]  = make_float4(tx[(b+0)*3+0], tx[(b+0)*3+1], tx[(b+0)*3+2], 0.0f);
                sys.wH1[w] = make_float4(tx[(b+1)*3+0], tx[(b+1)*3+1], tx[(b+1)*3+2], 0.0f);
                sys.wH2[w] = make_float4(tx[(b+2)*3+0], tx[(b+2)*3+1], tx[(b+2)*3+2], 0.0f);
                sys.vO[w]  = make_float4(tv[(b+0)*3+0], tv[(b+0)*3+1], tv[(b+0)*3+2], 0.0f);
                sys.vH1[w] = make_float4(tv[(b+1)*3+0], tv[(b+1)*3+1], tv[(b+1)*3+2], 0.0f);
                sys.vH2[w] = make_float4(tv[(b+2)*3+0], tv[(b+2)*3+1], tv[(b+2)*3+2], 0.0f);
            }
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (aaNeedsOneChain(0)) overlap = false;  // driver 580: no concurrent branches in a graph
    std::printf("GMX5X_AA_TRACK=A | GPU: %s (sm_%d%d, %d SMs, L2=%.1f MB) | nSolute=%d nWaters=%d nAtoms=%d | halfList=%d cluster4x8=%d quad4x8=%d tile16=%d tileK1=%d twoZone=%d coreShell=%d threeZone=%d fastK1=%d cellSlot=%d pmeFast=%d solFast=%d fft52=%d overlap=%d ovSol=%d ewaldMode=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                double(prop.l2CacheSize) / (1024.0 * 1024.0),
                sys.nSolute, sys.nWaters, sys.nSolute + 3 * sys.nWaters,
                int(halfList), int(cluster4x8), int(quad4x8), int(tile16), int(tileK1), int(twoZone), int(coreShell), int(threeZone), int(fastK1), int(cellSlot), int(pmeFast), int(solFast), int(useFft52), int(overlap), int(overlapSol), ewaldMode);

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

    AaListConfig lcfg = makeDefaultListConfig(sys.params.rc, sys.params.dOH, halfList && !cluster4x8 && !quad4x8 && !tile16);
    if (bufOuterArg > 0.0f) { lcfg.bufOuterOO = bufOuterArg; lcfg.rOuterOO = sys.params.rc + 2.0f * sys.params.dOH + bufOuterArg; }
    if (bufInnerArg > 0.0f) { lcfg.bufInnerOO = bufInnerArg; lcfg.rInnerOO = sys.params.rc + 2.0f * sys.params.dOH + bufInnerArg; }
    if (bufSwArg    > 0.0f) { lcfg.bufOuterSW = bufSwArg;    lcfg.rOuterSW = sys.params.rc + sys.params.dOH + bufSwArg; }
    AaListWorkspace ws{};
    if (!allocateListWorkspace(ws, W.nWaters, S.nSolute, lcfg, true))
    {
        std::fprintf(stderr, "Failed to allocate AaListWorkspace!\n");
        return 1;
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
    AaQuadListWorkspace qws{};
    if (quad4x8 && !allocateQuadListWorkspace(qws, W.nWaters))
    {
        std::fprintf(stderr, "Failed to initialize AaQuadListWorkspace!\n");
        return 1;
    }
    AaTile16ListWorkspace tws{};
    if ((tile16 || tileK1 || fastK1) && !allocateTile16ListWorkspace(tws, W.nWaters))
    {
        std::fprintf(stderr, "Failed to initialize AaTile16ListWorkspace!\n");
        return 1;
    }
    AaCellSlotListWorkspace csw{};
    if (cellSlot && !allocateCellSlotWorkspace(csw, W.nWaters))
    {
        std::fprintf(stderr, "Failed to initialize AaCellSlotListWorkspace!\n");
        return 1;
    }
    if (cellSlot)
    {
        csw.cellCap = (ewaldMode == 2) ? kCsCellCapPoly : ((ewaldMode == 4) ? kCsCellCapC64 : kCsCellCapLut);
    }
    unsigned long long* d_swFix = nullptr;
    if (solFast && S.nSolute > 0 && W.nWaters > 0)
    {
        const size_t fixBytes = size_t(W.nWaters) * 9 * sizeof(unsigned long long);
        CUDA_CHECK(cudaMalloc(&d_swFix, fixBytes));
        CUDA_CHECK(cudaMemset(d_swFix, 0, fixBytes));
    }

    AaEwaldPoly13 ewaldPoly = aaBuildEwaldPoly13Host(double(sys.params.ewaldBeta), double(sys.params.rc));
    float* d_ewaldG = nullptr;
    float2* d_ewaldG2 = nullptr;
    float4* d_ewaldC64 = nullptr;
    {
        float h_g[kEwaldLutSize];
        aaBuildEwaldGLutHost(h_g, double(sys.params.ewaldBeta), double(sys.params.rc));
        CUDA_CHECK(cudaMalloc(&d_ewaldG, size_t(kEwaldLutSize) * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_ewaldG, h_g, size_t(kEwaldLutSize) * sizeof(float), cudaMemcpyHostToDevice));
        float2 h_g2[kEwaldLutSize];
        aaBuildEwaldG2LutHost(h_g2, double(sys.params.ewaldBeta), double(sys.params.rc));
        CUDA_CHECK(cudaMalloc(&d_ewaldG2, size_t(kEwaldLutSize) * sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(d_ewaldG2, h_g2, size_t(kEwaldLutSize) * sizeof(float2), cudaMemcpyHostToDevice));
        float4 h_c64[kEwaldCubicN];
        aaBuildEwaldCubic64Host(h_c64, double(sys.params.ewaldBeta), double(sys.params.rc));
        CUDA_CHECK(cudaMalloc(&d_ewaldC64, size_t(kEwaldCubicN) * sizeof(float4)));
        CUDA_CHECK(cudaMemcpy(d_ewaldC64, h_c64, size_t(kEwaldCubicN) * sizeof(float4), cudaMemcpyHostToDevice));
    }
    const float* lutPtr = (ewaldMode == 1) ? d_ewaldG : nullptr;
    const AaEwaldPoly13* polyPtr = (ewaldMode == 2) ? &ewaldPoly : nullptr;
    const float2* lutF2Ptr = (ewaldMode == 3) ? d_ewaldG2 : nullptr;
    const float4* c64Ptr = (ewaldMode == 4) ? d_ewaldC64 : nullptr;

    const int zMode = threeZone ? 2 : (coreShell ? 1 : 0);
    auto doRebuild = [&](cudaStream_t st) {
        if (cellSlot)        launchCellSlotFullRebuild(W, S, ws, csw, d_box, lcfg, d_acc, st);
        else if (tile16)     launchTile16FullRebuild(W, S, ws, tws, d_box, lcfg, d_acc, st);
        else if (fastK1)     launchHybridFullRebuild(W, S, ws, tws, d_box, lcfg, d_acc, st, zMode);
        else if (tileK1)     launchTile16FullListRebuild(W, S, ws, tws, d_box, lcfg, d_acc, st);
        else if (quad4x8)    launchQuadFullRebuild(W, S, ws, qws, d_box, lcfg, d_acc, st);
        else if (cluster4x8) launchClusterFullRebuild(W, S, ws, cws, d_box, lcfg, d_acc, st);
        else
        {
            launchListRebuild(W, S, ws, d_box, lcfg, d_acc, st);
            if (!halfList && (threeZone || coreShell)) launchListPrune32(W, ws, d_box, lcfg, d_acc, st, -1, zMode);
        }
    };
    auto doPrune = [&](cudaStream_t st) {
        if (cellSlot)        launchCellSlotPrune(W, csw, d_box, lcfg, d_acc, st);
        else if (tile16)     launchTile16Prune(W, tws, d_box, lcfg, d_acc, st);
        else if (fastK1)     launchHybridFullPrune(W, ws, d_box, lcfg, d_acc, st, zMode);
        else if (tileK1)     launchTile16FullListPrune(W, ws, tws, d_box, lcfg, d_acc, st);
        else if (quad4x8)    launchQuadPrune(W, qws, d_box, lcfg, d_acc, st);
        else if (cluster4x8) launchClusterPrune(W, cws, d_box, lcfg, d_acc, st);
        else if (!halfList && (threeZone || coreShell)) launchListPrune32(W, ws, d_box, lcfg, d_acc, st, -1, zMode);
        else                 launchListPrune(W, ws, d_box, lcfg, d_acc, st);
    };
    auto doWaterNb = [&](bool calcEV, cudaStream_t st, bool zeroBuf = true) {
        if (cellSlot)        launchWaterCellSlotHalfNb(W, d_box, csw, calcEV, sys.params, d_acc, st, (ewaldMode == 1 || ewaldMode == 3) ? d_ewaldG : nullptr, polyPtr, c64Ptr);
        else if (tile16)     launchWaterTile16HalfNb(W, d_box, tws, calcEV, sys.params, d_acc, st, zeroBuf, lutPtr, (ewaldMode == 0 || ewaldMode == 1) ? nullptr : &ewaldPoly);
        else if (quad4x8)    launchWaterQuad4x8HalfNb(W, d_box, qws, calcEV, sys.params, d_acc, st, zeroBuf, lutPtr, polyPtr, lutF2Ptr, c64Ptr);
        else if (cluster4x8) launchWaterCluster4x8HalfNb(W, d_box, cws, calcEV, sys.params, d_acc, st, zeroBuf, (ewaldMode != 0) ? d_ewaldG : nullptr);
        else if (!halfList && threeZone) launchWaterWater3ZoneFullNb(W, d_box, ws.d_innerWW, ws.d_coreCountWW, ws.d_midCountWW, ws.d_innerCountWW, lcfg.maxInnerWW, calcEV, sys.params, d_acc, st, (ewaldMode == 1 || ewaldMode == 3) ? d_ewaldG : nullptr, polyPtr, c64Ptr);
        else if (!halfList && coreShell) launchWaterWaterCoreShellFullNb(W, d_box, ws.d_innerWW, ws.d_coreCountWW, ws.d_innerCountWW, lcfg.maxInnerWW, calcEV, sys.params, d_acc, st, (ewaldMode == 1 || ewaldMode == 3) ? d_ewaldG : nullptr, polyPtr, c64Ptr);
        else                 launchWaterWaterNb(W, d_box, ws.d_innerWW, ws.d_innerCountWW, lcfg.maxInnerWW, halfList, calcEV, sys.params, d_acc, st, lutPtr, polyPtr, lutF2Ptr, c64Ptr, twoZone ? ws.d_coreCountWW : nullptr);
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
        if (!cluster4x8 && !quad4x8 && !tile16)
        {
            aaAuditWaterListCompletenessKernel<<<(W.nWaters + 127) / 128, 128, 0, sMain>>>(
                W.nWaters, W.wO, d_box, ws.d_innerWW, ws.d_innerCountWW,
                lcfg.maxInnerWW, sys.params.rOO_cut2, lcfg.useHalfList, d_missed);
        }
        else if (cluster4x8)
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
               << "  \"rlist_outer\": " << double(sys.params.rc + lcfg.bufOuterOO)
               << ", \"rlist_inner\": " << double(sys.params.rc + lcfg.bufInnerOO) << ",\n"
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
                std::vector<uint32_t> hNbrSW(size_t(S.nSolute) * lcfg.maxSolWater);
                CUDA_CHECK(cudaMemcpy(hCntSW.data(), ws.d_countSW, size_t(S.nSolute) * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hNbrSW.data(), ws.d_nbrSW, hNbrSW.size() * sizeof(hNbrSW[0]), cudaMemcpyDeviceToHost));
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
                std::vector<uint32_t> hIn(size_t(W.nWaters) * lcfg.maxInnerWW);
                std::vector<uint32_t> hOut(size_t(W.nWaters) * lcfg.maxOuterWW);
                CUDA_CHECK(cudaMemcpy(hInC.data(), ws.d_innerCountWW, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hOutC.data(), ws.d_outerCountWW, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hIn.data(), ws.d_innerWW, hIn.size() * sizeof(hIn[0]), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hOut.data(), ws.d_outerWW, hOut.size() * sizeof(hOut[0]), cudaMemcpyDeviceToHost));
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
        const double usRebuild = timeKernel(cellSlot ? "K1_cellslot_rebuild" : (tile16 ? "K1_tile16_rebuild" : (fastK1 ? "K1_hybrid_rebuild" : (tileK1 ? "K1_tilek1_rebuild" : (quad4x8 ? "K1_quad_rebuild" : (cluster4x8 ? "K1_cluster_rebuild" : "K1_list_rebuild"))))), 20, [&]() {
            doRebuild(sMain);
        });
        const double usPrune = timeKernel(cellSlot ? "K1_cellslot_prune" : (tile16 ? "K1_tile16_prune" : (fastK1 ? "K1_prune32" : (tileK1 ? "K1_tilek1_prune" : (quad4x8 ? "K1_quad_prune" : (cluster4x8 ? "K1_cluster_prune" : "K1_list_prune"))))), 50, [&]() {
            doPrune(sMain);
        });
        const double usWW = timeKernel(cellSlot ? "K2_WW_cellslot" : (tile16 ? "K2_WW_tile16" : (quad4x8 ? "K2_WW_quad4x8" : (cluster4x8 ? "K2_WW_cluster4x8" : (halfList ? "K2_WW_half" : (threeZone ? "K2_WW_3zone" : (coreShell ? "K2_WW_core_plus_shell" : (twoZone ? "K2_WW_full_2zone" : "K2_WW_full"))))))), 100, [&]() {
            if (halfList && !cluster4x8 && !quad4x8 && !tile16 && !cellSlot)
            {
                cudaMemsetAsync(W.fNbO, 0, wBytes, sMain);
                cudaMemsetAsync(W.fNbH1, 0, wBytes, sMain);
                cudaMemsetAsync(W.fNbH2, 0, wBytes, sMain);
            }
            doWaterNb(false, sMain, cluster4x8 || quad4x8 || tile16);
        });
        if (!halfList && coreShell)
        {
            const int cBlk = (W.nWaters * 8 + 127) / 128;
            const int sBlk = (W.nWaters + 3) / 4;
            const float* csLut = (ewaldMode == 1 || ewaldMode == 3) ? d_ewaldG : nullptr;
            (void)timeKernel("  K2_WW_core_only", 100, [&]() {
                if (polyPtr) aaWaterWaterCoreFullNbKernel<false, 2><<<cBlk, 128, 0, sMain>>>(W, d_box, ws.d_innerWW, ws.d_coreCountWW, lcfg.maxInnerWW, sys.params, d_acc, nullptr, *polyPtr, nullptr);
                else         aaWaterWaterCoreFullNbKernel<false, 1><<<cBlk, 128, 0, sMain>>>(W, d_box, ws.d_innerWW, ws.d_coreCountWW, lcfg.maxInnerWW, sys.params, d_acc, csLut, AaEwaldPoly13{}, nullptr);
            });
            (void)timeKernel("  K2_WW_shell_compacted", 100, [&]() {
                if (polyPtr) aaWaterWaterShellCompactedNbKernel<false, 2><<<sBlk, 128, 0, sMain>>>(W, d_box, ws.d_innerWW, ws.d_coreCountWW, ws.d_innerCountWW, lcfg.maxInnerWW, sys.params, d_acc, nullptr, *polyPtr, nullptr);
                else         aaWaterWaterShellCompactedNbKernel<false, 1><<<sBlk, 128, 0, sMain>>>(W, d_box, ws.d_innerWW, ws.d_coreCountWW, ws.d_innerCountWW, lcfg.maxInnerWW, sys.params, d_acc, csLut, AaEwaldPoly13{}, nullptr);
            });
        }
        double usSol = 0.0, usBond = 0.0;
        if (S.nSolute > 0)
        {
            if (solFast)
            {
                usSol = timeKernel("K2_SW_fast_only", 100, [&]() {
                    cudaMemsetAsync(S.fNb, 0, size_t(S.nSolute) * sizeof(float4), sMain);
                    launchSoluteNbFast(S, W, excl, d_box, ws.d_nbrSW, ws.d_countSW, lcfg.maxSolWater, false, sys.params, d_acc, sMain, false, d_ewaldG, /*skipSoluteSolute=*/true);
                });
                usBond = timeKernel("K2_SS_plus_K4_fused", 100, [&]() {
                    launchSoluteSoluteAndBondedFused(S, excl, B, d_box, false, sys.params, d_acc, sMain);
                });
            }
            else
            {
                usSol = timeKernel("K2_SW_and_SS", 100, [&]() {
                    cudaMemsetAsync(S.fNb, 0, size_t(S.nSolute) * sizeof(float4), sMain);
                    launchSoluteNb(S, W, excl, d_box, ws.d_nbrSW, ws.d_countSW, lcfg.maxSolWater, false, sys.params, d_acc, sMain);
                });
                usBond = timeKernel("K4_bonded_14", 100, [&]() {
                    launchBonded(S, B, d_box, false, d_acc, sMain);
                });
            }
        }
        // Time PME on sMain for clean isolated measurement
        cufftSetStream(pme.planR2C, sMain);
        cufftSetStream(pme.planC2R, sMain);
        const double usPme = timeKernel(useFft52 ? (pmeFast ? "K3_PME_fused6_fft52" : "K3_PME_fused_fft52") : "K3_PME_cufft_52cubed", 100, [&]() {
            if (useFft52)
                launchPmeStepFft52(pme, W, S, d_box, false, sys.params, d_acc, sMain, pmeFast);
            else
                launchPmeStep(pme, W, S, d_box, false, sys.params, d_acc, sMain, pmeFast);
        });
        if (useFft52 && pme.nx == 52 && pme.ny == 52 && pme.nz == 52)
        {
            if (pmeFast)
            {
                const int wBlkS = (W.nWaters + 31) / 32;
                const int sBlkS = (S.nSolute > 0) ? ((S.nSolute * 4 + 191) / 192) : 0;
                (void)timeKernel("  K3a_pme_spread_fused6", 100, [&]() {
                    cudaMemsetAsync(pme.d_realGrid, 0, size_t(52 * 52 * 52) * sizeof(float), sMain);
                    aaPmeSpreadWaterFused6Kernel<true, false><<<wBlkS + sBlkS, 192, 0, sMain>>>(
                        W, S, wBlkS, d_box, 52, 52, 52, sys.params.qO, sys.params.qH, pme.d_realGrid);
                });
                (void)timeKernel("  K3b_pme_fft52_solve", 100, [&]() {
                    aaPmeFft52ZPairedR2cKernel<<<169, 128, 0, sMain>>>(pme.d_realGrid, pme.d_cplxGrid);
                    aaPmeFft52YKernel<-1><<<176, 128, 0, sMain>>>(pme.d_cplxGrid);
                    aaPmeFft52XFusedSolveKernel<false><<<176, 128, 0, sMain>>>(
                        pme.d_cplxGrid, pme.d_modX, pme.d_modY, pme.d_modZ, d_box, sys.params.fc, sys.params.ewaldBeta2, d_acc);
                    aaPmeFft52YKernel<+1><<<176, 128, 0, sMain>>>(pme.d_cplxGrid);
                    aaPmeFft52ZPairedC2rKernel<<<169, 128, 0, sMain>>>(pme.d_cplxGrid, pme.d_realGrid);
                });
                const int wBlkG = (W.nWaters + 63) / 64;
                const int sBlkG = (S.nSolute > 0) ? ((S.nSolute * 4 + 127) / 128) : 0;
                (void)timeKernel("  K3c_pme_gather_fused2", 100, [&]() {
                    aaPmeGatherWaterFused2Kernel<true, false><<<wBlkG + sBlkG, 128, 0, sMain>>>(
                        W, S, wBlkG, d_box, 52, 52, 52, sys.params.qO, sys.params.qH, pme.d_realGrid);
                });
            }
            else
            {
                (void)timeKernel("  K3a_pme_spread_combined", 100, [&]() {
                    cudaMemsetAsync(pme.d_realGrid, 0, size_t(52 * 52 * 52) * sizeof(float), sMain);
                    if (W.nWaters > 0)
                        aaPmeSpreadWaterCombinedKernel<<<(W.nWaters + 3) / 4, 128, 0, sMain>>>(
                            W, d_box, 52, 52, 52, sys.params.qO, sys.params.qH, pme.d_realGrid);
                    if (S.nSolute > 0)
                        aaPmeSpreadSoluteKernel<<<(S.nSolute * 16 + 127) / 128, 128, 0, sMain>>>(
                            S, d_box, 52, 52, 52, pme.d_realGrid);
                });
                (void)timeKernel("  K3b_pme_fft52_solve", 100, [&]() {
                    aaPmeFft52ZPairedR2cKernel<<<169, 128, 0, sMain>>>(pme.d_realGrid, pme.d_cplxGrid);
                    aaPmeFft52YKernel<-1><<<176, 128, 0, sMain>>>(pme.d_cplxGrid);
                    aaPmeFft52XFusedSolveKernel<false><<<176, 128, 0, sMain>>>(
                        pme.d_cplxGrid, pme.d_modX, pme.d_modY, pme.d_modZ, d_box, sys.params.fc, sys.params.ewaldBeta2, d_acc);
                    aaPmeFft52YKernel<+1><<<176, 128, 0, sMain>>>(pme.d_cplxGrid);
                    aaPmeFft52ZPairedC2rKernel<<<169, 128, 0, sMain>>>(pme.d_cplxGrid, pme.d_realGrid);
                });
                (void)timeKernel("  K3c_pme_gather", 100, [&]() {
                    if (W.nWaters > 0)
                        aaPmeGatherWaterKernel<<<(W.nWaters * 12 + 127) / 128, 128, 0, sMain>>>(
                            W, d_box, 52, 52, 52, sys.params.qO, sys.params.qH, pme.d_realGrid);
                    if (S.nSolute > 0)
                        aaPmeGatherSoluteKernel<<<(S.nSolute * 4 + 63) / 64, 64, 0, sMain>>>(
                            S, d_box, 52, 52, 52, pme.d_realGrid);
                });
            }
        }
        const double usStep = timeKernel("K5_K6_water_update_settle", 100, [&]() {
            aaBenchWaterStepKernel<<<(W.nWaters + 127) / 128, 128, 0, sMain>>>(W, sys.params, halfList);
        });

        // 2. Restore clean equilibrated coordinates before CUDA-Graph capture (prevents 100-iter K5_K6 micro-timing drift/NaN!)
        CUDA_CHECK(cudaMemcpy(W.wO, sys.wO.data(), wBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(W.wH1, sys.wH1.data(), wBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(W.wH2, sys.wH2.data(), wBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(W.vO, sys.vO.data(), wBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(W.vH1, sys.vH1.data(), wBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(W.vH2, sys.vH2.data(), wBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(W.origIdx, sys.waterOrigIdx.data(), size_t(W.nWaters) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_acc, 0, sizeof(AaAccumulators)));

        // Capture full nstlist-step CUDA Graph with Stream A / Stream B PME overlap!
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
        CUDA_CHECK(cudaStreamBeginCapture(sMain, cudaStreamCaptureModeThreadLocal));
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
            // K5 (aaBenchWaterStepKernel) already fused-zeros W.fNb* at end of prior step -> zeroBuf=false!
            const bool solOnPme = (S.nSolute > 0) && overlap && overlapSol;
            doWaterNb(false, sMain, false);
            if (useFft52)
                launchPmeStepFft52(pme, W, S, d_box, false, sys.params, d_acc, overlap ? sPme : sMain, pmeFast);
            else
                launchPmeStep(pme, W, S, d_box, false, sys.params, d_acc, overlap ? sPme : sMain, pmeFast);
            if (S.nSolute > 0)
            {
                cudaStream_t solSt = solOnPme ? sPme : sMain;
                cudaMemsetAsync(S.fNb, 0, size_t(S.nSolute) * sizeof(float4), solSt);
                if (solFast)
                {
                    launchSoluteNbFast(S, W, excl, d_box, ws.d_nbrSW, ws.d_countSW, lcfg.maxSolWater, false, sys.params, d_acc, solSt, solOnPme, d_ewaldG, /*skipSoluteSolute=*/true);
                    launchSoluteSoluteAndBondedFused(S, excl, B, d_box, false, sys.params, d_acc, solSt);
                }
                else
                {
                    launchSoluteNb(S, W, excl, d_box, ws.d_nbrSW, ws.d_countSW, lcfg.maxSolWater, false, sys.params, d_acc, solSt, solOnPme);
                    launchBonded(S, B, d_box, false, d_acc, solSt);
                }
            }
            if (overlap)
            {
                CUDA_CHECK(cudaEventRecord(evPme, sPme));
                CUDA_CHECK(cudaStreamWaitEvent(sMain, evPme, 0));
            }
            aaBenchWaterStepKernel<<<(W.nWaters + 127) / 128, 128, 0, sMain>>>(W, sys.params, halfList);
        }
        CUDA_CHECK(cudaStreamEndCapture(sMain, &graph));
#if CUDART_VERSION >= 12000
        CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, 0));
#else
        CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
#endif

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

        // VERA 1726 §6 / NEON 1959 §2.6: verify finite state after captured-graph profile epoch (fail-closed kFlagNonFinite!)
        launchCheckFiniteState(W, S, d_box, d_acc, sMain);
        CUDA_CHECK(cudaStreamSynchronize(sMain));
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
        if (hAcc.overflowFlags != 0)
        {
            std::fprintf(stderr, "ERROR: VOID profile run (overflowFlags=%d)\n", hAcc.overflowFlags);
            return 3;
        }
    }

    if (d_swFix) cudaFree(d_swFix);
    cudaFree(d_ewaldC64);
    cudaFree(d_ewaldG2);
    cudaFree(d_ewaldG);
    destroyCellSlotWorkspace(csw);
    destroyTile16ListWorkspace(tws);
    destroyQuadListWorkspace(qws);
    destroyClusterListWorkspace(cws);
    freeListWorkspace(ws);
    destroyAaPmePlan(pme);
    cudaEventDestroy(evCoords);
    cudaEventDestroy(evPme);
    cudaStreamDestroy(sMain);
    cudaStreamDestroy(sPme);
    return 0;
}
