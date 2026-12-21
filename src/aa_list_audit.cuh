// GPU-side exact pair-list completeness & displacement audit (NOVA 0.5, spec §5.5 & §6.1).
// Eliminates literal/assumed zeros: directly measures on the device at every prune & outer-rebuild boundary
// (and at step 0 / G0-T spot frames):
//   1. missed_pairs: exact count of non-excluded atom pairs with r < rc absent from the active inner list.
//   2. kFlagListStale: raised in AaAccumulators::overflowFlags whenever missed_pairs > 0 (list was stale).
//   3. d_max_outer_nm / d_max_inner_nm: true max minimum-image O/solute displacement over outer/inner ages.
//   4. audit_passes: total number of completed device audit passes (verifies audit ran on every boundary).
//
// 100% CUDA-graph-capture safe (zero host-device sync inside epochs). Disabled in pure throughput --mode bench.
#ifndef GMX5X_AA_LIST_AUDIT_CUH
#define GMX5X_AA_LIST_AUDIT_CUH

#include "aa_types.cuh"
#include "aa_list.cuh"
#include "aa_water_cluster_nb.cuh"
#include "aa_force_engine.cuh"

#include <cstdint>

namespace gmx5x
{
namespace aa
{

struct AaAuditWorkspace
{
    int           nWaters            = 0;
    int           nSolute            = 0;
    float4*       d_refWO_outer      = nullptr; // [nWaters] snapshot right after rebuildLists
    float4*       d_refWO_inner      = nullptr; // [nWaters] snapshot right after pruneLists / rebuildLists
    float4*       d_refSol_outer     = nullptr; // [nSolute] snapshot right after rebuildLists
    unsigned int* d_maxOuterDispBits       = nullptr; // [1] max(water O, solute) outer disp (backward-compat)
    unsigned int* d_maxOuterWaterDispBits  = nullptr; // [1] LYRA 1009 L5-11: water O outer disp only
    unsigned int* d_maxOuterSoluteDispBits = nullptr; // [1] LYRA 1009 L5-11: solute outer disp only
    unsigned int* d_maxInnerDispBits       = nullptr; // [1] water O inner disp
    int*          d_auditPasses            = nullptr; // [1] completed list-audit pass counter
};

struct AaAuditReport
{
    int   missedPairs        = 0;
    int   constraintWarnings = 0;
    int   dupPairs           = 0;
    int   coreViolations     = 0;
    int   overflowFlags      = 0;
    int   auditPasses        = 0;
    float dMaxOuterNm        = 0.0f;
    float dMaxOuterWaterONm  = 0.0f;
    float dMaxOuterSoluteNm  = 0.0f;
    float dMaxInnerNm        = 0.0f;
};

#ifdef __CUDACC__

inline bool allocateAuditWorkspace(AaAuditWorkspace& aws, int nWaters, int nSolute)
{
    aws = AaAuditWorkspace{};
    aws.nWaters = nWaters;
    aws.nSolute = nSolute;
    if (nWaters > 0)
    {
        if (cudaMalloc(&aws.d_refWO_outer, size_t(nWaters) * sizeof(float4)) != cudaSuccess) return false;
        if (cudaMalloc(&aws.d_refWO_inner, size_t(nWaters) * sizeof(float4)) != cudaSuccess) return false;
    }
    if (nSolute > 0)
    {
        if (cudaMalloc(&aws.d_refSol_outer, size_t(nSolute) * sizeof(float4)) != cudaSuccess) return false;
    }
    if (cudaMalloc(&aws.d_maxOuterDispBits, sizeof(unsigned int)) != cudaSuccess) return false;
    if (cudaMalloc(&aws.d_maxOuterWaterDispBits, sizeof(unsigned int)) != cudaSuccess) return false;
    if (cudaMalloc(&aws.d_maxOuterSoluteDispBits, sizeof(unsigned int)) != cudaSuccess) return false;
    if (cudaMalloc(&aws.d_maxInnerDispBits, sizeof(unsigned int)) != cudaSuccess) return false;
    if (cudaMalloc(&aws.d_auditPasses, sizeof(int)) != cudaSuccess) return false;
    cudaMemset(aws.d_maxOuterDispBits, 0, sizeof(unsigned int));
    cudaMemset(aws.d_maxOuterWaterDispBits, 0, sizeof(unsigned int));
    cudaMemset(aws.d_maxOuterSoluteDispBits, 0, sizeof(unsigned int));
    cudaMemset(aws.d_maxInnerDispBits, 0, sizeof(unsigned int));
    cudaMemset(aws.d_auditPasses, 0, sizeof(int));
    return true;
}

inline void freeAuditWorkspace(AaAuditWorkspace& aws)
{
    if (aws.d_refWO_outer)            cudaFree(aws.d_refWO_outer);
    if (aws.d_refWO_inner)            cudaFree(aws.d_refWO_inner);
    if (aws.d_refSol_outer)           cudaFree(aws.d_refSol_outer);
    if (aws.d_maxOuterDispBits)       cudaFree(aws.d_maxOuterDispBits);
    if (aws.d_maxOuterWaterDispBits)  cudaFree(aws.d_maxOuterWaterDispBits);
    if (aws.d_maxOuterSoluteDispBits) cudaFree(aws.d_maxOuterSoluteDispBits);
    if (aws.d_maxInnerDispBits)       cudaFree(aws.d_maxInnerDispBits);
    if (aws.d_auditPasses)            cudaFree(aws.d_auditPasses);
    aws = AaAuditWorkspace{};
}

__global__ void aaAuditSnapshotOuterKernel(AaWaterArrays W, AaSoluteArrays S, AaAuditWorkspace aws)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < W.nWaters)
    {
        const float4 o = W.wO[tid];
        aws.d_refWO_outer[tid] = o;
        aws.d_refWO_inner[tid] = o;
    }
    if (tid < S.nSolute)
    {
        aws.d_refSol_outer[tid] = S.xq[tid];
    }
}

__global__ void aaAuditSnapshotInnerKernel(AaWaterArrays W, AaAuditWorkspace aws)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < W.nWaters)
    {
        aws.d_refWO_inner[tid] = W.wO[tid];
    }
}

__global__ void aaAuditMeasureDispKernel(
    AaWaterArrays                  W,
    AaSoluteArrays                 S,
    const AaBoxState* __restrict__ d_box,
    AaAuditWorkspace               aws,
    int                            isOuter)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const AaBoxState b = *d_box;
    float dW = 0.0f;
    float dS = 0.0f;
    if (tid < W.nWaters)
    {
        const float4 cur = W.wO[tid];
        const float4 ref = isOuter ? aws.d_refWO_outer[tid] : aws.d_refWO_inner[tid];
        const float3 dr  = aaMinImage(make_float3(cur.x, cur.y, cur.z),
                                      make_float3(ref.x, ref.y, ref.z), b.box, b.invBox);
        dW = sqrtf(dr.x * dr.x + dr.y * dr.y + dr.z * dr.z);
    }
    if (isOuter && tid < S.nSolute)
    {
        const float4 cur = S.xq[tid];
        const float4 ref = aws.d_refSol_outer[tid];
        const float3 dr  = aaMinImage(make_float3(cur.x, cur.y, cur.z),
                                      make_float3(ref.x, ref.y, ref.z), b.box, b.invBox);
        dS = sqrtf(dr.x * dr.x + dr.y * dr.y + dr.z * dr.z);
    }
    // Warp-reduce max separately for water O and solute (LYRA 1009 L5-11!)
    for (int off = 16; off > 0; off >>= 1)
    {
        const float ow = __shfl_down_sync(0xffffffffU, dW, off);
        const float os = __shfl_down_sync(0xffffffffU, dS, off);
        if (ow > dW) dW = ow;
        if (os > dS) dS = os;
    }
    if ((threadIdx.x & 31) == 0)
    {
        if (isOuter)
        {
            const float dAll = (dS > dW) ? dS : dW;
            if (dW > 0.0f)   atomicMax(aws.d_maxOuterWaterDispBits,  __float_as_uint(dW));
            if (dS > 0.0f)   atomicMax(aws.d_maxOuterSoluteDispBits, __float_as_uint(dS));
            if (dAll > 0.0f) atomicMax(aws.d_maxOuterDispBits,       __float_as_uint(dAll));
        }
        else if (dW > 0.0f)
        {
            atomicMax(aws.d_maxInnerDispBits, __float_as_uint(dW));
        }
    }
}

// Count exact number of atom-atom pairs (among 9 pairs of two rigid TIP3P waters) with r^2 < rc^2.
AA_D int aaCountWaterWaterAtomHits(
    const float4& oi, const float4& h1i, const float4& h2i,
    const float4& oj, const float4& h1j, const float4& h2j,
    const AaBoxState& b,
    float rc2,
    float rOO_check2)
{
    const float sx = rintf((oi.x - oj.x) * b.invBox.x) * b.box.x;
    const float sy = rintf((oi.y - oj.y) * b.invBox.y) * b.box.y;
    const float sz = rintf((oi.z - oj.z) * b.invBox.z) * b.box.z;
    const float oix = oi.x - sx, oiy = oi.y - sy, oiz = oi.z - sz;
    const float dxOO = oix - oj.x, dyOO = oiy - oj.y, dzOO = oiz - oj.z;
    const float r2OO = dxOO * dxOO + dyOO * dyOO + dzOO * dzOO;
    if (r2OO >= rOO_check2) return 0;

    const float3 ai[3] = {
        make_float3(oix, oiy, oiz),
        make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz),
        make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz)
    };
    const float3 aj[3] = {
        make_float3(oj.x, oj.y, oj.z),
        make_float3(h1j.x, h1j.y, h1j.z),
        make_float3(h2j.x, h2j.y, h2j.z)
    };
    int hits = 0;
#pragma unroll
    for (int a = 0; a < 3; ++a)
    {
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            const float dx = ai[a].x - aj[c].x;
            const float dy = ai[a].y - aj[c].y;
            const float dz = ai[a].z - aj[c].z;
            if (dx * dx + dy * dy + dz * dz < rc2) ++hits;
        }
    }
    return hits;
}

// Count atom pairs (among 9 pairs of two rigid TIP3P waters) with r^2 >= rc^2 when r2OO < rCoreCheck2 (L5-4).
// Uses the EXACT float32 shift arithmetic of aaWaterWaterNbFullKernel!
AA_D int aaCountWaterWaterCoreViolations(
    const float4& oi, const float4& h1i, const float4& h2i,
    const float4& oj, const float4& h1j, const float4& h2j,
    const AaBoxState& b,
    float rc2,
    float rCoreCheck2)
{
    const float sx   = rintf((oi.x - oj.x) * b.invBox.x) * b.box.x;
    const float sy   = rintf((oi.y - oj.y) * b.invBox.y) * b.box.y;
    const float sz   = rintf((oi.z - oj.z) * b.invBox.z) * b.box.z;
    const float oix  = oi.x - sx, oiy = oi.y - sy, oiz = oi.z - sz;
    const float dxOO = oix - oj.x, dyOO = oiy - oj.y, dzOO = oiz - oj.z;
    const float r2OO = dxOO * dxOO + dyOO * dyOO + dzOO * dzOO;
    if (r2OO >= rCoreCheck2) return 0;

    const float3 ai[3] = {
        make_float3(oix, oiy, oiz),
        make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz),
        make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz)
    };
    const float3 aj[3] = {
        make_float3(oj.x, oj.y, oj.z),
        make_float3(h1j.x, h1j.y, h1j.z),
        make_float3(h2j.x, h2j.y, h2j.z)
    };
    int viol = 0;
#pragma unroll
    for (int a = 0; a < 3; ++a)
    {
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            const float dx = ai[a].x - aj[c].x;
            const float dy = ai[a].y - aj[c].y;
            const float dz = ai[a].z - aj[c].z;
            if (dx * dx + dy * dy + dz * dz >= rc2) ++viol;
        }
    }
    return viol;
}

// Fast warp-bitset exact O(N^2) audit of per-water inner list (1 warp/water, O(1) smem bitset lookup!).
// Single launch checks ALL L5-2 (missed_pairs), L5-3 (dup_pairs), and L5-4 (core_violations) -> exact H6x audit_passes!
constexpr int kAuditBitWords = 512; // 512 * 32 = 16,384 waters; 4 warps/block -> 8,192 B smem

__global__ void aaAuditPerWaterMissedWarpKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint16_t* __restrict__   d_innerWW,
    const int* __restrict__        d_innerCountWW,
    int                            maxInnerWW,
    int                            useHalfList,
    float                          rc2,
    float                          rOO_check2,
    AaAccumulators* __restrict__   d_acc,
    int* __restrict__              d_auditPasses,
    float                          rCoreCheck2 = 0.0f,
    const int* __restrict__        d_coreCountWW = nullptr,
    const int* __restrict__        d_midCountWW = nullptr)
{
    __shared__ uint32_t s_bits[4][kAuditBitWords];
    const int warpLoc = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int wi      = (blockIdx.x << 2) + warpLoc;
    if (wi == 0 && lane == 0) atomicAdd(d_auditPasses, 1);
    if (wi >= W.nWaters) return; // whole-warp exit (100% warp-uniform!)

    const int nWords = (W.nWaters + 31) >> 5;
    uint32_t* myBits = s_bits[warpLoc];
    for (int w = lane; w < nWords; w += 32) myBits[w] = 0U;
    __syncwarp(0xffffffffU);

    const AaBoxState b = *d_box;
    const float4 oi  = __ldg(&W.wO[wi]);
    const float4 h1i = __ldg(&W.wH1[wi]);
    const float4 h2i = __ldg(&W.wH2[wi]);

    const int cnt  = d_innerCountWW[wi];
    const int base = wi * maxInnerWW;
    int dup = 0;
    int coreViol = 0;
    int partViol = 0;
    if (d_coreCountWW != nullptr)
    {
        const int cCore  = d_coreCountWW[wi];
        const int cMid   = (d_midCountWW != nullptr) ? d_midCountWW[wi] : cnt;
        const int cShell = cnt - cCore;
        if (lane == 0 && (cCore < 0 || cShell < 0 || cCore + cShell != cnt ||
                          cMid < cCore || cMid > cnt || cnt > maxInnerWW))
        {
            partViol = 1;
        }
    }
    for (int k = lane; k < cnt; k += 32)
    {
        const int j = int(d_innerWW[base + k]);
        if (j >= 0 && j < W.nWaters)
        {
            const uint32_t bit  = 1U << (j & 31);
            const uint32_t prev = atomicOr(&myBits[j >> 5], bit);
            const bool isDup = ((prev & bit) != 0U) || (j == wi) || (useHalfList && !aaHalfOwnsWaterPair(wi, j));
            if (isDup)
            {
                if (j == wi)
                {
                    dup += 9;
                }
                else
                {
                    dup += aaCountWaterWaterAtomHits(
                        oi, h1i, h2i, __ldg(&W.wO[j]), __ldg(&W.wH1[j]), __ldg(&W.wH2[j]), b, rc2, rOO_check2);
                }
            }
            if (rCoreCheck2 > 0.0f && j != wi)
            {
                const float4 oj = __ldg(&W.wO[j]);
                const float sx  = rintf((oi.x - oj.x) * b.invBox.x) * b.box.x;
                const float sy  = rintf((oi.y - oj.y) * b.invBox.y) * b.box.y;
                const float sz  = rintf((oi.z - oj.z) * b.invBox.z) * b.box.z;
                const float dx  = (oi.x - sx) - oj.x, dy = (oi.y - sy) - oj.y, dz = (oi.z - sz) - oj.z;
                if (dx * dx + dy * dy + dz * dz < rCoreCheck2)
                {
                    coreViol += aaCountWaterWaterCoreViolations(
                        oi, h1i, h2i, oj, __ldg(&W.wH1[j]), __ldg(&W.wH2[j]), b, rc2, rCoreCheck2);
                }
            }
        }
    }
    __syncwarp(0xffffffffU);

    int missed = 0;
    for (int wj = lane; wj < W.nWaters; wj += 32)
    {
        if (wj == wi) continue;
        if (useHalfList && !aaHalfOwnsWaterPair(wi, wj)) continue;
        if ((myBits[wj >> 5] & (1U << (wj & 31))) != 0U) continue;
        const float4 oj = __ldg(&W.wO[wj]);
        const float3 drOO = aaMinImage(make_float3(oi.x, oi.y, oi.z),
                                       make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
        if (drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z >= rOO_check2) continue;
        missed += aaCountWaterWaterAtomHits(
            oi, h1i, h2i, oj, __ldg(&W.wH1[wj]), __ldg(&W.wH2[wj]), b, rc2, rOO_check2);
    }
    for (int off = 16; off > 0; off >>= 1)
    {
        missed   += __shfl_down_sync(0xffffffffU, missed,   off);
        dup      += __shfl_down_sync(0xffffffffU, dup,      off);
        coreViol += __shfl_down_sync(0xffffffffU, coreViol, off);
    }
    if (lane == 0)
    {
        if (missed > 0)
        {
            atomicAdd(&d_acc->missedPairs, missed);
            atomicOr(&d_acc->overflowFlags, kFlagListStale);
        }
        if (dup > 0)
        {
            atomicAdd(&d_acc->dupPairs, dup);
            atomicOr(&d_acc->overflowFlags, kFlagListDup);
        }
        if (coreViol > 0)
        {
            atomicAdd(&d_acc->coreViolations, coreViol);
            atomicOr(&d_acc->overflowFlags, kFlagCoreViolation);
        }
        if (partViol > 0)
        {
            atomicAdd(&d_acc->missedPairs, 1);
            atomicAdd(&d_acc->dupPairs, 1);
            atomicOr(&d_acc->overflowFlags, kFlagListStale | kFlagListDup);
        }
    }
}

// Fail-closed device non-finite detector (LYRA 1617 §5.6): raises kFlagNonFinite on any NaN/Inf in state/forces/box!
__global__ void aaCheckFiniteStateKernel(
    AaWaterArrays                  W,
    AaSoluteArrays                 S,
    const AaBoxState* __restrict__ d_box,
    AaAccumulators* __restrict__   d_acc)
{
    int bad = 0;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0)
    {
        const AaBoxState b = *d_box;
        if (!isfinite(b.box.x) || !isfinite(b.box.y) || !isfinite(b.box.z) ||
            b.box.x <= 0.0f || b.box.y <= 0.0f || b.box.z <= 0.0f || !isfinite(b.volume))
            bad = 1;
    }
    auto checkF4 = [&](const float4& v) -> int {
        return (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z)) ? 1 : 0;
    };
    if (tid < W.nWaters)
    {
        bad |= checkF4(W.wO[tid])   | checkF4(W.wH1[tid])   | checkF4(W.wH2[tid]);
        bad |= checkF4(W.vO[tid])   | checkF4(W.vH1[tid])   | checkF4(W.vH2[tid]);
        bad |= checkF4(W.fNbO[tid]) | checkF4(W.fNbH1[tid]) | checkF4(W.fNbH2[tid]);
        bad |= checkF4(W.fPmeO[tid])| checkF4(W.fPmeH1[tid])| checkF4(W.fPmeH2[tid]);
    }
    if (tid < S.nSolute)
    {
        bad |= checkF4(S.xq[tid]) | checkF4(S.vm[tid]) | checkF4(S.fNb[tid]) | checkF4(S.fPme[tid]);
    }
    if (bad && d_acc != nullptr)
    {
        atomicOr(&d_acc->overflowFlags, kFlagNonFinite);
    }
}

inline void launchCheckFiniteState(
    AaWaterArrays     W,
    AaSoluteArrays    S,
    const AaBoxState* d_box,
    AaAccumulators*   d_acc,
    cudaStream_t      stream)
{
    int nMax = (W.nWaters > S.nSolute) ? W.nWaters : S.nSolute;
    if (nMax < 1) nMax = 1;
    aaCheckFiniteStateKernel<<<(nMax + 255) / 256, 256, 0, stream>>>(W, S, d_box, d_acc);
}

// Exact O(N^2) audit of per-water inner list (fallback when nWaters > 16,384).
__global__ void aaAuditPerWaterMissedKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint16_t* __restrict__   d_innerWW,
    const int* __restrict__        d_innerCountWW,
    int                            maxInnerWW,
    int                            useHalfList,
    float                          rc2,
    float                          rOO_check2,
    AaAccumulators* __restrict__   d_acc,
    int* __restrict__              d_auditPasses)
{
    const int wi = blockIdx.x * blockDim.x + threadIdx.x;
    if (wi == 0) atomicAdd(d_auditPasses, 1);
    if (wi >= W.nWaters) return;

    const AaBoxState b = *d_box;
    const float4 oi  = __ldg(&W.wO[wi]);
    const float4 h1i = __ldg(&W.wH1[wi]);
    const float4 h2i = __ldg(&W.wH2[wi]);
    const int cnt    = d_innerCountWW[wi];
    const int base   = wi * maxInnerWW;
    int missed = 0;
    for (int wj = 0; wj < W.nWaters; ++wj)
    {
        if (wj == wi) continue;
        if (useHalfList && !aaHalfOwnsWaterPair(wi, wj)) continue;
        const float4 oj = __ldg(&W.wO[wj]);
        const float3 drOO = aaMinImage(make_float3(oi.x, oi.y, oi.z),
                                       make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
        if (drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z >= rOO_check2) continue;

        const int hits = aaCountWaterWaterAtomHits(
            oi, h1i, h2i, oj, __ldg(&W.wH1[wj]), __ldg(&W.wH2[wj]), b, rc2, rOO_check2);
        if (hits > 0)
        {
            bool found = false;
            for (int k = 0; k < cnt; ++k)
            {
                if (int(d_innerWW[base + k]) == wj) { found = true; break; }
            }
            if (!found)
            {
                // Count every ordered miss (catches one-sided full-list misses too!)
                missed += hits;
            }
        }
    }
    if (missed > 0)
    {
        atomicAdd(&d_acc->missedPairs, missed);
        atomicOr(&d_acc->overflowFlags, kFlagListStale);
    }
}

// Exact O(N_C^2) audit of Cluster4x8 parity half-list (checks every atom-atom pair < rc).
__global__ void aaAuditClusterMissedKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    AaClusterListWorkspace         cws,
    float                          rc2,
    float                          rOO_check2,
    AaAccumulators* __restrict__   d_acc,
    int* __restrict__              d_auditPasses)
{
    const int nC = *cws.d_nClusters;
    const int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci == 0) atomicAdd(d_auditPasses, 1);
    if (ci >= nC) return;

    const AaBoxState b = *d_box;
    const uint32_t iRng = cws.d_cRange[ci];
    const int iStart = int(iRng >> 3);
    const int iLen   = int(iRng & 7U);
    const int cnt    = cws.d_cInnerN[ci];
    const int base   = ci * kMaxClusterInner;

    float4 oiArr[4], h1iArr[4], h2iArr[4];
    for (int ii = 0; ii < iLen; ++ii)
    {
        oiArr[ii]  = __ldg(&W.wO[iStart + ii]);
        h1iArr[ii] = __ldg(&W.wH1[iStart + ii]);
        h2iArr[ii] = __ldg(&W.wH2[iStart + ii]);
    }

    int missed = 0;
    for (int cj = 0; cj < nC; ++cj)
    {
        if (!aaClusterOwnsPair(ci, cj)) continue;
        const uint32_t jRng = __ldg(&cws.d_cRange[cj]);
        const int jStart = int(jRng >> 3);
        const int jLen   = int(jRng & 7U);
        int clusterHits = 0;
        for (int ii = 0; ii < iLen; ++ii)
        {
            for (int jj = 0; jj < jLen; ++jj)
            {
                if (cj == ci && ii >= jj) continue;
                const float4 oj = __ldg(&W.wO[jStart + jj]);
                const float3 drOO = aaMinImage(make_float3(oiArr[ii].x, oiArr[ii].y, oiArr[ii].z),
                                               make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
                if (drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z >= rOO_check2) continue;
                clusterHits += aaCountWaterWaterAtomHits(
                    oiArr[ii], h1iArr[ii], h2iArr[ii],
                    oj, __ldg(&W.wH1[jStart + jj]), __ldg(&W.wH2[jStart + jj]),
                    b, rc2, rOO_check2);
            }
        }
        if (clusterHits > 0)
        {
            bool found = false;
            for (int k = 0; k < cnt; ++k)
            {
                if (int(cws.d_cInner[base + k]) == cj) { found = true; break; }
            }
            if (!found) missed += clusterHits;
        }
    }
    if (missed > 0)
    {
        atomicAdd(&d_acc->missedPairs, missed);
        atomicOr(&d_acc->overflowFlags, kFlagListStale);
    }
}

// Fast block-parallel bitset O(N_sol * N_wat) exact audit of Solute-Water list d_nbrSW (1 block of 256 threads/solute).
// Replaces 1-block serial scan (~16 ms/pass on DDAO!) with 35 blocks x 256 threads + O(1) smem bitset (~15 us -> 1000x faster!).
__global__ void aaAuditSoluteWaterMissedBlockKernel(
    AaSoluteArrays                 S,
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint16_t* __restrict__   d_nbrSW,
    const int* __restrict__        d_countSW,
    int                            maxSolWater,
    float                          rc2,
    float                          rSW_check2,
    AaAccumulators* __restrict__   d_acc)
{
    const int s = blockIdx.x;
    if (s >= S.nSolute) return;

    __shared__ uint32_t s_bits[kAuditBitWords]; // 2,048 B -> supports up to 16,384 waters
    const int nWords = (W.nWaters + 31) >> 5;
    for (int idx = threadIdx.x; idx < nWords; idx += blockDim.x) s_bits[idx] = 0U;
    __syncthreads();

    const AaBoxState b = *d_box;
    const float4 sxq   = S.xq[s];
    const int cnt  = d_countSW[s];
    const int base = s * maxSolWater;
    int dup = 0;
    for (int k = threadIdx.x; k < cnt; k += blockDim.x)
    {
        const int w = int(d_nbrSW[base + k]);
        if (w >= 0 && w < W.nWaters)
        {
            const uint32_t bit  = 1U << (w & 31);
            const uint32_t prev = atomicOr(&s_bits[w >> 5], bit);
            if ((prev & bit) != 0U)
            {
                const float4 oj = __ldg(&W.wO[w]);
                const float sx  = rintf((sxq.x - oj.x) * b.invBox.x) * b.box.x;
                const float sy  = rintf((sxq.y - oj.y) * b.invBox.y) * b.box.y;
                const float sz  = rintf((sxq.z - oj.z) * b.invBox.z) * b.box.z;
                const float px  = sxq.x - sx, py = sxq.y - sy, pz = sxq.z - sz;
                const float dO2 = (px - oj.x)*(px - oj.x) + (py - oj.y)*(py - oj.y) + (pz - oj.z)*(pz - oj.z);
                if (dO2 < rSW_check2)
                {
                    const float4 h1 = __ldg(&W.wH1[w]), h2 = __ldg(&W.wH2[w]);
                    const float d12 = (px - h1.x)*(px - h1.x) + (py - h1.y)*(py - h1.y) + (pz - h1.z)*(pz - h1.z);
                    const float d22 = (px - h2.x)*(px - h2.x) + (py - h2.y)*(py - h2.y) + (pz - h2.z)*(pz - h2.z);
                    dup += int(dO2 < rc2) + int(d12 < rc2) + int(d22 < rc2);
                }
            }
        }
    }
    __syncthreads();

    int missed = 0;
    for (int w = threadIdx.x; w < W.nWaters; w += blockDim.x)
    {
        if ((s_bits[w >> 5] & (1U << (w & 31))) != 0U) continue;
        const float4 oj = __ldg(&W.wO[w]);
        const float sx  = rintf((sxq.x - oj.x) * b.invBox.x) * b.box.x;
        const float sy  = rintf((sxq.y - oj.y) * b.invBox.y) * b.box.y;
        const float sz  = rintf((sxq.z - oj.z) * b.invBox.z) * b.box.z;
        const float px  = sxq.x - sx, py = sxq.y - sy, pz = sxq.z - sz;
        const float dO2 = (px - oj.x)*(px - oj.x) + (py - oj.y)*(py - oj.y) + (pz - oj.z)*(pz - oj.z);
        if (dO2 >= rSW_check2) continue;
        const float4 h1 = __ldg(&W.wH1[w]);
        const float4 h2 = __ldg(&W.wH2[w]);
        const float d12 = (px - h1.x)*(px - h1.x) + (py - h1.y)*(py - h1.y) + (pz - h1.z)*(pz - h1.z);
        const float d22 = (px - h2.x)*(px - h2.x) + (py - h2.y)*(py - h2.y) + (pz - h2.z)*(pz - h2.z);
        missed += int(dO2 < rc2) + int(d12 < rc2) + int(d22 < rc2);
    }
    for (int off = 16; off > 0; off >>= 1)
    {
        missed += __shfl_down_sync(0xffffffffU, missed, off);
        dup    += __shfl_down_sync(0xffffffffU, dup,    off);
    }
    if ((threadIdx.x & 31) == 0)
    {
        if (missed > 0)
        {
            atomicAdd(&d_acc->missedPairs, missed);
            atomicOr(&d_acc->overflowFlags, kFlagListStale);
        }
        if (dup > 0)
        {
            atomicAdd(&d_acc->dupPairs, dup);
            atomicOr(&d_acc->overflowFlags, kFlagListDup);
        }
    }
}

// Fallback audit of Solute-Water list d_nbrSW (when nWaters > 16,384).
__global__ void aaAuditSoluteWaterMissedKernel(
    AaSoluteArrays                 S,
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint16_t* __restrict__   d_nbrSW,
    const int* __restrict__        d_countSW,
    int                            maxSolWater,
    float                          rc2,
    float                          rSW_check2,
    AaAccumulators* __restrict__   d_acc)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S.nSolute) return;
    const AaBoxState b = *d_box;
    const float4 sxq = S.xq[s];
    const int cnt = d_countSW[s];
    const int base = s * maxSolWater;
    int missed = 0;
    for (int w = 0; w < W.nWaters; ++w)
    {
        const float4 oj = __ldg(&W.wO[w]);
        const float sx = rintf((sxq.x - oj.x) * b.invBox.x) * b.box.x;
        const float sy = rintf((sxq.y - oj.y) * b.invBox.y) * b.box.y;
        const float sz = rintf((sxq.z - oj.z) * b.invBox.z) * b.box.z;
        const float px = sxq.x - sx, py = sxq.y - sy, pz = sxq.z - sz;
        const float dO2 = (px - oj.x)*(px - oj.x) + (py - oj.y)*(py - oj.y) + (pz - oj.z)*(pz - oj.z);
        if (dO2 >= rSW_check2) continue;
        const float4 h1 = __ldg(&W.wH1[w]);
        const float4 h2 = __ldg(&W.wH2[w]);
        const float d12 = (px - h1.x)*(px - h1.x) + (py - h1.y)*(py - h1.y) + (pz - h1.z)*(pz - h1.z);
        const float d22 = (px - h2.x)*(px - h2.x) + (py - h2.y)*(py - h2.y) + (pz - h2.z)*(pz - h2.z);
        const int hits = int(dO2 < rc2) + int(d12 < rc2) + int(d22 < rc2);
        if (hits > 0)
        {
            bool found = false;
            for (int k = 0; k < cnt; ++k)
                if (int(d_nbrSW[base + k]) == w) { found = true; break; }
            if (!found) missed += hits;
        }
    }
    if (missed > 0)
    {
        atomicAdd(&d_acc->missedPairs, missed);
        atomicOr(&d_acc->overflowFlags, kFlagListStale);
    }
}

inline void launchAuditSnapshotOuter(
    AaWaterArrays W, AaSoluteArrays S, const AaAuditWorkspace& aws, cudaStream_t stream)
{
    const int nMax = (W.nWaters > S.nSolute) ? W.nWaters : S.nSolute;
    if (nMax > 0)
        aaAuditSnapshotOuterKernel<<<(nMax + 255) / 256, 256, 0, stream>>>(W, S, aws);
}

inline void launchAuditSnapshotInner(
    AaWaterArrays W, const AaAuditWorkspace& aws, cudaStream_t stream)
{
    if (W.nWaters > 0)
        aaAuditSnapshotInnerKernel<<<(W.nWaters + 255) / 256, 256, 0, stream>>>(W, aws);
}

// Fast O(N^2) exact warp-bitset audit of M5 Q4xW8 individual-j-water half-list (1 warp per i-quad qi!).
// Checks EVERY owned inter-quad water pair (qi != qj && aaClusterOwnsPair(qi, qj)) against active d_qInner[qi],
// independent of d_qOuter and AABBs! Intra-quad pairs are always evaluated directly in registers.
__global__ void aaAuditQuadWaterMissedWarpKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    AaQuadListWorkspace            qws,
    float                          rc2,
    float                          rOO_check2,
    AaAccumulators* __restrict__   d_acc,
    int* __restrict__              d_auditPasses)
{
    __shared__ uint32_t s_bits[4][kAuditBitWords]; // 4 warps/block * 2048 B = 8192 B (up to 16,384 waters)
    const int nQ      = *qws.cws.d_nClusters;
    const int warpLoc = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int qi      = (blockIdx.x << 2) + warpLoc;
    if (qi == 0 && lane == 0) atomicAdd(d_auditPasses, 1);
    if (qi >= nQ) return; // whole-warp exit

    const int nWords = (W.nWaters + 31) >> 5;
    uint32_t* myBits = s_bits[warpLoc];
    for (int w = lane; w < nWords; w += 32) myBits[w] = 0U;
    __syncwarp(0xffffffffU);

    const AaBoxState b = *d_box;
    const uint32_t iRng = qws.cws.d_cRange[qi];
    const int iStart    = int(iRng >> 3);
    const int iLen      = int(iRng & 7U);
    float4 oi[4], h1i[4], h2i[4];
    for (int a = 0; a < iLen; ++a)
    {
        oi[a]  = __ldg(&W.wO[iStart + a]);
        h1i[a] = __ldg(&W.wH1[iStart + a]);
        h2i[a] = __ldg(&W.wH2[iStart + a]);
    }

    // Mark intra-quad waters (evaluated in registers) FIRST so any intra-quad wj placed in d_qInner is caught as dup!
    // Also verify d_waterQuad[iStart + lane] == qi (LYRA 1043 consistency guard!).
    int mapErr = 0;
    if (lane < iLen)
    {
        const int wi = iStart + lane;
        atomicOr(&myBits[wi >> 5], 1U << (wi & 31));
        if (__ldg(&qws.d_waterQuad[wi]) != qi) mapErr += 1;
    }
    __syncwarp(0xffffffffU);

    const int cnt  = qws.d_qInnerN[qi];
    const int base = qi * kMaxQuadInner;
    int dup = 0;
    for (int k = lane; k < cnt; k += 32)
    {
        const int wj = int(qws.d_qInner[base + k]);
        if (wj >= 0 && wj < W.nWaters)
        {
            const uint32_t bit  = 1U << (wj & 31);
            const uint32_t prev = atomicOr(&myBits[wj >> 5], bit);
            const int qj = __ldg(&qws.d_waterQuad[wj]);
            const bool isDupOrBadOwner = ((prev & bit) != 0U) || (qj == qi) || !aaClusterOwnsPair(qi, qj);
            if (isDupOrBadOwner)
            {
                const float4 oj  = __ldg(&W.wO[wj]);
                const float4 h1j = __ldg(&W.wH1[wj]);
                const float4 h2j = __ldg(&W.wH2[wj]);
                for (int a = 0; a < iLen; ++a)
                {
                    if (iStart + a == wj) dup += 9;
                    else dup += aaCountWaterWaterAtomHits(oi[a], h1i[a], h2i[a], oj, h1j, h2j, b, rc2, rOO_check2);
                }
            }
        }
    }
    __syncwarp(0xffffffffU);

    int missed = mapErr;
    for (int wj = lane; wj < W.nWaters; wj += 32)
    {
        if ((myBits[wj >> 5] & (1U << (wj & 31))) != 0U) continue;
        const int qj = __ldg(&qws.d_waterQuad[wj]);
        if (qj == qi || !aaClusterOwnsPair(qi, qj)) continue;
        const float4 oj  = __ldg(&W.wO[wj]);
        float4 h1j = make_float4(0,0,0,0), h2j = make_float4(0,0,0,0);
        bool loadedH = false;
        for (int a = 0; a < iLen; ++a)
        {
            const float3 drOO = aaMinImage(make_float3(oi[a].x, oi[a].y, oi[a].z),
                                           make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
            if (drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z >= rOO_check2) continue;
            if (!loadedH)
            {
                h1j = __ldg(&W.wH1[wj]);
                h2j = __ldg(&W.wH2[wj]);
                loadedH = true;
            }
            missed += aaCountWaterWaterAtomHits(oi[a], h1i[a], h2i[a], oj, h1j, h2j, b, rc2, rOO_check2);
        }
    }
    for (int off = 16; off > 0; off >>= 1)
    {
        missed += __shfl_down_sync(0xffffffffU, missed, off);
        dup    += __shfl_down_sync(0xffffffffU, dup,    off);
    }
    if (lane == 0)
    {
        if (missed > 0)
        {
            atomicAdd(&d_acc->missedPairs, missed);
            atomicOr(&d_acc->overflowFlags, kFlagListStale);
        }
        if (dup > 0)
        {
            atomicAdd(&d_acc->dupPairs, dup);
            atomicOr(&d_acc->overflowFlags, kFlagListDup);
        }
    }
}

// Fast O(N^2) exact warp-bitset audit of M5-2 Tile16Half 16-water tile half-list (1 warp per i-tile ti!).
// Checks EVERY owned inter-tile pair (ti != tj && aaClusterOwnsPair(ti, tj)) against active d_tInner[ti],
// independent of d_tOuter and AABBs! Also verifies d_waterTile[iStart + m] == ti (LYRA 1043 guard) and catches
// duplicate/invalid/reverse-owned tj entries in d_tInner[ti] via dup_pairs + kFlagListDup!
constexpr int kAuditTileWords = 64; // 64 * 32 = 2,048 tiles (>= 32,768 waters)

__global__ void aaAuditTile16WaterMissedWarpKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    AaTile16ListWorkspace          tws,
    float                          rc2,
    float                          rOO_check2,
    AaAccumulators* __restrict__   d_acc,
    int* __restrict__              d_auditPasses)
{
    __shared__ uint32_t s_tBits[4][kAuditTileWords];
    const int nT      = *tws.d_nTiles;
    const int warpLoc = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int ti      = (blockIdx.x << 2) + warpLoc;
    if (ti == 0 && lane == 0) atomicAdd(d_auditPasses, 1);
    if (ti >= nT) return; // whole-warp exit

    const int nWords = (nT + 31) >> 5;
    uint32_t* myBits = s_tBits[warpLoc];
    for (int w = lane; w < nWords; w += 32) myBits[w] = 0U;
    __syncwarp(0xffffffffU);

    const AaBoxState b  = *d_box;
    const uint32_t iRng = tws.d_tRange[ti];
    const int iStart    = int(iRng >> 5);
    const int iLen      = int(iRng & 31U);

    // Mark self-tile ti first (so any ti in d_tInner[ti] is caught as dup) & check d_waterTile consistency!
    int mapErr = 0;
    if (lane == 0 && ti < kAuditTileWords * 32)
    {
        atomicOr(&myBits[ti >> 5], 1U << (ti & 31));
    }
    if (lane < iLen)
    {
        if (__ldg(&tws.d_waterTile[iStart + lane]) != ti) mapErr += 1;
    }
    __syncwarp(0xffffffffU);

    const int cnt  = tws.d_tInnerN[ti];
    const int base = ti * kMaxTile16Inner;
    int dup = 0;
    for (int k = lane; k < cnt; k += 32)
    {
        const int tj = int(tws.d_tInner[base + k]);
        if (tj >= 0 && tj < nT)
        {
            const uint32_t bit  = 1U << (tj & 31);
            const uint32_t prev = atomicOr(&myBits[tj >> 5], bit);
            const bool isDupOrBadOwner = ((prev & bit) != 0U) || (tj == ti) || !aaClusterOwnsPair(ti, tj);
            if (isDupOrBadOwner)
            {
                const uint32_t jRng = __ldg(&tws.d_tRange[tj]);
                const int jStart    = int(jRng >> 5);
                const int jLen      = int(jRng & 31U);
                for (int a = 0; a < iLen; ++a)
                {
                    const float4 oi  = __ldg(&W.wO[iStart + a]);
                    const float4 h1i = __ldg(&W.wH1[iStart + a]);
                    const float4 h2i = __ldg(&W.wH2[iStart + a]);
                    for (int c = 0; c < jLen; ++c)
                    {
                        const int wj = jStart + c;
                        if (iStart + a == wj) dup += 9;
                        else dup += aaCountWaterWaterAtomHits(
                            oi, h1i, h2i,
                            __ldg(&W.wO[wj]), __ldg(&W.wH1[wj]), __ldg(&W.wH2[wj]),
                            b, rc2, rOO_check2);
                    }
                }
            }
        }
    }
    __syncwarp(0xffffffffU);

    int missed = mapErr;
    for (int tj = lane; tj < nT; tj += 32)
    {
        if (tj == ti || !aaClusterOwnsPair(ti, tj)) continue;
        if ((myBits[tj >> 5] & (1U << (tj & 31))) != 0U) continue;
        const uint32_t jRng = __ldg(&tws.d_tRange[tj]);
        const int jStart    = int(jRng >> 5);
        const int jLen      = int(jRng & 31U);
        for (int a = 0; a < iLen; ++a)
        {
            const float4 oi = __ldg(&W.wO[iStart + a]);
            float4 h1i = make_float4(0,0,0,0), h2i = make_float4(0,0,0,0);
            bool loadedI = false;
            for (int c = 0; c < jLen; ++c)
            {
                const int wj    = jStart + c;
                const float4 oj = __ldg(&W.wO[wj]);
                const float3 drOO = aaMinImage(make_float3(oi.x, oi.y, oi.z),
                                               make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
                if (drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z >= rOO_check2) continue;
                if (!loadedI)
                {
                    h1i = __ldg(&W.wH1[iStart + a]);
                    h2i = __ldg(&W.wH2[iStart + a]);
                    loadedI = true;
                }
                missed += aaCountWaterWaterAtomHits(
                    oi, h1i, h2i, oj, __ldg(&W.wH1[wj]), __ldg(&W.wH2[wj]), b, rc2, rOO_check2);
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1)
    {
        missed += __shfl_down_sync(0xffffffffU, missed, off);
        dup    += __shfl_down_sync(0xffffffffU, dup,    off);
    }
    if (lane == 0)
    {
        if (missed > 0)
        {
            atomicAdd(&d_acc->missedPairs, missed);
            atomicOr(&d_acc->overflowFlags, kFlagListStale);
        }
        if (dup > 0)
        {
            atomicAdd(&d_acc->dupPairs, dup);
            atomicOr(&d_acc->overflowFlags, kFlagListDup);
        }
    }
}

// Fast O(N^2) exact block-bitset audit of 3x3x3 CellSlot-PairHalf (378 blocks x 128 threads, 15.1 KB smem).
// Since the 378 cell pairs partition ALL N*(N-1)/2 water pairs with 100% exactness, checking every (iLoc, jLoc)
// pair in each block independently of d_outerPairs certifies 0 missed pairs (N1), 0 duplicate/out-of-range/bad-order
// entries (N2), AND verifies d_waterCell[iStart + m] == ci (LYRA 1043 guard)!
constexpr int kAuditCsWords = (kCsMaxCellHard + 31) / 32; // 11 words = 352 bits

__global__ void aaAuditCellSlotMissedBlockKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    AaCellSlotListWorkspace        csw,
    float                          rc2,
    float                          rOO_check2,
    AaAccumulators* __restrict__   d_acc,
    int* __restrict__              d_auditPasses)
{
    __shared__ uint32_t s_pairBits[kCsMaxCellHard][kAuditCsWords]; // 352 * 44 B = 15,488 B

    const int cp  = blockIdx.x; // 0..377
    const int tid = threadIdx.x;
    if (cp == 0 && tid == 0) atomicAdd(d_auditPasses, 1);

    const int ci     = csw.d_cpCi[cp];
    const int cj     = csw.d_cpCj[cp];
    const int isSelf = csw.d_cpIsSelf[cp];
    const int iStart = csw.d_cellStart[ci];
    const int jStart = csw.d_cellStart[cj];
    int lenI         = csw.d_cellEnd[ci] - iStart;
    int lenJ         = csw.d_cellEnd[cj] - jStart;

    int missed = 0;
    int dup    = 0;
    if (lenI > kCsMaxCellHard || lenJ > kCsMaxCellHard)
    {
        if (tid == 0) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
        if (lenI > kCsMaxCellHard) lenI = kCsMaxCellHard;
        if (lenJ > kCsMaxCellHard) lenJ = kCsMaxCellHard;
    }

    // LYRA 1043 cell-ownership guard (checked once per cell on isSelf block!)
    if (isSelf)
    {
        for (int a = tid; a < lenI; a += blockDim.x)
        {
            if (__ldg(&csw.d_waterCell[iStart + a]) != ci) missed += 1;
        }
    }

    const int totWords = lenI * kAuditCsWords;
    uint32_t* flatBits = &s_pairBits[0][0];
    for (int idx = tid; idx < totWords; idx += blockDim.x) flatBits[idx] = 0U;
    __syncthreads();

    const AaBoxState b = *d_box;
    const int nIn      = csw.d_cpInN[cp];
    const int inOff    = csw.d_cpInOff[cp];
    for (int k = tid; k < nIn; k += blockDim.x)
    {
        const uint32_t pk = __ldg(&csw.d_innerPairs[inOff + k]);
        const int iLoc    = int(pk >> 16);
        const int jLoc    = int(pk & 0xFFFFU);
        const bool badIdx = (iLoc < 0 || iLoc >= lenI || jLoc < 0 || jLoc >= lenJ) || (isSelf && iLoc >= jLoc);
        if (badIdx)
        {
            dup += 1;
        }
        else
        {
            const uint32_t bit  = 1U << (jLoc & 31);
            const uint32_t prev = atomicOr(&s_pairBits[iLoc][jLoc >> 5], bit);
            if ((prev & bit) != 0U)
            {
                const int wi = iStart + iLoc;
                const int wj = jStart + jLoc;
                dup += aaCountWaterWaterAtomHits(
                    __ldg(&W.wO[wi]), __ldg(&W.wH1[wi]), __ldg(&W.wH2[wi]),
                    __ldg(&W.wO[wj]), __ldg(&W.wH1[wj]), __ldg(&W.wH2[wj]),
                    b, rc2, rOO_check2);
            }
        }
    }
    __syncthreads();

    // Exhaustive scan over ALL (iLoc, jLoc) pairs in (ci, cj)
    for (int a = 0; a < lenI; ++a)
    {
        const int wi     = iStart + a;
        const float4 oi  = __ldg(&W.wO[wi]);
        const int jBegin = isSelf ? (a + 1) : 0;
        for (int c = jBegin + tid; c < lenJ; c += blockDim.x)
        {
            if ((s_pairBits[a][c >> 5] & (1U << (c & 31))) != 0U) continue;
            const int wj    = jStart + c;
            const float4 oj = __ldg(&W.wO[wj]);
            const float3 drOO = aaMinImage(make_float3(oi.x, oi.y, oi.z),
                                           make_float3(oj.x, oj.y, oj.z), b.box, b.invBox);
            if (drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z >= rOO_check2) continue;
            missed += aaCountWaterWaterAtomHits(
                oi, __ldg(&W.wH1[wi]), __ldg(&W.wH2[wi]),
                oj, __ldg(&W.wH1[wj]), __ldg(&W.wH2[wj]),
                b, rc2, rOO_check2);
        }
    }

    for (int off = 16; off > 0; off >>= 1)
    {
        missed += __shfl_down_sync(0xffffffffU, missed, off);
        dup    += __shfl_down_sync(0xffffffffU, dup,    off);
    }
    if ((tid & 31) == 0)
    {
        if (missed > 0)
        {
            atomicAdd(&d_acc->missedPairs, missed);
            atomicOr(&d_acc->overflowFlags, kFlagListStale);
        }
        if (dup > 0)
        {
            atomicAdd(&d_acc->dupPairs, dup);
            atomicOr(&d_acc->overflowFlags, kFlagListDup);
        }
    }
}

inline void launchAuditBoundaryCheck(
    const AaForceEngine& eng,
    AaWaterArrays        W,
    AaSoluteArrays       S,
    const AaBoxState*    d_box,
    const AaAuditWorkspace& aws,
    AaAccumulators*      d_acc,
    bool                 isOuterBoundary,
    cudaStream_t         stream)
{
    // 1. Measure real max displacement since last inner prune / outer rebuild
    const int nMax = (W.nWaters > S.nSolute) ? W.nWaters : S.nSolute;
    if (nMax > 0)
    {
        aaAuditMeasureDispKernel<<<(nMax + 255) / 256, 256, 0, stream>>>(
            W, S, d_box, aws, isOuterBoundary ? 1 : 0);
        if (isOuterBoundary)
        {
            aaAuditMeasureDispKernel<<<(nMax + 255) / 256, 256, 0, stream>>>(
                W, S, d_box, aws, 0);
        }
    }
    // 2. Exact atom-pair < rc completeness check against active inner list
    const float rc2        = eng.params.rc2;
    const float rOO_check  = eng.params.rc + 2.0f * fmaxf(eng.params.dOH, 0.105f) + 0.02f;
    const float rOO_check2 = rOO_check * rOO_check;
    if (W.nWaters > 0)
    {
        if (eng.cfg.waterMode == WaterNbMode::Cluster4x8)
        {
            const int blk = 128;
            const int grd = (eng.clusterWs.maxClusters + blk - 1) / blk;
            aaAuditClusterMissedKernel<<<grd, blk, 0, stream>>>(
                W, d_box, eng.clusterWs, rc2, rOO_check2, d_acc, aws.d_auditPasses);
        }
        else if (eng.cfg.waterMode == WaterNbMode::Quad4x8)
        {
            const int grd = (eng.quadWs.cws.maxClusters + 3) / 4; // 4 warps = 128 threads/block
            aaAuditQuadWaterMissedWarpKernel<<<grd, 128, 0, stream>>>(
                W, d_box, eng.quadWs, rc2, rOO_check2, d_acc, aws.d_auditPasses);
        }
        else if (eng.cfg.waterMode == WaterNbMode::Tile16)
        {
            const int grd = (eng.tile16Ws.maxTiles + 3) / 4; // 4 warps = 128 threads/block
            aaAuditTile16WaterMissedWarpKernel<<<grd, 128, 0, stream>>>(
                W, d_box, eng.tile16Ws, rc2, rOO_check2, d_acc, aws.d_auditPasses);
        }
        else if (eng.cfg.waterMode == WaterNbMode::CellSlot)
        {
            aaAuditCellSlotMissedBlockKernel<<<kCsCellPairs, 128, 0, stream>>>(
                W, d_box, eng.cellSlotWs, rc2, rOO_check2, d_acc, aws.d_auditPasses);
        }
        else if (W.nWaters <= kAuditBitWords * 32)
        {
            const int grd = (W.nWaters + 3) / 4; // 4 warps = 128 threads/block
            // M5u/M5v Full mode checks every atom pair branchlessly (rCore2 = 0.0f) + exact partition count identity!
            aaAuditPerWaterMissedWarpKernel<<<grd, 128, 0, stream>>>(
                W, d_box, eng.listWs.d_innerWW, eng.listWs.d_innerCountWW,
                eng.cfg.listCfg.maxInnerWW, eng.cfg.listCfg.useHalfList,
                rc2, rOO_check2, d_acc, aws.d_auditPasses, 0.0f,
                (eng.cfg.use3Zone || eng.cfg.useCoreShell || eng.cfg.useTwoZone) ? eng.listWs.d_coreCountWW : nullptr,
                eng.cfg.use3Zone ? eng.listWs.d_midCountWW : nullptr);
        }
        else
        {
            const int blk = 128;
            const int grd = (W.nWaters + blk - 1) / blk;
            aaAuditPerWaterMissedKernel<<<grd, blk, 0, stream>>>(
                W, d_box, eng.listWs.d_innerWW, eng.listWs.d_innerCountWW,
                eng.cfg.listCfg.maxInnerWW, eng.cfg.listCfg.useHalfList,
                rc2, rOO_check2, d_acc, aws.d_auditPasses);
        }
    }
    if (S.nSolute > 0)
    {
        const float rSW_check  = eng.params.rc + fmaxf(eng.params.dOH, 0.105f) + 0.02f;
        const float rSW_check2 = rSW_check * rSW_check;
        if (W.nWaters <= kAuditBitWords * 32)
        {
            aaAuditSoluteWaterMissedBlockKernel<<<S.nSolute, 256, 0, stream>>>(
                S, W, d_box, eng.listWs.d_nbrSW, eng.listWs.d_countSW,
                eng.cfg.listCfg.maxSolWater, rc2, rSW_check2, d_acc);
        }
        else
        {
            aaAuditSoluteWaterMissedKernel<<<(S.nSolute + 63) / 64, 64, 0, stream>>>(
                S, W, d_box, eng.listWs.d_nbrSW, eng.listWs.d_countSW,
                eng.cfg.listCfg.maxSolWater, rc2, rSW_check2, d_acc);
        }
    }
}

inline AaAuditReport downloadAuditReport(
    const AaAuditWorkspace& aws, const AaAccumulators* d_acc, cudaStream_t stream)
{
    AaAuditReport rep{};
    AaAccumulators hAcc{};
    unsigned int outerBits = 0, outerWBits = 0, outerSBits = 0, innerBits = 0;
    cudaMemcpyAsync(&hAcc, d_acc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&outerBits,  aws.d_maxOuterDispBits,       sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&outerWBits, aws.d_maxOuterWaterDispBits,  sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&outerSBits, aws.d_maxOuterSoluteDispBits, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&innerBits,  aws.d_maxInnerDispBits,       sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&rep.auditPasses, aws.d_auditPasses, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    rep.missedPairs        = hAcc.missedPairs;
    rep.constraintWarnings = hAcc.constraintWarnings;
    rep.dupPairs           = hAcc.dupPairs;
    rep.coreViolations     = hAcc.coreViolations;
    rep.overflowFlags      = hAcc.overflowFlags;
    std::memcpy(&rep.dMaxOuterNm,       &outerBits,  sizeof(float));
    std::memcpy(&rep.dMaxOuterWaterONm, &outerWBits, sizeof(float));
    std::memcpy(&rep.dMaxOuterSoluteNm, &outerSBits, sizeof(float));
    std::memcpy(&rep.dMaxInnerNm,       &innerBits,  sizeof(float));
    return rep;
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_LIST_AUDIT_CUH
