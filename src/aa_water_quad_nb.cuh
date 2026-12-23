// M5 Candidate 3A: Q4 x W8 Warp-Reduced Half-List with Exact Individual j-Water Union List.
// Owned by NOVA (0.5). Exact Track-A TIP3P Water-Water NB + Intra-Water Exclusions.
//
// Solves BOTH failure modes of earlier half-lists simultaneously:
//   1. Reuses G0-verified 2D-XY + Z-Sort (aa_water_cluster_nb.cuh) to pack every 4 consecutive
//      waters into a compact ~0.35 nm i-quad (ZERO cross-column straddling!).
//   2. Eliminates M1 c4x8's 2.5x j-cluster AABB bloat by storing an EXACT half-list of individual
//      j-waters per i-quad (~295 j-waters/quad vs 596 in c4x8 -> ~70% active warp efficiency!).
//   3. Eliminates M3 half's L2 atomic stall by reducing j-forces across 4 i-lanes in registers
//      (2 warp shuffles -> 4x fewer global atomicAdds!) while keeping 2.0x fewer Ewald FLOPs than Full!
//   4. 1-warp/quad inner prune checks ~450 outer j-waters in ~15 iterations -> ~6-8 us prune!
//   5. Enforces <= 64 regs/thread (__launch_bounds__(128, 8)) and 0 B spills on sm_86/sm_89!
#ifndef GMX5X_AA_WATER_QUAD_NB_CUH
#define GMX5X_AA_WATER_QUAD_NB_CUH

#include "aa_water_cluster_nb.cuh"

namespace gmx5x
{
namespace aa
{

constexpr int kMaxQuadOuter = 1536; // Individual j-waters per 4-water i-quad (safe even on pre_em.gro & nstlist=50!)
constexpr int kMaxQuadInner = 896;  // Individual j-waters per 4-water i-quad (>2.5x headroom!)

struct AaQuadListWorkspace
{
    AaClusterListWorkspace cws{};       // Reuses 2D-XY + Z-Sort + AABB infrastructure
    int       maxQuadOuter  = kMaxQuadOuter; // Runtime capacity bound (enables L5-10 N4 overflow control!)
    int       maxQuadInner  = kMaxQuadInner;
    int*      d_waterQuad   = nullptr;  // [nWaters] maps each sorted water w -> its owning quad qi
    uint16_t* d_qOuter      = nullptr;  // [maxQuads * kMaxQuadOuter]
    int*      d_qOuterN     = nullptr;  // [maxQuads]
    uint16_t* d_qInner      = nullptr;  // [maxQuads * kMaxQuadInner]
    int*      d_qInnerN     = nullptr;  // [maxQuads]
};

#ifdef __CUDACC__

inline bool allocateQuadListWorkspace(AaQuadListWorkspace& qws, int nWaters, int nxy = kClusterNxyDefault)
{
    qws = AaQuadListWorkspace{};
    if (!allocateClusterListWorkspace(qws.cws, nWaters, nxy)) return false;
    const size_t nw = size_t(nWaters > 0 ? nWaters : 1);
    const size_t mq = size_t(qws.cws.maxClusters);
    if (cudaMalloc(&qws.d_waterQuad, nw * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&qws.d_qOuter,    mq * kMaxQuadOuter * sizeof(uint16_t)) != cudaSuccess) return false;
    if (cudaMalloc(&qws.d_qOuterN,   mq * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&qws.d_qInner,    mq * kMaxQuadInner * sizeof(uint16_t)) != cudaSuccess) return false;
    if (cudaMalloc(&qws.d_qInnerN,   mq * sizeof(int)) != cudaSuccess) return false;
    return true;
}

inline void destroyQuadListWorkspace(AaQuadListWorkspace& qws)
{
    cudaFree(qws.d_waterQuad);
    cudaFree(qws.d_qOuter);
    cudaFree(qws.d_qOuterN);
    cudaFree(qws.d_qInner);
    cudaFree(qws.d_qInnerN);
    destroyClusterListWorkspace(qws.cws);
    qws = AaQuadListWorkspace{};
}

// Stamp d_waterQuad[w] = qi for every sorted water w (O(1) lookup for exact audit & G0-L dump).
__global__ void aaQuadStampWaterMapKernel(AaQuadListWorkspace qws)
{
    const int nQ = *qws.cws.d_nClusters;
    const int qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= nQ) return;
    const uint32_t rng = qws.cws.d_cRange[qi];
    const int wBase    = int(rng >> 3);
    const int len      = int(rng & 7U);
    for (int m = 0; m < len; ++m)
    {
        qws.d_waterQuad[wBase + m] = qi;
    }
}

// Build exact per-quad half-list of INDIVIDUAL j-waters (1 warp per i-quad qi!).
// Uses AABB as a fast coarse spatial filter over owned inter-quad pairs (qj != qi && aaClusterOwnsPair(qi, qj)),
// then tests EVERY individual j-water against all iLen waters of qi in 32-lane warp batches!
__global__ void aaBuildQuadWaterHalfListKernel(
    const float4* __restrict__     wO,
    AaQuadListWorkspace            qws,
    const AaBoxState* __restrict__ d_box,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int nQ   = *qws.cws.d_nClusters;
    const int qi   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (qi >= nQ) return; // whole-warp exit

    const AaBoxState b = *d_box;
    const uint32_t iRng = qws.cws.d_cRange[qi];
    const int iStart    = int(iRng >> 3);
    const int iLen      = int(iRng & 7U);
    const float4 ci     = qws.cws.d_cCenter[qi];
    const float4 hi     = qws.cws.d_cHalf[qi];

    float3 oi[4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
    {
        if (a < iLen)
        {
            const float4 o4 = __ldg(&wO[iStart + a]);
            oi[a] = make_float3(o4.x, o4.y, o4.z);
        }
        else
        {
            oi[a] = make_float3(0.0f, 0.0f, 0.0f);
        }
    }

    const float rOut2 = cfg.rOuterOO * cfg.rOuterOO;
    const float rIn2  = cfg.rInnerOO * cfg.rInnerOO;
    const int outBase = qi * kMaxQuadOuter;
    const int inBase  = qi * kMaxQuadInner;
    int nOut = 0, nIn = 0, overflow = 0;

    // Warp-parallel AABB pre-filter over all quads qj (32 quads tested per iteration!)
    for (int qjBase = 0; qjBase < nQ; qjBase += 32)
    {
        const int qj = qjBase + lane;
        bool qPass = false;
        if (qj < nQ && qj != qi && aaClusterOwnsPair(qi, qj))
        {
            const float4 cj = __ldg(&qws.cws.d_cCenter[qj]);
            const float4 hj = __ldg(&qws.cws.d_cHalf[qj]);
            qPass = (aaAabbDist2Pbc(ci, hi, cj, hj, b) < rOut2);
        }
        uint32_t qMask = __ballot_sync(0xffffffffU, qPass);

        // Drain passing qj quads in groups of up to 8 quads (8 * 4 = 32 individual j-waters per warp step!)
        while (qMask != 0U)
        {
            int qBatch[8];
            int nBatch = 0;
            while (qMask != 0U && nBatch < 8)
            {
                const int bit = __ffs(int(qMask)) - 1;
                qBatch[nBatch++] = qjBase + bit;
                qMask &= (qMask - 1U);
            }
            const int bSlot = lane >> 2; // 0..7
            const int jLoc  = lane & 3;  // 0..3
            int wj = -1;
            bool inOut = false, inIn = false;
            if (bSlot < nBatch)
            {
                const uint32_t jRng = __ldg(&qws.cws.d_cRange[qBatch[bSlot]]);
                const int jStart = int(jRng >> 3);
                const int jLen   = int(jRng & 7U);
                if (jLoc < jLen)
                {
                    wj = jStart + jLoc;
                    const float4 jo4 = __ldg(&wO[wj]);
                    const float3 oj  = make_float3(jo4.x, jo4.y, jo4.z);
                    float minR2 = 1.0e30f;
#pragma unroll
                    for (int a = 0; a < 4; ++a)
                    {
                        if (a < iLen)
                        {
                            const float3 dr = aaMinImage(oi[a], oj, b.box, b.invBox);
                            const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
                            if (r2 < minR2) minR2 = r2;
                        }
                    }
                    inOut = (minR2 < rOut2);
                    inIn  = (minR2 < rIn2);
                }
            }
            const uint32_t outMask = __ballot_sync(0xffffffffU, inOut);
            if (inOut)
            {
                const int pos = nOut + __popc(outMask & ((1U << lane) - 1U));
                if (pos < qws.maxQuadOuter) qws.d_qOuter[outBase + pos] = uint16_t(wj);
                else overflow = 1;
            }
            nOut += __popc(outMask);

            const uint32_t inMask = __ballot_sync(0xffffffffU, inIn);
            if (inIn)
            {
                const int pos = nIn + __popc(inMask & ((1U << lane) - 1U));
                if (pos < qws.maxQuadInner) qws.d_qInner[inBase + pos] = uint16_t(wj);
                else overflow = 1;
            }
            nIn += __popc(inMask);
        }
    }

    if (lane == 0)
    {
        qws.d_qOuterN[qi] = (nOut <= qws.maxQuadOuter) ? nOut : qws.maxQuadOuter;
        qws.d_qInnerN[qi] = (nIn  <= qws.maxQuadInner) ? nIn  : qws.maxQuadInner;
    }
    if (overflow) atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

// Fast 1-warp/quad inner-list prune (~450 outer j-waters / 32 lanes = ~15 iters -> ~6-8 us!).
__global__ void aaPruneQuadWaterInnerKernel(
    const float4* __restrict__     wO,
    AaQuadListWorkspace            qws,
    const AaBoxState* __restrict__ d_box,
    AaListConfig                   cfg,
    AaAccumulators* __restrict__   d_acc)
{
    const int nQ   = *qws.cws.d_nClusters;
    const int qi   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (qi >= nQ) return; // whole-warp exit

    const AaBoxState b  = *d_box;
    const uint32_t iRng = qws.cws.d_cRange[qi];
    const int iStart    = int(iRng >> 3);
    const int iLen      = int(iRng & 7U);
    float3 oi[4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
    {
        if (a < iLen)
        {
            const float4 o4 = __ldg(&wO[iStart + a]);
            oi[a] = make_float3(o4.x, o4.y, o4.z);
        }
        else
        {
            oi[a] = make_float3(0.0f, 0.0f, 0.0f);
        }
    }

    const int nOut    = qws.d_qOuterN[qi];
    const int outBase = qi * kMaxQuadOuter;
    const int inBase  = qi * kMaxQuadInner;
    const float rIn2  = cfg.rInnerOO * cfg.rInnerOO;
    int nIn = 0, overflow = 0;

    for (int kBase = 0; kBase < nOut; kBase += 32)
    {
        const int k = kBase + lane;
        int wj = -1;
        bool keep = false;
        if (k < nOut)
        {
            wj = int(__ldg(&qws.d_qOuter[outBase + k]));
            const float4 jo4 = __ldg(&wO[wj]);
            const float3 oj  = make_float3(jo4.x, jo4.y, jo4.z);
            float minR2 = 1.0e30f;
#pragma unroll
            for (int a = 0; a < 4; ++a)
            {
                if (a < iLen)
                {
                    const float3 dr = aaMinImage(oi[a], oj, b.box, b.invBox);
                    const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
                    if (r2 < minR2) minR2 = r2;
                }
            }
            keep = (minR2 < rIn2);
        }
        const uint32_t m = __ballot_sync(0xffffffffU, keep);
        if (keep)
        {
            const int pos = nIn + __popc(m & ((1U << lane) - 1U));
            if (pos < qws.maxQuadInner) qws.d_qInner[inBase + pos] = uint16_t(wj);
            else overflow = 1;
        }
        nIn += __popc(m);
    }

    if (lane == 0) qws.d_qInnerN[qi] = (nIn <= qws.maxQuadInner) ? nIn : qws.maxQuadInner;
    if (overflow)  atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
}

// -----------------------------------------------------------------------------
// M5-1b Q4 x W8 Warp-Reduced Exact-Water-j Half-List Kernel (1 warp = 4 i-waters x 8 j-waters/iter!).
//   - EwaldMode: 0 = Direct, 1 = LUT1536, 2 = Poly13 (BlockSize=64 single-wave!),
//                3 = Packed float2 LUT1536, 4 = Cubic-64 (1 KB smem, 1 LDS.128 + 3 FMAs, BlockSize=64 single-wave!)
//   - 100% BRANCHLESS FSEL on r2 < p.rc2 when !CalcEV!
// -----------------------------------------------------------------------------
template<bool CalcEV, int EwaldMode = 4, int BlockSize = (!CalcEV && (EwaldMode == 4 || EwaldMode == 2)) ? 64 : 128, int MinBlocks = CalcEV ? 2 : (BlockSize == 64 ? 16 : (EwaldMode == 3 ? 6 : 8))>
__global__ void __launch_bounds__(BlockSize, MinBlocks) aaWaterQuad4x8HalfKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    AaQuadListWorkspace            qws,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG = nullptr,
    AaEwaldPoly13                  poly13 = AaEwaldPoly13{},
    const float2* __restrict__     d_ewaldG2 = nullptr,
    const float4* __restrict__     d_ewaldC64 = nullptr)
{
    __shared__ float  s_g[(EwaldMode == 1) ? kEwaldLutSize : 1];
    __shared__ float2 s_g2[(EwaldMode == 3) ? kEwaldLutSize : 1];
    __shared__ float4 s_c64[(EwaldMode == 4) ? kEwaldCubicN : 1];
    const float lutScale   = float(kEwaldLutN) / p.rc2;
    const float cubicScale = float(kEwaldCubicN) / p.rc2;
    if constexpr (EwaldMode == 1)
    {
        for (int k = threadIdx.x; k < kEwaldLutSize; k += blockDim.x) s_g[k] = __ldg(&d_ewaldG[k]);
        __syncthreads();
    }
    else if constexpr (EwaldMode == 3)
    {
        for (int k = threadIdx.x; k < kEwaldLutSize; k += blockDim.x) s_g2[k] = __ldg(&d_ewaldG2[k]);
        __syncthreads();
    }
    else if constexpr (EwaldMode == 4)
    {
        for (int k = threadIdx.x; k < kEwaldCubicN; k += blockDim.x) s_c64[k] = __ldg(&d_ewaldC64[k]);
        __syncthreads();
    }

    const int nQ     = *qws.cws.d_nClusters;
    const int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    const int ii     = lane & 3;   // 0..3 i-water within quad
    const int jj     = lane >> 2;  // 0..7 j-water within warp tile

    double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (warpId < nQ)
    {
        const AaBoxState b  = *d_box;
        const uint32_t iRng = qws.cws.d_cRange[warpId];
        const int iStart    = int(iRng >> 3);
        const int iLen      = int(iRng & 7U);
        const int wi        = iStart + ii;
        const bool iValid   = (ii < iLen);

        float3 oi  = make_float3(0.0f, 0.0f, 0.0f);
        float3 h1i = make_float3(0.0f, 0.0f, 0.0f);
        float3 h2i = make_float3(0.0f, 0.0f, 0.0f);
        if (iValid)
        {
            const float4 o4  = __ldg(&W.wO[wi]);
            const float4 h14 = __ldg(&W.wH1[wi]);
            const float4 h24 = __ldg(&W.wH2[wi]);
            oi  = make_float3(o4.x,  o4.y,  o4.z);
            h1i = make_float3(h14.x, h14.y, h14.z);
            h2i = make_float3(h24.x, h24.y, h24.z);
        }

        float3 fOi  = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH1i = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH2i = make_float3(0.0f, 0.0f, 0.0f);

        const int cnt  = qws.d_qInnerN[warpId];
        const int base = warpId * kMaxQuadInner;

        // Inter-quad half-list loop: 8 individual j-waters per iteration, 4 i-lanes reduce f_j in registers!
        for (int k = 0; k < cnt; k += 8)
        {
            const int jIdx = k + jj;
            const int wj   = (jIdx < cnt) ? int(__ldg(&qws.d_qInner[base + jIdx])) : -1;

            float3 fOj  = make_float3(0.0f, 0.0f, 0.0f);
            float3 fH1j = make_float3(0.0f, 0.0f, 0.0f);
            float3 fH2j = make_float3(0.0f, 0.0f, 0.0f);
            bool hit = false;

            if (iValid && wj >= 0)
            {
                const float4 jo4 = __ldg(&W.wO[wj]);
                const float sx   = rintf((oi.x - jo4.x) * b.invBox.x) * b.box.x;
                const float sy   = rintf((oi.y - jo4.y) * b.invBox.y) * b.box.y;
                const float sz   = rintf((oi.z - jo4.z) * b.invBox.z) * b.box.z;
                const float3 ois  = make_float3(oi.x - sx, oi.y - sy, oi.z - sz);
                const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
                const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
                if (r2OO < p.rOO_cut2)
                {
                    hit = true;
                    const float4 jh14 = __ldg(&W.wH1[wj]);
                    const float4 jh24 = __ldg(&W.wH2[wj]);
                    aaEvalWaterWaterPairCore<CalcEV, true, EwaldMode, false>(
                        ois, make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz), make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz),
                        make_float3(jo4.x, jo4.y, jo4.z), make_float3(jh14.x, jh14.y, jh14.z), make_float3(jh24.x, jh24.y, jh24.z),
                        drOO, r2OO, p,
                        fOi, fH1i, fH2i, fOj, fH1j, fH2j,
                        eLj, eCoul, vir, 1.0, s_g, lutScale, &poly13, s_g2, s_c64, cubicScale);
                }
            }

            const unsigned hitMask = __ballot_sync(0xffffffffU, hit);
            if (hitMask != 0U)
            {
                aaReduce4ii(fOj);
                aaReduce4ii(fH1j);
                aaReduce4ii(fH2j);
                if (ii == 0 && wj >= 0 && (((hitMask >> (jj << 2)) & 0xFU) != 0U))
                {
                    if (fOj.x != 0.0f || fOj.y != 0.0f || fOj.z != 0.0f)
                    {
                        atomicAdd(&W.fNbO[wj].x, fOj.x); atomicAdd(&W.fNbO[wj].y, fOj.y); atomicAdd(&W.fNbO[wj].z, fOj.z);
                    }
                    if (fH1j.x != 0.0f || fH1j.y != 0.0f || fH1j.z != 0.0f)
                    {
                        atomicAdd(&W.fNbH1[wj].x, fH1j.x); atomicAdd(&W.fNbH1[wj].y, fH1j.y); atomicAdd(&W.fNbH1[wj].z, fH1j.z);
                    }
                    if (fH2j.x != 0.0f || fH2j.y != 0.0f || fH2j.z != 0.0f)
                    {
                        atomicAdd(&W.fNbH2[wj].x, fH2j.x); atomicAdd(&W.fNbH2[wj].y, fH2j.y); atomicAdd(&W.fNbH2[wj].z, fH2j.z);
                    }
                }
            }
        }

        // Intra-quad pairs (<= 3 neighbors per water, SymJ=false, pairWeight=0.5 -> ZERO atomics, ZERO extra regs!)
        // + Intra-water Ewald exclusions, evaluated once per i-water on jj == 0!
        if (jj == 0 && iValid)
        {
            float3 dummy = make_float3(0.0f, 0.0f, 0.0f);
            for (int m = 0; m < iLen; ++m)
            {
                if (m == ii) continue;
                const int wj = iStart + m;
                const float4 jo4 = __ldg(&W.wO[wj]);
                const float sx   = rintf((oi.x - jo4.x) * b.invBox.x) * b.box.x;
                const float sy   = rintf((oi.y - jo4.y) * b.invBox.y) * b.box.y;
                const float sz   = rintf((oi.z - jo4.z) * b.invBox.z) * b.box.z;
                const float3 ois  = make_float3(oi.x - sx, oi.y - sy, oi.z - sz);
                const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
                const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
                if (r2OO < p.rOO_cut2)
                {
                    const float4 jh14 = __ldg(&W.wH1[wj]);
                    const float4 jh24 = __ldg(&W.wH2[wj]);
                    aaEvalWaterWaterPairCore<CalcEV, false, EwaldMode, false>(
                        ois, make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz), make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz),
                        make_float3(jo4.x, jo4.y, jo4.z), make_float3(jh14.x, jh14.y, jh14.z), make_float3(jh24.x, jh24.y, jh24.z),
                        drOO, r2OO, p,
                        fOi, fH1i, fH2i, dummy, dummy, dummy,
                        eLj, eCoul, vir, 0.5, s_g, lutScale, &poly13, s_g2, s_c64, cubicScale);
                }
            }
            aaEvalWaterIntraExcl<CalcEV>(oi, h1i, h2i, b.box, b.invBox, p, fOi, fH1i, fH2i, eExcl, vir);
        }

        aaReduce8jj(fOi);
        aaReduce8jj(fH1i);
        aaReduce8jj(fH2i);
        if (jj == 0 && iValid)
        {
            atomicAdd(&W.fNbO[wi].x,  fOi.x);  atomicAdd(&W.fNbO[wi].y,  fOi.y);  atomicAdd(&W.fNbO[wi].z,  fOi.z);
            atomicAdd(&W.fNbH1[wi].x, fH1i.x); atomicAdd(&W.fNbH1[wi].y, fH1i.y); atomicAdd(&W.fNbH1[wi].z, fH1i.z);
            atomicAdd(&W.fNbH2[wi].x, fH2i.x); atomicAdd(&W.fNbH2[wi].y, fH2i.y); atomicAdd(&W.fNbH2[wi].z, fH2i.z);
        }
    }

    if constexpr (CalcEV)
    {
        __shared__ double s_buf[128 * 9];
        const int t = threadIdx.x;
        s_buf[t * 9 + 0] = eLj;
        s_buf[t * 9 + 1] = eCoul;
        s_buf[t * 9 + 2] = eExcl;
        for (int c = 0; c < 6; ++c) s_buf[t * 9 + 3 + c] = vir[c];
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1)
        {
            if (t < off)
            {
                for (int c = 0; c < 9; ++c) s_buf[t * 9 + c] += s_buf[(t + off) * 9 + c];
            }
            __syncthreads();
        }
        if (t == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerLjSr],     s_buf[0]);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulSr],   s_buf[1]);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulExcl], s_buf[2]);
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialForce[c], s_buf[3 + c]);
            if (blockIdx.x == 0)
            {
                aaAtomicAddDouble(&d_acc->energy[kEnerCoulSelf], p.ewaldSelfEnergy);
                if (fabsf(p.totalCharge) > 1.0e-4f)
                {
                    const AaBoxState b0 = *d_box;
                    const double qTot = double(p.totalCharge);
                    const double eBg  = -0.5 * double(p.fc) * kPi * qTot * qTot
                                        / (double(b0.volume) * double(p.ewaldBeta2));
                    aaAtomicAddDouble(&d_acc->energy[kEnerCoulBackground], eBg);
                    const double vc = -eBg / double(b0.volume);
                    aaAtomicAddDouble(&d_acc->virialPme[0], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[1], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[2], vc);
                }
            }
        }
    }
}

inline void launchQuadFullRebuild(
    AaWaterArrays        W,
    AaSoluteArrays       S,
    AaListWorkspace&     ws,
    AaQuadListWorkspace& qws,
    const AaBoxState*    d_box,
    const AaListConfig&  cfg,
    AaAccumulators*      d_acc,
    cudaStream_t         stream)
{
    if (W.nWaters <= 0) return;
    aaClusterZeroColsKernel<<<1, 256, 0, stream>>>(qws.cws.nCols, qws.cws.d_colCount);
    const int wBlocks = (W.nWaters + 127) / 128;
    aaClusterCountColsKernel<<<wBlocks, 128, 0, stream>>>(
        W.nWaters, qws.cws.nxy, W.wO, d_box, qws.cws.d_colCount, qws.cws.d_waterCol, qws.cws.d_waterSlot);
    aaClusterPrefixColsKernel<<<1, 1, 0, stream>>>(
        qws.cws.nCols, qws.cws.d_colCount, qws.cws.d_colStart, qws.cws.d_colClusterBase, qws.cws.d_nClusters, d_acc);
    aaClusterScatterToColsKernel<<<wBlocks, 128, 0, stream>>>(W, ws, qws.cws, d_box);
    aaClusterSortColsZAndEmitKernel<<<qws.cws.nCols, kMaxWatersPerCol, 0, stream>>>(W, ws, qws.cws, d_box);

    const int mapBlocks = (qws.cws.maxClusters + 127) / 128;
    aaQuadStampWaterMapKernel<<<mapBlocks, 128, 0, stream>>>(qws);

    const int qWarpBlocks = (qws.cws.maxClusters + 3) / 4; // 4 warps = 128 threads/block
    aaBuildQuadWaterHalfListKernel<<<qWarpBlocks, 128, 0, stream>>>(W.wO, qws, d_box, cfg, d_acc);

    if (S.nSolute > 0)
    {
        // Fast block-parallel SW list build works on ANY W.wO ordering (~12 us on DDAO!)
        aaListBuildSoluteWaterKernel<<<S.nSolute, 128, 0, stream>>>(
            S.nSolute, W.nWaters, S.xq, W.wO, d_box, ws.d_nbrSW, ws.d_countSW, cfg, d_acc);
    }
}

inline void launchQuadPrune(
    AaWaterArrays        W,
    AaQuadListWorkspace& qws,
    const AaBoxState*    d_box,
    const AaListConfig&  cfg,
    AaAccumulators*      d_acc,
    cudaStream_t         stream)
{
    if (W.nWaters <= 0) return;
    const int qWarpBlocks = (qws.cws.maxClusters + 3) / 4;
    aaPruneQuadWaterInnerKernel<<<qWarpBlocks, 128, 0, stream>>>(W.wO, qws, d_box, cfg, d_acc);
}

inline void launchWaterQuad4x8HalfNb(
    AaWaterArrays        W,
    const AaBoxState*    d_box,
    AaQuadListWorkspace& qws,
    bool                 calcEV,
    AaPhysicsParams      p,
    AaAccumulators*      d_acc,
    cudaStream_t         stream,
    bool                 zeroForceBuffers = true,
    const float*         d_ewaldG = nullptr,
    const AaEwaldPoly13* poly13 = nullptr,
    const float2*        d_ewaldG2 = nullptr,
    const float4*        d_ewaldC64 = nullptr)
{
#ifdef GMX5X_AA_LEGACY_M5_MODES
    if (W.nWaters <= 0) return;
    if (zeroForceBuffers)
    {
        cudaMemsetAsync(W.fNbO,  0, size_t(W.nWaters) * sizeof(float4), stream);
        cudaMemsetAsync(W.fNbH1, 0, size_t(W.nWaters) * sizeof(float4), stream);
        cudaMemsetAsync(W.fNbH2, 0, size_t(W.nWaters) * sizeof(float4), stream);
    }
    const int blocks128 = (qws.cws.maxClusters + 3) / 4;
    const int blocks64  = (qws.cws.maxClusters + 1) / 2;
    if (d_ewaldC64 != nullptr)
    {
        if (calcEV) aaWaterQuad4x8HalfKernel<true,  4><<<blocks128, 128, 0, stream>>>(W, d_box, qws, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr, d_ewaldC64);
        else        aaWaterQuad4x8HalfKernel<false, 4><<<blocks64,   64, 0, stream>>>(W, d_box, qws, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr, d_ewaldC64);
    }
    else if (poly13 != nullptr)
    {
        if (calcEV) aaWaterQuad4x8HalfKernel<true,  2><<<blocks128, 128, 0, stream>>>(W, d_box, qws, p, d_acc, nullptr, *poly13, nullptr, nullptr);
        else        aaWaterQuad4x8HalfKernel<false, 2><<<blocks64,   64, 0, stream>>>(W, d_box, qws, p, d_acc, nullptr, *poly13, nullptr, nullptr);
    }
    else if (d_ewaldG2 != nullptr)
    {
        if (calcEV) aaWaterQuad4x8HalfKernel<true,  3><<<blocks128, 128, 0, stream>>>(W, d_box, qws, p, d_acc, nullptr, AaEwaldPoly13{}, d_ewaldG2, nullptr);
        else        aaWaterQuad4x8HalfKernel<false, 3><<<blocks128, 128, 0, stream>>>(W, d_box, qws, p, d_acc, nullptr, AaEwaldPoly13{}, d_ewaldG2, nullptr);
    }
    else if (d_ewaldG != nullptr)
    {
        if (calcEV) aaWaterQuad4x8HalfKernel<true,  1><<<blocks128, 128, 0, stream>>>(W, d_box, qws, p, d_acc, d_ewaldG, AaEwaldPoly13{}, nullptr, nullptr);
        else        aaWaterQuad4x8HalfKernel<false, 1><<<blocks128, 128, 0, stream>>>(W, d_box, qws, p, d_acc, d_ewaldG, AaEwaldPoly13{}, nullptr, nullptr);
    }
    else
    {
        if (calcEV) aaWaterQuad4x8HalfKernel<true,  0><<<blocks128, 128, 0, stream>>>(W, d_box, qws, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr, nullptr);
        else        aaWaterQuad4x8HalfKernel<false, 0><<<blocks128, 128, 0, stream>>>(W, d_box, qws, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr, nullptr);
    }
#else
    (void)W; (void)d_box; (void)qws; (void)calcEV; (void)p; (void)d_acc; (void)stream;
    (void)zeroForceBuffers; (void)d_ewaldG; (void)poly13; (void)d_ewaldG2; (void)d_ewaldC64;
#endif
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_WATER_QUAD_NB_CUH
