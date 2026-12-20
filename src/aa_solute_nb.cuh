// K2_SW & K2_SS: General Solute-Water and Solute-Solute short-range NB + Solute Ewald Exclusions.
// Owned by NOVA (0.5). Exact Track-A Force-Switch LJ (comb-rule 2) + Direct Ewald + nrexcl=3 Exclusions.
//
// Notes:
//   - Solute-Water runs on Stream A AFTER aaWaterWaterNbFullKernel (atomicAdds onto W.fNbO/H1/H2).
//   - Solute-Solute checks explicit exclusion list (compact bitmask for nSolute <= 512, or pair list
//     for large solutes like DHFR) and applies exact -fc*q_i*q_j*erf(beta*r)/r to ALL excluded pairs
//     (including 1-4 pairs, whose scaled plain interactions are evaluated in aa_bonded.cuh!).
#ifndef GMX5X_AA_SOLUTE_NB_CUH
#define GMX5X_AA_SOLUTE_NB_CUH

#include "aa_types.cuh"
#include <cstdint>

namespace gmx5x
{
namespace aa
{

// Compact solute exclusion bitset for small solutes (nSolute <= 512; AA DDAO has nSolute = 35).
// Row i has ceil(nSolute / 32) uint32_t words; bit j is 1 iff (i, j) is excluded (1-2, 1-3, 1-4).
struct AaSoluteExclTable
{
    int       nSolute;
    int       wordsPerRow;
    uint32_t* d_mask; // [nSolute * wordsPerRow]
};

// Reusable host+device Solute-atom vs Water-molecule interaction (1 LJ + 3 Coulomb).
template<bool CalcEV>
AA_HD void aaEvalSoluteWaterPair(
    float3 xs, float qs, float c6_sO, float c12_sO,
    float3 ow, float3 h1w, float3 h2w,
    float3 box, float3 invBox,
    const AaPhysicsParams& p,
    float3& fS, float3& fOw, float3& fH1w, float3& fH2w,
    double& eLj, double& eCoul,
    double  vir[6])
{
    // Rigid-molecule periodic shift from solute atom s to water Oxygen O
    const float sx = aaRintf((xs.x - ow.x) * invBox.x) * box.x;
    const float sy = aaRintf((xs.y - ow.y) * invBox.y) * box.y;
    const float sz = aaRintf((xs.z - ow.z) * invBox.z) * box.z;
    const float3 xss = make_float3(xs.x - sx, xs.y - sy, xs.z - sz);

    // 1. Solute - Oxygen (Force-Switch LJ + Direct Ewald Coulomb)
    {
        const float3 dr = make_float3(xss.x - ow.x, xss.y - ow.y, xss.z - ow.z);
        const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
        if (r2 < p.rc2)
        {
            const float invR = aaRsqrtf(r2);
            float vLj = 0.0f, vCFac = 0.0f;
            float fTot = 0.0f;
            if (c6_sO != 0.0f || c12_sO != 0.0f)
            {
                fTot += aaForceSwitchLJKernel<CalcEV>(r2, invR, c6_sO, c12_sO, p, vLj);
            }
            const float fcQ = p.fc * qs * p.qO;
            if (fcQ != 0.0f)
            {
                fTot += fcQ * aaEwaldDirectKernel<CalcEV>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
            }
            const float fx = fTot * dr.x;
            const float fy = fTot * dr.y;
            const float fz = fTot * dr.z;
            fS.x  += fx; fS.y  += fy; fS.z  += fz;
            fOw.x -= fx; fOw.y -= fy; fOw.z -= fz;
            if (CalcEV)
            {
                eLj    += double(vLj);
                eCoul  += double(fcQ * vCFac);
                vir[0] += -0.5 * double(dr.x * fx);
                vir[1] += -0.5 * double(dr.y * fy);
                vir[2] += -0.5 * double(dr.z * fz);
                vir[3] += -0.5 * double(dr.x * fy);
                vir[4] += -0.5 * double(dr.x * fz);
                vir[5] += -0.5 * double(dr.y * fz);
            }
        }
    }

    // 2 & 3. Solute - H1, H2 (Direct Ewald Coulomb only; TIP3P HW LJ = 0)
    const float fcQH = p.fc * qs * p.qH;
    if (fcQH != 0.0f)
    {
        auto doH = [&](float3 hw, float3& fHw) {
            const float3 dr = make_float3(xss.x - hw.x, xss.y - hw.y, xss.z - hw.z);
            const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
            if (r2 < p.rc2)
            {
                const float invR = aaRsqrtf(r2);
                float vCFac = 0.0f;
                const float fC = fcQH * aaEwaldDirectKernel<CalcEV>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                const float fx = fC * dr.x;
                const float fy = fC * dr.y;
                const float fz = fC * dr.z;
                fS.x  += fx; fS.y  += fy; fS.z  += fz;
                fHw.x -= fx; fHw.y -= fy; fHw.z -= fz;
                if (CalcEV)
                {
                    eCoul  += double(fcQH * vCFac);
                    vir[0] += -0.5 * double(dr.x * fx);
                    vir[1] += -0.5 * double(dr.y * fy);
                    vir[2] += -0.5 * double(dr.z * fz);
                    vir[3] += -0.5 * double(dr.x * fy);
                    vir[4] += -0.5 * double(dr.x * fz);
                    vir[5] += -0.5 * double(dr.y * fz);
                }
            }
        };
        doH(h1w, fH1w);
        doH(h2w, fH2w);
    }
}

// Reusable host+device Solute-Solute pair (either excluded -> Ewald exclusion, or non-excluded -> LJ + Ewald).
template<bool CalcEV>
AA_HD void aaEvalSoluteSolutePair(
    float3 xi, float qi, float3 xj, float qj,
    float c6_ij, float c12_ij, bool isExcluded,
    float3 box, float3 invBox,
    const AaPhysicsParams& p,
    float3& fi, float3& fj,
    double& eLj, double& eCoul, double& eExcl,
    double  vir[6])
{
    const float3 dr = aaMinImage(xi, xj, box, invBox);
    const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
    if (isExcluded)
    {
        const float fcQ = p.fc * qi * qj;
        if (fcQ == 0.0f || r2 == 0.0f) return;
        const float invR = aaRsqrtf(r2);
        float vFac = 0.0f;
        const float fE = fcQ * aaEwaldExclKernel<CalcEV>(
            r2, invR, p.ewaldBeta, p.ewaldBeta2, p.ewaldBeta3, vFac);
        const float fx = fE * dr.x;
        const float fy = fE * dr.y;
        const float fz = fE * dr.z;
        fi.x += fx; fi.y += fy; fi.z += fz;
        fj.x -= fx; fj.y -= fy; fj.z -= fz;
        if (CalcEV)
        {
            eExcl  += double(fcQ * vFac);
            vir[0] += -0.5 * double(dr.x * fx);
            vir[1] += -0.5 * double(dr.y * fy);
            vir[2] += -0.5 * double(dr.z * fz);
            vir[3] += -0.5 * double(dr.x * fy);
            vir[4] += -0.5 * double(dr.x * fz);
            vir[5] += -0.5 * double(dr.y * fz);
        }
        return;
    }
    if (r2 >= p.rc2) return;
    const float invR = aaRsqrtf(r2);
    float vLj = 0.0f, vCFac = 0.0f;
    float fTot = 0.0f;
    if (c6_ij != 0.0f || c12_ij != 0.0f)
    {
        fTot += aaForceSwitchLJKernel<CalcEV>(r2, invR, c6_ij, c12_ij, p, vLj);
    }
    const float fcQ = p.fc * qi * qj;
    if (fcQ != 0.0f)
    {
        fTot += fcQ * aaEwaldDirectKernel<CalcEV>(
            r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
    }
    const float fx = fTot * dr.x;
    const float fy = fTot * dr.y;
    const float fz = fTot * dr.z;
    fi.x += fx; fi.y += fy; fi.z += fz;
    fj.x -= fx; fj.y -= fy; fj.z -= fz;
    if (CalcEV)
    {
        eLj    += double(vLj);
        eCoul  += double(fcQ * vCFac);
        vir[0] += -0.5 * double(dr.x * fx);
        vir[1] += -0.5 * double(dr.y * fy);
        vir[2] += -0.5 * double(dr.z * fz);
        vir[3] += -0.5 * double(dr.x * fy);
        vir[4] += -0.5 * double(dr.x * fz);
        vir[5] += -0.5 * double(dr.y * fz);
    }
}

#ifdef __CUDACC__

// 1 warp (32 lanes) per solute atom -> 35 warps for AA DDAO (< 2 us!), scales to DHFR (2,489 warps).
template<bool CalcEV>
__global__ void aaSoluteWaterNbKernel(
    AaSoluteArrays                 S,
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint16_t* __restrict__   d_nbrSW,
    const int* __restrict__        d_countSW,
    int                            maxSolWater,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc)
{
    const int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warpId >= S.nSolute) return;

    const AaBoxState b = *d_box;
    const float4 xq    = S.xq[warpId];
    const float3 xs    = make_float3(xq.x, xq.y, xq.z);
    const float  qs    = xq.w;
    const int    tIdx  = S.atomType[warpId] * p.nAtomTypes + p.owTypeIdx;
    const float  c6sO  = S.c6Table[tIdx];
    const float  c12sO = S.c12Table[tIdx];

    float3 fS     = make_float3(0.0f, 0.0f, 0.0f);
    double eLj    = 0.0, eCoul = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    const int cnt  = d_countSW[warpId];
    const int base = warpId * maxSolWater;
    for (int k = lane; k < cnt; k += 32)
    {
        const int w     = int(d_nbrSW[base + k]);
        const float4 o4 = __ldg(&W.wO[w]);
        const float4 h1 = __ldg(&W.wH1[w]);
        const float4 h2 = __ldg(&W.wH2[w]);
        float3 fOw  = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH1w = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH2w = make_float3(0.0f, 0.0f, 0.0f);

        aaEvalSoluteWaterPair<CalcEV>(
            xs, qs, c6sO, c12sO,
            make_float3(o4.x, o4.y, o4.z),
            make_float3(h1.x, h1.y, h1.z),
            make_float3(h2.x, h2.y, h2.z),
            b.box, b.invBox, p,
            fS, fOw, fH1w, fH2w, eLj, eCoul, vir);

        if (fOw.x != 0.0f || fOw.y != 0.0f || fOw.z != 0.0f)
        {
            atomicAdd(&W.fNbO[w].x, fOw.x); atomicAdd(&W.fNbO[w].y, fOw.y); atomicAdd(&W.fNbO[w].z, fOw.z);
        }
        if (fH1w.x != 0.0f || fH1w.y != 0.0f || fH1w.z != 0.0f)
        {
            atomicAdd(&W.fNbH1[w].x, fH1w.x); atomicAdd(&W.fNbH1[w].y, fH1w.y); atomicAdd(&W.fNbH1[w].z, fH1w.z);
        }
        if (fH2w.x != 0.0f || fH2w.y != 0.0f || fH2w.z != 0.0f)
        {
            atomicAdd(&W.fNbH2[w].x, fH2w.x); atomicAdd(&W.fNbH2[w].y, fH2w.y); atomicAdd(&W.fNbH2[w].z, fH2w.z);
        }
    }

    // Warp-reduce solute force
    for (int off = 16; off > 0; off >>= 1)
    {
        fS.x += __shfl_down_sync(0xffffffffU, fS.x, off);
        fS.y += __shfl_down_sync(0xffffffffU, fS.y, off);
        fS.z += __shfl_down_sync(0xffffffffU, fS.z, off);
    }
    if (lane == 0)
    {
        atomicAdd(&S.fNb[warpId].x, fS.x);
        atomicAdd(&S.fNb[warpId].y, fS.y);
        atomicAdd(&S.fNb[warpId].z, fS.z);
    }

    if (CalcEV)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            eLj   += __shfl_down_sync(0xffffffffU, eLj, off);
            eCoul += __shfl_down_sync(0xffffffffU, eCoul, off);
            for (int c = 0; c < 6; ++c) vir[c] += __shfl_down_sync(0xffffffffU, vir[c], off);
        }
        if (lane == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerLjSr],   eLj);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulSr], eCoul);
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialForce[c], vir[c]);
        }
    }
}

// Solute-Solute all-pairs kernel for small solutes (nSolute <= 512; AA DDAO = 595 pairs in 1 block!).
template<bool CalcEV>
__global__ void aaSoluteSoluteAllPairsKernel(
    AaSoluteArrays                 S,
    AaSoluteExclTable              excl,
    const AaBoxState* __restrict__ d_box,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc)
{
    const int n      = S.nSolute;
    const int nPairs = (n * (n - 1)) / 2;
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const AaBoxState b = *d_box;

    double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    for (int pid = tid; pid < nPairs; pid += stride)
    {
        // Map linear upper-triangle index pid -> (i, j) with 0 <= i < j < n
        // j = floor((1 + sqrt(1 + 8*pid)) / 2), i = pid - j*(j-1)/2
        int j = int(floorf(0.5f * (1.0f + sqrtf(1.0f + 8.0f * float(pid)))));
        while ((j * (j - 1)) / 2 > pid) --j;
        while (((j + 1) * j) / 2 <= pid) ++j;
        const int i = pid - (j * (j - 1)) / 2;

        const float4 xqi = S.xq[i];
        const float4 xqj = S.xq[j];
        const int ti = S.atomType[i];
        const int tj = S.atomType[j];
        const float c6  = S.c6Table[ti * p.nAtomTypes + tj];
        const float c12 = S.c12Table[ti * p.nAtomTypes + tj];
        const bool isExcl = ((excl.d_mask[i * excl.wordsPerRow + (j >> 5)] >> (j & 31)) & 1U) != 0;

        float3 fi = make_float3(0.0f, 0.0f, 0.0f);
        float3 fj = make_float3(0.0f, 0.0f, 0.0f);
        aaEvalSoluteSolutePair<CalcEV>(
            make_float3(xqi.x, xqi.y, xqi.z), xqi.w,
            make_float3(xqj.x, xqj.y, xqj.z), xqj.w,
            c6, c12, isExcl, b.box, b.invBox, p,
            fi, fj, eLj, eCoul, eExcl, vir);

        if (fi.x != 0.0f || fi.y != 0.0f || fi.z != 0.0f)
        {
            atomicAdd(&S.fNb[i].x, fi.x); atomicAdd(&S.fNb[i].y, fi.y); atomicAdd(&S.fNb[i].z, fi.z);
            atomicAdd(&S.fNb[j].x, fj.x); atomicAdd(&S.fNb[j].y, fj.y); atomicAdd(&S.fNb[j].z, fj.z);
        }
    }

    if (CalcEV)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            eLj   += __shfl_down_sync(0xffffffffU, eLj, off);
            eCoul += __shfl_down_sync(0xffffffffU, eCoul, off);
            eExcl += __shfl_down_sync(0xffffffffU, eExcl, off);
            for (int c = 0; c < 6; ++c) vir[c] += __shfl_down_sync(0xffffffffU, vir[c], off);
        }
        if ((threadIdx.x & 31) == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerLjSr],     eLj);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulSr],   eCoul);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulExcl], eExcl);
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialForce[c], vir[c]);
        }
    }
}

inline void launchSoluteNb(
    AaSoluteArrays    S,
    AaWaterArrays     W,
    AaSoluteExclTable excl,
    const AaBoxState* d_box,
    const uint16_t*   d_nbrSW,
    const int*        d_countSW,
    int               maxSolWater,
    bool              calcEV,
    AaPhysicsParams   p,
    AaAccumulators*   d_acc,
    cudaStream_t      stream)
{
    if (S.nSolute <= 0) return;
    if (W.nWaters > 0)
    {
        const int blocks = (S.nSolute * 32 + 127) / 128;
        if (calcEV)
            aaSoluteWaterNbKernel<true><<<blocks, 128, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, p, d_acc);
        else
            aaSoluteWaterNbKernel<false><<<blocks, 128, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, p, d_acc);
    }
    if (S.nSolute > 1)
    {
        const int nPairs = (S.nSolute * (S.nSolute - 1)) / 2;
        const int blocks = (nPairs + 127) / 128;
        const int capped = blocks < 32 ? blocks : 32;
        if (calcEV)
            aaSoluteSoluteAllPairsKernel<true><<<capped, 128, 0, stream>>>(S, excl, d_box, p, d_acc);
        else
            aaSoluteSoluteAllPairsKernel<false><<<capped, 128, 0, stream>>>(S, excl, d_box, p, d_acc);
    }
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_SOLUTE_NB_CUH
