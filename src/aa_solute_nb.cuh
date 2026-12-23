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

// Excluded solute-solute pairs (1-2, 1-3, 1-4). The dense bit table needs nSolute^2 / 8 bytes, so the loader switches to
// the sparse form for large solutes (ASTRA).
#define GMX5X_AA_HAS_SPARSE_EXCLUSIONS 1
struct AaSoluteExclTable
{
    int       nSolute;
    int       wordsPerRow; // dense: 32-bit words per atom; 0: sparse
    uint32_t* d_mask;      // dense: [nSolute * wordsPerRow], bit j of row i = pair excluded.
                           // sparse: d_mask[0 .. nSolute] = row starts, counted from d_mask[0]; row i is the list of all
                           // atoms excluded for atom i (both directions stored)
};

AA_HD bool aaSoluteExcluded(const AaSoluteExclTable& t, int i, int j)
{
    if (t.wordsPerRow > 0)
    {
        return ((t.d_mask[size_t(i) * size_t(t.wordsPerRow) + size_t(j >> 5)] >> (j & 31)) & 1U) != 0;
    }
    const uint32_t end = t.d_mask[i + 1];
    for (uint32_t k = t.d_mask[i]; k < end; ++k)
    {
        if (t.d_mask[k] == uint32_t(j)) return true;
    }
    return false;
}

// Reusable host+device Solute-atom vs Water-molecule interaction (1 LJ + 3 Coulomb).
// Pillar C: UseLut=true uses minimax LUT1536 for direct Ewald force (exact Track-A <= 1e-6!)
template<bool CalcEV, bool UseLut = false>
AA_HD void aaEvalSoluteWaterPair(
    float3 xs, float qs, float c6_sO, float c12_sO,
    float3 ow, float3 h1w, float3 h2w,
    float3 box, float3 invBox,
    const AaPhysicsParams& p,
    float3& fS, float3& fOw, float3& fH1w, float3& fH2w,
    double& eLj, double& eCoul,
    double  vir[6],
    const float* __restrict__ s_g = nullptr,
    float                     lutScale = 0.0f)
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
            float vLj = 0.0f;
            [[maybe_unused]] float vCFac = 0.0f;
            float fTot = 0.0f;
            if (c6_sO != 0.0f || c12_sO != 0.0f)
            {
                fTot += aaForceSwitchLJKernel<CalcEV>(r2, invR, c6_sO, c12_sO, p, vLj);
            }
            const float fcQ = p.fc * qs * p.qO;
            if (fcQ != 0.0f)
            {
                if constexpr (UseLut)
                {
                    if constexpr (CalcEV)
                    {
                        (void)aaEwaldDirectKernel<true>(
                            r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                    }
                    fTot += fcQ * aaEwaldDirectForceLut1536(r2, invR, lutScale, s_g);
                }
                else
                {
                    fTot += fcQ * aaEwaldDirectKernel<CalcEV>(
                        r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                }
            }
            const float fx = fTot * dr.x;
            const float fy = fTot * dr.y;
            const float fz = fTot * dr.z;
            fS.x  += fx; fS.y  += fy; fS.z  += fz;
            fOw.x -= fx; fOw.y -= fy; fOw.z -= fz;
            if constexpr (CalcEV)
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
                [[maybe_unused]] float vCFac = 0.0f;
                float fSc;
                if constexpr (UseLut)
                {
                    if constexpr (CalcEV)
                    {
                        (void)aaEwaldDirectKernel<true>(
                            r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                    }
                    fSc = aaEwaldDirectForceLut1536(r2, invR, lutScale, s_g);
                }
                else
                {
                    fSc = aaEwaldDirectKernel<CalcEV>(
                        r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                }
                const float fC = fcQH * fSc;
                const float fx = fC * dr.x;
                const float fy = fC * dr.y;
                const float fz = fC * dr.z;
                fS.x  += fx; fS.y  += fy; fS.z  += fz;
                fHw.x -= fx; fHw.y -= fy; fHw.z -= fz;
                if constexpr (CalcEV)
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

// Adds the force f of every lane with atom >= 0 to dst[atom]; all 32 lanes of the warp must call it together. x, y and z
// of one atom leave from three neighbouring lanes in one instruction, which is one memory request instead of three. The
// requests are what these short kernels cost.
AA_D void aaWarpAdd3(float4* __restrict__ dst, const int atom, const float3 f)
{
    const int lane = threadIdx.x & 31, part = lane & 3;
#pragma unroll
    for (int r = 0; r < 4; ++r)
    {
        const int   from = (lane & ~3) + r;
        const int   a    = __shfl_sync(0xffffffffU, atom, from);
        const float x    = __shfl_sync(0xffffffffU, f.x, from);
        const float y    = __shfl_sync(0xffffffffU, f.y, from);
        const float z    = __shfl_sync(0xffffffffU, f.z, from);
        if (a >= 0 && part < 3)
        {
            atomicAdd(&dst[a].x + part, part == 0 ? x : (part == 1 ? y : z));
        }
    }
}

AA_HD bool aaAnyForce(float3 f) { return f.x != 0.0f || f.y != 0.0f || f.z != 0.0f; }

// Exact power-of-2 fixed-point scale (2^24) for 100% commutative/associative 0-bit-repeat water force accum in K2_SW.
constexpr float kSwFixScale    = 16777216.0f;
constexpr float kSwFixInvScale = 1.0f / 16777216.0f;

// 1 block of 128 threads per solute atom -> 35 blocks across 35 SMs for AA DDAO (~2.5 us with LUT1536!),
// early-outs on O distance BEFORE loading H1/H2, scales cleanly to DHFR (2,489 blocks).
// M5 AddWaterToPme=true: adds water reaction forces onto W.fPme* so K2_SW runs concurrently on streamPme
// after K3c while K2_WW runs on streamMain. When d_swFix != nullptr, accumulates water forces via exact
// commutative int64 two's-complement fixed-point (0-bit repeat determinism!) and reduces S.fNb in smem!
// The work of one block: every chunks-th group of 128 waters in the list of solute atom s, starting with group `chunk`.
// All sums on shared arrays are atomic, so such blocks can run beside other solute blocks (aa_v2_colaunch.cuh).
template<bool CalcEV, bool AddWaterToPme = false, bool UseLut = false>
AA_D void aaSoluteWaterNbBlock(
    const int                      s,
    const int                      chunk,
    const int                      chunks,
    AaSoluteArrays                 S,
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint32_t* __restrict__   d_nbrSW,
    const int* __restrict__        d_countSW,
    int                            maxSolWater,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG = nullptr,
    unsigned long long* __restrict__ d_swFix = nullptr)
{
    __shared__ float s_g[(UseLut ? kEwaldLutSize : 1)];
    __shared__ float3 s_fS[4];
    const float lutScale = float(kEwaldLutN) / p.rc2;
    if constexpr (UseLut)
    {
        for (int k = threadIdx.x; k < kEwaldLutSize; k += blockDim.x) s_g[k] = __ldg(&d_ewaldG[k]);
        __syncthreads();
    }

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (s >= S.nSolute) return;

    // Loads that do not depend on each other come first and together: the time of this short kernel is the length of
    // its chain of loads. Row entries behind the count are never used, only read.
    const uint32_t* const nbrRow = d_nbrSW + size_t(s) * size_t(maxSolWater);
    int              k    = chunk * 128 + tid;  // entry of this lane; the warp's entries start at k - lane
    uint32_t         next = k < maxSolWater ? __ldg(&nbrRow[k]) : 0U;
    const AaBoxState b    = *d_box;
    const float4     xq   = S.xq[s];
    const int        type = S.atomType[s];
    const int        cnt  = d_countSW[s];
    if (chunk > 0 && chunk * 128 >= cnt) return; // a whole block without waters

    const float3 xs    = make_float3(xq.x, xq.y, xq.z);
    const float  qs    = xq.w;
    const int    tIdx  = type * p.nAtomTypes + p.owTypeIdx;
    const float  c6sO  = S.c6Table[tIdx];
    const float  c12sO = S.c12Table[tIdx];

    float3 fS     = make_float3(0.0f, 0.0f, 0.0f);
    [[maybe_unused]] double eLj    = 0.0, eCoul = 0.0;
    [[maybe_unused]] double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    const float rSW_cut  = p.rc + fmaxf(p.dOH, 0.105f) + 0.005f;
    const float rSW_cut2 = rSW_cut * rSW_cut;
    while (k - lane < cnt)  // the same for all lanes of the warp
    {
        const bool used = k < cnt;
        const int  w    = used ? int(next) : 0;
        const float4 o4 = __ldg(&W.wO[w]);
        const float4 h1 = __ldg(&W.wH1[w]);
        const float4 h2 = __ldg(&W.wH2[w]);
        k += chunks * 128;
        next = k < cnt ? __ldg(&nbrRow[k]) : 0U;
        const float sx  = rintf((xs.x - o4.x) * b.invBox.x) * b.box.x;
        const float sy  = rintf((xs.y - o4.y) * b.invBox.y) * b.box.y;
        const float sz  = rintf((xs.z - o4.z) * b.invBox.z) * b.box.z;
        const float3 xss = make_float3(xs.x - sx, xs.y - sy, xs.z - sz);
        const float3 drO = make_float3(xss.x - o4.x, xss.y - o4.y, xss.z - o4.z);
        float3 fOw  = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH1w = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH2w = make_float3(0.0f, 0.0f, 0.0f);

        if (used && drO.x * drO.x + drO.y * drO.y + drO.z * drO.z < rSW_cut2)
        {
            aaEvalSoluteWaterPair<CalcEV, UseLut>(
                xs, qs, c6sO, c12sO,
                make_float3(o4.x, o4.y, o4.z),
                make_float3(h1.x, h1.y, h1.z),
                make_float3(h2.x, h2.y, h2.z),
                b.box, b.invBox, p,
                fS, fOw, fH1w, fH2w, eLj, eCoul, vir, s_g, lutScale);
        }

        if (d_swFix != nullptr)
        {
            unsigned long long* row = d_swFix + size_t(w) * 9;
            if (fOw.x != 0.0f || fOw.y != 0.0f || fOw.z != 0.0f)
            {
                atomicAdd(&row[0], static_cast<unsigned long long>(static_cast<long long>(llrintf(fOw.x * kSwFixScale))));
                atomicAdd(&row[1], static_cast<unsigned long long>(static_cast<long long>(llrintf(fOw.y * kSwFixScale))));
                atomicAdd(&row[2], static_cast<unsigned long long>(static_cast<long long>(llrintf(fOw.z * kSwFixScale))));
            }
            if (fH1w.x != 0.0f || fH1w.y != 0.0f || fH1w.z != 0.0f)
            {
                atomicAdd(&row[3], static_cast<unsigned long long>(static_cast<long long>(llrintf(fH1w.x * kSwFixScale))));
                atomicAdd(&row[4], static_cast<unsigned long long>(static_cast<long long>(llrintf(fH1w.y * kSwFixScale))));
                atomicAdd(&row[5], static_cast<unsigned long long>(static_cast<long long>(llrintf(fH1w.z * kSwFixScale))));
            }
            if (fH2w.x != 0.0f || fH2w.y != 0.0f || fH2w.z != 0.0f)
            {
                atomicAdd(&row[6], static_cast<unsigned long long>(static_cast<long long>(llrintf(fH2w.x * kSwFixScale))));
                atomicAdd(&row[7], static_cast<unsigned long long>(static_cast<long long>(llrintf(fH2w.y * kSwFixScale))));
                atomicAdd(&row[8], static_cast<unsigned long long>(static_cast<long long>(llrintf(fH2w.z * kSwFixScale))));
            }
        }
        else
        {
            float4* dstO  = AddWaterToPme ? W.fPmeO  : W.fNbO;
            float4* dstH1 = AddWaterToPme ? W.fPmeH1 : W.fNbH1;
            float4* dstH2 = AddWaterToPme ? W.fPmeH2 : W.fNbH2;
            aaWarpAdd3(dstO, aaAnyForce(fOw) ? w : -1, fOw);
            aaWarpAdd3(dstH1, aaAnyForce(fH1w) ? w : -1, fH1w);
            aaWarpAdd3(dstH2, aaAnyForce(fH2w) ? w : -1, fH2w);
        }
    }

    // Deterministic 4-warp smem reduction for S.fNb[s] (0-bit repeat, 1 plain add instead of 4 atomics!)
    for (int off = 16; off > 0; off >>= 1)
    {
        fS.x += __shfl_down_sync(0xffffffffU, fS.x, off);
        fS.y += __shfl_down_sync(0xffffffffU, fS.y, off);
        fS.z += __shfl_down_sync(0xffffffffU, fS.z, off);
    }
    if (lane == 0) s_fS[warp] = fS;
    __syncthreads();
    if (tid < 3) // x, y and z in one request
    {
        const float* part = &s_fS[0].x + tid;
        atomicAdd(&S.fNb[s].x + tid, (part[0] + part[3]) + (part[6] + part[9]));
    }

    if constexpr (CalcEV)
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

// 1 block of 128 threads per solute atom.
template<bool CalcEV, bool AddWaterToPme = false, bool UseLut = false>
__global__ void aaSoluteWaterNbKernel(
    AaSoluteArrays                 S,
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint32_t* __restrict__   d_nbrSW,
    const int* __restrict__        d_countSW,
    int                            maxSolWater,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG = nullptr,
    unsigned long long* __restrict__ d_swFix = nullptr)
{
    aaSoluteWaterNbBlock<CalcEV, AddWaterToPme, UseLut>(int(blockIdx.x), 0, 1, S, W, d_box, d_nbrSW, d_countSW, maxSolWater,
                                                        p, d_acc, d_ewaldG, d_swFix);
}

// Apply exact fixed-point K2_SW water forces onto W.fPme* or W.fNb* and fused-zero d_swFix (~0.8 us, 0-bit repeat!).
template<bool AddWaterToPme>
__global__ void aaSoluteWaterApplyFixKernel(
    AaWaterArrays                  W,
    unsigned long long* __restrict__ d_swFix)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W.nWaters) return;
    unsigned long long* row = d_swFix + size_t(w) * 9;
    const long long o0 = static_cast<long long>(row[0]);
    const long long o1 = static_cast<long long>(row[1]);
    const long long o2 = static_cast<long long>(row[2]);
    const long long h10 = static_cast<long long>(row[3]);
    const long long h11 = static_cast<long long>(row[4]);
    const long long h12 = static_cast<long long>(row[5]);
    const long long h20 = static_cast<long long>(row[6]);
    const long long h21 = static_cast<long long>(row[7]);
    const long long h22 = static_cast<long long>(row[8]);
    if ((o0 | o1 | o2 | h10 | h11 | h12 | h20 | h21 | h22) == 0LL) return;

    float4* dstO  = AddWaterToPme ? W.fPmeO  : W.fNbO;
    float4* dstH1 = AddWaterToPme ? W.fPmeH1 : W.fNbH1;
    float4* dstH2 = AddWaterToPme ? W.fPmeH2 : W.fNbH2;
    if (o0 | o1 | o2)
    {
        float4 f = dstO[w];
        f.x += float(double(o0) * double(kSwFixInvScale));
        f.y += float(double(o1) * double(kSwFixInvScale));
        f.z += float(double(o2) * double(kSwFixInvScale));
        dstO[w] = f;
        row[0] = 0ULL; row[1] = 0ULL; row[2] = 0ULL;
    }
    if (h10 | h11 | h12)
    {
        float4 f = dstH1[w];
        f.x += float(double(h10) * double(kSwFixInvScale));
        f.y += float(double(h11) * double(kSwFixInvScale));
        f.z += float(double(h12) * double(kSwFixInvScale));
        dstH1[w] = f;
        row[3] = 0ULL; row[4] = 0ULL; row[5] = 0ULL;
    }
    if (h20 | h21 | h22)
    {
        float4 f = dstH2[w];
        f.x += float(double(h20) * double(kSwFixInvScale));
        f.y += float(double(h21) * double(kSwFixInvScale));
        f.z += float(double(h22) * double(kSwFixInvScale));
        dstH2[w] = f;
        row[6] = 0ULL; row[7] = 0ULL; row[8] = 0ULL;
    }
}

// All pairs i < j of the solute under one running index j*(j-1)/2 + i. 64 bits: 46,342 atoms have more than 2^31 pairs.
AA_HD int64_t aaTrianglePairs(int n) { return int64_t(n) * (n - 1) / 2; }

AA_HD void aaTrianglePair(int64_t pid, int& i, int& j)
{
    j = int(floorf(0.5f * (1.0f + sqrtf(1.0f + 8.0f * float(pid))))); // FP32 estimate, corrected below
    while (aaTrianglePairs(j) > pid) --j;
    while (aaTrianglePairs(j + 1) <= pid) ++j;
    i = int(pid - aaTrianglePairs(j));
}

inline int aaSoluteSoluteBlocks(int nSolute) // 128 threads each
{
    // One pair per thread as long as 32 blocks hold them (a chain of 0.35 us per pair and thread), then four pairs per
    // thread, so that a large solute fills the GPU: 1,400 atoms take 18 us in 1,913 blocks and 155 us in 32.
    const int64_t pairs = aaTrianglePairs(nSolute), one = (pairs + 127) / 128, four = (pairs + 511) / 512;
    const int64_t blocks = four > 32 ? four : (one < 32 ? one : 32);
    return blocks < 1048576 ? int(blocks) : 1048576;
}

// Solute-Solute all-pairs kernel for small solutes (nSolute <= 512; AA DDAO = 595 pairs in 1 block!).
// Correct for any size, but the work grows with the square of the solute.
// Block `block` of `blocks` (128 threads each).
template<bool CalcEV>
AA_D void aaSoluteSoluteBlock(
    const int                      block,
    const int                      blocks,
    AaSoluteArrays                 S,
    AaSoluteExclTable              excl,
    const AaBoxState* __restrict__ d_box,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc)
{
    const int n      = S.nSolute;
    const int64_t nPairs = aaTrianglePairs(n);
    const int lane   = threadIdx.x & 31;
    const int stride = blocks * 128;
    const AaBoxState b = *d_box;

    double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    for (int64_t first = block * 128 + int(threadIdx.x) - lane; first < nPairs; first += stride) // 32 pairs of the warp
    {
        const bool used = first + lane < nPairs;
        int i, j;
        aaTrianglePair(used ? first + lane : 0, i, j);

        const float4 xqi = S.xq[i];
        const float4 xqj = S.xq[j];
        const int ti = S.atomType[i];
        const int tj = S.atomType[j];
        const float c6  = S.c6Table[ti * p.nAtomTypes + tj];
        const float c12 = S.c12Table[ti * p.nAtomTypes + tj];
        const bool isExcl = aaSoluteExcluded(excl, i, j);

        float3 fi = make_float3(0.0f, 0.0f, 0.0f);
        float3 fj = make_float3(0.0f, 0.0f, 0.0f);
        if (used)
        {
            aaEvalSoluteSolutePair<CalcEV>(
                make_float3(xqi.x, xqi.y, xqi.z), xqi.w,
                make_float3(xqj.x, xqj.y, xqj.z), xqj.w,
                c6, c12, isExcl, b.box, b.invBox, p,
                fi, fj, eLj, eCoul, eExcl, vir);
        }
        const bool any = aaAnyForce(fi);
        aaWarpAdd3(S.fNb, any ? i : -1, fi);
        aaWarpAdd3(S.fNb, any ? j : -1, fj);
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

template<bool CalcEV>
__global__ void aaSoluteSoluteAllPairsKernel(
    AaSoluteArrays                 S,
    AaSoluteExclTable              excl,
    const AaBoxState* __restrict__ d_box,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc)
{
    aaSoluteSoluteBlock<CalcEV>(int(blockIdx.x), int(gridDim.x), S, excl, d_box, p, d_acc);
}

// M5u Pillar 2: Multi-block L1-cached LUT1536 Solute-Water kernel (140 blocks x 64 threads on DDAO = full 66-SM saturation!).
// Reads 6.1 KB LUT1536 via __ldg (0 B smem, 0 setup loop, 0 __syncthreads()) and uses direct FP32 atomicAdd onto W.fPme*
// (only ~8,750 hits total -> ~1.8 us vs 11.1 us m4ref and 37.3 us m5t d_swFix!).
AA_D float aaEwaldDirectForceLut1536Ldg(
    float                     r2,
    float                     invR,
    float                     lutScale,
    const float* __restrict__ d_g)
{
    const float pos = fminf(r2 * lutScale, float(kEwaldLutN));
    const float fl  = floorf(pos);
    const int   idx = __float2int_rz(fl);
    const float t   = pos - fl;
    const float g0  = __ldg(&d_g[idx]);
    const float g1  = __ldg(&d_g[idx + 1]);
    const float g   = fmaf(g1 - g0, t, g0);
    const float invR2 = invR * invR;
    return fmaf(invR, invR2, -g);
}

template<bool CalcEV, bool AddWaterToPme>
__global__ void aaSoluteWaterNbFastKernel(
    AaSoluteArrays                 S,
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint32_t* __restrict__   d_nbrSW,
    const int* __restrict__        d_countSW,
    int                            maxSolWater,
    int                            blocksPerSol,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG)
{
    const int s     = blockIdx.x / blocksPerSol;
    const int chunk = blockIdx.x - s * blocksPerSol;
    const int tid   = threadIdx.x; // 0..63
    const int lane  = tid & 31;
    if (s >= S.nSolute) return;

    const int cnt = d_countSW[s];
    // Whole blocks leave, never single threads: the sums below read all 32 lanes of a warp. (Solute atoms deep inside a
    // large solute have fewer waters than a block has threads.)
    if (chunk * 64 >= cnt && !CalcEV) return;
    const int kStart = chunk * 64 + tid;

    const AaBoxState b = *d_box;
    const float4 xq    = S.xq[s];
    const float3 xs    = make_float3(xq.x, xq.y, xq.z);
    const float  qs    = xq.w;
    const int    tIdx  = S.atomType[s] * p.nAtomTypes + p.owTypeIdx;
    const float  c6sO  = S.c6Table[tIdx];
    const float  c12sO = S.c12Table[tIdx];
    const float  lutScale = float(kEwaldLutN) / p.rc2;

    float3 fS     = make_float3(0.0f, 0.0f, 0.0f);
    [[maybe_unused]] double eLj    = 0.0, eCoul = 0.0;
    [[maybe_unused]] double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    const uint32_t* const nbrRow = d_nbrSW + size_t(s) * size_t(maxSolWater);
    const int stride     = blocksPerSol * 64;
    const float rSW_cut  = p.rc + fmaxf(p.dOH, 0.105f) + 0.005f;
    const float rSW_cut2 = rSW_cut * rSW_cut;
    const float fcQO     = p.fc * qs * p.qO;
    const float fcQH     = p.fc * qs * p.qH;
    float4* dstO         = AddWaterToPme ? W.fPmeO  : W.fNbO;
    float4* dstH1        = AddWaterToPme ? W.fPmeH1 : W.fNbH1;
    float4* dstH2        = AddWaterToPme ? W.fPmeH2 : W.fNbH2;

    for (int k = kStart; k < cnt; k += stride)
    {
        const int w     = int(__ldg(&nbrRow[k]));
        const float4 o4 = __ldg(&W.wO[w]);
        const float sx  = rintf((xs.x - o4.x) * b.invBox.x) * b.box.x;
        const float sy  = rintf((xs.y - o4.y) * b.invBox.y) * b.box.y;
        const float sz  = rintf((xs.z - o4.z) * b.invBox.z) * b.box.z;
        const float3 xss = make_float3(xs.x - sx, xs.y - sy, xs.z - sz);
        const float3 drO = make_float3(xss.x - o4.x, xss.y - o4.y, xss.z - o4.z);
        const float  r2O = drO.x * drO.x + drO.y * drO.y + drO.z * drO.z;
        if (r2O >= rSW_cut2) continue;

        if (r2O < p.rc2)
        {
            const float invR = aaRsqrtf(r2O);
            float vLj = 0.0f;
            float fTot = 0.0f;
            if (c6sO != 0.0f || c12sO != 0.0f)
            {
                fTot += aaForceSwitchLJKernel<CalcEV>(r2O, invR, c6sO, c12sO, p, vLj);
            }
            if (fcQO != 0.0f)
            {
                if constexpr (CalcEV)
                {
                    float vCFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(
                        r2O, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                    eCoul += double(fcQO * vCFac);
                }
                fTot += fcQO * aaEwaldDirectForceLut1536Ldg(r2O, invR, lutScale, d_ewaldG);
            }
            const float fx = fTot * drO.x, fy = fTot * drO.y, fz = fTot * drO.z;
            fS.x += fx; fS.y += fy; fS.z += fz;
            atomicAdd(&dstO[w].x, -fx); atomicAdd(&dstO[w].y, -fy); atomicAdd(&dstO[w].z, -fz);
            if constexpr (CalcEV)
            {
                eLj    += double(vLj);
                vir[0] += -0.5 * double(drO.x * fx);
                vir[1] += -0.5 * double(drO.y * fy);
                vir[2] += -0.5 * double(drO.z * fz);
                vir[3] += -0.5 * double(drO.x * fy);
                vir[4] += -0.5 * double(drO.x * fz);
                vir[5] += -0.5 * double(drO.y * fz);
            }
        }

        if (fcQH != 0.0f)
        {
            const float4 h1 = __ldg(&W.wH1[w]);
            const float3 d1 = make_float3(xss.x - h1.x, xss.y - h1.y, xss.z - h1.z);
            const float  r21 = d1.x * d1.x + d1.y * d1.y + d1.z * d1.z;
            if (r21 < p.rc2)
            {
                const float invR = aaRsqrtf(r21);
                if constexpr (CalcEV)
                {
                    float vCFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(
                        r21, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                    eCoul += double(fcQH * vCFac);
                }
                const float fC = fcQH * aaEwaldDirectForceLut1536Ldg(r21, invR, lutScale, d_ewaldG);
                const float fx = fC * d1.x, fy = fC * d1.y, fz = fC * d1.z;
                fS.x += fx; fS.y += fy; fS.z += fz;
                atomicAdd(&dstH1[w].x, -fx); atomicAdd(&dstH1[w].y, -fy); atomicAdd(&dstH1[w].z, -fz);
                if constexpr (CalcEV)
                {
                    vir[0] += -0.5 * double(d1.x * fx); vir[1] += -0.5 * double(d1.y * fy); vir[2] += -0.5 * double(d1.z * fz);
                    vir[3] += -0.5 * double(d1.x * fy); vir[4] += -0.5 * double(d1.x * fz); vir[5] += -0.5 * double(d1.y * fz);
                }
            }
            const float4 h2 = __ldg(&W.wH2[w]);
            const float3 d2 = make_float3(xss.x - h2.x, xss.y - h2.y, xss.z - h2.z);
            const float  r22 = d2.x * d2.x + d2.y * d2.y + d2.z * d2.z;
            if (r22 < p.rc2)
            {
                const float invR = aaRsqrtf(r22);
                if constexpr (CalcEV)
                {
                    float vCFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(
                        r22, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                    eCoul += double(fcQH * vCFac);
                }
                const float fC = fcQH * aaEwaldDirectForceLut1536Ldg(r22, invR, lutScale, d_ewaldG);
                const float fx = fC * d2.x, fy = fC * d2.y, fz = fC * d2.z;
                fS.x += fx; fS.y += fy; fS.z += fz;
                atomicAdd(&dstH2[w].x, -fx); atomicAdd(&dstH2[w].y, -fy); atomicAdd(&dstH2[w].z, -fz);
                if constexpr (CalcEV)
                {
                    vir[0] += -0.5 * double(d2.x * fx); vir[1] += -0.5 * double(d2.y * fy); vir[2] += -0.5 * double(d2.z * fz);
                    vir[3] += -0.5 * double(d2.x * fy); vir[4] += -0.5 * double(d2.x * fz); vir[5] += -0.5 * double(d2.y * fz);
                }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        fS.x += __shfl_down_sync(0xffffffffU, fS.x, off);
        fS.y += __shfl_down_sync(0xffffffffU, fS.y, off);
        fS.z += __shfl_down_sync(0xffffffffU, fS.z, off);
    }
    if (lane == 0 && (fS.x != 0.0f || fS.y != 0.0f || fS.z != 0.0f))
    {
        atomicAdd(&S.fNb[s].x, fS.x);
        atomicAdd(&S.fNb[s].y, fS.y);
        atomicAdd(&S.fNb[s].z, fS.z);
    }

    if constexpr (CalcEV)
    {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            eLj   += __shfl_down_sync(0xffffffffU, eLj,   off);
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

inline void launchSoluteNbFast(
    AaSoluteArrays      S,
    AaWaterArrays       W,
    AaSoluteExclTable   excl,
    const AaBoxState*   d_box,
    const uint32_t*     d_nbrSW,
    const int*          d_countSW,
    int                 maxSolWater,
    bool                calcEV,
    AaPhysicsParams     p,
    AaAccumulators*     d_acc,
    cudaStream_t        stream,
    bool                addWaterToPme,
    const float*        d_ewaldG,
    bool                skipSoluteSolute = false)
{
    if (S.nSolute <= 0) return;
    if (W.nWaters > 0)
    {
        const int blocksPerSol = (S.nSolute <= 64) ? 4 : ((S.nSolute <= 256) ? 2 : 1);
        const int grid         = S.nSolute * blocksPerSol;
        if (addWaterToPme)
        {
            if (calcEV)
                aaSoluteWaterNbFastKernel<true,  true><<<grid, 64, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, blocksPerSol, p, d_acc, d_ewaldG);
            else
                aaSoluteWaterNbFastKernel<false, true><<<grid, 64, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, blocksPerSol, p, d_acc, d_ewaldG);
        }
        else
        {
            if (calcEV)
                aaSoluteWaterNbFastKernel<true,  false><<<grid, 64, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, blocksPerSol, p, d_acc, d_ewaldG);
            else
                aaSoluteWaterNbFastKernel<false, false><<<grid, 64, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, blocksPerSol, p, d_acc, d_ewaldG);
        }
    }
    if (!skipSoluteSolute && S.nSolute > 1)
    {
        const int capped = aaSoluteSoluteBlocks(S.nSolute);
        if (calcEV)
            aaSoluteSoluteAllPairsKernel<true><<<capped, 128, 0, stream>>>(S, excl, d_box, p, d_acc);
        else
            aaSoluteSoluteAllPairsKernel<false><<<capped, 128, 0, stream>>>(S, excl, d_box, p, d_acc);
    }
}

inline void launchSoluteNb(
    AaSoluteArrays      S,
    AaWaterArrays       W,
    AaSoluteExclTable   excl,
    const AaBoxState*   d_box,
    const uint32_t*     d_nbrSW,
    const int*          d_countSW,
    int                 maxSolWater,
    bool                calcEV,
    AaPhysicsParams     p,
    AaAccumulators*     d_acc,
    cudaStream_t        stream,
    bool                addWaterToPme = false,
    const float*        d_ewaldG = nullptr,
    unsigned long long* d_swFix = nullptr,
    bool                skipSoluteSolute = false)
{
    if (S.nSolute <= 0) return;
    if (W.nWaters > 0)
    {
        const bool useLut = (d_ewaldG != nullptr);
        if (addWaterToPme)
        {
            if (useLut)
            {
                if (calcEV)
                    aaSoluteWaterNbKernel<true, true, true><<<S.nSolute, 128, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, p, d_acc, d_ewaldG, d_swFix);
                else
                    aaSoluteWaterNbKernel<false, true, true><<<S.nSolute, 128, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, p, d_acc, d_ewaldG, d_swFix);
            }
            else
            {
                if (calcEV)
                    aaSoluteWaterNbKernel<true, true, false><<<S.nSolute, 128, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, p, d_acc, nullptr, d_swFix);
                else
                    aaSoluteWaterNbKernel<false, true, false><<<S.nSolute, 128, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, p, d_acc, nullptr, d_swFix);
            }
            if (d_swFix != nullptr)
            {
                aaSoluteWaterApplyFixKernel<true><<<(W.nWaters + 127) / 128, 128, 0, stream>>>(W, d_swFix);
            }
        }
        else
        {
            if (useLut)
            {
                if (calcEV)
                    aaSoluteWaterNbKernel<true, false, true><<<S.nSolute, 128, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, p, d_acc, d_ewaldG, d_swFix);
                else
                    aaSoluteWaterNbKernel<false, false, true><<<S.nSolute, 128, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, p, d_acc, d_ewaldG, d_swFix);
            }
            else
            {
                if (calcEV)
                    aaSoluteWaterNbKernel<true, false, false><<<S.nSolute, 128, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, p, d_acc, nullptr, d_swFix);
                else
                    aaSoluteWaterNbKernel<false, false, false><<<S.nSolute, 128, 0, stream>>>(S, W, d_box, d_nbrSW, d_countSW, maxSolWater, p, d_acc, nullptr, d_swFix);
            }
            if (d_swFix != nullptr)
            {
                aaSoluteWaterApplyFixKernel<false><<<(W.nWaters + 127) / 128, 128, 0, stream>>>(W, d_swFix);
            }
        }
    }
    if (!skipSoluteSolute && S.nSolute > 1)
    {
        const int capped = aaSoluteSoluteBlocks(S.nSolute);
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
