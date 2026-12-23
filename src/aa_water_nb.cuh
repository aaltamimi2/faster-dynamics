// K2_WW: Specialized TIP3P Water-Water short-range NB kernel + Intra-Water Ewald Exclusions.
// Owned by NOVA (0.5). Exact Track-A stock-PME direct-space Hamiltonian:
//   - 1 molecule-level O-O early-out check (r_OO^2 < (rc + 2*dOH)^2)
//   - 1 O-O Force-Switch LJ evaluation (ZERO H-LJ evaluations!)
//   - 9 Coulomb erfc(beta*r)/r evaluations using verified aaErfcxApprox (rel_L2_F = 2.14e-7)
//   - Full-list 8-lane sub-warp kernel (zero force atomics, full SM saturation on RTX 4090!)
//   - Half-list 4-lane sub-warp Newton-3rd-law kernel (2x fewer pair evaluations for M3!)
//   - Exact intra-water Ewald exclusion force, energy & virial + Ewald self/background energy
#ifndef GMX5X_AA_WATER_NB_CUH
#define GMX5X_AA_WATER_NB_CUH

#include "aa_types.cuh"
#include <cstdint>

namespace gmx5x
{
namespace aa
{

// EwaldMode: 0 = Direct aaErfcxApprox, 1 = Minimax N=1536 Smem LUT, 2 = Zero-Smem Poly13 Pure-FMA,
//            3 = Packed float2 LUT1536, 4 = Ultra-Compact Cubic-64 (1 KB smem, 1 LDS.128 + 3 FMAs, 2.08e-7!).
// Production (!CalcEV) uses 100% BRANCHLESS FSEL masking on r2 < p.rc2 (eliminates +40 us warp divergence seen in m5p!).
template<bool CalcEV, bool SymJ, int EwaldMode = 0, bool CoreGuaranteed = false>
AA_HD void aaEvalWaterWaterPairCore(
    float3 ois, float3 h1is, float3 h2is,
    float3 oj,  float3 h1j,  float3 h2j,
    float3 drOO, float r2OO,
    const AaPhysicsParams& p,
    float3& fOi, float3& fH1i, float3& fH2i,
    float3& fOj, float3& fH1j, float3& fH2j,
    double& eLj, double& eCoul,
    double  vir[6],
    double  pairWeight,
    const float* __restrict__  s_g = nullptr,
    float                      lutScale = 0.0f,
    const AaEwaldPoly13*       poly13 = nullptr,
    const float2* __restrict__ s_g2 = nullptr,
    const float4* __restrict__ s_c64 = nullptr,
    float                      cubicScale = 0.0f)
{
    const double vScale = -0.5 * pairWeight;

    // Helper lambda for one Coulomb-only pair (H-involving pairs: ZERO LJ, 100% BRANCHLESS FSEL when !CalcEV!)
    auto addCoulOnly = [&](float3 a, float3 b, float fcQ, float3& fa, float3& fb) {
        const float3 dr = make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
        const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
        if constexpr (!CalcEV)
        {
            const float invR = aaRsqrtf(r2);
            float fScalar;
            if constexpr (EwaldMode == 4)      fScalar = aaEwaldDirectForceCubic64(r2, invR, cubicScale, s_c64);
            else if constexpr (EwaldMode == 3) fScalar = aaEwaldDirectForceLut1536F2(r2, invR, lutScale, s_g2);
            else if constexpr (EwaldMode == 2) fScalar = aaEwaldDirectForcePoly13(r2, invR, *poly13);
            else if constexpr (EwaldMode == 1) fScalar = aaEwaldDirectForceLut1536(r2, invR, lutScale, s_g);
            else
            {
                float vFac = 0.0f;
                fScalar = aaEwaldDirectKernel<false>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
            }
            const float fC = (CoreGuaranteed || r2 < p.rc2) ? (fcQ * fScalar) : 0.0f;
            fa.x = fmaf(fC, dr.x, fa.x); fa.y = fmaf(fC, dr.y, fa.y); fa.z = fmaf(fC, dr.z, fa.z);
            if constexpr (SymJ)
            {
                fb.x = fmaf(-fC, dr.x, fb.x); fb.y = fmaf(-fC, dr.y, fb.y); fb.z = fmaf(-fC, dr.z, fb.z);
            }
        }
        else if (r2 < p.rc2)
        {
            const float invR = aaRsqrtf(r2);
            float fScalar;
            if constexpr (EwaldMode == 4)
            {
                float vFac = 0.0f;
                (void)aaEwaldDirectKernel<true>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                eCoul += pairWeight * double(fcQ * vFac);
                fScalar = aaEwaldDirectForceCubic64(r2, invR, cubicScale, s_c64);
            }
            else if constexpr (EwaldMode == 3)
            {
                float vFac = 0.0f;
                (void)aaEwaldDirectKernel<true>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                eCoul += pairWeight * double(fcQ * vFac);
                fScalar = aaEwaldDirectForceLut1536F2(r2, invR, lutScale, s_g2);
            }
            else if constexpr (EwaldMode == 2)
            {
                float vFac = 0.0f;
                (void)aaEwaldDirectKernel<true>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                eCoul += pairWeight * double(fcQ * vFac);
                fScalar = aaEwaldDirectForcePoly13(r2, invR, *poly13);
            }
            else if constexpr (EwaldMode == 1)
            {
                float vFac = 0.0f;
                (void)aaEwaldDirectKernel<true>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                eCoul += pairWeight * double(fcQ * vFac);
                fScalar = aaEwaldDirectForceLut1536(r2, invR, lutScale, s_g);
            }
            else
            {
                float vFac = 0.0f;
                fScalar = aaEwaldDirectKernel<true>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                eCoul += pairWeight * double(fcQ * vFac);
            }
            const float fC = fcQ * fScalar;
            const float fx = fC * dr.x;
            const float fy = fC * dr.y;
            const float fz = fC * dr.z;
            fa.x += fx; fa.y += fy; fa.z += fz;
            if constexpr (SymJ)
            {
                fb.x -= fx; fb.y -= fy; fb.z -= fz;
            }
            vir[0] += vScale * double(dr.x * fx);
            vir[1] += vScale * double(dr.y * fy);
            vir[2] += vScale * double(dr.z * fz);
            vir[3] += vScale * double(dr.x * fy);
            vir[4] += vScale * double(dr.x * fz);
            vir[5] += vScale * double(dr.y * fz);
        }
    };

    // 1. O_i - O_j: BOTH Force-Switch LJ AND Direct Ewald Coulomb
    if (CoreGuaranteed || r2OO < p.rc2)
    {
        const float invR = aaRsqrtf(r2OO);
        float vLj = 0.0f;
        const float fLj = aaForceSwitchLJKernel<CalcEV>(r2OO, invR, p.c6OO, p.c12OO, p, vLj);
        float fCScalar;
        if constexpr (EwaldMode == 4)
        {
            if constexpr (CalcEV)
            {
                float vCFac = 0.0f;
                (void)aaEwaldDirectKernel<true>(
                    r2OO, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                eCoul += pairWeight * double(p.fcQOO * vCFac);
            }
            fCScalar = aaEwaldDirectForceCubic64(r2OO, invR, cubicScale, s_c64);
        }
        else if constexpr (EwaldMode == 3)
        {
            if constexpr (CalcEV)
            {
                float vCFac = 0.0f;
                (void)aaEwaldDirectKernel<true>(
                    r2OO, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                eCoul += pairWeight * double(p.fcQOO * vCFac);
            }
            fCScalar = aaEwaldDirectForceLut1536F2(r2OO, invR, lutScale, s_g2);
        }
        else if constexpr (EwaldMode == 2)
        {
            if constexpr (CalcEV)
            {
                float vCFac = 0.0f;
                (void)aaEwaldDirectKernel<true>(
                    r2OO, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                eCoul += pairWeight * double(p.fcQOO * vCFac);
            }
            fCScalar = aaEwaldDirectForcePoly13(r2OO, invR, *poly13);
        }
        else if constexpr (EwaldMode == 1)
        {
            if constexpr (CalcEV)
            {
                float vCFac = 0.0f;
                (void)aaEwaldDirectKernel<true>(
                    r2OO, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                eCoul += pairWeight * double(p.fcQOO * vCFac);
            }
            fCScalar = aaEwaldDirectForceLut1536(r2OO, invR, lutScale, s_g);
        }
        else
        {
            float vCFac = 0.0f;
            fCScalar = aaEwaldDirectKernel<CalcEV>(
                r2OO, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
            if constexpr (CalcEV)
            {
                eCoul += pairWeight * double(p.fcQOO * vCFac);
            }
        }
        const float fC   = p.fcQOO * fCScalar;
        const float fTot = fLj + fC;
        const float fx = fTot * drOO.x;
        const float fy = fTot * drOO.y;
        const float fz = fTot * drOO.z;
        fOi.x += fx; fOi.y += fy; fOi.z += fz;
        if constexpr (SymJ)
        {
            fOj.x -= fx; fOj.y -= fy; fOj.z -= fz;
        }
        if constexpr (CalcEV)
        {
            eLj    += pairWeight * double(vLj);
            vir[0] += vScale * double(drOO.x * fx);
            vir[1] += vScale * double(drOO.y * fy);
            vir[2] += vScale * double(drOO.z * fz);
            vir[3] += vScale * double(drOO.x * fy);
            vir[4] += vScale * double(drOO.x * fz);
            vir[5] += vScale * double(drOO.y * fz);
        }
    }

    // 2-5. O-H pairs (4 pairs, Coulomb only)
    addCoulOnly(ois,  h1j, p.fcQOH, fOi,  fH1j);
    addCoulOnly(ois,  h2j, p.fcQOH, fOi,  fH2j);
    addCoulOnly(h1is, oj,  p.fcQOH, fH1i, fOj);
    addCoulOnly(h2is, oj,  p.fcQOH, fH2i, fOj);

    // 6-9. H-H pairs (4 pairs, Coulomb only)
    addCoulOnly(h1is, h1j, p.fcQHH, fH1i, fH1j);
    addCoulOnly(h1is, h2j, p.fcQHH, fH1i, fH2j);
    addCoulOnly(h2is, h1j, p.fcQHH, fH2i, fH1j);
    addCoulOnly(h2is, h2j, p.fcQHH, fH2i, fH2j);
}

// Reusable host+device TIP3P water-water pair kernel (computes rigid-molecule shift & calls Core).
template<bool CalcEV, bool SymJ, int EwaldMode = 0>
AA_HD void aaEvalWaterWaterPair(
    float3 oi, float3 h1i, float3 h2i,
    float3 oj, float3 h1j, float3 h2j,
    float3 box, float3 invBox,
    const AaPhysicsParams& p,
    float3& fOi, float3& fH1i, float3& fH2i,
    float3& fOj, float3& fH1j, float3& fH2j,
    double& eLj, double& eCoul,
    double  vir[6],
    double  pairWeight,
    const float* __restrict__ s_g = nullptr,
    float                     lutScale = 0.0f,
    const AaEwaldPoly13*      poly13 = nullptr)
{
    const float sx = aaRintf((oi.x - oj.x) * invBox.x) * box.x;
    const float sy = aaRintf((oi.y - oj.y) * invBox.y) * box.y;
    const float sz = aaRintf((oi.z - oj.z) * invBox.z) * box.z;
    const float3 ois  = make_float3(oi.x - sx,  oi.y - sy,  oi.z - sz);
    const float3 drOO = make_float3(ois.x - oj.x, ois.y - oj.y, ois.z - oj.z);
    const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
    if (r2OO >= p.rOO_cut2) return;
    aaEvalWaterWaterPairCore<CalcEV, SymJ, EwaldMode>(
        ois, make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz), make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz),
        oj, h1j, h2j, drOO, r2OO, p, fOi, fH1i, fH2i, fOj, fH1j, fH2j, eLj, eCoul, vir, pairWeight, s_g, lutScale, poly13);
}

// Reusable host+device intra-water Ewald exclusion correction (O-H1, O-H2, H1-H2).
template<bool CalcEV>
AA_HD void aaEvalWaterIntraExcl(
    float3 oi, float3 h1i, float3 h2i,
    float3 box, float3 invBox,
    const AaPhysicsParams& p,
    float3& fO, float3& fH1, float3& fH2,
    double& eExcl,
    double  vir[6])
{
    auto addExcl = [&](float3 a, float3 b, float fcQ, float3& fa, float3& fb) {
        const float3 dr  = aaMinImage(a, b, box, invBox);
        const float r2   = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
        const float invR = aaRsqrtf(r2);
        float vFac       = 0.0f;
        const float fE   = fcQ * aaEwaldExclKernel<CalcEV>(
            r2, invR, p.ewaldBeta, p.ewaldBeta2, p.ewaldBeta3, vFac);
        const float fx = fE * dr.x;
        const float fy = fE * dr.y;
        const float fz = fE * dr.z;
        fa.x += fx; fa.y += fy; fa.z += fz;
        fb.x -= fx; fb.y -= fy; fb.z -= fz;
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
    };
    addExcl(oi,  h1i, p.fcQOH, fO,  fH1);
    addExcl(oi,  h2i, p.fcQOH, fO,  fH2);
    addExcl(h1i, h2i, p.fcQHH, fH1, fH2);
}

#ifdef __CUDACC__

AA_D void aaSubWarpReduce8(float3& v)
{
    v.x += __shfl_down_sync(0xffffffffU, v.x, 4, 8);
    v.y += __shfl_down_sync(0xffffffffU, v.y, 4, 8);
    v.z += __shfl_down_sync(0xffffffffU, v.z, 4, 8);
    v.x += __shfl_down_sync(0xffffffffU, v.x, 2, 8);
    v.y += __shfl_down_sync(0xffffffffU, v.y, 2, 8);
    v.z += __shfl_down_sync(0xffffffffU, v.z, 2, 8);
    v.x += __shfl_down_sync(0xffffffffU, v.x, 1, 8);
    v.y += __shfl_down_sync(0xffffffffU, v.y, 1, 8);
    v.z += __shfl_down_sync(0xffffffffU, v.z, 1, 8);
}

AA_D void aaSubWarpReduce4(float3& v)
{
    v.x += __shfl_down_sync(0xffffffffU, v.x, 2, 4);
    v.y += __shfl_down_sync(0xffffffffU, v.y, 2, 4);
    v.z += __shfl_down_sync(0xffffffffU, v.z, 2, 4);
    v.x += __shfl_down_sync(0xffffffffU, v.x, 1, 4);
    v.y += __shfl_down_sync(0xffffffffU, v.y, 1, 4);
    v.z += __shfl_down_sync(0xffffffffU, v.z, 1, 4);
}

// -----------------------------------------------------------------------------
// M5-1b Full-List TIP3P Water-Water Kernel: 8 threads per i-water, ZERO force atomics!
//   - 100% BRANCHLESS FSEL on r2 < p.rc2 in !CalcEV (no warp divergence!)
//   - EwaldMode 4: Ultra-Compact Cubic-64 (1 KB smem, 1 LDS.128 + 3 FMAs, 2.08e-7 <= 1e-6!)
//                  launched at BlockSize=64 (16 blocks/SM -> 878 blocks on 66 SMs = 1 SINGLE WAVE!)
//   - EwaldMode 1: Minimax N=1536 LUT (6 KB smem, 8 blocks/SM)
//   - EwaldMode 2: Zero-Smem Poly13 (0 B smem, BlockSize=64, 16 blocks/SM -> 1 SINGLE WAVE!)
// -----------------------------------------------------------------------------
template<bool CalcEV, int EwaldMode = 0, int BlockSize = (!CalcEV && EwaldMode == 4) ? 64 : 128, int MinBlocks = CalcEV ? 2 : (BlockSize == 64 ? 16 : 8)>
__global__ void __launch_bounds__(BlockSize, MinBlocks) aaWaterWaterNbFullKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint32_t* __restrict__   d_innerWW,
    const int* __restrict__        d_innerCountWW,
    int                            maxInnerWW,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG = nullptr,
    AaEwaldPoly13                  poly13 = AaEwaldPoly13{},
    const float2* __restrict__     d_ewaldG2 = nullptr,
    const float4* __restrict__     d_ewaldC64 = nullptr,
    const int* __restrict__        d_coreCountWW = nullptr)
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

    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int i     = tid >> 3;      // 1 water per 8 lanes
    const int lane8 = tid & 7;

    double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    float3 fOi  = make_float3(0.0f, 0.0f, 0.0f);
    float3 fH1i = make_float3(0.0f, 0.0f, 0.0f);
    float3 fH2i = make_float3(0.0f, 0.0f, 0.0f);

    if (i < W.nWaters)
    {
        const AaBoxState b = *d_box;
        const float4 o4  = __ldg(&W.wO[i]);
        const float4 h14 = __ldg(&W.wH1[i]);
        const float4 h24 = __ldg(&W.wH2[i]);
        const float3 oi  = make_float3(o4.x,  o4.y,  o4.z);
        const float3 h1i = make_float3(h14.x, h14.y, h14.z);
        const float3 h2i = make_float3(h24.x, h24.y, h24.z);

        float3 dummy = make_float3(0.0f, 0.0f, 0.0f);

        const int cnt   = d_innerCountWW[i];
        const int nCore = (d_coreCountWW != nullptr) ? d_coreCountWW[i] : cnt;
        const uint32_t* const nbrRow = d_innerWW + size_t(i) * size_t(maxInnerWW);
        // Zone A (Core, [0..nCore)): 100% branchless FSEL 9-pair evaluator!
        for (int k = lane8; k < nCore; k += 8)
        {
            const int j = int(__ldg(&nbrRow[k]));
            const float4 jo4 = __ldg(&W.wO[j]);
            const float sx   = rintf((oi.x - jo4.x) * b.invBox.x) * b.box.x;
            const float sy   = rintf((oi.y - jo4.y) * b.invBox.y) * b.box.y;
            const float sz   = rintf((oi.z - jo4.z) * b.invBox.z) * b.box.z;
            const float3 ois  = make_float3(oi.x - sx, oi.y - sy, oi.z - sz);
            const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
            const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
            if (r2OO < p.rOO_cut2)
            {
                const float4 jh14 = __ldg(&W.wH1[j]);
                const float4 jh24 = __ldg(&W.wH2[j]);
                aaEvalWaterWaterPairCore<CalcEV, false, EwaldMode, false>(
                    ois, make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz), make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz),
                    make_float3(jo4.x, jo4.y, jo4.z), make_float3(jh14.x, jh14.y, jh14.z), make_float3(jh24.x, jh24.y, jh24.z),
                    drOO, r2OO, p,
                    fOi, fH1i, fH2i, dummy, dummy, dummy,
                    eLj, eCoul, vir, 0.5, s_g, lutScale, &poly13, s_g2, s_c64, cubicScale);
            }
        }

        // Zone B (Outer Shell, [nCore..cnt)): single-body H-pair mask drain + exact O-O fallback (ZERO CoreGuaranteed drop!)
        // NEON 1210 / LYRA 1209: rOH_max = rc + max(dOH, 0.105) + 0.005 = 1.310 nm (literal >= 5 pm margin over max stretched O-H!)
        const float rOH_max  = p.rc + fmaxf(p.dOH, 0.105f) + 0.005f;
        const float rOH_max2 = rOH_max * rOH_max;
        auto evalEwaldForce = [&](float r2, float invR, float fcQ) -> float {
            float fScalar;
            if constexpr (EwaldMode == 4)
            {
                if constexpr (CalcEV)
                {
                    float vFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(
                        r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                    eCoul += 0.5 * double(fcQ * vFac);
                }
                fScalar = aaEwaldDirectForceCubic64(r2, invR, cubicScale, s_c64);
            }
            else if constexpr (EwaldMode == 3)
            {
                if constexpr (CalcEV)
                {
                    float vFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(
                        r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                    eCoul += 0.5 * double(fcQ * vFac);
                }
                fScalar = aaEwaldDirectForceLut1536F2(r2, invR, lutScale, s_g2);
            }
            else if constexpr (EwaldMode == 2)
            {
                if constexpr (CalcEV)
                {
                    float vFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(
                        r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                    eCoul += 0.5 * double(fcQ * vFac);
                }
                fScalar = aaEwaldDirectForcePoly13(r2, invR, poly13);
            }
            else if constexpr (EwaldMode == 1)
            {
                if constexpr (CalcEV)
                {
                    float vFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(
                        r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                    eCoul += 0.5 * double(fcQ * vFac);
                }
                fScalar = aaEwaldDirectForceLut1536(r2, invR, lutScale, s_g);
            }
            else
            {
                float vFac = 0.0f;
                fScalar = aaEwaldDirectKernel<CalcEV>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                if constexpr (CalcEV) eCoul += 0.5 * double(fcQ * vFac);
            }
            return fcQ * fScalar;
        };

        for (int k = nCore + lane8; k < cnt; k += 8)
        {
            const int j = int(__ldg(&nbrRow[k]));
            const float4 jo4 = __ldg(&W.wO[j]);
            const float sx   = rintf((oi.x - jo4.x) * b.invBox.x) * b.box.x;
            const float sy   = rintf((oi.y - jo4.y) * b.invBox.y) * b.box.y;
            const float sz   = rintf((oi.z - jo4.z) * b.invBox.z) * b.box.z;
            const float3 ois  = make_float3(oi.x - sx, oi.y - sy, oi.z - sz);
            const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
            const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
            if (r2OO < p.rOO_cut2)
            {
                const float3 h1is = make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz);
                const float3 h2is = make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz);
                const float3 oj   = make_float3(jo4.x, jo4.y, jo4.z);
                const float4 jh14 = __ldg(&W.wH1[j]);
                const float4 jh24 = __ldg(&W.wH2[j]);
                const float3 h1j  = make_float3(jh14.x, jh14.y, jh14.z);
                const float3 h2j  = make_float3(jh24.x, jh24.y, jh24.z);

                // Exact O-O fallback (guarantees 100% exactness even if a water in Shell moved inside rc!)
                if (r2OO < p.rc2)
                {
                    const float invR = aaRsqrtf(r2OO);
                    float vLj = 0.0f;
                    const float fLj  = aaForceSwitchLJKernel<CalcEV>(r2OO, invR, p.c6OO, p.c12OO, p, vLj);
                    const float fC   = evalEwaldForce(r2OO, invR, p.fcQOO);
                    const float fTot = fLj + fC;
                    const float fx = fTot * drOO.x, fy = fTot * drOO.y, fz = fTot * drOO.z;
                    fOi.x += fx; fOi.y += fy; fOi.z += fz;
                    if constexpr (CalcEV)
                    {
                        eLj    += 0.5 * double(vLj);
                        vir[0] += -0.25 * double(drOO.x * fx);
                        vir[1] += -0.25 * double(drOO.y * fy);
                        vir[2] += -0.25 * double(drOO.z * fz);
                        vir[3] += -0.25 * double(drOO.x * fy);
                        vir[4] += -0.25 * double(drOO.x * fz);
                        vir[5] += -0.25 * double(drOO.y * fz);
                    }
                }

                // Exact 8-bit H-pair hit mask (O-H skipped only when geometrically impossible: r2OO >= rOH_max^2!)
                auto dist2 = [](float3 a, float3 c) {
                    const float dx = a.x - c.x, dy = a.y - c.y, dz = a.z - c.z;
                    return dx * dx + dy * dy + dz * dz;
                };
                uint32_t hMask = 0U;
                if (r2OO < rOH_max2)
                {
                    if (dist2(ois,  h1j) < p.rc2) hMask |= 1U << 0;
                    if (dist2(ois,  h2j) < p.rc2) hMask |= 1U << 1;
                    if (dist2(h1is, oj)  < p.rc2) hMask |= 1U << 2;
                    if (dist2(h2is, oj)  < p.rc2) hMask |= 1U << 3;
                }
                if (dist2(h1is, h1j) < p.rc2) hMask |= 1U << 4;
                if (dist2(h1is, h2j) < p.rc2) hMask |= 1U << 5;
                if (dist2(h2is, h1j) < p.rc2) hMask |= 1U << 6;
                if (dist2(h2is, h2j) < p.rc2) hMask |= 1U << 7;

                while (hMask != 0U)
                {
                    const int bit = __ffs(int(hMask)) - 1;
                    hMask &= (hMask - 1U);
                    float3 a = ois, c = h1j;
                    float fcQ = p.fcQOH;
                    int dst = 0; // 0=fOi, 1=fH1i, 2=fH2i
                    if      (bit == 1) { a = ois;  c = h2j; fcQ = p.fcQOH; dst = 0; }
                    else if (bit == 2) { a = h1is; c = oj;  fcQ = p.fcQOH; dst = 1; }
                    else if (bit == 3) { a = h2is; c = oj;  fcQ = p.fcQOH; dst = 2; }
                    else if (bit == 4) { a = h1is; c = h1j; fcQ = p.fcQHH; dst = 1; }
                    else if (bit == 5) { a = h1is; c = h2j; fcQ = p.fcQHH; dst = 1; }
                    else if (bit == 6) { a = h2is; c = h1j; fcQ = p.fcQHH; dst = 2; }
                    else if (bit == 7) { a = h2is; c = h2j; fcQ = p.fcQHH; dst = 2; }
                    const float3 dr  = make_float3(a.x - c.x, a.y - c.y, a.z - c.z);
                    const float r2   = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
                    const float invR = aaRsqrtf(r2);
                    const float fC   = evalEwaldForce(r2, invR, fcQ);
                    const float fx   = fC * dr.x, fy = fC * dr.y, fz = fC * dr.z;
                    if      (dst == 0) { fOi.x  += fx; fOi.y  += fy; fOi.z  += fz; }
                    else if (dst == 1) { fH1i.x += fx; fH1i.y += fy; fH1i.z += fz; }
                    else               { fH2i.x += fx; fH2i.y += fy; fH2i.z += fz; }
                    if constexpr (CalcEV)
                    {
                        vir[0] += -0.25 * double(dr.x * fx);
                        vir[1] += -0.25 * double(dr.y * fy);
                        vir[2] += -0.25 * double(dr.z * fz);
                        vir[3] += -0.25 * double(dr.x * fy);
                        vir[4] += -0.25 * double(dr.x * fz);
                        vir[5] += -0.25 * double(dr.y * fz);
                    }
                }
            }
        }

        // Intra-water Ewald exclusions evaluated once by lane8 == 0
        if (lane8 == 0)
        {
            aaEvalWaterIntraExcl<CalcEV>(oi, h1i, h2i, b.box, b.invBox, p, fOi, fH1i, fH2i, eExcl, vir);
        }
    }

    // Warp-uniform shuffle outside if (i < W.nWaters) so partial tail warps (7018 % 4 != 0) never deadlock on sm_70+!
    aaSubWarpReduce8(fOi);
    aaSubWarpReduce8(fH1i);
    aaSubWarpReduce8(fH2i);

    if (i < W.nWaters && lane8 == 0)
    {
        // Write directly (solute-water runs AFTER this kernel on streamMain and atomicAdds onto fNb*)
        W.fNbO[i]  = make_float4(fOi.x,  fOi.y,  fOi.z,  0.0f);
        W.fNbH1[i] = make_float4(fH1i.x, fH1i.y, fH1i.z, 0.0f);
        W.fNbH2[i] = make_float4(fH2i.x, fH2i.y, fH2i.z, 0.0f);
    }

    if constexpr (CalcEV)
    {
        // Block-level FP64 reduction into AaAccumulators (only runs on energy/virial steps)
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
            // Self energy -> kEnerCoulSelf (Coulomb SR); net-charge background -> kEnerCoulBackground (Coul. recip.)
            if (blockIdx.x == 0)
            {
                aaAtomicAddDouble(&d_acc->energy[kEnerCoulSelf], double(p.ewaldSelfEnergy));
                if (fabsf(p.totalCharge) > 1.0e-4f)
                {
                    const AaBoxState b = *d_box;
                    const double q2    = double(p.totalCharge) * double(p.totalCharge);
                    const double vBg   = -double(p.fc) * kPi * q2 / (2.0 * double(p.ewaldBeta2) * double(b.volume));
                    aaAtomicAddDouble(&d_acc->energy[kEnerCoulBackground], vBg);
                    // Track A mirrors upstream ewald_charge_correction(): vc = -E_bg/V per diagonal (spec §2)
                    const double vc = -vBg / double(b.volume);
                    aaAtomicAddDouble(&d_acc->virialPme[0], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[1], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[2], vc);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// M3 Half-List Newton-3rd-Law TIP3P Water-Water Kernel: 8 threads per i-water (2x fewer pairs + full SM saturation!).
// Uses exact parity-balanced half-list (~206 +/- 12 pairs/water -> ~26 pairs/lane, 439 blocks on 66 SMs!).
// Requires W.fNbO/H1/H2 pre-zeroed before launch (done by fused K5 integrator on previous step!).
// -----------------------------------------------------------------------------
template<bool CalcEV, int EwaldMode = 0, int MinBlocks = CalcEV ? 2 : 8>
__global__ void __launch_bounds__(128, MinBlocks) aaWaterWaterNbHalfKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint32_t* __restrict__   d_innerWW,
    const int* __restrict__        d_innerCountWW,
    int                            maxInnerWW,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG = nullptr,
    AaEwaldPoly13                  poly13 = AaEwaldPoly13{})
{
    __shared__ float s_g[(EwaldMode == 1) ? kEwaldLutSize : 1];
    const float lutScale = float(kEwaldLutN) / p.rc2;
    if constexpr (EwaldMode == 1)
    {
        for (int k = threadIdx.x; k < kEwaldLutSize; k += blockDim.x)
        {
            s_g[k] = __ldg(&d_ewaldG[k]);
        }
        __syncthreads();
    }

    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int i     = tid >> 3;      // 1 water per 8 lanes (439 blocks on 66 SMs!)
    const int lane8 = tid & 7;

    double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    float3 fOi  = make_float3(0.0f, 0.0f, 0.0f);
    float3 fH1i = make_float3(0.0f, 0.0f, 0.0f);
    float3 fH2i = make_float3(0.0f, 0.0f, 0.0f);

    if (i < W.nWaters)
    {
        const AaBoxState b = *d_box;
        const float4 o4  = __ldg(&W.wO[i]);
        const float4 h14 = __ldg(&W.wH1[i]);
        const float4 h24 = __ldg(&W.wH2[i]);
        const float3 oi  = make_float3(o4.x,  o4.y,  o4.z);
        const float3 h1i = make_float3(h14.x, h14.y, h14.z);
        const float3 h2i = make_float3(h24.x, h24.y, h24.z);

        const int cnt  = d_innerCountWW[i];
        const uint32_t* const nbrRow = d_innerWW + size_t(i) * size_t(maxInnerWW);
        for (int k = lane8; k < cnt; k += 8)
        {
            const int j = int(nbrRow[k]);
            const float4 jo4 = __ldg(&W.wO[j]);
            const float sx   = rintf((oi.x - jo4.x) * b.invBox.x) * b.box.x;
            const float sy   = rintf((oi.y - jo4.y) * b.invBox.y) * b.box.y;
            const float sz   = rintf((oi.z - jo4.z) * b.invBox.z) * b.box.z;
            const float3 ois  = make_float3(oi.x - sx, oi.y - sy, oi.z - sz);
            const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
            const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
            if (r2OO < p.rOO_cut2)
            {
                const float4 jh14 = __ldg(&W.wH1[j]);
                const float4 jh24 = __ldg(&W.wH2[j]);
                float3 fOj  = make_float3(0.0f, 0.0f, 0.0f);
                float3 fH1j = make_float3(0.0f, 0.0f, 0.0f);
                float3 fH2j = make_float3(0.0f, 0.0f, 0.0f);

                aaEvalWaterWaterPairCore<CalcEV, true, EwaldMode>(
                    ois, make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz), make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz),
                    make_float3(jo4.x, jo4.y, jo4.z), make_float3(jh14.x, jh14.y, jh14.z), make_float3(jh24.x, jh24.y, jh24.z),
                    drOO, r2OO, p,
                    fOi, fH1i, fH2i,
                    fOj, fH1j, fH2j,
                    eLj, eCoul, vir, 1.0, s_g, lutScale, &poly13);

                if (fOj.x != 0.0f || fOj.y != 0.0f || fOj.z != 0.0f)
                {
                    atomicAdd(&W.fNbO[j].x,  fOj.x);  atomicAdd(&W.fNbO[j].y,  fOj.y);  atomicAdd(&W.fNbO[j].z,  fOj.z);
                }
                if (fH1j.x != 0.0f || fH1j.y != 0.0f || fH1j.z != 0.0f)
                {
                    atomicAdd(&W.fNbH1[j].x, fH1j.x); atomicAdd(&W.fNbH1[j].y, fH1j.y); atomicAdd(&W.fNbH1[j].z, fH1j.z);
                }
                if (fH2j.x != 0.0f || fH2j.y != 0.0f || fH2j.z != 0.0f)
                {
                    atomicAdd(&W.fNbH2[j].x, fH2j.x); atomicAdd(&W.fNbH2[j].y, fH2j.y); atomicAdd(&W.fNbH2[j].z, fH2j.z);
                }
            }
        }

        if (lane8 == 0)
        {
            aaEvalWaterIntraExcl<CalcEV>(oi, h1i, h2i, b.box, b.invBox, p, fOi, fH1i, fH2i, eExcl, vir);
        }
    }

    // Warp-uniform shuffle outside if (i < W.nWaters) so partial tail warps (7018 % 4 != 0) never deadlock on sm_70+!
    aaSubWarpReduce8(fOi);
    aaSubWarpReduce8(fH1i);
    aaSubWarpReduce8(fH2i);

    if (i < W.nWaters && lane8 == 0)
    {
        atomicAdd(&W.fNbO[i].x,  fOi.x);  atomicAdd(&W.fNbO[i].y,  fOi.y);  atomicAdd(&W.fNbO[i].z,  fOi.z);
        atomicAdd(&W.fNbH1[i].x, fH1i.x); atomicAdd(&W.fNbH1[i].y, fH1i.y); atomicAdd(&W.fNbH1[i].z, fH1i.z);
        atomicAdd(&W.fNbH2[i].x, fH2i.x); atomicAdd(&W.fNbH2[i].y, fH2i.y); atomicAdd(&W.fNbH2[i].z, fH2i.z);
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
                aaAtomicAddDouble(&d_acc->energy[kEnerCoulSelf], double(p.ewaldSelfEnergy));
                if (fabsf(p.totalCharge) > 1.0e-4f)
                {
                    const AaBoxState b = *d_box;
                    const double q2    = double(p.totalCharge) * double(p.totalCharge);
                    const double vBg   = -double(p.fc) * kPi * q2 / (2.0 * double(p.ewaldBeta2) * double(b.volume));
                    aaAtomicAddDouble(&d_acc->energy[kEnerCoulBackground], vBg);
                    // Track A mirrors upstream ewald_charge_correction(): vc = -E_bg/V per diagonal (spec §2)
                    const double vc = -vBg / double(b.volume);
                    aaAtomicAddDouble(&d_acc->virialPme[0], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[1], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[2], vc);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// M5u Pillar 1 (FullCoreShell-Turbo): Separate Lean Core + Warp-Compacted Shell
//   - water_mode="full" ONLY (ZERO atomics, ATOMS=0, RED=0, 0-bit fixed-list repeatable!)
//   - Kernel 1 (Core): 8 lanes/water (128 thr/blk = 16 waters/blk) on d_innerWW[0..nCore),
//     lean ~370-insn pair body + intra-water exclusions (overwrites W.fNb*).
//   - Kernel 2 (ShellCompacted): 1 warp (32 lanes) = 1 i-water (128 thr/blk = 4 waters/blk)
//     scanning d_innerWW[nCore..nTot), screening 8 H-pair r^2 distances (with rOH_max = 1.310 nm
//     and exact r2OO < p.rc2 O-O fallback), compacting active H-pairs into a 64-slot warp smem
//     queue (flushed in full 32-lane batches into lane-private fO/fH1/fH2 regs -> ZERO ATOMS,
//     ZERO RED, 100% warp lane utilization, ONE warp-shuffle reduction per water!).
// -----------------------------------------------------------------------------
template<bool CalcEV, int EwaldMode = 1>
__global__ void __launch_bounds__(128, CalcEV ? 2 : 8) aaWaterWaterCoreFullNbKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint32_t* __restrict__   d_innerWW,
    const int* __restrict__        d_coreCountWW,
    int                            maxInnerWW,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG = nullptr,
    AaEwaldPoly13                  poly13 = AaEwaldPoly13{},
    const float4* __restrict__     d_ewaldC64 = nullptr)
{
    __shared__ float  s_g[(EwaldMode == 1) ? kEwaldLutSize : 1];
    __shared__ float4 s_c64[(EwaldMode == 4) ? kEwaldCubicN : 1];
    const float lutScale   = float(kEwaldLutN) / p.rc2;
    const float cubicScale = float(kEwaldCubicN) / p.rc2;
    if constexpr (EwaldMode == 1)
    {
        for (int k = threadIdx.x; k < kEwaldLutSize; k += 128) s_g[k] = __ldg(&d_ewaldG[k]);
        __syncthreads();
    }
    else if constexpr (EwaldMode == 4)
    {
        for (int k = threadIdx.x; k < kEwaldCubicN; k += 128) s_c64[k] = __ldg(&d_ewaldC64[k]);
        __syncthreads();
    }

    const int tid   = blockIdx.x * 128 + threadIdx.x;
    const int i     = tid >> 3;
    const int lane8 = tid & 7;

    double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    float3 fOi  = make_float3(0.0f, 0.0f, 0.0f);
    float3 fH1i = make_float3(0.0f, 0.0f, 0.0f);
    float3 fH2i = make_float3(0.0f, 0.0f, 0.0f);
    float3 oi   = make_float3(0.0f, 0.0f, 0.0f);
    float3 h1i  = make_float3(0.0f, 0.0f, 0.0f);
    float3 h2i  = make_float3(0.0f, 0.0f, 0.0f);
    const AaBoxState b = *d_box;

    if (i < W.nWaters)
    {
        const float4 io4   = __ldg(&W.wO[i]);
        const float4 ih14  = __ldg(&W.wH1[i]);
        const float4 ih24  = __ldg(&W.wH2[i]);
        oi  = make_float3(io4.x, io4.y, io4.z);
        h1i = make_float3(ih14.x, ih14.y, ih14.z);
        h2i = make_float3(ih24.x, ih24.y, ih24.z);

        float3 dummy = make_float3(0.0f, 0.0f, 0.0f);

        const int nCore = d_coreCountWW[i];
        const uint32_t* const nbrRow = d_innerWW + size_t(i) * size_t(maxInnerWW);
        for (int k = lane8; k < nCore; k += 8)
        {
            const int j      = int(__ldg(&nbrRow[k]));
            const float4 jo4 = __ldg(&W.wO[j]);
            const float sx   = rintf((oi.x - jo4.x) * b.invBox.x) * b.box.x;
            const float sy   = rintf((oi.y - jo4.y) * b.invBox.y) * b.box.y;
            const float sz   = rintf((oi.z - jo4.z) * b.invBox.z) * b.box.z;
            const float3 ois  = make_float3(oi.x - sx, oi.y - sy, oi.z - sz);
            const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
            const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
            if (r2OO < p.rOO_cut2)
            {
                const float4 jh14 = __ldg(&W.wH1[j]);
                const float4 jh24 = __ldg(&W.wH2[j]);
                aaEvalWaterWaterPairCore<CalcEV, false, EwaldMode, false>(
                    ois, make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz), make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz),
                    make_float3(jo4.x, jo4.y, jo4.z), make_float3(jh14.x, jh14.y, jh14.z), make_float3(jh24.x, jh24.y, jh24.z),
                    drOO, r2OO, p,
                    fOi, fH1i, fH2i, dummy, dummy, dummy,
                    eLj, eCoul, vir, 0.5, s_g, lutScale, &poly13, nullptr, s_c64, cubicScale);
            }
        }
    }

    // All 32 warp lanes participate cleanly in the 8-lane butterfly shuffle (safe on partial tail warp!)
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
    {
        fOi.x  += __shfl_down_sync(0xffffffffU, fOi.x,  off, 8);
        fOi.y  += __shfl_down_sync(0xffffffffU, fOi.y,  off, 8);
        fOi.z  += __shfl_down_sync(0xffffffffU, fOi.z,  off, 8);
        fH1i.x += __shfl_down_sync(0xffffffffU, fH1i.x, off, 8);
        fH1i.y += __shfl_down_sync(0xffffffffU, fH1i.y, off, 8);
        fH1i.z += __shfl_down_sync(0xffffffffU, fH1i.z, off, 8);
        fH2i.x += __shfl_down_sync(0xffffffffU, fH2i.x, off, 8);
        fH2i.y += __shfl_down_sync(0xffffffffU, fH2i.y, off, 8);
        fH2i.z += __shfl_down_sync(0xffffffffU, fH2i.z, off, 8);
    }

    if (i < W.nWaters && lane8 == 0)
    {
        aaEvalWaterIntraExcl<CalcEV>(oi, h1i, h2i, b.box, b.invBox, p, fOi, fH1i, fH2i, eExcl, vir);
        W.fNbO[i]  = make_float4(fOi.x,  fOi.y,  fOi.z,  0.0f);
        W.fNbH1[i] = make_float4(fH1i.x, fH1i.y, fH1i.z, 0.0f);
        W.fNbH2[i] = make_float4(fH2i.x, fH2i.y, fH2i.z, 0.0f);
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
        for (int off = 64; off > 0; off >>= 1)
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
                aaAtomicAddDouble(&d_acc->energy[kEnerCoulSelf], double(p.ewaldSelfEnergy));
                if (fabsf(p.totalCharge) > 1.0e-4f)
                {
                    const AaBoxState b = *d_box;
                    const double q2    = double(p.totalCharge) * double(p.totalCharge);
                    const double vBg   = -double(p.fc) * kPi * q2 / (2.0 * double(p.ewaldBeta2) * double(b.volume));
                    aaAtomicAddDouble(&d_acc->energy[kEnerCoulBackground], vBg);
                    const double vc = -vBg / double(b.volume);
                    aaAtomicAddDouble(&d_acc->virialPme[0], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[1], vc);
                    aaAtomicAddDouble(&d_acc->virialPme[2], vc);
                }
            }
        }
    }
}

template<bool CalcEV, int EwaldMode = 1, bool SkipTailFlush = false, bool CountHits = false>
__global__ void __launch_bounds__(128, CalcEV ? 2 : 6) aaWaterWaterShellCompactedNbKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint32_t* __restrict__   d_innerWW,
    const int* __restrict__        d_coreCountWW,
    const int* __restrict__        d_innerCountWW,
    int                            maxInnerWW,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG = nullptr,
    AaEwaldPoly13                  poly13 = AaEwaldPoly13{},
    const float4* __restrict__     d_ewaldC64 = nullptr,
    int* __restrict__              d_shellEvalHits = nullptr)
{
    [[maybe_unused]] __shared__ float  s_g[(EwaldMode == 1) ? kEwaldLutSize : 1];
    [[maybe_unused]] __shared__ float4 s_c64[(EwaldMode == 4) ? kEwaldCubicN : 1];
    __shared__ float   s_dx[4][64];   // SoA 4 warps x 64 slots -> 0 bank conflicts on 32-lane LDS!
    __shared__ float   s_dy[4][64];
    __shared__ float   s_dz[4][64];
    __shared__ float   s_r2[4][64];
    __shared__ uint8_t s_code[4][64]; // 4 warps x 64 slots x  1 B =   256 B

    const float lutScale   = float(kEwaldLutN) / p.rc2;
    const float cubicScale = float(kEwaldCubicN) / p.rc2;
    if constexpr (EwaldMode == 1)
    {
        for (int k = threadIdx.x; k < kEwaldLutSize; k += 128) s_g[k] = __ldg(&d_ewaldG[k]);
        __syncthreads();
    }
    else if constexpr (EwaldMode == 4)
    {
        for (int k = threadIdx.x; k < kEwaldCubicN; k += 128) s_c64[k] = __ldg(&d_ewaldC64[k]);
        __syncthreads();
    }

    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int i    = (blockIdx.x << 2) + warp;
    if (i >= W.nWaters) return; // warp-uniform exit!

    const int nCore = d_coreCountWW[i];
    const int nTot  = d_innerCountWW[i];
    if (nCore >= nTot) return; // warp-uniform early exit!

    const AaBoxState b = *d_box;
    const float4 io4   = __ldg(&W.wO[i]);
    const float4 ih14  = __ldg(&W.wH1[i]);
    const float4 ih24  = __ldg(&W.wH2[i]);
    const float3 oi    = make_float3(io4.x, io4.y, io4.z);
    const float3 h1i   = make_float3(ih14.x, ih14.y, ih14.z);
    const float3 h2i   = make_float3(ih24.x, ih24.y, ih24.z);

    float3 fOi  = make_float3(0.0f, 0.0f, 0.0f);
    float3 fH1i = make_float3(0.0f, 0.0f, 0.0f);
    float3 fH2i = make_float3(0.0f, 0.0f, 0.0f);
    [[maybe_unused]] double eLj = 0.0, eCoul = 0.0;
    [[maybe_unused]] double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    [[maybe_unused]] int localHits = 0;

    // code encoding: (iAtom << 1) | isHH, where iAtom in {0:O, 1:H1, 2:H2}, isHH in {0:fcQOH, 1:fcQHH}
    auto evalSlot = [&](int slotIdx) {
        if constexpr (CountHits) ++localHits;
        const float   dx   = s_dx[warp][slotIdx];
        const float   dy   = s_dy[warp][slotIdx];
        const float   dz   = s_dz[warp][slotIdx];
        const float   r2   = s_r2[warp][slotIdx];
        const uint8_t code = s_code[warp][slotIdx];
        const float   invR = aaRsqrtf(r2);
        const float   fcQ  = (code & 1U) ? p.fcQHH : p.fcQOH;
        float fScalar;
        if constexpr (EwaldMode == 4)
        {
            if constexpr (CalcEV)
            {
                float vFac = 0.0f;
                (void)aaEwaldDirectKernel<true>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                eCoul += 0.5 * double(fcQ * vFac);
            }
            fScalar = aaEwaldDirectForceCubic64(r2, invR, cubicScale, s_c64);
        }
        else if constexpr (EwaldMode == 2)
        {
            if constexpr (CalcEV)
            {
                float vFac = 0.0f;
                (void)aaEwaldDirectKernel<true>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                eCoul += 0.5 * double(fcQ * vFac);
            }
            fScalar = aaEwaldDirectForcePoly13(r2, invR, poly13);
        }
        else if constexpr (EwaldMode == 1)
        {
            if constexpr (CalcEV)
            {
                float vFac = 0.0f;
                (void)aaEwaldDirectKernel<true>(
                    r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                eCoul += 0.5 * double(fcQ * vFac);
            }
            fScalar = aaEwaldDirectForceLut1536(r2, invR, lutScale, s_g);
        }
        else
        {
            float vFac = 0.0f;
            fScalar = aaEwaldDirectKernel<CalcEV>(
                r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
            if constexpr (CalcEV) eCoul += 0.5 * double(fcQ * vFac);
        }
        const float fC = fcQ * fScalar;
        const float fx = fC * dx;
        const float fy = fC * dy;
        const float fz = fC * dz;
        const int iAtom = int(code >> 1);
        if (iAtom == 0)      { fOi.x  += fx; fOi.y  += fy; fOi.z  += fz; }
        else if (iAtom == 1) { fH1i.x += fx; fH1i.y += fy; fH1i.z += fz; }
        else                 { fH2i.x += fx; fH2i.y += fy; fH2i.z += fz; }
        if constexpr (CalcEV)
        {
            vir[0] += -0.25 * double(dx * fx);
            vir[1] += -0.25 * double(dy * fy);
            vir[2] += -0.25 * double(dz * fz);
            vir[3] += -0.25 * double(dx * fy);
            vir[4] += -0.25 * double(dx * fz);
            vir[5] += -0.25 * double(dy * fz);
        }
    };

    int qN = 0; // warp-uniform queue length, always maintained in [0, 31]
    auto pushHit = [&](bool hit, float3 dr, float r2, uint8_t code) {
        const uint32_t m = __ballot_sync(0xffffffffU, hit);
        if (m != 0U)
        {
            const int cnt = __popc(m);
            if (hit)
            {
                const int pos = qN + __popc(m & ((1U << lane) - 1U));
                s_dx[warp][pos]   = dr.x;
                s_dy[warp][pos]   = dr.y;
                s_dz[warp][pos]   = dr.z;
                s_r2[warp][pos]   = r2;
                s_code[warp][pos] = code;
            }
            qN += cnt;
            if (qN >= 32)
            {
                qN -= 32;
                __syncwarp(0xffffffffU);
                evalSlot(qN + lane);
                __syncwarp(0xffffffffU);
            }
        }
    };

    // NEON 1210 / LYRA 1209 exact safe O-H threshold: 1.310 nm
    const float rOH_max  = p.rc + fmaxf(p.dOH, 0.105f) + 0.005f;
    const float rOH_max2 = rOH_max * rOH_max;
    const uint32_t* const nbrRow = d_innerWW + size_t(i) * size_t(maxInnerWW);

    for (int kBase = nCore; kBase < nTot; kBase += 32)
    {
        const int  k     = kBase + lane;
        const bool valid = (k < nTot);
        float3 ois = make_float3(0.0f, 0.0f, 0.0f);
        float3 h1is = make_float3(0.0f, 0.0f, 0.0f);
        float3 h2is = make_float3(0.0f, 0.0f, 0.0f);
        float3 oj = make_float3(0.0f, 0.0f, 0.0f);
        float3 h1j = make_float3(0.0f, 0.0f, 0.0f);
        float3 h2j = make_float3(0.0f, 0.0f, 0.0f);
        float3 drOO = make_float3(0.0f, 0.0f, 0.0f);
        float r2OO  = 1.0e9f;

        if (valid)
        {
            const int j      = int(__ldg(&nbrRow[k]));
            const float4 jo4 = __ldg(&W.wO[j]);
            const float sx   = rintf((oi.x - jo4.x) * b.invBox.x) * b.box.x;
            const float sy   = rintf((oi.y - jo4.y) * b.invBox.y) * b.box.y;
            const float sz   = rintf((oi.z - jo4.z) * b.invBox.z) * b.box.z;
            ois  = make_float3(oi.x - sx, oi.y - sy, oi.z - sz);
            oj   = make_float3(jo4.x, jo4.y, jo4.z);
            drOO = make_float3(ois.x - oj.x, ois.y - oj.y, ois.z - oj.z);
            r2OO = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
            if (r2OO < p.rOO_cut2)
            {
                const float4 jh14 = __ldg(&W.wH1[j]);
                const float4 jh24 = __ldg(&W.wH2[j]);
                h1is = make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz);
                h2is = make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz);
                h1j  = make_float3(jh14.x, jh14.y, jh14.z);
                h2j  = make_float3(jh24.x, jh24.y, jh24.z);
            }
        }

        // Exact O-O fallback if any pair drifted inside rc between prunes (0% drop guaranteed!)
        if (__any_sync(0xffffffffU, valid && (r2OO < p.rc2)))
        {
            if (valid && (r2OO < p.rc2))
            {
                if constexpr (CountHits) ++localHits;
                const float invR = aaRsqrtf(r2OO);
                float vLj = 0.0f;
                const float fLj = aaForceSwitchLJKernel<CalcEV>(r2OO, invR, p.c6OO, p.c12OO, p, vLj);
                float fCScalar;
                if constexpr (EwaldMode == 4)
                {
                    if constexpr (CalcEV)
                    {
                        float vCFac = 0.0f;
                        (void)aaEwaldDirectKernel<true>(
                            r2OO, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                        eCoul += 0.5 * double(p.fcQOO * vCFac);
                    }
                    fCScalar = aaEwaldDirectForceCubic64(r2OO, invR, cubicScale, s_c64);
                }
                else if constexpr (EwaldMode == 2)
                {
                    if constexpr (CalcEV)
                    {
                        float vCFac = 0.0f;
                        (void)aaEwaldDirectKernel<true>(
                            r2OO, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                        eCoul += 0.5 * double(p.fcQOO * vCFac);
                    }
                    fCScalar = aaEwaldDirectForcePoly13(r2OO, invR, poly13);
                }
                else if constexpr (EwaldMode == 1)
                {
                    if constexpr (CalcEV)
                    {
                        float vCFac = 0.0f;
                        (void)aaEwaldDirectKernel<true>(
                            r2OO, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                        eCoul += 0.5 * double(p.fcQOO * vCFac);
                    }
                    fCScalar = aaEwaldDirectForceLut1536(r2OO, invR, lutScale, s_g);
                }
                else
                {
                    float vCFac = 0.0f;
                    fCScalar = aaEwaldDirectKernel<CalcEV>(
                        r2OO, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
                    if constexpr (CalcEV) eCoul += 0.5 * double(p.fcQOO * vCFac);
                }
                const float fTot = fLj + p.fcQOO * fCScalar;
                const float fx = fTot * drOO.x, fy = fTot * drOO.y, fz = fTot * drOO.z;
                fOi.x += fx; fOi.y += fy; fOi.z += fz;
                if constexpr (CalcEV)
                {
                    eLj    += 0.5 * double(vLj);
                    vir[0] += -0.25 * double(drOO.x * fx);
                    vir[1] += -0.25 * double(drOO.y * fy);
                    vir[2] += -0.25 * double(drOO.z * fz);
                    vir[3] += -0.25 * double(drOO.x * fy);
                    vir[4] += -0.25 * double(drOO.x * fz);
                    vir[5] += -0.25 * double(drOO.y * fz);
                }
            }
        }

        const bool inCut = valid && (r2OO < p.rOO_cut2);
        const bool inOH  = valid && (r2OO < rOH_max2);
        if (__any_sync(0xffffffffU, inOH))
        {
            float3 d0 = make_float3(ois.x  - h1j.x, ois.y  - h1j.y, ois.z  - h1j.z);
            float  r0 = d0.x * d0.x + d0.y * d0.y + d0.z * d0.z;
            pushHit(inOH && (r0 < p.rc2), d0, r0, 0U);

            float3 d1 = make_float3(ois.x  - h2j.x, ois.y  - h2j.y, ois.z  - h2j.z);
            float  r1 = d1.x * d1.x + d1.y * d1.y + d1.z * d1.z;
            pushHit(inOH && (r1 < p.rc2), d1, r1, 0U);

            float3 d2 = make_float3(h1is.x - oj.x,  h1is.y - oj.y,  h1is.z - oj.z);
            float  r2 = d2.x * d2.x + d2.y * d2.y + d2.z * d2.z;
            pushHit(inOH && (r2 < p.rc2), d2, r2, 2U);

            float3 d3 = make_float3(h2is.x - oj.x,  h2is.y - oj.y,  h2is.z - oj.z);
            float  r3 = d3.x * d3.x + d3.y * d3.y + d3.z * d3.z;
            pushHit(inOH && (r3 < p.rc2), d3, r3, 4U);
        }
        if (__any_sync(0xffffffffU, inCut))
        {
            float3 d4 = make_float3(h1is.x - h1j.x, h1is.y - h1j.y, h1is.z - h1j.z);
            float  r4 = d4.x * d4.x + d4.y * d4.y + d4.z * d4.z;
            pushHit(inCut && (r4 < p.rc2), d4, r4, 3U);

            float3 d5 = make_float3(h1is.x - h2j.x, h1is.y - h2j.y, h1is.z - h2j.z);
            float  r5 = d5.x * d5.x + d5.y * d5.y + d5.z * d5.z;
            pushHit(inCut && (r5 < p.rc2), d5, r5, 3U);

            float3 d6 = make_float3(h2is.x - h1j.x, h2is.y - h1j.y, h2is.z - h1j.z);
            float  r6 = d6.x * d6.x + d6.y * d6.y + d6.z * d6.z;
            pushHit(inCut && (r6 < p.rc2), d6, r6, 5U);

            float3 d7 = make_float3(h2is.x - h2j.x, h2is.y - h2j.y, h2is.z - h2j.z);
            float  r7 = d7.x * d7.x + d7.y * d7.y + d7.z * d7.z;
            pushHit(inCut && (r7 < p.rc2), d7, r7, 5U);
        }
    }

    // Drain tail [0..qN-1] (SkipTailFlush=true is ONLY for LYRA 1617 §5.1 device-test N-control!)
    if constexpr (!SkipTailFlush)
    {
        if (qN > 0)
        {
            __syncwarp(0xffffffffU);
            if (lane < qN) evalSlot(lane);
        }
    }

    // ONE warp-shuffle reduction per water -> plain non-atomic add onto W.fNb*[i] (ZERO ATOMS, ZERO RED!)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        fOi.x  += __shfl_down_sync(0xffffffffU, fOi.x,  off);
        fOi.y  += __shfl_down_sync(0xffffffffU, fOi.y,  off);
        fOi.z  += __shfl_down_sync(0xffffffffU, fOi.z,  off);
        fH1i.x += __shfl_down_sync(0xffffffffU, fH1i.x, off);
        fH1i.y += __shfl_down_sync(0xffffffffU, fH1i.y, off);
        fH1i.z += __shfl_down_sync(0xffffffffU, fH1i.z, off);
        fH2i.x += __shfl_down_sync(0xffffffffU, fH2i.x, off);
        fH2i.y += __shfl_down_sync(0xffffffffU, fH2i.y, off);
        fH2i.z += __shfl_down_sync(0xffffffffU, fH2i.z, off);
        if constexpr (CountHits)
        {
            localHits += __shfl_down_sync(0xffffffffU, localHits, off);
        }
        if constexpr (CalcEV)
        {
            eLj   += __shfl_down_sync(0xffffffffU, eLj,   off);
            eCoul += __shfl_down_sync(0xffffffffU, eCoul, off);
            for (int c = 0; c < 6; ++c) vir[c] += __shfl_down_sync(0xffffffffU, vir[c], off);
        }
    }

    if (lane == 0)
    {
        float4 fo  = W.fNbO[i];  fo.x  += fOi.x;  fo.y  += fOi.y;  fo.z  += fOi.z;  W.fNbO[i]  = fo;
        float4 fh1 = W.fNbH1[i]; fh1.x += fH1i.x; fh1.y += fH1i.y; fh1.z += fH1i.z; W.fNbH1[i] = fh1;
        float4 fh2 = W.fNbH2[i]; fh2.x += fH2i.x; fh2.y += fH2i.y; fh2.z += fH2i.z; W.fNbH2[i] = fh2;
        if constexpr (CountHits)
        {
            if (d_shellEvalHits != nullptr) atomicAdd(d_shellEvalHits, localHits);
        }
        if constexpr (CalcEV)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerLjSr],   eLj);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulSr], eCoul);
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialForce[c], vir[c]);
        }
    }
}

// Device-test helper for LYRA 1617 §5.1: runs ONLY ShellCompacted (with exact hit counter and optional SkipTailFlush N-control)
template<bool CalcEV, int EwaldMode = 1, bool SkipTailFlush = false, bool CountHits = true>
inline void launchWaterWaterShellOnlyTest(
    AaWaterArrays        W,
    const AaBoxState*    d_box,
    const uint32_t*      d_innerWW,
    const int*           d_coreCountWW,
    const int*           d_innerCountWW,
    int                  maxInnerWW,
    AaPhysicsParams      p,
    AaAccumulators*      d_acc,
    cudaStream_t         stream,
    const float*         d_ewaldG = nullptr,
    AaEwaldPoly13        poly13 = AaEwaldPoly13{},
    const float4*        d_ewaldC64 = nullptr,
    int*                 d_shellEvalHits = nullptr)
{
    if (W.nWaters <= 0) return;
    const int shellBlocks = (W.nWaters + 3) / 4;
    aaWaterWaterShellCompactedNbKernel<CalcEV, EwaldMode, SkipTailFlush, CountHits><<<shellBlocks, 128, 0, stream>>>(
        W, d_box, d_innerWW, d_coreCountWW, d_innerCountWW, maxInnerWW, p, d_acc, d_ewaldG, poly13, d_ewaldC64, d_shellEvalHits);
}

inline void launchWaterWaterCoreShellFullNb(
    AaWaterArrays        W,
    const AaBoxState*    d_box,
    const uint32_t*      d_innerWW,
    const int*           d_coreCountWW,
    const int*           d_innerCountWW,
    int                  maxInnerWW,
    bool                 calcEV,
    AaPhysicsParams      p,
    AaAccumulators*      d_acc,
    cudaStream_t         stream,
    const float*         d_ewaldG = nullptr,
    const AaEwaldPoly13* poly13 = nullptr,
    const float4*        d_ewaldC64 = nullptr)
{
#ifdef GMX5X_AA_LEGACY_M5_MODES
    if (W.nWaters <= 0) return;
    const int coreBlocks  = (W.nWaters * 8 + 127) / 128; // 16 waters/block
    const int shellBlocks = (W.nWaters + 3) / 4;         //  4 waters/block (1 warp/water!)
    if (d_ewaldC64 != nullptr)
    {
        if (calcEV)
        {
            aaWaterWaterCoreFullNbKernel<true,  4><<<coreBlocks,  128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, d_ewaldC64);
            aaWaterWaterShellCompactedNbKernel<true,  4><<<shellBlocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, d_ewaldC64);
        }
        else
        {
            aaWaterWaterCoreFullNbKernel<false, 4><<<coreBlocks,  128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, d_ewaldC64);
            aaWaterWaterShellCompactedNbKernel<false, 4><<<shellBlocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, d_ewaldC64);
        }
    }
    else if (poly13 != nullptr)
    {
        if (calcEV)
        {
            aaWaterWaterCoreFullNbKernel<true,  2><<<coreBlocks,  128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, maxInnerWW, p, d_acc, nullptr, *poly13, nullptr);
            aaWaterWaterShellCompactedNbKernel<true,  2><<<shellBlocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, *poly13, nullptr);
        }
        else
        {
            aaWaterWaterCoreFullNbKernel<false, 2><<<coreBlocks,  128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, maxInnerWW, p, d_acc, nullptr, *poly13, nullptr);
            aaWaterWaterShellCompactedNbKernel<false, 2><<<shellBlocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, *poly13, nullptr);
        }
    }
    else if (d_ewaldG != nullptr)
    {
        if (calcEV)
        {
            aaWaterWaterCoreFullNbKernel<true,  1><<<coreBlocks,  128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, maxInnerWW, p, d_acc, d_ewaldG, AaEwaldPoly13{}, nullptr);
            aaWaterWaterShellCompactedNbKernel<true,  1><<<shellBlocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_innerCountWW, maxInnerWW, p, d_acc, d_ewaldG, AaEwaldPoly13{}, nullptr);
        }
        else
        {
            aaWaterWaterCoreFullNbKernel<false, 1><<<coreBlocks,  128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, maxInnerWW, p, d_acc, d_ewaldG, AaEwaldPoly13{}, nullptr);
            aaWaterWaterShellCompactedNbKernel<false, 1><<<shellBlocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_innerCountWW, maxInnerWW, p, d_acc, d_ewaldG, AaEwaldPoly13{}, nullptr);
        }
    }
    else
    {
        if (calcEV)
        {
            aaWaterWaterCoreFullNbKernel<true,  0><<<coreBlocks,  128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr);
            aaWaterWaterShellCompactedNbKernel<true,  0><<<shellBlocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr);
        }
        else
        {
            aaWaterWaterCoreFullNbKernel<false, 0><<<coreBlocks,  128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr);
            aaWaterWaterShellCompactedNbKernel<false, 0><<<shellBlocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr);
        }
    }
#else
    (void)W; (void)d_box; (void)d_innerWW; (void)d_coreCountWW; (void)d_innerCountWW; (void)maxInnerWW;
    (void)calcEV; (void)p; (void)d_acc; (void)stream; (void)d_ewaldG; (void)poly13; (void)d_ewaldC64;
#endif
}

// -----------------------------------------------------------------------------
// M5v Pillar 2: Lean Single-Kernel Branchless 3-Zone Full Water-Water NB!
//   - water_mode="full" ONLY: 8 lanes/water, 128 thr/blk, ZERO force atomics (ATOM*=0, RED*=0),
//     ZERO smem compaction queues, ZERO ballots, bitwise 0-diff fixed-list repeat!
//   - Partitioned contiguous d_innerWW[i] = [Core 0..nCore) | [Mid nCore..nMid) | [Far nMid..nTot):
//       Zone 1 (Core, < rCorePrune ~1.236 nm): exact 9-pair aaEvalWaterWaterPairCore (CoreGuaranteed=false).
//       Zone 2 (Mid,  1.236..1.336 nm):        skips O-O LJ+Coul (exact r2OO < rc2 fallback!), branchless 4 O-H + 4 H-H.
//       Zone 3 (Far,  1.336..1.446 nm):        skips O-O + 4 O-H (exact r2OO < rOH_max2 fallback!), branchless 4 H-H.
//   - d_zoneStats (optional, only when CountZoneStats==true): [0..2]=core/mid/far hits, [3]=midFbPred, [4]=farFbPred, [5]=midFbSiteHits, [6]=farFbSiteHits.
//   - OnlyZone: 0 = full all-zones + intra-excl + self/bg; 1 = Core only; 2 = Mid only; 3 = Far only (for FP64 zone audit).
// -----------------------------------------------------------------------------
template<bool CalcEV, int EwaldMode = 1, bool DisableMidFb = false, bool DisableFarFb = false, bool CountZoneStats = false, int OnlyZone = 0>
__global__ void __launch_bounds__(128, CalcEV ? 2 : 8) aaWaterWater3ZoneFullNbKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint32_t* __restrict__   d_innerWW,
    const int* __restrict__        d_coreCountWW,
    const int* __restrict__        d_midCountWW,
    const int* __restrict__        d_innerCountWW,
    int                            maxInnerWW,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc,
    const float* __restrict__      d_ewaldG = nullptr,
    AaEwaldPoly13                  poly13 = AaEwaldPoly13{},
    const float4* __restrict__     d_ewaldC64 = nullptr,
    int* __restrict__              d_zoneStats = nullptr)
{
    [[maybe_unused]] __shared__ float  s_g[(EwaldMode == 1) ? kEwaldLutSize : 1];
    [[maybe_unused]] __shared__ float4 s_c64[(EwaldMode == 4) ? kEwaldCubicN : 1];
    const float lutScale   = float(kEwaldLutN) / p.rc2;
    const float cubicScale = float(kEwaldCubicN) / p.rc2;
    if constexpr (EwaldMode == 1)
    {
        for (int k = threadIdx.x; k < kEwaldLutSize; k += blockDim.x) s_g[k] = __ldg(&d_ewaldG[k]);
        __syncthreads();
    }
    else if constexpr (EwaldMode == 4)
    {
        for (int k = threadIdx.x; k < kEwaldCubicN; k += blockDim.x) s_c64[k] = __ldg(&d_ewaldC64[k]);
        __syncthreads();
    }

    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int i     = tid >> 3;      // 1 water per 8 lanes
    const int lane8 = tid & 7;

    [[maybe_unused]] double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    float3 fOi  = make_float3(0.0f, 0.0f, 0.0f);
    float3 fH1i = make_float3(0.0f, 0.0f, 0.0f);
    float3 fH2i = make_float3(0.0f, 0.0f, 0.0f);

    [[maybe_unused]] int hCore = 0, hMid = 0, hFar = 0, cMidFb = 0, cFarFb = 0, cMidFbSite = 0, cFarFbSite = 0;

    if (i < W.nWaters)
    {
        const AaBoxState b = *d_box;
        const float4 o4  = __ldg(&W.wO[i]);
        const float4 h14 = __ldg(&W.wH1[i]);
        const float4 h24 = __ldg(&W.wH2[i]);
        const float3 oi  = make_float3(o4.x,  o4.y,  o4.z);
        const float3 h1i = make_float3(h14.x, h14.y, h14.z);
        const float3 h2i = make_float3(h24.x, h24.y, h24.z);
        float3 dummy     = make_float3(0.0f, 0.0f, 0.0f);

        [[maybe_unused]] const int cnt   = d_innerCountWW[i];
        [[maybe_unused]] const int nCore = (d_coreCountWW != nullptr) ? d_coreCountWW[i] : cnt;
        [[maybe_unused]] const int nMid  = (d_midCountWW  != nullptr) ? d_midCountWW[i]  : cnt;
        const uint32_t* const nbrRow = d_innerWW + size_t(i) * size_t(maxInnerWW);

        // NEON 1210 / LYRA 1209 literal rOH_max = 1.310 nm (>= 5 pm margin over max stretched O-H!)
        [[maybe_unused]] const float rOH_max  = p.rc + fmaxf(p.dOH, 0.105f) + 0.005f;
        [[maybe_unused]] const float rOH_max2 = rOH_max * rOH_max;

        [[maybe_unused]] auto countAll9Hits = [&](float3 ois, float3 h1is, float3 h2is, float3 oj, float3 h1j, float3 h2j, float r2OO) -> int {
            auto chk = [&](float3 a, float3 bPt) -> int {
                const float3 d = make_float3(a.x - bPt.x, a.y - bPt.y, a.z - bPt.z);
                return (d.x * d.x + d.y * d.y + d.z * d.z < p.rc2) ? 1 : 0;
            };
            int h = (r2OO < p.rc2) ? 1 : 0;
            h += chk(ois, h1j) + chk(ois, h2j) + chk(h1is, oj) + chk(h2is, oj);
            h += chk(h1is, h1j) + chk(h1is, h2j) + chk(h2is, h1j) + chk(h2is, h2j);
            return h;
        };

        [[maybe_unused]] auto countOhOoHits = [&](float3 ois, float3 h1is, float3 h2is, float3 oj, float3 h1j, float3 h2j, float r2OO) -> int {
            auto chk = [&](float3 a, float3 bPt) -> int {
                const float3 d = make_float3(a.x - bPt.x, a.y - bPt.y, a.z - bPt.z);
                return (d.x * d.x + d.y * d.y + d.z * d.z < p.rc2) ? 1 : 0;
            };
            return ((r2OO < p.rc2) ? 1 : 0) + chk(ois, h1j) + chk(ois, h2j) + chk(h1is, oj) + chk(h2is, oj);
        };

        [[maybe_unused]] auto addCoulBranchless = [&](float3 a, float3 bPt, float fcQ, float3& fa, int& hitAcc) {
            const float3 dr = make_float3(a.x - bPt.x, a.y - bPt.y, a.z - bPt.z);
            const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
            if constexpr (CountZoneStats)
            {
                if (r2 < p.rc2) ++hitAcc;
            }
            if constexpr (!CalcEV)
            {
                const float invR = aaRsqrtf(r2);
                float fScalar;
                if constexpr (EwaldMode == 4)      fScalar = aaEwaldDirectForceCubic64(r2, invR, cubicScale, s_c64);
                else if constexpr (EwaldMode == 2) fScalar = aaEwaldDirectForcePoly13(r2, invR, poly13);
                else if constexpr (EwaldMode == 1) fScalar = aaEwaldDirectForceLut1536(r2, invR, lutScale, s_g);
                else
                {
                    float vFac = 0.0f;
                    fScalar = aaEwaldDirectKernel<false>(
                        r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                }
                const float fC = (r2 < p.rc2) ? (fcQ * fScalar) : 0.0f;
                fa.x = fmaf(fC, dr.x, fa.x);
                fa.y = fmaf(fC, dr.y, fa.y);
                fa.z = fmaf(fC, dr.z, fa.z);
            }
            else if (r2 < p.rc2)
            {
                const float invR = aaRsqrtf(r2);
                float fScalar;
                if constexpr (EwaldMode == 4)
                {
                    float vFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                    eCoul += 0.5 * double(fcQ * vFac);
                    fScalar = aaEwaldDirectForceCubic64(r2, invR, cubicScale, s_c64);
                }
                else if constexpr (EwaldMode == 2)
                {
                    float vFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                    eCoul += 0.5 * double(fcQ * vFac);
                    fScalar = aaEwaldDirectForcePoly13(r2, invR, poly13);
                }
                else if constexpr (EwaldMode == 1)
                {
                    float vFac = 0.0f;
                    (void)aaEwaldDirectKernel<true>(r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                    eCoul += 0.5 * double(fcQ * vFac);
                    fScalar = aaEwaldDirectForceLut1536(r2, invR, lutScale, s_g);
                }
                else
                {
                    float vFac = 0.0f;
                    fScalar = aaEwaldDirectKernel<true>(r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
                    eCoul += 0.5 * double(fcQ * vFac);
                }
                const float fC = fcQ * fScalar;
                const float fx = fC * dr.x, fy = fC * dr.y, fz = fC * dr.z;
                fa.x += fx; fa.y += fy; fa.z += fz;
                vir[0] += -0.25 * double(dr.x * fx);
                vir[1] += -0.25 * double(dr.y * fy);
                vir[2] += -0.25 * double(dr.z * fz);
                vir[3] += -0.25 * double(dr.x * fy);
                vir[4] += -0.25 * double(dr.x * fz);
                vir[5] += -0.25 * double(dr.y * fz);
            }
        };

        // Zone 1: Core [0 .. nCore) -> exact 9-pair evaluator (all pairs masked, CoreGuaranteed=false)
        if constexpr (OnlyZone == 0 || OnlyZone == 1)
        {
            for (int k = lane8; k < nCore; k += 8)
            {
                const int j = int(__ldg(&nbrRow[k]));
                const float4 jo4 = __ldg(&W.wO[j]);
                const float sx   = rintf((oi.x - jo4.x) * b.invBox.x) * b.box.x;
                const float sy   = rintf((oi.y - jo4.y) * b.invBox.y) * b.box.y;
                const float sz   = rintf((oi.z - jo4.z) * b.invBox.z) * b.box.z;
                const float3 ois  = make_float3(oi.x - sx, oi.y - sy, oi.z - sz);
                const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
                const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
                if (r2OO < p.rOO_cut2)
                {
                    const float4 jh14 = __ldg(&W.wH1[j]);
                    const float4 jh24 = __ldg(&W.wH2[j]);
                    const float3 h1is = make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz);
                    const float3 h2is = make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz);
                    const float3 oj   = make_float3(jo4.x,  jo4.y,  jo4.z);
                    const float3 h1j  = make_float3(jh14.x, jh14.y, jh14.z);
                    const float3 h2j  = make_float3(jh24.x, jh24.y, jh24.z);
                    if constexpr (CountZoneStats) hCore += countAll9Hits(ois, h1is, h2is, oj, h1j, h2j, r2OO);
                    aaEvalWaterWaterPairCore<CalcEV, false, EwaldMode, false>(
                        ois, h1is, h2is, oj, h1j, h2j, drOO, r2OO, p,
                        fOi, fH1i, fH2i, dummy, dummy, dummy,
                        eLj, eCoul, vir, 0.5, s_g, lutScale, &poly13, nullptr, s_c64, cubicScale);
                }
            }
        }

        // Zone 2: Mid [nCore .. nMid) -> skips O-O LJ+Coul with exact r2OO < rc2 fallback; branchless 4 O-H + 4 H-H!
        if constexpr (OnlyZone == 0 || OnlyZone == 2)
        {
            for (int k = nCore + lane8; k < nMid; k += 8)
            {
                const int j = int(__ldg(&nbrRow[k]));
                const float4 jo4 = __ldg(&W.wO[j]);
                const float sx   = rintf((oi.x - jo4.x) * b.invBox.x) * b.box.x;
                const float sy   = rintf((oi.y - jo4.y) * b.invBox.y) * b.box.y;
                const float sz   = rintf((oi.z - jo4.z) * b.invBox.z) * b.box.z;
                const float3 ois  = make_float3(oi.x - sx, oi.y - sy, oi.z - sz);
                const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
                const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
                if (r2OO < p.rOO_cut2)
                {
                    const float4 jh14 = __ldg(&W.wH1[j]);
                    const float4 jh24 = __ldg(&W.wH2[j]);
                    const float3 h1is = make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz);
                    const float3 h2is = make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz);
                    const float3 oj   = make_float3(jo4.x,  jo4.y,  jo4.z);
                    const float3 h1j  = make_float3(jh14.x, jh14.y, jh14.z);
                    const float3 h2j  = make_float3(jh24.x, jh24.y, jh24.z);
                    if constexpr (!DisableMidFb)
                    {
                        if (r2OO < p.rc2)
                        {
                            if constexpr (CountZoneStats)
                            {
                                ++cMidFb;
                                ++cMidFbSite;
                                hMid += countAll9Hits(ois, h1is, h2is, oj, h1j, h2j, r2OO);
                            }
                            aaEvalWaterWaterPairCore<CalcEV, false, EwaldMode, false>(
                                ois, h1is, h2is, oj, h1j, h2j, drOO, r2OO, p,
                                fOi, fH1i, fH2i, dummy, dummy, dummy,
                                eLj, eCoul, vir, 0.5, s_g, lutScale, &poly13, nullptr, s_c64, cubicScale);
                            continue;
                        }
                    }
                    addCoulBranchless(ois,  h1j, p.fcQOH, fOi,  hMid);
                    addCoulBranchless(ois,  h2j, p.fcQOH, fOi,  hMid);
                    addCoulBranchless(h1is, oj,  p.fcQOH, fH1i, hMid);
                    addCoulBranchless(h2is, oj,  p.fcQOH, fH2i, hMid);
                    addCoulBranchless(h1is, h1j, p.fcQHH, fH1i, hMid);
                    addCoulBranchless(h1is, h2j, p.fcQHH, fH1i, hMid);
                    addCoulBranchless(h2is, h1j, p.fcQHH, fH2i, hMid);
                    addCoulBranchless(h2is, h2j, p.fcQHH, fH2i, hMid);
                }
            }
        }

        // Zone 3: Far [nMid .. cnt) -> skips O-O + 4 O-H with exact r2OO < rOH_max2 fallback; branchless 4 H-H ONLY!
        if constexpr (OnlyZone == 0 || OnlyZone == 3)
        {
            for (int k = nMid + lane8; k < cnt; k += 8)
            {
                const int j = int(__ldg(&nbrRow[k]));
                const float4 jo4 = __ldg(&W.wO[j]);
                const float sx   = rintf((oi.x - jo4.x) * b.invBox.x) * b.box.x;
                const float sy   = rintf((oi.y - jo4.y) * b.invBox.y) * b.box.y;
                const float sz   = rintf((oi.z - jo4.z) * b.invBox.z) * b.box.z;
                const float3 ois  = make_float3(oi.x - sx, oi.y - sy, oi.z - sz);
                const float3 drOO = make_float3(ois.x - jo4.x, ois.y - jo4.y, ois.z - jo4.z);
                const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
                if (r2OO < p.rOO_cut2)
                {
                    const float4 jh14 = __ldg(&W.wH1[j]);
                    const float4 jh24 = __ldg(&W.wH2[j]);
                    const float3 h1is = make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz);
                    const float3 h2is = make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz);
                    const float3 h1j  = make_float3(jh14.x, jh14.y, jh14.z);
                    const float3 h2j  = make_float3(jh24.x, jh24.y, jh24.z);
                    if constexpr (!DisableFarFb)
                    {
                        if (r2OO < rOH_max2)
                        {
                            const float3 oj = make_float3(jo4.x, jo4.y, jo4.z);
                            if constexpr (CountZoneStats)
                            {
                                ++cFarFb;
                                cFarFbSite += countOhOoHits(ois, h1is, h2is, oj, h1j, h2j, r2OO);
                                hFar += countAll9Hits(ois, h1is, h2is, oj, h1j, h2j, r2OO);
                            }
                            aaEvalWaterWaterPairCore<CalcEV, false, EwaldMode, false>(
                                ois, h1is, h2is, oj, h1j, h2j, drOO, r2OO, p,
                                fOi, fH1i, fH2i, dummy, dummy, dummy,
                                eLj, eCoul, vir, 0.5, s_g, lutScale, &poly13, nullptr, s_c64, cubicScale);
                            continue;
                        }
                    }
                    addCoulBranchless(h1is, h1j, p.fcQHH, fH1i, hFar);
                    addCoulBranchless(h1is, h2j, p.fcQHH, fH1i, hFar);
                    addCoulBranchless(h2is, h1j, p.fcQHH, fH2i, hFar);
                    addCoulBranchless(h2is, h2j, p.fcQHH, fH2i, hFar);
                }
            }
        }
    }

    aaSubWarpReduce8(fOi);
    aaSubWarpReduce8(fH1i);
    aaSubWarpReduce8(fH2i);

    if (i < W.nWaters && lane8 == 0)
    {
        if constexpr (OnlyZone == 0)
        {
            const AaBoxState b = *d_box;
            const float4 o4  = __ldg(&W.wO[i]);
            const float4 h14 = __ldg(&W.wH1[i]);
            const float4 h24 = __ldg(&W.wH2[i]);
            aaEvalWaterIntraExcl<CalcEV>(
                make_float3(o4.x, o4.y, o4.z), make_float3(h14.x, h14.y, h14.z), make_float3(h24.x, h24.y, h24.z),
                b.box, b.invBox, p, fOi, fH1i, fH2i, eExcl, vir);
        }
        W.fNbO[i]  = make_float4(fOi.x,  fOi.y,  fOi.z,  0.0f);
        W.fNbH1[i] = make_float4(fH1i.x, fH1i.y, fH1i.z, 0.0f);
        W.fNbH2[i] = make_float4(fH2i.x, fH2i.y, fH2i.z, 0.0f);
    }

    if constexpr (CountZoneStats)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            hCore      += __shfl_down_sync(0xffffffffU, hCore,      off);
            hMid       += __shfl_down_sync(0xffffffffU, hMid,       off);
            hFar       += __shfl_down_sync(0xffffffffU, hFar,       off);
            cMidFb     += __shfl_down_sync(0xffffffffU, cMidFb,     off);
            cFarFb     += __shfl_down_sync(0xffffffffU, cFarFb,     off);
            cMidFbSite += __shfl_down_sync(0xffffffffU, cMidFbSite, off);
            cFarFbSite += __shfl_down_sync(0xffffffffU, cFarFbSite, off);
        }
        if ((threadIdx.x & 31) == 0 && d_zoneStats != nullptr)
        {
            if (hCore)      atomicAdd(&d_zoneStats[0], hCore);
            if (hMid)       atomicAdd(&d_zoneStats[1], hMid);
            if (hFar)       atomicAdd(&d_zoneStats[2], hFar);
            if (cMidFb)     atomicAdd(&d_zoneStats[3], cMidFb);
            if (cFarFb)     atomicAdd(&d_zoneStats[4], cFarFb);
            if (cMidFbSite) atomicAdd(&d_zoneStats[5], cMidFbSite);
            if (cFarFbSite) atomicAdd(&d_zoneStats[6], cFarFbSite);
        }
    }

    if constexpr (CalcEV)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            eLj   += __shfl_down_sync(0xffffffffU, eLj,   off);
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
            if constexpr (OnlyZone == 0)
            {
                if (blockIdx.x == 0 && threadIdx.x == 0)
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
}

template<bool CalcEV, int EwaldMode = 1, bool DisableMidFb = false, bool DisableFarFb = false, bool CountZoneStats = true, int OnlyZone = 0>
inline void launchWaterWater3ZoneTest(
    AaWaterArrays        W,
    const AaBoxState*    d_box,
    const uint32_t*      d_innerWW,
    const int*           d_coreCountWW,
    const int*           d_midCountWW,
    const int*           d_innerCountWW,
    int                  maxInnerWW,
    AaPhysicsParams      p,
    AaAccumulators*      d_acc,
    cudaStream_t         stream,
    const float*         d_ewaldG = nullptr,
    AaEwaldPoly13        poly13 = AaEwaldPoly13{},
    const float4*        d_ewaldC64 = nullptr,
    int*                 d_zoneStats = nullptr)
{
    if (W.nWaters <= 0) return;
    const int blocks = (W.nWaters * 8 + 127) / 128;
    aaWaterWater3ZoneFullNbKernel<CalcEV, EwaldMode, DisableMidFb, DisableFarFb, CountZoneStats, OnlyZone><<<blocks, 128, 0, stream>>>(
        W, d_box, d_innerWW, d_coreCountWW, d_midCountWW, d_innerCountWW, maxInnerWW, p, d_acc, d_ewaldG, poly13, d_ewaldC64, d_zoneStats);
}

inline void launchWaterWater3ZoneFullNb(
    AaWaterArrays        W,
    const AaBoxState*    d_box,
    const uint32_t*      d_innerWW,
    const int*           d_coreCountWW,
    const int*           d_midCountWW,
    const int*           d_innerCountWW,
    int                  maxInnerWW,
    bool                 calcEV,
    AaPhysicsParams      p,
    AaAccumulators*      d_acc,
    cudaStream_t         stream,
    const float*         d_ewaldG = nullptr,
    const AaEwaldPoly13* poly13 = nullptr,
    const float4*        d_ewaldC64 = nullptr)
{
#ifdef GMX5X_AA_LEGACY_M5_MODES
    if (W.nWaters <= 0) return;
    const int blocks = (W.nWaters * 8 + 127) / 128;
    if (d_ewaldC64 != nullptr)
    {
        if (calcEV) aaWaterWater3ZoneFullNbKernel<true,  4><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_midCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, d_ewaldC64);
        else        aaWaterWater3ZoneFullNbKernel<false, 4><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_midCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, d_ewaldC64);
    }
    else if (poly13 != nullptr)
    {
        if (calcEV) aaWaterWater3ZoneFullNbKernel<true,  2><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_midCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, *poly13, nullptr);
        else        aaWaterWater3ZoneFullNbKernel<false, 2><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_midCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, *poly13, nullptr);
    }
    else if (d_ewaldG != nullptr)
    {
        if (calcEV) aaWaterWater3ZoneFullNbKernel<true,  1><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_midCountWW, d_innerCountWW, maxInnerWW, p, d_acc, d_ewaldG, AaEwaldPoly13{}, nullptr);
        else        aaWaterWater3ZoneFullNbKernel<false, 1><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_midCountWW, d_innerCountWW, maxInnerWW, p, d_acc, d_ewaldG, AaEwaldPoly13{}, nullptr);
    }
    else
    {
        if (calcEV) aaWaterWater3ZoneFullNbKernel<true,  0><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_midCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr);
        else        aaWaterWater3ZoneFullNbKernel<false, 0><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_coreCountWW, d_midCountWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr);
    }
#else
    (void)W; (void)d_box; (void)d_innerWW; (void)d_coreCountWW; (void)d_midCountWW; (void)d_innerCountWW;
    (void)maxInnerWW; (void)calcEV; (void)p; (void)d_acc; (void)stream; (void)d_ewaldG; (void)poly13; (void)d_ewaldC64;
#endif
}

inline void launchWaterWaterNb(
    AaWaterArrays        W,
    const AaBoxState*    d_box,
    const uint32_t*      d_innerWW,
    const int*           d_innerCountWW,
    int                  maxInnerWW,
    bool                 useHalfList,
    bool                 calcEV,
    AaPhysicsParams      p,
    AaAccumulators*      d_acc,
    cudaStream_t         stream,
    const float*         d_ewaldG = nullptr,
    const AaEwaldPoly13* poly13 = nullptr,
    const float2*        d_ewaldG2 = nullptr,
    const float4*        d_ewaldC64 = nullptr,
    const int*           d_coreCountWW = nullptr)
{
    if (W.nWaters <= 0) return;
#ifdef GMX5X_AA_LEGACY_M5_MODES
    if (useHalfList)
    {
        const int blocks = (W.nWaters * 8 + 127) / 128;
        if (poly13 != nullptr)
        {
            if (calcEV) aaWaterWaterNbHalfKernel<true,  2><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, *poly13);
            else        aaWaterWaterNbHalfKernel<false, 2><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, *poly13);
        }
        else if (d_ewaldG != nullptr)
        {
            if (calcEV) aaWaterWaterNbHalfKernel<true,  1><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, d_ewaldG);
            else        aaWaterWaterNbHalfKernel<false, 1><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, d_ewaldG);
        }
        else
        {
            if (calcEV) aaWaterWaterNbHalfKernel<true,  0><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr);
            else        aaWaterWaterNbHalfKernel<false, 0><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr);
        }
    }
    else
#else
    (void)useHalfList;
#endif
    {
        const int blocks128 = (W.nWaters * 8 + 127) / 128;
        const int blocks64  = (W.nWaters * 8 + 63) / 64;
        if (d_ewaldC64 != nullptr)
        {
            if (calcEV) aaWaterWaterNbFullKernel<true,  4><<<blocks128, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr, d_ewaldC64, d_coreCountWW);
            else        aaWaterWaterNbFullKernel<false, 4><<<blocks64,   64, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr, d_ewaldC64, d_coreCountWW);
        }
        else if (poly13 != nullptr)
        {
            if (calcEV) aaWaterWaterNbFullKernel<true,  2><<<blocks128, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, *poly13, nullptr, nullptr, d_coreCountWW);
            else        aaWaterWaterNbFullKernel<false, 2><<<blocks128, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, *poly13, nullptr, nullptr, d_coreCountWW);
        }
        else if (d_ewaldG2 != nullptr)
        {
            if (calcEV) aaWaterWaterNbFullKernel<true,  3><<<blocks128, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, d_ewaldG2, nullptr, d_coreCountWW);
            else        aaWaterWaterNbFullKernel<false, 3><<<blocks128, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, d_ewaldG2, nullptr, d_coreCountWW);
        }
        else if (d_ewaldG != nullptr)
        {
            if (calcEV) aaWaterWaterNbFullKernel<true,  1><<<blocks128, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, d_ewaldG, AaEwaldPoly13{}, nullptr, nullptr, d_coreCountWW);
            else        aaWaterWaterNbFullKernel<false, 1><<<blocks128, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, d_ewaldG, AaEwaldPoly13{}, nullptr, nullptr, d_coreCountWW);
        }
        else
        {
            if (calcEV) aaWaterWaterNbFullKernel<true,  0><<<blocks128, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr, nullptr, d_coreCountWW);
            else        aaWaterWaterNbFullKernel<false, 0><<<blocks128, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc, nullptr, AaEwaldPoly13{}, nullptr, nullptr, d_coreCountWW);
        }
    }
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_WATER_NB_CUH
