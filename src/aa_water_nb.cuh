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

// Reusable host+device TIP3P water-water pair kernel (exact 1-LJ + 9-Coulomb pair interaction).
// Adds forces on water i (fOi, fH1i, fH2i), optionally subtracts on water j (when SymJ=true),
// and accumulates energy & atomic virial scaled by pairWeight (0.5 for full-list, 1.0 for half-list).
template<bool CalcEV, bool SymJ>
AA_HD void aaEvalWaterWaterPair(
    float3 oi, float3 h1i, float3 h2i,
    float3 oj, float3 h1j, float3 h2j,
    float3 box, float3 invBox,
    const AaPhysicsParams& p,
    float3& fOi, float3& fH1i, float3& fH2i,
    float3& fOj, float3& fH1j, float3& fH2j,
    double& eLj, double& eCoul,
    double  vir[6],
    double  pairWeight)
{
    // Compute minimum-image shift vector ONCE from O_i - O_j (rigid-molecule shift!)
    // Since max intramolecular radius is 0.09572 nm << L/2 (3.0 nm), every atom-atom pair
    // between molecules i and j inside rc=1.20 nm shares the EXACT SAME periodic image shift!
    const float sx = aaRintf((oi.x - oj.x) * invBox.x) * box.x;
    const float sy = aaRintf((oi.y - oj.y) * invBox.y) * box.y;
    const float sz = aaRintf((oi.z - oj.z) * invBox.z) * box.z;

    const float3 ois  = make_float3(oi.x - sx,  oi.y - sy,  oi.z - sz);
    const float3 drOO = make_float3(ois.x - oj.x, ois.y - oj.y, ois.z - oj.z);
    const float r2OO  = drOO.x * drOO.x + drOO.y * drOO.y + drOO.z * drOO.z;
    if (r2OO >= p.rOO_cut2) return;

    const float3 h1is = make_float3(h1i.x - sx, h1i.y - sy, h1i.z - sz);
    const float3 h2is = make_float3(h2i.x - sx, h2i.y - sy, h2i.z - sz);
    const double vScale = -0.5 * pairWeight;

    // Helper lambda for one Coulomb-only pair (H-involving pairs: ZERO LJ!)
    auto addCoulOnly = [&](float3 a, float3 b, float fcQ, float3& fa, float3& fb) {
        const float3 dr = make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
        const float r2  = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
        if (r2 < p.rc2)
        {
            const float invR = aaRsqrtf(r2);
            float vFac = 0.0f;
            const float fC = fcQ * aaEwaldDirectKernel<CalcEV>(
                r2, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vFac);
            const float fx = fC * dr.x;
            const float fy = fC * dr.y;
            const float fz = fC * dr.z;
            fa.x += fx; fa.y += fy; fa.z += fz;
            if (SymJ)
            {
                fb.x -= fx; fb.y -= fy; fb.z -= fz;
            }
            if (CalcEV)
            {
                eCoul  += pairWeight * double(fcQ * vFac);
                vir[0] += vScale * double(dr.x * fx);
                vir[1] += vScale * double(dr.y * fy);
                vir[2] += vScale * double(dr.z * fz);
                vir[3] += vScale * double(dr.x * fy);
                vir[4] += vScale * double(dr.x * fz);
                vir[5] += vScale * double(dr.y * fz);
            }
        }
    };

    // 1. O_i - O_j: BOTH Force-Switch LJ AND Direct Ewald Coulomb
    if (r2OO < p.rc2)
    {
        const float invR = aaRsqrtf(r2OO);
        float vLj = 0.0f, vCFac = 0.0f;
        const float fLj = aaForceSwitchLJKernel<CalcEV>(r2OO, invR, p.c6OO, p.c12OO, p, vLj);
        const float fC  = p.fcQOO * aaEwaldDirectKernel<CalcEV>(
            r2OO, invR, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, vCFac);
        const float fTot = fLj + fC;
        const float fx = fTot * drOO.x;
        const float fy = fTot * drOO.y;
        const float fz = fTot * drOO.z;
        fOi.x += fx; fOi.y += fy; fOi.z += fz;
        if (SymJ)
        {
            fOj.x -= fx; fOj.y -= fy; fOj.z -= fz;
        }
        if (CalcEV)
        {
            eLj    += pairWeight * double(vLj);
            eCoul  += pairWeight * double(p.fcQOO * vCFac);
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
// M1/M2 Full-List TIP3P Water-Water Kernel: 8 threads per i-water, ZERO force atomics!
//   - 7,018 waters * 8 = 56,144 threads = 439 blocks of 128 -> saturates all 128 SMs on RTX 4090!
//   - Coalesced 16-byte loads on uint16_t innerWW[i*maxInner + k..k+7]
//   - Deterministic force summation (no atomicAdd races on fNbO/H1/H2!)
//   - Also folds intra-water Ewald exclusions into lane 0 -> saves a separate kernel launch!
// -----------------------------------------------------------------------------
template<bool CalcEV>
__global__ void aaWaterWaterNbFullKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint16_t* __restrict__   d_innerWW,
    const int* __restrict__        d_innerCountWW,
    int                            maxInnerWW,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc)
{
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int i     = tid >> 3;      // 1 water per 8 lanes
    const int lane8 = tid & 7;

    double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (i < W.nWaters)
    {
        const AaBoxState b = *d_box;
        const float4 o4  = __ldg(&W.wO[i]);
        const float4 h14 = __ldg(&W.wH1[i]);
        const float4 h24 = __ldg(&W.wH2[i]);
        const float3 oi  = make_float3(o4.x,  o4.y,  o4.z);
        const float3 h1i = make_float3(h14.x, h14.y, h14.z);
        const float3 h2i = make_float3(h24.x, h24.y, h24.z);

        float3 fOi  = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH1i = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH2i = make_float3(0.0f, 0.0f, 0.0f);
        float3 dummy = make_float3(0.0f, 0.0f, 0.0f);

        const int cnt  = d_innerCountWW[i];
        const int base = i * maxInnerWW;
        for (int k = lane8; k < cnt; k += 8)
        {
            const int j = int(d_innerWW[base + k]);
            const float4 jo4  = __ldg(&W.wO[j]);
            const float4 jh14 = __ldg(&W.wH1[j]);
            const float4 jh24 = __ldg(&W.wH2[j]);
            aaEvalWaterWaterPair<CalcEV, false>(
                oi, h1i, h2i,
                make_float3(jo4.x,  jo4.y,  jo4.z),
                make_float3(jh14.x, jh14.y, jh14.z),
                make_float3(jh24.x, jh24.y, jh24.z),
                b.box, b.invBox, p,
                fOi, fH1i, fH2i,
                dummy, dummy, dummy,
                eLj, eCoul, vir, 0.5);
        }

        // Intra-water Ewald exclusions evaluated once by lane8 == 0
        if (lane8 == 0)
        {
            aaEvalWaterIntraExcl<CalcEV>(oi, h1i, h2i, b.box, b.invBox, p, fOi, fH1i, fH2i, eExcl, vir);
        }

        aaSubWarpReduce8(fOi);
        aaSubWarpReduce8(fH1i);
        aaSubWarpReduce8(fH2i);

        if (lane8 == 0)
        {
            // Write directly (solute-water runs AFTER this kernel on streamMain and atomicAdds onto fNb*)
            W.fNbO[i]  = make_float4(fOi.x,  fOi.y,  fOi.z,  0.0f);
            W.fNbH1[i] = make_float4(fH1i.x, fH1i.y, fH1i.z, 0.0f);
            W.fNbH2[i] = make_float4(fH2i.x, fH2i.y, fH2i.z, 0.0f);
        }
    }

    if (CalcEV)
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
                if (fabsf(p.totalCharge) > 1.0e-5f)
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
// M3 Half-List Newton-3rd-Law TIP3P Water-Water Kernel: 4 threads per i-water (2x fewer pairs!)
// Requires W.fNbO/H1/H2 pre-zeroed before launch (done by fused K6 integrator on previous step!).
// -----------------------------------------------------------------------------
template<bool CalcEV>
__global__ void aaWaterWaterNbHalfKernel(
    AaWaterArrays                  W,
    const AaBoxState* __restrict__ d_box,
    const uint16_t* __restrict__   d_innerWW,
    const int* __restrict__        d_innerCountWW,
    int                            maxInnerWW,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc)
{
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int i     = tid >> 2;      // 1 water per 4 lanes
    const int lane4 = tid & 3;

    double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (i < W.nWaters)
    {
        const AaBoxState b = *d_box;
        const float4 o4  = __ldg(&W.wO[i]);
        const float4 h14 = __ldg(&W.wH1[i]);
        const float4 h24 = __ldg(&W.wH2[i]);
        const float3 oi  = make_float3(o4.x,  o4.y,  o4.z);
        const float3 h1i = make_float3(h14.x, h14.y, h14.z);
        const float3 h2i = make_float3(h24.x, h24.y, h24.z);

        float3 fOi  = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH1i = make_float3(0.0f, 0.0f, 0.0f);
        float3 fH2i = make_float3(0.0f, 0.0f, 0.0f);

        const int cnt  = d_innerCountWW[i];
        const int base = i * maxInnerWW;
        for (int k = lane4; k < cnt; k += 4)
        {
            const int j = int(d_innerWW[base + k]);
            const float4 jo4  = __ldg(&W.wO[j]);
            const float4 jh14 = __ldg(&W.wH1[j]);
            const float4 jh24 = __ldg(&W.wH2[j]);
            float3 fOj  = make_float3(0.0f, 0.0f, 0.0f);
            float3 fH1j = make_float3(0.0f, 0.0f, 0.0f);
            float3 fH2j = make_float3(0.0f, 0.0f, 0.0f);

            aaEvalWaterWaterPair<CalcEV, true>(
                oi, h1i, h2i,
                make_float3(jo4.x,  jo4.y,  jo4.z),
                make_float3(jh14.x, jh14.y, jh14.z),
                make_float3(jh24.x, jh24.y, jh24.z),
                b.box, b.invBox, p,
                fOi, fH1i, fH2i,
                fOj, fH1j, fH2j,
                eLj, eCoul, vir, 1.0);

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

        if (lane4 == 0)
        {
            aaEvalWaterIntraExcl<CalcEV>(oi, h1i, h2i, b.box, b.invBox, p, fOi, fH1i, fH2i, eExcl, vir);
        }

        aaSubWarpReduce4(fOi);
        aaSubWarpReduce4(fH1i);
        aaSubWarpReduce4(fH2i);

        if (lane4 == 0)
        {
            atomicAdd(&W.fNbO[i].x,  fOi.x);  atomicAdd(&W.fNbO[i].y,  fOi.y);  atomicAdd(&W.fNbO[i].z,  fOi.z);
            atomicAdd(&W.fNbH1[i].x, fH1i.x); atomicAdd(&W.fNbH1[i].y, fH1i.y); atomicAdd(&W.fNbH1[i].z, fH1i.z);
            atomicAdd(&W.fNbH2[i].x, fH2i.x); atomicAdd(&W.fNbH2[i].y, fH2i.y); atomicAdd(&W.fNbH2[i].z, fH2i.z);
        }
    }

    if (CalcEV)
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
                if (fabsf(p.totalCharge) > 1.0e-5f)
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

inline void launchWaterWaterNb(
    AaWaterArrays     W,
    const AaBoxState* d_box,
    const uint16_t*   d_innerWW,
    const int*        d_innerCountWW,
    int               maxInnerWW,
    bool              useHalfList,
    bool              calcEV,
    AaPhysicsParams   p,
    AaAccumulators*   d_acc,
    cudaStream_t      stream)
{
    if (W.nWaters <= 0) return;
    if (useHalfList)
    {
        const int blocks = (W.nWaters * 4 + 127) / 128;
        if (calcEV)
            aaWaterWaterNbHalfKernel<true><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc);
        else
            aaWaterWaterNbHalfKernel<false><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc);
    }
    else
    {
        const int blocks = (W.nWaters * 8 + 127) / 128;
        if (calcEV)
            aaWaterWaterNbFullKernel<true><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc);
        else
            aaWaterWaterNbFullKernel<false><<<blocks, 128, 0, stream>>>(W, d_box, d_innerWW, d_innerCountWW, maxInnerWW, p, d_acc);
    }
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_WATER_NB_CUH
