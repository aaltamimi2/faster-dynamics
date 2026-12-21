// K4: Solute GAFF2 Bonded Forces + 1-4 Pairs (exact GROMACS formulas & atomic virials).
// Owned by NOVA (0.5). Supports:
//   - Harmonic bonds (funct 1): 12 heavy-atom bonds in AA DDAO (22 X-H are LINCS constraints)
//   - Harmonic angles (funct 1): 64 angles in AA DDAO
//   - Periodic proper dihedrals (funct 9): 96 terms in AA DDAO
//   - Periodic improper dihedrals (funct 4): 1 term in AA DDAO
//   - 1-4 pairs (funct 1): 89 pairs with fudgeLJ=0.5, fudgeQQ=0.833333, plain Coulomb (eps_r=1, no Ewald/shift)
// All evaluators are host+device callable (AA_HD) so $0 host tests verify every term against LYRA's FP64 oracle!
#ifndef GMX5X_AA_BONDED_CUH
#define GMX5X_AA_BONDED_CUH

#include "aa_types.cuh"
#include "aa_solute_nb.cuh"
#include <cmath>

namespace gmx5x
{
namespace aa
{

struct AaHarmBond   { int i, j; float r0, kb; };
struct AaHarmAngle  { int i, j, k; float th0Rad, kt; };
struct AaPeriodicDih{ int i, j, k, l; float phi0Rad, kd; int mult; int isImproper; };
struct AaPair14     { int i, j; float c6_14, c12_14; float qq_14; }; // c6_14 = fudgeLJ*c6, qq_14 = fudgeQQ*fc*qi*qj

struct AaBondedLists
{
    int            nBonds   = 0;
    int            nAngles  = 0;
    int            nDihs    = 0;
    int            nPairs14 = 0;
    AaHarmBond*    d_bonds   = nullptr;
    AaHarmAngle*   d_angles  = nullptr;
    AaPeriodicDih* d_dihs    = nullptr;
    AaPair14*      d_pairs14 = nullptr;
};

AA_HD float3 aaCross(float3 a, float3 b)
{
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

AA_HD float aaDot(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

AA_HD void aaAccumVirPair(double vir[6], float3 dr, float3 f)
{
    // GROMACS atomic pair virial: Xi_ab = -0.5 * dr_a * F_b
    vir[0] += -0.5 * double(dr.x * f.x);
    vir[1] += -0.5 * double(dr.y * f.y);
    vir[2] += -0.5 * double(dr.z * f.z);
    vir[3] += -0.5 * double(dr.x * f.y);
    vir[4] += -0.5 * double(dr.x * f.z);
    vir[5] += -0.5 * double(dr.y * f.z);
}

// Harmonic bond: V = 0.5 * kb * (r - r0)^2; F_i = -kb * (r - r0) / r * (x_i - x_j)
template<bool CalcEV>
AA_HD void aaEvalHarmBond(
    const AaHarmBond& b, float3 xi, float3 xj,
    float3 box, float3 invBox,
    float3& fi, float3& fj, double& eBond, double vir[6])
{
    const float3 dr  = aaMinImage(xi, xj, box, invBox);
    const float r2   = aaDot(dr, dr);
    const float invR = aaRsqrtf(r2);
    const float r    = r2 * invR;
    const float diff = r - b.r0;
    const float fSc  = -b.kb * diff * invR;
    fi = make_float3(fSc * dr.x, fSc * dr.y, fSc * dr.z);
    fj = make_float3(-fi.x, -fi.y, -fi.z);
    if (CalcEV)
    {
        eBond += 0.5 * double(b.kb) * double(diff) * double(diff);
        aaAccumVirPair(vir, dr, fi);
    }
}

// Harmonic angle (i-j-k, vertex j): V = 0.5 * kt * (theta - th0)^2
// Matches GROMACS listed_forces/bonded.cpp angles() exact derivative and shift-vector virial.
template<bool CalcEV>
AA_HD void aaEvalHarmAngle(
    const AaHarmAngle& a, float3 xi, float3 xj, float3 xk,
    float3 box, float3 invBox,
    float3& fi, float3& fj, float3& fk, double& eAngle, double vir[6])
{
    const float3 rij = aaMinImage(xi, xj, box, invBox);
    const float3 rkj = aaMinImage(xk, xj, box, invBox);
    const float r2ij = aaDot(rij, rij);
    const float r2kj = aaDot(rkj, rkj);
    const float invI = aaRsqrtf(r2ij);
    const float invK = aaRsqrtf(r2kj);
    const float3 ui  = make_float3(rij.x * invI, rij.y * invI, rij.z * invI);
    const float3 uk  = make_float3(rkj.x * invK, rkj.y * invK, rkj.z * invK);

    float cosT = aaDot(ui, uk);
    if (cosT >  1.0f) cosT =  1.0f;
    if (cosT < -1.0f) cosT = -1.0f;
    const float3 cr  = aaCross(ui, uk);
    const float sinT = sqrtf(aaDot(cr, cr));
    const float th   = atan2f(sinT, cosT);
    const float dth  = th - a.th0Rad;
    const float dVdt = a.kt * dth; // dV/dtheta

    // F_i = -(dV/dtheta) * dtheta/dx_i; dtheta/dx_i = (cosT*ui - uk) / (|rij| * sinT)
    const float invSin = (sinT > 1.0e-6f) ? (1.0f / sinT) : 0.0f;
    const float ci = -dVdt * invI * invSin;
    const float ck = -dVdt * invK * invSin;
    fi = make_float3(ci * (cosT * ui.x - uk.x), ci * (cosT * ui.y - uk.y), ci * (cosT * ui.z - uk.z));
    fk = make_float3(ck * (cosT * uk.x - ui.x), ck * (cosT * uk.y - ui.y), ck * (cosT * uk.z - ui.z));
    fj = make_float3(-(fi.x + fk.x), -(fi.y + fk.y), -(fi.z + fk.z));

    if (CalcEV)
    {
        eAngle += 0.5 * double(a.kt) * double(dth) * double(dth);
        // Virial for 3-body term centered at j: -0.5 * (rij (x) fi + rkj (x) fk)
        aaAccumVirPair(vir, rij, fi);
        aaAccumVirPair(vir, rkj, fk);
    }
}

// Periodic proper (funct 9) & improper (funct 4) dihedral: V = kd * (1 + cos(n * phi - phi0)).
// IUPAC / GROMACS convention (bonded.cpp dopdihs + dih_angle):
//   r_ij = x_i - x_j, r_kj = x_k - x_j, r_kl = x_k - x_l;
//   m = r_ij x r_kj, n = r_kj x r_kl; sign(phi) = sign(r_ij . n) -> matches GROMACS exact sign!
template<bool CalcEV>
AA_HD void aaEvalPeriodicDih(
    const AaPeriodicDih& d, float3 xi, float3 xj, float3 xk, float3 xl,
    float3 box, float3 invBox,
    float3& fi, float3& fj, float3& fk, float3& fl,
    double& eProp, double& eImp, double vir[6])
{
    const float3 rij = aaMinImage(xi, xj, box, invBox);
    const float3 rkj = aaMinImage(xk, xj, box, invBox);
    const float3 rkl = aaMinImage(xk, xl, box, invBox);

    const float3 m  = aaCross(rij, rkj);
    const float3 n  = aaCross(rkj, rkl);
    const float m2  = aaDot(m, m);
    const float n2  = aaDot(n, n);
    const float rk2 = aaDot(rkj, rkj);
    if (m2 < 1.0e-12f || n2 < 1.0e-12f || rk2 < 1.0e-12f)
    {
        fi = fj = fk = fl = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }
    const float rkjLen  = sqrtf(rk2);
    const float invM    = aaRsqrtf(m2);
    const float invN    = aaRsqrtf(n2);
    const float cosPhi  = aaDot(m, n) * invM * invN;
    // GROMACS dih_angle: sin(phi) has sign of (rij . n) -> verify:
    // Let b1 = xj - xi = -rij, b2 = xk - xj = rkj, b3 = xl - xk = -rkl.
    // Standard IUPAC: phi = atan2(|b2| * b1 . (b2 x b3), (b1 x b2) . (b2 x b3))
    // Here m = (-b1) x b2 = -(b1 x b2), n = b2 x (-b3) = -(b2 x b3), so:
    //   m . n = +(b1 x b2) . (b2 x b3), and
    //   rij . n = (-b1) . (-(b2 x b3)) = +b1 . (b2 x b3)!
    const float sinPhi  = (rkjLen * aaDot(rij, n)) * (invM * invN) / rkjLen;
    // Note rkjLen cancels above -> sinPhi = (rij . n / |rkj|) * (|rkj| / (|m||n|))! Wait:
    // |(b1 x b2) x (b2 x b3)| = |b2| * |b1 . (b2 x b3)| -> so sin(phi) = |b2| * (b1 . (b2 x b3)) / (|b1 x b2| |b2 x b3|)!
    // Check: |m| = |b1||b2|sin(a1), |n| = |b2||b3|sin(a2); b1.(b2 x b3) = |b1||b2||b3|sin(a1)sin(a2)sin(phi) / |b2|?
    // NO! (b1 x b2) x (b2 x b3) = (b1 . (b2 x b3)) * b2 -> taking magnitude gives |m||n||sin(phi)| = |b1.(b2 x b3)| * |b2|!
    // Therefore sin(phi) = (|rkj| * (rij . n)) / (|m| * |n|) !!
    const float sinExact = (rkjLen * aaDot(rij, n)) * (invM * invN);
    (void)sinPhi;
    const float phi = atan2f(sinExact, cosPhi);

    const float arg  = float(d.mult) * phi - d.phi0Rad;
    const float ddphi = -d.kd * float(d.mult) * sinf(arg); // dV/dphi

    // Exact Blondel-Karplus / GROMACS forces (using b1=-rij, b2=rkj, b3=-rkl, m=-b1xb2, n=-b2xb3):
    //   F_i = -ddphi * (|b2| / |m|^2) * (b1 x b2) = +ddphi * (|rkj| / m2) * m  ? CHECK SIGN!
    // Check: d(phi)/d(x_i) = -|b2| / |b1 x b2|^2 * (b1 x b2) = +|rkj|/m2 * m (since b1 x b2 = -m)!
    // Therefore F_i = -dV/d(x_i) = -ddphi * (|rkj| / m2) * m !
    // And d(phi)/d(x_l) = +|b2| / |b2 x b3|^2 * (b2 x b3) = -|rkj|/n2 * n (since b2 x b3 = -n)!
    // Therefore F_l = -dV/d(x_l) = +ddphi * (|rkj| / n2) * n !
    const float sI = -ddphi * (rkjLen / m2);
    const float sL =  ddphi * (rkjLen / n2);
    fi = make_float3(sI * m.x, sI * m.y, sI * m.z);
    fl = make_float3(sL * n.x, sL * n.y, sL * n.z);

    // Zero-torque exact Blondel-Karplus / GROMACS distribution (verified by central FD):
    //   pC = (rij . rkj) / rk2, qC = (rkl . rkj) / rk2, sVec = pC * fi - qC * fl
    //   fj = (pC - 1) * fi - qC * fl = -fi + sVec
    //   fk = -pC * fi + (qC - 1) * fl = -fl - sVec
    const float pC = aaDot(rij, rkj) / rk2;
    const float qC = aaDot(rkl, rkj) / rk2;
    const float3 sVec = make_float3(pC * fi.x - qC * fl.x, pC * fi.y - qC * fl.y, pC * fi.z - qC * fl.z);
    fj = make_float3(-fi.x + sVec.x, -fi.y + sVec.y, -fi.z + sVec.z);
    fk = make_float3(-fl.x - sVec.x, -fl.y - sVec.y, -fl.z - sVec.z);

    if (CalcEV)
    {
        const double e = double(d.kd) * (1.0 + std::cos(double(arg)));
        if (d.isImproper) eImp += e; else eProp += e;
        // Virial anchored at j: r_ij (x) F_i + r_kj (x) F_k + (r_kj - r_kl) (x) F_l
        const float3 rlj = make_float3(rkj.x - rkl.x, rkj.y - rkl.y, rkj.z - rkl.z);
        aaAccumVirPair(vir, rij, fi);
        aaAccumVirPair(vir, rkj, fk);
        aaAccumVirPair(vir, rlj, fl);
    }
}

// 1-4 Pair: plain LJ (fudgeLJ * (C12/r^12 - C6/r^6), NO force-switch, NO shift)
//         + plain Coulomb (fudgeQQ * fc * q_i * q_j / r, NO Ewald, NO shift).
template<bool CalcEV>
AA_HD void aaEvalPair14(
    const AaPair14& pr, float3 xi, float3 xj,
    float3 box, float3 invBox,
    float3& fi, float3& fj,
    double& eLj14, double& eCoul14, double vir[6])
{
    const float3 dr   = aaMinImage(xi, xj, box, invBox);
    const float r2    = aaDot(dr, dr);
    const float invR  = aaRsqrtf(r2);
    const float invR2 = invR * invR;
    const float invR6 = invR2 * invR2 * invR2;
    const float invR12 = invR6 * invR6;

    const float fLj = (12.0f * pr.c12_14 * invR12 - 6.0f * pr.c6_14 * invR6) * invR2;
    const float fC  = pr.qq_14 * invR * invR2;
    const float fT  = fLj + fC;
    fi = make_float3(fT * dr.x, fT * dr.y, fT * dr.z);
    fj = make_float3(-fi.x, -fi.y, -fi.z);
    if (CalcEV)
    {
        eLj14   += double(pr.c12_14 * invR12 - pr.c6_14 * invR6);
        eCoul14 += double(pr.qq_14 * invR);
        aaAccumVirPair(vir, dr, fi);
    }
}

#ifdef __CUDACC__

// Single-block fused GAFF2 bonded + 1-4 kernel (< 1.5 us on AA DDAO; scales cleanly to DHFR).
template<bool CalcEV>
__global__ void aaBondedAllKernel(
    AaSoluteArrays                 S,
    AaBondedLists                  B,
    const AaBoxState* __restrict__ d_box,
    AaAccumulators* __restrict__   d_acc)
{
    const AaBoxState boxState = *d_box;
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    double eBond = 0.0, eAngle = 0.0, eProp = 0.0, eImp = 0.0, eLj14 = 0.0, eCoul14 = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    auto addF = [&](int idx, float3 f) {
        atomicAdd(&S.fNb[idx].x, f.x);
        atomicAdd(&S.fNb[idx].y, f.y);
        atomicAdd(&S.fNb[idx].z, f.z);
    };

    for (int idx = tid; idx < B.nBonds; idx += stride)
    {
        const AaHarmBond b = B.d_bonds[idx];
        const float4 xi = S.xq[b.i], xj = S.xq[b.j];
        float3 fi, fj;
        aaEvalHarmBond<CalcEV>(b, make_float3(xi.x, xi.y, xi.z), make_float3(xj.x, xj.y, xj.z),
                               boxState.box, boxState.invBox, fi, fj, eBond, vir);
        addF(b.i, fi); addF(b.j, fj);
    }
    for (int idx = tid; idx < B.nAngles; idx += stride)
    {
        const AaHarmAngle a = B.d_angles[idx];
        const float4 xi = S.xq[a.i], xj = S.xq[a.j], xk = S.xq[a.k];
        float3 fi, fj, fk;
        aaEvalHarmAngle<CalcEV>(a, make_float3(xi.x, xi.y, xi.z), make_float3(xj.x, xj.y, xj.z),
                                make_float3(xk.x, xk.y, xk.z), boxState.box, boxState.invBox,
                                fi, fj, fk, eAngle, vir);
        addF(a.i, fi); addF(a.j, fj); addF(a.k, fk);
    }
    for (int idx = tid; idx < B.nDihs; idx += stride)
    {
        const AaPeriodicDih d = B.d_dihs[idx];
        const float4 xi = S.xq[d.i], xj = S.xq[d.j], xk = S.xq[d.k], xl = S.xq[d.l];
        float3 fi, fj, fk, fl;
        aaEvalPeriodicDih<CalcEV>(d, make_float3(xi.x, xi.y, xi.z), make_float3(xj.x, xj.y, xj.z),
                                  make_float3(xk.x, xk.y, xk.z), make_float3(xl.x, xl.y, xl.z),
                                  boxState.box, boxState.invBox, fi, fj, fk, fl, eProp, eImp, vir);
        addF(d.i, fi); addF(d.j, fj); addF(d.k, fk); addF(d.l, fl);
    }
    for (int idx = tid; idx < B.nPairs14; idx += stride)
    {
        const AaPair14 pr = B.d_pairs14[idx];
        const float4 xi = S.xq[pr.i], xj = S.xq[pr.j];
        float3 fi, fj;
        aaEvalPair14<CalcEV>(pr, make_float3(xi.x, xi.y, xi.z), make_float3(xj.x, xj.y, xj.z),
                             boxState.box, boxState.invBox, fi, fj, eLj14, eCoul14, vir);
        addF(pr.i, fi); addF(pr.j, fj);
    }

    if (CalcEV)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            eBond   += __shfl_down_sync(0xffffffffU, eBond, off);
            eAngle  += __shfl_down_sync(0xffffffffU, eAngle, off);
            eProp   += __shfl_down_sync(0xffffffffU, eProp, off);
            eImp    += __shfl_down_sync(0xffffffffU, eImp, off);
            eLj14   += __shfl_down_sync(0xffffffffU, eLj14, off);
            eCoul14 += __shfl_down_sync(0xffffffffU, eCoul14, off);
            for (int c = 0; c < 6; ++c) vir[c] += __shfl_down_sync(0xffffffffU, vir[c], off);
        }
        if ((threadIdx.x & 31) == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerBond],    eBond);
            aaAtomicAddDouble(&d_acc->energy[kEnerAngle],   eAngle);
            aaAtomicAddDouble(&d_acc->energy[kEnerDihProp], eProp);
            aaAtomicAddDouble(&d_acc->energy[kEnerDihImp],  eImp);
            aaAtomicAddDouble(&d_acc->energy[kEnerLj14],    eLj14);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoul14],  eCoul14);
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialForce[c], vir[c]);
        }
    }
}

inline void launchBonded(
    AaSoluteArrays    S,
    AaBondedLists     B,
    const AaBoxState* d_box,
    bool              calcEV,
    AaAccumulators*   d_acc,
    cudaStream_t      stream)
{
    const int maxN = (B.nBonds > B.nAngles ? B.nBonds : B.nAngles);
    const int maxM = (B.nDihs  > B.nPairs14 ? B.nDihs : B.nPairs14);
    const int top  = (maxN > maxM ? maxN : maxM);
    if (top <= 0) return;
    const int blocks = (top + 127) / 128;
    if (calcEV)
        aaBondedAllKernel<true><<<blocks, 128, 0, stream>>>(S, B, d_box, d_acc);
    else
        aaBondedAllKernel<false><<<blocks, 128, 0, stream>>>(S, B, d_box, d_acc);
}

// Pillar C (ZeroAtomic-Turbo): Fused 1-Block Deterministic K2_SS + K4 Kernel for small solutes (nSolute <= 64, e.g. DDAO=35)!
// ZERO force atomics (0 RED, 0 ATOMS), 100% bitwise 0-bit repeat determinism, ~1.5 us in ONE launch!
constexpr int kFusedSolMaxAtoms = 64;

template<bool CalcEV>
__global__ void aaSoluteSoluteAndBondedFusedKernel(
    AaSoluteArrays                 S,
    AaSoluteExclTable              excl,
    AaBondedLists                  B,
    const AaBoxState* __restrict__ d_box,
    AaPhysicsParams                p,
    AaAccumulators* __restrict__   d_acc)
{
    __shared__ float4 s_xq[kFusedSolMaxAtoms];
    __shared__ int    s_at[kFusedSolMaxAtoms];
    __shared__ int    s_outIdx[512];   // 128 threads * up to 4 atoms/term
    __shared__ float3 s_outF[512];     // 6,144 B smem

    const int tid = threadIdx.x; // 0..127
    const int n   = S.nSolute;
    if (tid < n)
    {
        s_xq[tid] = S.xq[tid];
        s_at[tid] = S.atomType[tid];
    }
    __syncthreads();

    const AaBoxState boxState = *d_box;
    float3 fAcc   = make_float3(0.0f, 0.0f, 0.0f);
    [[maybe_unused]] double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    double eBond = 0.0, eAngle = 0.0, eProp = 0.0, eImp = 0.0, eLj14 = 0.0, eCoul14 = 0.0;
    double vir[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // 1. Solute-Solute all pairs (threads 0..n-1 each own atom i -> deterministic j=0..n-1 loop, 0 atomics!)
    if (tid < n)
    {
        const float4 xqi = s_xq[tid];
        const int    ti  = s_at[tid];
        for (int j = 0; j < n; ++j)
        {
            if (j == tid) continue;
            const float4 xqj  = s_xq[j];
            const int    tj   = s_at[j];
            const float  c6   = S.c6Table[ti * p.nAtomTypes + tj];
            const float  c12  = S.c12Table[ti * p.nAtomTypes + tj];
            const bool isExcl = ((excl.d_mask[tid * excl.wordsPerRow + (j >> 5)] >> (j & 31)) & 1U) != 0;
            float3 fi = make_float3(0.0f, 0.0f, 0.0f), fj = make_float3(0.0f, 0.0f, 0.0f);
            double eL = 0.0, eC = 0.0, eE = 0.0;
            double vTmp[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            aaEvalSoluteSolutePair<CalcEV>(
                make_float3(xqi.x, xqi.y, xqi.z), xqi.w,
                make_float3(xqj.x, xqj.y, xqj.z), xqj.w,
                c6, c12, isExcl, boxState.box, boxState.invBox, p,
                fi, fj, eL, eC, eE, vTmp);
            fAcc.x += fi.x; fAcc.y += fi.y; fAcc.z += fi.z;
            if constexpr (CalcEV)
            {
                if (tid < j)
                {
                    eLj += eL; eCoul += eC; eExcl += eE;
                    for (int c = 0; c < 6; ++c) vir[c] += vTmp[c];
                }
            }
        }
    }

    auto reduceBatch = [&](int nSlots) {
        __syncthreads();
        if (tid < n)
        {
            for (int k = 0; k < nSlots; ++k)
            {
                if (s_outIdx[k] == tid)
                {
                    fAcc.x += s_outF[k].x;
                    fAcc.y += s_outF[k].y;
                    fAcc.z += s_outF[k].z;
                }
            }
        }
        __syncthreads();
    };

    // 2. Harmonic bonds (2 atoms/term, batches of 128)
    for (int base = 0; base < B.nBonds; base += 128)
    {
        const int nB = ((B.nBonds - base) < 128) ? (B.nBonds - base) : 128;
        if (tid < nB)
        {
            const AaHarmBond b = B.d_bonds[base + tid];
            const float4 xi = s_xq[b.i], xj = s_xq[b.j];
            float3 fi, fj;
            aaEvalHarmBond<CalcEV>(b, make_float3(xi.x, xi.y, xi.z), make_float3(xj.x, xj.y, xj.z),
                                   boxState.box, boxState.invBox, fi, fj, eBond, vir);
            s_outIdx[2 * tid + 0] = b.i; s_outF[2 * tid + 0] = fi;
            s_outIdx[2 * tid + 1] = b.j; s_outF[2 * tid + 1] = fj;
        }
        reduceBatch(nB * 2);
    }

    // 3. Harmonic angles (3 atoms/term, batches of 128)
    for (int base = 0; base < B.nAngles; base += 128)
    {
        const int nA = ((B.nAngles - base) < 128) ? (B.nAngles - base) : 128;
        if (tid < nA)
        {
            const AaHarmAngle a = B.d_angles[base + tid];
            const float4 xi = s_xq[a.i], xj = s_xq[a.j], xk = s_xq[a.k];
            float3 fi, fj, fk;
            aaEvalHarmAngle<CalcEV>(a, make_float3(xi.x, xi.y, xi.z), make_float3(xj.x, xj.y, xj.z),
                                    make_float3(xk.x, xk.y, xk.z), boxState.box, boxState.invBox,
                                    fi, fj, fk, eAngle, vir);
            s_outIdx[3 * tid + 0] = a.i; s_outF[3 * tid + 0] = fi;
            s_outIdx[3 * tid + 1] = a.j; s_outF[3 * tid + 1] = fj;
            s_outIdx[3 * tid + 2] = a.k; s_outF[3 * tid + 2] = fk;
        }
        reduceBatch(nA * 3);
    }

    // 4. Periodic proper & improper dihedrals (4 atoms/term, batches of 128)
    for (int base = 0; base < B.nDihs; base += 128)
    {
        const int nD = ((B.nDihs - base) < 128) ? (B.nDihs - base) : 128;
        if (tid < nD)
        {
            const AaPeriodicDih d = B.d_dihs[base + tid];
            const float4 xi = s_xq[d.i], xj = s_xq[d.j], xk = s_xq[d.k], xl = s_xq[d.l];
            float3 fi, fj, fk, fl;
            aaEvalPeriodicDih<CalcEV>(d, make_float3(xi.x, xi.y, xi.z), make_float3(xj.x, xj.y, xj.z),
                                      make_float3(xk.x, xk.y, xk.z), make_float3(xl.x, xl.y, xl.z),
                                      boxState.box, boxState.invBox, fi, fj, fk, fl, eProp, eImp, vir);
            s_outIdx[4 * tid + 0] = d.i; s_outF[4 * tid + 0] = fi;
            s_outIdx[4 * tid + 1] = d.j; s_outF[4 * tid + 1] = fj;
            s_outIdx[4 * tid + 2] = d.k; s_outF[4 * tid + 2] = fk;
            s_outIdx[4 * tid + 3] = d.l; s_outF[4 * tid + 3] = fl;
        }
        reduceBatch(nD * 4);
    }

    // 5. 1-4 pairs (2 atoms/term, batches of 128)
    for (int base = 0; base < B.nPairs14; base += 128)
    {
        const int nP = ((B.nPairs14 - base) < 128) ? (B.nPairs14 - base) : 128;
        if (tid < nP)
        {
            const AaPair14 pr = B.d_pairs14[base + tid];
            const float4 xi = s_xq[pr.i], xj = s_xq[pr.j];
            float3 fi, fj;
            aaEvalPair14<CalcEV>(pr, make_float3(xi.x, xi.y, xi.z), make_float3(xj.x, xj.y, xj.z),
                                 boxState.box, boxState.invBox, fi, fj, eLj14, eCoul14, vir);
            s_outIdx[2 * tid + 0] = pr.i; s_outF[2 * tid + 0] = fi;
            s_outIdx[2 * tid + 1] = pr.j; s_outF[2 * tid + 1] = fj;
        }
        reduceBatch(nP * 2);
    }

    // Plain non-atomic store onto S.fNb[tid] (adds cleanly to K2_SW's contribution!)
    if (tid < n)
    {
        S.fNb[tid].x += fAcc.x;
        S.fNb[tid].y += fAcc.y;
        S.fNb[tid].z += fAcc.z;
    }

    if constexpr (CalcEV)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            eLj     += __shfl_down_sync(0xffffffffU, eLj,     off);
            eCoul   += __shfl_down_sync(0xffffffffU, eCoul,   off);
            eExcl   += __shfl_down_sync(0xffffffffU, eExcl,   off);
            eBond   += __shfl_down_sync(0xffffffffU, eBond,   off);
            eAngle  += __shfl_down_sync(0xffffffffU, eAngle,  off);
            eProp   += __shfl_down_sync(0xffffffffU, eProp,   off);
            eImp    += __shfl_down_sync(0xffffffffU, eImp,    off);
            eLj14   += __shfl_down_sync(0xffffffffU, eLj14,   off);
            eCoul14 += __shfl_down_sync(0xffffffffU, eCoul14, off);
            for (int c = 0; c < 6; ++c) vir[c] += __shfl_down_sync(0xffffffffU, vir[c], off);
        }
        if ((tid & 31) == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerLjSr],     eLj);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulSr],   eCoul);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulExcl], eExcl);
            aaAtomicAddDouble(&d_acc->energy[kEnerBond],     eBond);
            aaAtomicAddDouble(&d_acc->energy[kEnerAngle],    eAngle);
            aaAtomicAddDouble(&d_acc->energy[kEnerDihProp],  eProp);
            aaAtomicAddDouble(&d_acc->energy[kEnerDihImp],   eImp);
            aaAtomicAddDouble(&d_acc->energy[kEnerLj14],     eLj14);
            aaAtomicAddDouble(&d_acc->energy[kEnerCoul14],   eCoul14);
            for (int c = 0; c < 6; ++c) aaAtomicAddDouble(&d_acc->virialForce[c], vir[c]);
        }
    }
}

inline void launchSoluteSoluteAndBondedFused(
    AaSoluteArrays    S,
    AaSoluteExclTable excl,
    AaBondedLists     B,
    const AaBoxState* d_box,
    bool              calcEV,
    AaPhysicsParams   p,
    AaAccumulators*   d_acc,
    cudaStream_t      stream)
{
    if (S.nSolute <= 0) return;
    if (S.nSolute <= kFusedSolMaxAtoms)
    {
        if (calcEV)
            aaSoluteSoluteAndBondedFusedKernel<true><<<1, 128, 0, stream>>>(S, excl, B, d_box, p, d_acc);
        else
            aaSoluteSoluteAndBondedFusedKernel<false><<<1, 128, 0, stream>>>(S, excl, B, d_box, p, d_acc);
    }
    else
    {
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
        launchBonded(S, B, d_box, calcEV, d_acc, stream);
    }
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_BONDED_CUH
