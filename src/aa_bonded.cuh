// K4: Solute GAFF2 Bonded Forces + 1-4 Pairs (exact GROMACS formulas & atomic virials).
// Written by NOVA (0.5), AA-V2 owner KIRA (0.7). Supports:
//   - Harmonic bonds (funct 1): 12 heavy-atom bonds in AA DDAO (22 X-H are LINCS constraints)
//   - Harmonic angles (funct 1): 64 angles in AA DDAO
//   - Periodic proper dihedrals (funct 9): 96 terms in AA DDAO
//   - Periodic improper dihedrals (funct 4): 1 term in AA DDAO
//   - Harmonic improper dihedrals (funct 2, CHARMM): none in AA DDAO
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
#define GMX5X_AA_HAS_HARM_IMPROPER 1
struct AaHarmImproper { int i, j, k, l; float xi0Rad, kxi; };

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
    int             nHarmImps  = 0;
    AaHarmImproper* d_harmImps = nullptr;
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

// Geometry of a dihedral i-j-k-l in the IUPAC / GROMACS convention (bonded.cpp dih_angle):
//   rij = x_i - x_j, rkj = x_k - x_j, rkl = x_k - x_l, m = rij x rkj, n = rkj x rkl, sign(phi) = sign(rij . n).
struct AaDihGeom
{
    float3 rij, rkj, rkl, m, n;
    float  m2, n2, rk2, rkjLen, phi;
    bool   straight;  // i-j-k or j-k-l within 0.1 degrees of a line: phi is undefined, stock (do_dih_fup) sets no force
};

AA_HD AaDihGeom aaDihGeometry(float3 xi, float3 xj, float3 xk, float3 xl, float3 box, float3 invBox)
{
    AaDihGeom g;
    g.rij = aaMinImage(xi, xj, box, invBox);
    g.rkj = aaMinImage(xk, xj, box, invBox);
    g.rkl = aaMinImage(xk, xl, box, invBox);
    g.m   = aaCross(g.rij, g.rkj);
    g.n   = aaCross(g.rkj, g.rkl);
    g.m2  = aaDot(g.m, g.m);
    g.n2  = aaDot(g.n, g.n);
    g.rk2 = aaDot(g.rkj, g.rkj);
    g.rkjLen       = sqrtf(g.rk2);
    const float tol = g.rk2 * 1.1920929e-7f;  // stock: nrkj2 * GMX_REAL_EPS
    g.straight      = g.m2 <= tol || g.n2 <= tol;  // false for NaN, so that a NaN position still gives a NaN force
    // |rkj| (rij . n) = |m| |n| sin(phi), m . n = |m| |n| cos(phi)
    const float s    = g.rkjLen * aaDot(g.rij, g.n);
    const float c    = aaDot(g.m, g.n);
    const float invM = g.straight ? 1.0f : aaRsqrtf(g.m2);
    const float invN = g.straight ? 1.0f : aaRsqrtf(g.n2);
    g.phi            = atan2f(s * (invM * invN), c * invM * invN);
    return g;
}

// Forces of a dihedral from dV/dphi (Blondel-Karplus, stock do_dih_fup) and the virial anchored at j.
template<bool CalcEV>
AA_HD void aaDihForces(const AaDihGeom& g, float dVdphi, float3& fi, float3& fj, float3& fk, float3& fl, double vir[6])
{
    if (g.straight)
    {
        fi = fj = fk = fl = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }
    // dphi/dx_i = |rkj| m / |m|^2, dphi/dx_l = -|rkj| n / |n|^2
    const float sI = -dVdphi * (g.rkjLen / g.m2);
    const float sL =  dVdphi * (g.rkjLen / g.n2);
    fi = make_float3(sI * g.m.x, sI * g.m.y, sI * g.m.z);
    fl = make_float3(sL * g.n.x, sL * g.n.y, sL * g.n.z);
    // The rest goes to j and k without net force or torque.
    const float pC = aaDot(g.rij, g.rkj) / g.rk2;
    const float qC = aaDot(g.rkl, g.rkj) / g.rk2;
    const float3 sVec = make_float3(pC * fi.x - qC * fl.x, pC * fi.y - qC * fl.y, pC * fi.z - qC * fl.z);
    fj = make_float3(-fi.x + sVec.x, -fi.y + sVec.y, -fi.z + sVec.z);
    fk = make_float3(-fl.x - sVec.x, -fl.y - sVec.y, -fl.z - sVec.z);
    if (CalcEV)
    {
        const float3 rlj = make_float3(g.rkj.x - g.rkl.x, g.rkj.y - g.rkl.y, g.rkj.z - g.rkl.z);
        aaAccumVirPair(vir, g.rij, fi);
        aaAccumVirPair(vir, g.rkj, fk);
        aaAccumVirPair(vir, rlj, fl);
    }
}

// Periodic proper (funct 9, 1) & improper (funct 4) dihedral: V = kd * (1 + cos(n * phi - phi0)).
template<bool CalcEV>
AA_HD void aaEvalPeriodicDih(
    const AaPeriodicDih& d, float3 xi, float3 xj, float3 xk, float3 xl,
    float3 box, float3 invBox,
    float3& fi, float3& fj, float3& fk, float3& fl,
    double& eProp, double& eImp, double vir[6])
{
    const AaDihGeom g = aaDihGeometry(xi, xj, xk, xl, box, invBox);
    const float arg   = float(d.mult) * g.phi - d.phi0Rad;
    aaDihForces<CalcEV>(g, -d.kd * float(d.mult) * sinf(arg), fi, fj, fk, fl, vir);
    if (CalcEV)
    {
        const double e = double(d.kd) * (1.0 + std::cos(double(arg)));
        if (d.isImproper) eImp += e; else eProp += e;
    }
}

// Harmonic improper dihedral (funct 2): V = 0.5 * kxi * dxi^2, dxi = xi - xi0 taken modulo 2 pi into [-pi, pi]
// (stock idihs: without that an improper with xi0 = 180 degrees would jump between +180 and -180).
template<bool CalcEV>
AA_HD void aaEvalHarmImproper(
    const AaHarmImproper& d, float3 xi, float3 xj, float3 xk, float3 xl,
    float3 box, float3 invBox,
    float3& fi, float3& fj, float3& fk, float3& fl, double& eImp, double vir[6])
{
    constexpr float twoPi = 6.2831853071795865f;
    const AaDihGeom g = aaDihGeometry(xi, xj, xk, xl, box, invBox);
    float dxi         = g.phi - d.xi0Rad;
    dxi              -= twoPi * aaRintf(dxi / twoPi);
    aaDihForces<CalcEV>(g, d.kxi * dxi, fi, fj, fk, fl, vir);
    if (CalcEV) eImp += 0.5 * double(d.kxi) * double(dxi) * double(dxi);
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

// All bonded terms and 1-4 pairs, spread over as many blocks as the longest list needs.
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
    for (int idx = tid; idx < B.nHarmImps; idx += stride)
    {
        const AaHarmImproper d = B.d_harmImps[idx];
        const float4 xi = S.xq[d.i], xj = S.xq[d.j], xk = S.xq[d.k], xl = S.xq[d.l];
        float3 fi, fj, fk, fl;
        aaEvalHarmImproper<CalcEV>(d, make_float3(xi.x, xi.y, xi.z), make_float3(xj.x, xj.y, xj.z),
                                   make_float3(xk.x, xk.y, xk.z), make_float3(xl.x, xl.y, xl.z),
                                   boxState.box, boxState.invBox, fi, fj, fk, fl, eImp, vir);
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
    const int maxP = (maxN > maxM ? maxN : maxM);
    const int top  = (maxP > B.nHarmImps ? maxP : B.nHarmImps);
    if (top <= 0) return;
    const int blocks = (top + 127) / 128;
    if (calcEV)
        aaBondedAllKernel<true><<<blocks, 128, 0, stream>>>(S, B, d_box, d_acc);
    else
        aaBondedAllKernel<false><<<blocks, 128, 0, stream>>>(S, B, d_box, d_acc);
}

// K2_SS and K4, one after the other. The name is kept for its callers: the one-block kernel that once did both is gone,
// it took 23 us on DDAO where these two take 3 us.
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
    if (S.nSolute > 1)
    {
        const int blocks = aaSoluteSoluteBlocks(S.nSolute);
        if (calcEV)
            aaSoluteSoluteAllPairsKernel<true><<<blocks, 128, 0, stream>>>(S, excl, d_box, p, d_acc);
        else
            aaSoluteSoluteAllPairsKernel<false><<<blocks, 128, 0, stream>>>(S, excl, d_box, p, d_acc);
    }
    launchBonded(S, B, d_box, calcEV, d_acc, stream);
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_BONDED_CUH
