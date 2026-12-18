// [OPUS] L6: device-resident CG bonded topology, bonded kernel, and the System-A path
// (VS3OUT virtual sites + warp-packed triangle LINCS + leapfrog) for the gmx5x engine.
// Covers the terms present in the two benchmarks (Astra's TPR export, 2026-12-17):
//   B: BONDS (harmonic) 2170, ANGLES (harmonic in theta) 1953
//   A: BONDS 1920, ANGLES 1632, IDIHS (harmonic improper) 96, CONSTR 288 (96 triangles), VSITE3OUT 480
// Formulas transcribe GROMACS main 05a553da8a: listed_forces/bonded.cpp (bonds, angles, idihs),
// mdlib/vsite.cpp (constr_vsite3OUT, spread_vsite3OUT incl. the NonLinear dxdf virial),
// mdlib/lincs_gpu_internal.cu + lincs_gpu.cpp (LINCS incl. triangle extra expansion, mass factors,
// virial), mdlib/lincs.cpp (warnings, constraint RMSD), update leapfrog. A-state only, no FEP.
//
// Engine calls (src/astra_md_gpu.cu, namespace bonded = ::gmx5x under GMX5X_OPUS_BONDED):
//   createBondedTopology(HostSystem, stream)        once; ORIGINAL-order lists
//   remapBondedToSlots(topo, d_slotOfOrig, stream)  after every NS sort (bonded terms only;
//                                                   vsite/LINCS kernels resolve slots via slotOfOrig)
//   launchConstructVsitesA(step, topo, stream)      before every force evaluation (and before NS wrap)
//   launchBonded(step, flags, topo, stream)         AFTER launchNonbonded in stream order: bonded forces,
//                                                   then VS3OUT spread (+ -1/2 dxdf virial on bCalcVir)
//   launchConstrainedUpdateA(step, flags, topo, stream)  leapfrog (lambda on doTC) + LINCS + zero f
//   destroyBondedTopology(topo)
// Energies: potTerms6[Bond=2, Angle=3, ImproperDih=5]; virial -1/2 sum r (x) f (xx yy zz xy xz yz).
#ifndef GMX5X_OPUS_BONDED_CUH
#define GMX5X_OPUS_BONDED_CUH

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "astra_step.cuh" // CgStep, CgSlots, StepFlags (neon_epoch_scheduler.hpp), astra_pairlist.cuh
#include "astra_system.hpp"

namespace gmx5x
{

constexpr int c_lincsMaxCoupled = 8;  // couplings per constraint (CHOL triangles: 2)
constexpr int c_lincsWarpAtoms  = 64; // local atoms per LINCS warp
//! Per-warp LINCS scratch in floats: x,y,z new; x,y,z old; vx,vy,vz; invM (64 atoms) + rc (3x32) + rhs (2x32)
constexpr int c_lincsWarpFloats = 10 * c_lincsWarpAtoms + 5 * 32;
//! md.cpp c_virtualSiteVelocityUpdateInterval: stock (re)constructs vsite velocities only at step % 1000 == 0
constexpr int c_vsiteVelocityInterval = 1000;
//! Triangle path: at most this many virtual sites built on one constraint triangle (CHOL: 5)
constexpr int c_triMaxVs = 5;

struct CgBondedTopology
{
    int     nBonds = 0, nAngles = 0, nIdihs = 0;
    int4*   d_atomsOrig = nullptr; // [nBonds | nAngles | nIdihs], ORIGINAL indices (unused slots = -1)
    int4*   d_atoms     = nullptr; // same layout, slot indices after remapBondedToSlots()
    float2* d_params    = nullptr; // bonds {b0 nm, kb}; angles/idihs {theta0 rad, k}
    int     total() const { return nBonds + nAngles + nIdihs; }

    // System A: VS3OUT virtual sites, ORIGINAL indices {v, i, j, k} and {a, b, c, 0}
    int     nVsites    = 0;
    int4*   d_vsAtoms  = nullptr;
    float4* d_vsParams = nullptr;

    // System A: LINCS, coupled-constraint components packed into warps of one block
    int            nAtoms = 0, nConstraints = 0, nConWarps = 0, lincsOrder = 0, lincsIter = 0;
    bool           hasTriangles       = false;
    float          lincsWfac          = 0.0F; // cos(lincs-warnangle)^2, as lincs.cpp
    int*           d_conAtomOrig      = nullptr; // [nConWarps*64] local atom table (-1 unused)
    int2*          d_conLocal         = nullptr; // [nConWarps*32] local atom indices (-1 idle lane)
    float*         d_conLength        = nullptr; // [nConWarps*32]
    int*           d_conCount         = nullptr; // [nConWarps*32]
    int*           d_conTriBits       = nullptr; // [nConWarps*32] bit n: coupling n closes a triangle
    int*           d_conCoupledLane   = nullptr; // [nConWarps*32*c_lincsMaxCoupled]
    float*         d_conMassFactor    = nullptr; // [nConWarps*32*c_lincsMaxCoupled]
    unsigned char* d_isConstrainedOrig = nullptr; // [nAtoms]

    // Register path: every coupled-constraint component has <= 3 constraints on <= 3 atoms (A: 96 CHOL
    // triangles). One thread per component, whole LINCS solve in registers (same math as the warp path).
    int            nSmall       = 0;
    int4*          d_smAtom     = nullptr; // [nSmall] ORIGINAL {a0, a1, a2 (-1 absent), nAtoms}
    int4*          d_smInfo     = nullptr; // [nSmall] {local pairs, couplings, mf[2][0] bits, mf[2][1] bits}
    float4*        d_smLen      = nullptr; // [nSmall] {L0, L1, L2, 0}
    float4*        d_smMf       = nullptr; // [nSmall] {mf[0][0], mf[0][1], mf[1][0], mf[1][1]}
    unsigned char* d_smSkipOrig = nullptr; // [nAtoms] atoms owned by component threads (constrained + attached vsites)
    // Fused VS3OUT (every vsite built only from atoms of one small component; A: 5 per CHOL triangle)
    bool    fuseVsites  = false;
    int*    d_smVsStart = nullptr; // [nSmall+1]
    int2*   d_smVsOrig  = nullptr; // [nVsites] {v ORIGINAL, local i | j<<2 | k<<4}
    float4* d_smVsPar   = nullptr; // [nVsites] {a, b, c, 0}
    int*    d_vsFresh   = nullptr; // device: 1 = the last update already constructed the vsites
    // Triangle path (subset of the register path): every component is an isolated constraint triangle; canonical
    // constraints (0,1), (0,2), (1,2) over the orig-sorted atoms; the attached vsites of a triangle share (i, j, k).
    bool    triPath     = false;
    int4*   d_triAtom   = nullptr; // [nSmall] {a0 < a1 < a2 ORIGINAL, nVs | li<<4 | lj<<6 | lk<<8}
    float4* d_triLen    = nullptr; // [nSmall] {L01, L02, L12, mf01}
    float4* d_triMf     = nullptr; // [nSmall] {mf02, mf12, 0, 0}
    int*    d_triVsOrig = nullptr; // [nSmall * c_triMaxVs], unused entries = a0 (loads stay unconditional)
    float4* d_triVsPar  = nullptr; // [nSmall * c_triMaxVs] {a, b, c, 0}
};

namespace opus_bonded
{
constexpr int      c_blockSize = 256;
constexpr int      c_warps     = c_blockSize / 32;
constexpr float    c_deg2rad   = 0.017453292519943295F;
constexpr unsigned c_fullMask  = 0xffffffffU;
//! LINCS path: 0 = auto (triangle path, else register path, else warp path), 1 = warp path, 2 = register path,
//! 3 = triangle path (register path when the topology has other components)
inline int g_lincsPath = 0;
//! 1 = fuse the VS3OUT spread/construct into the register-path update when the topology allows it
inline int g_fuseVsites = 1;

__device__ inline float3 pbcDx(float4 a, float4 b, float3 L, float3 iL)
{
    float3 d = make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
    d.x -= L.x * rintf(d.x * iL.x);
    d.y -= L.y * rintf(d.y * iL.y);
    d.z -= L.z * rintf(d.z * iL.z);
    return d;
}
__device__ inline float  dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline float3 cross3(float3 a, float3 b)
{
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ inline void addF(float4* f, int a, float3 v)
{
    atomicAdd(&f[a].x, v.x);
    atomicAdd(&f[a].y, v.y);
    atomicAdd(&f[a].z, v.z);
}
// virial accumulator: v[0..5] += d (x) fv for xx yy zz xy xz yz
__device__ inline void addVir(float* v, float3 d, float3 fv)
{
    v[0] += d.x * fv.x;
    v[1] += d.y * fv.y;
    v[2] += d.z * fv.z;
    v[3] += d.x * fv.y;
    v[4] += d.x * fv.z;
    v[5] += d.y * fv.z;
}

template<bool VIR, bool ENER>
__global__ void __launch_bounds__(c_blockSize)
        bondedKernel(const float4* __restrict__ x, float4* f, const int4* __restrict__ atoms,
                     const float2* __restrict__ params, int nBonds, int nAngles, int nIdihs,
                     const double* box, double* forceVir6, double* potTerms6)
{
    const float3 L  = make_float3(float(box[0]), float(box[1]), float(box[2]));
    const float3 iL = make_float3(1.0F / L.x, 1.0F / L.y, 1.0F / L.z);
    const int    t  = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] float eBond = 0.0F, eAngle = 0.0F, eIdih = 0.0F;
    [[maybe_unused]] float vir[6] = { 0, 0, 0, 0, 0, 0 };

    if (t < nBonds)
    {
        // bonds(): dx = x_i - x_j, V = kb/2 (r - b0)^2, f_i = -kb (r - b0)/r dx
        const int4   a  = atoms[t];
        const float2 p  = params[t];
        const float3 dx = pbcDx(x[a.x], x[a.y], L, iL);
        const float  r2 = dot3(dx, dx);
        if (r2 > 0.0F)
        {
            const float rinv = rsqrtf(r2);
            const float dr   = r2 * rinv - p.x;
            const float fb   = -p.y * dr * rinv;
            const float3 fi  = make_float3(fb * dx.x, fb * dx.y, fb * dx.z);
            addF(f, a.x, fi);
            addF(f, a.y, make_float3(-fi.x, -fi.y, -fi.z));
            if constexpr (ENER) { eBond += 0.5F * p.y * dr * dr; }
            if constexpr (VIR) { addVir(vir, dx, fi); } // (x_i - x_j) (x) f_i
        }
    }
    else if (t < nBonds + nAngles)
    {
        // angles(): r_ij = x_i - x_j, r_kj = x_k - x_j, theta = acos(cos(r_ij, r_kj)), V = k/2 (theta - theta0)^2
        const int    q    = t;
        const int4   a    = atoms[q];
        const float2 p    = params[q];
        const float3 rij  = pbcDx(x[a.x], x[a.y], L, iL);
        const float3 rkj  = pbcDx(x[a.z], x[a.y], L, iL);
        const float  ipa  = dot3(rij, rij), ipb = dot3(rkj, rkj), ip = dot3(rij, rkj);
        const float  ipab = ipa * ipb;
        float        cosT = (ipab > 0.0F) ? ip * rsqrtf(ipab) : 1.0F;
        cosT              = fminf(1.0F, fmaxf(-1.0F, cosT));
        const float theta = acosf(cosT);
        const float dth   = theta - p.x;
        const float dVdt  = -p.y * dth; // GROMACS harmonic() returns F = -k dx
        if constexpr (ENER) { eAngle += 0.5F * p.y * dth * dth; }
        const float cos2 = cosT * cosT;
        if (cos2 < 1.0F)
        {
            const float  st   = dVdt * rsqrtf(1.0F - cos2);
            const float  sth  = st * cosT;
            const float  rij1 = rsqrtf(ipa), rkj1 = rsqrtf(ipb);
            const float  cik  = st * rij1 * rkj1;
            const float  cii  = sth * rij1 * rij1;
            const float  ckk  = sth * rkj1 * rkj1;
            const float3 fi   = make_float3(-(cik * rkj.x - cii * rij.x), -(cik * rkj.y - cii * rij.y),
                                          -(cik * rkj.z - cii * rij.z));
            const float3 fk   = make_float3(-(cik * rij.x - ckk * rkj.x), -(cik * rij.y - ckk * rkj.y),
                                          -(cik * rij.z - ckk * rkj.z));
            addF(f, a.x, fi);
            addF(f, a.y, make_float3(-fi.x - fk.x, -fi.y - fk.y, -fi.z - fk.z));
            addF(f, a.z, fk);
            if constexpr (VIR)
            {
                addVir(vir, rij, fi); // relative to j: sum f = 0
                addVir(vir, rkj, fk);
            }
        }
    }
    else if (t < nBonds + nAngles + nIdihs)
    {
        // idihs(): dih_angle(), dp = phi - phi0 wrapped to [-pi, pi), V = k/2 dp^2, do_dih_fup(ddphi = k dp)
        const int4   a   = atoms[t];
        const float2 p   = params[t];
        const float3 rij = pbcDx(x[a.x], x[a.y], L, iL);
        const float3 rkj = pbcDx(x[a.z], x[a.y], L, iL);
        const float3 rkl = pbcDx(x[a.z], x[a.w], L, iL);
        const float3 m   = cross3(rij, rkj);
        const float3 n   = cross3(rkj, rkl);
        const float3 w   = cross3(m, n);
        float        phi = atan2f(sqrtf(dot3(w, w)), dot3(m, n)); // gmx_angle(m, n)
        phi              = (dot3(rij, n) < 0.0F) ? -phi : phi;
        float dp         = phi - p.x;
        if (dp >= float(M_PI)) { dp -= float(2.0 * M_PI); }
        else if (dp < -float(M_PI)) { dp += float(2.0 * M_PI); }
        if constexpr (ENER) { eIdih += 0.5F * p.y * dp * dp; }
        const float ddphi = p.y * dp; // = -(-k dp), the argument passed to do_dih_fup
        const float iprm = dot3(m, m), iprn = dot3(n, n), nrkj2 = dot3(rkj, rkj);
        const float toler = nrkj2 * 1.1920929e-07F; // GMX_REAL_EPS (float)
        if (iprm > toler && iprn > toler)
        {
            const float  nrkj_1 = rsqrtf(nrkj2);
            const float  nrkj_2 = nrkj_1 * nrkj_1;
            const float  nrkj   = nrkj2 * nrkj_1;
            const float  aa     = -ddphi * nrkj / iprm;
            const float  bb     = ddphi * nrkj / iprn;
            const float3 fi     = make_float3(aa * m.x, aa * m.y, aa * m.z);
            const float3 fl     = make_float3(bb * n.x, bb * n.y, bb * n.z);
            const float  pp     = dot3(rij, rkj) * nrkj_2;
            const float  qq     = dot3(rkl, rkj) * nrkj_2;
            const float3 sv     = make_float3(pp * fi.x - qq * fl.x, pp * fi.y - qq * fl.y, pp * fi.z - qq * fl.z);
            const float3 fj     = make_float3(fi.x - sv.x, fi.y - sv.y, fi.z - sv.z); // f[j] -= fj
            const float3 fk     = make_float3(fl.x + sv.x, fl.y + sv.y, fl.z + sv.z); // f[k] -= fk
            addF(f, a.x, fi);
            addF(f, a.y, make_float3(-fj.x, -fj.y, -fj.z));
            addF(f, a.z, make_float3(-fk.x, -fk.y, -fk.z));
            addF(f, a.w, fl);
            if constexpr (VIR)
            {
                // relative to j: x_i - x_j = r_ij, x_k - x_j = r_kj, x_l - x_j = r_kj - r_kl
                addVir(vir, rij, fi);
                addVir(vir, rkj, make_float3(-fk.x, -fk.y, -fk.z));
                addVir(vir, make_float3(rkj.x - rkl.x, rkj.y - rkl.y, rkj.z - rkl.z), fl);
            }
        }
    }

    if constexpr (VIR || ENER)
    {
        __shared__ float s_red[c_warps][9];
        float            red[9] = { eBond, eAngle, eIdih, vir[0], vir[1], vir[2], vir[3], vir[4], vir[5] };
        const int        lane = threadIdx.x & 31, warp = threadIdx.x / 32;
#pragma unroll
        for (int k = 0; k < 9; k++)
        {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                red[k] += __shfl_xor_sync(c_fullMask, red[k], o);
            }
            if (lane == 0) { s_red[warp][k] = red[k]; }
        }
        __syncthreads();
        if (threadIdx.x < 9)
        {
            double sum = 0.0;
            for (int w2 = 0; w2 < c_warps; w2++) { sum += s_red[w2][threadIdx.x]; }
            if (threadIdx.x < 3)
            {
                if constexpr (ENER)
                {
                    const int term = threadIdx.x == 0 ? 2 : (threadIdx.x == 1 ? 3 : 5); // Bond, Angle, ImproperDih
                    atomicAdd(&potTerms6[term], sum);
                }
            }
            else if constexpr (VIR)
            {
                atomicAdd(&forceVir6[threadIdx.x - 3], -0.5 * sum);
            }
        }
    }
}

__global__ void remapKernel(const int4* __restrict__ orig, int4* slot, const int* __restrict__ slotOfOrig, int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n)
    {
        const int4 a = orig[t];
        slot[t]      = make_int4(a.x >= 0 ? slotOfOrig[a.x] : -1, a.y >= 0 ? slotOfOrig[a.y] : -1,
                            a.z >= 0 ? slotOfOrig[a.z] : -1, a.w >= 0 ? slotOfOrig[a.w] : -1);
    }
}

inline void check(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
    {
        throw std::runtime_error(std::string("opus_bonded: ") + what + ": " + cudaGetErrorString(e));
    }
}
// ------------------------------- System A: VS3OUT ---------------------------------------------
__device__ inline float3 pbcDx3(float3 a, float3 b, float3 L, float3 iL)
{
    float3 d = make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
    d.x -= L.x * rintf(d.x * iL.x);
    d.y -= L.y * rintf(d.y * iL.y);
    d.z -= L.z * rintf(d.z * iL.z);
    return d;
}

__device__ __forceinline__ float3 xyz(float4 a)
{
    return make_float3(a.x, a.y, a.z);
}

//! constr_vsite3OUT position: xi + a xij + b xik + c (xij x xik), xij = pbc(xj - xi), xik = pbc(xk - xi)
__device__ __forceinline__ float3 vs3OutPos(float3 xi, float3 xij, float3 xik, float4 p)
{
    const float3 tmp = cross3(xij, xik);
    return make_float3(xi.x + p.x * xij.x + p.y * xik.x + p.z * tmp.x, xi.y + p.x * xij.y + p.y * xik.y + p.z * tmp.y,
                       xi.z + p.x * xij.z + p.y * xik.z + p.z * tmp.z);
}

//! vsite.cpp: "keep the vsite in the same periodic image as before" (old = position before construction)
__device__ __forceinline__ float3 vsSameImage(float3 xv, float3 old, float3 L, float3 iL)
{
    float3       d  = make_float3(xv.x - old.x, xv.y - old.y, xv.z - old.z);
    const float3 sh = make_float3(rintf(d.x * iL.x), rintf(d.y * iL.y), rintf(d.z * iL.z));
    if (sh.x != 0.0F || sh.y != 0.0F || sh.z != 0.0F)
    {
        d  = make_float3(d.x - sh.x * L.x, d.y - sh.y * L.y, d.z - sh.z * L.z);
        xv = make_float3(old.x + d.x, old.y + d.y, old.z + d.z);
    }
    return xv;
}

//! Analytic VS3OUT velocity (vsite.cpp constr_vsite3OUT, VSiteCalculateVelocity::Yes)
__device__ __forceinline__ float3 vs3OutVel(float3 vi, float3 vj, float3 vk, float3 xij, float3 xik, float4 p)
{
    const float3 vij = make_float3(vj.x - vi.x, vj.y - vi.y, vj.z - vi.z);
    const float3 vik = make_float3(vk.x - vi.x, vk.y - vi.y, vk.z - vi.z);
    const float3 t1  = cross3(vij, xik);
    const float3 t2  = cross3(xij, vik);
    return make_float3(vi.x + p.x * vij.x + p.y * vik.x + p.z * (t1.x + t2.x),
                       vi.y + p.x * vij.y + p.y * vik.y + p.z * (t1.y + t2.y),
                       vi.z + p.x * vij.z + p.y * vik.z + p.z * (t1.z + t2.z));
}

//! spread_vsite3OUT force components for vsite force fv (fi = fv - fj - fk)
__device__ __forceinline__ void vs3OutSpread(float3 fv, float3 xij, float3 xik, float4 p, float3& fi, float3& fj,
                                             float3& fk)
{
    const float cfx = p.z * fv.x, cfy = p.z * fv.y, cfz = p.z * fv.z;
    fj = make_float3(p.x * fv.x - xik.z * cfy + xik.y * cfz, xik.z * cfx + p.x * fv.y - xik.x * cfz,
                     -xik.y * cfx + xik.x * cfy + p.x * fv.z);
    fk = make_float3(p.y * fv.x + xij.z * cfy - xij.y * cfz, -xij.z * cfx + p.y * fv.y + xij.x * cfz,
                     xij.y * cfx - xij.x * cfy + p.y * fv.z);
    fi = make_float3(fv.x - fj.x - fk.x, fv.y - fj.y - fk.y, fv.z - fj.z - fk.z);
}

//! md.cpp: vsite velocities are (re)constructed only at step % 1000 == 0; standalone callers (no epoch) always
__device__ __forceinline__ bool vsiteVelocityStep(const std::int64_t* epochStartStep, int offset)
{
    return epochStartStep == nullptr || ((*epochStartStep + offset) % c_vsiteVelocityInterval) == 0;
}

//! constr_vsite3OUT + same-image rule; analytic velocities on refresh steps (vsiteVelocityStep), else v kept.
//! No-op when the preceding launchConstrainedUpdateA already constructed the vsites (*fresh != 0).
__global__ void constructVs3OutKernel(float4* x, float4* v, const int* __restrict__ slotOfOrig,
                                      const int4* __restrict__ vs, const float4* __restrict__ par, int nVs,
                                      const double* box, const std::int64_t* epochStartStep, int epochOffset,
                                      const int* fresh)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nVs || (fresh != nullptr && *fresh != 0))
    {
        return;
    }
    const float3 L   = make_float3(float(box[0]), float(box[1]), float(box[2]));
    const float3 iL  = make_float3(1.0F / L.x, 1.0F / L.y, 1.0F / L.z);
    const int4   a   = vs[t];
    const int    sv  = slotOfOrig[a.x], si = slotOfOrig[a.y], sj = slotOfOrig[a.z], sk = slotOfOrig[a.w];
    const float3 xi  = xyz(x[si]);
    const float3 xij = pbcDx3(xyz(x[sj]), xi, L, iL); // pbc_rvec_sub(xj, xi)
    const float3 xik = pbcDx3(xyz(x[sk]), xi, L, iL);
    const float4 p   = par[t];
    const float4 old = x[sv];
    const float3 xv  = vsSameImage(vs3OutPos(xi, xij, xik, p), xyz(old), L, iL);
    x[sv]            = make_float4(xv.x, xv.y, xv.z, old.w);
    if (vsiteVelocityStep(epochStartStep, epochOffset))
    {
        const float3 vv = vs3OutVel(xyz(v[si]), xyz(v[sj]), xyz(v[sk]), xij, xik, p);
        v[sv]           = make_float4(vv.x, vv.y, vv.z, v[sv].w);
    }
}

//! spread_vsite3OUT; vsite force cleared; VIR adds -1/2 * dxdf (atom virial = site virial - 1/2 dxdf).
template<bool VIR>
__global__ void __launch_bounds__(c_blockSize)
        spreadVs3OutKernel(const float4* __restrict__ x, float4* f, const int* __restrict__ slotOfOrig,
                           const int4* __restrict__ vs, const float4* __restrict__ par, int nVs,
                           const double* box, double* forceVir6)
{
    const float3 L  = make_float3(float(box[0]), float(box[1]), float(box[2]));
    const float3 iL = make_float3(1.0F / L.x, 1.0F / L.y, 1.0F / L.z);
    const int    t  = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] float vir[6] = { 0, 0, 0, 0, 0, 0 };
    if (t < nVs)
    {
        const int4   a   = vs[t];
        const int    sv = slotOfOrig[a.x], si = slotOfOrig[a.y], sj = slotOfOrig[a.z], sk = slotOfOrig[a.w];
        const float4 fv4 = f[sv];
        const float3 fv  = make_float3(fv4.x, fv4.y, fv4.z);
        const float4 xi  = x[si];
        const float3 xij = pbcDx(x[sj], xi, L, iL);
        const float3 xik = pbcDx(x[sk], xi, L, iL);
        const float4 p   = par[t];
        float3 fi, fj, fk;
        vs3OutSpread(fv, xij, xik, p, fi, fj, fk);
        addF(f, si, fi);
        addF(f, sj, fj);
        addF(f, sk, fk);
        f[sv] = make_float4(0.0F, 0.0F, 0.0F, fv4.w);
        if constexpr (VIR)
        {
            const float3 xiv = pbcDx(x[sv], xi, L, iL);
            addVir(vir, xij, fj); // dxdf = -xiv (x) fv + xij (x) fj + xik (x) fk
            addVir(vir, xik, fk);
            addVir(vir, xiv, make_float3(-fv.x, -fv.y, -fv.z));
        }
    }
    if constexpr (VIR)
    {
        __shared__ float s_red[c_warps][6];
        const int        lane = threadIdx.x & 31, warp = threadIdx.x / 32;
#pragma unroll
        for (int k = 0; k < 6; k++)
        {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                vir[k] += __shfl_xor_sync(c_fullMask, vir[k], o);
            }
            if (lane == 0)
            {
                s_red[warp][k] = vir[k];
            }
        }
        __syncthreads();
        if (threadIdx.x < 6)
        {
            double sum = 0.0;
            for (int w2 = 0; w2 < c_warps; w2++)
            {
                sum += s_red[w2][threadIdx.x];
            }
            atomicAdd(&forceVir6[threadIdx.x], -0.5 * sum);
        }
    }
}

// --------------------------- System A: leapfrog + triangle LINCS ------------------------------
struct UpdateArgs
{
    float4*               x;
    float4*               v;
    float4*               f;
    const int*            origOfSlot;
    const int*            slotOfOrig;
    const float*          lambda;
    const unsigned short* tcGroup;
    double*               shakeVir6;
    float*                constrRmsd;
    int*                  failure;
    const double*         box;
    int                   nAtoms;
    float                 dt;
    const unsigned char*  isConstrainedOrig;
    const int*            conAtomOrig;
    const int2*           conLocal;
    const float*          conLength;
    const int*            conCount;
    const int*            conTriBits;
    const int*            conCoupledLane;
    const float*          conMassFactor;
    int                   nConWarps, nConstraints, order, iter, hasTriangles, nLeapBlocks;
    float                 wfac;
    // register path (small components) + fused VS3OUT
    const int4*           smAtom;
    const int4*           smInfo;
    const float4*         smLen;
    const float4*         smMf;
    const unsigned char*  smSkipOrig;
    const int*            smVsStart;
    const int2*           smVsOrig;
    const float4*         smVsPar;
    int                   nSmall, doSpread, doConstruct, epochOffset;
    const std::int64_t*   epochStartStep;
    double*               forceVir6;
    int*                  vsFresh;
    const int4*           triAtom;
    const float4*         triLen;
    const float4*         triMf;
    const int*            triVsOrig;
    const float4*         triVsPar;
};

//! LINCS block: warp w owns whole coupled components; leapfrog of its atoms, LINCS (main GPU algorithm
//! incl. triangle extra expansion), velocity correction, virial, RMSD (lincs.cpp cconerr), zero f.
template<bool APPLY, bool VIR, bool ENER>
__device__ void lincsBlock(const UpdateArgs& u, float* smem)
{
    constexpr int A    = c_lincsWarpAtoms;
    const int     lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float3  L    = make_float3(float(u.box[0]), float(u.box[1]), float(u.box[2]));
    const float3  iL   = make_float3(1.0F / L.x, 1.0F / L.y, 1.0F / L.z);
    [[maybe_unused]] float red[7] = { 0, 0, 0, 0, 0, 0, 0 };
    bool          warn   = false;
    if (w < u.nConWarps)
    {
        float* sx  = smem + w * c_lincsWarpFloats;
        float* sy  = sx + A;
        float* sz  = sy + A;
        float* sox = sz + A;
        float* soy = sox + A;
        float* soz = soy + A;
        float* svx = soz + A;
        float* svy = svx + A;
        float* svz = svy + A;
        float* sim = svz + A;
        float* srx = sim + A;
        float* sry = srx + 32;
        float* srz = sry + 32;
        float* srh = srz + 32; // [2][32]
        for (int k = lane; k < A; k += 32)
        {
            const int orig = u.conAtomOrig[w * A + k];
            if (orig >= 0)
            {
                const int    slot = u.slotOfOrig[orig];
                const float4 xx = u.x[slot], vv = u.v[slot], ff = u.f[slot];
                const float  im  = vv.w;
                const float  lam = APPLY ? u.lambda[u.tcGroup[orig]] : 1.0F;
                const float  nvx = lam * vv.x + ff.x * im * u.dt;
                const float  nvy = lam * vv.y + ff.y * im * u.dt;
                const float  nvz = lam * vv.z + ff.z * im * u.dt;
                sox[k] = xx.x;
                soy[k] = xx.y;
                soz[k] = xx.z;
                sx[k]  = xx.x + nvx * u.dt;
                sy[k]  = xx.y + nvy * u.dt;
                sz[k]  = xx.z + nvz * u.dt;
                svx[k] = nvx;
                svy[k] = nvy;
                svz[k] = nvz;
                sim[k] = im;
                u.f[slot] = make_float4(0.0F, 0.0F, 0.0F, ff.w);
            }
        }
        __syncwarp();
        const int  c      = w * 32 + lane;
        const int2 la     = u.conLocal[c];
        const bool active = la.x >= 0;
        const int  i = active ? la.x : 0, j = active ? la.y : 0;
        const float len = active ? u.conLength[c] : 0.0F;
        const float imi = active ? sim[i] : 0.0F, imj = active ? sim[j] : 0.0F;
        const float sqrtRM = active ? rsqrtf(imi + imj) : 0.0F;
        float3      rc     = make_float3(0.0F, 0.0F, 0.0F);
        if (active)
        {
            const float3 d  = pbcDx3(make_float3(sox[i], soy[i], soz[i]), make_float3(sox[j], soy[j], soz[j]), L, iL);
            const float  rl = rsqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
            rc              = make_float3(rl * d.x, rl * d.y, rl * d.z);
        }
        srx[lane] = rc.x;
        sry[lane] = rc.y;
        srz[lane] = rc.z;
        __syncwarp();
        const int count   = active ? u.conCount[c] : 0;
        const int triBits = active ? u.conTriBits[c] : 0;
        int       cl[c_lincsMaxCoupled];
        float     coef[c_lincsMaxCoupled];
#pragma unroll
        for (int n = 0; n < c_lincsMaxCoupled; n++)
        {
            cl[n]   = lane;
            coef[n] = 0.0F;
            if (n < count)
            {
                cl[n]   = u.conCoupledLane[c * c_lincsMaxCoupled + n];
                coef[n] = u.conMassFactor[c * c_lincsMaxCoupled + n]
                          * (rc.x * srx[cl[n]] + rc.y * sry[cl[n]] + rc.z * srz[cl[n]]);
            }
        }
        // Neumann expansion, double-buffered rhs exactly as lincs_gpu_internal.cu (incl. triangle pass)
        auto expand = [&](float sol) {
            for (int rec = 0; rec < u.order; rec++)
            {
                __syncwarp();
                float mvb = 0.0F;
#pragma unroll
                for (int n = 0; n < c_lincsMaxCoupled; n++)
                {
                    if (n < count)
                    {
                        mvb = mvb + coef[n] * srh[32 * (rec % 2) + cl[n]];
                    }
                }
                srh[lane + 32 * ((rec + 1) % 2)] = mvb;
                sol                              = sol + mvb;
            }
            if (u.hasTriangles)
            {
                for (int rec = 0; rec < u.order; rec++)
                {
                    __syncwarp();
                    float mvb = 0.0F;
#pragma unroll
                    for (int n = 0; n < c_lincsMaxCoupled; n++)
                    {
                        if (n < count && (triBits & (1 << n)))
                        {
                            mvb = mvb + coef[n] * srh[32 * ((u.order + rec) % 2) + cl[n]];
                        }
                    }
                    srh[lane + 32 * ((u.order + rec + 1) % 2)] = mvb;
                    sol                                        = sol + mvb;
                }
            }
            return sol;
        };
        float sol = 0.0F;
        if (active)
        {
            const float3 d = pbcDx3(make_float3(sx[i], sy[i], sz[i]), make_float3(sx[j], sy[j], sz[j]), L, iL);
            sol            = sqrtRM * ((rc.x * d.x + rc.y * d.y + rc.z * d.z) - len);
        }
        srh[lane]  = sol;
        sol        = expand(sol);
        float lagr = sqrtRM * sol;
        if (active)
        {
            const float3 tmp = make_float3(rc.x * lagr, rc.y * lagr, rc.z * lagr);
            atomicAdd(&sx[i], -tmp.x * imi);
            atomicAdd(&sy[i], -tmp.y * imi);
            atomicAdd(&sz[i], -tmp.z * imi);
            atomicAdd(&sx[j], tmp.x * imj);
            atomicAdd(&sy[j], tmp.y * imj);
            atomicAdd(&sz[j], tmp.z * imj);
        }
        for (int it = 0; it < u.iter; it++)
        {
            __syncwarp();
            float proj = 0.0F;
            if (active)
            {
                const float3 d = pbcDx3(make_float3(sx[i], sy[i], sz[i]), make_float3(sx[j], sy[j], sz[j]), L, iL);
                const float len2  = len * len;
                const float dlen2 = 2.0F * len2 - (d.x * d.x + d.y * d.y + d.z * d.z);
                warn              = warn || (dlen2 < u.wfac * len2);
                proj = (dlen2 > 0.0F) ? sqrtRM * (len - dlen2 * rsqrtf(dlen2)) : sqrtRM * len;
            }
            srh[lane]         = proj;
            const float s2    = expand(proj);
            const float smsol = sqrtRM * s2;
            lagr += smsol;
            if (active)
            {
                const float3 tmp = make_float3(rc.x * smsol, rc.y * smsol, rc.z * smsol);
                atomicAdd(&sx[i], -tmp.x * imi);
                atomicAdd(&sy[i], -tmp.y * imi);
                atomicAdd(&sz[i], -tmp.z * imi);
                atomicAdd(&sx[j], tmp.x * imj);
                atomicAdd(&sy[j], tmp.y * imj);
                atomicAdd(&sz[j], tmp.z * imj);
            }
        }
        __syncwarp();
        if (active)
        {
            const float invdt = 1.0F / u.dt;
            const float3 tv   = make_float3(rc.x * invdt * lagr, rc.y * invdt * lagr, rc.z * invdt * lagr);
            atomicAdd(&svx[i], -tv.x * imi);
            atomicAdd(&svy[i], -tv.y * imi);
            atomicAdd(&svz[i], -tv.z * imi);
            atomicAdd(&svx[j], tv.x * imj);
            atomicAdd(&svy[j], tv.y * imj);
            atomicAdd(&svz[j], tv.z * imj);
            if constexpr (VIR)
            {
                const float mult = len * lagr;
                red[0]           = mult * rc.x * rc.x;
                red[1]           = mult * rc.y * rc.y;
                red[2]           = mult * rc.z * rc.z;
                red[3]           = mult * rc.x * rc.y;
                red[4]           = mult * rc.x * rc.z;
                red[5]           = mult * rc.y * rc.z;
            }
            if constexpr (ENER)
            {
                const float3 d  = pbcDx3(make_float3(sx[i], sy[i], sz[i]), make_float3(sx[j], sy[j], sz[j]), L, iL);
                const float  dd = fabsf(sqrtf(d.x * d.x + d.y * d.y + d.z * d.z) / len - 1.0F);
                red[6]          = dd * dd;
            }
        }
        __syncwarp();
        for (int k = lane; k < A; k += 32)
        {
            const int orig = u.conAtomOrig[w * A + k];
            if (orig >= 0)
            {
                const int slot = u.slotOfOrig[orig];
                u.x[slot]      = make_float4(sx[k], sy[k], sz[k], u.x[slot].w);
                u.v[slot]      = make_float4(svx[k], svy[k], svz[k], sim[k]);
            }
        }
    }
    if (warn)
    {
        atomicOr(u.failure, 1);
    }
    if constexpr (VIR || ENER)
    {
        __shared__ double s_r[32][7];
#pragma unroll
        for (int k = 0; k < 7; k++)
        {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                red[k] += __shfl_xor_sync(c_fullMask, red[k], o);
            }
            if (lane == 0)
            {
                s_r[w][k] = red[k];
            }
        }
        __syncthreads();
        if (threadIdx.x < 7)
        {
            double sum = 0.0;
            for (int w2 = 0; w2 < int(blockDim.x / 32); w2++)
            {
                sum += s_r[w2][threadIdx.x];
            }
            if (threadIdx.x < 6)
            {
                if constexpr (VIR)
                {
                    atomicAdd(&u.shakeVir6[threadIdx.x], 0.5 / (double(u.dt) * double(u.dt)) * sum);
                }
            }
            else if constexpr (ENER)
            {
                u.constrRmsd[0] = u.nConstraints > 0 ? float(sqrt(sum / u.nConstraints)) : 0.0F;
            }
        }
    }
}

//! Leap-frog of one slot exactly as updateMDLeapfrogSimple: v = lambda v + f invM dt, x += v dt, for every atom
//! including virtual sites (invM = 0: v = lambda v, x moves by v dt and is rebuilt before use); f cleared.
template<bool APPLY>
__device__ __forceinline__ void leapfrogSlot(const UpdateArgs& u, const unsigned char* __restrict__ skipOrig, int block)
{
    const int slot = block * blockDim.x + threadIdx.x;
    if (slot >= u.nAtoms)
    {
        return;
    }
    const int orig = u.origOfSlot[slot];
    if (skipOrig != nullptr && skipOrig[orig] != 0)
    {
        return;
    }
    const float4 ff  = u.f[slot];
    float4       vv  = u.v[slot];
    const float  im  = vv.w;
    const float  lam = APPLY ? u.lambda[u.tcGroup[orig]] : 1.0F;
    vv.x             = lam * vv.x + ff.x * im * u.dt;
    vv.y             = lam * vv.y + ff.y * im * u.dt;
    vv.z             = lam * vv.z + ff.z * im * u.dt;
    float4 xx        = u.x[slot];
    xx.x += vv.x * u.dt;
    xx.y += vv.y * u.dt;
    xx.z += vv.z * u.dt;
    u.x[slot] = xx;
    u.v[slot] = vv;
    u.f[slot] = make_float4(0.0F, 0.0F, 0.0F, ff.w);
}

//! Warp path. Blocks [0, nLeapBlocks): leap-frog of every atom not owned by LINCS; last block: LINCS.
template<bool APPLY, bool VIR, bool ENER>
__global__ void constrainedUpdateKernel(UpdateArgs u)
{
    extern __shared__ float s_lincs[];
    if (blockIdx.x == 0 && threadIdx.x == 0 && u.vsFresh != nullptr)
    {
        *u.vsFresh = 0; // launchConstructVsitesA rebuilds the vsites at the next step
    }
    if (int(blockIdx.x) < u.nLeapBlocks)
    {
        leapfrogSlot<APPLY>(u, u.isConstrainedOrig, blockIdx.x);
        return;
    }
    lincsBlock<APPLY, VIR, ENER>(u, s_lincs);
}

// ------------- Register path: small isolated constraint components (A: 96 CHOL triangles) -------------
constexpr int c_smallBlock = 128;

//! Register select by a runtime local index (0..2). Opaque PTX selp: plain ternaries on array elements get turned
//! back into dynamically indexed local-memory arrays by the compiler.
__device__ __forceinline__ float selp(float a, float b, int takeA)
{
    float r;
    asm("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %3, 0;\n\tselp.f32 %0, %1, %2, p;\n\t}"
        : "=f"(r)
        : "f"(a), "f"(b), "r"(takeA));
    return r;
}
__device__ __forceinline__ float sel3(float a0, float a1, float a2, int i)
{
    return selp(a0, selp(a1, a2, i == 1), i == 0);
}
__device__ __forceinline__ float3 sel3(const float3& a0, const float3& a1, const float3& a2, int i)
{
    return make_float3(sel3(a0.x, a1.x, a2.x, i), sel3(a0.y, a1.y, a2.y, i), sel3(a0.z, a1.z, a2.z, i));
}
//! a + d*s with the product rounded first: the arithmetic of main's lincs_gpu atomicAdd(&x, -tmp * invMass)
__device__ __forceinline__ float3 addScaled(float3 a, float3 d, float s)
{
    return make_float3(__fadd_rn(a.x, __fmul_rn(d.x, s)), __fadd_rn(a.y, __fmul_rn(d.y, s)),
                       __fadd_rn(a.z, __fmul_rn(d.z, s)));
}

//! One Neumann pass set of the register path: order recursions over all couplings, then (triangles) order more
//! over triangle couplings only; recursion-for-recursion identical to lincsBlock / main lincs_gpu.
__device__ __forceinline__ void smallExpand(float (&r)[3], float (&sol)[3], const float (&coef)[3][2],
                                            const int (&oth)[3][2], const bool (&cpl)[3][2], const bool (&tri)[3][2],
                                            int order, bool hasTriangles)
{
    for (int pass = 0; pass < (hasTriangles ? 2 : 1); pass++)
    {
        for (int rec = 0; rec < order; rec++)
        {
            float nr[3];
#pragma unroll
            for (int b = 0; b < 3; b++)
            {
                float mvb = 0.0F;
#pragma unroll
                for (int q = 0; q < 2; q++)
                {
                    if (cpl[b][q] && (pass == 0 || tri[b][q]))
                    {
                        mvb = mvb + coef[b][q] * sel3(r[0], r[1], r[2], oth[b][q]);
                    }
                }
                nr[b] = mvb;
            }
#pragma unroll
            for (int b = 0; b < 3; b++)
            {
                r[b]   = nr[b];
                sol[b] = sol[b] + nr[b];
            }
        }
    }
}

//! x[ci] -= rc lm invM_i, x[cj] += rc lm invM_j for every active constraint, in constraint order.
__device__ __forceinline__ void smallApply(float3 (&xa)[3], const float (&lm)[3], const float3 (&rc)[3],
                                           const bool (&act)[3], const int (&ci)[3], const int (&cj)[3],
                                           const float (&imi)[3], const float (&imj)[3])
{
#pragma unroll
    for (int b = 0; b < 3; b++)
    {
        if (act[b])
        {
            const float3 tmp = make_float3(rc[b].x * lm[b], rc[b].y * lm[b], rc[b].z * lm[b]);
#pragma unroll
            for (int a = 0; a < 3; a++) // unconditional (+0 for other atoms): no indexed store, arrays stay in registers
            {
                xa[a] = addScaled(xa[a], tmp, selp(-imi[b], selp(imj[b], 0.0F, a == cj[b]), a == ci[b]));
            }
        }
    }
}

//! One component: [fused VS3OUT spread] + leap-frog + LINCS (order + triangle pass, iterations, as lincsBlock)
//! + velocity correction + virial/RMSD terms + [fused VS3OUT construction for the next step]. red: 0-5 constraint
//! virial terms, 6-11 spread dxdf, 12 squared relative deviations.
template<bool APPLY, bool VIR, bool ENER>
__device__ __forceinline__ void lincsSmall(const UpdateArgs& u, int k, bool refreshV, float (&red)[13], bool& warn)
{
    const float3 L        = make_float3(float(u.box[0]), float(u.box[1]), float(u.box[2]));
    const float3 iL       = make_float3(1.0F / L.x, 1.0F / L.y, 1.0F / L.z);
    const int4   at       = u.smAtom[k];
    const int4   info     = u.smInfo[k];
    const float4 lv       = u.smLen[k];
    const float4 mfa      = u.smMf[k];
    const int    vs0      = u.smVsStart != nullptr ? u.smVsStart[k] : 0;
    const int    vs1      = u.smVsStart != nullptr ? u.smVsStart[k + 1] : 0;
    const int    atom[3]  = { at.x, at.y, at.z };
    const float  len[3]   = { lv.x, lv.y, lv.z };
    const float  mf[3][2] = { { mfa.x, mfa.y }, { mfa.z, mfa.w }, { __int_as_float(info.z), __int_as_float(info.w) } };
    int          slot[3];
    float3       xo[3], xn[3], vn[3], fa[3];
    float        im[3], xw[3], fw[3], lam[3];
#pragma unroll
    for (int a = 0; a < 3; a++)
    {
        slot[a] = -1;
        xo[a]   = make_float3(0.0F, 0.0F, 0.0F);
        vn[a]   = xo[a];
        fa[a]   = xo[a];
        im[a]   = 0.0F;
        xw[a]   = 0.0F;
        fw[a]   = 0.0F;
        lam[a]  = 1.0F;
        if (atom[a] >= 0)
        {
            const int    sl = u.slotOfOrig[atom[a]];
            const float4 xx = u.x[sl], vv = u.v[sl], ff = u.f[sl];
            slot[a]         = sl;
            xo[a]           = xyz(xx);
            xw[a]           = xx.w;
            vn[a]           = xyz(vv);
            im[a]           = vv.w;
            fa[a]           = xyz(ff);
            fw[a]           = ff.w;
            if (APPLY)
            {
                lam[a] = u.lambda[u.tcGroup[atom[a]]];
            }
        }
    }
    // Attached virtual sites: [spread their force onto the component atoms], then their own stock leap-frog
    // step (invM 0: v = lambda v, x += v dt), f cleared.
    for (int m = vs0; m < vs1; m++)
    {
        const int2   va  = u.smVsOrig[m];
        const int    sv  = u.slotOfOrig[va.x];
        const float4 fv4 = u.f[sv], xv4 = u.x[sv], vv4 = u.v[sv];
        float3       fv  = xyz(fv4);
        if (u.doSpread)
        {
            const float4 p   = u.smVsPar[m];
            const int    li = va.y & 3, lj = (va.y >> 2) & 3, lk = (va.y >> 4) & 3;
            const float3 xi  = sel3(xo[0], xo[1], xo[2], li);
            const float3 xij = pbcDx3(sel3(xo[0], xo[1], xo[2], lj), xi, L, iL);
            const float3 xik = pbcDx3(sel3(xo[0], xo[1], xo[2], lk), xi, L, iL);
            float3       fi, fj, fk;
            vs3OutSpread(fv, xij, xik, p, fi, fj, fk);
#pragma unroll
            for (int a = 0; a < 3; a++) // exactly one of fi/fj/fk (or +0) per atom, unconditional
            {
                const float3 fs = make_float3(selp(fi.x, selp(fj.x, selp(fk.x, 0.0F, a == lk), a == lj), a == li),
                                              selp(fi.y, selp(fj.y, selp(fk.y, 0.0F, a == lk), a == lj), a == li),
                                              selp(fi.z, selp(fj.z, selp(fk.z, 0.0F, a == lk), a == lj), a == li));
                fa[a] = make_float3(fa[a].x + fs.x, fa[a].y + fs.y, fa[a].z + fs.z);
            }
            if constexpr (VIR)
            {
                const float3 xiv = pbcDx3(xyz(xv4), xi, L, iL);
                addVir(red + 6, xij, fj); // dxdf = -xiv (x) fv + xij (x) fj + xik (x) fk
                addVir(red + 6, xik, fk);
                addVir(red + 6, xiv, make_float3(-fv.x, -fv.y, -fv.z));
            }
            fv = make_float3(0.0F, 0.0F, 0.0F);
        }
        const float  lvs = APPLY ? u.lambda[u.tcGroup[va.x]] : 1.0F;
        const float3 nv  = make_float3(lvs * vv4.x + fv.x * vv4.w * u.dt, lvs * vv4.y + fv.y * vv4.w * u.dt,
                                      lvs * vv4.z + fv.z * vv4.w * u.dt);
        u.v[sv]          = make_float4(nv.x, nv.y, nv.z, vv4.w);
        u.x[sv]          = make_float4(xv4.x + nv.x * u.dt, xv4.y + nv.y * u.dt, xv4.z + nv.z * u.dt, xv4.w);
        u.f[sv]          = make_float4(0.0F, 0.0F, 0.0F, fv4.w);
    }
    // Leap-frog of the component atoms
#pragma unroll
    for (int a = 0; a < 3; a++)
    {
        const float3 nv = make_float3(lam[a] * vn[a].x + fa[a].x * im[a] * u.dt, lam[a] * vn[a].y + fa[a].y * im[a] * u.dt,
                                      lam[a] * vn[a].z + fa[a].z * im[a] * u.dt);
        vn[a]           = nv;
        xn[a]           = make_float3(xo[a].x + nv.x * u.dt, xo[a].y + nv.y * u.dt, xo[a].z + nv.z * u.dt);
    }
    // Constraints, couplings
    const unsigned pa = static_cast<unsigned>(info.x), pb = static_cast<unsigned>(info.y);
    int            ci[3], cj[3];
    bool           act[3];
    float          imi[3], imj[3], sqrtRM[3];
    float3         rc[3];
#pragma unroll
    for (int b = 0; b < 3; b++)
    {
        ci[b]     = static_cast<int>((pa >> (5 * b)) & 3U);
        cj[b]     = static_cast<int>((pa >> (5 * b + 2)) & 3U);
        act[b]    = ((pa >> (5 * b + 4)) & 1U) != 0U;
        imi[b]    = act[b] ? sel3(im[0], im[1], im[2], ci[b]) : 0.0F;
        imj[b]    = act[b] ? sel3(im[0], im[1], im[2], cj[b]) : 0.0F;
        sqrtRM[b] = act[b] ? rsqrtf(imi[b] + imj[b]) : 0.0F;
        rc[b]     = make_float3(0.0F, 0.0F, 0.0F);
        if (act[b])
        {
            const float3 d  = pbcDx3(sel3(xo[0], xo[1], xo[2], ci[b]), sel3(xo[0], xo[1], xo[2], cj[b]), L, iL);
            const float  rl = rsqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
            rc[b]           = make_float3(rl * d.x, rl * d.y, rl * d.z);
        }
    }
    int   oth[3][2];
    bool  cpl[3][2], tri[3][2];
    float coef[3][2];
#pragma unroll
    for (int b = 0; b < 3; b++)
    {
#pragma unroll
        for (int q = 0; q < 2; q++)
        {
            const unsigned fl = pb >> (4 * (2 * b + q));
            oth[b][q]         = static_cast<int>(fl & 3U);
            cpl[b][q]         = ((fl >> 2) & 1U) != 0U;
            tri[b][q]         = ((fl >> 3) & 1U) != 0U;
            const float3 ro   = sel3(rc[0], rc[1], rc[2], oth[b][q]);
            coef[b][q]        = cpl[b][q] ? mf[b][q] * (rc[b].x * ro.x + rc[b].y * ro.y + rc[b].z * ro.z) : 0.0F;
        }
    }
    float r[3], sol[3], lagr[3];
#pragma unroll
    for (int b = 0; b < 3; b++)
    {
        float s0 = 0.0F;
        if (act[b])
        {
            const float3 d = pbcDx3(sel3(xn[0], xn[1], xn[2], ci[b]), sel3(xn[0], xn[1], xn[2], cj[b]), L, iL);
            s0             = sqrtRM[b] * ((rc[b].x * d.x + rc[b].y * d.y + rc[b].z * d.z) - len[b]);
        }
        r[b]   = s0;
        sol[b] = s0;
    }
    smallExpand(r, sol, coef, oth, cpl, tri, u.order, u.hasTriangles != 0);
#pragma unroll
    for (int b = 0; b < 3; b++)
    {
        lagr[b] = sqrtRM[b] * sol[b];
    }
    smallApply(xn, lagr, rc, act, ci, cj, imi, imj);
    for (int it = 0; it < u.iter; it++)
    {
#pragma unroll
        for (int b = 0; b < 3; b++)
        {
            float proj = 0.0F;
            if (act[b])
            {
                const float3 d = pbcDx3(sel3(xn[0], xn[1], xn[2], ci[b]), sel3(xn[0], xn[1], xn[2], cj[b]), L, iL);
                const float  len2  = len[b] * len[b];
                const float  dlen2 = 2.0F * len2 - (d.x * d.x + d.y * d.y + d.z * d.z);
                warn               = warn || (dlen2 < u.wfac * len2);
                proj = (dlen2 > 0.0F) ? sqrtRM[b] * (len[b] - dlen2 * rsqrtf(dlen2)) : sqrtRM[b] * len[b];
            }
            r[b]   = proj;
            sol[b] = proj;
        }
        smallExpand(r, sol, coef, oth, cpl, tri, u.order, u.hasTriangles != 0);
        float sm[3];
#pragma unroll
        for (int b = 0; b < 3; b++)
        {
            sm[b] = sqrtRM[b] * sol[b];
            lagr[b] += sm[b];
        }
        smallApply(xn, sm, rc, act, ci, cj, imi, imj);
    }
    // Velocity correction, constraint virial, RMSD terms
    const float invdt = 1.0F / u.dt;
#pragma unroll
    for (int b = 0; b < 3; b++)
    {
        if (act[b])
        {
            const float3 tv = make_float3(rc[b].x * invdt * lagr[b], rc[b].y * invdt * lagr[b], rc[b].z * invdt * lagr[b]);
#pragma unroll
            for (int a = 0; a < 3; a++)
            {
                vn[a] = addScaled(vn[a], tv, selp(-imi[b], selp(imj[b], 0.0F, a == cj[b]), a == ci[b]));
            }
            if constexpr (VIR)
            {
                const float mult = len[b] * lagr[b];
                red[0] += mult * rc[b].x * rc[b].x;
                red[1] += mult * rc[b].y * rc[b].y;
                red[2] += mult * rc[b].z * rc[b].z;
                red[3] += mult * rc[b].x * rc[b].y;
                red[4] += mult * rc[b].x * rc[b].z;
                red[5] += mult * rc[b].y * rc[b].z;
            }
            if constexpr (ENER)
            {
                const float3 d  = pbcDx3(sel3(xn[0], xn[1], xn[2], ci[b]), sel3(xn[0], xn[1], xn[2], cj[b]), L, iL);
                const float  dd = fabsf(sqrtf(d.x * d.x + d.y * d.y + d.z * d.z) / len[b] - 1.0F);
                red[12] += dd * dd;
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 3; a++)
    {
        if (atom[a] >= 0)
        {
            u.x[slot[a]] = make_float4(xn[a].x, xn[a].y, xn[a].z, xw[a]);
            u.v[slot[a]] = make_float4(vn[a].x, vn[a].y, vn[a].z, im[a]);
            u.f[slot[a]] = make_float4(0.0F, 0.0F, 0.0F, fw[a]);
        }
    }
    // Fused construction for the next step: same functions as constructVs3OutKernel on the same values
    if (u.doConstruct)
    {
        for (int m = vs0; m < vs1; m++)
        {
            const int2   va  = u.smVsOrig[m];
            const int    sv  = u.slotOfOrig[va.x];
            const float4 p   = u.smVsPar[m];
            const int    li = va.y & 3, lj = (va.y >> 2) & 3, lk = (va.y >> 4) & 3;
            const float3 xi  = sel3(xn[0], xn[1], xn[2], li);
            const float3 xij = pbcDx3(sel3(xn[0], xn[1], xn[2], lj), xi, L, iL);
            const float3 xik = pbcDx3(sel3(xn[0], xn[1], xn[2], lk), xi, L, iL);
            const float4 old = u.x[sv]; // as moved by this thread's leap-frog above
            const float3 xv  = vsSameImage(vs3OutPos(xi, xij, xik, p), xyz(old), L, iL);
            u.x[sv]          = make_float4(xv.x, xv.y, xv.z, old.w);
            if (refreshV)
            {
                const float3 vv = vs3OutVel(sel3(vn[0], vn[1], vn[2], li), sel3(vn[0], vn[1], vn[2], lj),
                                            sel3(vn[0], vn[1], vn[2], lk), xij, xik, p);
                u.v[sv]         = make_float4(vv.x, vv.y, vv.z, u.v[sv].w);
            }
        }
    }
}

// ---------------- Triangle path (A: 96 isolated CHOL triangles + 5 VS3OUT sites each) ----------------
//! Symmetric 3x3 matrix. The LINCS coupling matrix of a triangle is symmetric (mf_bc = mf_cb) and polynomials in it
//! commute, so every product below is symmetric.
struct Sym3
{
    float d0, d1, d2, o01, o02, o12;
};
__device__ __forceinline__ Sym3 symMul(const Sym3& a, const Sym3& b)
{
    Sym3 c;
    c.d0  = a.d0 * b.d0 + a.o01 * b.o01 + a.o02 * b.o02;
    c.d1  = a.o01 * b.o01 + a.d1 * b.d1 + a.o12 * b.o12;
    c.d2  = a.o02 * b.o02 + a.o12 * b.o12 + a.d2 * b.d2;
    c.o01 = a.d0 * b.o01 + a.o01 * b.d1 + a.o02 * b.o12;
    c.o02 = a.d0 * b.o02 + a.o01 * b.o12 + a.o02 * b.d2;
    c.o12 = a.o01 * b.o02 + a.d1 * b.o12 + a.o12 * b.d2;
    return c;
}
__device__ __forceinline__ Sym3 symAdd(const Sym3& a, const Sym3& b)
{
    return { a.d0 + b.d0, a.d1 + b.d1, a.d2 + b.d2, a.o01 + b.o01, a.o02 + b.o02, a.o12 + b.o12 };
}
//! P = sum_{k=0}^{terms-1} A^k (terms >= 1) by binary doubling (S_2n = S_n + A^n S_n; S_n+1 = S_n + A^n).
//! On an isolated triangle every coupling is a triangle coupling, so LINCS order N plus the triangle pass
//! (lincs_gpu / lincs.cpp: N recursions over all couplings, N more over triangle couplings, continuing the same
//! rhs) is exactly sol = P rhs with terms = 2N + 1 (N + 1 without the triangle pass): the same truncated series,
//! evaluated in 9 instead of 16 dependent matrix-vector steps, once per step for all three solves.
__device__ __forceinline__ Sym3 neumannPoly(const Sym3& a, int terms)
{
    Sym3 sum = { 1.0F, 1.0F, 1.0F, 0.0F, 0.0F, 0.0F };
    Sym3 pw  = a;
    for (int bit = 30 - __clz(terms); bit >= 0; bit--)
    {
        sum = symAdd(sum, symMul(pw, sum));
        pw  = symMul(pw, pw);
        if ((terms >> bit) & 1)
        {
            sum = symAdd(sum, pw);
            if (bit > 0)
            {
                pw = symMul(pw, a);
            }
        }
    }
    return sum;
}
//! Canonical constraint b of a triangle: (0,1), (0,2), (1,2); x_i - x_j (pbc_dx_aiuc)
__device__ __forceinline__ float3 triDx(const float3 (&x)[3], int b, float3 L, float3 iL)
{
    return b == 0 ? pbcDx3(x[0], x[1], L, iL) : (b == 1 ? pbcDx3(x[0], x[2], L, iL) : pbcDx3(x[1], x[2], L, iL));
}
//! One LINCS solve: m = sqrtRM (P r); x_i -= rc m invM_i, x_j += rc m invM_j in constraint order (main's arithmetic)
__device__ __forceinline__ void triSolveApply(float3 (&x)[3], float (&lagr)[3], const Sym3& P, const float (&r)[3],
                                              const float3 (&rc)[3], const float (&sqrtRM)[3], const float (&im)[3],
                                              bool accumulate)
{
    const float sol[3] = { P.d0 * r[0] + P.o01 * r[1] + P.o02 * r[2], P.o01 * r[0] + P.d1 * r[1] + P.o12 * r[2],
                           P.o02 * r[0] + P.o12 * r[1] + P.d2 * r[2] };
#pragma unroll
    for (int b = 0; b < 3; b++)
    {
        const float  m   = sqrtRM[b] * sol[b];
        const float3 tmp = make_float3(rc[b].x * m, rc[b].y * m, rc[b].z * m);
        const int    i = b == 2 ? 1 : 0, j = b == 0 ? 1 : 2;
        lagr[b]          = accumulate ? lagr[b] + m : m;
        x[i]             = addScaled(x[i], tmp, -im[i]);
        x[j]             = addScaled(x[j], tmp, im[j]);
    }
}

//! One canonical triangle + its attached VS3OUT sites, entirely in registers: [spread] -> stock leap-frog of
//! atoms and vsites -> LINCS (initial solve + iterations with one P) -> velocity correction, virial and RMSD terms
//! -> [construct for the next step]. All global loads are issued before any store. red as lincsSmall.
template<bool APPLY, bool VIR, bool ENER>
__device__ __forceinline__ void lincsTri(const UpdateArgs& u, int k, bool refreshV, float (&red)[13], bool& warn)
{
    const float3 L     = make_float3(float(u.box[0]), float(u.box[1]), float(u.box[2]));
    const float3 iL    = make_float3(1.0F / L.x, 1.0F / L.y, 1.0F / L.z);
    const int4   at    = u.triAtom[k];
    const float4 ln    = u.triLen[k];
    const float4 mfv   = u.triMf[k];
    const int    nvs   = at.w & 15;
    const int    li    = (at.w >> 4) & 3, lj = (at.w >> 6) & 3, lk = (at.w >> 8) & 3;
    const int    sl[3] = { u.slotOfOrig[at.x], u.slotOfOrig[at.y], u.slotOfOrig[at.z] };
    int          vsl[c_triMaxVs];
    float        vlam[c_triMaxVs];
#pragma unroll
    for (int m = 0; m < c_triMaxVs; m++) // unconditional (padding entries are valid atoms): one load level fewer
    {
        const int vo = u.triVsOrig[k * c_triMaxVs + m];
        vsl[m]       = u.slotOfOrig[vo];
        vlam[m]      = APPLY ? u.lambda[u.tcGroup[vo]] : 1.0F;
    }
    float3 xo[3], vn[3], fa[3];
    float  im[3], xw[3], fw[3], lam[3];
    {
        const int orig[3] = { at.x, at.y, at.z };
#pragma unroll
        for (int a = 0; a < 3; a++)
        {
            const float4 xx = u.x[sl[a]], vq = u.v[sl[a]], ff = u.f[sl[a]];
            xo[a]           = xyz(xx);
            xw[a]           = xx.w;
            vn[a]           = xyz(vq);
            im[a]           = vq.w;
            fa[a]           = xyz(ff);
            fw[a]           = ff.w;
            lam[a]          = APPLY ? u.lambda[u.tcGroup[orig[a]]] : 1.0F;
        }
    }
    float4 vx[c_triMaxVs], vv[c_triMaxVs];
    float3 vf[c_triMaxVs];
    float  vfw[c_triMaxVs];
#pragma unroll
    for (int m = 0; m < c_triMaxVs; m++)
    {
        const float4 ff = u.f[vsl[m]];
        const bool   on = m < nvs;
        vx[m]           = u.x[vsl[m]];
        vv[m]           = u.v[vsl[m]];
        vf[m]           = make_float3(selp(ff.x, 0.0F, on), selp(ff.y, 0.0F, on), selp(ff.z, 0.0F, on));
        vfw[m]          = ff.w;
    }
    // Fused spread on the old frame: every attached vsite of a triangle is built from the same (li, lj, lk)
    if (u.doSpread && nvs > 0)
    {
        const float3 xi  = sel3(xo[0], xo[1], xo[2], li);
        const float3 xij = pbcDx3(sel3(xo[0], xo[1], xo[2], lj), xi, L, iL);
        const float3 xik = pbcDx3(sel3(xo[0], xo[1], xo[2], lk), xi, L, iL);
        // spread_vsite3OUT is linear in fv with (xij, xik) shared by the triangle's vsites: spread the totals
        // S = sum fv, Sa = sum a fv, Sb = sum b fv, Sc = sum c fv (padding entries carry zero force)
        float3 S = make_float3(0.0F, 0.0F, 0.0F), Sa = S, Sb = S, Sc = S;
#pragma unroll
        for (int m = 0; m < c_triMaxVs; m++)
        {
            const float4 p  = u.triVsPar[k * c_triMaxVs + m];
            const float3 fv = vf[m];
            S               = make_float3(S.x + fv.x, S.y + fv.y, S.z + fv.z);
            Sa              = make_float3(Sa.x + p.x * fv.x, Sa.y + p.x * fv.y, Sa.z + p.x * fv.z);
            Sb              = make_float3(Sb.x + p.y * fv.x, Sb.y + p.y * fv.y, Sb.z + p.y * fv.z);
            Sc              = make_float3(Sc.x + p.z * fv.x, Sc.y + p.z * fv.y, Sc.z + p.z * fv.z);
            if constexpr (VIR)
            {
                const float3 xiv = pbcDx3(xyz(vx[m]), xi, L, iL); // dxdf += -xiv (x) fv
                addVir(red + 6, xiv, make_float3(-fv.x, -fv.y, -fv.z));
            }
            vf[m] = make_float3(0.0F, 0.0F, 0.0F);
        }
        const float3 cxk = cross3(xik, Sc), cxj = cross3(xij, Sc);
        const float3 Fj  = make_float3(Sa.x + cxk.x, Sa.y + cxk.y, Sa.z + cxk.z);
        const float3 Fk  = make_float3(Sb.x - cxj.x, Sb.y - cxj.y, Sb.z - cxj.z);
        const float3 Fi  = make_float3(S.x - Fj.x - Fk.x, S.y - Fj.y - Fk.y, S.z - Fj.z - Fk.z);
        if constexpr (VIR)
        {
            addVir(red + 6, xij, Fj); // dxdf += xij (x) fj + xik (x) fk, summed over the triangle's vsites
            addVir(red + 6, xik, Fk);
        }
#pragma unroll
        for (int a = 0; a < 3; a++) // unconditional select-add: no indexed register arrays
        {
            fa[a] = make_float3(fa[a].x + selp(Fi.x, selp(Fj.x, selp(Fk.x, 0.0F, a == lk), a == lj), a == li),
                                fa[a].y + selp(Fi.y, selp(Fj.y, selp(Fk.y, 0.0F, a == lk), a == lj), a == li),
                                fa[a].z + selp(Fi.z, selp(Fj.z, selp(Fk.z, 0.0F, a == lk), a == lj), a == li));
        }
    }
    // Stock leap-frog: vsites (invMass 0, checked in createBondedTopology: v = lambda v + f*0*dt = lambda v,
    // x += v dt) and the triangle atoms
#pragma unroll
    for (int m = 0; m < c_triMaxVs; m++)
    {
        const float4 q = vv[m];
        vv[m]          = make_float4(vlam[m] * q.x, vlam[m] * q.y, vlam[m] * q.z, q.w);
        vx[m] = make_float4(vx[m].x + vv[m].x * u.dt, vx[m].y + vv[m].y * u.dt, vx[m].z + vv[m].z * u.dt, vx[m].w);
    }
    float3 xn[3];
#pragma unroll
    for (int a = 0; a < 3; a++)
    {
        vn[a] = make_float3(lam[a] * vn[a].x + fa[a].x * im[a] * u.dt, lam[a] * vn[a].y + fa[a].y * im[a] * u.dt,
                            lam[a] * vn[a].z + fa[a].z * im[a] * u.dt);
        xn[a] = make_float3(xo[a].x + vn[a].x * u.dt, xo[a].y + vn[a].y * u.dt, xo[a].z + vn[a].z * u.dt);
    }
    // LINCS on the canonical constraints
    const float len[3]    = { ln.x, ln.y, ln.z };
    const float sqrtRM[3] = { rsqrtf(im[0] + im[1]), rsqrtf(im[0] + im[2]), rsqrtf(im[1] + im[2]) };
    float3      rc[3];
#pragma unroll
    for (int b = 0; b < 3; b++)
    {
        const float3 d  = triDx(xo, b, L, iL);
        const float  rl = rsqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
        rc[b]           = make_float3(rl * d.x, rl * d.y, rl * d.z);
    }
    const Sym3 A = { 0.0F, 0.0F, 0.0F, ln.w * dot3(rc[0], rc[1]), mfv.x * dot3(rc[0], rc[2]), mfv.y * dot3(rc[1], rc[2]) };
    const Sym3 P = neumannPoly(A, u.order + 1 + (u.hasTriangles ? u.order : 0));
    float      rhs[3], lagr[3];
#pragma unroll
    for (int b = 0; b < 3; b++)
    {
        rhs[b] = sqrtRM[b] * (dot3(rc[b], triDx(xn, b, L, iL)) - len[b]);
    }
    triSolveApply(xn, lagr, P, rhs, rc, sqrtRM, im, false);
    for (int it = 0; it < u.iter; it++)
    {
#pragma unroll
        for (int b = 0; b < 3; b++)
        {
            const float3 d     = triDx(xn, b, L, iL);
            const float  len2  = len[b] * len[b];
            const float  dlen2 = 2.0F * len2 - (d.x * d.x + d.y * d.y + d.z * d.z);
            warn               = warn || (dlen2 < u.wfac * len2);
            rhs[b] = (dlen2 > 0.0F) ? sqrtRM[b] * (len[b] - dlen2 * rsqrtf(dlen2)) : sqrtRM[b] * len[b];
        }
        triSolveApply(xn, lagr, P, rhs, rc, sqrtRM, im, true);
    }
    // Velocity correction, constraint virial, RMSD terms
    const float invdt = 1.0F / u.dt;
#pragma unroll
    for (int b = 0; b < 3; b++)
    {
        const int    i = b == 2 ? 1 : 0, j = b == 0 ? 1 : 2;
        const float3 tv = make_float3(rc[b].x * invdt * lagr[b], rc[b].y * invdt * lagr[b], rc[b].z * invdt * lagr[b]);
        vn[i]           = addScaled(vn[i], tv, -im[i]);
        vn[j]           = addScaled(vn[j], tv, im[j]);
        if constexpr (VIR)
        {
            const float mult = len[b] * lagr[b];
            red[0] += mult * rc[b].x * rc[b].x;
            red[1] += mult * rc[b].y * rc[b].y;
            red[2] += mult * rc[b].z * rc[b].z;
            red[3] += mult * rc[b].x * rc[b].y;
            red[4] += mult * rc[b].x * rc[b].z;
            red[5] += mult * rc[b].y * rc[b].z;
        }
        if constexpr (ENER)
        {
            const float3 d  = triDx(xn, b, L, iL);
            const float  dd = fabsf(sqrtf(d.x * d.x + d.y * d.y + d.z * d.z) / len[b] - 1.0F);
            red[12] += dd * dd;
        }
    }
#pragma unroll
    for (int a = 0; a < 3; a++)
    {
        u.x[sl[a]] = make_float4(xn[a].x, xn[a].y, xn[a].z, xw[a]);
        u.v[sl[a]] = make_float4(vn[a].x, vn[a].y, vn[a].z, im[a]);
        u.f[sl[a]] = make_float4(0.0F, 0.0F, 0.0F, fw[a]);
    }
    if (nvs > 0)
    {
        // Construction for the next step on the new frame (same functions as constructVs3OutKernel), else the
        // leap-frog state is stored for the separate construction after coupling
        const float3 xi  = sel3(xn[0], xn[1], xn[2], li);
        const float3 xij = pbcDx3(sel3(xn[0], xn[1], xn[2], lj), xi, L, iL);
        const float3 xik = pbcDx3(sel3(xn[0], xn[1], xn[2], lk), xi, L, iL);
        const float3 vi = sel3(vn[0], vn[1], vn[2], li), vj = sel3(vn[0], vn[1], vn[2], lj);
        const float3 vk = sel3(vn[0], vn[1], vn[2], lk);
#pragma unroll
        for (int m = 0; m < c_triMaxVs; m++)
        {
            if (m < nvs)
            {
                float4 xs = vx[m], vs = vv[m];
                if (u.doConstruct)
                {
                    const float4 p  = u.triVsPar[k * c_triMaxVs + m];
                    const float3 xc = vsSameImage(vs3OutPos(xi, xij, xik, p), xyz(xs), L, iL);
                    xs              = make_float4(xc.x, xc.y, xc.z, xs.w);
                    if (refreshV)
                    {
                        const float3 vc = vs3OutVel(vi, vj, vk, xij, xik, p);
                        vs              = make_float4(vc.x, vc.y, vc.z, vs.w);
                    }
                }
                u.x[vsl[m]] = xs;
                u.v[vsl[m]] = vs;
                u.f[vsl[m]] = make_float4(0.0F, 0.0F, 0.0F, vfw[m]);
            }
        }
    }
}

//! Triangle path. Block 0 (dispatched first): one thread per triangle; blocks 1..nLeapBlocks: leap-frog of every
//! atom not owned by a triangle. The single LINCS block writes shakeVir6 (no memset) and the RMSD.
template<bool APPLY, bool VIR, bool ENER>
__global__ void __launch_bounds__(c_smallBlock) constrainedUpdateTriKernel(UpdateArgs u)
{
    if (blockIdx.x > 0)
    {
        leapfrogSlot<APPLY>(u, u.smSkipOrig, int(blockIdx.x) - 1);
        return;
    }
    float      red[13]  = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    bool       warn     = false;
    const bool refreshV = u.doConstruct && vsiteVelocityStep(u.epochStartStep, u.epochOffset + 1);
    if (threadIdx.x == 0 && u.vsFresh != nullptr)
    {
        *u.vsFresh = u.doConstruct;
    }
    for (int k = threadIdx.x; k < u.nSmall; k += blockDim.x)
    {
        lincsTri<APPLY, VIR, ENER>(u, k, refreshV, red, warn);
    }
    if (warn)
    {
        atomicOr(u.failure, 1);
    }
    if constexpr (VIR || ENER)
    {
        __shared__ float s_r[c_smallBlock / 32][13];
        const int        lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
        for (int c = 0; c < 13; c++)
        {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                red[c] += __shfl_xor_sync(c_fullMask, red[c], o);
            }
            if (lane == 0)
            {
                s_r[w][c] = red[c];
            }
        }
        __syncthreads();
        if (threadIdx.x < 13)
        {
            const int c   = threadIdx.x;
            double    sum = 0.0;
            for (int w2 = 0; w2 < c_smallBlock / 32; w2++)
            {
                sum += double(s_r[w2][c]);
            }
            if (c < 6)
            {
                if constexpr (VIR)
                {
                    u.shakeVir6[c] = 0.5 / (double(u.dt) * double(u.dt)) * sum;
                }
            }
            else if (c < 12)
            {
                if constexpr (VIR)
                {
                    if (u.doSpread)
                    {
                        atomicAdd(&u.forceVir6[c - 6], -0.5 * sum);
                    }
                }
            }
            else
            {
                if constexpr (ENER)
                {
                    u.constrRmsd[0] = u.nConstraints > 0 ? float(sqrt(sum / u.nConstraints)) : 0.0F;
                }
            }
        }
    }
}

//! Register path. Blocks [0, nLeapBlocks): leap-frog of atoms not owned by components; last block: one thread
//! per component (block-stride loop).
template<bool APPLY, bool VIR, bool ENER>
__global__ void __launch_bounds__(c_smallBlock) constrainedUpdateSmallKernel(UpdateArgs u)
{
    if (int(blockIdx.x) < u.nLeapBlocks)
    {
        leapfrogSlot<APPLY>(u, u.smSkipOrig, blockIdx.x);
        return;
    }
    float      red[13] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    bool       warn    = false;
    const bool refreshV = u.doConstruct && vsiteVelocityStep(u.epochStartStep, u.epochOffset + 1);
    if (threadIdx.x == 0 && u.vsFresh != nullptr)
    {
        *u.vsFresh = u.doConstruct;
    }
    for (int k = threadIdx.x; k < u.nSmall; k += blockDim.x)
    {
        lincsSmall<APPLY, VIR, ENER>(u, k, refreshV, red, warn);
    }
    if (warn)
    {
        atomicOr(u.failure, 1);
    }
    if constexpr (VIR || ENER)
    {
        __shared__ double s_r[c_smallBlock / 32][13];
        const int         lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
        for (int c = 0; c < 13; c++)
        {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                red[c] += __shfl_xor_sync(c_fullMask, red[c], o);
            }
            if (lane == 0)
            {
                s_r[w][c] = red[c];
            }
        }
        __syncthreads();
        if (threadIdx.x < 13)
        {
            const int c   = threadIdx.x;
            double    sum = 0.0;
            for (int w2 = 0; w2 < c_smallBlock / 32; w2++)
            {
                sum += s_r[w2][c];
            }
            if (c < 6)
            {
                if constexpr (VIR)
                {
                    atomicAdd(&u.shakeVir6[c], 0.5 / (double(u.dt) * double(u.dt)) * sum);
                }
            }
            else if (c < 12)
            {
                if constexpr (VIR)
                {
                    if (u.doSpread)
                    {
                        atomicAdd(&u.forceVir6[c - 6], -0.5 * sum);
                    }
                }
            }
            else
            {
                if constexpr (ENER)
                {
                    u.constrRmsd[0] = u.nConstraints > 0 ? float(sqrt(sum / u.nConstraints)) : 0.0F;
                }
            }
        }
    }
}

} // namespace opus_bonded

namespace opus_bonded
{
template<typename T>
inline T* upload(const std::vector<T>& h, cudaStream_t stream)
{
    if (h.empty())
    {
        return nullptr;
    }
    T* d = nullptr;
    check(cudaMalloc(&d, h.size() * sizeof(T)), "malloc");
    check(cudaMemcpyAsync(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice, stream), "copy");
    return d;
}

//! Pack coupled-constraint components into warps (lincs_gpu.cpp semantics for couplings/mass factors,
//! lincs.cpp semantics for triangle detection).
inline void buildLincs(const HostSystem& s, const std::vector<int2>& con, const std::vector<float>& len,
                       CgBondedTopology* t, cudaStream_t stream)
{
    const int n  = s.size();
    const int nc = static_cast<int>(con.size());
    t->nAtoms       = n;
    t->nConstraints = nc;
    if (nc == 0)
    {
        return;
    }
    if (s.lincsOrder < 1 || s.lincsIter < 0)
    {
        throw std::runtime_error("opus_bonded: invalid LINCS order/iter in fixture");
    }
    t->lincsOrder = s.lincsOrder;
    t->lincsIter  = s.lincsIter;
    float wfac    = std::cos(0.017453292519943295F * s.lincsWarnAngle);
    t->lincsWfac  = wfac * wfac;
    auto invM     = [&](int a) { return s.v[a].invMass; };

    std::vector<std::vector<int>> atomCons(n);
    for (int c = 0; c < nc; c++)
    {
        if (invM(con[c].x) <= 0.0F || invM(con[c].y) <= 0.0F)
        {
            throw std::runtime_error("opus_bonded: constraint on a massless particle");
        }
        atomCons[con[c].x].push_back(c);
        atomCons[con[c].y].push_back(c);
    }
    std::vector<int> parent(nc);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int a) {
        while (parent[a] != a)
        {
            parent[a] = parent[parent[a]];
            a         = parent[a];
        }
        return a;
    };
    for (const auto& lst : atomCons)
    {
        for (size_t q = 1; q < lst.size(); q++)
        {
            parent[find(lst[q])] = find(lst[0]);
        }
    }
    std::vector<int>              compId(nc, -1), rootComp(nc, -1);
    std::vector<std::vector<int>> comps;
    for (int c = 0; c < nc; c++)
    {
        const int r = find(c);
        if (rootComp[r] < 0)
        {
            rootComp[r] = static_cast<int>(comps.size());
            comps.emplace_back();
        }
        comps[rootComp[r]].push_back(c);
    }
    struct Pack
    {
        std::vector<int> cons, atoms;
    };
    std::vector<Pack> warps;
    for (const auto& comp : comps)
    {
        std::vector<int> atoms;
        for (int c : comp)
        {
            atoms.push_back(con[c].x);
            atoms.push_back(con[c].y);
        }
        std::sort(atoms.begin(), atoms.end());
        atoms.erase(std::unique(atoms.begin(), atoms.end()), atoms.end());
        if (comp.size() > 32 || atoms.size() > size_t(c_lincsWarpAtoms))
        {
            throw std::runtime_error("opus_bonded: coupled constraint component larger than one warp");
        }
        if (warps.empty() || warps.back().cons.size() + comp.size() > 32
            || warps.back().atoms.size() + atoms.size() > size_t(c_lincsWarpAtoms))
        {
            warps.emplace_back();
        }
        warps.back().cons.insert(warps.back().cons.end(), comp.begin(), comp.end());
        warps.back().atoms.insert(warps.back().atoms.end(), atoms.begin(), atoms.end());
    }
    if (warps.size() > 32)
    {
        throw std::runtime_error("opus_bonded: more constraint warps than one LINCS block holds");
    }
    const int nw = static_cast<int>(warps.size());
    t->nConWarps = nw;
    std::vector<int>           atomOrig(size_t(nw) * c_lincsWarpAtoms, -1);
    std::vector<int2>          local(size_t(nw) * 32, make_int2(-1, -1));
    std::vector<float>         length(size_t(nw) * 32, 0.0F);
    std::vector<int>           count(size_t(nw) * 32, 0), tri(size_t(nw) * 32, 0);
    std::vector<int>           cLane(size_t(nw) * 32 * c_lincsMaxCoupled, 0);
    std::vector<float>         mf(size_t(nw) * 32 * c_lincsMaxCoupled, 0.0F);
    std::vector<unsigned char> isCon(n, 0);
    std::vector<int>           laneOf(nc, -1), loc(n, -1);
    for (int w = 0; w < nw; w++)
    {
        for (size_t k = 0; k < warps[w].atoms.size(); k++)
        {
            atomOrig[w * c_lincsWarpAtoms + k] = warps[w].atoms[k];
            loc[warps[w].atoms[k]]             = static_cast<int>(k);
            isCon[warps[w].atoms[k]]           = 1;
        }
        for (size_t l = 0; l < warps[w].cons.size(); l++)
        {
            laneOf[warps[w].cons[l]] = static_cast<int>(l);
        }
        for (size_t l = 0; l < warps[w].cons.size(); l++)
        {
            const int c   = warps[w].cons[l];
            const int a1  = con[c].x, a2 = con[c].y;
            const int idx = w * 32 + static_cast<int>(l);
            local[idx]    = make_int2(loc[a1], loc[a2]);
            length[idx]   = len[c];
            const float sqrtmu1 = 1.0 / std::sqrt(invM(a1) + invM(a2));
            int         cnt     = 0;
            for (int end = 0; end < 2; end++) // couplings through the first, then the second atom
            {
                const int center = end == 0 ? a1 : a2;
                const int other  = end == 0 ? a2 : a1;
                const int s1     = end == 0 ? 1 : -1;
                for (int c2 : atomCons[center])
                {
                    if (c2 == c)
                    {
                        continue;
                    }
                    if (cnt >= c_lincsMaxCoupled)
                    {
                        throw std::runtime_error("opus_bonded: too many coupled constraints");
                    }
                    const int   s2      = con[c2].x == center ? 1 : -1;
                    const float sqrtmu2 = 1.0 / std::sqrt(invM(con[c2].x) + invM(con[c2].y));
                    cLane[idx * c_lincsMaxCoupled + cnt] = laneOf[c2];
                    mf[idx * c_lincsMaxCoupled + cnt]    = float(-s1 * s2) * invM(center) * sqrtmu1 * sqrtmu2;
                    bool triangle = false; // lincs.cpp: a constraint coupled to c2 closes the loop at 'other'
                    for (int a : { con[c2].x, con[c2].y })
                    {
                        for (int c3 : atomCons[a])
                        {
                            triangle = triangle
                                       || (c3 != c && c3 != c2 && (con[c3].x == other || con[c3].y == other));
                        }
                    }
                    if (triangle)
                    {
                        tri[idx] |= 1 << cnt;
                    }
                    cnt++;
                }
            }
            count[idx] = cnt;
            t->hasTriangles = t->hasTriangles || tri[idx] != 0;
        }
        for (int a : warps[w].atoms)
        {
            loc[a] = -1;
        }
    }
    t->d_conAtomOrig       = upload(atomOrig, stream);
    t->d_conLocal          = upload(local, stream);
    t->d_conLength         = upload(length, stream);
    t->d_conCount          = upload(count, stream);
    t->d_conTriBits        = upload(tri, stream);
    t->d_conCoupledLane    = upload(cLane, stream);
    t->d_conMassFactor     = upload(mf, stream);
    t->d_isConstrainedOrig = upload(isCon, stream);
    check(cudaStreamSynchronize(stream), "sync");
}

//! Register-path tables when every coupled-constraint component has <= 3 constraints on <= 3 atoms; couplings,
//! mass factors and triangle bits exactly as buildLincs (coupling order: through the first, then the second
//! atom). Virtual sites are attached (fused spread/construct) only when every vsite is built from atoms of one
//! component. Leaves nSmall = 0 (warp path only) otherwise.
inline void buildSmall(const HostSystem& s, const std::vector<int2>& con, const std::vector<float>& len,
                       const std::vector<int4>& vsA, const std::vector<float4>& vsP, CgBondedTopology* t,
                       cudaStream_t stream)
{
    const int n  = s.size();
    const int nc = static_cast<int>(con.size());
    if (nc == 0)
    {
        return;
    }
    auto invM = [&](int a) { return s.v[a].invMass; };
    std::vector<std::vector<int>> atomCons(n);
    for (int c = 0; c < nc; c++)
    {
        atomCons[con[c].x].push_back(c);
        atomCons[con[c].y].push_back(c);
    }
    std::vector<int> parent(nc);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int a) {
        while (parent[a] != a)
        {
            parent[a] = parent[parent[a]];
            a         = parent[a];
        }
        return a;
    };
    for (const auto& lst : atomCons)
    {
        for (size_t q = 1; q < lst.size(); q++)
        {
            parent[find(lst[q])] = find(lst[0]);
        }
    }
    std::vector<int>              rootComp(nc, -1);
    std::vector<std::vector<int>> comps;
    for (int c = 0; c < nc; c++)
    {
        const int r = find(c);
        if (rootComp[r] < 0)
        {
            rootComp[r] = static_cast<int>(comps.size());
            comps.emplace_back();
        }
        comps[rootComp[r]].push_back(c);
    }
    std::vector<int>           compOf(n, -1), localOf(n, -1);
    std::vector<int4>          smAtom, smInfo;
    std::vector<float4>        smLen, smMf;
    std::vector<unsigned char> skip(n, 0);
    for (size_t k = 0; k < comps.size(); k++)
    {
        const auto&      comp = comps[k];
        std::vector<int> atoms;
        for (int c : comp)
        {
            atoms.push_back(con[c].x);
            atoms.push_back(con[c].y);
        }
        std::sort(atoms.begin(), atoms.end());
        atoms.erase(std::unique(atoms.begin(), atoms.end()), atoms.end());
        if (comp.size() > 3 || atoms.size() > 3)
        {
            return; // not all components small: warp path only
        }
        for (size_t q = 0; q < atoms.size(); q++)
        {
            compOf[atoms[q]]  = static_cast<int>(k);
            localOf[atoms[q]] = static_cast<int>(q);
            skip[atoms[q]]    = 1;
        }
        unsigned pa = 0, pb = 0;
        float    mfv[3][2] = { { 0, 0 }, { 0, 0 }, { 0, 0 } };
        float    lenv[3]   = { 0, 0, 0 };
        for (size_t b = 0; b < comp.size(); b++)
        {
            const int c  = comp[b];
            const int a1 = con[c].x, a2 = con[c].y;
            pa |= static_cast<unsigned>(localOf[a1] | (localOf[a2] << 2) | (1 << 4)) << (5 * b);
            lenv[b]             = len[c];
            const float sqrtmu1 = 1.0 / std::sqrt(invM(a1) + invM(a2));
            int         q       = 0;
            for (int end = 0; end < 2; end++) // couplings through the first, then the second atom
            {
                const int center = end == 0 ? a1 : a2;
                const int other  = end == 0 ? a2 : a1;
                const int s1     = end == 0 ? 1 : -1;
                for (int c2 : atomCons[center])
                {
                    if (c2 == c)
                    {
                        continue;
                    }
                    if (q >= 2)
                    {
                        return; // duplicate constraints: leave it to the warp path
                    }
                    const int   o       = static_cast<int>(std::find(comp.begin(), comp.end(), c2) - comp.begin());
                    const int   s2      = con[c2].x == center ? 1 : -1;
                    const float sqrtmu2 = 1.0 / std::sqrt(invM(con[c2].x) + invM(con[c2].y));
                    mfv[b][q]           = float(-s1 * s2) * invM(center) * sqrtmu1 * sqrtmu2;
                    bool triangle       = false;
                    for (int a : { con[c2].x, con[c2].y })
                    {
                        for (int c3 : atomCons[a])
                        {
                            triangle = triangle
                                       || (c3 != c && c3 != c2 && (con[c3].x == other || con[c3].y == other));
                        }
                    }
                    pb |= static_cast<unsigned>(o | (1 << 2) | (triangle ? (1 << 3) : 0)) << (4 * (2 * b + q));
                    q++;
                }
            }
        }
        int mf20, mf21;
        std::memcpy(&mf20, &mfv[2][0], sizeof(int));
        std::memcpy(&mf21, &mfv[2][1], sizeof(int));
        smAtom.push_back(make_int4(atoms[0], atoms[1], atoms.size() > 2 ? atoms[2] : -1, static_cast<int>(atoms.size())));
        smInfo.push_back(make_int4(static_cast<int>(pa), static_cast<int>(pb), mf20, mf21));
        smLen.push_back(make_float4(lenv[0], lenv[1], lenv[2], 0.0F));
        smMf.push_back(make_float4(mfv[0][0], mfv[0][1], mfv[1][0], mfv[1][1]));
    }
    // Attach virtual sites when each is built only from atoms of a single component
    bool                          attach = !vsA.empty();
    std::vector<std::vector<int>> vsOf(comps.size());
    for (size_t q = 0; q < vsA.size() && attach; q++)
    {
        const int k = compOf[vsA[q].y];
        attach      = k >= 0 && compOf[vsA[q].z] == k && compOf[vsA[q].w] == k;
        if (attach)
        {
            vsOf[k].push_back(static_cast<int>(q));
        }
    }
    std::vector<int>    vsStart;
    std::vector<int2>   vsOrig;
    std::vector<float4> vsPar;
    if (attach)
    {
        vsStart.push_back(0);
        for (size_t k = 0; k < comps.size(); k++)
        {
            for (int q : vsOf[k])
            {
                const int4 v = vsA[q];
                vsOrig.push_back(make_int2(v.x, localOf[v.y] | (localOf[v.z] << 2) | (localOf[v.w] << 4)));
                vsPar.push_back(vsP[q]);
                skip[v.x] = 1;
            }
            vsStart.push_back(static_cast<int>(vsOrig.size()));
        }
    }
    // Triangle path tables: every component an isolated triangle, <= c_triMaxVs attached vsites per triangle,
    // all built from the same local (i, j, k)
    bool                triOk = true;
    std::vector<int4>   triAtom;
    std::vector<float4> triLen, triMf, triVsPar;
    std::vector<int>    triVsOrig;
    for (size_t k = 0; k < comps.size() && triOk; k++)
    {
        const auto& comp = comps[k];
        const int   a[3] = { smAtom[k].x, smAtom[k].y, smAtom[k].z };
        triOk            = comp.size() == 3 && smAtom[k].w == 3;
        float Lc[3]      = { 0, 0, 0 };
        int   found      = 0;
        for (int c : comp)
        {
            if (!triOk)
            {
                break;
            }
            const int lo = std::min(con[c].x, con[c].y), hi = std::max(con[c].x, con[c].y);
            const int b  = (lo == a[0] && hi == a[1]) ? 0 : ((lo == a[0] && hi == a[2]) ? 1 : ((lo == a[1] && hi == a[2]) ? 2 : -1));
            triOk        = b >= 0 && ((found >> b) & 1) == 0;
            if (triOk)
            {
                found |= 1 << b;
                Lc[b] = len[c];
            }
        }
        triOk = triOk && found == 7;
        int nVs = 0, code = -1;
        if (triOk && attach)
        {
            nVs = static_cast<int>(vsOf[k].size());
            for (int q : vsOf[k])
            {
                const int4 v = vsA[q];
                const int  c = localOf[v.y] | (localOf[v.z] << 2) | (localOf[v.w] << 4);
                triOk        = triOk && (code < 0 || code == c);
                code         = c;
            }
            triOk = triOk && nVs <= c_triMaxVs;
        }
        if (!triOk)
        {
            break;
        }
        // canonical mass factors exactly as above: sign(-s1 s2) invM(center) sqrtmu(b) sqrtmu(c)
        const float im[3] = { invM(a[0]), invM(a[1]), invM(a[2]) };
        const float sq0 = 1.0 / std::sqrt(im[0] + im[1]), sq1 = 1.0 / std::sqrt(im[0] + im[2]);
        const float sq2 = 1.0 / std::sqrt(im[1] + im[2]);
        const float mf01 = float(-1) * im[0] * sq0 * sq1; // (0,1)-(0,2) through atom 0: first/first
        const float mf02 = float(1) * im[1] * sq0 * sq2;  // (0,1)-(1,2) through atom 1: second/first
        const float mf12 = float(-1) * im[2] * sq1 * sq2; // (0,2)-(1,2) through atom 2: second/second
        const int   li = code < 0 ? 0 : (code & 3), lj = code < 0 ? 0 : ((code >> 2) & 3), lk = code < 0 ? 0 : ((code >> 4) & 3);
        triAtom.push_back(make_int4(a[0], a[1], a[2], nVs | (li << 4) | (lj << 6) | (lk << 8)));
        triLen.push_back(make_float4(Lc[0], Lc[1], Lc[2], mf01));
        triMf.push_back(make_float4(mf02, mf12, 0.0F, 0.0F));
        for (int m = 0; m < c_triMaxVs; m++)
        {
            const bool used = attach && m < nVs;
            triVsOrig.push_back(used ? vsA[vsOf[k][m]].x : a[0]); // valid padding: unconditional loads
            triVsPar.push_back(used ? vsP[vsOf[k][m]] : make_float4(0.0F, 0.0F, 0.0F, 0.0F));
        }
    }
    if (triOk && !comps.empty())
    {
        t->triPath     = true;
        t->d_triAtom   = upload(triAtom, stream);
        t->d_triLen    = upload(triLen, stream);
        t->d_triMf     = upload(triMf, stream);
        t->d_triVsOrig = upload(triVsOrig, stream);
        t->d_triVsPar  = upload(triVsPar, stream);
    }
    t->nSmall       = static_cast<int>(comps.size());
    t->d_smAtom     = upload(smAtom, stream);
    t->d_smInfo     = upload(smInfo, stream);
    t->d_smLen      = upload(smLen, stream);
    t->d_smMf       = upload(smMf, stream);
    t->d_smSkipOrig = upload(skip, stream);
    t->fuseVsites   = attach;
    if (attach)
    {
        t->d_smVsStart = upload(vsStart, stream);
        t->d_smVsOrig  = upload(vsOrig, stream);
        t->d_smVsPar   = upload(vsPar, stream);
    }
    check(cudaStreamSynchronize(stream), "sync");
}
} // namespace opus_bonded

inline void destroyBondedTopology(CgBondedTopology* t)
{
    if (t)
    {
        for (void* q : { (void*)t->d_atomsOrig, (void*)t->d_atoms, (void*)t->d_params, (void*)t->d_vsAtoms,
                         (void*)t->d_vsParams, (void*)t->d_conAtomOrig, (void*)t->d_conLocal, (void*)t->d_conLength,
                         (void*)t->d_conCount, (void*)t->d_conTriBits, (void*)t->d_conCoupledLane,
                         (void*)t->d_conMassFactor, (void*)t->d_isConstrainedOrig, (void*)t->d_smAtom, (void*)t->d_smInfo,
                         (void*)t->d_smLen, (void*)t->d_smMf, (void*)t->d_smSkipOrig, (void*)t->d_smVsStart,
                         (void*)t->d_smVsOrig, (void*)t->d_smVsPar, (void*)t->d_vsFresh, (void*)t->d_triAtom,
                         (void*)t->d_triLen, (void*)t->d_triMf, (void*)t->d_triVsOrig, (void*)t->d_triVsPar })
        {
            cudaFree(q);
        }
        delete t;
    }
}

inline CgBondedTopology* createBondedTopology(const HostSystem& s, cudaStream_t stream)
{
    std::vector<int4>   bondA, angleA, idihA, vsA;
    std::vector<float2> bondP, angleP, idihP;
    std::vector<float4> vsP;
    std::vector<int2>   con;
    std::vector<float>  conLen;
    for (const CgInteraction& b : s.bonded)
    {
        const std::string name(b.name);
        if (name == "BONDS")
        {
            bondA.push_back(make_int4(b.atoms[0], b.atoms[1], -1, -1));
            bondP.push_back(make_float2(b.p[0], b.p[1])); // harmonic {rA, krA, rB, krB}
        }
        else if (name == "ANGLES")
        {
            angleA.push_back(make_int4(b.atoms[0], b.atoms[1], b.atoms[2], -1));
            angleP.push_back(make_float2(b.p[0] * opus_bonded::c_deg2rad, b.p[1]));
        }
        else if (name == "IDIHS")
        {
            idihA.push_back(make_int4(b.atoms[0], b.atoms[1], b.atoms[2], b.atoms[3]));
            idihP.push_back(make_float2(b.p[0] * opus_bonded::c_deg2rad, b.p[1]));
        }
        else if (name == "CONSTR")
        {
            con.push_back(make_int2(b.atoms[0], b.atoms[1]));
            conLen.push_back(b.p[0]); // dA
        }
        else if (name == "VSITE3OUT")
        {
            vsA.push_back(make_int4(b.atoms[0], b.atoms[1], b.atoms[2], b.atoms[3]));
            vsP.push_back(make_float4(b.p[0], b.p[1], b.p[2], 0.0F));
        }
        else
        {
            throw std::runtime_error("opus_bonded: unsupported interaction " + name);
        }
    }
    // Vsites must be massless and built only from real atoms (no nesting: spread order is irrelevant).
    std::vector<unsigned char> isVs(s.size(), 0);
    for (const int4& a : vsA)
    {
        isVs[a.x] = 1;
    }
    for (const int4& a : vsA)
    {
        if (s.v[a.x].invMass != 0.0F || isVs[a.y] || isVs[a.z] || isVs[a.w])
        {
            throw std::runtime_error("opus_bonded: unsupported virtual-site construction");
        }
    }
    auto* t = new CgBondedTopology;
    try
    {
        t->nBonds  = static_cast<int>(bondA.size());
        t->nAngles = static_cast<int>(angleA.size());
        t->nIdihs  = static_cast<int>(idihA.size());
        std::vector<int4>   atoms(bondA);
        std::vector<float2> params(bondP);
        atoms.insert(atoms.end(), angleA.begin(), angleA.end());
        atoms.insert(atoms.end(), idihA.begin(), idihA.end());
        params.insert(params.end(), angleP.begin(), angleP.end());
        params.insert(params.end(), idihP.begin(), idihP.end());
        t->d_atomsOrig = opus_bonded::upload(atoms, stream);
        t->d_atoms     = opus_bonded::upload(atoms, stream);
        t->d_params    = opus_bonded::upload(params, stream);
        t->nVsites     = static_cast<int>(vsA.size());
        t->d_vsAtoms   = opus_bonded::upload(vsA, stream);
        t->d_vsParams  = opus_bonded::upload(vsP, stream);
        opus_bonded::buildLincs(s, con, conLen, t, stream);
        opus_bonded::buildSmall(s, con, conLen, vsA, vsP, t, stream);
        if (t->nVsites > 0)
        {
            opus_bonded::check(cudaMalloc(&t->d_vsFresh, sizeof(int)), "malloc");
            opus_bonded::check(cudaMemsetAsync(t->d_vsFresh, 0, sizeof(int), stream), "memset");
        }
        opus_bonded::check(cudaStreamSynchronize(stream), "sync"); // host vectors go out of scope
    }
    catch (...)
    {
        destroyBondedTopology(t);
        throw;
    }
    return t;
}

inline void remapBondedToSlots(CgBondedTopology* t, const int* d_slotOfOrig, cudaStream_t stream)
{
    const int n = t->total();
    if (n > 0)
    {
        opus_bonded::remapKernel<<<(n + 255) / 256, 256, 0, stream>>>(t->d_atomsOrig, t->d_atoms, d_slotOfOrig, n);
    }
}

//! VS3OUT positions (and vsite velocities) from the current real-atom positions. No-op without vsites.
//! True when the register-path update owns the VS3OUT spread/construct (A: every vsite on one CHOL triangle).
inline bool fusedVsitesAvailable(const CgBondedTopology* t)
{
    return t->fuseVsites && t->nSmall > 0 && opus_bonded::g_lincsPath != 1 && opus_bonded::g_fuseVsites != 0;
}
//! launchBonded leaves the VS3OUT spread to launchConstrainedUpdateA on this step, so vsite forces are not yet
//! spread between the two launches. Never on doPreUpdateOutput steps (forces stay spread for output/snapshots).
inline bool fusedSpreadThisStep(const StepFlags& f, const CgBondedTopology* t)
{
    return fusedVsitesAvailable(t) && !f.doPreUpdateOutput;
}
//! launchConstrainedUpdateA(flags f) constructs the vsites for the NEXT step (positions; analytic velocities when
//! that step % 1000 == 0). Never when coordinates/velocities are modified after the update (doPC, bStopCM). The
//! next step's launchConstructVsitesA is then a device no-op and may be skipped by the caller.
inline bool updateConstructsVsites(const StepFlags& f, const CgBondedTopology* t)
{
    return fusedVsitesAvailable(t) && !f.doPC && !f.bStopCM;
}

//! constr_vsite3OUT for every vsite (same-image rule); analytic velocities iff !step.epochStartStep or
//! (*epochStartStep + epochOffset) % 1000 == 0 (md.cpp), else v kept. Device no-op right after an update that
//! constructed the vsites (updateConstructsVsites of the previous step).
inline void launchConstructVsitesA(const CgStep& step, const CgBondedTopology* t, cudaStream_t stream)
{
    if (t->nVsites > 0)
    {
        opus_bonded::constructVs3OutKernel<<<(t->nVsites + 127) / 128, 128, 0, stream>>>(
                step.slots.x, step.slots.v, step.slots.slotOfOrig, t->d_vsAtoms, t->d_vsParams, t->nVsites,
                step.box, step.epochStartStep, step.epochOffset, t->d_vsFresh);
    }
}

//! Bonded forces, then VS3OUT force spread. Must follow launchNonbonded in stream order.
inline void launchBonded(const CgStep& step, const StepFlags& flags, const CgBondedTopology* t, cudaStream_t stream)
{
    const int n = t->total();
    if (n > 0)
    {
        const int grid = (n + opus_bonded::c_blockSize - 1) / opus_bonded::c_blockSize;
        auto      go   = [&](auto kernel) {
            kernel<<<grid, opus_bonded::c_blockSize, 0, stream>>>(step.slots.x, step.slots.f, t->d_atoms, t->d_params,
                                                                  t->nBonds, t->nAngles, t->nIdihs, step.box,
                                                                  step.forceVir6, step.potTerms6);
        };
        if (flags.bCalcVir && flags.bCalcEner) { go(opus_bonded::bondedKernel<true, true>); }
        else if (flags.bCalcVir) { go(opus_bonded::bondedKernel<true, false>); }
        else if (flags.bCalcEner) { go(opus_bonded::bondedKernel<false, true>); }
        else { go(opus_bonded::bondedKernel<false, false>); }
    }
    if (t->nVsites > 0 && !fusedSpreadThisStep(flags, t))
    {
        const int grid = (t->nVsites + opus_bonded::c_blockSize - 1) / opus_bonded::c_blockSize;
        if (flags.bCalcVir)
        {
            opus_bonded::spreadVs3OutKernel<true><<<grid, opus_bonded::c_blockSize, 0, stream>>>(
                    step.slots.x, step.slots.f, step.slots.slotOfOrig, t->d_vsAtoms, t->d_vsParams, t->nVsites,
                    step.box, step.forceVir6);
        }
        else
        {
            opus_bonded::spreadVs3OutKernel<false><<<grid, opus_bonded::c_blockSize, 0, stream>>>(
                    step.slots.x, step.slots.f, step.slots.slotOfOrig, t->d_vsAtoms, t->d_vsParams, t->nVsites,
                    step.box, step.forceVir6);
        }
    }
}

//! Leapfrog (lambda[tcGroup] on doTC) for every atom + LINCS for constrained atoms; zeroes f.
//! shakeVir6 is zeroed and filled on bCalcVir, constrRmsd written on bCalcEner, failure bit 0 on warning.
inline void launchConstrainedUpdateA(const CgStep& step, const StepFlags& flags, const CgBondedTopology* t,
                                     cudaStream_t stream)
{
    opus_bonded::UpdateArgs u{};
    u.x = step.slots.x;
    u.v = step.slots.v;
    u.f = step.slots.f;
    u.origOfSlot = step.slots.origOfSlot;
    u.slotOfOrig = step.slots.slotOfOrig;
    u.lambda = step.lambda;
    u.tcGroup = step.tcGroup;
    u.shakeVir6 = step.shakeVir6;
    u.constrRmsd = step.constrRmsd;
    u.failure = step.failure;
    u.box = step.box;
    u.nAtoms = step.nAtoms;
    u.dt = step.dt;
    u.isConstrainedOrig = t->d_isConstrainedOrig;
    u.conAtomOrig = t->d_conAtomOrig;
    u.conLocal = t->d_conLocal;
    u.conLength = t->d_conLength;
    u.conCount = t->d_conCount;
    u.conTriBits = t->d_conTriBits;
    u.conCoupledLane = t->d_conCoupledLane;
    u.conMassFactor = t->d_conMassFactor;
    u.nConWarps = t->nConWarps;
    u.nConstraints = t->nConstraints;
    u.order = t->lincsOrder;
    u.iter = t->lincsIter;
    u.hasTriangles = t->hasTriangles ? 1 : 0;
    u.wfac = t->lincsWfac;
    u.vsFresh = t->d_vsFresh;
    u.forceVir6 = step.forceVir6;
    u.epochStartStep = step.epochStartStep;
    u.epochOffset = step.epochOffset;
    if (t->nSmall > 0 && opus_bonded::g_lincsPath != 1)
    {
        u.smAtom      = t->d_smAtom;
        u.smInfo      = t->d_smInfo;
        u.smLen       = t->d_smLen;
        u.smMf        = t->d_smMf;
        u.smSkipOrig  = t->d_smSkipOrig;
        u.smVsStart   = t->d_smVsStart;
        u.smVsOrig    = t->d_smVsOrig;
        u.smVsPar     = t->d_smVsPar;
        u.nSmall      = t->nSmall;
        u.doSpread    = fusedSpreadThisStep(flags, t) ? 1 : 0;
        u.doConstruct = updateConstructsVsites(flags, t) ? 1 : 0;
        constexpr int sb = opus_bonded::c_smallBlock;
        u.nLeapBlocks    = (step.nAtoms + sb - 1) / sb;
        const int key    = int(flags.doTC) | (int(flags.bCalcVir) << 1) | (int(flags.bCalcEner) << 2);
        if (t->triPath && (opus_bonded::g_lincsPath == 0 || opus_bonded::g_lincsPath == 3))
        {
            u.triAtom      = t->d_triAtom;
            u.triLen       = t->d_triLen;
            u.triMf        = t->d_triMf;
            u.triVsOrig    = t->d_triVsOrig;
            u.triVsPar     = t->d_triVsPar;
            const int grid = u.nLeapBlocks + 1; // block 0: triangles (no shakeVir6 memset needed)
            switch (key)
            {
#define OPUS_UPDT(k, A, V, E) \
    case k: opus_bonded::constrainedUpdateTriKernel<A, V, E><<<grid, sb, 0, stream>>>(u); break
                OPUS_UPDT(0, false, false, false);
                OPUS_UPDT(1, true, false, false);
                OPUS_UPDT(2, false, true, false);
                OPUS_UPDT(3, true, true, false);
                OPUS_UPDT(4, false, false, true);
                OPUS_UPDT(5, true, false, true);
                OPUS_UPDT(6, false, true, true);
                OPUS_UPDT(7, true, true, true);
#undef OPUS_UPDT
            }
            return;
        }
        if (flags.bCalcVir)
        {
            opus_bonded::check(cudaMemsetAsync(step.shakeVir6, 0, 6 * sizeof(double), stream), "memset");
        }
        const int grid = u.nLeapBlocks + 1;
        switch (key)
        {
#define OPUS_UPDS(k, A, V, E) \
    case k: opus_bonded::constrainedUpdateSmallKernel<A, V, E><<<grid, sb, 0, stream>>>(u); break
            OPUS_UPDS(0, false, false, false);
            OPUS_UPDS(1, true, false, false);
            OPUS_UPDS(2, false, true, false);
            OPUS_UPDS(3, true, true, false);
            OPUS_UPDS(4, false, false, true);
            OPUS_UPDS(5, true, false, true);
            OPUS_UPDS(6, false, true, true);
            OPUS_UPDS(7, true, true, true);
#undef OPUS_UPDS
        }
        return;
    }
    const int    block = 32 * std::max(4, t->nConWarps);
    u.nLeapBlocks      = (step.nAtoms + block - 1) / block;
    const int    grid  = u.nLeapBlocks + (t->nConWarps > 0 ? 1 : 0);
    const size_t shmem = size_t(t->nConWarps) * c_lincsWarpFloats * sizeof(float);
    if (flags.bCalcVir && t->nConWarps > 0)
    {
        opus_bonded::check(cudaMemsetAsync(step.shakeVir6, 0, 6 * sizeof(double), stream), "memset");
    }
    const int key = int(flags.doTC) | (int(flags.bCalcVir) << 1) | (int(flags.bCalcEner) << 2);
    switch (key)
    {
#define OPUS_UPD(k, A, V, E) \
    case k: opus_bonded::constrainedUpdateKernel<A, V, E><<<grid, block, shmem, stream>>>(u); break
        OPUS_UPD(0, false, false, false);
        OPUS_UPD(1, true, false, false);
        OPUS_UPD(2, false, true, false);
        OPUS_UPD(3, true, true, false);
        OPUS_UPD(4, false, false, true);
        OPUS_UPD(5, true, false, true);
        OPUS_UPD(6, false, true, true);
        OPUS_UPD(7, true, true, true);
#undef OPUS_UPD
    }
}

} // namespace gmx5x

#endif // GMX5X_OPUS_BONDED_CUH
