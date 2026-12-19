// [NEON] V72D additive bitwise System A triangle optimization header (S3-1, 2026-12-18).
//
// Builds strictly on top of frozen src/opus_bonded_v72.cuh (sha256 9e731969..., included earlier as
// "opus_bonded.cuh" or "opus_bonded_v72.cuh"). Leaves opus_bonded_v72.cuh untouched and keeps
// every floating-point expression identical to v72::triLanes / v72::constrainedUpdateTriV72Kernel:
//
//   1. P1c (EARLY = true, Opus S3-1-OPUS-06 SASS finding): hoist triHead, triVsSlot, triLen,
//      triMf, triVsPar, box, lambda, and all atom/vsite x/v/f loads ahead of the IEEE 1.0F / L
//      reciprocals (whose slow-path CALL.REL.NOINC splits basic blocks and stalls vsite loads),
//      deferring the scalar vsFresh store and vsiteVelocityStep check out of the prologue.
//      Also accepts precomputed IEEE `invDt = 1.0F / u.dt` (bitwise identical to host/device FP32
//      RN division; avoids a 4th CALL.REL.NOINC mid-kernel).
//   2. P1b (DEFER = true, Opus S3-1-OPUS-06 design): on VIR || ENER steps, write only
//      `triRed[k * 13 + c] = red[c]` and skip the 3 __threadfence(), 3 __syncthreads(),
//      atomicAdd(retire, 1U), v0Tree<VIR, ENER>, and `*retire = 0U`. The immediately following
//      fusedReduceAndCoupleFastFloat4Kernel (src/neon_coupling_kernels_v72d.cuh) replays v0Tree's
//      exact 32-lane xor butterfly across warps w = 0..ceil(nSmall/32)-1 inside warp 0 of the
//      retiring CTA (same-stream kernel boundary guarantees L2 visibility of triRed).
//
// Safety precondition for deferReduce = true:
//   The caller MUST launch fusedReduceAndCoupleFastFloat4Kernel (with DoPressure || DoCRescale ||
//   RecordRawEnergy == true) immediately after on the same CUDA stream, with zero intervening
//   readers/writers of forceVir6, shakeVir6, or constrRmsd, and verify `outDeferred.triRed` is
//   consumed before returning from the step.
#ifndef GMX5X_NEON_BONDED_V72D_CUH
#define GMX5X_NEON_BONDED_V72D_CUH

#ifndef GMX5X_OPUS_BONDED_CUH
#    error "Include opus_bonded.cuh (V72, 9e731969...) before neon_bonded_v72d.cuh"
#endif

namespace gmx5x
{
namespace opus_bonded
{
namespace v72d
{
using v72::c_block;
using v72::c_ent;
using v72::c_red;
using v72::c_trianglesPerBlock;
using v72::KeAcc;
using v72::shfl3;
using v72::TriTables;
using v72::v0Tree;

static_assert(c_block == 128, "v72d assumes V0's 128-thread reduction tree (4 warps)");
static_assert(c_red == 13, "v72d assumes 13 per-triangle reduction components");
static_assert(c_ent == 8, "v72d assumes 3 atoms + 5 vsites per triangle");

//! POD handoff matching gmx5x::DeferredTriReduce (src/neon_coupling_kernels_v72d.cuh).
struct TriReduceArgs
{
    const float* triRed       = nullptr; //!< [nSmall * 13], nullptr = disabled
    int          nSmall       = 0;       //!< 1..128
    int          nConstraints = 0;
    float        dt           = 0.0f;
    int          vir          = 0; //!< 0 or 1
    int          ener         = 0; //!< 0 or 1
    int          doSpread     = 0; //!< 0 or 1
    double*      shakeVir6    = nullptr;
    float*       constrRmsd   = nullptr;
};

struct V72dArgs
{
    v72::V72Args base{};
    float        invDt = 0.0f; //!< Exact host 1.0F / u.dt (IEEE 754 RN)
};

//! P1c: triLanes with all prologue global loads issued ahead of IEEE 1.0F / L and vsiteVelocityStep.
//! Every floating-point operation and accumulation order is identical to v72::triLanes.
template<bool APPLY, bool VIR, bool ENER, bool KE>
__device__ __forceinline__ void triLanesEarly(const UpdateArgs& u,
                                              const TriTables&  tab,
                                              int               k,
                                              bool              valid,
                                              int               e,
                                              int               gbase,
                                              float             invdt,
                                              float (&red)[13],
                                              bool&             warn,
                                              KeAcc&            ke)
{
    // Stage 1: issue all independent metadata / slot-index / box loads first (before any FP divide).
    const bool   isVs  = e >= 3;
    const int    m     = isVs ? e - 3 : 0;
    const int4   at    = __ldg(&tab.triHead[k]);
    const int    vsl   = __ldg(&tab.triVsSlot[k * c_triMaxVs + m]);
    const float4 ln    = __ldg(&u.triLen[k]);
    const float4 mfv   = __ldg(&u.triMf[k]);
    const float4 p     = __ldg(&u.triVsPar[k * c_triMaxVs + m]);
    const double bx    = __ldg(&u.box[0]);
    const double by    = __ldg(&u.box[1]);
    const double bz    = __ldg(&u.box[2]);
    unsigned char vtc  = 0;
    unsigned char atc[3] = { 0, 0, 0 };
    if constexpr (APPLY)
    {
        vtc    = __ldg(&tab.triTc[k * c_ent + 3 + m]);
        atc[0] = __ldg(&tab.triTc[k * c_ent + 0]);
        atc[1] = __ldg(&tab.triTc[k * c_ent + 1]);
        atc[2] = __ldg(&tab.triTc[k * c_ent + 2]);
    }
    const int nvs   = at.w & 15;
    const int li    = (at.w >> 4) & 3;
    const int lj    = (at.w >> 6) & 3;
    const int lk    = (at.w >> 8) & 3;
    const int sl[3] = { at.x, at.y, at.z };

    // Stage 2: issue all dependent atom, vsite, and lambda loads before computing 1.0F / L.
    const float4 vff = u.f[vsl];
    float4       vx  = u.x[vsl];
    float4       vv  = u.v[vsl];
    float3       xo[3], vn[3], fa[3];
    float        im[3], xw[3], fw[3], lam[3];
#pragma unroll
    for (int a = 0; a < 3; a++)
    {
        const float4 xx = u.x[sl[a]];
        const float4 vq = u.v[sl[a]];
        const float4 ff = u.f[sl[a]];
        xo[a]           = xyz(xx);
        xw[a]           = xx.w;
        vn[a]           = xyz(vq);
        im[a]           = vq.w;
        fa[a]           = xyz(ff);
        fw[a]           = ff.w;
        lam[a]          = APPLY ? __ldg(&u.lambda[atc[a]]) : 1.0F;
    }
    const float  vlam = APPLY ? __ldg(&u.lambda[vtc]) : 1.0F;
    const bool   on   = m < nvs;
    float3       vf   = make_float3(selp(vff.x, 0.0F, on), selp(vff.y, 0.0F, on), selp(vff.z, 0.0F, on));
    const float  vfw  = vff.w;

    // Stage 3: IEEE 1.0F / L (overlapped with in-flight Stage 2 global loads).
    const float3 L  = make_float3(float(bx), float(by), float(bz));
    const float3 iL = make_float3(1.0F / L.x, 1.0F / L.y, 1.0F / L.z);

    // Fused spread on the old frame (identical to v72::triLanes).
    const bool spread = u.doSpread && nvs > 0;
    {
        const float3 xi  = sel3(xo[0], xo[1], xo[2], li);
        const float3 xij = pbcDx3(sel3(xo[0], xo[1], xo[2], lj), xi, L, iL);
        const float3 xik = pbcDx3(sel3(xo[0], xo[1], xo[2], lk), xi, L, iL);
        float3       fi, fj, fk;
        vs3OutSpread(vf, xij, xik, p, fi, fj, fk);
        [[maybe_unused]] float3 xiv = make_float3(0.0F, 0.0F, 0.0F);
        if constexpr (VIR)
        {
            xiv = pbcDx3(xyz(vx), xi, L, iL);
        }
        float3 Fi = make_float3(0.0F, 0.0F, 0.0F), Fj = Fi, Fk = Fi;
#pragma unroll
        for (int mm = 0; mm < c_triMaxVs; mm++)
        {
            const int    src = gbase + 3 + mm;
            const float3 gi  = shfl3(fi, src);
            const float3 gj  = shfl3(fj, src);
            const float3 gk  = shfl3(fk, src);
            Fi               = make_float3(Fi.x + gi.x, Fi.y + gi.y, Fi.z + gi.z);
            Fj               = make_float3(Fj.x + gj.x, Fj.y + gj.y, Fj.z + gj.z);
            Fk               = make_float3(Fk.x + gk.x, Fk.y + gk.y, Fk.z + gk.z);
            if constexpr (VIR)
            {
                const float3 gxv = shfl3(xiv, src);
                const float3 gfv = shfl3(vf, src);
                if (spread)
                {
                    addVir(red + 6, xij, gj);
                    addVir(red + 6, xik, gk);
                    addVir(red + 6, gxv, make_float3(-gfv.x, -gfv.y, -gfv.z));
                }
            }
        }
        if (spread)
        {
            vf = make_float3(0.0F, 0.0F, 0.0F);
#pragma unroll
            for (int a = 0; a < 3; a++)
            {
                fa[a] = make_float3(fa[a].x + selp(Fi.x, selp(Fj.x, selp(Fk.x, 0.0F, a == lk), a == lj), a == li),
                                    fa[a].y + selp(Fi.y, selp(Fj.y, selp(Fk.y, 0.0F, a == lk), a == lj), a == li),
                                    fa[a].z + selp(Fi.z, selp(Fj.z, selp(Fk.z, 0.0F, a == lk), a == lj), a == li));
            }
        }
    }

    // Stock leap-frog: vsite and triangle atoms (identical to v72::triLanes).
    {
        const float4 q = vv;
        vv = make_float4(vlam * q.x + vf.x * q.w * u.dt, vlam * q.y + vf.y * q.w * u.dt,
                         vlam * q.z + vf.z * q.w * u.dt, q.w);
        vx = make_float4(vx.x + vv.x * u.dt, vx.y + vv.y * u.dt, vx.z + vv.z * u.dt, vx.w);
    }
    float3 xn[3];
#pragma unroll
    for (int a = 0; a < 3; a++)
    {
        vn[a] = make_float3(lam[a] * vn[a].x + fa[a].x * im[a] * u.dt,
                            lam[a] * vn[a].y + fa[a].y * im[a] * u.dt,
                            lam[a] * vn[a].z + fa[a].z * im[a] * u.dt);
        xn[a] = make_float3(xo[a].x + vn[a].x * u.dt, xo[a].y + vn[a].y * u.dt, xo[a].z + vn[a].z * u.dt);
    }

    // LINCS on the canonical constraints (lincsTri verbatim).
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
    const Sym3 A = { 0.0F, 0.0F, 0.0F, ln.w * dot3(rc[0], rc[1]), mfv.x * dot3(rc[0], rc[2]),
                     mfv.y * dot3(rc[1], rc[2]) };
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

    // Velocity correction, constraint virial, RMSD terms (lincsTri verbatim).
#pragma unroll
    for (int b = 0; b < 3; b++)
    {
        const int    i  = b == 2 ? 1 : 0;
        const int    j  = b == 0 ? 1 : 2;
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
    if (!valid)
    {
        return;
    }
    if (!isVs)
    {
        const int    slA = e == 0 ? sl[0] : (e == 1 ? sl[1] : sl[2]);
        const float3 xnA = sel3(xn[0], xn[1], xn[2], e);
        const float3 vnA = sel3(vn[0], vn[1], vn[2], e);
        const float  imA = sel3(im[0], im[1], im[2], e);
        u.x[slA]         = make_float4(xnA.x, xnA.y, xnA.z, sel3(xw[0], xw[1], xw[2], e));
        u.v[slA]         = make_float4(vnA.x, vnA.y, vnA.z, imA);
        u.f[slA]         = make_float4(0.0F, 0.0F, 0.0F, sel3(fw[0], fw[1], fw[2], e));
        if constexpr (KE)
        {
            ke.add(__ldg(&tab.triTc[k * c_ent + e]), vnA, imA);
        }
    }
    else if (m < nvs)
    {
        const float3 xi = sel3(xn[0], xn[1], xn[2], li);
        const float3 xij = pbcDx3(sel3(xn[0], xn[1], xn[2], lj), xi, L, iL);
        const float3 xik = pbcDx3(sel3(xn[0], xn[1], xn[2], lk), xi, L, iL);
        const float3 vi = sel3(vn[0], vn[1], vn[2], li);
        const float3 vj = sel3(vn[0], vn[1], vn[2], lj);
        const float3 vk = sel3(vn[0], vn[1], vn[2], lk);
        float4       xs = vx;
        float4       vs = vv;
        if (u.doConstruct)
        {
            const float3 xc = vsSameImage(vs3OutPos(xi, xij, xik, p), xyz(xs), L, iL);
            xs              = make_float4(xc.x, xc.y, xc.z, xs.w);
            if (vsiteVelocityStep(u.epochStartStep, u.epochOffset + 1))
            {
                const float3 vc = vs3OutVel(vi, vj, vk, xij, xik, p);
                vs              = make_float4(vc.x, vc.y, vc.z, vs.w);
            }
        }
        u.x[vsl] = xs;
        u.v[vsl] = vs;
        u.f[vsl] = make_float4(0.0F, 0.0F, 0.0F, vfw);
    }
}

template<bool APPLY, bool VIR, bool ENER, bool DEFER, bool EARLY>
__global__ void __launch_bounds__(c_block) constrainedUpdateTriV72dKernel(V72dArgs args)
{
    const v72::V72Args& a = args.base;
    const UpdateArgs&   u = a.u;
    if (int(blockIdx.x) >= a.nTriBlocks)
    {
        leapfrogSlot<APPLY>(u, u.smSkipOrig, int(blockIdx.x) - a.nTriBlocks);
        return;
    }
    const int w = threadIdx.x >> 5;
    if (w * 4 < a.triPerBlock)
    {
        const int  lane  = threadIdx.x & 31;
        const int  g     = lane >> 3;
        const int  e     = lane & 7;
        const int  local = w * 4 + g;
        const int  k     = int(blockIdx.x) * a.triPerBlock + local;
        const bool valid = local < a.triPerBlock && k < u.nSmall;
        float      red[13] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        bool       warn    = false;
        KeAcc      ke;
        if constexpr (EARLY)
        {
            triLanesEarly<APPLY, VIR, ENER, false>(u, a.tab, valid ? k : 0, valid, e, lane & ~7, args.invDt, red,
                                                   warn, ke);
        }
        else
        {
            const bool refreshV = u.doConstruct && vsiteVelocityStep(u.epochStartStep, u.epochOffset + 1);
            v72::triLanes<APPLY, VIR, ENER, false>(u, a.tab, valid ? k : 0, valid, e, lane & ~7, refreshV, red, warn,
                                                   ke);
        }
        if (valid && e == 0)
        {
            if constexpr (VIR || ENER)
            {
#pragma unroll
                for (int c = 0; c < c_red; c++)
                {
                    a.triRed[k * c_red + c] = red[c];
                }
                if constexpr (!DEFER)
                {
                    __threadfence();
                }
            }
            if (warn)
            {
                atomicOr(u.failure, 1);
            }
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && u.vsFresh != nullptr)
    {
        *u.vsFresh = u.doConstruct;
    }
    if constexpr ((VIR || ENER) && !DEFER)
    {
        __shared__ bool s_last;
        __syncthreads();
        if (threadIdx.x == 0)
        {
            __threadfence();
            s_last = atomicAdd(a.retire, 1U) == static_cast<unsigned int>(a.nTriBlocks) - 1U;
        }
        __syncthreads();
        if (!s_last)
        {
            return;
        }
        __threadfence();
        v0Tree<VIR, ENER>(u, a.triRed);
        if (threadIdx.x == 0)
        {
            *a.retire = 0U;
        }
    }
}

inline bool active(const CgBondedTopology* t)
{
    return t != nullptr && t->v72 && t->nSmall > 0 && t->nSmall <= c_block && t->triPath
           && (g_lincsPath == 0 || g_lincsPath == 3) && t->d_triHead != nullptr && t->d_triVsSlot != nullptr
           && t->d_triTc != nullptr && t->d_triRed != nullptr && t->d_triRetire != nullptr;
}

template<bool DEFER, bool EARLY>
inline void launchKey(const V72dArgs& args, int key, int grid, cudaStream_t stream)
{
    switch (key)
    {
#define NEON_UPDV72D(k, A, V, E) \
    case k: constrainedUpdateTriV72dKernel<A, V, E, (DEFER && ((V) || (E))), EARLY><<<grid, c_block, 0, stream>>>(args); break
        NEON_UPDV72D(0, false, false, false);
        NEON_UPDV72D(1, true, false, false);
        NEON_UPDV72D(2, false, true, false);
        NEON_UPDV72D(3, true, true, false);
        NEON_UPDV72D(4, false, false, true);
        NEON_UPDV72D(5, true, false, true);
        NEON_UPDV72D(6, false, true, true);
        NEON_UPDV72D(7, true, true, true);
#undef NEON_UPDV72D
    }
}

//! Launches the V72D triangle+leapfrog kernel when `active(t)` holds; otherwise returns false
//! without launching so the caller falls through to `launchConstrainedUpdateA(...)`.
//! When `deferReduce` is true and `(flags.bCalcVir || flags.bCalcEner)`, fills `*outDeferred`
//! (caller must pass a non-null `outDeferred` and consume it in the immediately following
//! `fusedReduceAndCoupleFastFloat4Kernel` on `stream`).
inline bool tryLaunch(const CgStep&           step,
                      const StepFlags&        flags,
                      const CgBondedTopology* t,
                      bool                    early,
                      bool                    deferReduce,
                      cudaStream_t            stream,
                      TriReduceArgs*          outDeferred = nullptr)
{
    if (outDeferred != nullptr)
    {
        *outDeferred = TriReduceArgs{};
    }
    if (!active(t))
    {
        return false;
    }
    UpdateArgs u{};
    u.x              = step.slots.x;
    u.v              = step.slots.v;
    u.f              = step.slots.f;
    u.origOfSlot     = step.slots.origOfSlot;
    u.slotOfOrig     = step.slots.slotOfOrig;
    u.lambda         = step.lambda;
    u.tcGroup        = step.tcGroup;
    u.shakeVir6      = step.shakeVir6;
    u.constrRmsd     = step.constrRmsd;
    u.failure        = step.failure;
    u.box            = step.box;
    u.nAtoms         = step.nAtoms;
    u.dt             = step.dt;
    u.nConstraints   = t->nConstraints;
    u.order          = t->lincsOrder;
    u.iter           = t->lincsIter;
    u.hasTriangles   = t->hasTriangles ? 1 : 0;
    u.wfac           = t->lincsWfac;
    u.vsFresh        = t->d_vsFresh;
    u.forceVir6      = step.forceVir6;
    u.epochStartStep = step.epochStartStep;
    u.epochOffset    = step.epochOffset;
    u.smSkipOrig     = t->d_smSkipOrig;
    u.nSmall         = t->nSmall;
    u.doSpread       = fusedSpreadThisStep(flags, t) ? 1 : 0;
    u.doConstruct    = updateConstructsVsites(flags, t) ? 1 : 0;
    u.nLeapBlocks    = (step.nAtoms + c_block - 1) / c_block;
    u.triLen         = t->d_triLen;
    u.triMf          = t->d_triMf;
    u.triVsPar       = t->d_triVsPar;

    V72dArgs args{};
    args.base.u             = u;
    args.base.tab.triHead   = t->d_triHead;
    args.base.tab.triVsSlot = t->d_triVsSlot;
    args.base.tab.triTc     = t->d_triTc;
    args.base.triPerBlock   = c_trianglesPerBlock;
    args.base.nTriBlocks    = (u.nSmall + c_trianglesPerBlock - 1) / c_trianglesPerBlock;
    args.base.triRed        = t->d_triRed;
    args.base.retire        = t->d_triRetire;
    args.invDt              = 1.0F / u.dt;

    const int  key   = int(flags.doTC) | (int(flags.bCalcVir) << 1) | (int(flags.bCalcEner) << 2);
    const int  grid  = args.base.nTriBlocks + u.nLeapBlocks;
    const bool defer = deferReduce && (flags.bCalcVir || flags.bCalcEner) && (outDeferred != nullptr);
    if (defer)
    {
        if (early) launchKey<true, true>(args, key, grid, stream);
        else launchKey<true, false>(args, key, grid, stream);
        outDeferred->triRed       = t->d_triRed;
        outDeferred->nSmall       = t->nSmall;
        outDeferred->nConstraints = t->nConstraints;
        outDeferred->dt           = step.dt;
        outDeferred->vir          = flags.bCalcVir ? 1 : 0;
        outDeferred->ener         = flags.bCalcEner ? 1 : 0;
        outDeferred->doSpread     = u.doSpread;
        outDeferred->shakeVir6    = step.shakeVir6;
        outDeferred->constrRmsd   = step.constrRmsd;
    }
    else
    {
        if (early) launchKey<false, true>(args, key, grid, stream);
        else launchKey<false, false>(args, key, grid, stream);
    }
    return true;
}

} // namespace v72d
} // namespace opus_bonded
} // namespace gmx5x

#endif // GMX5X_NEON_BONDED_V72D_CUH
