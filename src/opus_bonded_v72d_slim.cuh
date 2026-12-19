// [OPUS] V72D-slim: additive bitwise System A triangle-update header (S3-3-OPUS-01, 2026-12-18).
//
// Builds on frozen src/opus_bonded_v72.cuh (sha256 9e731969..., included first as "opus_bonded.cuh") and pairs with
// frozen src/neon_coupling_kernels_v72b2.cuh (7f872102...) unchanged: no coupling-kernel parameter, no deferred
// reduction, no triangle hand-off. Every frozen header stays untouched.
//
// Kept from V72D (src/neon_bonded_v72d.cuh 70813224..., EARLY = true, "tri-early"):
//   P1c (S3-1-OPUS-06): triHead, triVsSlot, triLen, triMf, triVsPar, box, lambda and all atom/vsite x/v/f loads
//   are issued before the IEEE 1.0F / L reciprocals, whose slow-path CALL.REL.NOINC splits basic blocks; and
//   invDt = 1.0F / dt is computed on the host (makeInvDt), so the kernel has no 1.0F / dt division.
// Dropped from V72D: DEFER (P1b), TriReduceArgs, the deferred hand-off and its coupling-kernel hook.
// Added (S3-1-OPUS-07 audit):
//   1. HOIST_REFRESH_V, selected at run time by tryLaunch(..., hoistRefreshV = false). false is V72D tri-early
//      exactly. true evaluates refreshV = doConstruct && vsiteVelocityStep(...) in stage 1, as frozen V72 does,
//      so the int64 *epochStartStep load is issued with the prologue loads instead of after the LINCS chain.
//      Integer only, so bitwise-neutral. Like frozen V72 and V72D, it assumes nothing writes *epochStartStep
//      while the update kernel runs.
//   2. checkInvDtBitwise(): one-time setup check, outside any CUDA graph capture, that the host invDt equals the
//      device IEEE round-to-nearest __fdiv_rn(1.0F, dt) bit for bit, with dt > 0 and dt, invDt finite.
//   3. SlimCounters and modeName(), so receipts tell tri-early and tri-early-hoist apart.
// Every floating-point operation and accumulation order is identical to v72::triLanes and
// v72::constrainedUpdateTriV72Kernel; only the issue order of loads changes.
//
// Owner lock in BOARD.md: src/opus_* ([OPUS]).
#ifndef GMX5X_OPUS_BONDED_V72D_SLIM_CUH
#define GMX5X_OPUS_BONDED_V72D_SLIM_CUH

#ifndef GMX5X_OPUS_BONDED_CUH
#    error "Include opus_bonded.cuh (V72, 9e731969...) before opus_bonded_v72d_slim.cuh"
#endif

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

namespace gmx5x
{
namespace opus_bonded
{
namespace v72d_slim
{
using v72::c_block;
using v72::c_ent;
using v72::c_red;
using v72::c_trianglesPerBlock;
using v72::KeAcc;
using v72::shfl3;
using v72::TriTables;
using v72::v0Tree;

static_assert(c_block == 128, "v72d_slim assumes V0's 128-thread reduction tree (4 warps)");
static_assert(c_red == 13, "v72d_slim assumes 13 per-triangle reduction components");
static_assert(c_ent == 8, "v72d_slim assumes 3 atoms + 5 vsites per triangle");

//! Default of tryLaunch's runtime hoistRefreshV switch: tri-early (V72D) unless the paired g4 arm promotes the hoist.
inline constexpr bool c_hoistRefreshVDefault = false;

//! Kernel parameter block. Same layout as v72d::V72dArgs.
struct V72dSlimArgs
{
    v72::V72Args base{};
    float        invDt = 0.0F; //!< makeInvDt(u.dt): host IEEE 754 round-to-nearest 1.0F / dt
};

//! The host reciprocal every launch passes. checkInvDtBitwise() is called with the same function, so the setup
//! check tests exactly the bits the kernel receives.
inline float makeInvDt(float dt)
{
    return 1.0F / dt;
}

//! Raw bits of a float (memcpy, so no aliasing UB; +0/-0 and NaN payloads stay distinct).
inline std::uint32_t floatBits(float value)
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

namespace detail
{
inline bool fail(std::string* error, const char* message)
{
    if (error != nullptr)
    {
        *error = message;
    }
    return false;
}
} // namespace detail

//! dt > 0 and finite, invDt finite. Pure host logic, no CUDA call.
inline bool validateDtInvDt(float dt, float invDt, std::string* error = nullptr)
{
    char message[160];
    if (!(dt > 0.0F) || !std::isfinite(dt))
    {
        std::snprintf(message, sizeof(message), "V72D-slim: dt %a (bits 0x%08x) must be finite and > 0",
                      static_cast<double>(dt), static_cast<unsigned>(floatBits(dt)));
        return detail::fail(error, message);
    }
    if (!std::isfinite(invDt))
    {
        std::snprintf(message, sizeof(message), "V72D-slim: invDt %a (bits 0x%08x) must be finite",
                      static_cast<double>(invDt), static_cast<unsigned>(floatBits(invDt)));
        return detail::fail(error, message);
    }
    return true;
}

//! validateDtInvDt plus bit equality of invDt and a reference reciprocal. Pure host logic, no CUDA call:
//! checkInvDtBitwise() passes the device's __fdiv_rn(1.0F, dt) as `reference`.
inline bool compareInvDtBits(float dt, float invDt, float reference, std::string* error = nullptr)
{
    if (!validateDtInvDt(dt, invDt, error))
    {
        return false;
    }
    if (floatBits(invDt) != floatBits(reference))
    {
        char message[192];
        std::snprintf(message, sizeof(message),
                      "V72D-slim: host invDt bits 0x%08x != device __fdiv_rn(1.0F, dt) bits 0x%08x (dt bits 0x%08x)",
                      static_cast<unsigned>(floatBits(invDt)), static_cast<unsigned>(floatBits(reference)),
                      static_cast<unsigned>(floatBits(dt)));
        return detail::fail(error, message);
    }
    return true;
}

//! One thread: the device's IEEE round-to-nearest reciprocal, independent of -prec-div and fast-math flags.
template<int Unused = 0>
__global__ void invDtProbeKernel(float dt, float* out)
{
    *out = __fdiv_rn(1.0F, dt);
}

//! One-time setup check: invDt == device __fdiv_rn(1.0F, dt) bit for bit, plus validateDtInvDt.
//! It allocates 4 bytes, launches one thread on `stream` and synchronizes `stream`. Call it once at setup, never per
//! step and never while a stream is being captured; it refuses (returns false) if `stream` is capturing.
inline bool checkInvDtBitwise(float dt, float invDt, cudaStream_t stream, std::string* error = nullptr)
{
    if (!validateDtInvDt(dt, invDt, error))
    {
        return false;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    cudaError_t             status  = cudaStreamIsCapturing(stream, &capture);
    if (status == cudaSuccess && capture != cudaStreamCaptureStatusNone)
    {
        return detail::fail(error, "V72D-slim: checkInvDtBitwise must not run during CUDA graph capture");
    }
    float* device = nullptr;
    float  probe  = std::numeric_limits<float>::quiet_NaN();
    if (status == cudaSuccess)
    {
        status = cudaMalloc(&device, sizeof(float));
    }
    if (status == cudaSuccess)
    {
        invDtProbeKernel<0><<<1, 1, 0, stream>>>(dt, device);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess)
    {
        status = cudaMemcpyAsync(&probe, device, sizeof(float), cudaMemcpyDeviceToHost, stream);
    }
    if (status == cudaSuccess)
    {
        status = cudaStreamSynchronize(stream);
    }
    if (device != nullptr)
    {
        const cudaError_t freed = cudaFree(device);
        if (status == cudaSuccess)
        {
            status = freed;
        }
    }
    if (status != cudaSuccess)
    {
        char message[192];
        std::snprintf(message, sizeof(message), "V72D-slim: invDt device probe failed: %s", cudaGetErrorString(status));
        return detail::fail(error, message);
    }
    return compareInvDtBits(dt, invDt, probe, error);
}

//! P1c: triLanes with all prologue global loads issued ahead of the IEEE 1.0F / L reciprocals (V72D tri-early).
//! HOIST_REFRESH_V also issues the *epochStartStep load in stage 1, as frozen V72 does in its prologue.
//! Every floating-point operation and accumulation order is identical to v72::triLanes.
template<bool APPLY, bool VIR, bool ENER, bool KE, bool HOIST_REFRESH_V>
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
    // HOIST_REFRESH_V: the 26th global load (int64 *epochStartStep) joins this batch. Integer only, so
    // bitwise-neutral; frozen V72 computes the same predicate in its kernel prologue.
    [[maybe_unused]] bool refreshVHoisted = false;
    if constexpr (HOIST_REFRESH_V)
    {
        refreshVHoisted = u.doConstruct && vsiteVelocityStep(u.epochStartStep, u.epochOffset + 1);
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
            if (HOIST_REFRESH_V ? refreshVHoisted : vsiteVelocityStep(u.epochStartStep, u.epochOffset + 1))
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

//! V72D tri-early kernel without DEFER: triangle blocks first, then leap-frog blocks. VIR/ENER steps end with
//! V72's own retire tail and v0Tree, verbatim.
template<bool APPLY, bool VIR, bool ENER, bool HOIST_REFRESH_V>
__global__ void __launch_bounds__(c_block) constrainedUpdateTriV72dSlimKernel(V72dSlimArgs args)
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
        const int  lane    = threadIdx.x & 31;
        const int  g       = lane >> 3;
        const int  e       = lane & 7;
        const int  local   = w * 4 + g;
        const int  k       = int(blockIdx.x) * a.triPerBlock + local;
        const bool valid   = local < a.triPerBlock && k < u.nSmall;
        float      red[13] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        bool       warn    = false;
        KeAcc      ke;
        triLanesEarly<APPLY, VIR, ENER, false, HOIST_REFRESH_V>(u, a.tab, valid ? k : 0, valid, e, lane & ~7,
                                                                args.invDt, red, warn, ke);
        if (valid && e == 0)
        {
            if constexpr (VIR || ENER)
            {
#pragma unroll
                for (int c = 0; c < c_red; c++)
                {
                    a.triRed[k * c_red + c] = red[c];
                }
                __threadfence();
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
    if constexpr (VIR || ENER)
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

//! Same preconditions as v72d::active: V72 tables, the triangle path, and the retire buffers.
inline bool active(const CgBondedTopology* t)
{
    return t != nullptr && t->v72 && t->nSmall > 0 && t->nSmall <= c_block && t->triPath
           && (g_lincsPath == 0 || g_lincsPath == 3) && t->d_triHead != nullptr && t->d_triVsSlot != nullptr
           && t->d_triTc != nullptr && t->d_triRed != nullptr && t->d_triRetire != nullptr;
}

//! Kernel variant key, as in V72D: doTC | bCalcVir << 1 | bCalcEner << 2.
inline int updateKey(const StepFlags& flags)
{
    return int(flags.doTC) | (int(flags.bCalcVir) << 1) | (int(flags.bCalcEner) << 2);
}

template<bool HOIST_REFRESH_V>
inline void launchKey(const V72dSlimArgs& args, int key, int grid, cudaStream_t stream)
{
    switch (key)
    {
#define OPUS_UPDV72DS(k, A, V, E)                                                                           \
    case k:                                                                                                 \
        constrainedUpdateTriV72dSlimKernel<A, V, E, HOIST_REFRESH_V><<<grid, c_block, 0, stream>>>(args); \
        break
        OPUS_UPDV72DS(0, false, false, false);
        OPUS_UPDV72DS(1, true, false, false);
        OPUS_UPDV72DS(2, false, true, false);
        OPUS_UPDV72DS(3, true, true, false);
        OPUS_UPDV72DS(4, false, false, true);
        OPUS_UPDV72DS(5, true, false, true);
        OPUS_UPDV72DS(6, false, true, true);
        OPUS_UPDV72DS(7, true, true, true);
#undef OPUS_UPDV72DS
    }
}

//! Host-side counts of enqueued slim launches (a captured graph counts each captured launch once).
//! triEarly counts every slim launch; triHoist counts the ones launched with hoistRefreshV = true.
struct SlimCounters
{
    long long triEarly = 0;
    long long triHoist = 0;
};

//! Receipt label of the arm a launch used.
inline const char* modeName(bool hoistRefreshV)
{
    return hoistRefreshV ? "tri-early-hoist" : "tri-early";
}

//! Launches the V72D-slim triangle + leap-frog kernel and returns true when active(t) holds; otherwise returns false
//! without launching, so the caller falls through to launchConstrainedUpdateA(...) (frozen V72).
//! hoistRefreshV selects the HOIST_REFRESH_V arm; counters (optional) records the launch.
inline bool tryLaunch(const CgStep&           step,
                      const StepFlags&        flags,
                      const CgBondedTopology* t,
                      cudaStream_t            stream,
                      bool                    hoistRefreshV = c_hoistRefreshVDefault,
                      SlimCounters*           counters      = nullptr)
{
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

    V72dSlimArgs args{};
    args.base.u             = u;
    args.base.tab.triHead   = t->d_triHead;
    args.base.tab.triVsSlot = t->d_triVsSlot;
    args.base.tab.triTc     = t->d_triTc;
    args.base.triPerBlock   = c_trianglesPerBlock;
    args.base.nTriBlocks    = (u.nSmall + c_trianglesPerBlock - 1) / c_trianglesPerBlock;
    args.base.triRed        = t->d_triRed;
    args.base.retire        = t->d_triRetire;
    args.invDt              = makeInvDt(u.dt);

    const int key  = updateKey(flags);
    const int grid = args.base.nTriBlocks + u.nLeapBlocks;
    if (hoistRefreshV)
    {
        launchKey<true>(args, key, grid, stream);
    }
    else
    {
        launchKey<false>(args, key, grid, stream);
    }
    if (counters != nullptr)
    {
        ++counters->triEarly;
        if (hoistRefreshV)
        {
            ++counters->triHoist;
        }
    }
    return true;
}

} // namespace v72d_slim
} // namespace opus_bonded
} // namespace gmx5x

#endif // GMX5X_OPUS_BONDED_V72D_SLIM_CUH
