// K5/K6 (VERA 0.3): fused leap-frog + SETTLE (water) and leap-frog + LINCS (solute), with the stock
// GROMACS 2026 (05a553da8a) operation order, so a GPU step matches stock to its own run-to-run spread.
// Design: docs/aa_k5_k7_design.md. ABI: src/aa_types.cuh (NOVA). Gates: docs/aa_verification_spec.md (LYRA).
// Track A only. Host-callable bodies (AA_HD) are unit-tested on the CPU against LYRA's FP64 oracle.
#ifndef GMX5X_AA_INTEGRATOR_CUH
#define GMX5X_AA_INTEGRATOR_CUH

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "aa_types.cuh"
#include "neon_coupling_kernels.cuh"  // lab (NEON) stock-exact V-rescale / C-rescale / Ekin commit, ThreeFry
#include "neon_epoch_scheduler.hpp"   // lab (NEON) stock-exact md.cpp step flags

namespace gmx5x
{
namespace aa
{

// ------------------------------------------------------------------------------------------------ SETTLE parameters
// Mirrors settle.cpp:settleParameters() exactly: the inputs are the float ("real") topology values, the arithmetic
// is double where stock's is double and float where stock's is float (dOH * dOH is a real*real product there).
struct AaSettleParams
{
    float mO, mH;  // masses
    float wh;      // mH / (mO + 2 mH)
    float dOH, dHH;
    float ra, rb, rc;
    float irc2;    // 1 / dHH (stock's name)
};

inline AaSettleParams aaSettleParams(float mO, float mH, float dOH, float dHH)
{
    AaSettleParams p{};
    const double wohh = double(mO) + 2.0 * double(mH);
    p.mO              = mO;
    p.mH              = mH;
    p.wh              = float(double(mH) / wohh);
    p.dOH             = dOH;
    p.dHH             = dHH;
    const float  dOH2 = dOH * dOH;  // real * real in stock
    const double rc   = double(dHH) / 2.0;
    const double h    = std::sqrt(double(dOH2) - rc * rc);
    const double ra   = 2.0 * double(mH) * h / wohh;
    p.rb              = float(h - ra);
    p.rc              = float(rc);
    p.ra              = float(ra);
    p.irc2            = float(1.0 / double(dHH));
    return p;
}

// ------------------------------------------------------------------------------------------------ small vector math
AA_HD float3 aaSub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
AA_HD float3 aaAdd(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
AA_HD float3 aaScale(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
AA_HD float3 aaXyz(float4 a) { return make_float3(a.x, a.y, a.z); }

// rsqrt as stock calls it: CUDA rsqrtf() on the device (MUFU-based, <= 2 ULP), exact 1/sqrt on the host emulation.
AA_HD float aaStockRsqrt(float x)
{
#ifdef __CUDA_ARCH__
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

// Stock pbcDxAiuc for a rectangular box (pbc_aiuc_cuda.cuh): z, then y, then x, each with rintf.
AA_HD float3 aaPbcDxRect(float3 r1, float3 r2, float3 box, float3 invBox)
{
    float3      dr  = aaSub(r1, r2);
    const float shz = aaRintf(dr.z * invBox.z);
    dr.z            = fmaf(-shz, box.z, dr.z);
    const float shy = aaRintf(dr.y * invBox.y);
    dr.y            = fmaf(-shy, box.y, dr.y);
    const float shx = aaRintf(dr.x * invBox.x);
    dr.x            = fmaf(-shx, box.x, dr.x);
    return dr;
}

// ------------------------------------------------------------------------------------------------ SETTLE (one water)
// settle_gpu_internal.cu settleKernel body, statement for statement. x_* = positions before the update (reference
// geometry), xp_* = unconstrained positions in, constrained out; dx_* = applied corrections (for v and the virial).
// The 6 virial terms are stock's per-thread sm_threadVirial values (xx, xy, xz, yy, yz, zz), before the
// 0.5/(dt*dt) scale that stock applies after the reduction.
// IEEE finiteness on host and device without isfinite (the build keeps no-fast-math): |x| <= FLT_MAX is false for
// inf and NaN.
AA_HD bool aaFinite3(float3 a)
{
    constexpr float big = 3.40282347e+38F;
    return fabsf(a.x) <= big && fabsf(a.y) <= big && fabsf(a.z) <= big;
}

// Returns true for a water stock would warn about (constraint_warnings, NOVA 0308 / LYRA 0304): CPU settle.cpp's
// "can not be settled" test tmp2 <= almost_zero (the GPU kernel only clamps), or a non-finite output coordinate.
// The flag reads tmp2 before the clamp and changes no arithmetic.
template<bool CalcVir>
AA_HD bool aaSettleWater(const AaSettleParams& pars,
                         float3 box, float3 invBox,
                         float3 x_ow1, float3 x_hw2, float3 x_hw3,
                         float3& xprime_ow1, float3& xprime_hw2, float3& xprime_hw3,
                         float3& dxOw1, float3& dxHw2, float3& dxHw3,
                         float vir[6])
{
    constexpr float almost_zero = 1e-12f;
    const float3    dist21      = aaPbcDxRect(x_hw2, x_ow1, box, invBox);
    const float3    dist31      = aaPbcDxRect(x_hw3, x_ow1, box, invBox);
    const float3    doh2        = aaPbcDxRect(xprime_hw2, xprime_ow1, box, invBox);
    const float3    doh3        = aaPbcDxRect(xprime_hw3, xprime_ow1, box, invBox);

    const float3 a1 = aaScale(make_float3(-doh2.x - doh3.x, -doh2.y - doh3.y, -doh2.z - doh3.z), pars.wh);
    const float3 b1 = aaAdd(doh2, a1);
    const float3 c1 = aaAdd(doh3, a1);

    const float xakszd = dist21.y * dist31.z - dist21.z * dist31.y;
    const float yakszd = dist21.z * dist31.x - dist21.x * dist31.z;
    const float zakszd = dist21.x * dist31.y - dist21.y * dist31.x;
    const float xaksxd = a1.y * zakszd - a1.z * yakszd;
    const float yaksxd = a1.z * xakszd - a1.x * zakszd;
    const float zaksxd = a1.x * yakszd - a1.y * xakszd;
    const float xaksyd = yakszd * zaksxd - zakszd * yaksxd;
    const float yaksyd = zakszd * xaksxd - xakszd * zaksxd;
    const float zaksyd = xakszd * yaksxd - yakszd * xaksxd;

    const float axlng = aaStockRsqrt(xaksxd * xaksxd + yaksxd * yaksxd + zaksxd * zaksxd);
    const float aylng = aaStockRsqrt(xaksyd * xaksyd + yaksyd * yaksyd + zaksyd * zaksyd);
    const float azlng = aaStockRsqrt(xakszd * xakszd + yakszd * yakszd + zakszd * zakszd);

    float3 trns1, trns2, trns3;
    trns1.x = xaksxd * axlng;
    trns2.x = yaksxd * axlng;
    trns3.x = zaksxd * axlng;
    trns1.y = xaksyd * aylng;
    trns2.y = yaksyd * aylng;
    trns3.y = zaksyd * aylng;
    trns1.z = xakszd * azlng;
    trns2.z = yakszd * azlng;
    trns3.z = zakszd * azlng;

    float b0dx = trns1.x * dist21.x + trns2.x * dist21.y + trns3.x * dist21.z;
    float b0dy = trns1.y * dist21.x + trns2.y * dist21.y + trns3.y * dist21.z;
    float c0dx = trns1.x * dist31.x + trns2.x * dist31.y + trns3.x * dist31.z;
    float c0dy = trns1.y * dist31.x + trns2.y * dist31.y + trns3.y * dist31.z;

    const float a1d_z = trns1.z * a1.x + trns2.z * a1.y + trns3.z * a1.z;
    float3      b1d, c1d;
    b1d.x = trns1.x * b1.x + trns2.x * b1.y + trns3.x * b1.z;
    b1d.y = trns1.y * b1.x + trns2.y * b1.y + trns3.y * b1.z;
    b1d.z = trns1.z * b1.x + trns2.z * b1.y + trns3.z * b1.z;
    c1d.x = trns1.x * c1.x + trns2.x * c1.y + trns3.x * c1.z;
    c1d.y = trns1.y * c1.x + trns2.y * c1.y + trns3.y * c1.z;
    c1d.z = trns1.z * c1.x + trns2.z * c1.y + trns3.z * c1.z;

    const float sinphi = a1d_z * aaStockRsqrt(pars.ra * pars.ra);
    float       tmp2   = 1.0f - sinphi * sinphi;
    const bool  cannotSettle = tmp2 <= almost_zero;
    if (almost_zero > tmp2)
    {
        tmp2 = almost_zero;
    }
    const float tmp    = aaStockRsqrt(tmp2);
    const float cosphi = tmp2 * tmp;
    const float sinpsi = (b1d.z - c1d.z) * pars.irc2 * tmp;
    tmp2               = 1.0f - sinpsi * sinpsi;
    const float cospsi = tmp2 * aaStockRsqrt(tmp2);

    const float a2d_y = pars.ra * cosphi;
    const float b2d_x = -pars.rc * cospsi;
    const float t1    = -pars.rb * cosphi;
    const float t2    = pars.rc * sinpsi * sinphi;
    const float b2d_y = t1 - t2;
    const float c2d_y = t1 + t2;

    const float alpha  = b2d_x * (b0dx - c0dx) + b0dy * b2d_y + c0dy * c2d_y;
    const float beta   = b2d_x * (c0dy - b0dy) + b0dx * b2d_y + c0dx * c2d_y;
    const float gamma  = b0dx * b1d.y - b1d.x * b0dy + c0dx * c1d.y - c1d.x * c0dy;
    const float al2be2 = alpha * alpha + beta * beta;
    tmp2               = (al2be2 - gamma * gamma);
    const float sinthe = (alpha * gamma - beta * tmp2 * aaStockRsqrt(tmp2)) * aaStockRsqrt(al2be2 * al2be2);

    tmp2               = 1.0f - sinthe * sinthe;
    const float costhe = tmp2 * aaStockRsqrt(tmp2);

    float3 a3d, b3d, c3d;
    a3d.x = -a2d_y * sinthe;
    a3d.y = a2d_y * costhe;
    a3d.z = a1d_z;
    b3d.x = b2d_x * costhe - b2d_y * sinthe;
    b3d.y = b2d_x * sinthe + b2d_y * costhe;
    b3d.z = b1d.z;
    c3d.x = -b2d_x * costhe - c2d_y * sinthe;
    c3d.y = -b2d_x * sinthe + c2d_y * costhe;
    c3d.z = c1d.z;

    float3 a3, b3, c3;
    a3.x = trns1.x * a3d.x + trns1.y * a3d.y + trns1.z * a3d.z;
    a3.y = trns2.x * a3d.x + trns2.y * a3d.y + trns2.z * a3d.z;
    a3.z = trns3.x * a3d.x + trns3.y * a3d.y + trns3.z * a3d.z;
    b3.x = trns1.x * b3d.x + trns1.y * b3d.y + trns1.z * b3d.z;
    b3.y = trns2.x * b3d.x + trns2.y * b3d.y + trns2.z * b3d.z;
    b3.z = trns3.x * b3d.x + trns3.y * b3d.y + trns3.z * b3d.z;
    c3.x = trns1.x * c3d.x + trns1.y * c3d.y + trns1.z * c3d.z;
    c3.y = trns2.x * c3d.x + trns2.y * c3d.y + trns2.z * c3d.z;
    c3.z = trns3.x * c3d.x + trns3.y * c3d.y + trns3.z * c3d.z;

    dxOw1      = aaSub(a3, a1);
    dxHw2      = aaSub(b3, b1);
    dxHw3      = aaSub(c3, c1);
    xprime_ow1 = aaAdd(xprime_ow1, dxOw1);
    xprime_hw2 = aaAdd(xprime_hw2, dxHw2);
    xprime_hw3 = aaAdd(xprime_hw3, dxHw3);

    if (CalcVir)
    {
        const float3 mdb = aaScale(dxHw2, pars.mH);
        const float3 mdc = aaScale(dxHw3, pars.mH);
        const float3 mdo = aaAdd(aaAdd(aaScale(dxOw1, pars.mO), mdb), mdc);
        vir[0] = -(x_ow1.x * mdo.x + dist21.x * mdb.x + dist31.x * mdc.x);
        vir[1] = -(x_ow1.x * mdo.y + dist21.x * mdb.y + dist31.x * mdc.y);
        vir[2] = -(x_ow1.x * mdo.z + dist21.x * mdb.z + dist31.x * mdc.z);
        vir[3] = -(x_ow1.y * mdo.y + dist21.y * mdb.y + dist31.y * mdc.y);
        vir[4] = -(x_ow1.y * mdo.z + dist21.y * mdb.z + dist31.y * mdc.z);
        vir[5] = -(x_ow1.z * mdo.z + dist21.z * mdb.z + dist31.z * mdc.z);
    }
    return cannotSettle || !(aaFinite3(xprime_ow1) && aaFinite3(xprime_hw2) && aaFinite3(xprime_hw3));
}

// ------------------------------------------------------------------------------------------------ leap-frog (one atom)
// leapfrog_gpu_internal.cu: x0 = x; v = lambda*v (if scaling); v += f*(im*dt); x += v*dt. FMAs are written
// explicitly, because that is what nvcc's default contraction makes of stock's source.
AA_HD void aaLeapFrogAtom(float3& x, float3& v, float3 f, float im, float dt, float lambda, bool scaleV)
{
    const float imdt = im * dt;
    if (scaleV)
    {
        v = aaScale(v, lambda);
    }
    v.x = fmaf(f.x, imdt, v.x);
    v.y = fmaf(f.y, imdt, v.y);
    v.z = fmaf(f.z, imdt, v.z);
    x.x = fmaf(v.x, dt, x.x);
    x.y = fmaf(v.y, dt, x.y);
    x.z = fmaf(v.z, dt, x.z);
}

// ------------------------------------------------------------------------------------------------ split time step
// AA-V2 Mode 2 (SOLIS): impulse r-RESPA with the PME mesh force as the slow part, as stock's mts = yes with
// mts-level2-forces = longrange-nonbonded and mts-level2-factor = n. The kick of absolute step s uses
// f = fNb + w * fPme with w = n where s % n == 0 and w = 0 between. In leap-frog form this is the symmetric product
// kick_slow(n dt / 2) [kick_fast(dt / 2) drift(dt) kick_fast(dt / 2)]^n kick_slow(n dt / 2): symplectic and
// time-reversible. fPme always holds the plain mesh force, so fNb + fPme is the physical force wherever PME ran.
constexpr int kFlagPmePhase = 1 << 10;  // overflowFlags: the weight a graph was captured with is not this step's

AA_HD bool aaPmeStep(int64_t step, int nPme) { return nPme <= 1 || step % nPme == 0; }
AA_HD float aaPmeWeight(int64_t step, int nPme)
{
    return nPme <= 1 ? 1.0f : (step % nPme == 0 ? float(nPme) : 0.0f);
}

// fma(1, a, b) rounds once, exactly as a + b does: with w = 1 this is bit for bit the unsplit force.
AA_HD float3 aaKickForce(float4 fNb, float4 fPme, float wPme)
{
    return make_float3(fmaf(wPme, fPme.x, fNb.x), fmaf(wPme, fPme.y, fNb.y), fmaf(wPme, fPme.z, fNb.z));
}

// One complete water step on the host/device: update the three atoms, SETTLE, correct v (stock: v = dx*invdt + v).
// Stock removes COM motion after compute_globals, never inside the update (see aaStopCmKernel).
// Returns the SETTLE warning (aaSettleWater) or a non-finite corrected velocity.
template<bool CalcVir>
AA_HD bool aaWaterStep(const AaSettleParams& sp,
                       float dt, float invdt, float invMO, float invMH,
                       float lambda, bool scaleV,
                       float3 box, float3 invBox,
                       float3 xo[3], float3 v[3], const float3 f[3], float vir[6])
{
    float3 x0[3] = { xo[0], xo[1], xo[2] };
    for (int a = 0; a < 3; ++a)
    {
        aaLeapFrogAtom(xo[a], v[a], f[a], a == 0 ? invMO : invMH, dt, lambda, scaleV);
    }
    float3 d[3];
    const bool warn =
            aaSettleWater<CalcVir>(sp, box, invBox, x0[0], x0[1], x0[2], xo[0], xo[1], xo[2], d[0], d[1], d[2], vir);
    for (int a = 0; a < 3; ++a)
    {
        v[a].x = fmaf(d[a].x, invdt, v[a].x);
        v[a].y = fmaf(d[a].y, invdt, v[a].y);
        v[a].z = fmaf(d[a].z, invdt, v[a].z);
    }
    return warn || !(aaFinite3(v[0]) && aaFinite3(v[1]) && aaFinite3(v[2]));
}

// ------------------------------------------------------------------------------------------------ step schedule
// Per-step decisions from the lab's stock-exact md.cpp flag generator (neon_epoch_scheduler.hpp), tabulated on the
// host for step_rel = 0..nsteps and indexed on the device through CouplingState::currentStep, so one captured
// graph serves every epoch with no parameter updates.
struct AaStepFlags
{
    int8_t doTC;     // V-rescale: v = lambda*v in this update (md.cpp: do_per_step(step + nsttcouple - 1, nsttcouple))
    int8_t needKE;   // compute_globals runs after this update (bGStat || needHalfStepKE): half-step KE tensor
    int8_t stopCM;   // bStopCM: COM momentum of v(n+1/2), removed by aaStopCmKernel after the commit
    int8_t calcVir;  // bCalcVir: constraint virial
    int8_t doEne;    // energy record after this step (doPerStep(s, nstenergy) || last step), md.cpp:1060
    int8_t doPC;     // C-rescale after compute_globals (doPerStep(s, nstpcouple)), md.cpp update_pcouple_after_coordinates
    int8_t wPme;     // weight of the PME force in this step's kick (aaPmeWeight): 1, or n and 0 with a split time step
    int8_t pad;
};

inline AaStepFlags aaStepFlagsFrom(const gmx5x::StepFlags& f, float wPme = 1.0f)
{
    return { int8_t(f.doTC ? 1 : 0), int8_t(f.needKE ? 1 : 0), int8_t(f.bStopCM ? 1 : 0), int8_t(f.bCalcVir ? 1 : 0),
             int8_t(f.doEne ? 1 : 0), int8_t(f.doPC ? 1 : 0), int8_t(wPme), 0 };
}

// Flags for step_rel = 0..cfg.nsteps inclusive (mdrun -nsteps N runs N + 1 iterations).
inline std::vector<AaStepFlags> aaBuildFlagsTable(const gmx5x::ScheduleConfig& cfg, int nPme = 1)
{
    std::vector<AaStepFlags> t;
    t.reserve(size_t(cfg.nsteps + 1));
    for (int64_t rel = 0; rel <= cfg.nsteps; ++rel)
    {
        t.push_back(aaStepFlagsFrom(gmx5x::computeStepFlags(cfg, cfg.initStep + rel, rel),
                                    aaPmeWeight(cfg.initStep + rel, nPme)));
    }
    return t;
}

// The same flags for a run of any length in little memory (ORION's 32-bit audit: the full table takes 8 bytes per step,
// 400 MB for 100 ns). Every period of the schedule divides `period`; only step 0 and the last two steps differ from the
// repeating pattern. Slots: step 0, step nsteps - 1, step nsteps, then one period.
AA_HD int64_t aaFlagsSlot(int64_t rel, int64_t period, int64_t nsteps)
{
    return rel <= 0 ? 0 : (rel >= nsteps ? 2 : (rel == nsteps - 1 ? 1 : 3 + rel % period));
}

struct AaFlagsTable
{
    int64_t                  period = 1, nsteps = 0;
    std::vector<AaStepFlags> slots;

    const AaStepFlags& operator[](size_t rel) const { return slots[size_t(aaFlagsSlot(int64_t(rel), period, nsteps))]; }
    size_t             size() const { return size_t(nsteps + 1); }
    // what aaFlagsNow reads on the device: period and nsteps in front of the slots
    std::vector<AaStepFlags> deviceImage() const
    {
        const int64_t head[2] = { period, nsteps };
        static_assert(sizeof(AaStepFlags) == sizeof(int64_t), "the two header words take the place of two entries");
        std::vector<AaStepFlags> t(2 + slots.size());
        std::memcpy(static_cast<void*>(t.data()), head, sizeof(head));
        std::copy(slots.begin(), slots.end(), t.begin() + 2);
        return t;
    }
};

inline AaFlagsTable aaBuildFlags(const gmx5x::ScheduleConfig& cfg, int nPme = 1)
{
    AaFlagsTable t;
    t.nsteps            = cfg.nsteps;
    const int periods[] = { cfg.nsttcouple,    cfg.nstpcouple, cfg.nstcomm, cfg.nstcalcenergy, cfg.nstenergy, cfg.nstlog,
                            gmx5x::computeNstGlobalComm(cfg), nPme };
    for (const int n : periods)
    {
        if (n > 0 && t.period <= cfg.nsteps)
        {
            int64_t a = t.period, b = n;
            while (b != 0)
            {
                const int64_t r = a % b;
                a               = b;
                b               = r;
            }
            t.period *= n / a;
        }
    }
    t.period = std::min(t.period, cfg.nsteps + 1);  // periods without a short common multiple: one slot per step
    for (const int64_t rel : { int64_t(0), std::max(cfg.nsteps - 1, int64_t(0)), cfg.nsteps })
    {
        t.slots.push_back(aaStepFlagsFrom(gmx5x::computeStepFlags(cfg, cfg.initStep + rel, rel),
                                          aaPmeWeight(cfg.initStep + rel, nPme)));
    }
    gmx5x::ScheduleConfig endless = cfg;
    endless.nsteps                = -1;
    for (int64_t k = 0; k < t.period; ++k)
    {
        const int64_t rel = k == 0 ? t.period : k;  // never step 0
        t.slots.push_back(aaStepFlagsFrom(gmx5x::computeStepFlags(endless, cfg.initStep + rel, rel),
                                          aaPmeWeight(cfg.initStep + rel, nPme)));
    }
    return t;
}

// SETTLE's virial terms (xx, xy, xz, yy, yz, zz) -> scaled, in ABI order (xx, yy, zz, xy, xz, yz).
AA_HD void aaSettleVirToAbi(const float vir[6], double scale, double out[6])
{
    out[0] = scale * double(vir[0]);  // xx
    out[1] = scale * double(vir[3]);  // yy
    out[2] = scale * double(vir[5]);  // zz
    out[3] = scale * double(vir[1]);  // xy
    out[4] = scale * double(vir[2]);  // xz
    out[5] = scale * double(vir[4]);  // yz
}

// ------------------------------------------------------------------------------------------------ device kernels
// ------------------------------------------------------------------------------------------------ C-rescale (M2 NPT)
// stock crescale_pscale for a diagonal mu, in real: box[d][d] = mu[d][d] * box[d][d]; invBox/volume as makeAaBoxState.
AA_HD AaBoxState aaScaledBox(const AaBoxState& b, const float mu[3])
{
    AaBoxState o = b;
    o.box        = make_float3(mu[0] * b.box.x, mu[1] * b.box.y, mu[2] * b.box.z);
    o.invBox     = make_float3(1.0f / o.box.x, 1.0f / o.box.y, 1.0f / o.box.z);
    o.volume     = o.box.x * o.box.y * o.box.z;
    return o;
}

// One barostat bookkeeping step (stock update_pcouple_after_coordinates, after compute_globals and Stop-CM). Every
// step: lastBox = box, the box this step ran with (stock's lastbox: EDR Box/Volume/Density, pressure volume). doPC
// steps: full-step KE + pressure from this step's virials (compute_globals), then the lab's stock-exact C-rescale
// (mu, invMu, box, barosIntegral). The scaled float box replaces cs.box, so the double bookkeeping always equals the
// float box the forces use. Returns true when the box changed (the caller then scales x by mu and v by 1/mu).
AA_HD bool aaPcoupleStep(const gmx5x::CouplingParams& p, gmx5x::CouplingState& cs, bool doPC, const double fv[6],
                         const double sv[6], AaBoxState& box)
{
    for (int d = 0; d < 3; ++d)
    {
        cs.lastBox[d] = cs.box[d];
    }
    if (!doPC)
    {
        return false;
    }
    gmx5x::computeFullEkinAndPressure(p, cs, fv, sv);
    if (!gmx5x::updateCRescale<float>(p, cs, cs.currentStep, fv, sv))
    {
        return false;
    }
    box       = aaScaledBox(box, cs.mu);
    cs.box[0] = box.box.x;
    cs.box[1] = box.box.y;
    cs.box[2] = box.box.z;
    return true;
}

AA_HD float4 aaScaleXyz(float4 a, float3 s)
{
    return make_float4(a.x * s.x, a.y * s.y, a.z * s.z, a.w);  // keeps the .w payload (charge / invMass)
}

#ifdef __CUDACC__
AA_D double aaWarpSum(double v)
{
    for (int o = 16; o > 0; o >>= 1)
    {
        v += __shfl_down_sync(0xffffffffu, v, o);
    }
    return v;
}

// Block reduction of N doubles per thread; warp 0 lane 0 hands each block total to put(k, total). Must be reached
// by every thread of the block (callers branch on block-uniform step flags only).
template<int N, int BlockSize, typename Put>
AA_D void aaBlockReduce(double (&val)[N], Put put)
{
    static_assert(BlockSize % 32 == 0 && BlockSize <= 1024, "block size");
    __shared__ double sm[N][BlockSize / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < N; ++k)
    {
        const double w = aaWarpSum(val[k]);
        if (lane == 0)
        {
            sm[k][warp] = w;
        }
    }
    __syncthreads();
    if (warp == 0)
    {
#pragma unroll
        for (int k = 0; k < N; ++k)
        {
            double w = (lane < BlockSize / 32) ? sm[k][lane] : 0.0;
            w        = aaWarpSum(w);
            if (lane == 0 && w != 0.0)
            {
                put(k, w);
            }
        }
    }
}

AA_D AaStepFlags aaFlagsNow(const AaStepFlags* __restrict__ table, const gmx5x::CouplingState* __restrict__ cs,
                            int64_t initStep)
{
    const int64_t* head = reinterpret_cast<const int64_t*>(table);  // AaFlagsTable::deviceImage
    return table[2 + aaFlagsSlot(cs->currentStep - initStep, head[0], head[1])];
}

// Half-step KE tensor (xx, yy, zz, xy, xz, yz) and momentum + mass of one atom, accumulated in double.
AA_D void aaAddKinetic(double (&red)[16], float3 v, double m, bool momentum)
{
    const double hm = 0.5 * m, vx = v.x, vy = v.y, vz = v.z;
    red[0] += hm * vx * vx;
    red[1] += hm * vy * vy;
    red[2] += hm * vz * vz;
    red[3] += hm * vx * vy;
    red[4] += hm * vx * vz;
    red[5] += hm * vy * vz;
    if (momentum)
    {
        red[6] += m * vx;
        red[7] += m * vy;
        red[8] += m * vz;
        red[9] += m;
    }
}

// LYRA 1617 sec 5.6 / NEON 2026-12-20: kFlagNonFinite is raised where x and v are written (the K5 water kernels
// here, the solute update in aa_lincs.cuh). Call it only from a lane that holds a non-finite x or v. The lowest active
// lane of each converged group of such lanes issues one atomicOr, so a finite step issues no atomic and no warp vote.
// Lane = threadIdx.x & 31 (1-D blocks). AaAccumulators::overflowFlags is sticky (callers zero the accumulators only
// up to overflowFlags), so the bit reaches RUN COMPLETE / G0 STEP0 COMPLETE ovf and the bench "Overflow flags" as 2.
AA_D void aaRaiseNonFinite(AaAccumulators* __restrict__ acc)
{
    const unsigned act = __activemask();
    if ((threadIdx.x & 31u) == unsigned(__ffs(int(act)) - 1))
    {
        atomicOr(&acc->overflowFlags, int(kFlagNonFinite));
    }
}

// Force of atom i for one kick. With weight 0 (between two PME steps) fPme is not read: it holds an older step's force.
AA_D float3 aaLoadKick(const float4* fNb, const float4* fPme, int i, float wPme)
{
    return wPme != 0.0f ? aaKickForce(fNb[i], fPme[i], wPme) : aaXyz(fNb[i]);
}

// Fail closed when a captured graph is replayed in the wrong phase of the split time step: full steps compare the
// captured weight with the step table, plain steps with the step counter (they do not read the table).
AA_D void aaCheckPmePhase(const AaStepFlags& fl, float wPme, AaAccumulators* __restrict__ acc)
{
    if (blockIdx.x == 0 && threadIdx.x == 0 && float(fl.wPme) != wPme)
    {
        atomicOr(&acc->overflowFlags, kFlagPmePhase);
    }
}

// End of a plain step, called by one thread of its last kernel: phase check (n = 1 or 2), then the step counter.
AA_D void aaAdvancePlainStep(gmx5x::CouplingState* __restrict__ cs, float wPme, AaAccumulators* __restrict__ acc)
{
    const int64_t s = cs->currentStep;
    if (wPme != 1.0f && wPme != ((s & 1) ? 0.0f : 2.0f))
    {
        atomicOr(&acc->overflowFlags, kFlagPmePhase);
    }
    cs->currentStep = s + 1;
}

AA_D bool aaWaterFinite(const float3 (&x)[3], const float3 (&v)[3])
{
    return aaFinite3(x[0]) && aaFinite3(x[1]) && aaFinite3(x[2]) && aaFinite3(v[0]) && aaFinite3(v[1]) && aaFinite3(v[2]);
}

// K5 water: one thread per rigid TIP3P water. Reads x, v, fNb + fPme and zeroes fNb (K5 owns it, NOVA 0054: the
// engine runs computeForces(..., zeroWaterNbBuffers = false) after one zeroing before step 0); lambda, leap-frog,
// SETTLE and the stock velocity correction; x and v written once. On flagged steps: half-step KE + momentum into
// CouplingState::ekinAccum/vcmAccum (committed by aaCommitKineticKernel), constraint virial (scaled 0.5/dt^2, ABI
// order) into AaAccumulators::virialConstraint (zeroed by the caller with the force accumulators).
// wPme: weight of fPme in the kick. For any weight but 1 the constraint virial comes from a second update of a copy
// with the plain force fNb + fPme (stock md.cpp, separateVirialConstraining): the constraint force of the weighted kick
// would count the mesh part n times and shift the pressure. PME must have run on every calcVir step.
template<int BlockSize>
__global__ void __launch_bounds__(BlockSize)
        aaWaterUpdateSettleKernel(AaWaterArrays W,
                                  const AaSettleParams sp,
                                  const float dt,
                                  const float invdt,
                                  const float invMO,
                                  const float invMH,
                                  const AaBoxState* __restrict__ d_box,
                                  const AaStepFlags* __restrict__ d_flags,
                                  const int64_t initStep,
                                  gmx5x::CouplingState* __restrict__ cs,
                                  AaAccumulators* __restrict__ acc,
                                  const int zeroNb,
                                  const float wPme = 1.0f)
{
    const AaStepFlags fl     = aaFlagsNow(d_flags, cs, initStep);
    const float       lambda = fl.doTC ? cs->lambda[0] : 1.0f;
    aaCheckPmePhase(fl, wPme, acc);
    const int         w      = blockIdx.x * BlockSize + threadIdx.x;
    double            red[16];
#pragma unroll
    for (int k = 0; k < 16; ++k)
    {
        red[k] = 0.0;
    }
    if (w < W.nWaters)
    {
        const float3 box    = d_box->box;
        const float3 invBox = d_box->invBox;
        const float4 xO = W.wO[w], xH1 = W.wH1[w], xH2 = W.wH2[w];
        float3       x[3] = { aaXyz(xO), aaXyz(xH1), aaXyz(xH2) };
        float3       v[3] = { aaXyz(W.vO[w]), aaXyz(W.vH1[w]), aaXyz(W.vH2[w]) };
        const bool   ownVirPass = fl.calcVir && wPme != 1.0f;
        const float3 f[3] = { aaLoadKick(W.fNbO, W.fPmeO, w, wPme), aaLoadKick(W.fNbH1, W.fPmeH1, w, wPme),
                              aaLoadKick(W.fNbH2, W.fPmeH2, w, wPme) };
        float3 fv[3] = { f[0], f[1], f[2] };
        if (ownVirPass)
        {
            fv[0] = aaKickForce(W.fNbO[w], W.fPmeO[w], 1.0f);
            fv[1] = aaKickForce(W.fNbH1[w], W.fPmeH1[w], 1.0f);
            fv[2] = aaKickForce(W.fNbH2[w], W.fPmeH2[w], 1.0f);
        }
        if (zeroNb)
        {
            const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            W.fNbO[w]      = z;
            W.fNbH1[w]     = z;
            W.fNbH2[w]     = z;
        }
        float vir[6];
        bool  warn = false;
        if (fl.calcVir)
        {
            float3     xv[3]   = { x[0], x[1], x[2] };
            float3     vv[3]   = { v[0], v[1], v[2] };
            const bool virWarn = aaWaterStep<true>(sp, dt, invdt, invMO, invMH, lambda, fl.doTC != 0, box, invBox, xv, vv,
                                                   fv, vir);
            double abi[6];
            aaSettleVirToAbi(vir, double(0.5F / (dt * dt)), abi);  // stock's float scaleFactor (LYRA 0151 A7)
#pragma unroll
            for (int k = 0; k < 6; ++k)
            {
                red[10 + k] = abi[k];
            }
            if (!ownVirPass)
            {
                warn = virWarn;
#pragma unroll
                for (int a = 0; a < 3; ++a)
                {
                    x[a] = xv[a];
                    v[a] = vv[a];
                }
            }
        }
        if (!fl.calcVir || ownVirPass)
        {
            warn = aaWaterStep<false>(sp, dt, invdt, invMO, invMH, lambda, fl.doTC != 0, box, invBox, x, v, f, vir);
        }
        if (warn)  // sticky: waters stock would warn about (G1 constraint_warnings, measured)
        {
            atomicAdd(&acc->constraintWarnings, 1);
        }
        if (!aaWaterFinite(x, v))  // fail-closed bit (LYRA 1617 sec 5.6); x and v are stored unchanged
        {
            aaRaiseNonFinite(acc);
        }
        W.wO[w]  = make_float4(x[0].x, x[0].y, x[0].z, xO.w);  // keep the .w payload
        W.wH1[w] = make_float4(x[1].x, x[1].y, x[1].z, xH1.w);
        W.wH2[w] = make_float4(x[2].x, x[2].y, x[2].z, xH2.w);
        W.vO[w]  = make_float4(v[0].x, v[0].y, v[0].z, 0.f);
        W.vH1[w] = make_float4(v[1].x, v[1].y, v[1].z, 0.f);
        W.vH2[w] = make_float4(v[2].x, v[2].y, v[2].z, 0.f);
        if (fl.needKE)
        {
            aaAddKinetic(red, v[0], double(sp.mO), fl.stopCM != 0);
            aaAddKinetic(red, v[1], double(sp.mH), fl.stopCM != 0);
            aaAddKinetic(red, v[2], double(sp.mH), fl.stopCM != 0);
        }
    }
    if (fl.needKE || fl.calcVir)  // block-uniform: one flags entry per step
    {
        aaBlockReduce<16, BlockSize>(red, [&](int k, double t) {
            if (k < 6)
            {
                aaAtomicAddDouble(&cs->ekinAccum[0][k], t);
            }
            else if (k < 10)
            {
                aaAtomicAddDouble(&cs->vcmAccum[k - 6], t);
            }
            else
            {
                aaAtomicAddDouble(&acc->virialConstraint[k - 10], t);
            }
        });
    }
}

// The plain step of water w. mesh: the mesh forces of its atoms, where the caller has just gathered them
// (aa_v2_finish.cuh); otherwise they are read from W.fPme*.
template<bool ZeroNb>
AA_D void aaWaterUpdatePlain(const int w,
                             AaWaterArrays W,
                             const AaSettleParams& sp,
                             const float dt,
                             const float invdt,
                             const float invMO,
                             const float invMH,
                             const float3 box,
                             const float3 invBox,
                             AaAccumulators* __restrict__ acc,
                             const float wPme,
                             const float3* mesh = nullptr)
{
    const auto   kick = [&](const float4* fNb, const float4* fPme, int a) {
        return mesh ? aaKickForce(fNb[w], make_float4(mesh[a].x, mesh[a].y, mesh[a].z, 0.f), wPme)
                    : aaLoadKick(fNb, fPme, w, wPme);
    };
    const float4 xO = W.wO[w], xH1 = W.wH1[w], xH2 = W.wH2[w];
    float3       x[3] = { aaXyz(xO), aaXyz(xH1), aaXyz(xH2) };
    float3       v[3] = { aaXyz(W.vO[w]), aaXyz(W.vH1[w]), aaXyz(W.vH2[w]) };
    const float3 f[3] = { kick(W.fNbO, W.fPmeO, 0), kick(W.fNbH1, W.fPmeH1, 1), kick(W.fNbH2, W.fPmeH2, 2) };
    if (ZeroNb)
    {
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        W.fNbO[w]      = z;
        W.fNbH1[w]     = z;
        W.fNbH2[w]     = z;
    }
    float vir[6];
    if (aaWaterStep<false>(sp, dt, invdt, invMO, invMH, 1.0f, false, box, invBox, x, v, f, vir))
    {
        atomicAdd(&acc->constraintWarnings, 1);
    }
    if (!aaWaterFinite(x, v))  // the same bit as aaWaterUpdateSettleKernel
    {
        aaRaiseNonFinite(acc);
    }
    W.wO[w]  = make_float4(x[0].x, x[0].y, x[0].z, xO.w);
    W.wH1[w] = make_float4(x[1].x, x[1].y, x[1].z, xH1.w);
    W.wH2[w] = make_float4(x[2].x, x[2].y, x[2].z, xH2.w);
    W.vO[w]  = make_float4(v[0].x, v[0].y, v[0].z, 0.f);
    W.vH1[w] = make_float4(v[1].x, v[1].y, v[1].z, 0.f);
    W.vH2[w] = make_float4(v[2].x, v[2].y, v[2].z, 0.f);
}

// M5 Pillar 1 (VERA 0910 / NOVA 0911): K5 water on plain steps only, i.e. where AaMdIntegrator::plainStepOk(rel)
// holds (no TC, half-step KE, COM removal, virial, energy record or C-rescale; lambda already 1). It makes the same
// aaWaterStep<false> call as aaWaterUpdateSettleKernel there (lambda 1.0f, doTC false) and the same loads and stores,
// so it is bitwise identical to it, but reads neither the flags table nor cs->currentStep and carries no reduction.
// ZeroNb false only in waterMode Full, where K2_WW stores (never accumulates) every water's fNb row each step (NOVA
// 0911). IncStep: block 0 thread 0 advances the step counter (advanceStepKernel, fused) when no solute kernel follows;
// nothing in a plain step reads the counter.
template<int BlockSize, bool ZeroNb, bool IncStep>
__global__ void __launch_bounds__(BlockSize)
        aaWaterUpdateSettlePlainKernel(AaWaterArrays W,
                                       const AaSettleParams sp,
                                       const float dt,
                                       const float invdt,
                                       const float invMO,
                                       const float invMH,
                                       const AaBoxState* __restrict__ d_box,
                                       gmx5x::CouplingState* __restrict__ cs,
                                       AaAccumulators* __restrict__ acc,
                                       const float wPme = 1.0f)
{
    if (IncStep && blockIdx.x == 0 && threadIdx.x == 0)
    {
        aaAdvancePlainStep(cs, wPme, acc);
    }
    const int w = blockIdx.x * BlockSize + threadIdx.x;
    if (w < W.nWaters)
    {
        aaWaterUpdatePlain<ZeroNb>(w, W, sp, dt, invdt, invMO, invMH, d_box->box, d_box->invBox, acc, wPme);
    }
}

// One thread. The virials are this step's (doPC steps are calcVir steps); the force virial is NB + PME as the host
// energy terms sum it.
__global__ void aaPcoupleKernel(const gmx5x::CouplingParams* __restrict__ params, gmx5x::CouplingState* __restrict__ cs,
                                const AaStepFlags* __restrict__ d_flags, const int64_t initStep,
                                const AaAccumulators* __restrict__ acc, AaBoxState* __restrict__ d_box)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
    {
        return;
    }
    const AaStepFlags fl = aaFlagsNow(d_flags, cs, initStep);
    double            fv[6], sv[6];
    for (int k = 0; k < 6; ++k)
    {
        fv[k] = acc->virialForce[k] + acc->virialPme[k];
        sv[k] = acc->virialConstraint[k];
    }
    AaBoxState b = *d_box;
    if (aaPcoupleStep(*params, *cs, fl.doPC != 0, fv, sv, b))
    {
        *d_box = b;
    }
}

// stock GPU scaleCoordinates(mu) + scaleVelocities(invMu) on doPC steps, every atom; invMu = 1/mu in real as
// gmx::invertBoxMatrix (the lab state's double-derived invMu is not used).
template<int BlockSize>
__global__ void __launch_bounds__(BlockSize)
        aaPcoupleScaleKernel(AaWaterArrays W, AaSoluteArrays S, const gmx5x::CouplingState* __restrict__ cs,
                             const AaStepFlags* __restrict__ d_flags, const int64_t initStep)
{
    const AaStepFlags fl = aaFlagsNow(d_flags, cs, initStep);
    if (!fl.doPC)
    {
        return;
    }
    const float3 mu = make_float3(cs->mu[0], cs->mu[1], cs->mu[2]);
    const float3 im = make_float3(1.0f / mu.x, 1.0f / mu.y, 1.0f / mu.z);
    const int    i  = blockIdx.x * BlockSize + threadIdx.x;
    if (i < W.nWaters)
    {
        W.wO[i]  = aaScaleXyz(W.wO[i], mu);
        W.wH1[i] = aaScaleXyz(W.wH1[i], mu);
        W.wH2[i] = aaScaleXyz(W.wH2[i], mu);
        W.vO[i]  = aaScaleXyz(W.vO[i], im);
        W.vH1[i] = aaScaleXyz(W.vH1[i], im);
        W.vH2[i] = aaScaleXyz(W.vH2[i], im);
    }
    else if (i < W.nWaters + S.nSolute)
    {
        const int j = i - W.nWaters;
        S.xq[j]     = aaScaleXyz(S.xq[j], mu);
        S.vm[j]     = aaScaleXyz(S.vm[j], im);
    }
}

// compute_globals epilogue (one thread): on needKE steps ekinhOld <- ekinh <- accumulated KE (lab
// commitHalfStepEkin); on stopCM steps the COM velocity of v(n+1/2) for aaStopCmKernel. Accumulators are zeroed
// here for the next global step.
__global__ void aaCommitKineticKernel(gmx5x::CouplingState* __restrict__ cs, const AaStepFlags* __restrict__ d_flags,
                                      const int64_t initStep)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
    {
        return;
    }
    const AaStepFlags fl = aaFlagsNow(d_flags, cs, initStep);
    if (fl.needKE)
    {
        gmx5x::commitHalfStepEkin(*cs, 1);
    }
    if (fl.stopCM)
    {
        const double m = cs->vcmAccum[3];
        for (int d = 0; d < 3; ++d)
        {
            cs->vcm[d] = m > 0.0 ? float(cs->vcmAccum[d] / m) : 0.0f;
        }
    }
    for (int k = 0; k < 6; ++k)
    {
        cs->ekinAccum[0][k] = 0.0;
    }
    for (int k = 0; k < 4; ++k)
    {
        cs->vcmAccum[k] = 0.0;
    }
}

// Stock linear COM removal (vcm.cpp, single System group, no freeze groups): v -= vcm for every atom, x untouched.
// Threads [0, nWaters) take waters, [nWaters, nWaters + nSolute) solute atoms.
template<int BlockSize>
__global__ void __launch_bounds__(BlockSize)
        aaStopCmKernel(AaWaterArrays W, AaSoluteArrays S, const gmx5x::CouplingState* __restrict__ cs,
                       const AaStepFlags* __restrict__ d_flags, const int64_t initStep)
{
    const AaStepFlags fl = aaFlagsNow(d_flags, cs, initStep);
    if (!fl.stopCM)
    {
        return;
    }
    const float vx = cs->vcm[0], vy = cs->vcm[1], vz = cs->vcm[2];
    const int   i  = blockIdx.x * BlockSize + threadIdx.x;
    if (i < W.nWaters)
    {
        float4* vs[3] = { W.vO, W.vH1, W.vH2 };
        for (int a = 0; a < 3; ++a)
        {
            float4 t = vs[a][i];
            vs[a][i] = make_float4(t.x - vx, t.y - vy, t.z - vz, t.w);
        }
    }
    else if (i < W.nWaters + S.nSolute)
    {
        const int j = i - W.nWaters;
        float4    t = S.vm[j];
        S.vm[j]     = make_float4(t.x - vx, t.y - vy, t.z - vz, t.w);  // .w = invMass, kept
    }
}

// Initial compute_globals (before step 0): KE of the start velocities v(-1/2) into ekinAccum; the following
// aaCommitInitialKineticKernel makes it ekinh (and ekinhOld), so the step-0 report averages KE(-1/2) and KE(+1/2)
// as stock does. No COM removal and no constraining here (continuation = yes).
template<int BlockSize>
__global__ void __launch_bounds__(BlockSize)
        aaReduceKineticKernel(AaWaterArrays W, AaSoluteArrays S, const float mO, const float mH,
                              gmx5x::CouplingState* __restrict__ cs, const float* __restrict__ soluteMass = nullptr)
{
    double    red[16];
#pragma unroll
    for (int k = 0; k < 16; ++k)
    {
        red[k] = 0.0;
    }
    const int i = blockIdx.x * BlockSize + threadIdx.x;
    if (i < W.nWaters)
    {
        aaAddKinetic(red, aaXyz(W.vO[i]), double(mO), false);
        aaAddKinetic(red, aaXyz(W.vH1[i]), double(mH), false);
        aaAddKinetic(red, aaXyz(W.vH2[i]), double(mH), false);
    }
    else if (i < W.nWaters + S.nSolute)
    {
        const float4 t = S.vm[i - W.nWaters];
        // the float topology mass as stock's massT (1/invMass can differ in the last bit); fallback for M1 callers
        const double m = soluteMass ? double(soluteMass[i - W.nWaters]) : 1.0 / double(t.w);
        aaAddKinetic(red, make_float3(t.x, t.y, t.z), m, false);
    }
    aaBlockReduce<16, BlockSize>(red, [&](int k, double t) {
        if (k < 6)
        {
            aaAtomicAddDouble(&cs->ekinAccum[0][k], t);
        }
    });
}

__global__ void aaCommitInitialKineticKernel(gmx5x::CouplingState* __restrict__ cs)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        gmx5x::commitHalfStepEkin(*cs, 1);
        for (int k = 0; k < 6; ++k)
        {
            cs->ekinAccum[0][k] = 0.0;
        }
    }
}
#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_INTEGRATOR_CUH
