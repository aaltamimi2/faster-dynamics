// Exact re-split sparse-charge Ewald real-space, gather/remap, exclusion, and
// energy-split helpers for neutral-solvent PME Martini 3 simulations (System C+).
//
// Dual host C++17 / CUDA header. Zero GROMACS headers; zero hardcoded N, M, or q.
// Exploits exact Ewald splitting invariance on the dynamically discovered M charged
// atoms (q_A != 0 || q_B != 0) while leaving the full N-atom shifted-LJ list at rvdw.
// Designed to run concurrently on a separate CUDA stream underneath launchI16Nonbonded,
// paired with src/opus_ewald_recip.cuh (reciprocal-space sum).
//
// Accuracy contract: caller chooses (alpha, rcElec, kMax) with rcElec < L_min / 2
// (guarded on device every step via failure bit 0x10000) and erfc(alpha * rcElec) <= 1e-6.
// Compile WITHOUT -use_fast_math.
//
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#ifndef GMX5X_NEON_SPARSE_EWALD_CUH
#define GMX5X_NEON_SPARSE_EWALD_CUH

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#    include <cuda_runtime.h>
#    define GMX5X_EW_HD __host__ __device__
#    define GMX5X_EW_D __device__
#    define GMX5X_EW_INLINE __forceinline__
#else
#    define GMX5X_EW_HD
#    define GMX5X_EW_D
#    define GMX5X_EW_INLINE inline
#endif

namespace gmx5x
{
namespace ewald
{

// Failure bitmasks written via atomicOr(failure, ...) matching src/astra_ewald.cuh contract:
//   2       (0x2):     nonfinite coordinate/energy/force/box (or zero distance between distinct charges)
//   0x10000:           Ewald bounds violation (0.5 * L_min <= rcElec)
constexpr int c_failBitNonFinite   = 2;
constexpr int c_failBitBoxTooSmall = 0x10000;

constexpr double c_one4PiEps0    = 138.93545764438198; // CODATA 2018 / GROMACS ONE_4PI_EPS0
constexpr double c_invSqrtPi     = 0.56418958354775629;
constexpr double c_twoOverSqrtPi = 1.12837916709551257;
constexpr double c_invTwo32      = 1.0 / 4294967296.0;
constexpr double c_two32         = 4294967296.0;
constexpr float  c_negLog2e      = -1.44269504088896341f;
constexpr float  c_twoOverSqrtPiF = 1.12837916709551257f;

// Number of FP64 slots in SparseEwaldBuffers::scratchEner:
//   [0] E_sr(alpha)              (kJ/mol, includes excluded pairs with r < rcElec)
//   [1] E_excl_corr(alpha)       (kJ/mol, subtracted from E_sr + E_recip: 1/r if r < rcElec else erf(a*r)/r)
//   [2] E_sr_beta_unshifted      (kJ/mol, r < rcStock, excluding nrexcl pairs)
//   [3] E_recip_raw(alpha)       (kJ/mol, written by opus_ewald_recip.cuh, before subtracting E_self)
//   [4] E_sr_beta_shift          (kJ/mol, ke * sum_{i<j, r<rcStock, not excl} q_i q_j shiftStock)
//   [5] E_excl_erf_beta          (kJ/mol, ke * sum_{excl} q_a q_b erf(betaStock*r)/r, subtracted from Coul_SR in GMX)
constexpr int c_numScratchEner = 6;

struct SparseEwaldParams
{
    int    numCharged = 0;   // M (atoms with q_A != 0 || q_B != 0)
    int    numExcl    = 0;   // number of unique undirected charged exclusion pairs (a < b)
    double ke         = 0.0; // c_one4PiEps0 / epsilon_r (from ic.coulomb.epsfac)
    double alpha      = 0.0; // internal Ewald splitting parameter (nm^-1)
    double rcElec     = 0.0; // internal real-space cutoff (nm), strictly < L_min / 2
    double betaStock  = 0.0; // GROMACS TPR Ewald beta (nm^-1), for energy-step SR/recip split
    double rcStock    = 0.0; // GROMACS TPR rcoulomb (nm), for energy-step SR/recip split
    double shiftStock = 0.0; // erfc(betaStock * rcStock) / rcStock (0 if no Potential-shift)
    double sumQ2      = 0.0; // sum_{m=0}^{M-1} q_m^2 (e^2)
};

// Fixed-address device workspace (CUDA-graph safe).
// Shared between neon_sparse_ewald.cuh (remap/gather/real/excl/finalize)
// and opus_ewald_recip.cuh (reads fracQ[0..M-1] / u32Q[0..M-1] and box3,
// writes into fOut / scratchEner[3] / forceVir6).
#ifdef __CUDACC__
struct SparseEwaldBuffers
{
    const int*   origOfCharged = nullptr; // [M] original GROMACS atom index
    int*         slotOfCharged = nullptr; // [M] current sorted slot (updated on bNS)
    const float* q             = nullptr; // [M] charge (e)
    const int2*  exclPairs     = nullptr; // [numExcl] compact (a, b) with 0 <= a < b < M
    uint4*       u32Q          = nullptr; // [M] wrapped fractional [0, 2^32) in xyz, float_as_uint(q) in w
    float4*      fracQ         = nullptr; // [M] optional fractional [0, 1) in xyz, q in w
    float4*      fCharged      = nullptr; // [M] optional compact force buffer (if non-null, scatter later)
    double*      scratchEner   = nullptr; // [c_numScratchEner] zeroed by finalize on CalcEner steps
};
#endif

// Degree-7 Chebyshev-node polynomial fit to erfcx(x) in t = 1 / (1 + 0.5*x) on x in [0, 5.5].
// Verified max abs err: erfcx FP64 = 1.25e-7, erfc FP32 = 2.99e-7, force_fac FP32 = 3.59e-7,
// max rel err on force_fac (x <= 4.0) = 2.25e-6 (dominated by exp2f rounding at x ~ 4).
GMX5X_EW_HD GMX5X_EW_INLINE void evalErfcAndForceFactorF32(float x, float& outErfc, float& outForceFac)
{
#ifdef GMX5X_EWALD_EXACT_ERFC
    const float ec = std::erfcf(x);
    const float em = std::expf(-x * x);
    outErfc        = ec;
    outForceFac    = ec + c_twoOverSqrtPiF * x * em;
#else
#    ifdef __CUDA_ARCH__
    const float t  = __frcp_rn(1.0f + 0.5f * x);
    const float em = exp2f(c_negLog2e * (x * x));
    float       p  = 8.423333930e-02f;
    p              = fmaf(p, t, -3.336813451e-01f);
    p              = fmaf(p, t, 3.372836963e-01f);
    p              = fmaf(p, t, 9.797055327e-02f);
    p              = fmaf(p, t, 2.425933999e-01f);
    p              = fmaf(p, t, 2.917617172e-01f);
    p              = fmaf(p, t, 2.796307645e-01f);
    p              = fmaf(p, t, 2.079993687e-04f);
    outErfc        = p * em;
    outForceFac    = fmaf(c_twoOverSqrtPiF, x, p) * em;
#    else
    const float t  = 1.0f / (1.0f + 0.5f * x);
    const float em = std::exp2(c_negLog2e * (x * x));
    float       p  = 8.423333930e-02f;
    p              = std::fma(p, t, -3.336813451e-01f);
    p              = std::fma(p, t, 3.372836963e-01f);
    p              = std::fma(p, t, 9.797055327e-02f);
    p              = std::fma(p, t, 2.425933999e-01f);
    p              = std::fma(p, t, 2.917617172e-01f);
    p              = std::fma(p, t, 2.796307645e-01f);
    p              = std::fma(p, t, 2.079993687e-04f);
    outErfc        = p * em;
    outForceFac    = std::fma(c_twoOverSqrtPiF, x, p) * em;
#    endif
#endif
}

// Wrap a single Cartesian coordinate into [0, 2^32) given invL = 1.0 / L (FP64).
GMX5X_EW_HD GMX5X_EW_INLINE uint32_t coordToU32(double x, double invL)
{
    double s = x * invL;
    s -= std::floor(s);
    if (s >= 1.0)
    {
        s -= 1.0;
    }
    const double scaled = s * c_two32;
    return static_cast<uint32_t>(static_cast<uint64_t>(scaled) & 0xFFFFFFFFULL);
}

// Compute self-energy E_self(alpha) = ke * (alpha / sqrt(pi)) * sumQ2 (kJ/mol).
GMX5X_EW_HD GMX5X_EW_INLINE double computeSelfEnergy(const SparseEwaldParams& p)
{
    return p.ke * (p.alpha * c_invSqrtPi) * p.sumQ2;
}

// Pure host reference (FP64) for real-space + exclusions + energy-step beta split.
// coords3 has length 3*M (nm); charges has length M (e); exclPairs has length 2*numExcl (a < b);
// outForce3 has length 3*M (added to); outVir6 has length 6 (added to, GROMACS -0.5*sum r_ij (x) f_ij);
// outScratch5 receives [E_sr_alpha, E_excl_corr, E_sr_beta_unshifted, 0, E_sr_beta_shift].
inline bool evalRealSpaceAndExclHostFP64(const SparseEwaldParams& p,
                                         const double*            coords3,
                                         const double*            charges,
                                         const int*               exclPairs2,
                                         const double             box3[3],
                                         double*                  outForce3,
                                         double                   outVir6[6],
                                         double                   outScratch5[c_numScratchEner])
{
    const double minBox = std::fmin(box3[0], std::fmin(box3[1], box3[2]));
    if (0.5 * minBox <= p.rcElec)
    {
        return false;
    }
    const double invL[3] = { 1.0 / box3[0], 1.0 / box3[1], 1.0 / box3[2] };
    const double rc2     = p.rcElec * p.rcElec;
    const double rcS2    = p.rcStock * p.rcStock;

    double eSrA      = 0.0;
    double eExcl     = 0.0;
    double eSrB      = 0.0;
    double eShiftB   = 0.0;
    double vir[6]    = { 0, 0, 0, 0, 0, 0 };

    auto minImg = [&](int i, int j, double d[3]) {
        for (int k = 0; k < 3; ++k)
        {
            double dk = coords3[3 * i + k] - coords3[3 * j + k];
            dk -= box3[k] * std::round(dk * invL[k]);
            d[k] = dk;
        }
    };

    for (int i = 0; i < p.numCharged; ++i)
    {
        const double qi = charges[i];
        for (int j = i + 1; j < p.numCharged; ++j)
        {
            double d[3];
            minImg(i, j, d);
            const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (r2 <= 0.0 || r2 >= rc2)
            {
                continue;
            }
            const double r     = std::sqrt(r2);
            const double invR  = 1.0 / r;
            const double invR2 = invR * invR;
            const double kqq   = p.ke * qi * charges[j];
            const double ar    = p.alpha * r;
            const double ec    = std::erfc(ar);
            const double em    = std::exp(-ar * ar);
            const double fscal = kqq * (ec + c_twoOverSqrtPi * ar * em) * invR * invR2;

            eSrA += kqq * ec * invR;
            const double fx = fscal * d[0];
            const double fy = fscal * d[1];
            const double fz = fscal * d[2];
            outForce3[3 * i + 0] += fx;
            outForce3[3 * i + 1] += fy;
            outForce3[3 * i + 2] += fz;
            outForce3[3 * j + 0] -= fx;
            outForce3[3 * j + 1] -= fy;
            outForce3[3 * j + 2] -= fz;
            vir[0] -= 0.5 * d[0] * fx;
            vir[1] -= 0.5 * d[1] * fy;
            vir[2] -= 0.5 * d[2] * fz;
            vir[3] -= 0.5 * d[0] * fy;
            vir[4] -= 0.5 * d[0] * fz;
            vir[5] -= 0.5 * d[1] * fz;

            if (p.rcStock > 0.0 && r2 < rcS2)
            {
                eSrB += kqq * std::erfc(p.betaStock * r) * invR;
                eShiftB += kqq * p.shiftStock;
            }
        }
    }

    for (int e = 0; e < p.numExcl; ++e)
    {
        const int a = exclPairs2[2 * e + 0];
        const int b = exclPairs2[2 * e + 1];
        double    d[3];
        minImg(a, b, d);
        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (r2 <= 0.0)
        {
            continue;
        }
        const double r     = std::sqrt(r2);
        const double invR  = 1.0 / r;
        const double invR3 = invR / r2;
        const double kqq   = p.ke * charges[a] * charges[b];
        [[maybe_unused]] double eSub = 0.0;
        double                  fSub = 0.0;
        if (r2 < rc2)
        {
            // Both real-space erfc(a*r)/r and recip erf(a*r)/r included this pair -> subtract full 1/r.
            eSub = kqq * invR;
            fSub = kqq * invR3;
        }
        else
        {
            // Only recip erf(a*r)/r included this pair -> subtract erf(a*r)/r.
            const double ar = p.alpha * r;
            const double ef = std::erf(ar);
            const double em = std::exp(-ar * ar);
            eSub            = kqq * ef * invR;
            fSub            = kqq * (ef - c_twoOverSqrtPi * ar * em) * invR3;
        }
        eExcl += eSub;
        const double fx = fSub * d[0];
        const double fy = fSub * d[1];
        const double fz = fSub * d[2];
        outForce3[3 * a + 0] -= fx;
        outForce3[3 * a + 1] -= fy;
        outForce3[3 * a + 2] -= fz;
        outForce3[3 * b + 0] += fx;
        outForce3[3 * b + 1] += fy;
        outForce3[3 * b + 2] += fz;
        vir[0] += 0.5 * d[0] * fx;
        vir[1] += 0.5 * d[1] * fy;
        vir[2] += 0.5 * d[2] * fz;
        vir[3] += 0.5 * d[0] * fy;
        vir[4] += 0.5 * d[0] * fz;
        vir[5] += 0.5 * d[1] * fz;

        if (p.rcStock > 0.0 && r2 < rcS2)
        {
            eSrB -= kqq * std::erfc(p.betaStock * r) * invR;
            eShiftB -= kqq * p.shiftStock;
        }
    }

    for (int k = 0; k < 6; ++k)
    {
        outVir6[k] += vir[k];
    }
    outScratch5[0] = eSrA;
    outScratch5[1] = eExcl;
    outScratch5[2] = eSrB;
    outScratch5[3] = 0.0;
    outScratch5[4] = eShiftB;
    outScratch5[5] = 0.0;
    for (int e = 0; e < p.numExcl; ++e)
    {
        if (p.betaStock > 0.0)
        {
            const int a = exclPairs2[2 * e + 0];
            const int b = exclPairs2[2 * e + 1];
            double    d[3];
            minImg(a, b, d);
            const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (r2 > 0.0)
            {
                const double r = std::sqrt(r2);
                outScratch5[5] += p.ke * charges[a] * charges[b] * std::erf(p.betaStock * r) / r;
            }
        }
    }
    return true;
}

#ifdef __CUDACC__

// Remap compact charged-atom slot indices once per neighbor-search epoch (after list.rebuild).
__global__ void remapChargedSlotsKernel(int                      numCharged,
                                        const int* __restrict__  origOfCharged,
                                        const int* __restrict__  slotOfOrig,
                                        int* __restrict__        slotOfCharged)
{
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < numCharged)
    {
        slotOfCharged[m] = slotOfOrig[origOfCharged[m]];
    }
}

// Gather compact wrapped u32 coordinates (and optional fractional [0, 1) float4) from NativeFracU32 packedX.
// Also guards rcElec < L_min / 2 every step.
template<bool WriteFracQ>
__global__ void gatherChargedU32Kernel(int                        numCharged,
                                       const int* __restrict__    slotOfCharged,
                                       const float* __restrict__  q,
                                       const uint4* __restrict__  packedX,
                                       const double* __restrict__ box3,
                                       double                     rcElec,
                                       uint4* __restrict__        u32Q,
                                       float4* __restrict__       fracQ,
                                       int* __restrict__          failure)
{
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m == 0 && failure != nullptr)
    {
        const double minBox = fmin(box3[0], fmin(box3[1], box3[2]));
        if (!(0.5 * minBox > rcElec))
        {
            atomicOr(failure, c_failBitBoxTooSmall);
        }
    }
    if (m < numCharged)
    {
        const int   slot = __ldg(&slotOfCharged[m]);
        const uint4 p    = __ldg(&packedX[slot]);
        const float qm   = __ldg(&q[m]);
        u32Q[m]          = make_uint4(p.x, p.y, p.z, __float_as_uint(qm));
        if constexpr (WriteFracQ)
        {
            if (fracQ != nullptr)
            {
                fracQ[m] = make_float4(static_cast<float>(static_cast<double>(p.x) * c_invTwo32),
                                       static_cast<float>(static_cast<double>(p.y) * c_invTwo32),
                                       static_cast<float>(static_cast<double>(p.z) * c_invTwo32),
                                       qm);
            }
        }
    }
}

// Gather compact wrapped u32 coordinates (and optional fractional [0, 1) float4) directly from
// s.slots.x[slot].xyz using slot = slotOfOrig[origOfCharged[m]] (matches CgEwaldInput contract;
// works on both bNS and non-bNS steps, since all charged types incl. CL are OR'd into bondedTypes
// so s.slots.x is always current). When RemapSlots == false, reuses cached slotOfCharged[m]
// (safe between list rebuilds; fails closed via c_failBitNonFinite if slot < 0 sentinel).
// Hoists the 3 FP64 1.0/box divisions to threadIdx.x == 0 via shared memory; exact IEEE-754
// bit-for-bit identical arithmetic sequence to the per-thread formulation.
// Guards rcElec < L_min / 2 (bit 0x10000) and finite coordinates/box (bit 2).
template<bool WriteFracQ, bool RemapSlots = true>
__global__ void gatherChargedFromOrigSlotsKernel(int                         numCharged,
                                                 const int* __restrict__     origOfCharged,
                                                 const int* __restrict__     slotOfOrig,
                                                 const float* __restrict__   q,
                                                 const float4* __restrict__  xSlot,
                                                 const double* __restrict__  box3,
                                                 double                      rcElec,
                                                 int* __restrict__           slotOfCharged,
                                                 uint4* __restrict__         u32Q,
                                                 float4* __restrict__        fracQ,
                                                 int* __restrict__           failure)
{
    __shared__ double sInv[3];
    if (threadIdx.x == 0)
    {
        const double bx = box3[0];
        const double by = box3[1];
        const double bz = box3[2];
        if (blockIdx.x == 0 && failure != nullptr)
        {
            if (!isfinite(bx) || !isfinite(by) || !isfinite(bz) || bx <= 0.0 || by <= 0.0 || bz <= 0.0)
            {
                atomicOr(failure, c_failBitNonFinite);
            }
            else if (!(0.5 * fmin(bx, fmin(by, bz)) > rcElec))
            {
                atomicOr(failure, c_failBitBoxTooSmall);
            }
        }
        sInv[0] = (bx > 0.0) ? (1.0 / bx) : 0.0;
        sInv[1] = (by > 0.0) ? (1.0 / by) : 0.0;
        sInv[2] = (bz > 0.0) ? (1.0 / bz) : 0.0;
    }
    __syncthreads();
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m < numCharged)
    {
        const double invX = sInv[0];
        const double invY = sInv[1];
        const double invZ = sInv[2];
        int          slot;
        if constexpr (RemapSlots)
        {
            slot             = __ldg(&slotOfOrig[__ldg(&origOfCharged[m])]);
            slotOfCharged[m] = slot;
        }
        else
        {
            (void)origOfCharged;
            (void)slotOfOrig;
            slot = __ldg(&slotOfCharged[m]);
            if (slot < 0)
            {
                if (failure != nullptr)
                {
                    atomicOr(failure, c_failBitNonFinite);
                }
                return;
            }
        }
        const float4 xi   = __ldg(&xSlot[slot]);
        const float  qm   = __ldg(&q[m]);
        if ((!isfinite(xi.x) || !isfinite(xi.y) || !isfinite(xi.z) || !isfinite(qm)) && failure != nullptr)
        {
            atomicOr(failure, c_failBitNonFinite);
        }
        const uint32_t ux = coordToU32(static_cast<double>(xi.x), invX);
        const uint32_t uy = coordToU32(static_cast<double>(xi.y), invY);
        const uint32_t uz = coordToU32(static_cast<double>(xi.z), invZ);
        u32Q[m]           = make_uint4(ux, uy, uz, __float_as_uint(qm));
        if constexpr (WriteFracQ)
        {
            if (fracQ != nullptr)
            {
                fracQ[m] = make_float4(static_cast<float>(static_cast<double>(ux) * c_invTwo32),
                                       static_cast<float>(static_cast<double>(uy) * c_invTwo32),
                                       static_cast<float>(static_cast<double>(uz) * c_invTwo32),
                                       qm);
            }
        }
    }
}

// Gather compact wrapped u32 coordinates (and optional fractional [0, 1) float4) from Cartesian xSlot.
// Used on bNS steps (before packedX is packed) or on non-NativeFracU32 fallback paths.
template<bool WriteFracQ>
__global__ void gatherChargedFloat4Kernel(int                         numCharged,
                                          const int* __restrict__     slotOfCharged,
                                          const float* __restrict__   q,
                                          const float4* __restrict__  xSlot,
                                          const double* __restrict__  box3,
                                          double                      rcElec,
                                          uint4* __restrict__         u32Q,
                                          float4* __restrict__        fracQ,
                                          int* __restrict__           failure)
{
    const double bx = box3[0];
    const double by = box3[1];
    const double bz = box3[2];
    const int    m  = blockIdx.x * blockDim.x + threadIdx.x;
    if (m == 0 && failure != nullptr)
    {
        const double minBox = fmin(bx, fmin(by, bz));
        if (!(0.5 * minBox > rcElec))
        {
            atomicOr(failure, c_failBitBoxTooSmall);
        }
    }
    if (m < numCharged)
    {
        const double   invX = 1.0 / bx;
        const double   invY = 1.0 / by;
        const double   invZ = 1.0 / bz;
        const int      slot = __ldg(&slotOfCharged[m]);
        const float4   xi   = __ldg(&xSlot[slot]);
        const float    qm   = __ldg(&q[m]);
        const uint32_t ux   = coordToU32(static_cast<double>(xi.x), invX);
        const uint32_t uy   = coordToU32(static_cast<double>(xi.y), invY);
        const uint32_t uz   = coordToU32(static_cast<double>(xi.z), invZ);
        u32Q[m]             = make_uint4(ux, uy, uz, __float_as_uint(qm));
        if constexpr (WriteFracQ)
        {
            if (fracQ != nullptr)
            {
                fracQ[m] = make_float4(static_cast<float>(static_cast<double>(ux) * c_invTwo32),
                                       static_cast<float>(static_cast<double>(uy) * c_invTwo32),
                                       static_cast<float>(static_cast<double>(uz) * c_invTwo32),
                                       qm);
            }
        }
    }
}

// 2D-tiled M x M sparse-charge Ewald real-space kernel.
// Launch with blockDim = (32, 4) (128 threads), gridDim = ((M + 31) / 32, splitJ).
// Visits all (i, j) with i != j and r < rcElec using single-instruction u32 minimum-image PBC.
// Reduces forces across ty = 0..3 in shared memory -> 1 atomicAdd per atom i per splitJ block.
// If WriteCompactF == true, accumulates into fOut[i]; else scatters into fOut[slotOfCharged[i]].
template<bool CalcVir, bool TraceOnly, bool CalcEner, bool SplitBetaEnergy, bool WriteCompactF>
__launch_bounds__(128) __global__ void ewaldRealSpaceKernel(SparseEwaldParams           p,
                                                            const uint4* __restrict__   u32Q,
                                                            const int* __restrict__     slotOfCharged,
                                                            const double* __restrict__  box3,
                                                            float4* __restrict__        fOut,
                                                            double* __restrict__        forceVir6,
                                                            double* __restrict__        scratchEner,
                                                            int* __restrict__           failure)
{
    static_assert(!SplitBetaEnergy || CalcEner, "SplitBetaEnergy requires CalcEner");
    constexpr int kTileJ = 128;

    const int tx = static_cast<int>(threadIdx.x); // 0..31 -> i index within tile
    const int ty = static_cast<int>(threadIdx.y); // 0..3  -> j stride
    const int i  = static_cast<int>(blockIdx.x) * 32 + tx;

    const float sx    = static_cast<float>(box3[0] * c_invTwo32);
    const float sy    = static_cast<float>(box3[1] * c_invTwo32);
    const float sz    = static_cast<float>(box3[2] * c_invTwo32);
    const float rc2   = static_cast<float>(p.rcElec * p.rcElec);
    const float alpha = static_cast<float>(p.alpha);
    const float ke    = static_cast<float>(p.ke);
    const float rcS2  = static_cast<float>(p.rcStock * p.rcStock);
    const float betaS = static_cast<float>(p.betaStock);
    const float shS   = static_cast<float>(p.shiftStock);

    const int splitJ = static_cast<int>(gridDim.y);
    const int chunk  = (p.numCharged + splitJ - 1) / splitJ;
    const int jBegin = static_cast<int>(blockIdx.y) * chunk;
    const int jEnd   = (jBegin + chunk < p.numCharged) ? (jBegin + chunk) : p.numCharged;

    uint4 pi    = make_uint4(0U, 0U, 0U, 0U);
    float keQi  = 0.0f;
    const bool validI = (i < p.numCharged);
    if (validI)
    {
        pi   = __ldg(&u32Q[i]);
        keQi = ke * __uint_as_float(pi.w);
    }

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    [[maybe_unused]] double eSrA = 0.0, eSrB = 0.0, eShiftB = 0.0;
    [[maybe_unused]] double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;

    __shared__ uint4 sJ[kTileJ];

    const int tid = ty * 32 + tx;
    for (int jb = jBegin; jb < jEnd; jb += kTileJ)
    {
        const int jLoad = jb + tid;
        if (jLoad < jEnd)
        {
            sJ[tid] = __ldg(&u32Q[jLoad]);
        }
        __syncthreads();

        const int tileLen = (jb + kTileJ < jEnd) ? kTileJ : (jEnd - jb);
        if (validI)
        {
            for (int k = ty; k < tileLen; k += 4)
            {
                const int j = jb + k;
                if (j == i)
                {
                    continue;
                }
                const uint4 pj = sJ[k];
                const float dx = static_cast<float>(static_cast<int32_t>(pi.x - pj.x)) * sx;
                const float dy = static_cast<float>(static_cast<int32_t>(pi.y - pj.y)) * sy;
                const float dz = static_cast<float>(static_cast<int32_t>(pi.z - pj.z)) * sz;
                const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                if (r2 >= rc2)
                {
                    continue;
                }
                if (r2 <= 0.0f)
                {
                    if (failure != nullptr)
                    {
                        atomicOr(failure, c_failBitNonFinite);
                    }
                    continue;
                }
                const float invR  = rsqrtf(r2);
                const float invR2 = invR * invR;
                const float r     = r2 * invR;
                const float ar    = alpha * r;
                float       ec, ff;
                evalErfcAndForceFactorF32(ar, ec, ff);
                const float kqq   = keQi * __uint_as_float(pj.w);
                const float fscal = kqq * ff * invR * invR2;
                const float dfx   = fscal * dx;
                const float dfy   = fscal * dy;
                const float dfz   = fscal * dz;
                fx += dfx;
                fy += dfy;
                fz += dfz;

                if constexpr (CalcEner)
                {
                    // Factor 0.5 because both (i, j) and (j, i) are evaluated.
                    eSrA += 0.5 * static_cast<double>(kqq * ec * invR);
                }
                if constexpr (SplitBetaEnergy)
                {
                    if (rcS2 > 0.0f && r2 < rcS2)
                    {
                        const double ecB = erfc(static_cast<double>(betaS) * static_cast<double>(r));
                        const double dkq = static_cast<double>(kqq);
                        eSrB += 0.5 * dkq * ecB * static_cast<double>(invR);
                        eShiftB += 0.5 * dkq * static_cast<double>(shS);
                    }
                }
                if constexpr (CalcVir)
                {
                    // GROMACS virial: -0.5 * sum_{i<j} r_ij (x) f_ij = -0.25 * sum_{i!=j} r_ij (x) f_ij.
                    if constexpr (TraceOnly)
                    {
                        v0 -= 0.25 * static_cast<double>(fscal * r2);
                    }
                    else
                    {
                        const double ddx = static_cast<double>(dx);
                        const double ddy = static_cast<double>(dy);
                        const double ddz = static_cast<double>(dz);
                        v0 -= 0.25 * ddx * static_cast<double>(dfx);
                        v1 -= 0.25 * ddy * static_cast<double>(dfy);
                        v2 -= 0.25 * ddz * static_cast<double>(dfz);
                        v3 -= 0.25 * ddx * static_cast<double>(dfy);
                        v4 -= 0.25 * ddx * static_cast<double>(dfz);
                        v5 -= 0.25 * ddy * static_cast<double>(dfz);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Reduce forces across ty = 0..3 -> single atomicAdd per atom i per splitJ block.
    __shared__ float3 sF[4][32];
    sF[ty][tx] = make_float3(fx, fy, fz);
    __syncthreads();
    if (ty == 0 && validI)
    {
        const float3 f1  = sF[1][tx];
        const float3 f2  = sF[2][tx];
        const float3 f3  = sF[3][tx];
        const float  sfx = (fx + f1.x) + (f2.x + f3.x);
        const float  sfy = (fy + f1.y) + (f2.y + f3.y);
        const float  sfz = (fz + f1.z) + (f2.z + f3.z);
        const int    dst = WriteCompactF ? i : __ldg(&slotOfCharged[i]);
        if ((!isfinite(sfx) || !isfinite(sfy) || !isfinite(sfz)) && failure != nullptr)
        {
            atomicOr(failure, c_failBitNonFinite);
        }
        atomicAdd(&fOut[dst].x, sfx);
        atomicAdd(&fOut[dst].y, sfy);
        atomicAdd(&fOut[dst].z, sfz);
    }

    if constexpr (CalcEner || CalcVir)
    {
        auto warpSumD = [](double v) {
            for (int off = 16; off > 0; off >>= 1)
            {
                v += __shfl_down_sync(0xFFFFFFFFU, v, off);
            }
            return v;
        };
        if constexpr (CalcEner)
        {
            eSrA = warpSumD(eSrA);
            if constexpr (SplitBetaEnergy)
            {
                eSrB    = warpSumD(eSrB);
                eShiftB = warpSumD(eShiftB);
            }
            if (tx == 0 && scratchEner != nullptr)
            {
                atomicAdd(&scratchEner[0], eSrA);
                if constexpr (SplitBetaEnergy)
                {
                    atomicAdd(&scratchEner[2], eSrB);
                    atomicAdd(&scratchEner[4], eShiftB);
                }
            }
        }
        if constexpr (CalcVir)
        {
            v0 = warpSumD(v0);
            if constexpr (TraceOnly)
            {
                if (tx == 0 && forceVir6 != nullptr)
                {
                    atomicAdd(&forceVir6[0], v0);
                }
            }
            else
            {
                v1 = warpSumD(v1);
                v2 = warpSumD(v2);
                v3 = warpSumD(v3);
                v4 = warpSumD(v4);
                v5 = warpSumD(v5);
                if (tx == 0 && forceVir6 != nullptr)
                {
                    atomicAdd(&forceVir6[0], v0);
                    atomicAdd(&forceVir6[1], v1);
                    atomicAdd(&forceVir6[2], v2);
                    atomicAdd(&forceVir6[3], v3);
                    atomicAdd(&forceVir6[4], v4);
                    atomicAdd(&forceVir6[5], v5);
                }
            }
        }
    }
    (void)rcS2;
    (void)betaS;
    (void)shS;
}

// Symmetric-CSR exclusion kernel matching CgEwaldInput::exclStart / exclAtoms.
// Launch with 1 thread per compact charge a in [0, M); processes each undirected pair (a < b) once.
// Caller skips launch when nExcl == 0 || exclAtoms == nullptr.
template<bool CalcVir, bool TraceOnly, bool CalcEner, bool SplitBetaEnergy, bool WriteCompactF>
__global__ void ewaldExclusionsCsrKernel(SparseEwaldParams           p,
                                         const int* __restrict__     exclStart,
                                         const int* __restrict__     exclAtoms,
                                         const uint4* __restrict__   u32Q,
                                         const int* __restrict__     slotOfCharged,
                                         const double* __restrict__  box3,
                                         float4* __restrict__        fOut,
                                         double* __restrict__        forceVir6,
                                         double* __restrict__        scratchEner,
                                         int* __restrict__           failure)
{
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= p.numCharged)
    {
        return;
    }
    const int   beg = exclStart[a];
    const int   end = exclStart[a + 1];
    if (beg >= end)
    {
        return;
    }
    const uint4  pa  = u32Q[a];
    const double qa  = static_cast<double>(__uint_as_float(pa.w));
    const double sx  = box3[0] * c_invTwo32;
    const double sy  = box3[1] * c_invTwo32;
    const double sz  = box3[2] * c_invTwo32;
    const double rc2 = p.rcElec * p.rcElec;
    const int    dstA = WriteCompactF ? a : slotOfCharged[a];
    for (int k = beg; k < end; ++k)
    {
        const int b = exclAtoms[k];
        if (b <= a || b >= p.numCharged)
        {
            continue;
        }
        const uint4  pb = u32Q[b];
        const double dx = static_cast<double>(static_cast<int32_t>(pa.x - pb.x)) * sx;
        const double dy = static_cast<double>(static_cast<int32_t>(pa.y - pb.y)) * sy;
        const double dz = static_cast<double>(static_cast<int32_t>(pa.z - pb.z)) * sz;
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (!(r2 > 0.0))
        {
            if (failure != nullptr) atomicOr(failure, c_failBitNonFinite);
            continue;
        }
        const double r     = sqrt(r2);
        const double invR  = 1.0 / r;
        const double invR3 = invR / r2;
        const double kqq   = p.ke * qa * static_cast<double>(__uint_as_float(pb.w));
        [[maybe_unused]] double eSub = 0.0;
        double                  fSub = 0.0;
        if (r2 < rc2)
        {
            eSub = kqq * invR;
            fSub = kqq * invR3;
        }
        else
        {
            const double ar = p.alpha * r;
            const double ef = erf(ar);
            const double em = exp(-ar * ar);
            eSub            = kqq * ef * invR;
            fSub            = kqq * (ef - c_twoOverSqrtPi * ar * em) * invR3;
        }
        const float fx   = static_cast<float>(fSub * dx);
        const float fy   = static_cast<float>(fSub * dy);
        const float fz   = static_cast<float>(fSub * dz);
        const int   dstB = WriteCompactF ? b : slotOfCharged[b];
        atomicAdd(&fOut[dstA].x, -fx);
        atomicAdd(&fOut[dstA].y, -fy);
        atomicAdd(&fOut[dstA].z, -fz);
        atomicAdd(&fOut[dstB].x, fx);
        atomicAdd(&fOut[dstB].y, fy);
        atomicAdd(&fOut[dstB].z, fz);
        if constexpr (CalcEner)
        {
            if (scratchEner != nullptr)
            {
                atomicAdd(&scratchEner[1], eSub);
                if constexpr (SplitBetaEnergy)
                {
                    if (p.betaStock > 0.0)
                    {
                        atomicAdd(&scratchEner[5], kqq * erf(p.betaStock * r) * invR);
                    }
                    if (p.rcStock > 0.0 && r2 < p.rcStock * p.rcStock)
                    {
                        atomicAdd(&scratchEner[2], -kqq * erfc(p.betaStock * r) * invR);
                        atomicAdd(&scratchEner[4], -kqq * p.shiftStock);
                    }
                }
            }
        }
        if constexpr (CalcVir)
        {
            if (forceVir6 != nullptr)
            {
                if constexpr (TraceOnly)
                {
                    atomicAdd(&forceVir6[0], 0.5 * fSub * r2);
                }
                else
                {
                    atomicAdd(&forceVir6[0], 0.5 * dx * fSub * dx);
                    atomicAdd(&forceVir6[1], 0.5 * dy * fSub * dy);
                    atomicAdd(&forceVir6[2], 0.5 * dz * fSub * dz);
                    atomicAdd(&forceVir6[3], 0.5 * dx * fSub * dy);
                    atomicAdd(&forceVir6[4], 0.5 * dx * fSub * dz);
                    atomicAdd(&forceVir6[5], 0.5 * dy * fSub * dz);
                }
            }
        }
    }
}

// Subtract excluded charged pairs (a < b, from TPR nrexcl) that were included in both
// ewaldRealSpaceKernel (erfc(a*r)/r when r < rcElec) and reciprocal space (erf(a*r)/r).
// Uses FP64 because numExcl is tiny (0 on SURF762, typically <= M on general ionic topologies).
template<bool CalcVir, bool TraceOnly, bool CalcEner, bool SplitBetaEnergy, bool WriteCompactF>
__global__ void ewaldExclusionsKernel(SparseEwaldParams           p,
                                      const int2* __restrict__    exclPairs,
                                      const uint4* __restrict__   u32Q,
                                      const int* __restrict__     slotOfCharged,
                                      const double* __restrict__  box3,
                                      float4* __restrict__        fOut,
                                      double* __restrict__        forceVir6,
                                      double* __restrict__        scratchEner)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= p.numExcl)
    {
        return;
    }
    const int2   pair = exclPairs[e];
    const uint4  pa   = u32Q[pair.x];
    const uint4  pb   = u32Q[pair.y];
    const double dx   = static_cast<double>(static_cast<int32_t>(pa.x - pb.x)) * (box3[0] * c_invTwo32);
    const double dy   = static_cast<double>(static_cast<int32_t>(pa.y - pb.y)) * (box3[1] * c_invTwo32);
    const double dz   = static_cast<double>(static_cast<int32_t>(pa.z - pb.z)) * (box3[2] * c_invTwo32);
    const double r2   = dx * dx + dy * dy + dz * dz;
    if (r2 <= 0.0)
    {
        return;
    }
    const double r     = sqrt(r2);
    const double invR  = 1.0 / r;
    const double invR3 = invR / r2;
    const double kqq   = p.ke * static_cast<double>(__uint_as_float(pa.w))
                       * static_cast<double>(__uint_as_float(pb.w));
    const double rc2   = p.rcElec * p.rcElec;
    [[maybe_unused]] double eSub = 0.0;
    double                  fSub = 0.0;
    if (r2 < rc2)
    {
        eSub = kqq * invR;
        fSub = kqq * invR3;
    }
    else
    {
        const double ar = p.alpha * r;
        const double ef = erf(ar);
        const double em = exp(-ar * ar);
        eSub            = kqq * ef * invR;
        fSub            = kqq * (ef - c_twoOverSqrtPi * ar * em) * invR3;
    }
    const float fx   = static_cast<float>(fSub * dx);
    const float fy   = static_cast<float>(fSub * dy);
    const float fz   = static_cast<float>(fSub * dz);
    const int   dstA = WriteCompactF ? pair.x : slotOfCharged[pair.x];
    const int   dstB = WriteCompactF ? pair.y : slotOfCharged[pair.y];
    atomicAdd(&fOut[dstA].x, -fx);
    atomicAdd(&fOut[dstA].y, -fy);
    atomicAdd(&fOut[dstA].z, -fz);
    atomicAdd(&fOut[dstB].x, fx);
    atomicAdd(&fOut[dstB].y, fy);
    atomicAdd(&fOut[dstB].z, fz);

    if constexpr (CalcEner)
    {
        if (scratchEner != nullptr)
        {
            atomicAdd(&scratchEner[1], eSub);
            if constexpr (SplitBetaEnergy)
            {
                if (p.betaStock > 0.0)
                {
                    atomicAdd(&scratchEner[5], kqq * erf(p.betaStock * r) * invR);
                }
                if (p.rcStock > 0.0 && r2 < p.rcStock * p.rcStock)
                {
                    atomicAdd(&scratchEner[2], -kqq * erfc(p.betaStock * r) * invR);
                    atomicAdd(&scratchEner[4], -kqq * p.shiftStock);
                }
            }
        }
    }
    if constexpr (CalcVir)
    {
        if (forceVir6 != nullptr)
        {
            if constexpr (TraceOnly)
            {
                atomicAdd(&forceVir6[0], 0.5 * fSub * r2);
            }
            else
            {
                atomicAdd(&forceVir6[0], 0.5 * dx * fSub * dx);
                atomicAdd(&forceVir6[1], 0.5 * dy * fSub * dy);
                atomicAdd(&forceVir6[2], 0.5 * dz * fSub * dz);
                atomicAdd(&forceVir6[3], 0.5 * dx * fSub * dy);
                atomicAdd(&forceVir6[4], 0.5 * dx * fSub * dz);
                atomicAdd(&forceVir6[5], 0.5 * dy * fSub * dz);
            }
        }
    }
}

// Optional helper when real/recip accumulated into compact fCharged[0..M-1]:
// scatters into fSlot[slotOfCharged[m]] and zeroes fCharged[m] in one pass.
__global__ void scatterAndZeroChargedForcesKernel(int                     numCharged,
                                                  const int* __restrict__ slotOfCharged,
                                                  float4* __restrict__    fCharged,
                                                  float4* __restrict__    fSlot)
{
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < numCharged)
    {
        const float4 fm  = fCharged[m];
        const int    dst = __ldg(&slotOfCharged[m]);
        atomicAdd(&fSlot[dst].x, fm.x);
        atomicAdd(&fSlot[dst].y, fm.y);
        atomicAdd(&fSlot[dst].z, fm.z);
        fCharged[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// 1-thread finalize kernel invoked ONLY on CalcEner steps after both real-space (incl. excl)
// and reciprocal-space kernels complete, and before coupling records RawEnergySample.
// Writes Coulomb (SR) into potTerms6[1] and Coul. recip. into potTerms6[6] via atomicAdd
// (never clears s.potTerms6; only clears internal scratchEner[0..5] for the next energy step).
template<bool SplitBetaEnergy>
__global__ void finalizeSparseEwaldEnergyKernel(SparseEwaldParams    p,
                                                double* __restrict__ scratchEner,
                                                double* __restrict__ potTerms6,
                                                int* __restrict__    failure)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        const double eSrA      = scratchEner[0];
        const double eExcl     = scratchEner[1];
        const double eSrB      = scratchEner[2];
        const double eRecRaw   = scratchEner[3];
        const double eShiftB   = scratchEner[4];
        const double eExclErfB = scratchEner[5];
        const double eSelfA    = computeSelfEnergy(p);
        const double eTot      = eSrA + eRecRaw - eSelfA - eExcl;
        double       coulSr    = 0.0;
        double       coulRec   = 0.0;
        if constexpr (SplitBetaEnergy)
        {
            // GROMACS CUDA PME places -E_self(beta) - E_excl_erf(beta) inside Coulomb (SR)
            // (so Coul. recip. is the pure positive E_recip_raw(beta)).
            // Sum coulSr + coulRec == eTot - eShiftB (includes original Potential-shift).
            const double eSelfB = p.ke * (p.betaStock * c_invSqrtPi) * p.sumQ2;
            const double eCorrB = eSelfB + eExclErfB;
            coulSr              = eSrB - eShiftB - eCorrB;
            coulRec             = eTot - (eSrB - eCorrB);
        }
        else
        {
            coulSr  = eSrA - eSelfA;
            coulRec = eRecRaw - eExcl;
        }
        if ((!isfinite(coulSr) || !isfinite(coulRec)) && failure != nullptr)
        {
            atomicOr(failure, c_failBitNonFinite);
        }
        if (potTerms6 != nullptr)
        {
            atomicAdd(&potTerms6[1], coulSr);
            atomicAdd(&potTerms6[6], coulRec);
        }
        for (int k = 0; k < c_numScratchEner; ++k)
        {
            scratchEner[k] = 0.0;
        }
    }
}

#endif // __CUDACC__

} // namespace ewald
} // namespace gmx5x

#undef GMX5X_EW_HD
#undef GMX5X_EW_D
#undef GMX5X_EW_INLINE

#endif // GMX5X_NEON_SPARSE_EWALD_CUH
