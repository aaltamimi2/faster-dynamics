// GPU-resident V-rescale, C-rescale, Stop-CM, Ekin/Pressure reduction, and
// FP64 online energy ring buffer matching GROMACS v2026.4 (6c69f720aa).
//
// Dual host/device header:
//   - Compiles cleanly as pure C++17 (no CUDA toolkit required) for unit tests.
//   - Compiles with nvcc (__CUDACC__) exposing CUDA kernels and __device__ helpers
//     usable inside both multi-step CUDA graphs and persistent cooperative kernels.
//
// Zero host-device synchronization required between nstenergy / nstxout-compressed
// flushes, even when nstpcouple = 5 (System B) or nsttcouple = 10 (System A & B).
//
// Author: NEON (gmx5x-triad:0.0), 2026-12-17.
// Owner lock in BOARD.md: src/neon_coupling_kernels.cuh

#ifndef GMX5X_NEON_COUPLING_KERNELS_CUH
#define GMX5X_NEON_COUPLING_KERNELS_CUH

#include <cfloat>
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#    define GMX5X_HD __host__ __device__
#    define GMX5X_INLINE __forceinline__
#else
#    define GMX5X_HD
#    define GMX5X_INLINE inline
#endif

namespace gmx5x
{

// Exact CODATA 2018 constants from GROMACS v2026.4 api/legacy/include/gromacs/math/units.h
constexpr double c_kilo      = 1e3;
constexpr double c_nano      = 1e-9;
constexpr double c_pico      = 1e-12;
constexpr double c_amu       = 1.66053906660e-27;
constexpr double c_boltzmann = 1.380649e-23;
constexpr double c_avogadro  = 6.02214076e23;
constexpr double c_boltz     = (c_boltzmann * c_avogadro) / c_kilo; // kJ/(mol K)
constexpr double c_barMd     = (1e5 * c_nano * c_pico * c_pico / c_amu);
constexpr double c_presfac   = 1.0 / c_barMd; // bar / (kJ/(mol nm^3))

constexpr int c_maxTcGroups = 8;

// Matches gmx::RandomDomain in src/gromacs/random/seed.h
enum RandomDomainId : uint64_t
{
    kDomainOther      = 0x00000000ULL,
    kDomainThermostat = 0x00005000ULL,
    kDomainBarostat   = 0x00006000ULL
};

enum class PCoupleType : int
{
    None          = 0,
    Isotropic     = 1,
    SemiIsotropic = 2
};

// Kinetic-energy reduction width for fused L2 coupling kernels.
// Use Full6 whenever StepFlags::needFullEkinTensor is true (step or step+1 outputs/records
// energies/checkpoints, or first/last step). On intermediate non-energy coupling steps,
// Diag3 (isotropic/semiisotropic) or Trace1 (MaxTcGroups==1, isotropic) cuts FP64 warp/L2
// reduction traffic by 2x-6x with zero physics difference (off-diagonals are unused).
enum class EkinReduceMode : int
{
    Full6  = 0,
    Diag3  = 1,
    Trace1 = 2
};

GMX5X_HD GMX5X_INLINE double fastRsqrtDouble(double x)
{
#ifdef __CUDA_ARCH__
    return rsqrt(x);
#else
    return 1.0 / sqrt(x);
#endif
}

// Exact to < 1 ULP FP64 for |x| < 0.01 (|x|^7 / 5040 < 2e-18); falls back to exp(x) otherwise.
GMX5X_HD GMX5X_INLINE double fastExpSmallDouble(double x)
{
    if (fabs(x) < 0.01)
    {
        return 1.0
               + x
                         * (1.0
                            + x
                                      * (0.5
                                         + x
                                                   * ((1.0 / 6.0)
                                                      + x
                                                                * ((1.0 / 24.0)
                                                                   + x * ((1.0 / 120.0) + x * (1.0 / 720.0))))));
    }
    return exp(x);
}

// -----------------------------------------------------------------------------
// 1. Exact GROMACS v2026.4 ThreeFry2x64<InternalCounterBits> (20 rounds)
//    Matches src/gromacs/random/threefry.h bit-for-bit.
// -----------------------------------------------------------------------------
template<unsigned int N>
struct StaticLog2
{
    static constexpr unsigned int value = StaticLog2<N / 2>::value + 1;
};
template<>
struct StaticLog2<1>
{
    static constexpr unsigned int value = 0;
};
template<>
struct StaticLog2<0>
{
    static constexpr unsigned int value = 0;
};

GMX5X_HD GMX5X_INLINE uint64_t rotLeft64(uint64_t x, unsigned int s)
{
    return (x << s) | (x >> (64U - s));
}

template<unsigned int InternalCounterBits = 64>
struct ThreeFry2x64
{
    uint64_t key0;
    uint64_t key1;
    uint64_t ctr0;
    uint64_t ctr1;
    uint64_t blk0;
    uint64_t blk1;
    int      idx;

    static_assert(InternalCounterBits <= 64, "InternalCounterBits > 64 not needed here");

    static constexpr unsigned int kBitsForInternalCount =
            (InternalCounterBits > 0) ? (StaticLog2<InternalCounterBits>::value + 1U) : 0U;

    GMX5X_HD GMX5X_INLINE ThreeFry2x64(uint64_t seed0 = 0, uint64_t seed1 = 0)
    {
        seed(seed0, seed1);
    }

    GMX5X_HD GMX5X_INLINE void seed(uint64_t s0, uint64_t s1)
    {
        key0 = s0;
        if constexpr (InternalCounterBits > 0)
        {
            constexpr unsigned int shift = 64U - kBitsForInternalCount;
            constexpr uint64_t     mask  = (shift < 64U) ? ((1ULL << shift) - 1ULL) : ~0ULL;
            key1 = (s1 & mask) | (static_cast<uint64_t>(InternalCounterBits - 1U) << shift);
        }
        else
        {
            key1 = s1;
        }
        restart(0, 0);
    }

    GMX5X_HD GMX5X_INLINE void generateBlock()
    {
        uint64_t       x0  = ctr0;
        uint64_t       x1  = ctr1;
        const uint64_t ks0 = key0;
        const uint64_t ks1 = key1;
        const uint64_t ks2 = 0x1bd11bdaa9fc1a22ULL ^ ks0 ^ ks1;

        x0 += ks0;
        x1 += ks1;

        // 20 rounds (ThreeFry-2x64-20), identical to threefry.h
        x0 += x1; x1 = rotLeft64(x1, 16); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 42); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 12); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 31); x1 ^= x0;
        x0 += ks1; x1 += ks2 + 1ULL;

        x0 += x1; x1 = rotLeft64(x1, 16); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 32); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 24); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 21); x1 ^= x0;
        x0 += ks2; x1 += ks0 + 2ULL;

        x0 += x1; x1 = rotLeft64(x1, 16); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 42); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 12); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 31); x1 ^= x0;
        x0 += ks0; x1 += ks1 + 3ULL;

        x0 += x1; x1 = rotLeft64(x1, 16); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 32); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 24); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 21); x1 ^= x0;
        x0 += ks1; x1 += ks2 + 4ULL;

        x0 += x1; x1 = rotLeft64(x1, 16); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 42); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 12); x1 ^= x0;
        x0 += x1; x1 = rotLeft64(x1, 31); x1 ^= x0;
        x0 += ks2; x1 += ks0 + 5ULL;

        blk0 = x0;
        blk1 = x1;
    }

    GMX5X_HD GMX5X_INLINE void restart(uint64_t c0, uint64_t c1 = 0)
    {
        ctr0 = c0;
        if constexpr (InternalCounterBits == 64)
        {
            ctr1 = 0;
        }
        else if constexpr (InternalCounterBits > 0)
        {
            constexpr unsigned int shift = 64U - InternalCounterBits;
            ctr1                         = c1 & ((1ULL << shift) - 1ULL);
        }
        else
        {
            ctr1 = c1;
        }
        generateBlock();
        idx = 0;
    }

    GMX5X_HD GMX5X_INLINE uint64_t operator()()
    {
        if (idx >= 2)
        {
            if constexpr (InternalCounterBits == 64)
            {
                ctr1 += 1ULL;
            }
            else if constexpr (InternalCounterBits > 0)
            {
                constexpr uint64_t one = 1ULL << (64U - InternalCounterBits);
                ctr1 += one;
            }
            generateBlock();
            idx = 0;
        }
        return (idx++ == 0) ? blk0 : blk1;
    }
};

// Matches gmx::generateCanonical<RealType, digits> (exact 2^64 denominator)
template<typename Real, typename Rng>
GMX5X_HD GMX5X_INLINE Real generateCanonical(Rng& g)
{
    // Both float and double represent 2^64 = 18446744073709551616.0 exactly.
    constexpr Real kTwo64 = static_cast<Real>(18446744073709551616.0);
    Real           r      = static_cast<Real>(g()) / kTwo64;
    if (r == Real(1))
    {
        r = Real(0);
    }
    return r;
}

template<typename Real, typename Rng>
GMX5X_HD GMX5X_INLINE Real uniformReal(Rng& g, Real a, Real b)
{
    return (b - a) * generateCanonical<Real>(g) + a;
}

template<typename Real>
struct NormalDist
{
    bool hot   = false;
    Real saved = Real(0);

    template<typename Rng>
    GMX5X_HD GMX5X_INLINE Real operator()(Rng& g)
    {
        if (hot)
        {
            hot = false;
            return saved;
        }
        Real u, v, s;
        do
        {
            u = uniformReal<Real>(g, Real(-1), Real(1));
            v = uniformReal<Real>(g, Real(-1), Real(1));
            s = u * u + v * v;
        } while (s > Real(1) || s == Real(0));

        // Matches gmx::NormalDistribution: double intermediate sqrt(-2.0 * log(s) / s)
        s     = static_cast<Real>(sqrt(-2.0 * log(static_cast<double>(s)) / static_cast<double>(s)));
        saved = v * s;
        hot   = true;
        return u * s;
    }
};

template<typename Real>
GMX5X_HD GMX5X_INLINE Real realMinPositive();
template<>
GMX5X_HD GMX5X_INLINE float realMinPositive<float>()
{
    return FLT_MIN;
}
template<>
GMX5X_HD GMX5X_INLINE double realMinPositive<double>()
{
    return DBL_MIN;
}

// Non-recursive Marsaglia-Tsang for alpha > 1 (avoids CUDA dynamic stack warning)
template<typename Real, typename Rng>
GMX5X_HD GMX5X_INLINE Real gammaSampleGt1(Rng& g, Real alpha, Real theta)
{
    const Real       uMin = realMinPositive<Real>();
    NormalDist<Real> norm;
    for (;;)
    {
        const Real d = alpha - Real(1) / Real(3);
        const Real c = Real(1) / Real(3) * (Real(1) / static_cast<Real>(sqrt(static_cast<double>(d))));
        Real       x, v;
        do
        {
            x = norm(g);
            v = Real(1) + c * x;
        } while (v <= Real(0));
        v            = v * v * v;
        const Real u = uniformReal<Real>(g, uMin, Real(1));
        const Real y = x * x;
        if (u < Real(1) - Real(0.0331) * y * y)
        {
            return d * v * theta;
        }
        if (static_cast<Real>(log(static_cast<double>(u)))
            < Real(0.5) * y + d * (Real(1) - v + static_cast<Real>(log(static_cast<double>(v)))))
        {
            return d * v * theta;
        }
    }
}

// Matches gmx::GammaDistribution<Real> (Marsaglia-Tsang for alpha > 1, Ahrens-Dieter for alpha < 1)
template<typename Real, typename Rng>
GMX5X_HD GMX5X_INLINE Real gammaSample(Rng& g, Real alpha, Real theta)
{
    if (alpha == Real(1))
    {
        const Real r = generateCanonical<Real>(g);
        return static_cast<Real>(-log(static_cast<double>(Real(1) - r))) * theta;
    }
    if (alpha > Real(1))
    {
        return gammaSampleGt1<Real>(g, alpha, theta);
    }
    const Real x = gammaSampleGt1<Real>(g, alpha + Real(1), theta);
    const Real u = uniformReal<Real>(g, realMinPositive<Real>(), Real(1));
    return x * static_cast<Real>(pow(static_cast<double>(u), static_cast<double>(Real(1) / alpha)));
}

// -----------------------------------------------------------------------------
// 2. Coupling Parameters & Device-Resident State
// -----------------------------------------------------------------------------
struct CouplingParams
{
    // Thermostat (V-rescale)
    int     ngtc                     = 1;
    int     nsttcouple               = 10;
    double  dt                       = 0.02;
    double  nrdf[c_maxTcGroups]      = { 0 };
    double  refT[c_maxTcGroups]      = { 0 };
    double  tauT[c_maxTcGroups]      = { -1 }; // < 0 disables group
    int64_t ldSeed                   = 0;

    // Barostat (C-rescale, orthorhombic box)
    PCoupleType pcoupleType          = PCoupleType::None;
    int         nstpcouple           = 10;
    double      tauP                 = 4.0;
    double      ensembleRefT         = 300.0;
    double      refP[3]              = { 1.0, 1.0, 1.0 }; // bar
    double      compress[3]          = { 3e-4, 3e-4, 3e-4 }; // 1/bar

    // COM removal & global comm
    int    nstcomm                   = 100;
    int    nstcalcenergy             = 100;
    int    nstenergy                 = 5000;
    bool   stopCmLinear              = true;
};

struct CouplingState
{
    // Diagonal + full symmetric half-step kinetic energy tensors (kJ/mol)
    // Layout: [g][0..2] = (xx, yy, zz), [g][3..5] = (xy, xz, yz)
    double ekinh[c_maxTcGroups][6];
    double ekinhOld[c_maxTcGroups][6];
    double ekinf[c_maxTcGroups][6];
    double ekinTotal[6];

    // Staging accumulator zeroed before reduceEkinVcmKernel
    double ekinAccum[c_maxTcGroups][6];
    double vcmAccum[4]; // (px, py, pz, total_mass)

    // Current thermostat scaling factors (read by leapfrog kernel on next step)
    float   lambda[c_maxTcGroups];
    double  thermIntegral[c_maxTcGroups];
    // Snapshot of thermIntegral right before PrecomputeNextVRescale advances it for
    // `precomputedTcForStep` (= step + 1). When checkpointing after step `s`, if
    // precomputedTcForStep == s + 1, write prevThermIntegral into the .cpt (else thermIntegral).
    double  prevThermIntegral[c_maxTcGroups];
    int64_t precomputedTcForStep;

    // Current orthorhombic box & C-rescale diagonal scaling factors
    double box[3];
    double lastBox[3];
    float  mu[3];
    float  invMu[3];
    double pres[6]; // (xx, yy, zz, xy, xz, yz) in bar
    double scalarPres;
    double barosIntegral;
    int    muWarningCount;

    // Latest scalar temperature & kinetic energy
    double tempFull;
    double ekinFullScalar;

    // Current COM velocity (nm/ps)
    float vcm[3];

    // Whether ekinhOld has already been initialized (false before first step 0)
    int     haveEkinhOld;
    // Device-resident step counter for host-free CUDA-graph / persistent execution
    int64_t      currentStep;
    // Epoch base step (incremented once per NS epoch via advanceEpochKernel; step = epochStartStep + offset)
    int64_t      epochStartStep;
    // Atomic last-block retirement counter for fusedReduceAndCoupleFloat4Kernel (self-zeroed)
    unsigned int retireCount;
    unsigned int _padRetire;
    // Optional per-epoch pre-drawn RNG cache (populated in parallel by
    // advanceEpochAndPrefetchRngKernel<<<1, 64>>>; 100% bit-exact with ThreeFry2x64).
    // -1 = invalid (kernels automatically fall back to on-the-fly ThreeFry2x64).
    int64_t rngCacheEpochStart;
    float   rngCRescale[64][2];                // [off][0..1] = (gauss, gauss2) for step = epochStart + off
    float   rngVRescale[64][c_maxTcGroups][2]; // [off][g][0..1] = (rr, sumnoises) for step = epochStart + off + 1
    // L2 v2 pre-multiplied per-epoch coupling coefficients (appended to preserve prior offsets).
    // Populated by advanceEpochAndPrefetchRngKernel<<<1, 64>>> (<= 1 ULP FP64 vs on-the-fly).
    unsigned int rngCacheMissCount; // incremented if CachedRngOnly==true sees an unpopulated epoch
    int          cRescaleUniform;   // 1 iff compress & refP are uniform across coupled axes
    double       cDrift[3];         // -factor[d] / 3.0
    double       cRefP[3];          // refP[d]
    double       cNoise[64][2];     // iso: [0]=sqrt(2*kt*fac*presfac)*g/3; semi: [0]=xy, [1]=z
    double       vFac[c_maxTcGroups];
    double       vC1[64][c_maxTcGroups];
    double       vC2[64][c_maxTcGroups];
    // Prior thermostat scaling factor & target step (appended to preserve prior offsets).
    // Preserves the exact lambda applied on `step` when PrecomputeNextVRescale overwrites
    // lambda[] for `step + 1` (needed e.g. for nsttcouple == 1 snapshots/checkpoints).
    float        prevLambda[c_maxTcGroups];
    int64_t      prevTcForStep;
};

GMX5X_HD GMX5X_INLINE void initCouplingState(
        CouplingState& s, double bx, double by, double bz, int ngtc, int64_t initStep = 0)
{
    (void)ngtc;
    for (int g = 0; g < c_maxTcGroups; ++g)
    {
        for (int k = 0; k < 6; ++k)
        {
            s.ekinh[g][k]     = 0.0;
            s.ekinhOld[g][k]  = 0.0;
            s.ekinf[g][k]     = 0.0;
            s.ekinAccum[g][k] = 0.0;
        }
        s.lambda[g]            = 1.0f;
        s.thermIntegral[g]     = 0.0;
        s.prevThermIntegral[g] = 0.0;
    }
    s.precomputedTcForStep = -1;
    for (int k = 0; k < 6; ++k)
    {
        s.ekinTotal[k] = 0.0;
        s.pres[k]      = 0.0;
    }
    for (int k = 0; k < 4; ++k) s.vcmAccum[k] = 0.0;
    for (int d = 0; d < 3; ++d)
    {
        s.mu[d]    = 1.0f;
        s.invMu[d] = 1.0f;
        s.vcm[d]   = 0.0f;
    }
    s.box[0] = s.lastBox[0] = bx;
    s.box[1] = s.lastBox[1] = by;
    s.box[2] = s.lastBox[2] = bz;
    s.scalarPres            = 0.0;
    s.barosIntegral         = 0.0;
    s.muWarningCount        = 0;
    s.tempFull              = 0.0;
    s.ekinFullScalar        = 0.0;
    s.haveEkinhOld          = 0;
    s.currentStep           = initStep;
    s.epochStartStep        = initStep;
    s.retireCount           = 0U;
    s._padRetire            = 0U;
    s.rngCacheEpochStart    = -1;
    s.rngCacheMissCount     = 0U;
    s.cRescaleUniform       = 0;
    for (int d = 0; d < 3; ++d)
    {
        s.cDrift[d] = 0.0;
        s.cRefP[d]  = 0.0;
    }
    for (int g = 0; g < c_maxTcGroups; ++g)
    {
        s.vFac[g]       = 0.0;
        s.prevLambda[g] = 1.0f;
    }
    s.prevTcForStep = -1;
}

// Returns the exact V-rescale multiplier applied on `step` for TC group `g` (1.0f on all
// non-coupling steps), even after PrecomputeNextVRescale has populated `lambda[]` for
// `step + 1` (including `nsttcouple == 1`, where `prevLambda` holds `lambda(step)`).
GMX5X_HD GMX5X_INLINE float appliedLambdaForStep(const CouplingState& s, int g, int64_t step)
{
    if (g < 0 || g >= c_maxTcGroups)
    {
        return 1.0f;
    }
    if (s.precomputedTcForStep == step)
    {
        return s.lambda[g];
    }
    if (s.prevTcForStep == step)
    {
        return s.prevLambda[g];
    }
    return 1.0f;
}

// -----------------------------------------------------------------------------
// 3. Exact GROMACS v2026.4 V-rescale (Bussi-Donadio-Parrinello 2007)
//    Matches vrescale_sumnoises + vrescale_resamplekin + vrescale_tcoupl.
//    NOTE: GROMACS mixed-precision uses Real = float inside coupling.cpp.
// -----------------------------------------------------------------------------
template<typename Real = float>
GMX5X_HD GMX5X_INLINE Real vrescaleSumNoises(Real nn, ThreeFry2x64<64>& rng, NormalDist<Real>& norm)
{
    constexpr Real kNdegTol = Real(0.0001);
    if (nn < Real(2) + kNdegTol)
    {
        const int nnInt = static_cast<int>(nn + Real(0.5));
        Real      r     = Real(0);
        for (int i = 0; i < nnInt; ++i)
        {
            const Real g = norm(rng);
            r += g * g;
        }
        return r;
    }
    return static_cast<Real>(2.0 * static_cast<double>(gammaSample<Real>(rng, Real(0.5 * static_cast<double>(nn)), Real(1))));
}

template<typename Real = float>
GMX5X_HD GMX5X_INLINE Real vrescaleResampleKin(
        Real kk, Real sigma, Real ndeg, Real taut, int64_t step, int64_t seed)
{
    ThreeFry2x64<64> rng(static_cast<uint64_t>(seed), static_cast<uint64_t>(kDomainThermostat));
    NormalDist<Real> norm;
    const Real       factor = (taut > Real(0.1)) ? static_cast<Real>(exp(-1.0 / static_cast<double>(taut))) : Real(0);
    rng.restart(static_cast<uint64_t>(step), 0ULL);

    const Real rr    = norm(rng);
    const Real noise = vrescaleSumNoises<Real>(ndeg - Real(1), rng, norm) + rr * rr;
    const Real ekinNew =
            static_cast<Real>(
                    static_cast<double>(kk)
                    + (1.0 - static_cast<double>(factor))
                              * (static_cast<double>(sigma) * static_cast<double>(noise)
                                         / static_cast<double>(ndeg)
                                 - static_cast<double>(kk))
                    + 2.0 * static_cast<double>(rr)
                              * sqrt(static_cast<double>(kk) * static_cast<double>(sigma)
                                     / static_cast<double>(ndeg) * (1.0 - static_cast<double>(factor))
                                     * static_cast<double>(factor)));
    return ekinNew;
}

// Call on step `s` BEFORE leapfrog when do_per_step(s + nsttcouple - 1, nsttcouple).
// Reads s.ekinh (from step s-1), writes s.lambda[g] and updates s.thermIntegral[g].
// Matches GROMACS v2026.4 quirk: each group calls rng.restart(step, 0).
template<typename Real = float>
GMX5X_HD GMX5X_INLINE void updateVRescale(const CouplingParams& p, CouplingState& s, int64_t step)
{
    const bool doTC = (p.nsttcouple > 0) && (((step + p.nsttcouple - 1) % p.nsttcouple) == 0);
    if (!doTC)
    {
        for (int g = 0; g < p.ngtc; ++g) s.lambda[g] = 1.0f;
        return;
    }
    if (s.precomputedTcForStep != step)
    {
        for (int g = 0; g < c_maxTcGroups; ++g)
        {
            s.prevLambda[g] = s.lambda[g];
        }
        s.prevTcForStep        = s.precomputedTcForStep;
        s.precomputedTcForStep = step;
    }
    const double dttc = static_cast<double>(p.nsttcouple) * p.dt;
    for (int g = 0; g < p.ngtc; ++g)
    {
        const double ek = s.ekinh[g][0] + s.ekinh[g][1] + s.ekinh[g][2];
        if (p.tauT[g] >= 0.0 && p.nrdf[g] > 0.0 && ek > 0.0)
        {
            const Real ekR    = static_cast<Real>(ek);
            const Real ekRef1 = static_cast<Real>(0.5 * p.refT[g] * c_boltz);
            const Real ekRef  = static_cast<Real>(static_cast<double>(ekRef1) * p.nrdf[g]);
            const Real ekNew  = vrescaleResampleKin<Real>(
                    ekR, ekRef, static_cast<Real>(p.nrdf[g]),
                    static_cast<Real>(p.tauT[g] / dttc), step, p.ldSeed);
            if (ekNew <= Real(0))
            {
                s.lambda[g] = 0.0f;
            }
            else
            {
                s.lambda[g] = static_cast<float>(sqrt(static_cast<double>(ekNew) / static_cast<double>(ekR)));
            }
            s.thermIntegral[g] -= static_cast<double>(ekNew - ekR);
        }
        else
        {
            s.lambda[g] = 1.0f;
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Exact GROMACS v2026.4 Kinetic Energy Rollover & Pressure Calculation
//    Call on (s+1) % nstglobalcomm == 0 (saveHalfOnly=true) and s % nstglobalcomm == 0.
// -----------------------------------------------------------------------------
GMX5X_HD GMX5X_INLINE void commitHalfStepEkin(CouplingState& s, int ngtc)
{
    for (int g = 0; g < ngtc; ++g)
    {
        for (int k = 0; k < 6; ++k)
        {
            s.ekinhOld[g][k] = s.ekinh[g][k];
            s.ekinh[g][k]    = s.ekinAccum[g][k];
        }
    }
    if (!s.haveEkinhOld)
    {
        for (int g = 0; g < ngtc; ++g)
        {
            for (int k = 0; k < 6; ++k) s.ekinhOld[g][k] = s.ekinh[g][k];
        }
        s.haveEkinhOld = 1;
    }
}

// Matches sum_ekin (tgroup.cpp) + calc_pres (coupling.cpp) using lastBox (box before pcouple).
// forceVir[0..5], shakeVir[0..5] in (xx, yy, zz, xy, xz, yz), GROMACS convention (kJ/mol).
GMX5X_HD GMX5X_INLINE void computeFullEkinAndPressure(
        const CouplingParams& p,
        CouplingState&        s,
        const double          forceVir[6],
        const double          shakeVir[6])
{
    for (int k = 0; k < 6; ++k) s.ekinTotal[k] = 0.0;
    double totNrdf = 0.0;
    for (int g = 0; g < p.ngtc; ++g)
    {
        if (p.nrdf[g] > 0.0)
        {
            for (int k = 0; k < 6; ++k)
            {
                s.ekinf[g][k] = 0.5 * (s.ekinh[g][k] + s.ekinhOld[g][k]);
                s.ekinTotal[k] += s.ekinf[g][k];
            }
            totNrdf += p.nrdf[g];
        }
    }
    s.ekinFullScalar = s.ekinTotal[0] + s.ekinTotal[1] + s.ekinTotal[2];
    s.tempFull       = (totNrdf > 0.0) ? (2.0 * s.ekinFullScalar / (totNrdf * c_boltz)) : 0.0;

    const double vol = s.lastBox[0] * s.lastBox[1] * s.lastBox[2];
    const double fac = c_presfac * 2.0 / vol;
    for (int k = 0; k < 6; ++k)
    {
        const double totalVir = forceVir[k] + shakeVir[k];
        s.pres[k]             = (s.ekinTotal[k] - totalVir) * fac;
    }
    s.scalarPres = (s.pres[0] + s.pres[1] + s.pres[2]) / 3.0;
}

// -----------------------------------------------------------------------------
// 5. Exact GROMACS v2026.4 C-rescale (Bernetti-Bussi 2020)
//    Call on step `s` AFTER computeFullEkinAndPressure when s % nstpcouple == 0.
//    Updates s.mu, s.invMu, s.box, s.barosIntegral.
//    Caller then applies x[i][d] *= mu[d], v[i][d] *= invMu[d].
// -----------------------------------------------------------------------------
template<typename Real = float>
GMX5X_HD GMX5X_INLINE bool updateCRescale(
        const CouplingParams& p,
        CouplingState&        s,
        int64_t               step,
        const double          forceVir[6],
        const double          shakeVir[6])
{
    if (p.pcoupleType == PCoupleType::None || p.nstpcouple <= 0 || (step % p.nstpcouple) != 0)
    {
        s.mu[0] = s.mu[1] = s.mu[2] = 1.0f;
        s.invMu[0] = s.invMu[1] = s.invMu[2] = 1.0f;
        return false;
    }

    ThreeFry2x64<64> rng(static_cast<uint64_t>(p.ldSeed), static_cast<uint64_t>(kDomainBarostat));
    NormalDist<Real> norm;
    rng.restart(static_cast<uint64_t>(step), 0ULL);

    const double dtpc   = static_cast<double>(p.nstpcouple) * p.dt;
    const double vol    = s.box[0] * s.box[1] * s.box[2];
    double       kt     = p.ensembleRefT * c_boltz;
    if (kt < 0.0) kt = 0.0;

    double muD[3] = { 1.0, 1.0, 1.0 };
    if (p.pcoupleType == PCoupleType::Isotropic)
    {
        const double gauss = static_cast<double>(norm(rng));
        for (int d = 0; d < 3; ++d)
        {
            const double factor = p.compress[d] * dtpc / p.tauP;
            muD[d]              = exp(-factor * (p.refP[d] - s.scalarPres) / 3.0
                                      + sqrt(2.0 * kt * factor * c_presfac / vol) * gauss / 3.0);
        }
    }
    else if (p.pcoupleType == PCoupleType::SemiIsotropic)
    {
        const double gauss   = static_cast<double>(norm(rng));
        const double gauss2  = static_cast<double>(norm(rng));
        const double xyPres  = 0.5 * (s.pres[0] + s.pres[1]);
        for (int d = 0; d < 2; ++d)
        {
            const double factor = p.compress[d] * dtpc / p.tauP;
            muD[d]              = exp(-factor * (p.refP[d] - xyPres) / 3.0
                                      + sqrt(2.0 * 2.0 * kt * factor * c_presfac / vol / 3.0)
                                                / 2.0 * gauss);
        }
        const double factorZ = p.compress[2] * dtpc / p.tauP;
        muD[2]               = exp(-factorZ * (p.refP[2] - s.pres[2]) / 3.0
                                   + sqrt(2.0 * kt * factorZ * c_presfac / vol / 3.0) * gauss2);
    }

    // Matches baros_integral update in coupling.cpp (diagonal mu for orthorhombic box)
    for (int d = 0; d < 3; ++d)
    {
        s.barosIntegral -= 2.0 * (muD[d] - 1.0) * (forceVir[d] + shakeVir[d]);
        s.mu[d]    = static_cast<float>(muD[d]);
        s.invMu[d] = static_cast<float>(1.0 / muD[d]);
        s.box[d] *= muD[d];
        if (muD[d] < 0.99 || muD[d] > 1.01)
        {
            s.muWarningCount += 1;
        }
    }
    return true;
}

template<typename Real = float>
GMX5X_HD GMX5X_INLINE void applyVRescaleGroup(
        const CouplingParams& p, CouplingState& s, int g, Real rr, Real sumNoises)
{
    const double ek = s.ekinh[g][0] + s.ekinh[g][1] + s.ekinh[g][2];
    if (p.tauT[g] >= 0.0 && p.nrdf[g] > 0.0 && ek > 0.0)
    {
        const double dttc   = static_cast<double>(p.nsttcouple) * p.dt;
        const Real   ekR    = static_cast<Real>(ek);
        const Real   ekRef1 = static_cast<Real>(0.5 * p.refT[g] * c_boltz);
        const Real   ekRef  = static_cast<Real>(static_cast<double>(ekRef1) * p.nrdf[g]);
        const Real   ndeg   = static_cast<Real>(p.nrdf[g]);
        const Real   taut   = static_cast<Real>(p.tauT[g] / dttc);
        const Real   factor = (taut > Real(0.1)) ? static_cast<Real>(exp(-1.0 / static_cast<double>(taut))) : Real(0);
        const Real   noise  = sumNoises + rr * rr;
        const Real   ekNew  = static_cast<Real>(
                static_cast<double>(ekR)
                + (1.0 - static_cast<double>(factor))
                          * (static_cast<double>(ekRef) * static_cast<double>(noise)
                                     / static_cast<double>(ndeg)
                             - static_cast<double>(ekR))
                + 2.0 * static_cast<double>(rr)
                          * sqrt(static_cast<double>(ekR) * static_cast<double>(ekRef)
                                 / static_cast<double>(ndeg) * (1.0 - static_cast<double>(factor))
                                 * static_cast<double>(factor)));
        s.lambda[g] = (ekNew <= Real(0))
                              ? 0.0f
                              : static_cast<float>(sqrt(static_cast<double>(ekNew) / static_cast<double>(ekR)));
        s.thermIntegral[g] -= static_cast<double>(ekNew - ekR);
    }
    else
    {
        s.lambda[g] = 1.0f;
    }
}

template<typename Real = float>
GMX5X_HD GMX5X_INLINE void applyCRescaleWithGauss(const CouplingParams& p,
                                                  CouplingState&        s,
                                                  double                gauss,
                                                  double                gauss2,
                                                  const double          forceVir[6],
                                                  const double          shakeVir[6])
{
    const double dtpc = static_cast<double>(p.nstpcouple) * p.dt;
    const double vol  = s.box[0] * s.box[1] * s.box[2];
    double       kt   = p.ensembleRefT * c_boltz;
    if (kt < 0.0) kt = 0.0;

    double muD[3] = { 1.0, 1.0, 1.0 };
    if (p.pcoupleType == PCoupleType::Isotropic)
    {
        for (int d = 0; d < 3; ++d)
        {
            const double factor = p.compress[d] * dtpc / p.tauP;
            muD[d]              = exp(-factor * (p.refP[d] - s.scalarPres) / 3.0
                                      + sqrt(2.0 * kt * factor * c_presfac / vol) * gauss / 3.0);
        }
    }
    else if (p.pcoupleType == PCoupleType::SemiIsotropic)
    {
        const double xyPres = 0.5 * (s.pres[0] + s.pres[1]);
        for (int d = 0; d < 2; ++d)
        {
            const double factor = p.compress[d] * dtpc / p.tauP;
            muD[d]              = exp(-factor * (p.refP[d] - xyPres) / 3.0
                                      + sqrt(2.0 * 2.0 * kt * factor * c_presfac / vol / 3.0)
                                                / 2.0 * gauss);
        }
        const double factorZ = p.compress[2] * dtpc / p.tauP;
        muD[2]               = exp(-factorZ * (p.refP[2] - s.pres[2]) / 3.0
                                   + sqrt(2.0 * kt * factorZ * c_presfac / vol / 3.0) * gauss2);
    }

    for (int d = 0; d < 3; ++d)
    {
        s.barosIntegral -= 2.0 * (muD[d] - 1.0) * (forceVir[d] + shakeVir[d]);
        s.mu[d]    = static_cast<float>(muD[d]);
        s.invMu[d] = static_cast<float>(1.0 / muD[d]);
        s.box[d] *= muD[d];
        if (muD[d] < 0.99 || muD[d] > 1.01)
        {
            s.muWarningCount += 1;
        }
    }
}

// Pre-multiplied V-rescale group update (reads vFac/vC1/vC2 populated per epoch):
// 0 FP64 exp(), 0 FP64 divides, 1 rsqrt() + 1 sqrt(); <= 1 ULP FP64 vs applyVRescaleGroup.
GMX5X_HD GMX5X_INLINE void applyVRescaleGroupCachedFast(
        const CouplingParams& p, CouplingState& s, int g, int off)
{
    const double ek = s.ekinh[g][0] + s.ekinh[g][1] + s.ekinh[g][2];
    if (p.tauT[g] >= 0.0 && p.nrdf[g] > 0.0 && ek > 0.0)
    {
        const float  ekR       = static_cast<float>(ek);
        const double ekRd      = static_cast<double>(ekR);
        const double invSqrtEk = fastRsqrtDouble(ekRd);
        const double sqrtEk    = ekRd * invSqrtEk;
        const float  ekNew     = static_cast<float>(
                s.vFac[g] * ekRd + s.vC1[off][g] + s.vC2[off][g] * sqrtEk);
        s.lambda[g] = (ekNew <= 0.0f)
                              ? 0.0f
                              : static_cast<float>(sqrt(static_cast<double>(ekNew)) * invSqrtEk);
        s.thermIntegral[g] -= static_cast<double>(ekNew - ekR);
    }
    else
    {
        s.lambda[g] = 1.0f;
    }
}

// Pre-multiplied C-rescale update reusing invSqrtVol = 1/sqrt(vol) from pressure calc.
// Uses exact <1-ULP 6-term Horner exp for |arg| < 0.01 (0 libm exp(), 0 FP64 divides,
// single scalar mu for isotropic, 2 scalars muXY/muZ for semiisotropic).
GMX5X_HD GMX5X_INLINE void applyCRescaleCachedFast(const CouplingParams& p,
                                                   CouplingState&        s,
                                                   int                   off,
                                                   double                fv0,
                                                   double                fv1,
                                                   double                fv2,
                                                   double                sv0,
                                                   double                sv1,
                                                   double                sv2,
                                                   double                invSqrtVol)
{
    if (s.cRescaleUniform != 0)
    {
        if (p.pcoupleType == PCoupleType::Isotropic)
        {
            const double arg    = s.cDrift[0] * (s.cRefP[0] - s.scalarPres) + s.cNoise[off][0] * invSqrtVol;
            const double mu     = fastExpSmallDouble(arg);
            const double invMu  = fastExpSmallDouble(-arg);
            const float  muF    = static_cast<float>(mu);
            const float  invMuF = static_cast<float>(invMu);
            s.barosIntegral -= 2.0 * (mu - 1.0) * ((fv0 + sv0) + (fv1 + sv1) + (fv2 + sv2));
            s.mu[0] = s.mu[1] = s.mu[2] = muF;
            s.invMu[0] = s.invMu[1] = s.invMu[2] = invMuF;
            s.box[0] *= mu;
            s.box[1] *= mu;
            s.box[2] *= mu;
            if (mu < 0.99 || mu > 1.01) s.muWarningCount += 3;
            return;
        }
        if (p.pcoupleType == PCoupleType::SemiIsotropic)
        {
            const double xyPres  = 0.5 * (s.pres[0] + s.pres[1]);
            const double argXY   = s.cDrift[0] * (s.cRefP[0] - xyPres) + s.cNoise[off][0] * invSqrtVol;
            const double argZ    = s.cDrift[2] * (s.cRefP[2] - s.pres[2]) + s.cNoise[off][1] * invSqrtVol;
            const double muXY    = fastExpSmallDouble(argXY);
            const double invMuXY = fastExpSmallDouble(-argXY);
            const double muZ     = fastExpSmallDouble(argZ);
            const double invMuZ  = fastExpSmallDouble(-argZ);
            s.barosIntegral -= 2.0 * (muXY - 1.0) * ((fv0 + sv0) + (fv1 + sv1))
                               + 2.0 * (muZ - 1.0) * (fv2 + sv2);
            s.mu[0] = s.mu[1] = static_cast<float>(muXY);
            s.mu[2]           = static_cast<float>(muZ);
            s.invMu[0] = s.invMu[1] = static_cast<float>(invMuXY);
            s.invMu[2]              = static_cast<float>(invMuZ);
            s.box[0] *= muXY;
            s.box[1] *= muXY;
            s.box[2] *= muZ;
            if (muXY < 0.99 || muXY > 1.01) s.muWarningCount += 2;
            if (muZ < 0.99 || muZ > 1.01) s.muWarningCount += 1;
            return;
        }
        return;
    }
    const double fv[6] = { fv0, fv1, fv2, 0.0, 0.0, 0.0 };
    const double sv[6] = { sv0, sv1, sv2, 0.0, 0.0, 0.0 };
    applyCRescaleWithGauss<float>(p, s, static_cast<double>(s.rngCRescale[off][0]),
                                  static_cast<double>(s.rngCRescale[off][1]), fv, sv);
}

// -----------------------------------------------------------------------------
// 6. GPU-Resident FP64 Online Energy & Running-Average Ring Buffer
//    Accumulates every nstcalcenergy steps; snapshots every nstenergy steps;
//    flushes asynchronously to host only when ring is full or at XTC/log steps.
// -----------------------------------------------------------------------------
constexpr int c_numEnergyFields = 16;
enum EnergyField : int
{
    kELjSr = 0,
    kECoulSr,
    kEBond,
    kEAngle,
    kEDih,
    kEImpDih,
    kEPot,
    kEKin,
    kETot,
    kEConserved,
    kETemp,
    kEPres,
    kEBoxX,
    kEBoxY,
    kEBoxZ,
    kEVol
};

// Compact raw sample recorded at every nstcalcenergy step for lossless host replay
// into GROMACS's own EnergyOutput::addDataAtEnergyStep() (100% native .edr/.log).
struct RawEnergySample
{
    int64_t step;
    double  potTerms[6];             // LJ_SR, Coul_SR, Bond, Angle, ProperDih, ImproperDih
    double  forceVir[6];             // (xx, yy, zz, xy, xz, yz) kJ/mol
    double  shakeVir[6];             // (xx, yy, zz, xy, xz, yz) kJ/mol
    double  ekinf[c_maxTcGroups][6]; // full-step symmetric kinetic energy tensor per TC group
    double  ekinh[c_maxTcGroups][6]; // half-step (for tcstat.Th)
    double  pres[6];                 // bar
    double  lastBox[3];              // nm (box before C-rescale)
    double  thermIntegral[c_maxTcGroups];
    double  barosIntegral;
    float   constrRmsd;
    int     _pad;
    float   lambda[c_maxTcGroups];   // exact V-rescale lambda applied on `step` (1.0f if non-coupling)
#ifdef GMX5X_EWALD
    double  coulRecip;               // Coul. recip. (kJ/mol, read from potTerms6[6])
#endif
};

struct EnergyFrame
{
    int64_t step;
    int64_t nSum;
    double  inst[c_numEnergyFields];
    double  sum[c_numEnergyFields];  // matches GROMACS enerdata running sum (Welford delta sum)
    double  sum2[c_numEnergyFields]; // sum of squared deviations (M2) for exact variance
    double  presDiag[3];
    double  tcTemp[c_maxTcGroups];
};

struct EnergyAccumulator
{
    int64_t nSum;
    double  mean[c_numEnergyFields];
    double  m2[c_numEnergyFields];

    GMX5X_HD GMX5X_INLINE void reset()
    {
        nSum = 0;
        for (int i = 0; i < c_numEnergyFields; ++i)
        {
            mean[i] = 0.0;
            m2[i]   = 0.0;
        }
    }

    // Numerically stable Welford update (zero catastrophic cancellation over 25M steps)
    GMX5X_HD GMX5X_INLINE void add(const double inst[c_numEnergyFields])
    {
        nSum += 1;
        const double invN = 1.0 / static_cast<double>(nSum);
        for (int i = 0; i < c_numEnergyFields; ++i)
        {
            const double delta  = inst[i] - mean[i];
            mean[i]            += delta * invN;
            const double delta2 = inst[i] - mean[i];
            m2[i]              += delta * delta2;
        }
    }

    GMX5X_HD GMX5X_INLINE void snapshot(EnergyFrame&         out,
                                        int64_t              step,
                                        const double         inst[c_numEnergyFields],
                                        const CouplingState& s,
                                        const CouplingParams& p) const
    {
        out.step = step;
        out.nSum = nSum;
        for (int i = 0; i < c_numEnergyFields; ++i)
        {
            out.inst[i] = inst[i];
            out.sum[i]  = mean[i] * static_cast<double>(nSum);
            out.sum2[i] = m2[i];
        }
        for (int d = 0; d < 3; ++d) out.presDiag[d] = s.pres[d];
        for (int g = 0; g < c_maxTcGroups; ++g)
        {
            if (g < p.ngtc && p.nrdf[g] > 0.0)
            {
                const double ek = s.ekinf[g][0] + s.ekinf[g][1] + s.ekinf[g][2];
                out.tcTemp[g]   = 2.0 * ek / (p.nrdf[g] * c_boltz);
            }
            else
            {
                out.tcTemp[g] = 0.0;
            }
        }
    }
};

// -----------------------------------------------------------------------------
// 7. CUDA Kernels (compiled when __CUDACC__ is defined; sm_60+ FP64 atomicAdd)
// -----------------------------------------------------------------------------
#ifdef __CUDACC__

constexpr int c_couplingBlockSize = 256;

__global__ void zeroEkinVcmAccumKernel(CouplingState* __restrict__ state, int ngtc)
{
    const int tid = threadIdx.x;
    if (tid < ngtc * 6)
    {
        state->ekinAccum[tid / 6][tid % 6] = 0.0;
    }
    else if (tid < ngtc * 6 + 4)
    {
        state->vcmAccum[tid - ngtc * 6] = 0.0;
    }
}

// Single-pass FP64 reduction of half-step kinetic energy tensor per TC group
// (and optional COM linear momentum). Handles N = 5k..100k in ~2-5 us.
// Instantiate MaxTcGroups = 1 (Sys B), 2 (Sys A), or c_maxTcGroups (general).
template<int MaxTcGroups, bool ComputeVcm>
__launch_bounds__(c_couplingBlockSize) __global__
        void reduceEkinVcmKernel(int                                numAtoms,
                                 const float3* __restrict__         v,
                                 const float* __restrict__          mass,
                                 const unsigned short* __restrict__ tcGroup,
                                 int                                ngtc,
                                 CouplingState* __restrict__        state)
{
    static_assert(MaxTcGroups >= 1 && MaxTcGroups <= c_maxTcGroups, "Invalid MaxTcGroups");
    constexpr bool SingleTcGroup = (MaxTcGroups == 1);
    constexpr int  kEkinSlots    = MaxTcGroups * 6;
    constexpr int  kTotSlots     = kEkinSlots + (ComputeVcm ? 4 : 0);
    __shared__ double shData[kTotSlots];

    for (int k = threadIdx.x; k < kTotSlots; k += blockDim.x) shData[k] = 0.0;
    __syncthreads();

    double locEk[kEkinSlots];
    for (int k = 0; k < kEkinSlots; ++k) locEk[k] = 0.0;
    [[maybe_unused]] double px = 0.0, py = 0.0, pz = 0.0, mtot = 0.0;

    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < numAtoms; i += stride)
    {
        const double m = static_cast<double>(mass[i]);
        if (m == 0.0) continue; // virtual sites carry zero mass
        const float3 vi   = v[i];
        const double vx   = static_cast<double>(vi.x);
        const double vy   = static_cast<double>(vi.y);
        const double vz   = static_cast<double>(vi.z);
        const double hm   = 0.5 * m;
        const int    base = SingleTcGroup ? 0 : static_cast<int>(tcGroup[i]) * 6;
        locEk[base + 0] += hm * vx * vx;
        locEk[base + 1] += hm * vy * vy;
        locEk[base + 2] += hm * vz * vz;
        locEk[base + 3] += hm * vx * vy;
        locEk[base + 4] += hm * vx * vz;
        locEk[base + 5] += hm * vy * vz;
        if constexpr (ComputeVcm)
        {
            px += m * vx;
            py += m * vy;
            pz += m * vz;
            mtot += m;
        }
    }

    // Warp-level shuffle reduction into lane 0, then shared memory, then global
    const unsigned mask     = 0xffffffffU;
    const int      lane     = threadIdx.x & 31;
    const int      useSlots = SingleTcGroup ? 6 : ngtc * 6;
    for (int k = 0; k < useSlots; ++k)
    {
        double val = static_cast<double>(locEk[k]);
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(mask, val, off);
        if (lane == 0 && val != 0.0) atomicAdd(&shData[k], val);
    }
    if constexpr (ComputeVcm)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            px += __shfl_down_sync(mask, px, off);
            py += __shfl_down_sync(mask, py, off);
            pz += __shfl_down_sync(mask, pz, off);
            mtot += __shfl_down_sync(mask, mtot, off);
        }
        if (lane == 0)
        {
            atomicAdd(&shData[kEkinSlots + 0], px);
            atomicAdd(&shData[kEkinSlots + 1], py);
            atomicAdd(&shData[kEkinSlots + 2], pz);
            atomicAdd(&shData[kEkinSlots + 3], mtot);
        }
    }
    else
    {
        (void)px; (void)py; (void)pz; (void)mtot;
    }
    __syncthreads();

    if (threadIdx.x < useSlots)
    {
        atomicAdd(&state->ekinAccum[threadIdx.x / 6][threadIdx.x % 6], shData[threadIdx.x]);
    }
    else if constexpr (ComputeVcm)
    {
        const int c = threadIdx.x - useSlots;
        if (c < 4) atomicAdd(&state->vcmAccum[c], shData[kEkinSlots + c]);
    }
}

__global__ void finalizeVcmAndCommitEkinKernel(CouplingState* __restrict__ state,
                                               int                         ngtc,
                                               bool                        doVcm)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        commitHalfStepEkin(*state, ngtc);
        if (doVcm)
        {
            const double m = state->vcmAccum[3];
            if (m > 0.0)
            {
                state->vcm[0] = static_cast<float>(state->vcmAccum[0] / m);
                state->vcm[1] = static_cast<float>(state->vcmAccum[1] / m);
                state->vcm[2] = static_cast<float>(state->vcmAccum[2] / m);
            }
            else
            {
                state->vcm[0] = state->vcm[1] = state->vcm[2] = 0.0f;
            }
        }
    }
}

// Matches vcm.cpp doStopComMotionLinear (no freeze groups, single System VCM group).
__launch_bounds__(c_couplingBlockSize) __global__
        void stopCmLinearKernel(int                         numAtoms,
                                float3* __restrict__        v,
                                const CouplingState* __restrict__ state)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numAtoms)
    {
        float3 vi = v[i];
        vi.x -= state->vcm[0];
        vi.y -= state->vcm[1];
        vi.z -= state->vcm[2];
        v[i] = vi;
    }
}

__global__ void updateVRescaleKernel(const CouplingParams* __restrict__ params,
                                     CouplingState* __restrict__        state,
                                     int64_t                            step)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        updateVRescale<float>(*params, *state, step);
    }
}

// Saves lastBox, computes ekinf/T/P from device forceVir & shakeVir (6-element symmetric),
// runs C-rescale if step % nstpcouple == 0, updates state->mu, invMu, box, barosIntegral.
__global__ void updatePcoupleCRescaleKernel(const CouplingParams* __restrict__ params,
                                            CouplingState* __restrict__        state,
                                            const double* __restrict__         forceVir6,
                                            const double* __restrict__         shakeVir6,
                                            int64_t                            step,
                                            bool                               doPressure)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        for (int d = 0; d < 3; ++d) state->lastBox[d] = state->box[d];
        if (doPressure)
        {
            computeFullEkinAndPressure(*params, *state, forceVir6, shakeVir6);
        }
        updateCRescale<float>(*params, *state, step, forceVir6, shakeVir6);
    }
}

// Applies diagonal C-rescale scaling to all coordinates and velocities (incl. vsites,
// matching coupling.cpp pressureCouplingScaleBoxAndCoordinates).
__launch_bounds__(c_couplingBlockSize) __global__
        void scaleCoordsVelsCRescaleKernel(int                               numAtoms,
                                           float3* __restrict__              x,
                                           float3* __restrict__              v,
                                           const CouplingState* __restrict__ state)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numAtoms)
    {
        float3 xi = x[i];
        float3 vi = v[i];
        xi.x *= state->mu[0];
        xi.y *= state->mu[1];
        xi.z *= state->mu[2];
        vi.x *= state->invMu[0];
        vi.y *= state->invMu[1];
        vi.z *= state->invMu[2];
        x[i] = xi;
        v[i] = vi;
    }
}

// Records instantaneous energy sample into Welford accumulator (every nstcalcenergy)
// and writes snapshot into pinned/device ring buffer when writeFrame is true.
__global__ void recordEnergySampleKernel(const CouplingParams* __restrict__ params,
                                         const CouplingState* __restrict__  state,
                                         const double* __restrict__         potTerms6, // LJ, Coul, Bond, Angle, Dih, ImpDih
                                         EnergyAccumulator* __restrict__    accum,
                                         EnergyFrame* __restrict__          ringBuf,
                                         int* __restrict__                  ringCount,
                                         int                                ringCap,
                                         int64_t                            step,
                                         bool                               writeFrame)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        double inst[c_numEnergyFields];
        double epot = 0.0;
        for (int k = 0; k < 6; ++k)
        {
            inst[k] = potTerms6[k];
            epot += potTerms6[k];
        }
        double thermSum = 0.0;
        for (int g = 0; g < params->ngtc; ++g) thermSum += state->thermIntegral[g];

        const double vol   = state->lastBox[0] * state->lastBox[1] * state->lastBox[2];
        inst[kEPot]        = epot;
        inst[kEKin]        = state->ekinFullScalar;
        inst[kETot]        = epot + state->ekinFullScalar;
        inst[kEConserved]  = inst[kETot] + thermSum + state->barosIntegral;
        inst[kETemp]       = state->tempFull;
        inst[kEPres]       = state->scalarPres;
        inst[kEBoxX]       = state->lastBox[0];
        inst[kEBoxY]       = state->lastBox[1];
        inst[kEBoxZ]       = state->lastBox[2];
        inst[kEVol]        = vol;

        accum->add(inst);
        if (writeFrame && ringBuf != nullptr && *ringCount < ringCap)
        {
            accum->snapshot(ringBuf[*ringCount], step, inst, *state, *params);
            *ringCount += 1;
        }
    }
}

// CUDA-graph-friendly step-counter wrapper: reads state->currentStep on device
// so a captured multi-step graph needs zero parameter updates across replays.
__global__ void updateVRescaleFromStateKernel(const CouplingParams* __restrict__ params,
                                              CouplingState* __restrict__        state)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        updateVRescale<float>(*params, *state, state->currentStep);
    }
}

__global__ void updatePcoupleCRescaleFromStateKernel(const CouplingParams* __restrict__ params,
                                                     CouplingState* __restrict__        state,
                                                     const double* __restrict__         forceVir6,
                                                     const double* __restrict__         shakeVir6,
                                                     bool                               doPressure)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        for (int d = 0; d < 3; ++d) state->lastBox[d] = state->box[d];
        if (doPressure)
        {
            computeFullEkinAndPressure(*params, *state, forceVir6, shakeVir6);
        }
        updateCRescale<float>(*params, *state, state->currentStep, forceVir6, shakeVir6);
    }
}

__global__ void advanceStepKernel(CouplingState* __restrict__ state)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        state->currentStep += 1;
    }
}

__global__ void recordEnergyFromStateKernel(const CouplingParams* __restrict__ params,
                                            const CouplingState* __restrict__  state,
                                            const double* __restrict__         potTerms6,
                                            EnergyAccumulator* __restrict__    accum,
                                            EnergyFrame* __restrict__          ringBuf,
                                            int* __restrict__                  ringCount,
                                            int                                ringCap)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        const int64_t step = state->currentStep;
        if (params->nstcalcenergy > 0 && (step % params->nstcalcenergy) != 0)
        {
            return;
        }
        double inst[c_numEnergyFields];
        double epot = 0.0;
        for (int k = 0; k < 6; ++k)
        {
            inst[k] = potTerms6[k];
            epot += potTerms6[k];
        }
        double thermSum = 0.0;
        for (int g = 0; g < params->ngtc; ++g) thermSum += state->thermIntegral[g];
        const double vol  = state->lastBox[0] * state->lastBox[1] * state->lastBox[2];
        inst[kEPot]       = epot;
        inst[kEKin]       = state->ekinFullScalar;
        inst[kETot]       = epot + state->ekinFullScalar;
        inst[kEConserved] = inst[kETot] + thermSum + state->barosIntegral;
        inst[kETemp]      = state->tempFull;
        inst[kEPres]      = state->scalarPres;
        inst[kEBoxX]      = state->lastBox[0];
        inst[kEBoxY]      = state->lastBox[1];
        inst[kEBoxZ]      = state->lastBox[2];
        inst[kEVol]       = vol;
        accum->add(inst);
        const bool writeFrame = (params->nstenergy > 0) && ((step % params->nstenergy) == 0);
        if (writeFrame && ringBuf != nullptr && *ringCount < ringCap)
        {
            accum->snapshot(ringBuf[*ringCount], step, inst, *state, *params);
            *ringCount += 1;
        }
    }
}

// -----------------------------------------------------------------------------
// 8. Sorted-Slot float4 Overloads (Opus Layout ABI v0) & L8 Async Output Staging
//    xSlot: float4(x, y, z, __int_as_float(ljType))
//    vSlot: float4(vx, vy, vz, invMass)  [invMass == 0 for vsites & padding slots]
//    Preserves .w payload in both xSlot and vSlot!
// -----------------------------------------------------------------------------
template<int MaxTcGroups, bool ComputeVcm>
__launch_bounds__(c_couplingBlockSize) __global__
        void reduceEkinVcmFloat4Kernel(int                                numSlots,
                                       const float4* __restrict__         vSlot,
                                       const int* __restrict__            origOfSlot,  // optional if tcGroupSlot & !massOrig
                                       const float* __restrict__          massOrig,    // optional; if null uses 1.0/double(v.w)
                                       const unsigned short* __restrict__ tcGroupSlot, // optional; if null uses tcGroupOrig[orig]
                                       const unsigned short* __restrict__ tcGroupOrig,
                                       int                                ngtc,
                                       CouplingState* __restrict__        state)
{
    static_assert(MaxTcGroups >= 1 && MaxTcGroups <= c_maxTcGroups, "Invalid MaxTcGroups");
    constexpr bool SingleTcGroup = (MaxTcGroups == 1);
    constexpr int  kEkinSlots    = MaxTcGroups * 6;
    constexpr int  kTotSlots     = kEkinSlots + (ComputeVcm ? 4 : 0);
    __shared__ double shData[kTotSlots];

    for (int k = threadIdx.x; k < kTotSlots; k += blockDim.x) shData[k] = 0.0;
    __syncthreads();

    double locEk[kEkinSlots];
    for (int k = 0; k < kEkinSlots; ++k) locEk[k] = 0.0;
    [[maybe_unused]] double px = 0.0, py = 0.0, pz = 0.0, mtot = 0.0;

    const int stride = blockDim.x * gridDim.x;
    for (int slot = blockIdx.x * blockDim.x + threadIdx.x; slot < numSlots; slot += stride)
    {
        const float4 vi   = vSlot[slot];
        const float  invM = vi.w;
        if (invM <= 0.0f) continue; // virtual site or padding slot
        const double m = (massOrig != nullptr)
                                 ? static_cast<double>(massOrig[origOfSlot[slot]])
                                 : (1.0 / static_cast<double>(invM));
        const double vx = static_cast<double>(vi.x);
        const double vy = static_cast<double>(vi.y);
        const double vz = static_cast<double>(vi.z);
        const double hm = 0.5 * m;
        int          base = 0;
        if constexpr (!SingleTcGroup)
        {
            const int g = (tcGroupSlot != nullptr)
                                  ? static_cast<int>(tcGroupSlot[slot])
                                  : static_cast<int>(tcGroupOrig[origOfSlot[slot]]);
            base = g * 6;
        }
        locEk[base + 0] += hm * vx * vx;
        locEk[base + 1] += hm * vy * vy;
        locEk[base + 2] += hm * vz * vz;
        locEk[base + 3] += hm * vx * vy;
        locEk[base + 4] += hm * vx * vz;
        locEk[base + 5] += hm * vy * vz;
        if constexpr (ComputeVcm)
        {
            px += m * vx;
            py += m * vy;
            pz += m * vz;
            mtot += m;
        }
    }

    const unsigned mask     = 0xffffffffU;
    const int      lane     = threadIdx.x & 31;
    const int      useSlots = SingleTcGroup ? 6 : ngtc * 6;
    for (int k = 0; k < useSlots; ++k)
    {
        double val = static_cast<double>(locEk[k]);
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(mask, val, off);
        if (lane == 0 && val != 0.0) atomicAdd(&shData[k], val);
    }
    if constexpr (ComputeVcm)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            px += __shfl_down_sync(mask, px, off);
            py += __shfl_down_sync(mask, py, off);
            pz += __shfl_down_sync(mask, pz, off);
            mtot += __shfl_down_sync(mask, mtot, off);
        }
        if (lane == 0)
        {
            atomicAdd(&shData[kEkinSlots + 0], px);
            atomicAdd(&shData[kEkinSlots + 1], py);
            atomicAdd(&shData[kEkinSlots + 2], pz);
            atomicAdd(&shData[kEkinSlots + 3], mtot);
        }
    }
    else
    {
        (void)px; (void)py; (void)pz; (void)mtot;
    }
    __syncthreads();

    if (threadIdx.x < useSlots)
    {
        atomicAdd(&state->ekinAccum[threadIdx.x / 6][threadIdx.x % 6], shData[threadIdx.x]);
    }
    else if constexpr (ComputeVcm)
    {
        const int c = threadIdx.x - useSlots;
        if (c < 4) atomicAdd(&state->vcmAccum[c], shData[kEkinSlots + c]);
    }
}

__launch_bounds__(c_couplingBlockSize) __global__
        void stopCmLinearFloat4Kernel(int                               numSlots,
                                      float4* __restrict__              vSlot,
                                      const CouplingState* __restrict__ state)
{
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < numSlots)
    {
        float4 vi = vSlot[slot];
        vi.x -= state->vcm[0];
        vi.y -= state->vcm[1];
        vi.z -= state->vcm[2];
        vSlot[slot] = vi; // preserves vi.w (invMass)
    }
}

__launch_bounds__(c_couplingBlockSize) __global__
        void scaleCoordsVelsCRescaleFloat4Kernel(int                               numSlots,
                                                 float4* __restrict__              xSlot,
                                                 float4* __restrict__              vSlot,
                                                 const CouplingState* __restrict__ state)
{
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < numSlots)
    {
        float4 xi = xSlot[slot];
        float4 vi = vSlot[slot];
        xi.x *= state->mu[0];
        xi.y *= state->mu[1];
        xi.z *= state->mu[2];
        vi.x *= state->invMu[0];
        vi.y *= state->invMu[1];
        vi.z *= state->invMu[2];
        xSlot[slot] = xi; // preserves xi.w (ljType)
        vSlot[slot] = vi; // preserves vi.w (invMass)
    }
}

// L8: Un-permute sorted-slot coordinates into a contiguous staging buffer for async D2H.
// If outOrigIndices == nullptr, gathers orig = 0..numOut-1 (all atoms for Sys A, or
// contiguous NONWATER 0..2386 for Sys B).
__launch_bounds__(c_couplingBlockSize) __global__
        void unpermuteCoordsForXtcKernel(int                        numOut,
                                         const int* __restrict__    outOrigIndices,
                                         const int* __restrict__    slotOfOrig,
                                         const float4* __restrict__ xSlot,
                                         float3* __restrict__       outX)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < numOut)
    {
        const int    orig = (outOrigIndices != nullptr) ? outOrigIndices[k] : k;
        const float4 xi   = xSlot[slotOfOrig[orig]];
        outX[k]           = make_float3(xi.x, xi.y, xi.z);
    }
}

__launch_bounds__(c_couplingBlockSize) __global__
        void unpermuteStateForCptKernel(int                        numAtoms,
                                        const int* __restrict__    slotOfOrig,
                                        const float4* __restrict__ xSlot,
                                        const float4* __restrict__ vSlot,
                                        float3* __restrict__       outX,
                                        float3* __restrict__       outV)
{
    const int orig = blockIdx.x * blockDim.x + threadIdx.x;
    if (orig < numAtoms)
    {
        const int    slot = slotOfOrig[orig];
        const float4 xi   = xSlot[slot];
        const float4 vi   = vSlot[slot];
        outX[orig]        = make_float3(xi.x, xi.y, xi.z);
        outV[orig]        = make_float3(vi.x, vi.y, vi.z);
    }
}

__global__ void recordRawEnergySampleFromStateKernel(const CouplingParams* __restrict__ params,
                                                     const CouplingState* __restrict__  state,
                                                     const double* __restrict__         potTerms6,
                                                     const double* __restrict__         forceVir6,
                                                     const double* __restrict__         shakeVir6,
                                                     const float* __restrict__          constrRmsd, // optional (nullptr -> 0)
                                                     RawEnergySample* __restrict__      ringBuf,
                                                     int* __restrict__                  ringCount,
                                                     int                                ringCap)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        const int idx = *ringCount;
        if (ringBuf == nullptr || idx >= ringCap)
        {
            return;
        }
        RawEnergySample& out = ringBuf[idx];
        out.step             = state->currentStep;
        for (int k = 0; k < 6; ++k)
        {
            out.potTerms[k] = potTerms6[k];
            out.forceVir[k] = forceVir6[k];
            out.shakeVir[k] = shakeVir6[k];
            out.pres[k]     = state->pres[k];
        }
        for (int g = 0; g < c_maxTcGroups; ++g)
        {
            for (int k = 0; k < 6; ++k)
            {
                out.ekinf[g][k] = (g < params->ngtc) ? state->ekinf[g][k] : 0.0;
                out.ekinh[g][k] = (g < params->ngtc) ? state->ekinh[g][k] : 0.0;
            }
            out.thermIntegral[g] = (g < params->ngtc) ? state->thermIntegral[g] : 0.0;
            out.lambda[g]        = (g < params->ngtc) ? appliedLambdaForStep(*state, g, out.step) : 1.0f;
        }
        for (int d = 0; d < 3; ++d) out.lastBox[d] = state->lastBox[d];
        out.barosIntegral = state->barosIntegral;
        out.constrRmsd    = (constrRmsd != nullptr) ? constrRmsd[0] : 0.0f;
        out._pad          = 0;
#ifdef GMX5X_EWALD
        out.coulRecip     = (potTerms6 != nullptr) ? potTerms6[6] : 0.0;
#endif
        *ringCount        = idx + 1;
    }
}

// Advance epochStartStep ONCE per NS epoch (1x per 25/50 steps = ~0.04 us/step,
// replacing per-step advanceStepKernel).
__global__ void advanceEpochKernel(CouplingState* __restrict__ state, int epochLen)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        state->epochStartStep += static_cast<int64_t>(epochLen);
        state->currentStep        = state->epochStartStep;
        state->rngCacheEpochStart = -1;
    }
}

// Recommended replacement for advanceEpochKernel: launch <<<1, 64, 0, stream>>> once per
// NS epoch (also call with epochLen = 0 once before epoch 0). Advances epochStartStep and
// pre-draws all ThreeFry2x64 C-rescale and V-rescale RNG variates for the upcoming epoch
// (up to 64 steps) in parallel across 64 threads — 100% bit-exact with on-the-fly RNG,
// removing ~4-7 us of single-thread RNG latency from every r5/r10 fused coupling step!
__global__ void advanceEpochAndPrefetchRngKernel(const CouplingParams* __restrict__ params,
                                                 CouplingState* __restrict__        state,
                                                 int                                epochLen)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        state->epochStartStep += static_cast<int64_t>(epochLen);
        state->currentStep        = state->epochStartStep;
        state->rngCacheEpochStart = state->epochStartStep;
        const int ngtc            = (params->ngtc < c_maxTcGroups) ? params->ngtc : c_maxTcGroups;
        const double dttc         = static_cast<double>(params->nsttcouple) * params->dt;
        for (int g = 0; g < ngtc; ++g)
        {
            if (params->nsttcouple > 0 && params->tauT[g] >= 0.0 && params->nrdf[g] > 0.0 && dttc > 0.0)
            {
                const float taut = static_cast<float>(params->tauT[g] / dttc);
                const float facF = (taut > 0.1f) ? static_cast<float>(exp(-1.0 / static_cast<double>(taut))) : 0.0f;
                state->vFac[g]   = static_cast<double>(facF);
            }
            else
            {
                state->vFac[g] = 0.0;
            }
        }
        int uniform = 0;
        if (params->pcoupleType != PCoupleType::None && params->nstpcouple > 0 && params->tauP > 0.0)
        {
            const double dtpc = static_cast<double>(params->nstpcouple) * params->dt;
            for (int d = 0; d < 3; ++d)
            {
                const double factor = params->compress[d] * dtpc / params->tauP;
                state->cDrift[d]    = -factor / 3.0;
                state->cRefP[d]     = params->refP[d];
            }
            if (params->pcoupleType == PCoupleType::Isotropic)
            {
                uniform = (params->compress[0] == params->compress[1]
                           && params->compress[0] == params->compress[2]
                           && params->refP[0] == params->refP[1] && params->refP[0] == params->refP[2])
                                  ? 1
                                  : 0;
            }
            else if (params->pcoupleType == PCoupleType::SemiIsotropic)
            {
                uniform = (params->compress[0] == params->compress[1] && params->refP[0] == params->refP[1])
                                  ? 1
                                  : 0;
            }
        }
        state->cRescaleUniform = uniform;
    }
    __syncthreads();
    const int off = threadIdx.x;
    if (blockIdx.x != 0 || off >= 64) return;

    const int64_t step = state->epochStartStep + static_cast<int64_t>(off);
    if (params->pcoupleType != PCoupleType::None && params->nstpcouple > 0 && params->tauP > 0.0
        && (step % params->nstpcouple) == 0)
    {
        ThreeFry2x64<64> rng(static_cast<uint64_t>(params->ldSeed),
                             static_cast<uint64_t>(kDomainBarostat));
        NormalDist<float> norm;
        rng.restart(static_cast<uint64_t>(step), 0ULL);
        const float g0             = norm(rng);
        const float g1             = (params->pcoupleType == PCoupleType::SemiIsotropic) ? norm(rng) : 0.0f;
        state->rngCRescale[off][0] = g0;
        state->rngCRescale[off][1] = g1;
        const double dtpc          = static_cast<double>(params->nstpcouple) * params->dt;
        double       kt            = params->ensembleRefT * c_boltz;
        if (kt < 0.0) kt = 0.0;
        if (params->pcoupleType == PCoupleType::Isotropic)
        {
            const double fac0       = params->compress[0] * dtpc / params->tauP;
            state->cNoise[off][0]   = sqrt(2.0 * kt * fac0 * c_presfac) * static_cast<double>(g0) / 3.0;
            state->cNoise[off][1]   = 0.0;
        }
        else if (params->pcoupleType == PCoupleType::SemiIsotropic)
        {
            const double fac0       = params->compress[0] * dtpc / params->tauP;
            const double fac2       = params->compress[2] * dtpc / params->tauP;
            state->cNoise[off][0]   = sqrt((4.0 / 3.0) * kt * fac0 * c_presfac) * 0.5 * static_cast<double>(g0);
            state->cNoise[off][1]   = sqrt((2.0 / 3.0) * kt * fac2 * c_presfac) * static_cast<double>(g1);
        }
    }
    if (params->nsttcouple > 0 && (step % params->nsttcouple) == 0)
    {
        const int64_t tcStep = step + 1;
        const int     ngtc   = (params->ngtc < c_maxTcGroups) ? params->ngtc : c_maxTcGroups;
        for (int g = 0; g < ngtc; ++g)
        {
            if (params->tauT[g] >= 0.0 && params->nrdf[g] > 0.0)
            {
                ThreeFry2x64<64> rng(static_cast<uint64_t>(params->ldSeed),
                                     static_cast<uint64_t>(kDomainThermostat));
                NormalDist<float> norm;
                rng.restart(static_cast<uint64_t>(tcStep), 0ULL);
                const float rr                = norm(rng);
                const float sumN              = vrescaleSumNoises<float>(
                        static_cast<float>(params->nrdf[g]) - 1.0f, rng, norm);
                state->rngVRescale[off][g][0] = rr;
                state->rngVRescale[off][g][1] = sumN;
                const float  ekRef1           = static_cast<float>(0.5 * params->refT[g] * c_boltz);
                const float  ekRef            = static_cast<float>(static_cast<double>(ekRef1) * params->nrdf[g]);
                const float  ndeg             = static_cast<float>(params->nrdf[g]);
                const float  noise            = sumN + rr * rr;
                const double facD             = state->vFac[g];
                const double oneMinusF        = 1.0 - facD;
                state->vC1[off][g]            = oneMinusF
                                     * (static_cast<double>(ekRef) * static_cast<double>(noise)
                                        / static_cast<double>(ndeg));
                state->vC2[off][g] = 2.0 * static_cast<double>(rr)
                                     * sqrt(static_cast<double>(ekRef) / static_cast<double>(ndeg)
                                            * oneMinusF * facD);
            }
        }
    }
}

namespace detail
{

static_assert((c_couplingBlockSize % 32) == 0, "c_couplingBlockSize must be a multiple of 32");
constexpr int kCouplingNumWarps = c_couplingBlockSize / 32;

__device__ __forceinline__ double warpSumDouble(double val)
{
    const unsigned mask = 0xffffffffU;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        val += __shfl_down_sync(mask, val, off);
    }
    return val;
}

__device__ __forceinline__ void warpStoreDouble(float fval, int lane, int warp, double* dstRow)
{
    const double val = warpSumDouble(static_cast<double>(fval));
    if (lane == 0) dstRow[warp] = val;
}

GMX5X_HD constexpr int compPerGroupForMode(EkinReduceMode mode)
{
    return (mode == EkinReduceMode::Trace1) ? 1 : ((mode == EkinReduceMode::Diag3) ? 3 : 6);
}

// Explicit scalar-register per-thread kinetic-energy accumulators (avoids nvcc local-memory
// stack frames for dynamic `locEk[base + k]` indexing on MaxTcGroups == 1 and 2).
template<int MaxTcGroups, EkinReduceMode Mode>
struct ThreadEkinAccum
{
    static constexpr int kComp  = compPerGroupForMode(Mode);
    static constexpr int kSlots = MaxTcGroups * kComp;
    float                v[kSlots];

    __device__ __forceinline__ ThreadEkinAccum()
    {
#pragma unroll
        for (int i = 0; i < kSlots; ++i) v[i] = 0.0f;
    }
    __device__ __forceinline__ void add(int grp, float hmf, float vx, float vy, float vz)
    {
        const int base = grp * kComp;
        v[base + 0] += hmf * vx * vx;
        v[base + 1] += hmf * vy * vy;
        v[base + 2] += hmf * vz * vz;
        if constexpr (Mode == EkinReduceMode::Full6)
        {
            v[base + 3] += hmf * vx * vy;
            v[base + 4] += hmf * vx * vz;
            v[base + 5] += hmf * vy * vz;
        }
    }
    __device__ __forceinline__ void storeWarps(int lane, int warp, double shWarp[][kCouplingNumWarps], int useSlots) const
    {
        for (int k = 0; k < useSlots; ++k) warpStoreDouble(v[k], lane, warp, shWarp[k]);
    }
};

template<>
struct ThreadEkinAccum<1, EkinReduceMode::Trace1>
{
    static constexpr int kComp  = 1;
    static constexpr int kSlots = 1;
    float                tr     = 0.0f;

    __device__ __forceinline__ void add(int, float hmf, float vx, float vy, float vz)
    {
        tr += hmf * (vx * vx + vy * vy + vz * vz);
    }
    __device__ __forceinline__ void storeWarps(int lane, int warp, double shWarp[][kCouplingNumWarps], int) const
    {
        warpStoreDouble(tr, lane, warp, shWarp[0]);
    }
};

template<>
struct ThreadEkinAccum<1, EkinReduceMode::Diag3>
{
    static constexpr int kComp  = 3;
    static constexpr int kSlots = 3;
    float                e0 = 0.0f, e1 = 0.0f, e2 = 0.0f;

    __device__ __forceinline__ void add(int, float hmf, float vx, float vy, float vz)
    {
        e0 += hmf * vx * vx;
        e1 += hmf * vy * vy;
        e2 += hmf * vz * vz;
    }
    __device__ __forceinline__ void storeWarps(int lane, int warp, double shWarp[][kCouplingNumWarps], int) const
    {
        warpStoreDouble(e0, lane, warp, shWarp[0]);
        warpStoreDouble(e1, lane, warp, shWarp[1]);
        warpStoreDouble(e2, lane, warp, shWarp[2]);
    }
};

template<>
struct ThreadEkinAccum<1, EkinReduceMode::Full6>
{
    static constexpr int kComp  = 6;
    static constexpr int kSlots = 6;
    float                e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f, e4 = 0.0f, e5 = 0.0f;

    __device__ __forceinline__ void add(int, float hmf, float vx, float vy, float vz)
    {
        e0 += hmf * vx * vx;
        e1 += hmf * vy * vy;
        e2 += hmf * vz * vz;
        e3 += hmf * vx * vy;
        e4 += hmf * vx * vz;
        e5 += hmf * vy * vz;
    }
    __device__ __forceinline__ void storeWarps(int lane, int warp, double shWarp[][kCouplingNumWarps], int) const
    {
        warpStoreDouble(e0, lane, warp, shWarp[0]);
        warpStoreDouble(e1, lane, warp, shWarp[1]);
        warpStoreDouble(e2, lane, warp, shWarp[2]);
        warpStoreDouble(e3, lane, warp, shWarp[3]);
        warpStoreDouble(e4, lane, warp, shWarp[4]);
        warpStoreDouble(e5, lane, warp, shWarp[5]);
    }
};

template<>
struct ThreadEkinAccum<2, EkinReduceMode::Diag3>
{
    static constexpr int kComp  = 3;
    static constexpr int kSlots = 6;
    float                a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float                b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;

    __device__ __forceinline__ void add(int grp, float hmf, float vx, float vy, float vz)
    {
        const float ex = hmf * vx * vx;
        const float ey = hmf * vy * vy;
        const float ez = hmf * vz * vz;
        if (grp == 0)
        {
            a0 += ex; a1 += ey; a2 += ez;
        }
        else
        {
            b0 += ex; b1 += ey; b2 += ez;
        }
    }
    __device__ __forceinline__ void storeWarps(int lane, int warp, double shWarp[][kCouplingNumWarps], int) const
    {
        warpStoreDouble(a0, lane, warp, shWarp[0]);
        warpStoreDouble(a1, lane, warp, shWarp[1]);
        warpStoreDouble(a2, lane, warp, shWarp[2]);
        warpStoreDouble(b0, lane, warp, shWarp[3]);
        warpStoreDouble(b1, lane, warp, shWarp[4]);
        warpStoreDouble(b2, lane, warp, shWarp[5]);
    }
};

template<>
struct ThreadEkinAccum<2, EkinReduceMode::Full6>
{
    static constexpr int kComp  = 6;
    static constexpr int kSlots = 12;
    float                a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    float                b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f;

    __device__ __forceinline__ void add(int grp, float hmf, float vx, float vy, float vz)
    {
        const float exx = hmf * vx * vx;
        const float eyy = hmf * vy * vy;
        const float ezz = hmf * vz * vz;
        const float exy = hmf * vx * vy;
        const float exz = hmf * vx * vz;
        const float eyz = hmf * vy * vz;
        if (grp == 0)
        {
            a0 += exx; a1 += eyy; a2 += ezz; a3 += exy; a4 += exz; a5 += eyz;
        }
        else
        {
            b0 += exx; b1 += eyy; b2 += ezz; b3 += exy; b4 += exz; b5 += eyz;
        }
    }
    __device__ __forceinline__ void storeWarps(int lane, int warp, double shWarp[][kCouplingNumWarps], int) const
    {
        warpStoreDouble(a0, lane, warp, shWarp[0]);
        warpStoreDouble(a1, lane, warp, shWarp[1]);
        warpStoreDouble(a2, lane, warp, shWarp[2]);
        warpStoreDouble(a3, lane, warp, shWarp[3]);
        warpStoreDouble(a4, lane, warp, shWarp[4]);
        warpStoreDouble(a5, lane, warp, shWarp[5]);
        warpStoreDouble(b0, lane, warp, shWarp[6]);
        warpStoreDouble(b1, lane, warp, shWarp[7]);
        warpStoreDouble(b2, lane, warp, shWarp[8]);
        warpStoreDouble(b3, lane, warp, shWarp[9]);
        warpStoreDouble(b4, lane, warp, shWarp[10]);
        warpStoreDouble(b5, lane, warp, shWarp[11]);
    }
};

// Commits ekinAccum -> ekinh (rolling old ekinh -> ekinhOld) and handles Full6 -> Trace1 safely.
template<EkinReduceMode Mode>
__device__ __forceinline__ void commitHalfStepEkinL2(CouplingState& s, int ngtc)
{
    if constexpr (Mode == EkinReduceMode::Trace1)
    {
        const double ek   = __ldcg(&s.ekinAccum[0][0]);
        const double prev = s.ekinh[0][0] + s.ekinh[0][1] + s.ekinh[0][2];
        s.ekinhOld[0][0]  = s.haveEkinhOld ? prev : ek;
        s.ekinhOld[0][1]  = 0.0;
        s.ekinhOld[0][2]  = 0.0;
        s.ekinh[0][0]     = ek;
        s.ekinh[0][1]     = 0.0;
        s.ekinh[0][2]     = 0.0;
        s.haveEkinhOld    = 1;
    }
    else if constexpr (Mode == EkinReduceMode::Diag3)
    {
        for (int g = 0; g < ngtc; ++g)
        {
#pragma unroll
            for (int k = 0; k < 3; ++k)
            {
                const double val = __ldcg(&s.ekinAccum[g][k]);
                s.ekinhOld[g][k] = s.haveEkinhOld ? s.ekinh[g][k] : val;
                s.ekinh[g][k]    = val;
            }
        }
        s.haveEkinhOld = 1;
    }
    else
    {
        for (int g = 0; g < ngtc; ++g)
        {
#pragma unroll
            for (int k = 0; k < 6; ++k) s.ekinAccum[g][k] = __ldcg(&s.ekinAccum[g][k]);
        }
        commitHalfStepEkin(s, ngtc);
    }
}

template<EkinReduceMode Mode>
__device__ __forceinline__ void zeroEkinAccumL2(CouplingState& s, int ngtc)
{
    if constexpr (Mode == EkinReduceMode::Trace1)
    {
        s.ekinAccum[0][0] = 0.0;
    }
    else if constexpr (Mode == EkinReduceMode::Diag3)
    {
        for (int g = 0; g < ngtc; ++g)
        {
            s.ekinAccum[g][0] = 0.0;
            s.ekinAccum[g][1] = 0.0;
            s.ekinAccum[g][2] = 0.0;
        }
    }
    else
    {
        for (int g = 0; g < ngtc; ++g)
        {
#pragma unroll
            for (int k = 0; k < 6; ++k) s.ekinAccum[g][k] = 0.0;
        }
    }
}

template<EkinReduceMode Mode>
__device__ __forceinline__ double computePressureFast(const CouplingParams& p,
                                                      CouplingState&        s,
                                                      int                   ngtc,
                                                      const double*         forceVir6,
                                                      const double*         shakeVir6,
                                                      double&               fv0,
                                                      double&               fv1,
                                                      double&               fv2,
                                                      double&               sv0,
                                                      double&               sv1,
                                                      double&               sv2)
{
    s.lastBox[0]            = s.box[0];
    s.lastBox[1]            = s.box[1];
    s.lastBox[2]            = s.box[2];
    const double vol        = s.lastBox[0] * s.lastBox[1] * s.lastBox[2];
    const double invSqrtVol = fastRsqrtDouble(vol);
    const double invVol     = invSqrtVol * invSqrtVol;
    if constexpr (Mode == EkinReduceMode::Trace1)
    {
        const double ekFull = 0.5 * (s.ekinh[0][0] + s.ekinhOld[0][0]);
        const double virTr  = (fv0 + sv0) + (fv1 + sv1) + (fv2 + sv2);
        s.ekinFullScalar    = ekFull;
        s.scalarPres        = (ekFull - virTr) * (c_presfac * (2.0 / 3.0) * invVol);
    }
    else if constexpr (Mode == EkinReduceMode::Diag3)
    {
        double ekt0 = 0.0, ekt1 = 0.0, ekt2 = 0.0;
        for (int g = 0; g < ngtc; ++g)
        {
            if (p.nrdf[g] > 0.0)
            {
                const double f0 = 0.5 * (s.ekinh[g][0] + s.ekinhOld[g][0]);
                const double f1 = 0.5 * (s.ekinh[g][1] + s.ekinhOld[g][1]);
                const double f2 = 0.5 * (s.ekinh[g][2] + s.ekinhOld[g][2]);
                s.ekinf[g][0]   = f0;
                s.ekinf[g][1]   = f1;
                s.ekinf[g][2]   = f2;
                ekt0 += f0;
                ekt1 += f1;
                ekt2 += f2;
            }
        }
        s.ekinTotal[0]   = ekt0;
        s.ekinTotal[1]   = ekt1;
        s.ekinTotal[2]   = ekt2;
        s.ekinFullScalar = ekt0 + ekt1 + ekt2;
        const double fac = c_presfac * 2.0 * invVol;
        s.pres[0]        = (ekt0 - (fv0 + sv0)) * fac;
        s.pres[1]        = (ekt1 - (fv1 + sv1)) * fac;
        s.pres[2]        = (ekt2 - (fv2 + sv2)) * fac;
        s.scalarPres     = (s.pres[0] + s.pres[1] + s.pres[2]) / 3.0;
    }
    else
    {
        static constexpr double kZero[6] = { 0, 0, 0, 0, 0, 0 };
        const double            fv[6]    = { fv0, fv1, fv2,
                                             (forceVir6 != nullptr) ? __ldcg(&forceVir6[3]) : 0.0,
                                             (forceVir6 != nullptr) ? __ldcg(&forceVir6[4]) : 0.0,
                                             (forceVir6 != nullptr) ? __ldcg(&forceVir6[5]) : 0.0 };
        const double*           sv       = (shakeVir6 != nullptr) ? shakeVir6 : kZero;
        computeFullEkinAndPressure(p, s, fv, sv);
    }
    return invSqrtVol;
}

// 2-level warp-shuffle reduction into state->ekinAccum/vcmAccum + last-block L2 retirement.
// Returns true ONLY for thread 0 of the single last-retiring block.
template<int MaxTcGroups, bool ComputeVcm, EkinReduceMode Mode>
__device__ __forceinline__ bool reduceAndRetire(const ThreadEkinAccum<MaxTcGroups, Mode>& acc,
                                                double                                    px,
                                                double                                    py,
                                                double                                    pz,
                                                double                                    mtot,
                                                int                                       ngtc,
                                                CouplingState* __restrict__               state)
{
    constexpr int kComp      = compPerGroupForMode(Mode);
    constexpr int kEkinSlots = MaxTcGroups * kComp;
    constexpr int kTotSlots  = kEkinSlots + (ComputeVcm ? 4 : 0);
    __shared__ double shWarp[kTotSlots][kCouplingNumWarps];

    const int lane     = threadIdx.x & 31;
    const int warp     = threadIdx.x >> 5;
    const int useSlots = (MaxTcGroups == 1) ? kComp : (ngtc * kComp);

    acc.storeWarps(lane, warp, shWarp, useSlots);
    if constexpr (ComputeVcm)
    {
        px   = warpSumDouble(px);
        py   = warpSumDouble(py);
        pz   = warpSumDouble(pz);
        mtot = warpSumDouble(mtot);
        if (lane == 0)
        {
            shWarp[kEkinSlots + 0][warp] = px;
            shWarp[kEkinSlots + 1][warp] = py;
            shWarp[kEkinSlots + 2][warp] = pz;
            shWarp[kEkinSlots + 3][warp] = mtot;
        }
    }
    else
    {
        (void)px; (void)py; (void)pz; (void)mtot;
    }
    __syncthreads();

    if constexpr (Mode == EkinReduceMode::Trace1 && !ComputeVcm)
    {
        if (threadIdx.x == 0)
        {
            double sum = 0.0;
#pragma unroll
            for (int w = 0; w < kCouplingNumWarps; ++w) sum += shWarp[0][w];
            atomicAdd(&state->ekinAccum[0][0], sum);
        }
    }
    else
    {
        if (threadIdx.x < useSlots)
        {
            double sum = 0.0;
#pragma unroll
            for (int w = 0; w < kCouplingNumWarps; ++w) sum += shWarp[threadIdx.x][w];
            atomicAdd(&state->ekinAccum[threadIdx.x / kComp][threadIdx.x % kComp], sum);
        }
        else if constexpr (ComputeVcm)
        {
            const int c = threadIdx.x - useSlots;
            if (c < 4)
            {
                double sum = 0.0;
#pragma unroll
                for (int w = 0; w < kCouplingNumWarps; ++w) sum += shWarp[kEkinSlots + c][w];
                atomicAdd(&state->vcmAccum[c], sum);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x != 0) return false;
    __threadfence();
    if (atomicAdd(&state->retireCount, 1U) != static_cast<unsigned int>(gridDim.x) - 1U) return false;
    __threadfence();
    return true;
}

} // namespace detail

__device__ __noinline__ void updateCRescaleSlow(const CouplingParams& p,
                                                CouplingState&        s,
                                                int64_t               step,
                                                const double          fv[6],
                                                const double          sv[6])
{
    updateCRescale<float>(p, s, step, fv, sv);
}

__device__ __noinline__ void updateVRescaleSlow(const CouplingParams& p,
                                                CouplingState&        s,
                                                int64_t               step)
{
    updateVRescale<float>(p, s, step);
}

// Single-kernel fused L2 coupling epilogue using last-block atomic retirement.
// Replaces up to 6 separate CUDA graph nodes (zeroAccum + reduce + finalizeVcm +
// updatePcouple + next-step updateVRescale + recordRawEnergy) with ONE kernel launch,
// and self-zeros ekinAccum/vcmAccum/retireCount before returning.
//
// PrecomputeNextVRescale = true on steps where (step % nsttcouple == 0), so lambda for
// step+1 is already sitting in state->lambda[] with ZERO kernel node on step+1!
template<int            MaxTcGroups,
         bool           ComputeVcm,
         bool           DoPressure,
         bool           DoCRescale,
         bool           PrecomputeNextVRescale,
         bool           RecordRawEnergy,
         bool           CachedRngOnly = false,
         EkinReduceMode Mode          = EkinReduceMode::Full6>
__launch_bounds__(c_couplingBlockSize) __global__
        void fusedReduceAndCoupleFloat4Kernel(int                                numSlots,
                                              const float4* __restrict__         vSlot,
                                              const int* __restrict__            origOfSlot,
                                              const float* __restrict__          massOrig,
                                              const unsigned short* __restrict__ tcGroupSlot,
                                              const unsigned short* __restrict__ tcGroupOrig,
                                              const CouplingParams* __restrict__ params,
                                              CouplingState* __restrict__        state,
                                              const double* __restrict__         forceVir6,
                                              const double* __restrict__         shakeVir6,
                                              const double* __restrict__         potTerms6,
                                              const float* __restrict__          constrRmsd,
                                              RawEnergySample* __restrict__      ringBuf,
                                              int* __restrict__                  ringCount,
                                              int                                ringCap,
                                              int                                offsetInEpoch)
{
    static_assert(MaxTcGroups >= 1 && MaxTcGroups <= c_maxTcGroups, "Invalid MaxTcGroups");
    static_assert(Mode != EkinReduceMode::Trace1 || MaxTcGroups == 1, "Trace1 requires MaxTcGroups == 1");
    static_assert(!RecordRawEnergy || Mode == EkinReduceMode::Full6, "RecordRawEnergy requires EkinReduceMode::Full6");
    constexpr bool SingleTcGroup = (MaxTcGroups == 1);

    detail::ThreadEkinAccum<MaxTcGroups, Mode> acc;
    [[maybe_unused]] double px = 0.0, py = 0.0, pz = 0.0, mtot = 0.0;

    const int stride = blockDim.x * gridDim.x;
    for (int slot = blockIdx.x * blockDim.x + threadIdx.x; slot < numSlots; slot += stride)
    {
        const float4 vi   = vSlot[slot];
        const float  invM = vi.w;
        if (invM <= 0.0f) continue;
        // Cached FP32 mass load or __frcp_rn (0-ULP bit-exact for all Martini 3 masses 36..159.8);
        // widened to FP64 before warp shuffle (only 1..3 atoms/thread on System A).
        const float mf  = (massOrig != nullptr) ? __ldg(&massOrig[origOfSlot[slot]]) : __frcp_rn(invM);
        const float hmf = 0.5f * mf;
        int         grp = 0;
        if constexpr (!SingleTcGroup)
        {
            grp = (tcGroupSlot != nullptr) ? static_cast<int>(tcGroupSlot[slot])
                                           : static_cast<int>(__ldg(&tcGroupOrig[origOfSlot[slot]]));
        }
        acc.add(grp, hmf, vi.x, vi.y, vi.z);
        if constexpr (ComputeVcm)
        {
            const double m = static_cast<double>(mf);
            px += m * static_cast<double>(vi.x);
            py += m * static_cast<double>(vi.y);
            pz += m * static_cast<double>(vi.z);
            mtot += m;
        }
    }

    const int ngtc = SingleTcGroup ? 1 : params->ngtc;
    if (!detail::reduceAndRetire<MaxTcGroups, ComputeVcm, Mode>(acc, px, py, pz, mtot, ngtc, state))
    {
        return;
    }

    detail::commitHalfStepEkinL2<Mode>(*state, ngtc);

    if constexpr (ComputeVcm)
    {
        const double mx = __ldcg(&state->vcmAccum[0]);
        const double my = __ldcg(&state->vcmAccum[1]);
        const double mz = __ldcg(&state->vcmAccum[2]);
        const double mm = __ldcg(&state->vcmAccum[3]);
        if (mm > 0.0)
        {
            state->vcm[0] = static_cast<float>(mx / mm);
            state->vcm[1] = static_cast<float>(my / mm);
            state->vcm[2] = static_cast<float>(mz / mm);
        }
        else
        {
            state->vcm[0] = state->vcm[1] = state->vcm[2] = 0.0f;
        }
    }

    const int64_t step       = state->epochStartStep + static_cast<int64_t>(offsetInEpoch);
    const bool    cacheValid = (state->rngCacheEpochStart == state->epochStartStep
                                && offsetInEpoch >= 0 && offsetInEpoch < 64);
    (void)step;
    (void)cacheValid;
    [[maybe_unused]] double fv0 = 0.0, fv1 = 0.0, fv2 = 0.0;
    [[maybe_unused]] double sv0 = 0.0, sv1 = 0.0, sv2 = 0.0;
    [[maybe_unused]] double invSqrtVol = 0.0;
    (void)fv0; (void)fv1; (void)fv2; (void)sv0; (void)sv1; (void)sv2; (void)invSqrtVol;
    if constexpr (DoPressure || DoCRescale)
    {
        if (forceVir6 != nullptr)
        {
            fv0 = __ldcg(&forceVir6[0]);
            fv1 = __ldcg(&forceVir6[1]);
            fv2 = __ldcg(&forceVir6[2]);
        }
        if (shakeVir6 != nullptr)
        {
            sv0 = __ldcg(&shakeVir6[0]);
            sv1 = __ldcg(&shakeVir6[1]);
            sv2 = __ldcg(&shakeVir6[2]);
        }
        invSqrtVol = detail::computePressureFast<Mode>(
                *params, *state, ngtc, forceVir6, shakeVir6, fv0, fv1, fv2, sv0, sv1, sv2);
    }
    if constexpr (DoCRescale)
    {
        if (cacheValid && params->pcoupleType != PCoupleType::None && params->nstpcouple > 0
            && (step % params->nstpcouple) == 0)
        {
            applyCRescaleCachedFast(*params, *state, offsetInEpoch, fv0, fv1, fv2, sv0, sv1, sv2, invSqrtVol);
        }
        else if constexpr (CachedRngOnly)
        {
            if (params->pcoupleType != PCoupleType::None && params->nstpcouple > 0
                && (step % params->nstpcouple) == 0)
            {
                atomicAdd(&state->rngCacheMissCount, 1U);
            }
            state->mu[0] = state->mu[1] = state->mu[2] = 1.0f;
            state->invMu[0] = state->invMu[1] = state->invMu[2] = 1.0f;
        }
        else
        {
            static constexpr double kZero[6] = { 0, 0, 0, 0, 0, 0 };
            const double*           fvPtr    = (forceVir6 != nullptr) ? forceVir6 : kZero;
            const double*           svPtr    = (shakeVir6 != nullptr) ? shakeVir6 : kZero;
            updateCRescaleSlow(*params, *state, step, fvPtr, svPtr);
        }
    }
    else
    {
        state->mu[0] = state->mu[1] = state->mu[2] = 1.0f;
        state->invMu[0] = state->invMu[1] = state->invMu[2] = 1.0f;
    }
    // IMPORTANT (matches md.cpp:1903): record RawEnergySample (incl. thermIntegral for `step`)
    // BEFORE PrecomputeNextVRescale advances thermIntegral for `step + 1`!
    // Note: md.cpp:1836 C-rescale does NOT modify ekind->tcstat[g].ekinh, so calling
    // updateVRescale(..., step + 1) after updateCRescale reads the exact same ekinh as md.cpp:1471.
    if constexpr (RecordRawEnergy)
    {
        const int idx = *ringCount;
        if (ringBuf != nullptr && idx < ringCap)
        {
            RawEnergySample& out = ringBuf[idx];
            out.step             = step;
            for (int k = 0; k < 6; ++k)
            {
                out.potTerms[k] = (potTerms6 != nullptr) ? __ldcg(&potTerms6[k]) : 0.0;
                out.forceVir[k] = (forceVir6 != nullptr) ? __ldcg(&forceVir6[k]) : 0.0;
                out.shakeVir[k] = (shakeVir6 != nullptr) ? __ldcg(&shakeVir6[k]) : 0.0;
                out.pres[k]     = state->pres[k];
            }
            for (int g = 0; g < c_maxTcGroups; ++g)
            {
                for (int k = 0; k < 6; ++k)
                {
                    out.ekinf[g][k] = (g < ngtc) ? state->ekinf[g][k] : 0.0;
                    out.ekinh[g][k] = (g < ngtc) ? state->ekinh[g][k] : 0.0;
                }
                out.thermIntegral[g] = (g < ngtc) ? state->thermIntegral[g] : 0.0;
                out.lambda[g]        = (g < ngtc) ? appliedLambdaForStep(*state, g, step) : 1.0f;
            }
            for (int d = 0; d < 3; ++d) out.lastBox[d] = state->lastBox[d];
            out.barosIntegral = state->barosIntegral;
            out.constrRmsd    = (constrRmsd != nullptr) ? constrRmsd[0] : 0.0f;
            out._pad          = 0;
#ifdef GMX5X_EWALD
            out.coulRecip     = (potTerms6 != nullptr) ? __ldcg(&potTerms6[6]) : 0.0;
#endif
            *ringCount        = idx + 1;
        }
    }
    if constexpr (PrecomputeNextVRescale)
    {
        for (int g = 0; g < ngtc; ++g)
        {
            state->prevThermIntegral[g] = state->thermIntegral[g];
            state->prevLambda[g]        = state->lambda[g];
        }
        state->prevTcForStep        = state->precomputedTcForStep;
        state->precomputedTcForStep = step + 1;
        if (cacheValid && params->nsttcouple > 0 && (step % params->nsttcouple) == 0)
        {
            for (int g = 0; g < ngtc; ++g)
            {
                applyVRescaleGroupCachedFast(*params, *state, g, offsetInEpoch);
            }
        }
        else if constexpr (CachedRngOnly)
        {
            if (params->nsttcouple > 0 && (step % params->nsttcouple) == 0)
            {
                atomicAdd(&state->rngCacheMissCount, 1U);
            }
            for (int g = 0; g < ngtc; ++g) state->lambda[g] = 1.0f;
        }
        else
        {
            updateVRescaleSlow(*params, *state, step + 1);
        }
    }

    // Self-zero accumulators & retirement counter for the next reduction step.
    detail::zeroEkinAccumL2<Mode>(*state, ngtc);
    if constexpr (ComputeVcm)
    {
        for (int c = 0; c < 4; ++c) state->vcmAccum[c] = 0.0;
    }
    state->retireCount = 0U;
}

// Standalone half-step kinetic-energy reduction + commit kernel (self-zeroing) for optional
// async sibling-stream overlap of pre-coupling half-step KE (e.g. Sys B step % 5 == 4, Sys A
// step % 10 == 9) behind step s+1's NB+bonded kernels (which never touch vSlot).
// Synchronize the sibling stream before step s+1's coupling epilogue or pre-update snapshot!
template<int MaxTcGroups, EkinReduceMode Mode = EkinReduceMode::Trace1>
__launch_bounds__(c_couplingBlockSize) __global__
        void reduceEkinOnlyFloat4Kernel(int                                numSlots,
                                        const float4* __restrict__         vSlot,
                                        const int* __restrict__            origOfSlot,
                                        const float* __restrict__          massOrig,
                                        const unsigned short* __restrict__ tcGroupSlot,
                                        const unsigned short* __restrict__ tcGroupOrig,
                                        int                                ngtc,
                                        CouplingState* __restrict__        state)
{
    static_assert(MaxTcGroups >= 1 && MaxTcGroups <= c_maxTcGroups, "Invalid MaxTcGroups");
    static_assert(Mode != EkinReduceMode::Trace1 || MaxTcGroups == 1, "Trace1 requires MaxTcGroups == 1");
    constexpr bool SingleTcGroup = (MaxTcGroups == 1);

    detail::ThreadEkinAccum<MaxTcGroups, Mode> acc;
    const int stride = blockDim.x * gridDim.x;
    for (int slot = blockIdx.x * blockDim.x + threadIdx.x; slot < numSlots; slot += stride)
    {
        const float4 vi   = vSlot[slot];
        const float  invM = vi.w;
        if (invM <= 0.0f) continue;
        const float mf  = (massOrig != nullptr) ? __ldg(&massOrig[origOfSlot[slot]]) : __frcp_rn(invM);
        int         grp = 0;
        if constexpr (!SingleTcGroup)
        {
            grp = (tcGroupSlot != nullptr) ? static_cast<int>(tcGroupSlot[slot])
                                           : static_cast<int>(__ldg(&tcGroupOrig[origOfSlot[slot]]));
        }
        acc.add(grp, 0.5f * mf, vi.x, vi.y, vi.z);
    }

    const int nG = SingleTcGroup ? 1 : ngtc;
    if (!detail::reduceAndRetire<MaxTcGroups, false, Mode>(acc, 0.0, 0.0, 0.0, 0.0, nG, state))
    {
        return;
    }
    detail::commitHalfStepEkinL2<Mode>(*state, nG);
    detail::zeroEkinAccumL2<Mode>(*state, nG);
    state->retireCount = 0U;
}

namespace detail
{

// Per-warp fractional coordinate packer matching float-rounded orthorhombic box diagonal
// (sx = float(box[d]) * 0x1p-32f). Avoids __syncthreads(), shared memory, and 1/64-rate
// per-atom FP64 arithmetic on consumer GPUs.
//   - Default: pure FP32 double-float compensated 16/16 split (<= 1 ULP of uint32 = 4.67e-9 nm
//     on a 20 nm box, unbiased, valid for |x| < 32768 * box[d], bitwise identical to
//     neon_i16_nb.cuh launchPackU32Ghost / packU32GhostSlot).
//   - GMX5X_PACK_U32_MAGIC32: same 16/16 split using 0x1.8p23f magic-add rounding (zero F2I/FRND
//     XU/SFU ops; requires |x| < 64 * box[d], always satisfied after periodic putInBox).
//   - GMX5X_PACK_U32_FP64: exact FP64 __double2ll_rn(double(x) * (0x1p32 / double(float(box[d])))).
struct FracPackScale
{
#ifdef GMX5X_PACK_U32_FP64
    double ix = 0.0, iy = 0.0, iz = 0.0;
#else
    float sHix = 0.0f, sLox = 0.0f, sHi16x = 0.0f;
    float sHiy = 0.0f, sLoy = 0.0f, sHi16y = 0.0f;
    float sHiz = 0.0f, sLoz = 0.0f, sHi16z = 0.0f;
#endif

    // Must be called by all 32 lanes of a warp before any early return on thread index.
    __device__ __forceinline__ void loadWarp(const double* __restrict__ box)
    {
        const int lane = threadIdx.x & 31;
#ifdef GMX5X_PACK_U32_FP64
        double v = 0.0;
        if (lane < 3 && box != nullptr)
        {
            const double bf = static_cast<double>(static_cast<float>(box[lane]));
            v               = (bf > 0.0) ? (0x1p32 / bf) : 0.0;
        }
        ix = __shfl_sync(0xffffffffU, v, 0);
        iy = __shfl_sync(0xffffffffU, v, 1);
        iz = __shfl_sync(0xffffffffU, v, 2);
#else
        float h = 0.0f, l = 0.0f;
        if (lane < 3 && box != nullptr)
        {
            const float bf = static_cast<float>(box[lane]);
            if (bf > 0.0f)
            {
                const float r  = __frcp_rn(bf);
                const float lo = __fmul_rn(__fmaf_rn(-r, bf, 1.0f), r);
                h              = __fmul_rn(r, 0x1p32f);
                l              = __fmul_rn(lo, 0x1p32f);
            }
        }
        sHix   = __shfl_sync(0xffffffffU, h, 0);
        sLox   = __shfl_sync(0xffffffffU, l, 0);
        sHi16x = __fmul_rn(sHix, 0x1p-16f);
        sHiy   = __shfl_sync(0xffffffffU, h, 1);
        sLoy   = __shfl_sync(0xffffffffU, l, 1);
        sHi16y = __fmul_rn(sHiy, 0x1p-16f);
        sHiz   = __shfl_sync(0xffffffffU, h, 2);
        sLoz   = __shfl_sync(0xffffffffU, l, 2);
        sHi16z = __fmul_rn(sHiz, 0x1p-16f);
#endif
    }

#ifndef GMX5X_PACK_U32_FP64
    __device__ __forceinline__ static unsigned packCoord(float x, float sHi, float sLo, float sHi16)
    {
#    ifdef GMX5X_PACK_U32_MAGIC32
        const float m1  = __fmaf_rn(x, sHi16, 0x1.8p23f);
        const float tf  = __fsub_rn(m1, 0x1.8p23f);
        const float rem = __fmaf_rn(x, sLo, __fmaf_rn(x, sHi, __fmul_rn(tf, -0x1p16f)));
        const float m2  = __fadd_rn(rem, 0x1.8p23f);
        return (__float_as_uint(m1) << 16U) + (__float_as_uint(m2) - 0x4b400000U);
#    else
        const float tf  = rintf(__fmul_rn(x, sHi16));
        const float rem = __fmaf_rn(x, sLo, __fmaf_rn(x, sHi, __fmul_rn(tf, -0x1p16f)));
        return (static_cast<unsigned>(__float2int_rn(tf)) << 16U)
               + static_cast<unsigned>(__float2int_rn(rem));
#    endif
    }
#endif

    __device__ __forceinline__ void
    storeGhost(float4 xi, int slot, int numAtoms, int pPad, uint4* __restrict__ pBase) const
    {
#ifdef GMX5X_PACK_U32_FP64
        const uint4 u = make_uint4(
                static_cast<unsigned>(__double2ll_rn(static_cast<double>(xi.x) * ix)),
                static_cast<unsigned>(__double2ll_rn(static_cast<double>(xi.y) * iy)),
                static_cast<unsigned>(__double2ll_rn(static_cast<double>(xi.z) * iz)),
                __float_as_uint(xi.w));
#else
        const uint4 u = make_uint4(packCoord(xi.x, sHix, sLox, sHi16x),
                                   packCoord(xi.y, sHiy, sLoy, sHi16y),
                                   packCoord(xi.z, sHiz, sLoz, sHi16z),
                                   __float_as_uint(xi.w));
#endif
        pBase[slot] = u;
        if (slot < pPad) pBase[numAtoms + slot] = u;
        if (slot >= numAtoms - pPad) pBase[slot - numAtoms] = u;
    }
};

} // namespace detail

// Single-pass fused Stop-CM (v -= vcm) followed by C-rescale (x *= mu, v *= invMu), with optional
// ghost-padded Anton-style uint32 fractional coordinate packing (WriteFracU32) of the scaled x,
// OR selective x scaling (ScaleSelectedOnly) for NativeFracU32 where p = x / box is invariant
// under C-rescale so unbonded water xSlot is neither read nor written (only vSlot and selected
// bonded xSlot atoms are scaled). If typeSlot != nullptr (1 B/atom, populated once per NS), reads
// typeSlot[slot] instead of 16-B pBase[slot].w to minimize L1/L2 traffic.
// Matches md.cpp exact order in 1 global-memory pass while preserving .w payloads.
// If box == nullptr when WriteFracU32 is true, falls back to state->box.
template<bool DoStopCM, bool DoScale, bool WriteFracU32 = false, bool ScaleSelectedOnly = false>
__launch_bounds__(c_couplingBlockSize) __global__
        void postCoupleScaleAndStopCmFloat4Kernel(
                int                                                numSlots,
                float4* __restrict__                               xSlot,
                float4* __restrict__                               vSlot,
                const CouplingState* __restrict__                  state,
                [[maybe_unused]] const double* __restrict__        box           = nullptr,
                [[maybe_unused]] uint4* __restrict__               pBase         = nullptr,
                [[maybe_unused]] int                               pPad          = 0,
                [[maybe_unused]] unsigned                          scaleTypeMask = ~0U,
                [[maybe_unused]] const unsigned char* __restrict__ typeSlot      = nullptr)
{
    static_assert(!(ScaleSelectedOnly && WriteFracU32),
                  "ScaleSelectedOnly is for NativeFracU32 where pBase is C-rescale invariant");
    [[maybe_unused]] detail::FracPackScale fracScale;
    if constexpr (WriteFracU32)
    {
        const double* const boxPtr =
                (pBase != nullptr) ? ((box != nullptr) ? box : ((state != nullptr) ? state->box : nullptr))
                                   : nullptr;
        fracScale.loadWarp(boxPtr);
    }
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= numSlots) return;
    if constexpr (DoStopCM || DoScale)
    {
        float4 vi = vSlot[slot];
        if constexpr (DoStopCM)
        {
            vi.x -= state->vcm[0];
            vi.y -= state->vcm[1];
            vi.z -= state->vcm[2];
        }
        if constexpr (DoScale)
        {
            vi.x *= state->invMu[0];
            vi.y *= state->invMu[1];
            vi.z *= state->invMu[2];
            if constexpr (ScaleSelectedOnly)
            {
                const unsigned ti = (typeSlot != nullptr)
                                            ? static_cast<unsigned>(typeSlot[slot])
                                            : ((pBase != nullptr) ? pBase[slot].w : ~0U);
                if (xSlot != nullptr && (ti >= 32U || ((scaleTypeMask >> ti) & 1U) != 0U))
                {
                    float4 xi = xSlot[slot];
                    xi.x *= state->mu[0];
                    xi.y *= state->mu[1];
                    xi.z *= state->mu[2];
                    xSlot[slot] = xi; // preserves ljType in .w
                }
            }
            else
            {
                float4 xi = xSlot[slot];
                xi.x *= state->mu[0];
                xi.y *= state->mu[1];
                xi.z *= state->mu[2];
                xSlot[slot] = xi; // preserves ljType in .w
                if constexpr (WriteFracU32)
                {
                    if (pBase != nullptr) fracScale.storeGhost(xi, slot, numSlots, pPad, pBase);
                }
            }
        }
        else if constexpr (WriteFracU32)
        {
            if (pBase != nullptr) fracScale.storeGhost(xSlot[slot], slot, numSlots, pPad, pBase);
        }
        vSlot[slot] = vi; // preserves invMass in .w
    }
    else if constexpr (WriteFracU32)
    {
        if (pBase != nullptr) fracScale.storeGhost(xSlot[slot], slot, numSlots, pPad, pBase);
    }
}

// Ultra-fused step epilogue for UNCONSTRAINED systems (e.g. System B: 0 LINCS, 0 vsites).
// Combines leap-frog update + optional force-buffer zeroing + optional FP64 Ekin/VCM
// reduction + last-block commit/pressure/C-rescale/next-step V-rescale/RawEnergySample +
// self-zeroing of ekinAccum/vcmAccum/retireCount/forceVir6/potTerms6 into ONE kernel!
// Matches src/astra_pairlist.cuh CgSlots (float4 x, v, f; preserves x.w & v.w).
// Caller must zero fSlot, forceVir6, potTerms6 once before step 0.
template<int            MaxTcGroups,
         bool           ApplyLambda,
         bool           ZeroForce,
         bool           ReduceEkin,
         bool           ComputeVcm,
         bool           DoPressure,
         bool           DoCRescale,
         bool           PrecomputeNextVRescale,
         bool           RecordRawEnergy,
         bool           CachedRngOnly     = false,
         EkinReduceMode Mode              = EkinReduceMode::Full6,
         bool           ClearSelectedOnly = false,
         bool           WriteFracU32      = false,
         bool           NativeFracU32     = false>
__launch_bounds__(c_couplingBlockSize) __global__
        void fusedLeapFrogZeroFAndCoupleFloat4Kernel(int                                  numAtoms,
                                                     float4* __restrict__                 xSlot,
                                                     float4* __restrict__                 vSlot,
                                                     float4* __restrict__                 fSlot,
                                                     float                                dt,
                                                     const int* __restrict__              origOfSlot,
                                                     const float* __restrict__            massOrig,
                                                     const unsigned short* __restrict__   tcGroupSlot,
                                                     const unsigned short* __restrict__   tcGroupOrig,
                                                     const CouplingParams* __restrict__   params,
                                                     CouplingState* __restrict__          state,
                                                     double* __restrict__                 forceVir6,
                                                     const double* __restrict__           shakeVir6,
                                                     double* __restrict__                 potTerms6,
                                                     RawEnergySample* __restrict__        ringBuf,
                                                     int* __restrict__                    ringCount,
                                                     int                                  ringCap,
                                                     int                                  offsetInEpoch,
                                                     [[maybe_unused]] unsigned            clearTypeMask = ~0U,
                                                     [[maybe_unused]] uint4* __restrict__ pBase         = nullptr,
                                                     [[maybe_unused]] int                 pPad          = 0,
                                                     [[maybe_unused]] int* __restrict__   fracFailure   = nullptr)
{
    static_assert(MaxTcGroups >= 1 && MaxTcGroups <= c_maxTcGroups, "Invalid MaxTcGroups");
    static_assert(ReduceEkin
                          || (!ComputeVcm && !DoPressure && !DoCRescale && !PrecomputeNextVRescale
                              && !RecordRawEnergy),
                  "Coupling/recording flags require ReduceEkin=true");
    static_assert(!ReduceEkin || Mode != EkinReduceMode::Trace1 || MaxTcGroups == 1,
                  "Trace1 requires MaxTcGroups == 1");
    static_assert(!ReduceEkin || !RecordRawEnergy || Mode == EkinReduceMode::Full6,
                  "RecordRawEnergy requires EkinReduceMode::Full6");
    static_assert(!WriteFracU32 || !DoCRescale,
                  "WriteFracU32 requires !DoCRescale; launch standalone launchPackU32Ghost after PC");
    static_assert(!(NativeFracU32 && WriteFracU32),
                  "NativeFracU32 and WriteFracU32 are mutually exclusive");
    constexpr bool           SingleTcGroup = (MaxTcGroups == 1);
    constexpr EkinReduceMode kEffMode      = ReduceEkin ? Mode : EkinReduceMode::Full6;

    // Per-warp fractional packing scale (matches neon_i16_nb.cuh bit-for-bit; zero __syncthreads(),
    // zero shared memory, and zero per-atom FP64 arithmetic unless GMX5X_PACK_U32_FP64 is defined).
    // For NativeFracU32 (Anton sole-state U32 integration), all warps read the PRE-scale state->box
    // before the loop; even when DoCRescale is true, state->box is only mutated by the final retiring
    // block after reduceAndRetire, and p = x / box is exact invariant under x *= mu, box *= mu.
    [[maybe_unused]] detail::FracPackScale fracScale;
    [[maybe_unused]] float                 dtSx = 0.0f, dtSy = 0.0f, dtSz = 0.0f;
    if constexpr (WriteFracU32)
    {
        fracScale.loadWarp((state != nullptr && pBase != nullptr) ? state->box : nullptr);
    }
    [[maybe_unused]] const int  slot0  = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    [[maybe_unused]] const int  stride = static_cast<int>(blockDim.x * gridDim.x);
    [[maybe_unused]] const bool hasP   = (pBase != nullptr);
    [[maybe_unused]] float4     vi0    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    [[maybe_unused]] float4     fi0    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    [[maybe_unused]] uint4      pi0    = make_uint4(0U, 0U, 0U, 0U);
    if constexpr (!ReduceEkin && NativeFracU32 && SingleTcGroup)
    {
        // Issue the primary-slot global loads before the state->box warp-shuffle/reciprocal
        // so box latency overlaps v/f/p loads on plain & doTC steps (0-ULP identical results).
        if (hasP && slot0 < numAtoms)
        {
            vi0 = vSlot[slot0];
            fi0 = fSlot[slot0];
            pi0 = pBase[slot0];
        }
    }

    if constexpr (NativeFracU32)
    {
        const int lane = threadIdx.x & 31;
        float     s    = 0.0f;
        if (lane < 3 && state != nullptr && hasP)
        {
            const float bf = static_cast<float>(state->box[lane]);
            if (bf > 0.0f)
            {
                const float r  = __frcp_rn(bf);
                const float lo = __fmul_rn(__fmaf_rn(-r, bf, 1.0f), r);
                s              = __fmaf_rn(dt, __fmul_rn(lo, 0x1p32f), __fmul_rn(__fmul_rn(dt, r), 0x1p32f));
            }
            else if (blockIdx.x == 0)
            {
                if (fracFailure != nullptr) atomicOr(fracFailure, 2);
                else atomicAdd(&state->muWarningCount, 1);
            }
        }
        dtSx = __shfl_sync(0xffffffffU, s, 0);
        dtSy = __shfl_sync(0xffffffffU, s, 1);
        dtSz = __shfl_sync(0xffffffffU, s, 2);
    }

    [[maybe_unused]] detail::ThreadEkinAccum<MaxTcGroups, kEffMode> acc;
    [[maybe_unused]] double      px = 0.0, py = 0.0, pz = 0.0, mtot = 0.0;
    [[maybe_unused]] const float lam0 = (ApplyLambda && SingleTcGroup) ? state->lambda[0] : 1.0f;

    if constexpr (!ReduceEkin && NativeFracU32 && SingleTcGroup)
    {
        if (hasP)
        {
            auto stepNativePlain = [&](int slot, float4 vi, float4 fi, uint4 pi) {
                if constexpr (ApplyLambda)
                {
                    vi.x *= lam0;
                    vi.y *= lam0;
                    vi.z *= lam0;
                }
                const float imdt = vi.w * dt;
                vi.x += fi.x * imdt;
                vi.y += fi.y * imdt;
                vi.z += fi.z * imdt;
                vSlot[slot]     = vi; // preserves invMass in .w
                const float dpx = __fmul_rn(vi.x, dtSx);
                const float dpy = __fmul_rn(vi.y, dtSy);
                const float dpz = __fmul_rn(vi.z, dtSz);
                if (!(fabsf(dpx) + fabsf(dpy) + fabsf(dpz) < 0x1p30f))
                {
                    if (fracFailure != nullptr) atomicOr(fracFailure, 2);
                    else if (state != nullptr) atomicAdd(&state->muWarningCount, 1);
                }
                pi.x += static_cast<unsigned>(__float2int_rn(dpx));
                pi.y += static_cast<unsigned>(__float2int_rn(dpy));
                pi.z += static_cast<unsigned>(__float2int_rn(dpz));
                pBase[slot] = pi;
                if (slot < pPad) pBase[numAtoms + slot] = pi;
                if (slot >= numAtoms - pPad) pBase[slot - numAtoms] = pi;
                const unsigned ti    = pi.w;
                const bool     isSel = !ClearSelectedOnly || (ti >= 32U) || (((clearTypeMask >> ti) & 1U) != 0U);
                if (isSel)
                {
                    if (xSlot != nullptr)
                    {
                        float4 xi = xSlot[slot];
                        xi.x += vi.x * dt;
                        xi.y += vi.y * dt;
                        xi.z += vi.z * dt;
                        xSlot[slot] = xi; // preserves ljType in .w
                    }
                    if constexpr (ZeroForce && ClearSelectedOnly)
                    {
                        fSlot[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
                if constexpr (ZeroForce && !ClearSelectedOnly)
                {
                    fSlot[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            };
            if (slot0 < numAtoms) stepNativePlain(slot0, vi0, fi0, pi0);
            if (stride < numAtoms)
            {
                for (int slot = slot0 + stride; slot < numAtoms; slot += stride)
                {
                    stepNativePlain(slot, vSlot[slot], fSlot[slot], pBase[slot]);
                }
            }
            return;
        }
    }

    for (int slot = slot0; slot < numAtoms; slot += stride)
    {
        float4       vi   = vSlot[slot];
        const float4 fi   = fSlot[slot];
        const float  invM = vi.w;
        [[maybe_unused]] int grp = 0;
        (void)grp;
        if constexpr (!SingleTcGroup && (ApplyLambda || ReduceEkin))
        {
            grp = (tcGroupSlot != nullptr) ? static_cast<int>(tcGroupSlot[slot])
                                           : static_cast<int>(__ldg(&tcGroupOrig[origOfSlot[slot]]));
        }
        if constexpr (ApplyLambda)
        {
            const float lam = SingleTcGroup ? lam0 : state->lambda[grp];
            vi.x *= lam;
            vi.y *= lam;
            vi.z *= lam;
        }
        const float imdt = invM * dt;
        vi.x += fi.x * imdt;
        vi.y += fi.y * imdt;
        vi.z += fi.z * imdt;
        vSlot[slot] = vi; // preserves invMass in .w
        if constexpr (NativeFracU32)
        {
            if (pBase != nullptr)
            {
                uint4       pi  = pBase[slot];
                const float dpx = __fmul_rn(vi.x, dtSx);
                const float dpy = __fmul_rn(vi.y, dtSy);
                const float dpz = __fmul_rn(vi.z, dtSz);
                if (!(fabsf(dpx) < 0x1p30f && fabsf(dpy) < 0x1p30f && fabsf(dpz) < 0x1p30f))
                {
                    if (fracFailure != nullptr) atomicOr(fracFailure, 2);
                    else if (state != nullptr) atomicAdd(&state->muWarningCount, 1);
                }
                pi.x += static_cast<unsigned>(__float2int_rn(dpx));
                pi.y += static_cast<unsigned>(__float2int_rn(dpy));
                pi.z += static_cast<unsigned>(__float2int_rn(dpz));
                pBase[slot] = pi;
                if (slot < pPad) pBase[numAtoms + slot] = pi;
                if (slot >= numAtoms - pPad) pBase[slot - numAtoms] = pi;
                const unsigned ti    = pi.w;
                const bool     isSel = !ClearSelectedOnly || (ti >= 32U) || (((clearTypeMask >> ti) & 1U) != 0U);
                if (isSel)
                {
                    if (xSlot != nullptr)
                    {
                        float4 xi = xSlot[slot];
                        xi.x += vi.x * dt;
                        xi.y += vi.y * dt;
                        xi.z += vi.z * dt;
                        xSlot[slot] = xi; // preserves ljType in .w
                    }
                    if constexpr (ZeroForce && ClearSelectedOnly)
                    {
                        fSlot[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
                if constexpr (ZeroForce && !ClearSelectedOnly)
                {
                    fSlot[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            else if (xSlot != nullptr)
            {
                float4 xi = xSlot[slot];
                xi.x += vi.x * dt;
                xi.y += vi.y * dt;
                xi.z += vi.z * dt;
                xSlot[slot] = xi;
                if constexpr (ZeroForce)
                {
                    if constexpr (!ClearSelectedOnly)
                    {
                        fSlot[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    else
                    {
                        const unsigned ti = __float_as_uint(xi.w);
                        if (ti >= 32U || ((clearTypeMask >> ti) & 1U) != 0U)
                        {
                            fSlot[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
                }
            }
        }
        else
        {
            float4 xi = xSlot[slot];
            xi.x += vi.x * dt;
            xi.y += vi.y * dt;
            xi.z += vi.z * dt;
            xSlot[slot] = xi; // preserves ljType in .w
            if constexpr (WriteFracU32)
            {
                if (pBase != nullptr) fracScale.storeGhost(xi, slot, numAtoms, pPad, pBase);
            }
            if constexpr (ZeroForce)
            {
                if constexpr (!ClearSelectedOnly)
                {
                    fSlot[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                else
                {
                    const unsigned ti = __float_as_uint(xi.w);
                    if (ti >= 32U || ((clearTypeMask >> ti) & 1U) != 0U)
                    {
                        fSlot[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }
        }
        if constexpr (ReduceEkin)
        {
            if (invM > 0.0f)
            {
                // Avoid 1/64-rate FP64 division on consumer GPUs: cached FP32 mass load or warp-uniform
                // __frcp_rn (1 IEEE reciprocal per uniform-mass warp instead of 32, __activemask()-safe
                // for tail and massless-vsite warps; 0-ULP bit-exact for all Martini 3 masses 36..159.8).
                float mf;
                if (massOrig != nullptr)
                {
                    mf = __ldg(&massOrig[origOfSlot[slot]]);
                }
                else
                {
                    const unsigned active = __activemask();
                    const int      leader = __ffs(static_cast<int>(active)) - 1;
                    const float    im0    = __shfl_sync(active, invM, leader);
                    if (__all_sync(active, invM == im0))
                    {
                        const float m0 = ((threadIdx.x & 31) == leader) ? __frcp_rn(im0) : 0.0f;
                        mf             = __shfl_sync(active, m0, leader);
                    }
                    else
                    {
                        mf = __frcp_rn(invM);
                    }
                }
                acc.add(grp, 0.5f * mf, vi.x, vi.y, vi.z);
                if constexpr (ComputeVcm)
                {
                    const double m = static_cast<double>(mf);
                    px += m * static_cast<double>(vi.x);
                    py += m * static_cast<double>(vi.y);
                    pz += m * static_cast<double>(vi.z);
                    mtot += m;
                }
            }
        }
    }

    if constexpr (!ReduceEkin)
    {
        (void)acc; (void)px; (void)py; (void)pz; (void)mtot; (void)lam0;
        (void)params; (void)forceVir6; (void)shakeVir6; (void)potTerms6;
        (void)ringBuf; (void)ringCount; (void)ringCap; (void)offsetInEpoch;
        (void)origOfSlot; (void)massOrig; (void)tcGroupSlot; (void)tcGroupOrig;
        return;
    }
    else
    {
        const int ngtc = SingleTcGroup ? 1 : params->ngtc;
        if (!detail::reduceAndRetire<MaxTcGroups, ComputeVcm, kEffMode>(acc, px, py, pz, mtot, ngtc, state))
        {
            return;
        }

        detail::commitHalfStepEkinL2<kEffMode>(*state, ngtc);

        if constexpr (ComputeVcm)
        {
            const double mm = __ldcg(&state->vcmAccum[3]);
            if (mm > 0.0)
            {
                state->vcm[0] = static_cast<float>(__ldcg(&state->vcmAccum[0]) / mm);
                state->vcm[1] = static_cast<float>(__ldcg(&state->vcmAccum[1]) / mm);
                state->vcm[2] = static_cast<float>(__ldcg(&state->vcmAccum[2]) / mm);
            }
            else
            {
                state->vcm[0] = state->vcm[1] = state->vcm[2] = 0.0f;
            }
        }

        const int64_t step       = state->epochStartStep + static_cast<int64_t>(offsetInEpoch);
        const bool    cacheValid = (state->rngCacheEpochStart == state->epochStartStep
                                    && offsetInEpoch >= 0 && offsetInEpoch < 64);
        (void)step;
        (void)cacheValid;
        [[maybe_unused]] double fv0 = 0.0, fv1 = 0.0, fv2 = 0.0;
        [[maybe_unused]] double sv0 = 0.0, sv1 = 0.0, sv2 = 0.0;
        [[maybe_unused]] double invSqrtVol = 0.0;
        (void)fv0; (void)fv1; (void)fv2; (void)sv0; (void)sv1; (void)sv2; (void)invSqrtVol;
        if constexpr (DoPressure || DoCRescale || RecordRawEnergy)
        {
            if (forceVir6 != nullptr)
            {
                fv0 = __ldcg(&forceVir6[0]);
                fv1 = __ldcg(&forceVir6[1]);
                fv2 = __ldcg(&forceVir6[2]);
            }
            if (shakeVir6 != nullptr)
            {
                sv0 = __ldcg(&shakeVir6[0]);
                sv1 = __ldcg(&shakeVir6[1]);
                sv2 = __ldcg(&shakeVir6[2]);
            }
        }
        if constexpr (DoPressure || DoCRescale)
        {
            invSqrtVol = detail::computePressureFast<kEffMode>(
                    *params, *state, ngtc, forceVir6, shakeVir6, fv0, fv1, fv2, sv0, sv1, sv2);
        }
        if constexpr (DoCRescale)
        {
            if (cacheValid && params->pcoupleType != PCoupleType::None && params->nstpcouple > 0
                && (step % params->nstpcouple) == 0)
            {
                applyCRescaleCachedFast(*params, *state, offsetInEpoch, fv0, fv1, fv2, sv0, sv1, sv2, invSqrtVol);
            }
            else if constexpr (CachedRngOnly)
            {
                if (params->pcoupleType != PCoupleType::None && params->nstpcouple > 0
                    && (step % params->nstpcouple) == 0)
                {
                    atomicAdd(&state->rngCacheMissCount, 1U);
                }
                state->mu[0] = state->mu[1] = state->mu[2] = 1.0f;
                state->invMu[0] = state->invMu[1] = state->invMu[2] = 1.0f;
            }
            else
            {
                static constexpr double kZeroVir[6] = { 0, 0, 0, 0, 0, 0 };
                const double            fvArr[6]    = { fv0, fv1, fv2, 0.0, 0.0, 0.0 };
                const double*           svPtr       = (shakeVir6 != nullptr) ? shakeVir6 : kZeroVir;
                updateCRescaleSlow(*params, *state, step, fvArr, svPtr);
            }
        }
        else
        {
            state->mu[0] = state->mu[1] = state->mu[2] = 1.0f;
            state->invMu[0] = state->invMu[1] = state->invMu[2] = 1.0f;
        }
        // IMPORTANT (matches md.cpp:1903): record RawEnergySample BEFORE PrecomputeNextVRescale
        // advances thermIntegral for `step + 1`!
        if constexpr (RecordRawEnergy)
        {
            const int idx = *ringCount;
            if (ringBuf != nullptr && idx < ringCap)
            {
                RawEnergySample& out = ringBuf[idx];
                out.step             = step;
                out.forceVir[0]      = fv0;
                out.forceVir[1]      = fv1;
                out.forceVir[2]      = fv2;
                out.forceVir[3]      = (forceVir6 != nullptr) ? __ldcg(&forceVir6[3]) : 0.0;
                out.forceVir[4]      = (forceVir6 != nullptr) ? __ldcg(&forceVir6[4]) : 0.0;
                out.forceVir[5]      = (forceVir6 != nullptr) ? __ldcg(&forceVir6[5]) : 0.0;
                for (int k = 0; k < 6; ++k)
                {
                    out.potTerms[k] = (potTerms6 != nullptr) ? __ldcg(&potTerms6[k]) : 0.0;
                    out.shakeVir[k] = (shakeVir6 != nullptr) ? __ldcg(&shakeVir6[k]) : 0.0;
                    out.pres[k]     = state->pres[k];
                }
                for (int g = 0; g < c_maxTcGroups; ++g)
                {
                    for (int k = 0; k < 6; ++k)
                    {
                        out.ekinf[g][k] = (g < ngtc) ? state->ekinf[g][k] : 0.0;
                        out.ekinh[g][k] = (g < ngtc) ? state->ekinh[g][k] : 0.0;
                    }
                    out.thermIntegral[g] = (g < ngtc) ? state->thermIntegral[g] : 0.0;
                    out.lambda[g]        = (g < ngtc) ? appliedLambdaForStep(*state, g, step) : 1.0f;
                }
                for (int d = 0; d < 3; ++d) out.lastBox[d] = state->lastBox[d];
                out.barosIntegral = state->barosIntegral;
                out.constrRmsd    = 0.0f;
                out._pad          = 0;
#ifdef GMX5X_EWALD
                out.coulRecip     = (potTerms6 != nullptr) ? __ldcg(&potTerms6[6]) : 0.0;
#endif
                *ringCount        = idx + 1;
            }
            if (potTerms6 != nullptr)
            {
                for (int k = 0; k < 6; ++k) potTerms6[k] = 0.0;
#ifdef GMX5X_EWALD
                potTerms6[6] = 0.0;
#endif
            }
        }
        if constexpr (PrecomputeNextVRescale)
        {
            for (int g = 0; g < ngtc; ++g)
            {
                state->prevThermIntegral[g] = state->thermIntegral[g];
                state->prevLambda[g]        = state->lambda[g];
            }
            state->prevTcForStep        = state->precomputedTcForStep;
            state->precomputedTcForStep = step + 1;
            if (cacheValid && params->nsttcouple > 0 && (step % params->nsttcouple) == 0)
            {
                for (int g = 0; g < ngtc; ++g)
                {
                    applyVRescaleGroupCachedFast(*params, *state, g, offsetInEpoch);
                }
            }
            else if constexpr (CachedRngOnly)
            {
                if (params->nsttcouple > 0 && (step % params->nsttcouple) == 0)
                {
                    atomicAdd(&state->rngCacheMissCount, 1U);
                }
                for (int g = 0; g < ngtc; ++g) state->lambda[g] = 1.0f;
            }
            else
            {
                updateVRescaleSlow(*params, *state, step + 1);
            }
        }
        if constexpr (DoPressure || DoCRescale || RecordRawEnergy)
        {
            if (forceVir6 != nullptr)
            {
                for (int k = 0; k < 6; ++k) forceVir6[k] = 0.0;
            }
        }
        detail::zeroEkinAccumL2<kEffMode>(*state, ngtc);
        if constexpr (ComputeVcm)
        {
            for (int c = 0; c < 4; ++c) state->vcmAccum[c] = 0.0;
        }
        state->retireCount = 0U;
    }
}

// -----------------------------------------------------------------------------
// 9. L2 v3 Additive Small-Grid & Async-Epoch Fast Paths (V72B, ABI-preserving)
//    - Leaves CouplingParams/CouplingState/RawEnergySample layouts unchanged.
//    - Leaves all existing L2 kernels (Section 8) untouched for exact A/B parity.
//    - Outlines cold FP64 fallback paths (__noinline__) and eliminates 1/64-rate
//      FP64 warp shuffles (compensated double-float twoSum/twoProd, ~48-bit) and
//      multi-block MEMBAR/atomicAdd retirement for single-block grids (<<<1, B>>>).
// -----------------------------------------------------------------------------

// Bit-exact async epoch RNG prefetcher: writes rngCache / vC1 / vC2 / cNoise for
// `nextStart = state->epochStartStep + stepDelta` WITHOUT modifying `epochStartStep`
// or `currentStep`, so it can run concurrently on a sibling stream after the last
// coupling/energy step of the current epoch.
// PRECONDITION: `advanceEpochAndPrefetchRngKernel(params, state, 0)` has already run
// once to populate invariant `vFac`, `cDrift`, `cRefP`, `cRescaleUniform`, and NO
// concurrent step in the remainder of the current epoch reads `rngCache*` or executes
// DoCRescale / PrecomputeNextVRescale.
// Pair with `advanceEpochStepOnlyKernel(state, ep.length)` after joining the sibling
// stream at the end of the epoch (pass `prefetchLen = nstlist` clamped to [1, 64]).
__global__ void prefetchNextEpochRngKernel(const CouplingParams* __restrict__ params,
                                           CouplingState* __restrict__        state,
                                           int                                stepDelta,
                                           int                                prefetchLen = 64)
{
    if (blockIdx.x != 0) return;
    const int lim = (prefetchLen > 0 && prefetchLen < 64) ? prefetchLen : 64;
    const int off = threadIdx.x;
    const int64_t nextStart = state->epochStartStep + static_cast<int64_t>(stepDelta);
    if (off < lim)
    {
        const int64_t step = nextStart + static_cast<int64_t>(off);
        if (params->pcoupleType != PCoupleType::None && params->nstpcouple > 0 && params->tauP > 0.0
            && (step % params->nstpcouple) == 0)
        {
            ThreeFry2x64<64> rng(static_cast<uint64_t>(params->ldSeed),
                                 static_cast<uint64_t>(kDomainBarostat));
            NormalDist<float> norm;
            rng.restart(static_cast<uint64_t>(step), 0ULL);
            const float g0             = norm(rng);
            const float g1             = (params->pcoupleType == PCoupleType::SemiIsotropic) ? norm(rng) : 0.0f;
            state->rngCRescale[off][0] = g0;
            state->rngCRescale[off][1] = g1;
            const double dtpc          = static_cast<double>(params->nstpcouple) * params->dt;
            double       kt            = params->ensembleRefT * c_boltz;
            if (kt < 0.0) kt = 0.0;
            if (params->pcoupleType == PCoupleType::Isotropic)
            {
                const double fac0     = params->compress[0] * dtpc / params->tauP;
                state->cNoise[off][0] = sqrt(2.0 * kt * fac0 * c_presfac) * static_cast<double>(g0) / 3.0;
                state->cNoise[off][1] = 0.0;
            }
            else if (params->pcoupleType == PCoupleType::SemiIsotropic)
            {
                const double fac0     = params->compress[0] * dtpc / params->tauP;
                const double fac2     = params->compress[2] * dtpc / params->tauP;
                state->cNoise[off][0] = sqrt((4.0 / 3.0) * kt * fac0 * c_presfac) * 0.5 * static_cast<double>(g0);
                state->cNoise[off][1] = sqrt((2.0 / 3.0) * kt * fac2 * c_presfac) * static_cast<double>(g1);
            }
        }
        if (params->nsttcouple > 0 && (step % params->nsttcouple) == 0)
        {
            const int64_t tcStep = step + 1;
            const int     ngtc   = (params->ngtc < c_maxTcGroups) ? params->ngtc : c_maxTcGroups;
            for (int g = 0; g < ngtc; ++g)
            {
                if (params->tauT[g] >= 0.0 && params->nrdf[g] > 0.0)
                {
                    ThreeFry2x64<64> rng(static_cast<uint64_t>(params->ldSeed),
                                         static_cast<uint64_t>(kDomainThermostat));
                    NormalDist<float> norm;
                    rng.restart(static_cast<uint64_t>(tcStep), 0ULL);
                    const float rr                = norm(rng);
                    const float sumN              = vrescaleSumNoises<float>(
                            static_cast<float>(params->nrdf[g]) - 1.0f, rng, norm);
                    state->rngVRescale[off][g][0] = rr;
                    state->rngVRescale[off][g][1] = sumN;
                    const float  ekRef1           = static_cast<float>(0.5 * params->refT[g] * c_boltz);
                    const float  ekRef            = static_cast<float>(static_cast<double>(ekRef1) * params->nrdf[g]);
                    const float  ndeg             = static_cast<float>(params->nrdf[g]);
                    const float  noise            = sumN + rr * rr;
                    const double facD             = state->vFac[g];
                    const double oneMinusF        = 1.0 - facD;
                    state->vC1[off][g]            = oneMinusF
                                         * (static_cast<double>(ekRef) * static_cast<double>(noise)
                                            / static_cast<double>(ndeg));
                    state->vC2[off][g] = 2.0 * static_cast<double>(rr)
                                         * sqrt(static_cast<double>(ekRef) / static_cast<double>(ndeg)
                                                * oneMinusF * facD);
                }
            }
        }
    }
    // Intentionally do NOT write state->rngCacheEpochStart (not even a same-value write),
    // nor any invariant field (vFac/cDrift/cRefP/cRescaleUniform), so concurrent KE-only
    // steps have zero data race. Call advanceEpochStepOnlyKernel(..., true) after the join.
}

// Advances epochStartStep/currentStep after joining `prefetchNextEpochRngKernel`.
// Fail-closed: only sets `rngCacheEpochStart = nextStart` when `publishPrefetchedRng == true`
// AND `epochLen > 0` (caller certifies `prefetchNextEpochRngKernel` completed with the exact
// same `stepDelta == epochLen` before the join); otherwise clears it to -1.
__global__ void advanceEpochStepOnlyKernel(CouplingState* __restrict__ state,
                                           int                         epochLen,
                                           bool                        publishPrefetchedRng = false)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        const int64_t nextStart   = state->epochStartStep + static_cast<int64_t>(epochLen);
        state->epochStartStep     = nextStart;
        state->currentStep        = nextStart;
        state->rngCacheEpochStart = (publishPrefetchedRng && epochLen > 0) ? nextStart : -1;
    }
}

namespace detail
{

struct Df
{
    float hi = 0.0f;
    float lo = 0.0f;

    __device__ __forceinline__ double toDouble() const
    {
        return static_cast<double>(hi) + static_cast<double>(lo);
    }
};

__device__ __forceinline__ Df quickTwoSum(float a, float b)
{
    const float s = __fadd_rn(a, b);
    const float e = __fsub_rn(b, __fsub_rn(s, a));
    return { s, e };
}

__device__ __forceinline__ Df twoSum(float a, float b)
{
    const float s  = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    const float e  = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
    return { s, e };
}

__device__ __forceinline__ Df twoProd(float a, float b)
{
    const float p = __fmul_rn(a, b);
    const float e = __fmaf_rn(a, b, -p);
    return { p, e };
}

__device__ __forceinline__ Df dfAdd(Df a, Df b)
{
    Df s = twoSum(a.hi, b.hi);
    Df t = twoSum(a.lo, b.lo);
    s.lo = __fadd_rn(s.lo, t.hi);
    s    = quickTwoSum(s.hi, s.lo);
    s.lo = __fadd_rn(s.lo, t.lo);
    return quickTwoSum(s.hi, s.lo);
}

__device__ __forceinline__ Df dfAddFast(Df a, Df b)
{
    Df s = twoSum(a.hi, b.hi);
    s.lo = __fadd_rn(s.lo, __fadd_rn(a.lo, b.lo));
    return quickTwoSum(s.hi, s.lo);
}

__device__ __forceinline__ Df dfMulFloat(Df a, float b)
{
    const float p = __fmul_rn(a.hi, b);
    const float e = __fmaf_rn(a.lo, b, __fmaf_rn(a.hi, b, -p));
    return quickTwoSum(p, e);
}

__device__ __forceinline__ Df dfAddProd(Df acc, float hmf, float a, float b)
{
    return dfAdd(acc, dfMulFloat(twoProd(a, b), hmf));
}

__device__ __forceinline__ Df warpSumDf(Df v)
{
    const unsigned mask = 0xffffffffU;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        Df o;
        o.hi = __shfl_down_sync(mask, v.hi, off);
        o.lo = __shfl_down_sync(mask, v.lo, off);
        v    = dfAdd(v, o);
    }
    return v;
}

template<int MaxTcGroups, EkinReduceMode Mode, int NumWarps>
struct ThreadEkinAccumDf
{
    static constexpr int kComp  = compPerGroupForMode(Mode);
    static constexpr int kSlots = MaxTcGroups * kComp;
    Df                   v[kSlots];

    __device__ __forceinline__ void add(int grp, float hmf, float vx, float vy, float vz)
    {
        const int base = grp * kComp;
        v[base + 0]    = dfAddProd(v[base + 0], hmf, vx, vx);
        v[base + 1]    = dfAddProd(v[base + 1], hmf, vy, vy);
        v[base + 2]    = dfAddProd(v[base + 2], hmf, vz, vz);
        if constexpr (Mode == EkinReduceMode::Full6)
        {
            v[base + 3] = dfAddProd(v[base + 3], hmf, vx, vy);
            v[base + 4] = dfAddProd(v[base + 4], hmf, vx, vz);
            v[base + 5] = dfAddProd(v[base + 5], hmf, vy, vz);
        }
    }

    __device__ __forceinline__ void storeWarps(int lane, int warp, double shWarp[][NumWarps], int useSlots) const
    {
        for (int k = 0; k < useSlots; ++k)
        {
            const Df s = warpSumDf(v[k]);
            if (lane == 0) shWarp[k][warp] = s.toDouble();
        }
    }
};

template<int NumWarps>
struct ThreadEkinAccumDf<1, EkinReduceMode::Trace1, NumWarps>
{
    static constexpr int kComp  = 1;
    static constexpr int kSlots = 1;
    Df                   tr{};

    __device__ __forceinline__ void add(int, float hmf, float vx, float vy, float vz)
    {
        tr = dfAddProd(tr, hmf, vx, vx);
        tr = dfAddProd(tr, hmf, vy, vy);
        tr = dfAddProd(tr, hmf, vz, vz);
    }

    __device__ __forceinline__ void storeWarps(int lane, int warp, double shWarp[][NumWarps], int) const
    {
        const Df s = warpSumDf(tr);
        if (lane == 0) shWarp[0][warp] = s.toDouble();
    }
};

template<int NumWarps>
struct ThreadEkinAccumDf<1, EkinReduceMode::Diag3, NumWarps>
{
    static constexpr int kComp  = 3;
    static constexpr int kSlots = 3;
    Df                   e0{}, e1{}, e2{};

    __device__ __forceinline__ void add(int, float hmf, float vx, float vy, float vz)
    {
        e0 = dfAddProd(e0, hmf, vx, vx);
        e1 = dfAddProd(e1, hmf, vy, vy);
        e2 = dfAddProd(e2, hmf, vz, vz);
    }

    __device__ __forceinline__ void storeWarps(int lane, int warp, double shWarp[][NumWarps], int) const
    {
        const Df s0 = warpSumDf(e0);
        const Df s1 = warpSumDf(e1);
        const Df s2 = warpSumDf(e2);
        if (lane == 0)
        {
            shWarp[0][warp] = s0.toDouble();
            shWarp[1][warp] = s1.toDouble();
            shWarp[2][warp] = s2.toDouble();
        }
    }
};

template<int NumWarps>
struct ThreadEkinAccumDf<2, EkinReduceMode::Diag3, NumWarps>
{
    static constexpr int kComp  = 3;
    static constexpr int kSlots = 6;
    Df                   a0{}, a1{}, a2{}, b0{}, b1{}, b2{};

    __device__ __forceinline__ void add(int grp, float hmf, float vx, float vy, float vz)
    {
        const Df ex = dfMulFloat(twoProd(vx, vx), hmf);
        const Df ey = dfMulFloat(twoProd(vy, vy), hmf);
        const Df ez = dfMulFloat(twoProd(vz, vz), hmf);
        if (grp == 0)
        {
            a0 = dfAddFast(a0, ex);
            a1 = dfAddFast(a1, ey);
            a2 = dfAddFast(a2, ez);
        }
        else
        {
            b0 = dfAddFast(b0, ex);
            b1 = dfAddFast(b1, ey);
            b2 = dfAddFast(b2, ez);
        }
    }

    __device__ __forceinline__ void storeWarps(int lane, int warp, double shWarp[][NumWarps], int) const
    {
        const Df sa0 = warpSumDf(a0);
        const Df sa1 = warpSumDf(a1);
        const Df sa2 = warpSumDf(a2);
        const Df sb0 = warpSumDf(b0);
        const Df sb1 = warpSumDf(b1);
        const Df sb2 = warpSumDf(b2);
        if (lane == 0)
        {
            shWarp[0][warp] = sa0.toDouble();
            shWarp[1][warp] = sa1.toDouble();
            shWarp[2][warp] = sa2.toDouble();
            shWarp[3][warp] = sb0.toDouble();
            shWarp[4][warp] = sb1.toDouble();
            shWarp[5][warp] = sb2.toDouble();
        }
    }
};

template<int NumWarps>
struct ThreadEkinAccumDf<2, EkinReduceMode::Full6, NumWarps>
{
    static constexpr int kComp  = 6;
    static constexpr int kSlots = 12;
    Df                   a0{}, a1{}, a2{}, a3{}, a4{}, a5{};
    Df                   b0{}, b1{}, b2{}, b3{}, b4{}, b5{};

    __device__ __forceinline__ void add(int grp, float hmf, float vx, float vy, float vz)
    {
        const Df exx = dfMulFloat(twoProd(vx, vx), hmf);
        const Df eyy = dfMulFloat(twoProd(vy, vy), hmf);
        const Df ezz = dfMulFloat(twoProd(vz, vz), hmf);
        const Df exy = dfMulFloat(twoProd(vx, vy), hmf);
        const Df exz = dfMulFloat(twoProd(vx, vz), hmf);
        const Df eyz = dfMulFloat(twoProd(vy, vz), hmf);
        if (grp == 0)
        {
            a0 = dfAddFast(a0, exx); a1 = dfAddFast(a1, eyy); a2 = dfAddFast(a2, ezz);
            a3 = dfAddFast(a3, exy); a4 = dfAddFast(a4, exz); a5 = dfAddFast(a5, eyz);
        }
        else
        {
            b0 = dfAddFast(b0, exx); b1 = dfAddFast(b1, eyy); b2 = dfAddFast(b2, ezz);
            b3 = dfAddFast(b3, exy); b4 = dfAddFast(b4, exz); b5 = dfAddFast(b5, eyz);
        }
    }

    __device__ __forceinline__ void storeWarps(int lane, int warp, double shWarp[][NumWarps], int) const
    {
        const Df s[12] = { warpSumDf(a0), warpSumDf(a1), warpSumDf(a2), warpSumDf(a3),
                           warpSumDf(a4), warpSumDf(a5), warpSumDf(b0), warpSumDf(b1),
                           warpSumDf(b2), warpSumDf(b3), warpSumDf(b4), warpSumDf(b5) };
        if (lane == 0)
        {
#pragma unroll
            for (int k = 0; k < 12; ++k) shWarp[k][warp] = s[k].toDouble();
        }
    }
};

__device__ __noinline__ double rsqrtDoubleSlow(double x)
{
    return rsqrt(x);
}

__device__ __noinline__ double rcpDoubleSlow(double x)
{
    return 1.0 / x;
}

__device__ __noinline__ double expDoubleSlow(double x)
{
    return exp(x);
}

__device__ __noinline__ void applyCRescaleWithGaussSlow(const CouplingParams& p,
                                                        CouplingState&        s,
                                                        double                g0,
                                                        double                g1,
                                                        double                fv0,
                                                        double                fv1,
                                                        double                fv2,
                                                        double                sv0,
                                                        double                sv1,
                                                        double                sv2)
{
    const double fv[6] = { fv0, fv1, fv2, 0.0, 0.0, 0.0 };
    const double sv[6] = { sv0, sv1, sv2, 0.0, 0.0, 0.0 };
    applyCRescaleWithGauss<float>(p, s, g0, g1, fv, sv);
}

// 2-NR IEEE FP64 reciprocal square root from MUFU.RSQ (~23 -> 46 -> 92 bits, <= 1 ULP FP64)
// with outlined slow path for extreme/non-positive inputs (0 CALLs on normal hot path).
__device__ __forceinline__ double rsqrtDouble2NR(double x)
{
    if (__builtin_expect(x > 1e-30 && x < 1e30, 1))
    {
        double       y  = static_cast<double>(rsqrtf(static_cast<float>(x)));
        const double hx = 0.5 * x;
        y               = y * fma(-hx * y, y, 1.5);
        y               = y * fma(-hx * y, y, 1.5);
        return y;
    }
    return rsqrtDoubleSlow(x);
}

__device__ __forceinline__ double rcpDouble2NR(double x)
{
    if (__builtin_expect(x > 1e-30 && x < 1e30, 1))
    {
        double y = static_cast<double>(__fdividef(1.0f, static_cast<float>(x)));
        y        = fma(fma(-x, y, 1.0), y, y);
        y        = fma(fma(-x, y, 1.0), y, y);
        return y;
    }
    return rcpDoubleSlow(x);
}

__device__ __forceinline__ double expSmallDoubleCompact(double x)
{
    if (__builtin_expect(fabs(x) < 0.01, 1))
    {
        return fma(x,
                   fma(x,
                       fma(x,
                           fma(x,
                               fma(x, fma(x, 1.0 / 720.0, 1.0 / 120.0), 1.0 / 24.0),
                               1.0 / 6.0),
                           0.5),
                       1.0),
                   1.0);
    }
    return expDoubleSlow(x);
}

__device__ __forceinline__ void applyVRescaleGroupCompact(
        const CouplingParams& p, CouplingState& s, int g, int off)
{
    const double ek = s.ekinh[g][0] + s.ekinh[g][1] + s.ekinh[g][2];
    if (p.tauT[g] >= 0.0 && p.nrdf[g] > 0.0 && ek > 0.0)
    {
        const float  ekR       = static_cast<float>(ek);
        const double ekRd      = static_cast<double>(ekR);
        const double invSqrtEk = rsqrtDouble2NR(ekRd);
        const double sqrtEk    = ekRd * invSqrtEk;
        const float  ekNew     = static_cast<float>(
                fma(s.vC2[off][g], sqrtEk, fma(s.vFac[g], ekRd, s.vC1[off][g])));
        if (ekNew <= 0.0f)
        {
            s.lambda[g] = 0.0f;
        }
        else
        {
            const double ekNewd       = static_cast<double>(ekNew);
            const double invSqrtEkNew = rsqrtDouble2NR(ekNewd);
            s.lambda[g]               = static_cast<float>((ekNewd * invSqrtEkNew) * invSqrtEk);
        }
        s.thermIntegral[g] -= static_cast<double>(ekNew - ekR);
    }
    else
    {
        s.lambda[g] = 1.0f;
    }
}

__device__ __forceinline__ void applyCRescaleCachedCompact(const CouplingParams& p,
                                                           CouplingState&        s,
                                                           int                   off,
                                                           double                fv0,
                                                           double                fv1,
                                                           double                fv2,
                                                           double                sv0,
                                                           double                sv1,
                                                           double                sv2,
                                                           double                invSqrtVol)
{
    if (__builtin_expect(s.cRescaleUniform != 0, 1))
    {
        if (p.pcoupleType == PCoupleType::Isotropic)
        {
            const double arg    = fma(s.cNoise[off][0], invSqrtVol, s.cDrift[0] * (s.cRefP[0] - s.scalarPres));
            const double mu     = expSmallDoubleCompact(arg);
            const double invMu  = expSmallDoubleCompact(-arg);
            const float  muF    = static_cast<float>(mu);
            const float  invMuF = static_cast<float>(invMu);
            s.barosIntegral -= 2.0 * (mu - 1.0) * ((fv0 + sv0) + (fv1 + sv1) + (fv2 + sv2));
            s.mu[0] = s.mu[1] = s.mu[2] = muF;
            s.invMu[0] = s.invMu[1] = s.invMu[2] = invMuF;
            s.box[0] *= mu;
            s.box[1] *= mu;
            s.box[2] *= mu;
            if (__builtin_expect(mu < 0.99 || mu > 1.01, 0)) s.muWarningCount += 3;
            return;
        }
        if (p.pcoupleType == PCoupleType::SemiIsotropic)
        {
            const double xyPres  = 0.5 * (s.pres[0] + s.pres[1]);
            const double argXY   = fma(s.cNoise[off][0], invSqrtVol, s.cDrift[0] * (s.cRefP[0] - xyPres));
            const double argZ    = fma(s.cNoise[off][1], invSqrtVol, s.cDrift[2] * (s.cRefP[2] - s.pres[2]));
            const double muXY    = expSmallDoubleCompact(argXY);
            const double invMuXY = expSmallDoubleCompact(-argXY);
            const double muZ     = expSmallDoubleCompact(argZ);
            const double invMuZ  = expSmallDoubleCompact(-argZ);
            s.barosIntegral -= 2.0 * (muXY - 1.0) * ((fv0 + sv0) + (fv1 + sv1))
                               + 2.0 * (muZ - 1.0) * (fv2 + sv2);
            s.mu[0] = s.mu[1] = static_cast<float>(muXY);
            s.mu[2]           = static_cast<float>(muZ);
            s.invMu[0] = s.invMu[1] = static_cast<float>(invMuXY);
            s.invMu[2]              = static_cast<float>(invMuZ);
            s.box[0] *= muXY;
            s.box[1] *= muXY;
            s.box[2] *= muZ;
            if (__builtin_expect(muXY < 0.99 || muXY > 1.01, 0)) s.muWarningCount += 2;
            if (__builtin_expect(muZ < 0.99 || muZ > 1.01, 0)) s.muWarningCount += 1;
            return;
        }
        return;
    }
    applyCRescaleWithGaussSlow(p, s, static_cast<double>(s.rngCRescale[off][0]),
                               static_cast<double>(s.rngCRescale[off][1]), fv0, fv1, fv2, sv0, sv1, sv2);
}

// Single-block block-wide reduction of kinetic energy (+ optional VCM) into `shWarp[0..useSlots+3][0]`.
// Caller must launch <<<1, BlockDim>>> with BlockDim a multiple of 32 (<= 1024).
template<int MaxTcGroups, bool ComputeVcm, EkinReduceMode Mode, int BlockDim, bool UseDf>
__device__ __forceinline__ void reduceBlockEkinVcm(int                                numSlots,
                                                   const float4* __restrict__         vSlot,
                                                   const int* __restrict__            origOfSlot,
                                                   const float* __restrict__          massOrig,
                                                   const unsigned short* __restrict__ tcGroupSlot,
                                                   const unsigned short* __restrict__ tcGroupOrig,
                                                   int                                ngtc,
                                                   double                             shWarp[][BlockDim / 32],
                                                   double                             shOut[])
{
    static_assert((BlockDim % 32) == 0 && BlockDim >= 32 && BlockDim <= 1024, "Invalid BlockDim");
    constexpr int  kNumWarps     = BlockDim / 32;
    constexpr int  kComp         = compPerGroupForMode(Mode);
    constexpr int  kEkinSlots    = MaxTcGroups * kComp;
    constexpr bool SingleTcGroup = (MaxTcGroups == 1);
    const int      useSlots      = SingleTcGroup ? kComp : (ngtc * kComp);

    if constexpr (UseDf)
    {
        ThreadEkinAccumDf<MaxTcGroups, Mode, kNumWarps> acc{};
        [[maybe_unused]] Df px{}, py{}, pz{}, mtot{};
        for (int slot = threadIdx.x; slot < numSlots; slot += BlockDim)
        {
            const float4 vi   = vSlot[slot];
            const float  invM = vi.w;
            if (invM <= 0.0f) continue;
            const float mf  = (massOrig != nullptr) ? __ldg(&massOrig[origOfSlot[slot]]) : __frcp_rn(invM);
            const float hmf = 0.5f * mf;
            int         grp = 0;
            if constexpr (!SingleTcGroup)
            {
                grp = (tcGroupSlot != nullptr) ? static_cast<int>(tcGroupSlot[slot])
                                               : static_cast<int>(__ldg(&tcGroupOrig[origOfSlot[slot]]));
            }
            acc.add(grp, hmf, vi.x, vi.y, vi.z);
            if constexpr (ComputeVcm)
            {
                px   = dfAdd(px, twoProd(mf, vi.x));
                py   = dfAdd(py, twoProd(mf, vi.y));
                pz   = dfAdd(pz, twoProd(mf, vi.z));
                mtot = dfAdd(mtot, { mf, 0.0f });
            }
        }
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        acc.storeWarps(lane, warp, shWarp, useSlots);
        if constexpr (ComputeVcm)
        {
            const Df spx = warpSumDf(px);
            const Df spy = warpSumDf(py);
            const Df spz = warpSumDf(pz);
            const Df smm = warpSumDf(mtot);
            if (lane == 0)
            {
                shWarp[kEkinSlots + 0][warp] = spx.toDouble();
                shWarp[kEkinSlots + 1][warp] = spy.toDouble();
                shWarp[kEkinSlots + 2][warp] = spz.toDouble();
                shWarp[kEkinSlots + 3][warp] = smm.toDouble();
            }
        }
    }
    else
    {
        ThreadEkinAccum<MaxTcGroups, Mode> acc;
        [[maybe_unused]] double px = 0.0, py = 0.0, pz = 0.0, mtot = 0.0;
        for (int slot = threadIdx.x; slot < numSlots; slot += BlockDim)
        {
            const float4 vi   = vSlot[slot];
            const float  invM = vi.w;
            if (invM <= 0.0f) continue;
            const float mf  = (massOrig != nullptr) ? __ldg(&massOrig[origOfSlot[slot]]) : __frcp_rn(invM);
            const float hmf = 0.5f * mf;
            int         grp = 0;
            if constexpr (!SingleTcGroup)
            {
                grp = (tcGroupSlot != nullptr) ? static_cast<int>(tcGroupSlot[slot])
                                               : static_cast<int>(__ldg(&tcGroupOrig[origOfSlot[slot]]));
            }
            acc.add(grp, hmf, vi.x, vi.y, vi.z);
            if constexpr (ComputeVcm)
            {
                const double m = static_cast<double>(mf);
                px += m * static_cast<double>(vi.x);
                py += m * static_cast<double>(vi.y);
                pz += m * static_cast<double>(vi.z);
                mtot += m;
            }
        }
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if constexpr (Mode == EkinReduceMode::Trace1 && MaxTcGroups == 1)
        {
            warpStoreDouble(acc.tr, lane, warp, shWarp[0]);
        }
        else if constexpr (Mode == EkinReduceMode::Diag3 && MaxTcGroups == 1)
        {
            warpStoreDouble(acc.e0, lane, warp, shWarp[0]);
            warpStoreDouble(acc.e1, lane, warp, shWarp[1]);
            warpStoreDouble(acc.e2, lane, warp, shWarp[2]);
        }
        else if constexpr (Mode == EkinReduceMode::Full6 && MaxTcGroups == 1)
        {
            warpStoreDouble(acc.e0, lane, warp, shWarp[0]);
            warpStoreDouble(acc.e1, lane, warp, shWarp[1]);
            warpStoreDouble(acc.e2, lane, warp, shWarp[2]);
            warpStoreDouble(acc.e3, lane, warp, shWarp[3]);
            warpStoreDouble(acc.e4, lane, warp, shWarp[4]);
            warpStoreDouble(acc.e5, lane, warp, shWarp[5]);
        }
        else if constexpr (Mode == EkinReduceMode::Diag3 && MaxTcGroups == 2)
        {
            warpStoreDouble(acc.a0, lane, warp, shWarp[0]);
            warpStoreDouble(acc.a1, lane, warp, shWarp[1]);
            warpStoreDouble(acc.a2, lane, warp, shWarp[2]);
            warpStoreDouble(acc.b0, lane, warp, shWarp[3]);
            warpStoreDouble(acc.b1, lane, warp, shWarp[4]);
            warpStoreDouble(acc.b2, lane, warp, shWarp[5]);
        }
        else if constexpr (Mode == EkinReduceMode::Full6 && MaxTcGroups == 2)
        {
            warpStoreDouble(acc.a0, lane, warp, shWarp[0]);
            warpStoreDouble(acc.a1, lane, warp, shWarp[1]);
            warpStoreDouble(acc.a2, lane, warp, shWarp[2]);
            warpStoreDouble(acc.a3, lane, warp, shWarp[3]);
            warpStoreDouble(acc.a4, lane, warp, shWarp[4]);
            warpStoreDouble(acc.a5, lane, warp, shWarp[5]);
            warpStoreDouble(acc.b0, lane, warp, shWarp[6]);
            warpStoreDouble(acc.b1, lane, warp, shWarp[7]);
            warpStoreDouble(acc.b2, lane, warp, shWarp[8]);
            warpStoreDouble(acc.b3, lane, warp, shWarp[9]);
            warpStoreDouble(acc.b4, lane, warp, shWarp[10]);
            warpStoreDouble(acc.b5, lane, warp, shWarp[11]);
        }
        else
        {
            for (int k = 0; k < useSlots; ++k) warpStoreDouble(acc.v[k], lane, warp, shWarp[k]);
        }
        if constexpr (ComputeVcm)
        {
            px   = warpSumDouble(px);
            py   = warpSumDouble(py);
            pz   = warpSumDouble(pz);
            mtot = warpSumDouble(mtot);
            if (lane == 0)
            {
                shWarp[kEkinSlots + 0][warp] = px;
                shWarp[kEkinSlots + 1][warp] = py;
                shWarp[kEkinSlots + 2][warp] = pz;
                shWarp[kEkinSlots + 3][warp] = mtot;
            }
        }
    }
    __syncthreads();

    constexpr int kTotSlots = kEkinSlots + (ComputeVcm ? 4 : 0);
    for (int s = threadIdx.x; s < kTotSlots; s += BlockDim)
    {
        if (s < useSlots || (ComputeVcm && s >= kEkinSlots))
        {
            double sum = 0.0;
#pragma unroll
            for (int w = 0; w < kNumWarps; ++w) sum += shWarp[s][w];
            shOut[s] = sum;
        }
    }
    __syncthreads();
}

} // namespace detail

// Single-block KE-only reduction + commit kernel (MUST be launched with <<<1, BlockDim>>>).
// Zero global atomicAdd(double*), zero __threadfence(), zero retireCount/ekinAccum traffic.
template<int            MaxTcGroups,
         EkinReduceMode Mode     = EkinReduceMode::Diag3,
         int            BlockDim = 512,
         bool           UseDf    = true>
__launch_bounds__(BlockDim, 1) __global__
        void reduceEkinOnlySmallFloat4Kernel(int                                numSlots,
                                             const float4* __restrict__         vSlot,
                                             const int* __restrict__            origOfSlot,
                                             const float* __restrict__          massOrig,
                                             const unsigned short* __restrict__ tcGroupSlot,
                                             const unsigned short* __restrict__ tcGroupOrig,
                                             int                                ngtc,
                                             CouplingState* __restrict__        state)
{
    static_assert(MaxTcGroups >= 1 && MaxTcGroups <= c_maxTcGroups, "Invalid MaxTcGroups");
    static_assert(Mode != EkinReduceMode::Trace1 || MaxTcGroups == 1, "Trace1 requires MaxTcGroups == 1");
    if (blockIdx.x != 0) return;

    constexpr int kComp      = detail::compPerGroupForMode(Mode);
    constexpr int kEkinSlots = MaxTcGroups * kComp;
    __shared__ double shWarp[kEkinSlots][BlockDim / 32];
    __shared__ double shOut[kEkinSlots];

    const int nG = (MaxTcGroups == 1) ? 1 : ngtc;
    detail::reduceBlockEkinVcm<MaxTcGroups, false, Mode, BlockDim, UseDf>(
            numSlots, vSlot, origOfSlot, massOrig, tcGroupSlot, tcGroupOrig, nG, shWarp, shOut);

    if (threadIdx.x == 0)
    {
        if constexpr (Mode == EkinReduceMode::Trace1)
        {
            const double ek    = shOut[0];
            const double prev  = state->ekinh[0][0] + state->ekinh[0][1] + state->ekinh[0][2];
            state->ekinhOld[0][0] = state->haveEkinhOld ? prev : ek;
            state->ekinhOld[0][1] = 0.0;
            state->ekinhOld[0][2] = 0.0;
            state->ekinh[0][0]    = ek;
            state->ekinh[0][1]    = 0.0;
            state->ekinh[0][2]    = 0.0;
        }
        else
        {
            for (int g = 0; g < nG; ++g)
            {
#pragma unroll
                for (int k = 0; k < kComp; ++k)
                {
                    const double val      = shOut[g * kComp + k];
                    state->ekinhOld[g][k] = state->haveEkinhOld ? state->ekinh[g][k] : val;
                    state->ekinh[g][k]    = val;
                }
            }
        }
        state->haveEkinhOld = 1;
        // Match fusedReduceAndCoupleFloat4Kernel (DoCRescale == false) side effects at immediate stops.
        state->mu[0] = state->mu[1] = state->mu[2] = 1.0f;
        state->invMu[0] = state->invMu[1] = state->invMu[2] = 1.0f;
    }
}

// Single-block fused L2 coupling epilogue (MUST be launched with <<<1, BlockDim>>>).
// Zero global atomicAdd(double*), zero __threadfence(), zero retireCount/ekinAccum traffic.
// Optional `zeroAccumCount > 0` zeros `forceVir6[0 .. zeroAccumCount - 1]` in-kernel after all
// virial/potential reads (replacing `cudaMemsetAsync(forceVir6, 0, count * sizeof(double))`;
// caller must ensure `shakeVir6` and `potTerms6` lie within that contiguous buffer when used).
// Optional `PostStopCM` / `PostScale` fuses `postCoupleScaleAndStopCmFloat4Kernel` in-block.
template<int            MaxTcGroups,
         bool           ComputeVcm,
         bool           DoPressure,
         bool           DoCRescale,
         bool           PrecomputeNextVRescale,
         bool           RecordRawEnergy,
         bool           CachedRngOnly = true,
         EkinReduceMode Mode          = EkinReduceMode::Full6,
         int            BlockDim      = 512,
         bool           UseDf         = true,
         bool           PostStopCM    = false,
         bool           PostScale     = false>
__launch_bounds__(BlockDim, 1) __global__
        void fusedReduceAndCoupleSmallFloat4Kernel(int                                numSlots,
                                                   float4* __restrict__               vSlot,
                                                   const int* __restrict__            origOfSlot,
                                                   const float* __restrict__          massOrig,
                                                   const unsigned short* __restrict__ tcGroupSlot,
                                                   const unsigned short* __restrict__ tcGroupOrig,
                                                   const CouplingParams* __restrict__ params,
                                                   CouplingState* __restrict__        state,
                                                   double*                            forceVir6,
                                                   const double*                      shakeVir6,
                                                   const double*                      potTerms6,
                                                   const float* __restrict__          constrRmsd,
                                                   RawEnergySample* __restrict__      ringBuf,
                                                   int* __restrict__                  ringCount,
                                                   int                                ringCap,
                                                   int                                offsetInEpoch,
                                                   int                                zeroAccumCount = 0,
                                                   float4* __restrict__               xSlot          = nullptr)
{
    static_assert(MaxTcGroups >= 1 && MaxTcGroups <= c_maxTcGroups, "Invalid MaxTcGroups");
    static_assert(Mode != EkinReduceMode::Trace1 || MaxTcGroups == 1, "Trace1 requires MaxTcGroups == 1");
    static_assert(!RecordRawEnergy || Mode == EkinReduceMode::Full6, "RecordRawEnergy requires EkinReduceMode::Full6");
    static_assert(!PostStopCM || ComputeVcm, "PostStopCM requires ComputeVcm");
    if (blockIdx.x != 0) return;

    constexpr int  kComp         = detail::compPerGroupForMode(Mode);
    constexpr int  kEkinSlots    = MaxTcGroups * kComp;
    constexpr int  kTotSlots     = kEkinSlots + (ComputeVcm ? 4 : 0);
    constexpr bool SingleTcGroup = (MaxTcGroups == 1);
    __shared__ double shWarp[kTotSlots][BlockDim / 32];
    __shared__ double shOut[kTotSlots];
    __shared__ float  shPost[(PostStopCM || PostScale) ? 9 : 1];
    __shared__ double shVir[(DoPressure || DoCRescale || RecordRawEnergy) ? 18 : 1];
    __shared__ double shScalar[(DoPressure || DoCRescale) ? 2 : 1];
    if (false)
    {
        (void)shPost[0];
        (void)shVir[0];
        (void)shScalar[0];
    }

    const int ngtc = SingleTcGroup ? 1 : params->ngtc;
    detail::reduceBlockEkinVcm<MaxTcGroups, ComputeVcm, Mode, BlockDim, UseDf>(
            numSlots, vSlot, origOfSlot, massOrig, tcGroupSlot, tcGroupOrig, ngtc, shWarp, shOut);

    if (threadIdx.x < 32)
    {
        const int      lane   = threadIdx.x;
        const unsigned wmask  = 0xffffffffU;
        const int      useSl  = ngtc * kComp;

        // Commit reduced half-step Ekin (parallel across lanes in warp 0).
        if constexpr (Mode == EkinReduceMode::Trace1)
        {
            if (lane == 0)
            {
                const double ek       = shOut[0];
                const double prev     = state->ekinh[0][0] + state->ekinh[0][1] + state->ekinh[0][2];
                state->ekinhOld[0][0] = state->haveEkinhOld ? prev : ek;
                state->ekinhOld[0][1] = 0.0;
                state->ekinhOld[0][2] = 0.0;
                state->ekinh[0][0]    = ek;
                state->ekinh[0][1]    = 0.0;
                state->ekinh[0][2]    = 0.0;
                state->haveEkinhOld   = 1;
            }
        }
        else
        {
            const int hadOld = state->haveEkinhOld;
            __syncwarp(wmask);
            for (int s = lane; s < useSl; s += 32)
            {
                const int    g        = s / kComp;
                const int    k        = s % kComp;
                const double val      = shOut[s];
                state->ekinhOld[g][k] = hadOld ? state->ekinh[g][k] : val;
                state->ekinh[g][k]    = val;
            }
            if (lane == 0) state->haveEkinhOld = 1;
        }

        if constexpr (ComputeVcm)
        {
            if (lane == 0)
            {
                const double mx = shOut[kEkinSlots + 0];
                const double my = shOut[kEkinSlots + 1];
                const double mz = shOut[kEkinSlots + 2];
                const double mm = shOut[kEkinSlots + 3];
                if (mm > 0.0)
                {
                    const double invM = detail::rcpDouble2NR(mm);
                    state->vcm[0]     = static_cast<float>(mx * invM);
                    state->vcm[1]     = static_cast<float>(my * invM);
                    state->vcm[2]     = static_cast<float>(mz * invM);
                }
                else
                {
                    state->vcm[0] = state->vcm[1] = state->vcm[2] = 0.0f;
                }
                if constexpr (PostStopCM)
                {
                    shPost[0] = state->vcm[0];
                    shPost[1] = state->vcm[1];
                    shPost[2] = state->vcm[2];
                }
            }
        }

        // Snapshot virial/potential accumulators in parallel before optional zeroing.
        if constexpr (DoPressure || DoCRescale || RecordRawEnergy)
        {
            if (lane < 6)
            {
                shVir[lane] = (forceVir6 != nullptr) ? forceVir6[lane] : 0.0;
            }
            else if (lane < 12)
            {
                shVir[lane] = (shakeVir6 != nullptr) ? shakeVir6[lane - 6] : 0.0;
            }
            else if (lane < 18)
            {
                shVir[lane] = (RecordRawEnergy && potTerms6 != nullptr) ? potTerms6[lane - 12] : 0.0;
            }
        }
        __syncwarp(wmask);

        const int64_t step       = state->epochStartStep + static_cast<int64_t>(offsetInEpoch);
        const bool    cacheValid = (state->rngCacheEpochStart == state->epochStartStep
                                    && offsetInEpoch >= 0 && offsetInEpoch < 64);
        (void)cacheValid;

        if constexpr (DoPressure || DoCRescale)
        {
            if (lane == 0)
            {
                const double bx = state->box[0];
                const double by = state->box[1];
                const double bz = state->box[2];
                state->lastBox[0] = bx;
                state->lastBox[1] = by;
                state->lastBox[2] = bz;
                const double vol        = bx * by * bz;
                const double invSqrtVol = detail::rsqrtDouble2NR(vol);
                const double invVol     = invSqrtVol * invSqrtVol;
                shScalar[0]             = invSqrtVol;
                shScalar[1]             = invVol;
                if constexpr (Mode == EkinReduceMode::Trace1)
                {
                    const double ekFull   = 0.5 * (state->ekinh[0][0] + state->ekinhOld[0][0]);
                    const double virTr    = (shVir[0] + shVir[6]) + (shVir[1] + shVir[7]) + (shVir[2] + shVir[8]);
                    state->ekinFullScalar = ekFull;
                    state->scalarPres     = (ekFull - virTr) * (c_presfac * (2.0 / 3.0) * invVol);
                }
                else if constexpr (Mode == EkinReduceMode::Diag3)
                {
                    double ekt0 = 0.0, ekt1 = 0.0, ekt2 = 0.0;
                    for (int g = 0; g < ngtc; ++g)
                    {
                        if (params->nrdf[g] > 0.0)
                        {
                            const double f0    = 0.5 * (state->ekinh[g][0] + state->ekinhOld[g][0]);
                            const double f1    = 0.5 * (state->ekinh[g][1] + state->ekinhOld[g][1]);
                            const double f2    = 0.5 * (state->ekinh[g][2] + state->ekinhOld[g][2]);
                            state->ekinf[g][0] = f0;
                            state->ekinf[g][1] = f1;
                            state->ekinf[g][2] = f2;
                            ekt0 += f0;
                            ekt1 += f1;
                            ekt2 += f2;
                        }
                    }
                    state->ekinTotal[0]   = ekt0;
                    state->ekinTotal[1]   = ekt1;
                    state->ekinTotal[2]   = ekt2;
                    state->ekinFullScalar = ekt0 + ekt1 + ekt2;
                    const double fac      = c_presfac * 2.0 * invVol;
                    state->pres[0]        = (ekt0 - (shVir[0] + shVir[6])) * fac;
                    state->pres[1]        = (ekt1 - (shVir[1] + shVir[7])) * fac;
                    state->pres[2]        = (ekt2 - (shVir[2] + shVir[8])) * fac;
                    state->scalarPres     = (state->pres[0] + state->pres[1] + state->pres[2]) / 3.0;
                }
                else
                {
                    double totNrdf = 0.0;
                    for (int k = 0; k < 6; ++k) state->ekinTotal[k] = 0.0;
                    for (int g = 0; g < ngtc; ++g)
                    {
                        if (params->nrdf[g] > 0.0)
                        {
#pragma unroll
                            for (int k = 0; k < 6; ++k)
                            {
                                const double fk    = 0.5 * (state->ekinh[g][k] + state->ekinhOld[g][k]);
                                state->ekinf[g][k] = fk;
                                state->ekinTotal[k] += fk;
                            }
                            totNrdf += params->nrdf[g];
                        }
                    }
                    state->ekinFullScalar = state->ekinTotal[0] + state->ekinTotal[1] + state->ekinTotal[2];
                    state->tempFull       = (totNrdf > 0.0)
                                                    ? (2.0 * state->ekinFullScalar
                                                       * detail::rcpDouble2NR(totNrdf * c_boltz))
                                                    : 0.0;
                    const double fac = c_presfac * 2.0 * invVol;
#pragma unroll
                    for (int k = 0; k < 6; ++k)
                    {
                        state->pres[k] = (state->ekinTotal[k] - (shVir[k] + shVir[6 + k])) * fac;
                    }
                    state->scalarPres = (state->pres[0] + state->pres[1] + state->pres[2]) / 3.0;
                }
            }
            __syncwarp(wmask);
        }

        if constexpr (DoCRescale)
        {
            if (lane == 0)
            {
                if (cacheValid && params->pcoupleType != PCoupleType::None && params->nstpcouple > 0
                    && (step % params->nstpcouple) == 0)
                {
                    detail::applyCRescaleCachedCompact(*params, *state, offsetInEpoch,
                                                       shVir[0], shVir[1], shVir[2],
                                                       shVir[6], shVir[7], shVir[8], shScalar[0]);
                }
                else if constexpr (CachedRngOnly)
                {
                    if (params->pcoupleType != PCoupleType::None && params->nstpcouple > 0
                        && (step % params->nstpcouple) == 0)
                    {
                        atomicAdd(&state->rngCacheMissCount, 1U);
                    }
                    state->mu[0] = state->mu[1] = state->mu[2] = 1.0f;
                    state->invMu[0] = state->invMu[1] = state->invMu[2] = 1.0f;
                }
                else
                {
                    const double fv[6] = { shVir[0], shVir[1], shVir[2], shVir[3], shVir[4], shVir[5] };
                    const double sv[6] = { shVir[6], shVir[7], shVir[8], shVir[9], shVir[10], shVir[11] };
                    updateCRescaleSlow(*params, *state, step, fv, sv);
                }
            }
        }
        else if (lane == 0)
        {
            state->mu[0] = state->mu[1] = state->mu[2] = 1.0f;
            state->invMu[0] = state->invMu[1] = state->invMu[2] = 1.0f;
        }
        if constexpr (PostScale)
        {
            if (lane == 0)
            {
                shPost[3] = state->mu[0];
                shPost[4] = state->mu[1];
                shPost[5] = state->mu[2];
                shPost[6] = state->invMu[0];
                shPost[7] = state->invMu[1];
                shPost[8] = state->invMu[2];
            }
        }
        __syncwarp(wmask);

        if constexpr (RecordRawEnergy)
        {
            const int idx = (ringCount != nullptr) ? *ringCount : ringCap;
            if (ringBuf != nullptr && idx < ringCap)
            {
                RawEnergySample& out = ringBuf[idx];
                if (lane == 0)
                {
                    out.step          = step;
                    out.lastBox[0]    = state->lastBox[0];
                    out.lastBox[1]    = state->lastBox[1];
                    out.lastBox[2]    = state->lastBox[2];
                    out.barosIntegral = state->barosIntegral;
                    out.constrRmsd    = (constrRmsd != nullptr) ? constrRmsd[0] : 0.0f;
                    out._pad          = 0;
#ifdef GMX5X_EWALD
                    out.coulRecip     = (potTerms6 != nullptr) ? potTerms6[6] : 0.0;
#endif
                }
                if (lane < 6)
                {
                    out.potTerms[lane] = shVir[12 + lane];
                    out.forceVir[lane] = shVir[lane];
                    out.shakeVir[lane] = shVir[6 + lane];
                    out.pres[lane]     = state->pres[lane];
                }
                for (int s = lane; s < c_maxTcGroups * 6; s += 32)
                {
                    const int g     = s / 6;
                    const int k     = s % 6;
                    out.ekinf[g][k] = (g < ngtc) ? state->ekinf[g][k] : 0.0;
                    out.ekinh[g][k] = (g < ngtc) ? state->ekinh[g][k] : 0.0;
                }
                if (lane < c_maxTcGroups)
                {
                    out.thermIntegral[lane] = (lane < ngtc) ? state->thermIntegral[lane] : 0.0;
                    out.lambda[lane]        = (lane < ngtc) ? appliedLambdaForStep(*state, lane, step) : 1.0f;
                }
                __syncwarp(wmask);
                if (lane == 0) *ringCount = idx + 1;
            }
            __syncwarp(wmask);
        }

        if constexpr (PrecomputeNextVRescale)
        {
            if (lane < ngtc)
            {
                state->prevThermIntegral[lane] = state->thermIntegral[lane];
                state->prevLambda[lane]        = state->lambda[lane];
            }
            if (lane == 0)
            {
                state->prevTcForStep        = state->precomputedTcForStep;
                state->precomputedTcForStep = step + 1;
            }
            __syncwarp(wmask);
            if (cacheValid && params->nsttcouple > 0 && (step % params->nsttcouple) == 0)
            {
                // Run all TC groups (g = 0..ngtc-1) in lockstep across lanes of warp 0!
                if (lane < ngtc)
                {
                    detail::applyVRescaleGroupCompact(*params, *state, lane, offsetInEpoch);
                }
            }
            else if constexpr (CachedRngOnly)
            {
                if (lane == 0 && params->nsttcouple > 0 && (step % params->nsttcouple) == 0)
                {
                    atomicAdd(&state->rngCacheMissCount, 1U);
                }
                if (lane < ngtc) state->lambda[lane] = 1.0f;
            }
            else if (lane == 0)
            {
                updateVRescaleSlow(*params, *state, step + 1);
            }
        }

        // Optional in-kernel parallel zeroing of contiguous forceVir6[0 .. zeroAccumCount - 1].
        if constexpr (DoPressure || DoCRescale || RecordRawEnergy)
        {
            if (forceVir6 != nullptr && zeroAccumCount > 0)
            {
                for (int k = lane; k < zeroAccumCount; k += 32)
                {
                    forceVir6[k] = 0.0;
                }
            }
        }
    }

    if constexpr (PostStopCM || PostScale)
    {
        __syncthreads();
        [[maybe_unused]] const float vx0 = PostStopCM ? shPost[0] : 0.0f;
        [[maybe_unused]] const float vy0 = PostStopCM ? shPost[1] : 0.0f;
        [[maybe_unused]] const float vz0 = PostStopCM ? shPost[2] : 0.0f;
        [[maybe_unused]] const float mx  = PostScale ? shPost[3] : 1.0f;
        [[maybe_unused]] const float my  = PostScale ? shPost[4] : 1.0f;
        [[maybe_unused]] const float mz  = PostScale ? shPost[5] : 1.0f;
        [[maybe_unused]] const float imx = PostScale ? shPost[6] : 1.0f;
        [[maybe_unused]] const float imy = PostScale ? shPost[7] : 1.0f;
        [[maybe_unused]] const float imz = PostScale ? shPost[8] : 1.0f;
        for (int slot = threadIdx.x; slot < numSlots; slot += BlockDim)
        {
            float4 vi = vSlot[slot];
            if constexpr (PostStopCM)
            {
                vi.x -= vx0;
                vi.y -= vy0;
                vi.z -= vz0;
            }
            if constexpr (PostScale)
            {
                vi.x *= imx;
                vi.y *= imy;
                vi.z *= imz;
                if (xSlot != nullptr)
                {
                    float4 xi   = xSlot[slot];
                    xi.x       *= mx;
                    xi.y       *= my;
                    xi.z       *= mz;
                    xSlot[slot] = xi;
                }
            }
            vSlot[slot] = vi;
        }
    }
}

// -----------------------------------------------------------------------------
// 10. L2 v3b Multi-Block Hybrid Fast Paths (V72B2, ABI-preserving)
//     Combines multi-SM parallel reduction (<<<grid, BlockDim>>> across 21-83 SMs,
//     avoiding the 1-SM L2 bandwidth bottleneck seen in L-A2/L2A) with Df warp-shuffle
//     reduction, compact 2-NR FP64 tail (outlined slow paths, lockstep multi-group
//     V-rescale), and in-kernel compute-engine zeroing of forceVir6[0..count-1]
//     (eliminating the 0.314 us/step cudaMemsetAsync CE<->SM bubble in CUDA graphs).
//     Keep postCoupleScaleAndStopCmFloat4Kernel separate (~0.92 us across 21 SMs).
// -----------------------------------------------------------------------------

// Compute-engine replacement for tiny cudaMemsetAsync(buf, 0, count * sizeof(double))
// inside CUDA graphs (avoids ~2.4 us CE<->SM pipeline switch bubble). Launch <<<1, 32>>>.
__global__ void zeroDoubleAccumKernel(double* __restrict__ buf, int count)
{
    if (blockIdx.x != 0 || buf == nullptr) return;
    for (int k = threadIdx.x; k < count; k += blockDim.x) buf[k] = 0.0;
}

__global__ void zeroIntScalarKernel(int* __restrict__ ptr)
{
    if (blockIdx.x == 0 && threadIdx.x == 0 && ptr != nullptr) *ptr = 0;
}

namespace detail
{

// Multi-block (or single-block when gridDim.x == 1) grid-stride Ekin (+ optional VCM)
// reduction + last-block L2 retirement. Returns true for ALL 32 lanes of warp 0 of the
// single last-retiring block (with global-acquire visibility into shOut[0..kTotSlots-1],
// and state->ekinAccum / vcmAccum / retireCount already self-zeroed).
template<int MaxTcGroups, bool ComputeVcm, EkinReduceMode Mode, int BlockDim, bool UseDf>
__device__ __forceinline__ bool reduceAndRetireFastWarp0(int                                numSlots,
                                                         const float4* __restrict__         vSlot,
                                                         const int* __restrict__            origOfSlot,
                                                         const float* __restrict__          massOrig,
                                                         const unsigned short* __restrict__ tcGroupSlot,
                                                         const unsigned short* __restrict__ tcGroupOrig,
                                                         int                                ngtc,
                                                         CouplingState* __restrict__        state,
                                                         double                             shWarp[][BlockDim / 32],
                                                         double                             shOut[])
{
    static_assert((BlockDim % 32) == 0 && BlockDim >= 32 && BlockDim <= 1024, "Invalid BlockDim");
    constexpr int  kNumWarps     = BlockDim / 32;
    constexpr int  kComp         = compPerGroupForMode(Mode);
    constexpr int  kEkinSlots    = MaxTcGroups * kComp;
    constexpr int  kTotSlots     = kEkinSlots + (ComputeVcm ? 4 : 0);
    constexpr bool SingleTcGroup = (MaxTcGroups == 1);
    const int      useSlots      = SingleTcGroup ? kComp : (ngtc * kComp);
    const int      stride        = BlockDim * static_cast<int>(gridDim.x);
    const int      lane          = threadIdx.x & 31;
    const int      warp          = threadIdx.x >> 5;
    const unsigned wmask         = 0xffffffffU;

    if constexpr (UseDf)
    {
        ThreadEkinAccumDf<MaxTcGroups, Mode, kNumWarps> acc{};
        [[maybe_unused]] Df px{}, py{}, pz{}, mtot{};
        for (int slot = static_cast<int>(blockIdx.x) * BlockDim + static_cast<int>(threadIdx.x);
             slot < numSlots; slot += stride)
        {
            const float4 vi   = vSlot[slot];
            const float  invM = vi.w;
            if (invM <= 0.0f) continue;
            const float mf  = (massOrig != nullptr) ? __ldg(&massOrig[origOfSlot[slot]]) : __frcp_rn(invM);
            const float hmf = 0.5f * mf;
            int         grp = 0;
            if constexpr (!SingleTcGroup)
            {
                grp = (tcGroupSlot != nullptr) ? static_cast<int>(tcGroupSlot[slot])
                                               : static_cast<int>(__ldg(&tcGroupOrig[origOfSlot[slot]]));
            }
            acc.add(grp, hmf, vi.x, vi.y, vi.z);
            if constexpr (ComputeVcm)
            {
                px   = dfAdd(px, twoProd(mf, vi.x));
                py   = dfAdd(py, twoProd(mf, vi.y));
                pz   = dfAdd(pz, twoProd(mf, vi.z));
                mtot = dfAdd(mtot, { mf, 0.0f });
            }
        }
        acc.storeWarps(lane, warp, shWarp, useSlots);
        if constexpr (ComputeVcm)
        {
            const Df spx = warpSumDf(px);
            const Df spy = warpSumDf(py);
            const Df spz = warpSumDf(pz);
            const Df smm = warpSumDf(mtot);
            if (lane == 0)
            {
                shWarp[kEkinSlots + 0][warp] = spx.toDouble();
                shWarp[kEkinSlots + 1][warp] = spy.toDouble();
                shWarp[kEkinSlots + 2][warp] = spz.toDouble();
                shWarp[kEkinSlots + 3][warp] = smm.toDouble();
            }
        }
    }
    else
    {
        ThreadEkinAccum<MaxTcGroups, Mode> acc;
        [[maybe_unused]] double px = 0.0, py = 0.0, pz = 0.0, mtot = 0.0;
        for (int slot = static_cast<int>(blockIdx.x) * BlockDim + static_cast<int>(threadIdx.x);
             slot < numSlots; slot += stride)
        {
            const float4 vi   = vSlot[slot];
            const float  invM = vi.w;
            if (invM <= 0.0f) continue;
            const float mf  = (massOrig != nullptr) ? __ldg(&massOrig[origOfSlot[slot]]) : __frcp_rn(invM);
            const float hmf = 0.5f * mf;
            int         grp = 0;
            if constexpr (!SingleTcGroup)
            {
                grp = (tcGroupSlot != nullptr) ? static_cast<int>(tcGroupSlot[slot])
                                               : static_cast<int>(__ldg(&tcGroupOrig[origOfSlot[slot]]));
            }
            acc.add(grp, hmf, vi.x, vi.y, vi.z);
            if constexpr (ComputeVcm)
            {
                const double m = static_cast<double>(mf);
                px += m * static_cast<double>(vi.x);
                py += m * static_cast<double>(vi.y);
                pz += m * static_cast<double>(vi.z);
                mtot += m;
            }
        }
        if constexpr (Mode == EkinReduceMode::Trace1 && MaxTcGroups == 1)
        {
            warpStoreDouble(acc.tr, lane, warp, shWarp[0]);
        }
        else if constexpr (Mode == EkinReduceMode::Diag3 && MaxTcGroups == 1)
        {
            warpStoreDouble(acc.e0, lane, warp, shWarp[0]);
            warpStoreDouble(acc.e1, lane, warp, shWarp[1]);
            warpStoreDouble(acc.e2, lane, warp, shWarp[2]);
        }
        else if constexpr (Mode == EkinReduceMode::Full6 && MaxTcGroups == 1)
        {
            warpStoreDouble(acc.e0, lane, warp, shWarp[0]);
            warpStoreDouble(acc.e1, lane, warp, shWarp[1]);
            warpStoreDouble(acc.e2, lane, warp, shWarp[2]);
            warpStoreDouble(acc.e3, lane, warp, shWarp[3]);
            warpStoreDouble(acc.e4, lane, warp, shWarp[4]);
            warpStoreDouble(acc.e5, lane, warp, shWarp[5]);
        }
        else if constexpr (Mode == EkinReduceMode::Diag3 && MaxTcGroups == 2)
        {
            warpStoreDouble(acc.a0, lane, warp, shWarp[0]);
            warpStoreDouble(acc.a1, lane, warp, shWarp[1]);
            warpStoreDouble(acc.a2, lane, warp, shWarp[2]);
            warpStoreDouble(acc.b0, lane, warp, shWarp[3]);
            warpStoreDouble(acc.b1, lane, warp, shWarp[4]);
            warpStoreDouble(acc.b2, lane, warp, shWarp[5]);
        }
        else if constexpr (Mode == EkinReduceMode::Full6 && MaxTcGroups == 2)
        {
            warpStoreDouble(acc.a0, lane, warp, shWarp[0]);
            warpStoreDouble(acc.a1, lane, warp, shWarp[1]);
            warpStoreDouble(acc.a2, lane, warp, shWarp[2]);
            warpStoreDouble(acc.a3, lane, warp, shWarp[3]);
            warpStoreDouble(acc.a4, lane, warp, shWarp[4]);
            warpStoreDouble(acc.a5, lane, warp, shWarp[5]);
            warpStoreDouble(acc.b0, lane, warp, shWarp[6]);
            warpStoreDouble(acc.b1, lane, warp, shWarp[7]);
            warpStoreDouble(acc.b2, lane, warp, shWarp[8]);
            warpStoreDouble(acc.b3, lane, warp, shWarp[9]);
            warpStoreDouble(acc.b4, lane, warp, shWarp[10]);
            warpStoreDouble(acc.b5, lane, warp, shWarp[11]);
        }
        else
        {
            for (int k = 0; k < useSlots; ++k) warpStoreDouble(acc.v[k], lane, warp, shWarp[k]);
        }
        if constexpr (ComputeVcm)
        {
            px   = warpSumDouble(px);
            py   = warpSumDouble(py);
            pz   = warpSumDouble(pz);
            mtot = warpSumDouble(mtot);
            if (lane == 0)
            {
                shWarp[kEkinSlots + 0][warp] = px;
                shWarp[kEkinSlots + 1][warp] = py;
                shWarp[kEkinSlots + 2][warp] = pz;
                shWarp[kEkinSlots + 3][warp] = mtot;
            }
        }
    }
    __syncthreads();

    if (warp != 0) return false;

    if (gridDim.x == 1U)
    {
        for (int s = lane; s < kTotSlots; s += 32)
        {
            if (s < useSlots || (ComputeVcm && s >= kEkinSlots))
            {
                double sum = 0.0;
#pragma unroll
                for (int w = 0; w < kNumWarps; ++w) sum += shWarp[s][w];
                shOut[s] = sum;
            }
        }
        __syncwarp(wmask);
        return true;
    }

    for (int s = lane; s < kTotSlots; s += 32)
    {
        if (s < useSlots)
        {
            double sum = 0.0;
#pragma unroll
            for (int w = 0; w < kNumWarps; ++w) sum += shWarp[s][w];
            atomicAdd(&state->ekinAccum[s / kComp][s % kComp], sum);
        }
        else if constexpr (ComputeVcm)
        {
            if (s >= kEkinSlots)
            {
                double sum = 0.0;
#pragma unroll
                for (int w = 0; w < kNumWarps; ++w) sum += shWarp[s][w];
                atomicAdd(&state->vcmAccum[s - kEkinSlots], sum);
            }
        }
    }
    __threadfence();
    __syncwarp(wmask);
    int isLast = 0;
    if (lane == 0)
    {
        isLast = (atomicAdd(&state->retireCount, 1U) == gridDim.x - 1U) ? 1 : 0;
    }
    isLast = __shfl_sync(wmask, isLast, 0);
    if (!isLast) return false;
    __threadfence();

    for (int s = lane; s < kTotSlots; s += 32)
    {
        if (s < useSlots)
        {
            shOut[s]                             = __ldcg(&state->ekinAccum[s / kComp][s % kComp]);
            state->ekinAccum[s / kComp][s % kComp] = 0.0;
        }
        else if constexpr (ComputeVcm)
        {
            if (s >= kEkinSlots)
            {
                shOut[s]                         = __ldcg(&state->vcmAccum[s - kEkinSlots]);
                state->vcmAccum[s - kEkinSlots]  = 0.0;
            }
        }
    }
    if (lane == 0) state->retireCount = 0U;
    __syncwarp(wmask);
    return true;
}

} // namespace detail

// Multi-block hybrid KE-only reduction + mu/invMu=1.0 reset (any grid >= 1).
template<int            MaxTcGroups,
         EkinReduceMode Mode     = EkinReduceMode::Diag3,
         int            BlockDim = 256,
         bool           UseDf    = true>
__launch_bounds__(BlockDim) __global__
        void reduceEkinOnlyFastFloat4Kernel(int                                numSlots,
                                            const float4* __restrict__         vSlot,
                                            const int* __restrict__            origOfSlot,
                                            const float* __restrict__          massOrig,
                                            const unsigned short* __restrict__ tcGroupSlot,
                                            const unsigned short* __restrict__ tcGroupOrig,
                                            int                                ngtc,
                                            CouplingState* __restrict__        state)
{
    static_assert(MaxTcGroups >= 1 && MaxTcGroups <= c_maxTcGroups, "Invalid MaxTcGroups");
    static_assert(Mode != EkinReduceMode::Trace1 || MaxTcGroups == 1, "Trace1 requires MaxTcGroups == 1");
    constexpr int kComp      = detail::compPerGroupForMode(Mode);
    constexpr int kEkinSlots = MaxTcGroups * kComp;
    __shared__ double shWarp[kEkinSlots][BlockDim / 32];
    __shared__ double shOut[kEkinSlots];
    const int         nG = (MaxTcGroups == 1) ? 1 : ngtc;

    if (!detail::reduceAndRetireFastWarp0<MaxTcGroups, false, Mode, BlockDim, UseDf>(
                numSlots, vSlot, origOfSlot, massOrig, tcGroupSlot, tcGroupOrig, nG, state, shWarp, shOut))
    {
        return;
    }

    const int      lane  = threadIdx.x;
    const unsigned wmask = 0xffffffffU;
    if constexpr (Mode == EkinReduceMode::Trace1)
    {
        if (lane == 0)
        {
            const double ek       = shOut[0];
            const double prev     = state->ekinh[0][0] + state->ekinh[0][1] + state->ekinh[0][2];
            state->ekinhOld[0][0] = state->haveEkinhOld ? prev : ek;
            state->ekinhOld[0][1] = 0.0;
            state->ekinhOld[0][2] = 0.0;
            state->ekinh[0][0]    = ek;
            state->ekinh[0][1]    = 0.0;
            state->ekinh[0][2]    = 0.0;
            state->haveEkinhOld   = 1;
            state->mu[0] = state->mu[1] = state->mu[2] = 1.0f;
            state->invMu[0] = state->invMu[1] = state->invMu[2] = 1.0f;
        }
    }
    else
    {
        const int hadOld = state->haveEkinhOld;
        __syncwarp(wmask);
        const int useSl = nG * kComp;
        for (int s = lane; s < useSl; s += 32)
        {
            const int    g        = s / kComp;
            const int    k        = s % kComp;
            const double val      = shOut[s];
            state->ekinhOld[g][k] = hadOld ? state->ekinh[g][k] : val;
            state->ekinh[g][k]    = val;
        }
        if (lane == 0)
        {
            state->haveEkinhOld = 1;
            state->mu[0] = state->mu[1] = state->mu[2] = 1.0f;
            state->invMu[0] = state->invMu[1] = state->invMu[2] = 1.0f;
        }
    }
}

// Multi-block hybrid fused L2 coupling epilogue (any grid >= 1).
// V72D (P1b, 2026-12-18): optional deferred per-triangle reduction handoff from
// opus_bonded::v72d::constrainedUpdateTriV72dKernel (DEFER = true). Matches v72d::TriReduceArgs.
struct DeferredTriReduce
{
    const float* triRed       = nullptr; // [nSmall * 13], nullptr = disabled
    int          nSmall       = 0;       // 0..128 (v72 uses 1..128)
    int          nConstraints = 0;
    float        dt           = 0.0f;
    int          vir          = 0;       // 0 or 1
    int          ener         = 0;       // 0 or 1
    int          doSpread     = 0;       // 0 or 1
    double*      shakeVir6    = nullptr;
    float*       constrRmsd   = nullptr;
};

namespace detail
{
// Bitwise replay of opus_bonded::v72::v0Tree<VIR, ENER> inside warp 0 of the retiring CTA.
// Each 32-lane xor butterfly leaves identical IEEE FP32 bits in every lane (addition commutes),
// so lane c accumulates `sum += double(r)` over w = 0..ceil(nSmall/32)-1 in exact v0Tree order.
// Same-stream kernel boundary guarantees L2 visibility of triRed written by the triangle kernel.
__device__ __forceinline__ void reduceDeferredTriWarp0(const DeferredTriReduce& d,
                                                       double                   shVir[],
                                                       double*                  forceVir6,
                                                       int                      zeroAccumCount)
{
    constexpr unsigned kMask = 0xffffffffU;
    const int          lane  = threadIdx.x & 31;
    const int          nSmall = d.nSmall;
    const int          cStart = d.vir ? 0 : 12;
    const int          cEnd   = d.ener ? 13 : (d.doSpread ? 12 : 6);
    double             sum    = 0.0;
    for (int w = 0; w < 4; ++w)
    {
        if (w * 32 >= nSmall)
        {
            break;
        }
        const int  t  = w * 32 + lane;
        const bool in = (t < nSmall);
        float      r[13];
#pragma unroll
        for (int c = 0; c < 13; ++c)
        {
            r[c] = (in && c >= cStart && c < cEnd) ? __ldcg(&d.triRed[t * 13 + c]) : 0.0f;
        }
#pragma unroll
        for (int c = 0; c < 13; ++c)
        {
            if (c >= cStart && c < cEnd)
            {
                float v = r[c];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                {
                    v += __shfl_xor_sync(kMask, v, o);
                }
                if (lane == c)
                {
                    sum += static_cast<double>(v);
                }
            }
        }
    }
    if (lane < 6)
    {
        if (d.vir)
        {
            const double sv = (0.5 / (static_cast<double>(d.dt) * static_cast<double>(d.dt))) * sum;
            shVir[6 + lane] = sv;
            if (d.shakeVir6 != nullptr && (6 + lane) >= zeroAccumCount)
            {
                d.shakeVir6[lane] = sv;
            }
        }
    }
    else if (lane < 12)
    {
        if (d.vir && d.doSpread)
        {
            const int    k  = lane - 6;
            const double nv = shVir[k] + (-0.5 * sum);
            shVir[k]        = nv;
            if (forceVir6 != nullptr && k >= zeroAccumCount)
            {
                forceVir6[k] = nv;
            }
        }
    }
    else if (lane == 12)
    {
        if (d.ener && d.constrRmsd != nullptr)
        {
            d.constrRmsd[0] = (d.nConstraints > 0) ? static_cast<float>(sqrt(sum / d.nConstraints)) : 0.0f;
        }
    }
}
} // namespace detail

// forceVir6 / shakeVir6 / potTerms6 are intentionally NOT __restrict__.
// Pass zeroAccumCount = (DoPressure || DoCRescale || RecordRawEnergy) ? kAccumulatorCount : 0
// to zero forceVir6[0 .. zeroAccumCount - 1] on the compute engine (no cudaMemsetAsync bubble).
template<int            MaxTcGroups,
         bool           ComputeVcm,
         bool           DoPressure,
         bool           DoCRescale,
         bool           PrecomputeNextVRescale,
         bool           RecordRawEnergy,
         bool           CachedRngOnly = true,
         EkinReduceMode Mode          = EkinReduceMode::Full6,
         int            BlockDim      = 256,
         bool           UseDf         = true>
__launch_bounds__(BlockDim) __global__
        void fusedReduceAndCoupleFastFloat4Kernel(int                                numSlots,
                                                  const float4* __restrict__         vSlot,
                                                  const int* __restrict__            origOfSlot,
                                                  const float* __restrict__          massOrig,
                                                  const unsigned short* __restrict__ tcGroupSlot,
                                                  const unsigned short* __restrict__ tcGroupOrig,
                                                  const CouplingParams* __restrict__ params,
                                                  CouplingState* __restrict__        state,
                                                  double*                            forceVir6,
                                                  const double*                      shakeVir6,
                                                  const double*                      potTerms6,
                                                  const float*                       constrRmsd,
                                                  RawEnergySample* __restrict__      ringBuf,
                                                  int* __restrict__                  ringCount,
                                                  int                                ringCap,
                                                  int                                offsetInEpoch,
                                                  int                                zeroAccumCount = 0,
                                                  DeferredTriReduce                  deferredTri    = {})
{
    static_assert(MaxTcGroups >= 1 && MaxTcGroups <= c_maxTcGroups, "Invalid MaxTcGroups");
    static_assert(Mode != EkinReduceMode::Trace1 || MaxTcGroups == 1, "Trace1 requires MaxTcGroups == 1");
    static_assert(!RecordRawEnergy || Mode == EkinReduceMode::Full6, "RecordRawEnergy requires EkinReduceMode::Full6");
    constexpr int  kComp         = detail::compPerGroupForMode(Mode);
    constexpr int  kEkinSlots    = MaxTcGroups * kComp;
    constexpr int  kTotSlots     = kEkinSlots + (ComputeVcm ? 4 : 0);
    constexpr bool SingleTcGroup = (MaxTcGroups == 1);
    __shared__ double shWarp[kTotSlots][BlockDim / 32];
    __shared__ double shOut[kTotSlots];
    __shared__ double shVir[(DoPressure || DoCRescale || RecordRawEnergy) ? 18 : 1];
    __shared__ double shScalar[(DoPressure || DoCRescale) ? 2 : 1];
    if (false)
    {
        (void)shVir[0];
        (void)shScalar[0];
    }

    const int ngtc = SingleTcGroup ? 1 : params->ngtc;
    if (!detail::reduceAndRetireFastWarp0<MaxTcGroups, ComputeVcm, Mode, BlockDim, UseDf>(
                numSlots, vSlot, origOfSlot, massOrig, tcGroupSlot, tcGroupOrig, ngtc, state, shWarp, shOut))
    {
        return;
    }

    const int      lane  = threadIdx.x;
    const unsigned wmask = 0xffffffffU;
    const int      useSl = ngtc * kComp;

    if constexpr (Mode == EkinReduceMode::Trace1)
    {
        if (lane == 0)
        {
            const double ek       = shOut[0];
            const double prev     = state->ekinh[0][0] + state->ekinh[0][1] + state->ekinh[0][2];
            state->ekinhOld[0][0] = state->haveEkinhOld ? prev : ek;
            state->ekinhOld[0][1] = 0.0;
            state->ekinhOld[0][2] = 0.0;
            state->ekinh[0][0]    = ek;
            state->ekinh[0][1]    = 0.0;
            state->ekinh[0][2]    = 0.0;
            state->haveEkinhOld   = 1;
        }
    }
    else
    {
        const int hadOld = state->haveEkinhOld;
        __syncwarp(wmask);
        for (int s = lane; s < useSl; s += 32)
        {
            const int    g        = s / kComp;
            const int    k        = s % kComp;
            const double val      = shOut[s];
            state->ekinhOld[g][k] = hadOld ? state->ekinh[g][k] : val;
            state->ekinh[g][k]    = val;
        }
        if (lane == 0) state->haveEkinhOld = 1;
    }

    if constexpr (ComputeVcm)
    {
        if (lane == 0)
        {
            const double mx = shOut[kEkinSlots + 0];
            const double my = shOut[kEkinSlots + 1];
            const double mz = shOut[kEkinSlots + 2];
            const double mm = shOut[kEkinSlots + 3];
            if (mm > 0.0)
            {
                const double invM = detail::rcpDouble2NR(mm);
                state->vcm[0]     = static_cast<float>(mx * invM);
                state->vcm[1]     = static_cast<float>(my * invM);
                state->vcm[2]     = static_cast<float>(mz * invM);
            }
            else
            {
                state->vcm[0] = state->vcm[1] = state->vcm[2] = 0.0f;
            }
        }
    }

    if constexpr (DoPressure || DoCRescale || RecordRawEnergy)
    {
        if (lane < 6) shVir[lane] = (forceVir6 != nullptr) ? __ldcg(&forceVir6[lane]) : 0.0;
        else if (lane < 12) shVir[lane] = (shakeVir6 != nullptr && (deferredTri.triRed == nullptr || !deferredTri.vir))
                                                    ? __ldcg(&shakeVir6[lane - 6])
                                                    : 0.0;
        else if (lane < 18) shVir[lane] = (RecordRawEnergy && potTerms6 != nullptr) ? __ldcg(&potTerms6[lane - 12]) : 0.0;
        __syncwarp(wmask);
        if (deferredTri.triRed != nullptr)
        {
            detail::reduceDeferredTriWarp0(deferredTri, shVir, forceVir6, zeroAccumCount);
        }
    }
    else
    {
        (void)deferredTri;
    }
    __syncwarp(wmask);

    const int64_t step       = state->epochStartStep + static_cast<int64_t>(offsetInEpoch);
    const bool    cacheValid = (state->rngCacheEpochStart == state->epochStartStep
                                && offsetInEpoch >= 0 && offsetInEpoch < 64);
    (void)step;
    (void)cacheValid;

    if constexpr (DoPressure || DoCRescale)
    {
        if (lane == 0)
        {
            const double bx = state->box[0], by = state->box[1], bz = state->box[2];
            state->lastBox[0] = bx; state->lastBox[1] = by; state->lastBox[2] = bz;
            const double invSqrtVol = detail::rsqrtDouble2NR(bx * by * bz);
            const double invVol     = invSqrtVol * invSqrtVol;
            shScalar[0]             = invSqrtVol;
            shScalar[1]             = invVol;
            if constexpr (Mode == EkinReduceMode::Trace1)
            {
                const double ekFull   = 0.5 * (state->ekinh[0][0] + state->ekinhOld[0][0]);
                const double virTr    = (shVir[0] + shVir[6]) + (shVir[1] + shVir[7]) + (shVir[2] + shVir[8]);
                state->ekinFullScalar = ekFull;
                state->scalarPres     = (ekFull - virTr) * (c_presfac * (2.0 / 3.0) * invVol);
            }
            else if constexpr (Mode == EkinReduceMode::Diag3)
            {
                double ekt0 = 0.0, ekt1 = 0.0, ekt2 = 0.0;
                for (int g = 0; g < ngtc; ++g)
                {
                    if (params->nrdf[g] > 0.0)
                    {
                        const double f0 = 0.5 * (state->ekinh[g][0] + state->ekinhOld[g][0]);
                        const double f1 = 0.5 * (state->ekinh[g][1] + state->ekinhOld[g][1]);
                        const double f2 = 0.5 * (state->ekinh[g][2] + state->ekinhOld[g][2]);
                        state->ekinf[g][0] = f0; state->ekinf[g][1] = f1; state->ekinf[g][2] = f2;
                        ekt0 += f0; ekt1 += f1; ekt2 += f2;
                    }
                }
                state->ekinTotal[0] = ekt0; state->ekinTotal[1] = ekt1; state->ekinTotal[2] = ekt2;
                state->ekinFullScalar = ekt0 + ekt1 + ekt2;
                const double fac      = c_presfac * 2.0 * invVol;
                state->pres[0]        = (ekt0 - (shVir[0] + shVir[6])) * fac;
                state->pres[1]        = (ekt1 - (shVir[1] + shVir[7])) * fac;
                state->pres[2]        = (ekt2 - (shVir[2] + shVir[8])) * fac;
                state->scalarPres     = (state->pres[0] + state->pres[1] + state->pres[2]) / 3.0;
            }
            else
            {
                double totNrdf = 0.0;
                for (int k = 0; k < 6; ++k) state->ekinTotal[k] = 0.0;
                for (int g = 0; g < ngtc; ++g)
                {
                    if (params->nrdf[g] > 0.0)
                    {
#pragma unroll
                        for (int k = 0; k < 6; ++k)
                        {
                            const double fk    = 0.5 * (state->ekinh[g][k] + state->ekinhOld[g][k]);
                            state->ekinf[g][k] = fk;
                            state->ekinTotal[k] += fk;
                        }
                        totNrdf += params->nrdf[g];
                    }
                }
                state->ekinFullScalar = state->ekinTotal[0] + state->ekinTotal[1] + state->ekinTotal[2];
                state->tempFull       = (totNrdf > 0.0)
                                                ? (2.0 * state->ekinFullScalar * detail::rcpDouble2NR(totNrdf * c_boltz))
                                                : 0.0;
                const double fac = c_presfac * 2.0 * invVol;
#pragma unroll
                for (int k = 0; k < 6; ++k) state->pres[k] = (state->ekinTotal[k] - (shVir[k] + shVir[6 + k])) * fac;
                state->scalarPres = (state->pres[0] + state->pres[1] + state->pres[2]) / 3.0;
            }
        }
        __syncwarp(wmask);
    }

    if constexpr (DoCRescale)
    {
        if (lane == 0)
        {
            if (cacheValid && params->pcoupleType != PCoupleType::None && params->nstpcouple > 0
                && (step % params->nstpcouple) == 0)
            {
                detail::applyCRescaleCachedCompact(*params, *state, offsetInEpoch,
                                                   shVir[0], shVir[1], shVir[2],
                                                   shVir[6], shVir[7], shVir[8], shScalar[0]);
            }
            else if constexpr (CachedRngOnly)
            {
                if (params->pcoupleType != PCoupleType::None && params->nstpcouple > 0
                    && (step % params->nstpcouple) == 0)
                {
                    atomicAdd(&state->rngCacheMissCount, 1U);
                }
                state->mu[0] = state->mu[1] = state->mu[2] = 1.0f;
                state->invMu[0] = state->invMu[1] = state->invMu[2] = 1.0f;
            }
            else
            {
                const double fv[6] = { shVir[0], shVir[1], shVir[2], shVir[3], shVir[4], shVir[5] };
                const double sv[6] = { shVir[6], shVir[7], shVir[8], shVir[9], shVir[10], shVir[11] };
                updateCRescaleSlow(*params, *state, step, fv, sv);
            }
        }
    }
    else if (lane == 0)
    {
        state->mu[0] = state->mu[1] = state->mu[2] = 1.0f;
        state->invMu[0] = state->invMu[1] = state->invMu[2] = 1.0f;
    }
    __syncwarp(wmask);

    if constexpr (RecordRawEnergy)
    {
        const int idx = (ringCount != nullptr) ? *ringCount : ringCap;
        if (ringBuf != nullptr && idx < ringCap)
        {
            RawEnergySample& out = ringBuf[idx];
            if (lane == 0)
            {
                out.step = step;
                out.lastBox[0] = state->lastBox[0]; out.lastBox[1] = state->lastBox[1]; out.lastBox[2] = state->lastBox[2];
                out.barosIntegral = state->barosIntegral;
                out.constrRmsd    = (constrRmsd != nullptr) ? constrRmsd[0] : 0.0f;
                out._pad          = 0;
#ifdef GMX5X_EWALD
                out.coulRecip     = (potTerms6 != nullptr) ? __ldcg(&potTerms6[6]) : 0.0;
#endif
            }
            if (lane < 6)
            {
                out.potTerms[lane] = shVir[12 + lane];
                out.forceVir[lane] = shVir[lane];
                out.shakeVir[lane] = shVir[6 + lane];
                out.pres[lane]     = state->pres[lane];
            }
            for (int s = lane; s < c_maxTcGroups * 6; s += 32)
            {
                const int g = s / 6, k = s % 6;
                out.ekinf[g][k] = (g < ngtc) ? state->ekinf[g][k] : 0.0;
                out.ekinh[g][k] = (g < ngtc) ? state->ekinh[g][k] : 0.0;
            }
            if (lane < c_maxTcGroups)
            {
                out.thermIntegral[lane] = (lane < ngtc) ? state->thermIntegral[lane] : 0.0;
                out.lambda[lane]        = (lane < ngtc) ? appliedLambdaForStep(*state, lane, step) : 1.0f;
            }
            __syncwarp(wmask);
            if (lane == 0) *ringCount = idx + 1;
        }
        __syncwarp(wmask);
    }

    if constexpr (PrecomputeNextVRescale)
    {
        if (lane < ngtc)
        {
            state->prevThermIntegral[lane] = state->thermIntegral[lane];
            state->prevLambda[lane]        = state->lambda[lane];
        }
        if (lane == 0)
        {
            state->prevTcForStep        = state->precomputedTcForStep;
            state->precomputedTcForStep = step + 1;
        }
        __syncwarp(wmask);
        if (cacheValid && params->nsttcouple > 0 && (step % params->nsttcouple) == 0)
        {
            if (lane < ngtc) detail::applyVRescaleGroupCompact(*params, *state, lane, offsetInEpoch);
        }
        else if constexpr (CachedRngOnly)
        {
            if (lane == 0 && params->nsttcouple > 0 && (step % params->nsttcouple) == 0)
            {
                atomicAdd(&state->rngCacheMissCount, 1U);
            }
            if (lane < ngtc) state->lambda[lane] = 1.0f;
        }
        else if (lane == 0)
        {
            updateVRescaleSlow(*params, *state, step + 1);
        }
    }

    if constexpr (DoPressure || DoCRescale || RecordRawEnergy)
    {
        if (forceVir6 != nullptr && zeroAccumCount > 0)
        {
            for (int k = lane; k < zeroAccumCount; k += 32) forceVir6[k] = 0.0;
        }
    }
}

#endif // __CUDACC__

} // namespace gmx5x

#endif // GMX5X_NEON_COUPLING_KERNELS_CUH
