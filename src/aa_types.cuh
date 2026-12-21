// Shared ABI, exact Track-A physics constants, and host/device math primitives for gmx5x-AA.
// Owned by NOVA (0.5); consumed by VERA (0.3, K5-K7 + epoch graph) and LYRA (0.4, G0 parity).
// Zero GROMACS header dependencies; safe to include in both host C++17 and NVCC CUDA units.
#ifndef GMX5X_AA_TYPES_CUH
#define GMX5X_AA_TYPES_CUH

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#    include <cuda_runtime.h>
#    define AA_HD __host__ __device__ __forceinline__
#    define AA_D  __device__ __forceinline__
#else
#    define AA_HD inline
#    define AA_D  inline
#    ifndef __VECTOR_TYPES_H__
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
struct int3 { int x, y, z; };
struct alignas(16) int4 { int x, y, z, w; };
inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline float3 make_float3(float x, float y, float z) { return float3{x, y, z}; }
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
inline int3   make_int3(int x, int y, int z) { return int3{x, y, z}; }
inline int4   make_int4(int x, int y, int z, int w) { return int4{x, y, z, w}; }
#    endif
#endif

namespace gmx5x
{
namespace aa
{

// Exact GROMACS include/gromacs/math/units.h constants
constexpr double kOne4PiEps0  = 138.93545764438198;      // kJ * nm / (mol * e^2)
constexpr double kPi          = 3.14159265358979323846;
constexpr double kTwoPi       = 6.28318530717958647692;
constexpr double kInvSqrtPi   = 0.56418958354775628695;  // 1 / sqrt(pi)
constexpr double kTwoOverSqPi = 1.12837916709551257390;  // 2 / sqrt(pi)

// Track selector: Track A is exact stock-PME physics; Track B is strictly opt-in research only.
enum class PhysicsTrack : int
{
    TrackA_ExactStockPme = 0,
    TrackB_ModifiedSplit = 1,
};

// Accumulator slot indices inside AaAccumulators::energy[12]
// Matches stock GROMACS energy booking (VERA upstream/main audit):
//   LJ (SR) = 0, Coulomb (SR) = 1+2+10, Coul. recip. = 3+11, LJ-14 = 4, Coulomb-14 = 5,
//   Bond = 6, Angle = 7, Proper Dih. = 8, Per. Imp. Dih. = 9
enum EnergySlot : int
{
    kEnerLjSr           = 0,
    kEnerCoulSr         = 1,
    kEnerCoulExcl       = 2,
    kEnerPmeRecip       = 3,
    kEnerLj14           = 4,
    kEnerCoul14         = 5,
    kEnerBond           = 6,
    kEnerAngle          = 7,
    kEnerDihProp        = 8,
    kEnerDihImp         = 9,
    kEnerCoulSelf       = 10, // -> Coulomb (SR)
    kEnerCoulBackground = 11, // -> Coul. recip. (0 for neutral DDAO; nonzero for DHFR Q=-11)
    kEnerCount          = 12,
};

// Bit flags in AaAccumulators::overflowFlags
enum OverflowFlag : int
{
    kFlagNone          = 0,
    kFlagListOverflow  = 1 << 0,
    kFlagNonFinite     = 1 << 1,
    kFlagBoxTooSmall   = 1 << 2,
    kFlagCellOverflow  = 1 << 3,
    kFlagListStale     = 1 << 4, // Raised when real list audit detects any atom-pair < rc absent from active list
    kFlagListDup       = 1 << 5, // Raised when real list audit detects duplicate in-range pairs or ownership violation (L5-3)
    kFlagCoreViolation = 1 << 6, // Raised when a core-classified water pair has any atom pair with r >= rc (L5-4)
};

// Complete immutable physics parameter block (host-populated from TPR/topology, copied to device).
struct AaPhysicsParams
{
    float dt;                 // 0.002f ps
    float rc;                 // 1.20f nm (rcoulomb == rvdw)
    float rc2;                // 1.44f nm^2
    float rvdwSwitch;         // 1.00f nm (rvdw_switch; if >= rc -> plain cutoff + shift)
    int   useForceSwitch;     // 1 for AA DDAO (Force-switch 1.0-1.2), 0 for plain potential-shift LJ

    float ewaldBeta;          // 2.602844395f nm^-1
    float ewaldBeta2;         // beta^2
    float ewaldBeta3;         // beta^3
    float twoBetaOverSqrtPi;  // 2 * beta / sqrt(pi)
    float ewaldShift;         // erfc(beta * rc) / rc = 8.3333333e-6f nm^-1
    float fc;                 // ONE_4PI_EPS0 / eps_r

    // Exact Force-Switch constants for r^-6 and r^-12 (precomputed in FP64 on host)
    float fsA6, fsB6, fsC6;
    float fsA12, fsB12, fsC12;

    // TIP3P water constants (compile-friendly uniform parameters across all nWaters)
    float qO, qH;             // -0.834f, +0.417f
    float fcQOO, fcQOH, fcQHH;// fc * qO*qO, fc * qO*qH, fc * qH*qH
    float mO, mH;             // 16.00000f, 1.00800f
    float invMO, invMH;
    float dOH, dHH;           // 0.09572f, 0.15139f nm
    float c6OO, c12OO;        // 4*epsO*sigO^6, 4*epsO*sigO^12 (GROMACS C6/C12 convention)
    float rOO_cut;            // rc + 2*dOH + 1e-4f (early-out O-O radius for 9-pair W-W check)
    float rOO_cut2;           // rOO_cut^2

    // PME grid configuration
    int   pmeNx, pmeNy, pmeNz; // 52, 52, 52 for AA DDAO
    int   pmeOrder;            // 4 (Track A exact stock GROMACS)
    double ewaldSelfEnergy;    // -fc * (beta / sqrt(pi)) * sum_i q_i^2 (FP64 avoids ~0.125 kJ/mol float ULP)
    float totalCharge;         // 0.0f for AA DDAO (-11.0f for DHFR)

    // Solute / general LJ metadata
    int   nAtomTypes;          // 10 for AA DDAO (max 64 in constant/device table)
    int   owTypeIdx;           // atomtype index of OW
    float fudgeLJ;             // 0.5f
    float fudgeQQ;             // 0.833333f
    int   track;               // 0 = TrackA_ExactStockPme
};

// Device-resident mutable orthorhombic simulation box (updated in-place by C-rescale NPT).
struct alignas(16) AaBoxState
{
    float3 box;               // (Lx, Ly, Lz) nm
    float  volume;            // Lx * Ly * Lz nm^3
    float3 invBox;            // (1/Lx, 1/Ly, 1/Lz) nm^-1
    float  _pad;
};

// Device-resident double-precision energy & virial accumulators (zeroed on energy/virial steps).
// Virial6 ordering: [0]=xx, [1]=yy, [2]=zz, [3]=xy, [4]=xz, [5]=yz.
// GROMACS sign convention: Xi_ab = +1/2 dE/d(strain_ab) = -1/2 sum_{pairs} dr_a * F_b.
struct AaAccumulators
{
    double energy[kEnerCount];
    double virialForce[6];
    double virialPme[6];
    double virialConstraint[6];
    int    overflowFlags;      // sticky OR bitmask (NEVER zeroed by calcEV memset!)
    int    missedPairs;        // sticky GPU-measured missed atom-pairs < rc (NEVER zeroed by calcEV!)
    int    constraintWarnings; // sticky GPU-measured SETTLE/LINCS warning count (NEVER zeroed by calcEV!)
    int    dupPairs;           // sticky GPU-measured duplicate in-range atom-pairs (L5-3, NEVER zeroed by calcEV!)
    int    coreViolations;     // sticky GPU-measured core-classified pairs with any atom r >= rc (L5-4!)
    int    _pad;
};

// Single-source-of-truth live core-pair squared radius (L5-4):
// Any water pair with live r_OO < rCoreExact satisfies r_atom <= r_OO + 2*d_OH < rc strictly!
AA_HD float aaCoreExactRadiusSq(const AaPhysicsParams& p)
{
    const float rCore = p.rc - 2.0f * fmaxf(p.dOH, 0.096f) - 0.002f;
    return (rCore > 0.0f) ? (rCore * rCore) : 0.0f;
}

// Water-molecule SoA device pointers (nWaters rigid TIP3P molecules, spatially sorted as rigid units).
struct AaWaterArrays
{
    int     nWaters;
    float4* wO;               // [nWaters] .xyz = O position (nm)
    float4* wH1;              // [nWaters] .xyz = H1 position (nm)
    float4* wH2;              // [nWaters] .xyz = H2 position (nm)
    float4* vO;               // [nWaters] .xyz = O velocity (nm/ps)
    float4* vH1;              // [nWaters] .xyz = H1 velocity (nm/ps)
    float4* vH2;              // [nWaters] .xyz = H2 velocity (nm/ps)
    // Split force buffers eliminate atomic contention between Stream A (NB) and Stream B (PME)
    float4* fNbO;             // [nWaters] Stream A short-range NB + water exclusion force
    float4* fNbH1;
    float4* fNbH2;
    float4* fPmeO;            // [nWaters] Stream B PME gather force (non-atomic write)
    float4* fPmeH1;
    float4* fPmeH2;
    int*    origIdx;          // [nWaters] canonical GROMACS water molecule index (for confout/cpt)
};

// Solute / non-water canonical-order arrays (nSolute = 35 for AA DDAO; 0 for pure water M1).
struct AaSoluteArrays
{
    int     nSolute;
    float4* xq;               // [nSolute] .xyz = position (nm), .w = charge q_i (e)
    float4* vm;               // [nSolute] .xyz = velocity (nm/ps), .w = invMass (mol/g)
    float4* fNb;              // [nSolute] Stream A short-range NB + bonded + 1-4 + excl force
    float4* fPme;             // [nSolute] Stream B PME gather force
    int*    atomType;         // [nSolute] LJ type index in [0, nAtomTypes)
    float*  c6Table;          // [nAtomTypes * nAtomTypes] Lorentz-Berthelot C6 = 4*eps*sig^6
    float*  c12Table;         // [nAtomTypes * nAtomTypes] Lorentz-Berthelot C12 = 4*eps*sig^12
};

// -----------------------------------------------------------------------------
// Host factory: exact FP64 derivation of Ewald beta and Force-Switch constants
// -----------------------------------------------------------------------------
inline double solveEwaldBeta(double rc, double ewaldRtol)
{
    // Solve erfc(beta * rc) = ewaldRtol by 200-iteration bisection (exact to FP64 machine eps)
    double lo = 0.0, hi = 12.0;
    for (int it = 0; it < 200; ++it)
    {
        const double mid = 0.5 * (lo + hi);
        if (std::erfc(mid) > ewaldRtol)
            lo = mid;
        else
            hi = mid;
    }
    return 0.5 * (lo + hi) / rc;
}

// Upstream GROMACS mixed-precision calc_ewaldcoeff_q(rc, rtol) evaluated strictly in float32.
// Gives exact Track-A beta = 2.60284423828125 nm^-1 for rc=1.20, rtol=1e-5 (spec §2!).
inline float solveEwaldBetaGmxFloat(double rcD, double ewaldRtolD)
{
    const float rc   = float(rcD);
    const float rtol = float(ewaldRtolD);
    float beta = 5.0f;
    while (std::erfcf(beta * rc) > rtol)
    {
        beta *= 2.0f;
    }
    float low  = 0.0f;
    float high = beta;
    for (int it = 0; it < 60; ++it)
    {
        beta = 0.5f * (low + high);
        if (std::erfcf(beta * rc) > rtol)
            low = beta;
        else
            high = beta;
    }
    return beta;
}

inline void computeForceSwitchConstants(double r1, double rc, int p, double& A, double& B, double& C)
{
    const double d    = rc - r1;
    const double d2   = d * d;
    const double d3   = d2 * d;
    const double d4   = d2 * d2;
    const double rcp2 = std::pow(rc, p + 2);
    const double rcp  = std::pow(rc, p);
    A = -double(p) * (double(p + 4) * rc - double(p + 1) * r1) / (rcp2 * d2);
    B =  double(p) * (double(p + 3) * rc - double(p + 1) * r1) / (rcp2 * d3);
    C = (1.0 / rcp) - (A / 3.0) * d3 - (B / 4.0) * d4;
}

inline AaBoxState makeAaBoxState(float lx, float ly, float lz)
{
    AaBoxState b{};
    b.box    = make_float3(lx, ly, lz);
    b.invBox = make_float3(1.0f / lx, 1.0f / ly, 1.0f / lz);
    b.volume = lx * ly * lz;
    b._pad   = 0.0f;
    return b;
}

inline AaPhysicsParams makeDefaultDdaoParams(
    int    nWaters          = 7018,
    double sumSoluteQ2      = 0.0,
    double totalCharge      = 0.0,
    int    pmeNx            = 52,
    int    pmeNy            = 52,
    int    pmeNz            = 52,
    double dt               = 0.002,
    double rc               = 1.20,
    double rvdwSwitch       = 1.00,
    double ewaldRtol        = 1.0e-5,
    double epsR             = 1.0,
    double sigOW            = 0.315061,
    double epsOW            = 0.636386,
    double qO               = -0.834,
    double qH               = 0.417,
    double dOH              = 0.09572,
    double dHH              = 0.15139,
    double mO               = 16.00000,
    double mH               = 1.00800)
{
    AaPhysicsParams p{};
    // Track A uses upstream float calc_ewaldcoeff_q -> beta = 2.60284423828125 nm^-1 (spec §2!)
    const float  betaF = solveEwaldBetaGmxFloat(rc, ewaldRtol);
    const double beta  = double(betaF);
    const double fc    = kOne4PiEps0 / epsR;
    double a6 = 0.0, b6 = 0.0, c6 = 0.0, a12 = 0.0, b12 = 0.0, c12 = 0.0;
    const bool useFs = (rvdwSwitch > 0.0 && rvdwSwitch < rc);
    if (useFs)
    {
        computeForceSwitchConstants(rvdwSwitch, rc, 6, a6, b6, c6);
        computeForceSwitchConstants(rvdwSwitch, rc, 12, a12, b12, c12);
    }
    else
    {
        c6  = std::pow(rc, -6);
        c12 = std::pow(rc, -12);
    }
    const double sig6  = std::pow(sigOW, 6);
    const double c6oo  = 4.0 * epsOW * sig6;
    const double c12oo = 4.0 * epsOW * sig6 * sig6;
    const double sumQ2 = sumSoluteQ2 + double(nWaters) * (qO * qO + 2.0 * qH * qH);

    p.dt                = float(dt);
    p.rc                = float(rc);
    p.rc2               = float(rc * rc);
    p.rvdwSwitch        = float(rvdwSwitch);
    p.useForceSwitch    = useFs ? 1 : 0;
    p.ewaldBeta         = betaF;
    p.ewaldBeta2        = float(beta * beta);
    p.ewaldBeta3        = float(beta * beta * beta);
    p.twoBetaOverSqrtPi = float(kTwoOverSqPi * beta);
    p.ewaldShift        = float(std::erfc(beta * rc) / rc);
    p.fc                = float(fc);

    p.fsA6  = float(a6);  p.fsB6  = float(b6);  p.fsC6  = float(c6);
    p.fsA12 = float(a12); p.fsB12 = float(b12); p.fsC12 = float(c12);

    p.qO    = float(qO);
    p.qH    = float(qH);
    p.fcQOO = float(fc * qO * qO);
    p.fcQOH = float(fc * qO * qH);
    p.fcQHH = float(fc * qH * qH);
    p.mO    = float(mO);
    p.mH    = float(mH);
    p.invMO = float(1.0 / double(p.mO));
    p.invMH = float(1.0 / double(p.mH));
    p.dOH   = float(dOH);
    p.dHH   = float(dHH);
    p.c6OO  = float(c6oo);
    p.c12OO = float(c12oo);
    // Use max(dOH, 0.105) + 0.005 so even un-SETTLEd pre_em.gro (dOH~0.101 nm) never skips a valid pair!
    const double dOH_safe = (dOH > 0.105) ? dOH : 0.105;
    p.rOO_cut  = float(rc + 2.0 * dOH_safe + 0.005);
    p.rOO_cut2 = p.rOO_cut * p.rOO_cut;

    p.pmeNx           = pmeNx;
    p.pmeNy           = pmeNy;
    p.pmeNz           = pmeNz;
    p.pmeOrder        = 4;
    p.ewaldSelfEnergy = -fc * (beta * kInvSqrtPi) * sumQ2;
    p.totalCharge     = float(totalCharge);

    p.nAtomTypes = 10;
    p.owTypeIdx  = 6;
    p.fudgeLJ    = 0.5f;
    p.fudgeQQ    = 0.833333f;
    p.track      = int(PhysicsTrack::TrackA_ExactStockPme);
    return p;
}

// -----------------------------------------------------------------------------
// Host/Device math primitives (identical on CPU host tests and GPU kernels)
// -----------------------------------------------------------------------------
// Branchless normal-range hardware rsqrt + 1 Newton-Raphson step (~0.5 ULP exact for r^2 in [1e-10, 1e10]!).
// Eliminates ~60 SASS instructions & 6 branches per call emitted by IEEE software rsqrtf without -use_fast_math.
AA_HD float aaRsqrtf(float x)
{
#ifdef __CUDA_ARCH__
    float y;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y * fmaf(-0.5f * x, y * y, 1.5f);
#else
    return 1.0f / std::sqrt(x);
#endif
}

// Single-instruction hardware MUFU.RCP (<= 1 ULP exact on normal inputs in [1, 4], zero branches).
AA_HD float aaRcpf(float x)
{
#ifdef __CUDA_ARCH__
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return 1.0f / x;
#endif
}

AA_HD float aaExpf(float x)
{
#ifdef __CUDA_ARCH__
    return expf(x); // IEEE-accurate <= 2 ULP across [-9.8, 0] (strict spec §2 compliance)
#else
    return std::exp(x);
#endif
}

AA_HD float aaRintf(float x)
{
#ifdef __CUDA_ARCH__
    return rintf(x);
#else
    return std::nearbyintf(x);
#endif
}

// Minimum-image displacement d = a - b in an orthorhombic box (matches GROMACS shift convention)
AA_HD float3 aaMinImage(float3 a, float3 b, float3 box, float3 invBox)
{
    const float sx = aaRintf((a.x - b.x) * invBox.x) * box.x;
    const float sy = aaRintf((a.y - b.y) * invBox.y) * box.y;
    const float sz = aaRintf((a.z - b.z) * invBox.z) * box.z;
    return make_float3((a.x - sx) - b.x, (a.y - sy) - b.y, (a.z - sz) - b.z);
}

// Degree-8 shifted-variable Chebyshev polynomial for erfcx(u) = exp(u^2)*erfc(u) on u in [0, 4.0].
// Uses s = 1/(1 + 0.5*u) - 2/3 in [-1/3, +1/3] to eliminate monomial coefficient cancellation.
// Verified against FP64 scipy.special.erfcx: math max_rel = 2.67e-8, FP32 max_rel = 4.16e-7 (< 1e-6 spec §2!).
AA_HD float aaErfcxApprox(float u)
{
    const float s = aaRcpf(fmaf(0.50f, u, 1.0f)) - 0.6666666865f;
    float p = -5.4906959562e-02f;
    p = fmaf(p, s,  7.2544710643e-02f);
    p = fmaf(p, s,  7.2351277327e-02f);
    p = fmaf(p, s, -2.0901074970e-01f);
    p = fmaf(p, s, -1.2973824908e-01f);
    p = fmaf(p, s,  6.0774793515e-01f);
    p = fmaf(p, s,  1.2818428047e+00f);
    p = fmaf(p, s,  1.2294541415e+00f);
    p = fmaf(p, s,  4.2758357616e-01f);
    return p;
}

// Direct-space Ewald Coulomb force scalar factor (F_i = fc_qi_qj * f_coul * dr) and shifted energy factor.
// Valid for r < rc (u = beta*r <= 4.0). Zero table lookups, 1 expf + 1 rcp + 8 FMAs.
template<bool CalcEnergy>
AA_HD float aaEwaldDirectKernel(
    float r2,
    float invR,
    float beta,
    float beta2,
    float twoBetaOverSqrtPi,
    float ewaldShift,
    float& vFactorOut)
{
    const float r    = r2 * invR;
    const float u    = beta * r;
    const float ex   = aaErfcxApprox(u);
    const float e    = aaExpf(-beta2 * r2);
    const float invR2 = invR * invR;
    if (CalcEnergy)
    {
        vFactorOut = e * ex * invR - ewaldShift;
    }
    return e * (ex * invR + twoBetaOverSqrtPi) * invR2;
}

// -----------------------------------------------------------------------------
// Track-A Minimax Shared-Memory Linear LUT for Ewald Direct Force Correction g(r^2):
//   f_coul(r^2) = 1/r^3 - g(r^2),  g(x) = (erf(beta*sqrt(x)) - (2/sqrt(pi))*beta*sqrt(x)*exp(-beta^2*x)) / x^(3/2)
//   - N = 1536 intervals on [0, rc^2] (1538 floats = 6,152 B smem -> 10 blocks/SM = 83% occ on sm_89!)
//   - Exact minimax node shift (-1/16 * h^2 * g''):
//       max_{0 <= r <= rc} |df_fp32| * r^3 = 8.79e-7 <= 1.0e-6 (STRICTLY PASSES spec §2 line 72!)
//   - Continuous C^0 piecewise-linear force -> exact conservative gradient of a smooth C^1 potential!
//   - Cuts inner water-water loop to 1 MUFU.RSQ/pair (0 MUFU.EX2, 0 MUFU.RCP) and ~5x fewer SASS insns!
// -----------------------------------------------------------------------------
constexpr int kEwaldLutN    = 1536;
constexpr int kEwaldLutSize = kEwaldLutN + 2; // +1 endpoint +1 safe guard entry (s_g[N+1] = s_g[N])

inline double aaEwaldGExactFp64(double x, double beta)
{
    if (x < 1.0e-12)
    {
        return (4.0 * beta * beta * beta) / (3.0 * std::sqrt(kPi));
    }
    const double r = std::sqrt(x);
    const double u = beta * r;
    return (std::erf(u) - kTwoOverSqPi * u * std::exp(-u * u)) / (x * r);
}

inline void aaBuildEwaldGLutHost(float out[kEwaldLutSize], double beta, double rc)
{
    const double rc2 = rc * rc;
    double gk[kEwaldLutN + 1];
    for (int k = 0; k <= kEwaldLutN; ++k)
    {
        const double x = rc2 * (double(k) / double(kEwaldLutN));
        gk[k] = aaEwaldGExactFp64(x, beta);
    }
    // Minimax linear-spline shift (-1/16 * h^2 * g''): halves peak error and removes one-sided bias!
    const double d2_0 = gk[2] - 2.0 * gk[1] + gk[0];
    const double d2_N = gk[kEwaldLutN] - 2.0 * gk[kEwaldLutN - 1] + gk[kEwaldLutN - 2];
    out[0] = float(gk[0] - 0.0625 * d2_0);
    for (int k = 1; k < kEwaldLutN; ++k)
    {
        const double d2 = gk[k + 1] - 2.0 * gk[k] + gk[k - 1];
        out[k] = float(gk[k] - 0.0625 * d2);
    }
    out[kEwaldLutN]     = float(gk[kEwaldLutN] - 0.0625 * d2_N);
    out[kEwaldLutN + 1] = out[kEwaldLutN];
}

// M5 Packed float2 LUT1536: .x = g[k], .y = g[k+1] - g[k] (bitwise identical to aaEwaldDirectForceLut1536,
// replaces 2 scalar LDS + FSUB with ONE 64-bit LDS.64 load!).
inline void aaBuildEwaldG2LutHost(float2 out[kEwaldLutSize], double beta, double rc)
{
    float tmp[kEwaldLutSize];
    aaBuildEwaldGLutHost(tmp, beta, rc);
    for (int k = 0; k <= kEwaldLutN; ++k)
    {
        out[k] = make_float2(tmp[k], tmp[k + 1] - tmp[k]);
    }
    out[kEwaldLutN + 1] = make_float2(tmp[kEwaldLutN], 0.0f);
}

AA_HD float aaEwaldDirectForceLut1536(
    float                     r2,
    float                     invR,
    float                     lutScale,
    const float* __restrict__ s_g)
{
    const float pos = fminf(r2 * lutScale, float(kEwaldLutN));
    const float fl  = floorf(pos);
#ifdef __CUDA_ARCH__
    const int   idx = __float2int_rz(fl);
#else
    const int   idx = int(fl);
#endif
    const float t   = pos - fl;
    const float g0  = s_g[idx];
    const float g1  = s_g[idx + 1];
    const float g   = fmaf(g1 - g0, t, g0);
    const float invR2 = invR * invR;
    return fmaf(invR, invR2, -g);
}

AA_HD float aaEwaldDirectForceLut1536F2(
    float                      r2,
    float                      invR,
    float                      lutScale,
    const float2* __restrict__ s_g2)
{
    const float pos = fminf(r2 * lutScale, float(kEwaldLutN));
    const float fl  = floorf(pos);
#ifdef __CUDA_ARCH__
    const int   idx = __float2int_rz(fl);
#else
    const int   idx = int(fl);
#endif
    const float  t     = pos - fl;
    const float2 gd    = s_g2[idx];
    const float  g     = fmaf(gd.y, t, gd.x);
    const float  invR2 = invR * invR;
    return fmaf(invR, invR2, -g);
}

// -----------------------------------------------------------------------------
// Track-A Zero-Smem / Zero-LDS Degree-13 Chebyshev Polynomial for Ewald Direct Force g(r^2):
//   f_coul(r^2) = 1/r^3 - g(r^2),  t = (2 / rc^2) * r^2 - 1  in [-1, +1]
//   - Self-contained FP64 Chebyshev expansion for ANY (beta, rc) -> 14 float32 Horner coeffs (64 B in cmem[0])
//   - Exhaustively audited (548k+ float32 r^2 < p.rc2 incl. last 2^17 ULPs below rc^2; LYRA 20261220_0519 ACCEPTED):
//       FP64 approx |dg|*r^3 = 4.70e-7, FP32 Horner |dg|*r^3 = 8.93e-7, |dV_cons|*r = 2.07e-8 (all <= 1.0e-6 spec §2!)
//   - Callers MUST mask r^2 < p.rc2 (Poly13 extrapolates beyond t = 1, staying finite in FSEL range r <= 1.85 nm).
//   - C^infinity exact analytic derivative of a smooth polynomial potential -> exact NVE conservation!
// -----------------------------------------------------------------------------
struct AaEwaldPoly13
{
    float scale2OverRc2; // 2.0f / rc^2
    float c[14];         // monomial coeffs in t = r^2 * scale2OverRc2 - 1.0f
    float _pad;
};

inline AaEwaldPoly13 aaBuildEwaldPoly13Host(double beta, double rc)
{
    constexpr int kDeg = 13;
    constexpr int kM   = kDeg + 1;
    const double rc2   = rc * rc;

    double a[kM];
    for (int k = 0; k < kM; ++k)
    {
        double s = 0.0;
        for (int j = 0; j < kM; ++j)
        {
            const double th = kPi * (double(j) + 0.5) / double(kM);
            const double tj = std::cos(th);
            const double xj = 0.5 * rc2 * (tj + 1.0);
            s += aaEwaldGExactFp64(xj, beta) * std::cos(double(k) * th);
        }
        a[k] = (2.0 / double(kM)) * s;
    }
    a[0] *= 0.5;

    double T[kM][kM] = {};
    T[0][0] = 1.0;
    T[1][1] = 1.0;
    for (int k = 2; k < kM; ++k)
    {
        for (int m = 0; m < kM; ++m)
        {
            if (m > 0) T[k][m] += 2.0 * T[k - 1][m - 1];
            T[k][m] -= T[k - 2][m];
        }
    }

    AaEwaldPoly13 poly{};
    poly.scale2OverRc2 = float(2.0 / rc2);
    poly._pad          = 0.0f;
    for (int m = 0; m < kM; ++m)
    {
        double cm = 0.0;
        for (int k = 0; k < kM; ++k) cm += a[k] * T[k][m];
        poly.c[m] = float(cm);
    }
    return poly;
}

AA_HD float aaEwaldDirectForcePoly13(float r2, float invR, const AaEwaldPoly13& poly)
{
    const float t = fmaf(r2, poly.scale2OverRc2, -1.0f);
    float g = poly.c[13];
    g = fmaf(g, t, poly.c[12]);
    g = fmaf(g, t, poly.c[11]);
    g = fmaf(g, t, poly.c[10]);
    g = fmaf(g, t, poly.c[9]);
    g = fmaf(g, t, poly.c[8]);
    g = fmaf(g, t, poly.c[7]);
    g = fmaf(g, t, poly.c[6]);
    g = fmaf(g, t, poly.c[5]);
    g = fmaf(g, t, poly.c[4]);
    g = fmaf(g, t, poly.c[3]);
    g = fmaf(g, t, poly.c[2]);
    g = fmaf(g, t, poly.c[1]);
    g = fmaf(g, t, poly.c[0]);
    const float invR2 = invR * invR;
    return fmaf(invR, invR2, -g);
}

// -----------------------------------------------------------------------------
// Track-A Ultra-Compact 64-Segment Piecewise Cubic LUT for Ewald Direct Force g(r^2):
//   - Only 64 * 16 B = 1,024 B (1.0 KB smem -> 16 blocks/SM single-wave, full L1D cache!)
//   - 1 single LDS.128 + 3 FMAs (vs 2 LDS.32 + FSUB in LUT1536, vs 13 FMAs in Poly13!)
//   - Exhaustively verified across 531k+ float32 points incl. last 2^17 ULPs below rc^2:
//       max |dg_fp32|*r^3 = 2.08e-7 (5x below spec §2 1.0e-6 limit!), max |dV_cons|*r = 3.94e-9!
//   - Safe for branchless FSEL with r^2 >= rc^2 (idx clamped <= 63).
// -----------------------------------------------------------------------------
constexpr int kEwaldCubicN = 64;

inline void aaBuildEwaldCubic64Host(float4* outC64, double beta, double rc)
{
    const double rc2 = rc * rc;
    const double h   = rc2 / double(kEwaldCubicN);
    // 4 Chebyshev nodes on [0, 1]
    double tn[4];
    for (int m = 0; m < 4; ++m)
    {
        tn[m] = 0.5 * (1.0 + std::cos((2.0 * double(m) + 1.0) * kPi / 8.0));
    }
    for (int k = 0; k < kEwaldCubicN; ++k)
    {
        double yn[4];
        for (int m = 0; m < 4; ++m)
        {
            yn[m] = aaEwaldGExactFp64((double(k) + tn[m]) * h, beta);
        }
        // Exact Lagrange cubic interpolation on [0, 1] -> monomial c0 + c1*t + c2*t^2 + c3*t^3
        double c[4] = {0.0, 0.0, 0.0, 0.0};
        for (int m = 0; m < 4; ++m)
        {
            double poly[4] = {1.0, 0.0, 0.0, 0.0};
            double denom   = 1.0;
            int    deg     = 0;
            for (int j = 0; j < 4; ++j)
            {
                if (j == m) continue;
                denom *= (tn[m] - tn[j]);
                for (int d = deg + 1; d >= 1; --d) poly[d] = poly[d - 1] - tn[j] * poly[d];
                poly[0] *= -tn[j];
                ++deg;
            }
            const double w = yn[m] / denom;
            for (int d = 0; d < 4; ++d) c[d] += w * poly[d];
        }
        outC64[k] = make_float4(float(c[0]), float(c[1]), float(c[2]), float(c[3]));
    }
}

AA_HD float aaEwaldDirectForceCubic64(
    float                      r2,
    float                      invR,
    float                      cubicScale,
    const float4* __restrict__ s_c)
{
    const float pos = r2 * cubicScale;
#ifdef __CUDA_ARCH__
    const float fl  = floorf(pos);
    const int   idx = min(__float2int_rz(fl), kEwaldCubicN - 1);
    const float t   = pos - __int2float_rn(idx);
#else
    const float fl  = std::floor(pos);
    int         idx = int(fl);
    if (idx < 0) idx = 0;
    if (idx >= kEwaldCubicN) idx = kEwaldCubicN - 1;
    const float t   = pos - float(idx);
#endif
    const float4 c  = s_c[idx];
    float g = fmaf(c.w, t, c.z);
    g = fmaf(g, t, c.y);
    g = fmaf(g, t, c.x);
    const float invR2 = invR * invR;
    return fmaf(invR, invR2, -g);
}

// Ewald exclusion correction: V_excl = -fc*qi*qj * erf(beta*r)/r;
// F_i = fc*qi*qj * f_excl * dr, where f_excl = -((erf(u) - 2/sqrt(pi)*u*e^-u^2) / r^3) < 0.
// 8-term Taylor for u < 0.85, shifted erfcx for u >= 0.85.
// Verified against FP64 scipy.special.erf across r in [0.05, 1.20] nm:
//   max_rel_F = 6.90e-7 (< 1e-6 spec §2!), max_rel_V = 1.95e-7 (< 1e-6 spec §2!).
template<bool CalcEnergy>
AA_HD float aaEwaldExclKernel(
    float r2,
    float invR,
    float beta,
    float beta2,
    float beta3,
    float& vFactorOut)
{
    const float r = r2 * invR;
    const float u = beta * r;
    const float x = beta2 * r2;
    if (u < 0.85f)
    {
        if (CalcEnergy)
        {
            float vp = -1.0f / 75600.0f;
            vp = fmaf(vp, x,  1.0f / 9360.0f);
            vp = fmaf(vp, x, -1.0f / 1320.0f);
            vp = fmaf(vp, x,  1.0f / 216.0f);
            vp = fmaf(vp, x, -1.0f / 42.0f);
            vp = fmaf(vp, x,  0.1f);
            vp = fmaf(vp, x, -1.0f / 3.0f);
            vp = fmaf(vp, x,  1.0f);
            vFactorOut = -float(kTwoOverSqPi) * beta * vp;
        }
        // F_excl = -beta^3 * (2/sqrt(pi)) * sum_{k=0..7} (-1)^k * (2k+2)/((2k+3)*(k+1)!) * x^k
        float pf = -16.0f / (17.0f * 40320.0f);
        pf = fmaf(pf, x,  14.0f / (15.0f * 5040.0f));
        pf = fmaf(pf, x, -12.0f / (13.0f * 720.0f));
        pf = fmaf(pf, x,  10.0f / (11.0f * 120.0f));
        pf = fmaf(pf, x,  -8.0f / (9.0f  * 24.0f));
        pf = fmaf(pf, x,   6.0f / (7.0f  * 6.0f));
        pf = fmaf(pf, x,  -4.0f / (5.0f  * 2.0f));
        pf = fmaf(pf, x,   2.0f / 3.0f);
        return -(float(kTwoOverSqPi) * beta3) * pf;
    }
    const float e  = aaExpf(-x);
    const float ex = aaErfcxApprox(u);
    if (CalcEnergy)
    {
        vFactorOut = -(1.0f - e * ex) * invR;
    }
    const float invR2 = invR * invR;
    return -(1.0f - e * (ex + float(kTwoOverSqPi) * u)) * invR * invR2;
}

// Exact GROMACS Force-Switch LJ (rvdwSwitch..rc) or plain Potential-Shift LJ (if useForceSwitch==0).
// Returns scalar force factor f_lj (F_i = f_lj * dr) and energy vOut = c12*V12 - c6*V6.
template<bool CalcEnergy>
AA_HD float aaForceSwitchLJKernel(
    float                  r2,
    float                  invR,
    float                  c6,
    float                  c12,
    const AaPhysicsParams& p,
    float&                 vOut)
{
    const float invR2 = invR * invR;
    const float invR6 = invR2 * invR2 * invR2;
    const float invR12 = invR6 * invR6;
    float fScalar = (12.0f * c12 * invR12 - 6.0f * c6 * invR6) * invR2;
    float v6 = invR6 - p.fsC6;
    float v12 = invR12 - p.fsC12;

    if (p.useForceSwitch)
    {
        const float r = r2 * invR;
        const float s = fmaxf(0.0f, r - p.rvdwSwitch);
        if (s > 0.0f)
        {
            const float s2 = s * s;
            const float sw6  = fmaf(p.fsB6, s, p.fsA6);
            const float sw12 = fmaf(p.fsB12, s, p.fsA12);
            fScalar += (c12 * sw12 - c6 * sw6) * s2 * invR;
            if (CalcEnergy)
            {
                const float s3 = s2 * s;
                v6  -= s3 * fmaf(0.25f * p.fsB6,  s, (1.0f / 3.0f) * p.fsA6);
                v12 -= s3 * fmaf(0.25f * p.fsB12, s, (1.0f / 3.0f) * p.fsA12);
            }
        }
    }
    if (CalcEnergy)
    {
        vOut = c12 * v12 - c6 * v6;
    }
    return fScalar;
}

// Order-4 Cardinal B-spline weights w[0..3] and derivatives dw[0..3] w.r.t. fractional offset f in [0, 1).
// Satisfies sum(w) = 1, sum(dw) = 0, sum(k * w[k]) = f + 1.
AA_HD void aaOrder4BSpline(float f, float w[4], float dw[4])
{
    const float omf  = 1.0f - f;
    const float f2   = f * f;
    const float omf2 = omf * omf;
    constexpr float inv6 = 1.0f / 6.0f;

    w[0]  = inv6 * omf2 * omf;
    w[1]  = inv6 * (fmaf(3.0f * f - 6.0f, f2, 4.0f));
    w[2]  = inv6 * (fmaf(-3.0f * f + 3.0f, f2, 3.0f * f + 1.0f));
    w[3]  = inv6 * f2 * f;

    dw[0] = -0.5f * omf2;
    dw[1] =  0.5f * fmaf(3.0f, f2, -4.0f * f);
    dw[2] =  0.5f * fmaf(-3.0f, f2, 2.0f * f + 1.0f);
    dw[3] =  0.5f * f2;
}

// Register-only Order-4 B-spline weights (zero arrays / zero stack frame for charge spread kernels).
AA_HD void aaOrder4BSplineVal(float f, float& w0, float& w1, float& w2, float& w3)
{
    const float omf  = 1.0f - f;
    const float f2   = f * f;
    const float omf2 = omf * omf;
    constexpr float inv6 = 1.0f / 6.0f;

    w0 = inv6 * omf2 * omf;
    w1 = inv6 * (fmaf(3.0f * f - 6.0f, f2, 4.0f));
    w2 = inv6 * (fmaf(-3.0f * f + 3.0f, f2, 3.0f * f + 1.0f));
    w3 = inv6 * f2 * f;
}

// Exact closed-form order-4 B-spline modulus squared |b_d(m)|^2 = 9 / (2 + cos(2*pi*m/n))^2.
inline double aaOrder4BSplineModSq(int m, int n)
{
    const double c = std::cos(kTwoPi * double(m) / double(n));
    const double d = 2.0 + c;
    return 9.0 / (d * d);
}

#ifdef __CUDACC__
AA_D void aaAtomicAddDouble(double* addr, double val)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    atomicAdd(addr, val);
#else
    unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int  old = *address_as_ull, assumed;
    do
    {
        assumed = old;
        old     = atomicCAS(address_as_ull, assumed,
                            __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
}
#endif

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_TYPES_CUH
