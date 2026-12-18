// Exact re-split Ewald reciprocal-space sum for sparse-charge boxes (System C+), CUDA + host FP64 reference.
//
// Owner: OPUS (src/opus_*). Pairs with NEON's src/neon_sparse_ewald.cuh (gather -> u32Q, real space,
// exclusions, finalize) under ASTRA's CgEwaldInput / CgStep ABI. No GROMACS headers; no hardcoded N, M, q.
//
// Math (tin-foil, orthorhombic box L = (Lx, Ly, Lz), m = (nx/Lx, ny/Ly, nz/Lz), no 2*pi in m):
//   S(m)   = sum_j q_j exp(2 pi i n . s_j),  s_j = fractional coordinates (u32Q = s * 2^32, wrapped)
//   G(m)   = exp(-pi^2 m^2 / alpha^2) / m^2
//   E      = ke/(pi V) * sum_{half} G |S|^2                       -> scratchEner[3]  (E_recip_raw, before -E_self)
//   F_j    = 4 ke q_j / V * sum_{half} G m Im[S^* e_j]            -> fOut (atomicAdd, compact or slot-scattered)
//   Xi_ab  = sum_{half} E_k [ -1/2 delta_ab + m_a m_b (1/m^2 + pi^2/alpha^2) ]   (GROMACS virial, = 1/2 dE/dstrain)
//            -> forceVir6 (xx, yy, zz, xy, xz, yz) or, with TraceOnly, trace -> forceVir6[0]
//   half-space: nx > 0, or nx = 0 & ny > 0, or nx = ny = 0 & nz > 0; |m| <= mMax in the SETUP box; the integer
//   set is frozen at plan creation and G, m are recomputed from the live device box3 every step.
//   Verified against the independent FP64 oracle src/opus_ewald_ref.py (sign of Xi by finite-difference dE/dstrain).
//
// Algorithm (3 kernels, graph-safe: no allocation, no host sync, box read from device memory):
//   K1 recipStructurePartialKernel<NZ>: phases factor as exp(2 pi i (nx sx + ny sy)) * exp(2 pi i nz sz).
//      Block = (column tile, 64-atom chunk). Phase 1 builds C_j(c) = q_j e_xy and Pz_j(t), t = 0..NZ, in shared
//      memory; phase 2 gives each thread one (column, |nz|) pair and returns S(c, +t) and S(c, -t) from the same
//      4 products per atom, each accumulated with Kahan compensation (v2). Partial S per chunk -> sPart as
//      float-float (hi.re, hi.im, lo.re, lo.im) (deterministic, no atomics).
//   K2 recipReduceKernel: S_k = float-float (TwoSum) sum over chunks (v2); m, m^2, pi^2 m^2/alpha^2 in FP64 from the
//      live box, expf/G and W_k = G_k conj(S_k) in FP32; energy/virial terms in FP64 (v2), FP64 block reduction,
//      one FP64 atomic per term per block.
//   K3 recipForceKernel<NZ>: warp = 32 atoms on the SAME column (warp-uniform nz loop, broadcast W reads);
//      Pz in registers; 4 warps x gridDim.y column splits; cross-warp shared-memory reduction; one atomicAdd per
//      component per block.
//   Phases: n . u (mod 2^32) exactly in integer arithmetic; e^{i pi t} with t = hi * 2^-31 via sincospif plus a
//   first-order correction for the 8 low bits (|d| <= 3.7e-7 rad, error <= 7e-14 rad). Compile WITHOUT
//   -use_fast_math.
//
// Accuracy (oracle, System C prod.gro, M = 1156, alpha = 0.34, rcElec = 0.45 L, K_half = 1300): F rel_rms 2.3e-7,
// rel_max 9.0e-7 vs exact Ewald (truncation of the re-split, FP64).
// v2 (2026-12-17): v1 summed S(k) in plain FP32 (64-term FMA chains in K1, FP32 sum of chunk partials in K2) and
// evaluated G/E/virial in FP32. Low-|k| shells carry most of E_recip and have |S| ~ 8-15 (charge screening,
// sqrt(sum q^2) = 34), so the ~6e-6 absolute S error gave ~1e-6 relative E/F/virial error vs the same-k-set FP64 sum
// (sm_89 bench: E 1.10e-6, F rel_rms 1.37e-6). Stage-resolved FP32 model, v1 -> v2 (worst of 10 realisations
// with 1-ulp sincospif noise): E 9.3e-7 -> 2.8e-7, F rel_rms 1.25e-6 -> 3.2e-7, virial 1.3e-6 -> 4.7e-7.
// Same public API as v1 (createRecipPlan / launchRecip / destroyRecipPlan); include exactly one of the two headers.

#ifndef GMX5X_OPUS_EWALD_RECIP_V2_CUH
#define GMX5X_OPUS_EWALD_RECIP_V2_CUH
#ifdef GMX5X_OPUS_EWALD_RECIP_CUH
#    error "opus_ewald_recip.cuh (v1) is already included; include only opus_ewald_recip_v2.cuh"
#endif
#define GMX5X_OPUS_EWALD_RECIP_CUH // v2 supersedes v1: a later v1 include is a no-op
#define GMX5X_OPUS_EWALD_RECIP_VERSION 2

#include "neon_sparse_ewald.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>

// neon_sparse_ewald.cuh #undefs its GMX5X_EW_* helpers at the end; use our own.
#ifdef __CUDACC__
#    define GMX5X_RECIP_DEVICE_INLINE __device__ __forceinline__
#endif

namespace gmx5x
{
namespace ewald
{

constexpr int    c_recipChunk        = 64;  // atoms per K1 block (= K1 blockDim.x = max (column,|nz|) pairs per tile)
constexpr int    c_recipMaxTileCols  = 32;  // max columns per K1 tile
constexpr int    c_recipReduceThreads = 64; // v2: FP64 per-k work -> spread K2 over more SMs
constexpr int    c_recipForceThreads = 128; // 4 warps: same 32 atoms, 4 column splits
constexpr int    c_recipMaxNz        = 32;  // template instantiations NZ = 8, 16, 32
constexpr double c_recipPi           = 3.14159265358979323846;

// Calibrated dimensionless accuracy constants (src/opus_ewald_ref.py scan on System C, tol = 1e-6 relative force):
// real space erfc(alpha rcElec) = c_recipRealRatio * tol; k space exp(-(pi mMax / alpha)^2) = c_recipKRatio * tol.
// Both include the margins used by the oracle recommendation (alpha*rc = 3.3657, pi*mMax/alpha = 3.5938 at 1e-6).
constexpr double c_recipRealRatio = 1.94;
constexpr double c_recipKRatio    = 2.45;

struct RecipParams
{
    double alpha  = 0.0; // nm^-1
    double rcElec = 0.0; // nm (real-space cutoff that this alpha assumes; enforced by NEON's gather guard)
    double mMax   = 0.0; // nm^-1, k-sphere radius in the setup box (includes box-growth margin)
    double margin = 0.0; // relative box growth tolerated before the k-space accuracy contract lapses
};

namespace detail
{
inline double invErfc(double y)
{
    double lo = 0.0, hi = 10.0;
    for (int it = 0; it < 200; ++it)
    {
        const double mid = 0.5 * (lo + hi);
        if (std::erfc(mid) > y)
        {
            lo = mid;
        }
        else
        {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}
} // namespace detail

// Choose (alpha, rcElec, mMax) for a target relative force tolerance; rcElec = rcFrac * L_min (setup box).
inline RecipParams chooseRecipParams(double lMin, double tol = 1e-6, double rcFrac = 0.45, double margin = 0.03)
{
    RecipParams p;
    p.rcElec        = rcFrac * lMin;
    const double xr = detail::invErfc(c_recipRealRatio * tol);
    const double xk = std::sqrt(-std::log(c_recipKRatio * tol));
    p.alpha         = xr / p.rcElec;
    p.mMax          = xk * p.alpha / c_recipPi * (1.0 + margin) / 1.03; // calibration constants already carry 3%
    p.margin        = margin;
    return p;
}

// Host PODs, layout-identical to CUDA int4 / int2 (uploaded verbatim, read as int4 / int2 on device).
struct alignas(16) RecipI4
{
    int x, y, z, w;
};
struct alignas(8) RecipI2
{
    int x, y;
};
static_assert(sizeof(RecipI4) == 16 && sizeof(RecipI2) == 8, "RecipI4/RecipI2 must match int4/int2");

// Host description of the frozen integer k-set (also used by the FP64 host reference).
struct RecipKSet
{
    // column c: {nx, ny, nzHi, kOff}; entries nz in [-nzHi, nzHi] live at kOff + nzHi + nz.
    // Column (0,0) is stored symmetrically; its entries with nz <= 0 are padding (valid = 0).
    std::vector<RecipI4> cols;
    std::vector<RecipI4> kInfo;     // [numK] {nx, ny, nz, valid}
    std::vector<RecipI2> pairs;     // [numPairs] {column, t = |nz|}, grouped by tile
    std::vector<RecipI2> tileCols;  // [numTiles] {first column, number of columns}
    std::vector<RecipI2> tilePairs; // [numTiles] {first pair, number of pairs}
    int                  nzMax     = 0;
    int                  numK      = 0;
    int                  numKValid = 0;
};

inline RecipI4 makeRecipI4(int x, int y, int z, int w)
{
    return RecipI4{ x, y, z, w };
}
inline RecipI2 makeRecipI2(int x, int y)
{
    return RecipI2{ x, y };
}

inline RecipKSet buildRecipKSet(double mMax, const double box[3])
{
    RecipKSet    ks;
    const int    nxMax = static_cast<int>(std::floor(mMax * box[0]));
    const int    nyMax = static_cast<int>(std::floor(mMax * box[1]));
    const double m2Max = mMax * mMax;
    for (int nx = 0; nx <= nxMax; ++nx)
    {
        for (int ny = (nx == 0 ? 0 : -nyMax); ny <= nyMax; ++ny)
        {
            const double mx = nx / box[0], my = ny / box[1];
            const double rem = m2Max - mx * mx - my * my;
            if (rem < 0.0)
            {
                continue;
            }
            const int nzHi = static_cast<int>(std::floor(std::sqrt(rem) * box[2]));
            const bool origin = (nx == 0 && ny == 0);
            if (origin && nzHi < 1)
            {
                continue;
            }
            // exact sphere test per entry (floor(sqrt) can include a boundary point by rounding)
            int hi = nzHi;
            while (hi > 0)
            {
                const double mz = hi / box[2];
                if (mx * mx + my * my + mz * mz <= m2Max)
                {
                    break;
                }
                --hi;
            }
            if (origin && hi < 1)
            {
                continue;
            }
            ks.cols.push_back(makeRecipI4(nx, ny, hi, ks.numK));
            for (int nz = -hi; nz <= hi; ++nz)
            {
                const int valid = origin ? (nz > 0 ? 1 : 0) : 1;
                ks.kInfo.push_back(makeRecipI4(nx, ny, nz, valid));
                ks.numKValid += valid;
            }
            ks.numK += 2 * hi + 1;
            ks.nzMax = std::max(ks.nzMax, hi);
        }
    }
    // tiles: whole columns, <= c_recipChunk pairs and <= c_recipMaxTileCols columns per tile
    int curPairs = 0, curCols = 0;
    for (int c = 0; c < static_cast<int>(ks.cols.size()); ++c)
    {
        const int np = ks.cols[c].z + 1;
        if (ks.tileCols.empty() || curPairs + np > c_recipChunk || curCols + 1 > c_recipMaxTileCols)
        {
            ks.tileCols.push_back(makeRecipI2(c, 0));
            ks.tilePairs.push_back(makeRecipI2(static_cast<int>(ks.pairs.size()), 0));
            curPairs = 0;
            curCols  = 0;
        }
        for (int t = 0; t < np; ++t)
        {
            ks.pairs.push_back(makeRecipI2(c, t));
        }
        curPairs += np;
        curCols += 1;
        ks.tileCols.back().y  = curCols;
        ks.tilePairs.back().y = curPairs;
    }
    return ks;
}

// Pure host FP64 reference of exactly the same frozen k-set (direct sum): E, F[3M] (added), vir6 (added).
// x3: Cartesian nm (wrapped or not), q: e. Used by src/opus_ewald_recip_bench.cu and unit tests.
inline double recipHostReferenceFP64(const RecipKSet& ks, double alpha, double ke, const double box[3], int numCharged,
                                     const double* x3, const double* q, double* f3, double vir6[6], bool traceOnly = false)
{
    const double V   = box[0] * box[1] * box[2];
    const double pi  = c_recipPi;
    const double pa2 = pi * pi / (alpha * alpha);
    double       E   = 0.0;
    std::vector<double> cs(numCharged), sn(numCharged);
    for (const RecipI4& k : ks.kInfo)
    {
        if (!k.w)
        {
            continue;
        }
        const double mx = k.x / box[0], my = k.y / box[1], mz = k.z / box[2];
        const double m2 = mx * mx + my * my + mz * mz;
        const double G  = std::exp(-pa2 * m2) / m2;
        double       sr = 0.0, si = 0.0;
        for (int j = 0; j < numCharged; ++j)
        {
            const double ph = 2.0 * pi * (mx * x3[3 * j] + my * x3[3 * j + 1] + mz * x3[3 * j + 2]);
            cs[j]           = std::cos(ph);
            sn[j]           = std::sin(ph);
            sr += q[j] * cs[j];
            si += q[j] * sn[j];
        }
        const double ek = ke / (pi * V) * G * (sr * sr + si * si);
        E += ek;
        const double fac = ek * (1.0 / m2 + pa2);
        if (traceOnly)
        {
            vir6[0] += -1.5 * ek + fac * m2;
        }
        else
        {
            vir6[0] += -0.5 * ek + fac * mx * mx;
            vir6[1] += -0.5 * ek + fac * my * my;
            vir6[2] += -0.5 * ek + fac * mz * mz;
            vir6[3] += fac * mx * my;
            vir6[4] += fac * mx * mz;
            vir6[5] += fac * my * mz;
        }
        if (f3 != nullptr)
        {
            const double pf = 4.0 * ke / V * G;
            for (int j = 0; j < numCharged; ++j)
            {
                const double im = sr * sn[j] - si * cs[j]; // Im[S^* e_j]
                f3[3 * j] += pf * q[j] * mx * im;
                f3[3 * j + 1] += pf * q[j] * my * im;
                f3[3 * j + 2] += pf * q[j] * mz * im;
            }
        }
    }
    return E;
}

#ifdef __CUDACC__

// e^{i pi t}, t = int32(ph) * 2^-31: sincospif on the top 24 bits (exact float) + first-order low-bit rotation.
GMX5X_RECIP_DEVICE_INLINE void recipPhaseSinCos(uint32_t ph, float& s, float& c)
{
    const int iph = static_cast<int>(ph);
    const int hi  = iph & ~0xFF;
    const int lo  = iph & 0xFF;
    float     s0, c0;
    sincospif(static_cast<float>(hi) * 4.656612873077392578125e-10f, &s0, &c0); // 2^-31, exact product
    const float d = static_cast<float>(lo) * 1.4629180792671596e-09f;           // pi * 2^-31
    c             = fmaf(-s0, d, c0);
    s             = fmaf(c0, d, s0);
}

struct RecipPlan
{
    int    numCharged = 0;
    int    numCols    = 0;
    int    numK       = 0; // padded (symmetric columns)
    int    numKValid  = 0;
    int    numPairs   = 0;
    int    numTiles   = 0;
    int    numChunks  = 0;
    int    nzMax      = 0;
    int    nzTemplate = 0;
    int    forceSplitBlocks = 4; // gridDim.y of K3 (column splits = 4 * this)
    double alpha      = 0.0;
    double ke         = 0.0;
    double mMax       = 0.0;
    double margin     = 0.0;
    double setupBox[3] = { 0.0, 0.0, 0.0 };
    size_t forceSmemBytes = 0;
    // device
    int4*   dCols      = nullptr;
    int4*   dKInfo     = nullptr;
    int2*   dPairs     = nullptr;
    int2*   dTileCols  = nullptr;
    int2*   dTilePairs = nullptr;
    float4* dSPart     = nullptr; // [numChunks * numK] float-float partials (hi.re, hi.im, lo.re, lo.im)
    float2* dW         = nullptr; // [numK]
    double* dSetupBox  = nullptr; // [3] setup box (box-growth guard, active iff margin > 0)
};

namespace detail
{
template<typename T>
inline void recipUpload(cudaError_t& e, T** dst, const std::vector<T>& v)
{
    if (e == cudaSuccess)
    {
        e = cudaMalloc(reinterpret_cast<void**>(dst), sizeof(T) * v.size());
    }
    if (e == cudaSuccess)
    {
        e = cudaMemcpy(*dst, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice);
    }
}
} // namespace detail

// Allocate and upload the frozen k-set. Call outside graph capture (setup only).
inline cudaError_t createRecipPlan(RecipPlan* plan, int numCharged, double ke, const RecipParams& prm,
                                   const double setupBox[3], int forceSplitBlocks = 4)
{
    RecipPlan& p = *plan;
    p            = RecipPlan{};
    const RecipKSet ks = buildRecipKSet(prm.mMax, setupBox);
    if (ks.numK == 0 || numCharged <= 0)
    {
        return cudaErrorInvalidValue;
    }
    p.numCharged       = numCharged;
    p.numCols          = static_cast<int>(ks.cols.size());
    p.numK             = ks.numK;
    p.numKValid        = ks.numKValid;
    p.numPairs         = static_cast<int>(ks.pairs.size());
    p.numTiles         = static_cast<int>(ks.tileCols.size());
    p.numChunks        = (numCharged + c_recipChunk - 1) / c_recipChunk;
    p.nzMax            = ks.nzMax;
    p.nzTemplate       = ks.nzMax <= 8 ? 8 : (ks.nzMax <= 16 ? 16 : (ks.nzMax <= 32 ? 32 : 0));
    p.forceSplitBlocks = std::max(1, forceSplitBlocks);
    p.alpha            = prm.alpha;
    p.ke               = ke;
    p.mMax             = prm.mMax;
    p.margin           = prm.margin;
    for (int d = 0; d < 3; ++d)
    {
        p.setupBox[d] = setupBox[d];
    }
    if (p.nzTemplate == 0)
    {
        return cudaErrorInvalidValue; // |nz| > 32: tolerance/box aspect outside the supported range
    }
    p.forceSmemBytes = sizeof(float2) * static_cast<size_t>(p.numK) + sizeof(int4) * static_cast<size_t>(p.numCols);
    if (p.forceSmemBytes > 48 * 1024)
    {
        return cudaErrorInvalidValue; // would need opt-in shared memory; tighten mMax or extend
    }
    cudaError_t e = cudaSuccess;
    detail::recipUpload(e, reinterpret_cast<RecipI4**>(&p.dCols), ks.cols);
    detail::recipUpload(e, reinterpret_cast<RecipI4**>(&p.dKInfo), ks.kInfo);
    detail::recipUpload(e, reinterpret_cast<RecipI2**>(&p.dPairs), ks.pairs);
    detail::recipUpload(e, reinterpret_cast<RecipI2**>(&p.dTileCols), ks.tileCols);
    detail::recipUpload(e, reinterpret_cast<RecipI2**>(&p.dTilePairs), ks.tilePairs);
    detail::recipUpload(e, &p.dSetupBox, std::vector<double>(setupBox, setupBox + 3));
    if (e == cudaSuccess)
    {
        e = cudaMalloc(reinterpret_cast<void**>(&p.dSPart), sizeof(float4) * static_cast<size_t>(p.numChunks) * p.numK);
    }
    if (e == cudaSuccess)
    {
        e = cudaMalloc(reinterpret_cast<void**>(&p.dW), sizeof(float2) * static_cast<size_t>(p.numK));
    }
    if (e == cudaSuccess)
    {
        e = cudaMemset(p.dW, 0, sizeof(float2) * static_cast<size_t>(p.numK));
    }
    return e;
}

inline void destroyRecipPlan(RecipPlan* plan) noexcept
{
    RecipPlan& p = *plan;
    cudaFree(p.dCols);
    cudaFree(p.dKInfo);
    cudaFree(p.dPairs);
    cudaFree(p.dTileCols);
    cudaFree(p.dTilePairs);
    cudaFree(p.dSPart);
    cudaFree(p.dW);
    cudaFree(p.dSetupBox);
    p = RecipPlan{};
}

// Error-free transformation a + b = s + e (Knuth TwoSum). __fadd_rn/__fsub_rn are never contracted or reassociated.
GMX5X_RECIP_DEVICE_INLINE float recipTwoSum(float a, float b, float& e)
{
    const float s  = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    e              = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
    return s;
}

// Kahan-compensated (s, c) += a * b; the running value is s - c. The product enters through one FMA (y = a b - c).
GMX5X_RECIP_DEVICE_INLINE void recipKahanFma(float a, float b, float& s, float& c)
{
    const float y = fmaf(a, b, -c);
    const float t = __fadd_rn(s, y);
    c             = __fsub_rn(__fsub_rn(t, s), y);
    s             = t;
}

// Float-float (hi, lo) of x1 + sgn * x2 with x_i = s_i - c_i (sgn = +-1).
GMX5X_RECIP_DEVICE_INLINE float2 recipFFCombine(float s1, float c1, float s2, float c2, float sgn)
{
    float       e;
    const float h = recipTwoSum(s1, sgn * s2, e);
    return make_float2(h, __fsub_rn(e, __fadd_rn(c1, sgn * c2)));
}

// K1: partial structure factors per 64-atom chunk (Kahan-compensated, float-float output).
template<int NZ>
__launch_bounds__(c_recipChunk) __global__ void recipStructurePartialKernel(int numCharged,
                                                                          int numK,
                                                                          const int4* __restrict__ cols,
                                                                          const int2* __restrict__ pairs,
                                                                          const int2* __restrict__ tileCols,
                                                                          const int2* __restrict__ tilePairs,
                                                                          const uint4* __restrict__ u32Q,
                                                                          float4* __restrict__ sPart)
{
    __shared__ float2 sC[c_recipMaxTileCols][c_recipChunk + 1];
    __shared__ float2 sPz[NZ + 1][c_recipChunk + 1];
    const int  tid   = threadIdx.x;
    const int  chunk = blockIdx.y;
    const int2 tc    = __ldg(&tileCols[blockIdx.x]);
    const int2 tp    = __ldg(&tilePairs[blockIdx.x]);
    const int  j     = chunk * c_recipChunk + tid;
    uint4      a     = make_uint4(0U, 0U, 0U, 0U);
    float      q     = 0.0f;
    if (j < numCharged)
    {
        a = __ldg(&u32Q[j]);
        q = __uint_as_float(a.w);
    }
#    pragma unroll
    for (int t = 0; t <= NZ; ++t)
    {
        float s, c;
        recipPhaseSinCos(static_cast<uint32_t>(t) * a.z, s, c);
        sPz[t][tid] = make_float2(c, s);
    }
    for (int cc = 0; cc < tc.y; ++cc)
    {
        const int4 col = __ldg(&cols[tc.x + cc]);
        float      s, c;
        recipPhaseSinCos(static_cast<uint32_t>(col.x) * a.x + static_cast<uint32_t>(col.y) * a.y, s, c);
        sC[cc][tid] = make_float2(q * c, q * s);
    }
    __syncthreads();
    if (tid < tp.y)
    {
        const int2 pr = __ldg(&pairs[tp.x + tid]);
        const int  cl = pr.x - tc.x;
        const int  t  = pr.y;
        float      x1 = 0.0f, x2 = 0.0f, x3 = 0.0f, x4 = 0.0f; // running sums
        float      c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f; // Kahan compensations (value = x - c)
#    pragma unroll 8
        for (int jj = 0; jj < c_recipChunk; ++jj)
        {
            const float2 cv = sC[cl][jj];
            const float2 pz = sPz[t][jj];
            recipKahanFma(cv.x, pz.x, x1, c1);
            recipKahanFma(cv.y, pz.y, x2, c2);
            recipKahanFma(cv.x, pz.y, x3, c3);
            recipKahanFma(cv.y, pz.x, x4, c4);
        }
        const int4   col = __ldg(&cols[pr.x]);
        float4*      out = sPart + static_cast<size_t>(chunk) * numK + col.w + col.z; // nz = 0 of this column
        const float2 pr_ = recipFFCombine(x1, c1, x2, c2, -1.0f);                     // Re S(c, +t) = x1 - x2
        const float2 pi_ = recipFFCombine(x3, c3, x4, c4, 1.0f);                      // Im S(c, +t) = x3 + x4
        out[t]           = make_float4(pr_.x, pi_.x, pr_.y, pi_.y);
        if (t > 0)
        {
            const float2 mr_ = recipFFCombine(x1, c1, x2, c2, 1.0f);  // Re S(c, -t) = x1 + x2
            const float2 mi_ = recipFFCombine(x4, c4, x3, c3, -1.0f); // Im S(c, -t) = x4 - x3
            out[-t]          = make_float4(mr_.x, mi_.x, mr_.y, mi_.y);
        }
    }
}

GMX5X_RECIP_DEVICE_INLINE double recipWarpSumD(double v)
{
    for (int off = 16; off > 0; off >>= 1)
    {
        v += __shfl_down_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

// Per-k energy / virial terms (FP64, v2): r = {E_k, Xi_xx, Xi_yy, Xi_zz, Xi_xy, Xi_xz, Xi_yz} or {E_k, trace}.
// g is the FP32 G_k used for the forces; sr, si the float-float S_k; 1/m^2 = FP32 reciprocal + one FP64 Newton step.
template<bool CalcEner, bool CalcVir, bool TraceOnly>
GMX5X_RECIP_DEVICE_INLINE void recipEnergyVirialTerms(double prefE, double pa2, float g, double sr, double si, double mx,
                                                      double my, double mz, double m2, float m2f, double (&r)[7])
{
    if constexpr (CalcEner || CalcVir)
    {
        const double ek = prefE * static_cast<double>(g) * fma(sr, sr, si * si);
        r[0]            = ek;
        if constexpr (CalcVir)
        {
            const double r0  = static_cast<double>(1.0f / m2f);
            const double rm2 = fma(r0, fma(-m2, r0, 1.0), r0);
            const double fac = ek * (rm2 + pa2);
            if constexpr (TraceOnly)
            {
                r[1] = fma(fac, m2, -1.5 * ek);
                (void)mx, (void)my, (void)mz;
            }
            else
            {
                r[1] = fma(fac * mx, mx, -0.5 * ek);
                r[2] = fma(fac * my, my, -0.5 * ek);
                r[3] = fma(fac * mz, mz, -0.5 * ek);
                r[4] = fac * mx * my;
                r[5] = fac * mx * mz;
                r[6] = fac * my * mz;
            }
        }
        else
        {
            (void)pa2, (void)mx, (void)my, (void)mz, (void)m2, (void)m2f;
        }
    }
    else
    {
        (void)prefE, (void)pa2, (void)g, (void)sr, (void)si, (void)mx, (void)my, (void)mz, (void)m2, (void)m2f, (void)r;
    }
}

// FP64 block reduction of r and one FP64 atomic per term per block (scratchEner[3], forceVir6[0..5] or [0]).
template<bool CalcEner, bool CalcVir, bool TraceOnly>
GMX5X_RECIP_DEVICE_INLINE void recipBlockReduceEV(const double (&r)[7], double* scratchEner, double* forceVir6)
{
    if constexpr (CalcEner || CalcVir)
    {
        __shared__ double sRed[c_recipReduceThreads / 32][7];
        constexpr int     nTerms = CalcVir ? (TraceOnly ? 2 : 7) : 1;
        const int         lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#    pragma unroll
        for (int i = 0; i < nTerms; ++i)
        {
            const double v = recipWarpSumD(r[i]);
            if (lane == 0)
            {
                sRed[warp][i] = v;
            }
        }
        __syncthreads();
        if (threadIdx.x < nTerms)
        {
            double acc = 0.0;
            for (int wv = 0; wv < c_recipReduceThreads / 32; ++wv)
            {
                acc += sRed[wv][threadIdx.x];
            }
            if (threadIdx.x == 0)
            {
                if (CalcEner && scratchEner != nullptr)
                {
                    atomicAdd(&scratchEner[3], acc);
                }
            }
            else if (forceVir6 != nullptr)
            {
                atomicAdd(&forceVir6[threadIdx.x - 1], acc);
            }
        }
    }
    else
    {
        (void)r, (void)scratchEner, (void)forceVir6;
    }
}

// K2: S_k, W_k = G_k conj(S_k), optional energy / virial.
template<bool CalcEner, bool CalcVir, bool TraceOnly>
__launch_bounds__(c_recipReduceThreads) __global__ void recipReduceKernel(int numK,
                                                                        int numChunks,
                                                                        const int4* __restrict__ kInfo,
                                                                        const float4* __restrict__ sPart,
                                                                        float2* __restrict__ wK,
                                                                        const double* __restrict__ box3,
                                                                        double ke,
                                                                        double alpha,
                                                                        double maxBoxGrowth,
                                                                        const double* __restrict__ setupBox3,
                                                                        double* __restrict__ scratchEner,
                                                                        double* __restrict__ forceVir6,
                                                                        int* __restrict__ failure)
{
    __shared__ double sBoxD[5]; // invLx, invLy, invLz, ke/(pi V), pi^2/alpha^2 (FP64, v2)
    if (threadIdx.x == 0)
    {
        const double lx = box3[0], ly = box3[1], lz = box3[2];
        sBoxD[0]        = 1.0 / lx;
        sBoxD[1]        = 1.0 / ly;
        sBoxD[2]        = 1.0 / lz;
        sBoxD[3]        = ke / (c_recipPi * lx * ly * lz);
        sBoxD[4]        = c_recipPi * c_recipPi / (alpha * alpha);
        if (blockIdx.x == 0 && failure != nullptr)
        {
            if (!(isfinite(lx) && isfinite(ly) && isfinite(lz) && lx > 0.0 && ly > 0.0 && lz > 0.0))
            {
                atomicOr(failure, c_failBitNonFinite);
            }
            else if (maxBoxGrowth > 0.0 && setupBox3 != nullptr
                     && (lx > setupBox3[0] * (1.0 + maxBoxGrowth) || ly > setupBox3[1] * (1.0 + maxBoxGrowth)
                         || lz > setupBox3[2] * (1.0 + maxBoxGrowth)))
            {
                atomicOr(failure, c_failBitBoxTooSmall); // k-set no longer covers mMax: accuracy contract lapsed
            }
        }
    }
    __syncthreads();
    const int k    = blockIdx.x * blockDim.x + threadIdx.x;
    double    r[7] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    if (k < numK)
    {
        float hr = 0.0f, lr = 0.0f, hi = 0.0f, li = 0.0f; // float-float S_k (fixed chunk order: deterministic)
        for (int ch = 0; ch < numChunks; ++ch)
        {
            const float4 pv = sPart[static_cast<size_t>(ch) * numK + k];
            float        e;
            hr = recipTwoSum(hr, pv.x, e);
            lr = __fadd_rn(lr, __fadd_rn(e, pv.z));
            hi = recipTwoSum(hi, pv.y, e);
            li = __fadd_rn(li, __fadd_rn(e, pv.w));
        }
        const int4 ki = __ldg(&kInfo[k]);
        float2     w  = make_float2(0.0f, 0.0f);
        if (ki.w)
        {
            const double mx  = static_cast<double>(ki.x) * sBoxD[0];
            const double my  = static_cast<double>(ki.y) * sBoxD[1];
            const double mz  = static_cast<double>(ki.z) * sBoxD[2];
            const double m2  = fma(mx, mx, fma(my, my, mz * mz));
            const float  m2f = static_cast<float>(m2);
            const float  g   = expf(static_cast<float>(-sBoxD[4] * m2)) / m2f;
            const float  sr  = __fadd_rn(hr, lr);
            const float  si  = __fadd_rn(hi, li);
            w                = make_float2(g * sr, -g * si);
            recipEnergyVirialTerms<CalcEner, CalcVir, TraceOnly>(sBoxD[3], sBoxD[4], g,
                                                                 static_cast<double>(hr) + static_cast<double>(lr),
                                                                 static_cast<double>(hi) + static_cast<double>(li),
                                                                 mx, my, mz, m2, m2f, r);
            if (!(isfinite(w.x) && isfinite(w.y)) && failure != nullptr)
            {
                atomicOr(failure, c_failBitNonFinite);
            }
        }
        wK[k] = w;
    }
    recipBlockReduceEV<CalcEner, CalcVir, TraceOnly>(r, scratchEner, forceVir6);
}

// K3: forces. Block = 32 atoms x 4 warps; warp w handles columns c = split, split + numSplits, ... where
// split = 4 * blockIdx.y + w. Dynamic shared memory: numK float2 (W) + numCols int4 (columns).
template<int NZ, bool WriteCompactF>
__launch_bounds__(c_recipForceThreads) __global__ void recipForceKernel(int numCharged,
                                                                      int numCols,
                                                                      int numK,
                                                                      const int4* __restrict__ cols,
                                                                      const float2* __restrict__ wK,
                                                                      const uint4* __restrict__ u32Q,
                                                                      const double* __restrict__ box3,
                                                                      double ke,
                                                                      const int* __restrict__ slotOfCharged,
                                                                      float4* __restrict__ fOut,
                                                                      int* __restrict__ failure)
{
    extern __shared__ float4 recipDynSmem[];
    float2*                  sW   = reinterpret_cast<float2*>(recipDynSmem);
    int4*                    sCol = reinterpret_cast<int4*>(sW + numK + (numK & 1)); // keep 16-byte alignment
    __shared__ float         sFac[4];
    __shared__ float         sF[3][c_recipForceThreads / 32][32];
    for (int i = threadIdx.x; i < numK; i += blockDim.x)
    {
        sW[i] = wK[i];
    }
    for (int i = threadIdx.x; i < numCols; i += blockDim.x)
    {
        sCol[i] = __ldg(&cols[i]);
    }
    if (threadIdx.x == 0)
    {
        const double lx = box3[0], ly = box3[1], lz = box3[2];
        const double pf = 4.0 * ke / (lx * ly * lz);
        sFac[0]         = static_cast<float>(pf / lx);
        sFac[1]         = static_cast<float>(pf / ly);
        sFac[2]         = static_cast<float>(pf / lz);
    }
    __syncthreads();
    const int lane      = threadIdx.x & 31;
    const int warp      = threadIdx.x >> 5;
    const int j         = blockIdx.x * 32 + lane;
    const int split     = blockIdx.y * (c_recipForceThreads / 32) + warp;
    const int numSplits = gridDim.y * (c_recipForceThreads / 32);
    uint4     a         = make_uint4(0U, 0U, 0U, 0U);
    float     q         = 0.0f;
    if (j < numCharged)
    {
        a = __ldg(&u32Q[j]);
        q = __uint_as_float(a.w);
    }
    float pzr[NZ + 1], pzi[NZ + 1];
#    pragma unroll
    for (int t = 0; t <= NZ; ++t)
    {
        recipPhaseSinCos(static_cast<uint32_t>(t) * a.z, pzi[t], pzr[t]);
    }
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for (int c = split; c < numCols; c += numSplits)
    {
        const int4    col = sCol[c];
        const float2* wc  = sW + col.w + col.z; // nz = 0
        const float2  w0  = wc[0];
        float         ar = w0.x, ai = w0.y, br = 0.0f, bi = 0.0f; // t = 0: Pz = 1
#    pragma unroll
        for (int t = 1; t <= NZ; ++t)
        {
            if (t <= col.z) // warp-uniform
            {
                const float2 wp  = wc[t];
                const float2 wm  = wc[-t];
                const float  tpr = wp.x * pzr[t] - wp.y * pzi[t];
                const float  tpi = wp.x * pzi[t] + wp.y * pzr[t];
                const float  tmr = wm.x * pzr[t] + wm.y * pzi[t];
                const float  tmi = wm.y * pzr[t] - wm.x * pzi[t];
                ar += tpr + tmr;
                ai += tpi + tmi;
                br = fmaf(static_cast<float>(t), tpr - tmr, br);
                bi = fmaf(static_cast<float>(t), tpi - tmi, bi);
            }
        }
        float s, cxy;
        recipPhaseSinCos(static_cast<uint32_t>(col.x) * a.x + static_cast<uint32_t>(col.y) * a.y, s, cxy);
        const float imA = fmaf(cxy, ai, s * ar); // Im[e_xy * A]
        const float imB = fmaf(cxy, bi, s * br); // Im[e_xy * B]
        fx              = fmaf(static_cast<float>(col.x), imA, fx);
        fy              = fmaf(static_cast<float>(col.y), imA, fy);
        fz += imB;
    }
    sF[0][warp][lane] = fx;
    sF[1][warp][lane] = fy;
    sF[2][warp][lane] = fz;
    __syncthreads();
    if (warp == 0 && j < numCharged)
    {
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
#    pragma unroll
        for (int wv = 0; wv < c_recipForceThreads / 32; ++wv)
        {
            sx += sF[0][wv][lane];
            sy += sF[1][wv][lane];
            sz += sF[2][wv][lane];
        }
        sx *= q * sFac[0];
        sy *= q * sFac[1];
        sz *= q * sFac[2];
        if (!(isfinite(sx) && isfinite(sy) && isfinite(sz)) && failure != nullptr)
        {
            atomicOr(failure, c_failBitNonFinite);
        }
        const int dst = WriteCompactF ? j : __ldg(&slotOfCharged[j]);
        atomicAdd(&fOut[dst].x, sx);
        atomicAdd(&fOut[dst].y, sy);
        atomicAdd(&fOut[dst].z, sz);
    }
}

template<int NZ, bool CalcEner, bool CalcVir, bool TraceOnly, bool WriteCompactF>
inline void launchRecipNZ(const RecipPlan& p, const uint4* u32Q, const double* box3, const int* slotOfCharged,
                          float4* fOut, double* scratchEner, double* forceVir6, int* failure, cudaStream_t stream)
{
    recipStructurePartialKernel<NZ><<<dim3(p.numTiles, p.numChunks), c_recipChunk, 0, stream>>>(
            p.numCharged, p.numK, p.dCols, p.dPairs, p.dTileCols, p.dTilePairs, u32Q, p.dSPart);
    recipReduceKernel<CalcEner, CalcVir, TraceOnly>
            <<<(p.numK + c_recipReduceThreads - 1) / c_recipReduceThreads, c_recipReduceThreads, 0, stream>>>(
                    p.numK, p.numChunks, p.dKInfo, p.dSPart, p.dW, box3, p.ke, p.alpha, p.margin, p.dSetupBox,
                    scratchEner, forceVir6, failure);
    recipForceKernel<NZ, WriteCompactF>
            <<<dim3((p.numCharged + 31) / 32, p.forceSplitBlocks), c_recipForceThreads, p.forceSmemBytes + 16, stream>>>(
                    p.numCharged, p.numCols, p.numK, p.dCols, p.dW, u32Q, box3, p.ke, slotOfCharged, fOut, failure);
}

// Public launch (graph-capturable). u32Q: [M] wrapped fractional u32 xyz + float_as_uint(q) (NEON gather).
// box3: device double[3] live box. Box-growth guard (plan.margin > 0): failure bit 0x10000 when any
// L > (1 + margin) L_setup (the frozen k-set no longer reaches mMax). fOut: compact [M] (WriteCompactF) or
// slot-indexed via slotOfCharged. scratchEner[3] += E_recip_raw(alpha). forceVir6 += Xi_recip
// (xx, yy, zz, xy, xz, yz), or its trace into [0] (TraceOnly). Three kernels on `stream`, no host sync.
template<bool CalcEner, bool CalcVir, bool TraceOnly, bool WriteCompactF>
inline void launchRecip(const RecipPlan& p, const uint4* u32Q, const double* box3, const int* slotOfCharged,
                        float4* fOut, double* scratchEner, double* forceVir6, int* failure, cudaStream_t stream)
{
    switch (p.nzTemplate)
    {
        case 8:
            launchRecipNZ<8, CalcEner, CalcVir, TraceOnly, WriteCompactF>(p, u32Q, box3, slotOfCharged, fOut,
                                                                         scratchEner, forceVir6, failure, stream);
            break;
        case 16:
            launchRecipNZ<16, CalcEner, CalcVir, TraceOnly, WriteCompactF>(p, u32Q, box3, slotOfCharged, fOut,
                                                                          scratchEner, forceVir6, failure, stream);
            break;
        default:
            launchRecipNZ<32, CalcEner, CalcVir, TraceOnly, WriteCompactF>(p, u32Q, box3, slotOfCharged, fOut,
                                                                          scratchEner, forceVir6, failure, stream);
            break;
    }
}

#endif // __CUDACC__

} // namespace ewald
} // namespace gmx5x

#ifdef GMX5X_RECIP_DEVICE_INLINE
#    undef GMX5X_RECIP_DEVICE_INLINE
#endif

#endif // GMX5X_OPUS_EWALD_RECIP_CUH
