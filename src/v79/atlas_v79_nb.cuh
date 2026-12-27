// CG-V79 (ATLAS): pair forces on the brick lists of atlas_v79_lists.cuh, in rectangular and tilted boxes:
//   LJ       any number of types, plain cutoff, potential shift or force switch, any cutoff that the lists can hold
//   charges  reaction field, or the part of Ewald's sum in real space; any number of charges, no limit but that of the lists
// One brick is one block, which fills an SM. The block copies the brick and its halo into shared memory and evaluates full directed rows there, so there are no
// atomics. The rows are those of V78 (v75_shd_nb.cuh by ORION), whose kernel stays as it is; new are the types, the modifiers, the tilt and the charges.
//
// Every launch of LJ overwrites the forces of all beads, every launch of charges adds to the forces of its charges: charges come later on the same stream.
// Types have to be numbered by the number of their beads, the most frequent one first. Up to 32 types have their table in shared memory. With more, that holds for
// the first 32, and rows with a partner of another type read from device memory.
#ifndef GMX5X_ATLAS_V79_NB_CUH
#define GMX5X_ATLAS_V79_NB_CUH

#include "atlas_v79_lists.cuh"

#include <type_traits>

namespace gmx5x
{
namespace v79
{
namespace nb
{
using lists::BrickDesc;
using lists::Tilt;

constexpr int kThreads  = 1024; // a thread for each lane of the lists of a brick, but see threadsOf()
constexpr int kWarps    = kThreads / 32;
constexpr int kLanes    = 4;   // per two beads (A, B); lanes 2 and 3 hold them as (B, A)
constexpr int kFast     = 32;  // types in the table in shared memory
constexpr int kDegree   = 9;   // of the smooth part of Ewald's force, see fitSmooth
constexpr float kPadAt  = 1000.0f; // nm, where empty slots are

enum Mode : int
{
    Force  = 0,
    Planar = 1, // the trace of the virial and its zz: all that an isotropic or a semi-isotropic barostat reads
    Virial = 2, // xx, yy, zz, xy, xz, yz
    Energy = 3  // the virial as well
};
constexpr int  kModes = 4;
V79_BOTH constexpr bool tensor(int mode) { return mode == Virial || mode == Energy; }
enum Kind : int
{
    Lj         = 0,
    LjWide     = 1, // more than 32 types
    LjSwitch   = 2, // force switch
    LjWideSwitch = 3,
    Field      = 4, // charges, reaction field
    Ewald      = 5
};
constexpr int  kKinds = 6;
V79_BOTH constexpr bool charged(int kind) { return kind >= Field; }
V79_BOTH constexpr bool wide(int kind) { return kind == LjWide || kind == LjWideSwitch; }
V79_BOTH constexpr bool switched(int kind) { return kind == LjSwitch || kind == LjWideSwitch; }
// 1024 threads have 64 registers each. Kernels that need more run with half as many threads, and each warp takes the groups of two.
V79_BOTH constexpr int threadsOf(int mode, int kind)
{
    return kind == LjWideSwitch || (kind == LjWide && mode != Force) || (kind == LjSwitch && tensor(mode)) || (kind == Ewald && mode == Energy) ? kThreads / 2 : kThreads;
}

// Of the LJ potential: C6 (r^-6 + disp) and C12 (r^-12 + rep) up to rSwitch, from there on with the polynomials of the force switch in s = r - rSwitch.
struct LjShape
{
    float rc2 = 0, disp = 0, rep = 0, rSwitch = 0, a6 = 0, b6 = 0, a12 = 0, b12 = 0;
};
enum class Modifier { None, PotentialShift, ForceSwitch };
inline LjShape ljShape(double rc, double rSwitch, Modifier m) // as force_switch_constants of GROMACS
{
    LjShape s;
    s.rc2 = static_cast<float>(rc * rc), s.rSwitch = static_cast<float>(rc);
    if (m == Modifier::None) return s;
    s.disp = static_cast<float>(-std::pow(rc, -6)), s.rep = static_cast<float>(-std::pow(rc, -12));
    if (m == Modifier::PotentialShift) return s;
    const double d = rc - rSwitch;
    if (!(d > 0)) throw std::runtime_error("force switch: rvdw-switch has to be less than rvdw");
    const auto part = [&](double p, float& a, float& b, float& shift) {
        const double c2 = ((p + 1) * rSwitch - (p + 4) * rc) / (std::pow(rc, p + 2) * d * d), c3 = -((p + 1) * rSwitch - (p + 3) * rc) / (std::pow(rc, p + 2) * d * d * d);
        a = static_cast<float>(c2), b = static_cast<float>(c3), shift = static_cast<float>(-std::pow(rc, -p) + p * c2 / 3 * d * d * d + p * c3 / 4 * d * d * d * d);
    };
    s.rSwitch = static_cast<float>(rSwitch);
    part(6, s.a6, s.b6, s.disp), part(12, s.a12, s.b12, s.rep);
    return s;
}

// Of the Coulomb potential, for two unit charges in units of ke / epsilon_r: 1/r - smooth(r) up to the cutoff, where F / r = 1/r^3 - g(r^2).
//   reaction field   E = 1/r + krf r^2 - crf,  g = 2 krf
//   Ewald            E = erfc(alpha r) / r,  g = (erf(alpha r) - 2 alpha r / sqrt(pi) exp(-alpha^2 r^2)) / r^3 as a polynomial in t = a / (r^2 + top) + b
// The plan of the mesh has its own cutoff and alpha. The energies still have to look like those of stock: "Coulomb (SR)" is erfc(beta r) / r - shift within the
// cutoff of the run input, with its beta, and "Coul. recip." gets the difference to what is really calculated.
struct CoulombShape
{
    float rc2 = 0, krf = 0, crf = 0;
    float alpha = 0;
    float beta = 0, shift = 0, stock2 = 0; // of the run input, stock2: its squared cutoff
    float top = 0, a = 0, b = 0, c[kDegree + 1] = {};
};
inline CoulombShape fieldShape(double rc, double krf, double crf)
{
    CoulombShape s;
    s.rc2 = static_cast<float>(rc * rc), s.krf = static_cast<float>(krf), s.crf = static_cast<float>(crf);
    return s;
}
inline double ewaldSmooth(double s, double alpha) // g at r^2 = s
{
    const double x2 = alpha * alpha * s, rootPi = 1.77245385090551602730;
    if (x2 < 1e-3) return alpha * alpha * alpha * 4 / (3 * rootPi) * (1 + x2 * (-3.0 / 5 + x2 * (3.0 / 14 - x2 / 18)));
    const double r = std::sqrt(s), x = alpha * r;
    return (std::erf(x) - 2 * x / rootPi * std::exp(-x2)) / (s * r);
}
// Interpolation at the Chebyshev nodes. `error` returns the largest error of the force in FP32, in units of the largest force: about 1e-6 up to alpha rc = 4.8.
inline CoulombShape ewaldShape(double rc, double alpha, double stockRc, double beta, double shift, double* error = nullptr)
{
    constexpr int n  = kDegree + 1;
    const double  pi = 3.14159265358979323846, top = rc * rc;
    CoulombShape  s;
    s.rc2 = static_cast<float>(top), s.alpha = static_cast<float>(alpha), s.stock2 = static_cast<float>(stockRc * stockRc), s.beta = static_cast<float>(beta), s.shift = static_cast<float>(shift);
    // 1 / (r^2 + top) runs from 1 / (2 top) to 1 / top
    const auto at = [&](double t) { return ewaldSmooth(std::max(0.0, 4 * top / (t + 3) - top), alpha); };
    double     mono[n] = {}, t0[n] = { 1 }, t1[n] = { 0, 1 };
    for (int k = 0; k < n; ++k)
    {
        double cheb = 0;
        for (int j = 0; j < n; ++j) cheb += (k ? 2.0 : 1.0) / n * at(std::cos(pi * (j + 0.5) / n)) * std::cos(pi * k * (j + 0.5) / n);
        for (int j = 0; j < n; ++j) mono[j] += cheb * t0[j];
        double t2[n] = {};
        for (int j = 0; j < n; ++j) t2[j] = (j ? 2 * t1[j - 1] : 0) - t0[j];
        std::copy(t1, t1 + n, t0), std::copy(t2, t2 + n, t1);
    }
    s.top = static_cast<float>(top), s.a = static_cast<float>(4 * top), s.b = -3;
    for (int j = 0; j < n; ++j) s.c[j] = static_cast<float>(mono[j]);
    double largest = 0, worst = 0;
    for (int k = 1; error && k <= 4000; ++k)
    {
        const float r2 = static_cast<float>(top * k / 4000), t = std::fma(1.0f / (r2 + s.top), s.a, s.b);
        float       h  = s.c[kDegree];
        for (int j = kDegree - 1; j >= 0; --j) h = std::fma(h, t, s.c[j]);
        const double exact = ewaldSmooth(r2, alpha), r = std::sqrt(double(r2));
        worst = std::max(worst, std::abs(h - exact) * r), largest = std::max(largest, exact * r);
    }
    if (error) *error = worst / largest;
    return s;
}

struct Args
{
    const uint4*         p;       // [beads] fractions along the box vectors, and the words of the beads
    const BrickDesc* bricks;
    const uint4*         centers;
    const int*           haloIdx; // beads
    const int4*          meta;
    const uint32_t*      words;
    const int*           own;     // charges: the bead of each slot of the lists. LJ: the slots are the beads
    const float2*        lj;      // [i * nTypes + j] = {6 C6, 12 C12}
    const float*         charge;  // [beads] times sqrt(ke / epsilon_r)
    const double*        box;     // ax, by, cz
    float4*              f;
    double *             vir6, *energy; // Accumulators: virialForces, energy
    uint32_t*            flags;
    Tilt                 tilt;
    bool                 tilted;  // whether any of its numbers isn't 0
    LjShape              s;
    float                c12ww, k6ww, aww, bww; // water with water, in units of its 12 C12: k6ww = 6 C6 / 12 C12, aww + bww s = polynomial of the force switch
    CoulombShape         e;
    int                  nTypes, haloStride, slotStride, rawStride; // rawStride: 0 for charges
    int                  nBricks;
};
// Shared memory of a block: relative records, raw records, the scale of the box, the LJ table, eight sums per warp.
V79_BOTH constexpr int tableOf(int nTypes) { return nTypes < kFast ? nTypes : kFast; }
constexpr std::size_t sharedBytes(int slotStride, int rawStride, int nTypes) // nTypes 0 for charges
{
    return (static_cast<std::size_t>(slotStride) + static_cast<std::size_t>(rawStride) + 1) * 16 + static_cast<std::size_t>(tableOf(nTypes) * tableOf(nTypes)) * 8 + static_cast<std::size_t>(kWarps) * 32;
}

#ifdef CUDA_ON_CPU
alignas(256) inline float4 forceMem[16384];
#else
extern __shared__ float4 forceMem[];
#endif

struct Vec
{
    float x, y, z;
};
struct Own
{
    float x, y, z;
    int   w; // LJ: type * nTypes, or the type alone if there are more than 32; charges: bits of the charge
};
template<int M>
struct Sums // of one group and lane; in units of 12 C12 (water, water) for groups of pure water
{
    float v[M == Planar ? 2 : 6] = {};
    float e = 0.0f, own = 0.0f; // own: Ewald's sum with the numbers of the run input
};
template<>
struct Sums<Force>
{
};

__device__ __forceinline__ float rcpFtz(float x)
{
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float rsqrtFtz(float x)
{
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
// Opaque to NVVM, so that ptxas can use the scaled shared-memory address form: one instruction per entry.
__device__ __forceinline__ uint32_t lo16(uint32_t w)
{
    uint32_t r;
    asm("and.b32 %0, %1, 65535;" : "=r"(r) : "r"(w));
    return r;
}
__device__ __forceinline__ uint32_t hi16(uint32_t w)
{
    uint32_t r;
    asm("shr.u32 %0, %1, 16;" : "=r"(r) : "r"(w));
    return r;
}
__device__ __forceinline__ float smallToFloat(int v) { return __fsub_rn(__int_as_float(0x4B400000 + v), 12582912.0f); }
// Difference of two fractions times a length; the two 16-bit halves convert exactly.
__device__ __forceinline__ float relCoord(int d, float len)
{
    return __fmaf_rn(smallToFloat(d >> 16), len * 0x1p-16f, __fmul_rn(smallToFloat(d & 0xFFFF), len * 0x1p-32f));
}
// List entries are byte offsets: local slot * 16.
__device__ __forceinline__ float4 relAt(uint32_t e) { return *reinterpret_cast<const float4*>(reinterpret_cast<const char*>(forceMem) + e); }
__device__ __forceinline__ uint4  rawAt(const Args& k, uint32_t e) { return *reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(forceMem + k.slotStride) + e); }

__device__ __forceinline__ float smoothForce(const CoulombShape& e, float r2) // g of Ewald
{
    const float t = __fmaf_rn(rcpFtz(__fadd_rn(r2, e.top)), e.a, e.b);
    float       h = e.c[kDegree];
#pragma unroll
    for (int j = kDegree - 1; j >= 0; --j) h = __fmaf_rn(h, t, e.c[j]);
    return h;
}

// One directed pair at separation d (nm). `a`: Own::w; `b`: fourth word of the partner's record. live = false: the own bead does not exist (only the exact rows can
// meet such a bead in range). Rare: one of the types may be 32 or more.
template<int M, int K, bool Pure, bool Rare>
__device__ __forceinline__ void pair(const Args& k, float dx, float dy, float dz, int a, uint32_t b, const float2* slj, bool live, Vec& f, Sums<M>& q)
{
    // A virtual site without Lennard-Jones parameters may sit exactly on a bead. 1e-12 nm^2 keep 1 / r^6 finite then and vanish in the rounding everywhere else; energies
    // also need 1 / r^12, so they take stock's smallest distance.
    float r2 = __fmaf_rn(dz, dz, __fmaf_rn(dy, dy, charged(K) || Pure ? __fmul_rn(dx, dx) : __fmaf_rn(dx, dx, 1e-12f)));
    if constexpr (M == Energy && !charged(K) && !Pure) r2 = fmaxf(r2, 3.82e-7f);
    float fs;
    bool  in;
    if constexpr (charged(K))
    {
        in             = r2 < k.e.rc2 && live;
        const float ri = rsqrtFtz(r2), qq = __fmul_rn(__int_as_float(a), __uint_as_float(b)), u3 = __fmul_rn(__fmul_rn(ri, ri), ri);
        fs             = __fmul_rn(qq, __fsub_rn(u3, K == Field ? 2.0f * k.e.krf : smoothForce(k.e, r2)));
        if constexpr (M == Energy)
        {
            if constexpr (K == Field) q.e += in ? qq * (__fmaf_rn(k.e.krf, r2, ri) - k.e.crf) : 0.0f;
            else if (in)
            {
                const float shift = r2 < k.e.stock2 ? k.e.shift : 0.0f;
                q.e += qq * (erfcf(k.e.alpha * r2 * ri) * ri - shift);
                if (r2 < k.e.stock2) q.own += qq * (erfcf(k.e.beta * r2 * ri) * ri - shift);
            }
        }
    }
    else
    {
        in            = r2 < k.s.rc2 && live;
        const float u = rcpFtz(r2);
        float       ri = 0.0f, s = 0.0f, s2r = 0.0f; // force switch: 1 / r, r - rSwitch, its square / r
        if constexpr (switched(K)) ri = rsqrtFtz(r2), s = fmaxf(__fmaf_rn(r2, ri, -k.s.rSwitch), 0.0f), s2r = __fmul_rn(__fmul_rn(s, s), ri);
        if constexpr (Pure)
        {
            const float u2 = __fmul_rn(u, u);
            fs             = __fmul_rn(__fmul_rn(u2, u2), __fmaf_rn(u2, u, -k.k6ww));
            if constexpr (switched(K)) fs = __fmaf_rn(__fmaf_rn(k.bww, s, k.aww), s2r, fs);
            if constexpr (M == Energy)
            {
                const float u3 = u2 * u, s3 = s * s * s;
                if (in)
                    q.e += (u3 * u3 + k.s.rep) * (1.0f / 12.0f) - k.k6ww * (u3 + k.s.disp) * (1.0f / 6.0f)
                           - (switched(K) ? (k.aww * (1.0f / 3.0f) + k.bww * 0.25f * s) * s3 : 0.0f);
            }
        }
        else
        {
            float2 cc;
            if constexpr (!wide(K)) cc = slj[a + static_cast<int>(b)];
            else if constexpr (!Rare) cc = slj[a * kFast + static_cast<int>(b)];
            else
            {
                // The row of the rarer type: a contact site finds all its ordinary partners in the first 32 columns, two cache lines. Pairs out of range, about half of
                // them, all read the same entry, which saves the way to the L2 cache.
                const int      c  = static_cast<int>(b);
                const uint32_t at = in ? static_cast<uint32_t>(max(a, c) * k.nTypes + min(a, c)) * 8u : 0u; // 32 bits of offset take a register less
                cc                = __ldg(reinterpret_cast<const float2*>(reinterpret_cast<const char*>(k.lj) + at));
            }
            const float u3 = __fmul_rn(__fmul_rn(u, u), u);
            fs             = __fmul_rn(__fmul_rn(__fmaf_rn(cc.y, u3, -cc.x), u3), u);
            if constexpr (switched(K)) fs = __fmaf_rn(__fmaf_rn(cc.y, __fmaf_rn(k.s.b12, s, k.s.a12), -__fmul_rn(cc.x, __fmaf_rn(k.s.b6, s, k.s.a6))), s2r, fs);
            if constexpr (M == Energy)
            {
                const float s3 = s * s * s;
                if (in)
                    q.e += cc.y * ((u3 * u3 + k.s.rep) * (1.0f / 12.0f) - (switched(K) ? (k.s.a12 * (1.0f / 3.0f) + k.s.b12 * 0.25f * s) * s3 : 0.0f))
                           - cc.x * ((u3 + k.s.disp) * (1.0f / 6.0f) - (switched(K) ? (k.s.a6 * (1.0f / 3.0f) + k.s.b6 * 0.25f * s) * s3 : 0.0f));
            }
        }
    }
    if constexpr (tensor(M))
    {
        fs             = in ? fs : 0.0f;
        const float ax = __fmul_rn(dx, fs), ay = __fmul_rn(dy, fs), az = __fmul_rn(dz, fs);
        f.x += ax, f.y += ay, f.z += az;
        q.v[0] = __fmaf_rn(dx, ax, q.v[0]), q.v[1] = __fmaf_rn(dy, ay, q.v[1]), q.v[2] = __fmaf_rn(dz, az, q.v[2]);
        q.v[3] = __fmaf_rn(dx, ay, q.v[3]), q.v[4] = __fmaf_rn(dx, az, q.v[4]), q.v[5] = __fmaf_rn(dy, az, q.v[5]);
    }
    else if constexpr (Pure)
    {
        if (in)
        {
            f.x = __fmaf_rn(dx, fs, f.x), f.y = __fmaf_rn(dy, fs, f.y), f.z = __fmaf_rn(dz, fs, f.z);
            if constexpr (M == Planar) q.v[0] = __fmaf_rn(r2, fs, q.v[0]), q.v[1] = __fmaf_rn(__fmul_rn(dz, dz), fs, q.v[1]);
        }
    }
    else // no branch: it would serialise the table loads of the row
    {
        fs  = in ? fs : 0.0f;
        f.x = __fmaf_rn(dx, fs, f.x), f.y = __fmaf_rn(dy, fs, f.y), f.z = __fmaf_rn(dz, fs, f.z);
        if constexpr (M == Planar) q.v[0] = __fmaf_rn(r2, fs, q.v[0]), q.v[1] = __fmaf_rn(__fmul_rn(dz, dz), fs, q.v[1]);
    }
    (void)a, (void)b, (void)slj, (void)q;
}
template<int M, int K, bool Pure, bool Rare>
__device__ __forceinline__ void pairRel(const Args& k, const Own& a, const float4& r, const float2* slj, Vec& f, Sums<M>& q)
{
    pair<M, K, Pure, Rare>(k, __fsub_rn(a.x, r.x), __fsub_rn(a.y, r.y), __fsub_rn(a.z, r.z), a.w, __float_as_uint(r.w), slj, true, f, q);
}
// Shared row: four partners of both beads. Exclusive row: partners of the first, second, first, second bead.
template<int M, int K, bool Pure, bool Shared, bool Roomy>
__device__ __forceinline__ void row(const Args& k, uint2 w, const Own& A, const Own& B, const float2* slj, Vec& fa, Vec& fb, Sums<M>& q)
{
    constexpr bool kMayBeRare = wide(K) && !Pure;
    const auto     use        = [&](const float4& r, bool first, auto rare) __attribute__((always_inline)) {
        if (Shared || first) pairRel<M, K, Pure, decltype(rare)::value>(k, A, r, slj, fa, q);
        if (Shared || !first) pairRel<M, K, Pure, decltype(rare)::value>(k, B, r, slj, fb, q);
    };
    const auto anyRare = [&](uint32_t types) __attribute__((always_inline)) { return __any_sync(0xffffffffu, (static_cast<uint32_t>(A.w | B.w) | types) >= static_cast<uint32_t>(kFast)); };
    if constexpr (tensor(M) && !Roomy) // two partners at a time: the six sums need the registers
    {
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            const uint32_t v  = h ? w.y : w.x;
            const float4   r0 = relAt(lo16(v)), r1 = relAt(hi16(v));
            if constexpr (kMayBeRare)
                if (anyRare(__float_as_uint(r0.w) | __float_as_uint(r1.w)))
                {
                    use(r0, true, std::true_type{}), use(r1, false, std::true_type{});
                    continue;
                }
            use(r0, true, std::false_type{}), use(r1, false, std::false_type{});
        }
    }
    else
    {
        const float4 r0 = relAt(lo16(w.x)), r1 = relAt(hi16(w.x)), r2 = relAt(lo16(w.y)), r3 = relAt(hi16(w.y));
        if constexpr (kMayBeRare)
            if (anyRare(__float_as_uint(r0.w) | __float_as_uint(r1.w) | __float_as_uint(r2.w) | __float_as_uint(r3.w)))
            {
                use(r0, true, std::true_type{}), use(r1, false, std::true_type{}), use(r2, true, std::true_type{}), use(r3, false, std::true_type{});
                return;
            }
        use(r0, true, std::false_type{}), use(r1, false, std::false_type{}), use(r2, true, std::false_type{}), use(r3, false, std::false_type{});
    }
}
// The two near partners of a lane from the raw coordinates: integer differences to the first bead, the second one by the exact offset between the two. This is where
// nearly all of the rounding error of the relative coordinates would arise.
template<int M, int K, bool Pure, bool Tilted>
__device__ __forceinline__ void nearRow(const Args& k, uint32_t i1, uint32_t i2, uint32_t n01, uint32_t ownEnd, int t1, int t2, const float2* slj, Vec& fa, Vec& fb, Sums<M>& q)
{
    const float4 sc  = *reinterpret_cast<const float4*>(slj - 2); // box / 2^32
    const uint4  a   = rawAt(k, i1), b = rawAt(k, i2);
    const auto   sep = [&](const uint4& x, const uint4& y) __attribute__((always_inline)) {
        const float u = __int2float_rn(static_cast<int>(x.x - y.x)), v = __int2float_rn(static_cast<int>(x.y - y.y)), w = __int2float_rn(static_cast<int>(x.z - y.z));
        if constexpr (Tilted) return Vec{ __fmul_rn(__fmaf_rn(k.tilt.xz, w, __fmaf_rn(k.tilt.xy, v, u)), sc.x), __fmul_rn(__fmaf_rn(k.tilt.yz, w, v), sc.y), __fmul_rn(w, sc.z) };
        else return Vec{ __fmul_rn(u, sc.x), __fmul_rn(v, sc.y), __fmul_rn(w, sc.z) };
    };
    const Vec o = sep(b, a);
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
        const uint4 j = rawAt(k, h ? hi16(n01) : lo16(n01));
        const Vec   d = sep(a, j);
        pair<M, K, Pure, wide(K)>(k, d.x, d.y, d.z, t1, j.w & bead::kTypeMask, slj, i1 < ownEnd, fa, q);
        pair<M, K, Pure, wide(K)>(k, __fadd_rn(d.x, o.x), __fadd_rn(d.y, o.y), __fadd_rn(d.z, o.z), t2, j.w & bead::kTypeMask, slj, i2 < ownEnd, fb, q);
    }
}
template<int Ahead>
struct RowQueue // `Ahead` rows held ahead, one where registers are scarce; with two, run() alternates between them, so a row costs one load and no register moves
{
    const uint2* p;
    uint2        q0, q1;
    __device__ __forceinline__ void open(const uint32_t* w, int lane)
    {
        p  = reinterpret_cast<const uint2*>(w) + lane;
        q0 = __ldg(p);
        if constexpr (Ahead == 2) q1 = __ldg(p + 32);
        p += 32 * Ahead;
    }
    __device__ __forceinline__ uint2 pop()
    {
        const uint2 w = q0;
        if constexpr (Ahead == 2) q0 = q1, q1 = __ldg(p);
        else q0 = __ldg(p);
        p += 32;
        return w;
    }
    template<typename F>
    __device__ __forceinline__ void run(int n, F&& unit)
    {
        if constexpr (Ahead == 1)
        {
#pragma unroll 1
            for (; n > 0; --n) unit(pop());
        }
        else
        {
#pragma unroll 1
            for (; n >= 2; n -= 2)
            {
                const uint2 a = q0;
                q0            = __ldg(p);
                unit(a);
                const uint2 b = q1;
                q1            = __ldg(p + 32);
                p += 64;
                unit(b);
            }
            if (n) unit(pop());
        }
    }
};
// The same for one of `of` blocks that share a brick, see Division: the header, then every `of`-th row from row `my` on. run() still counts all rows of the group.
template<int Ahead>
struct RowSteps
{
    const uint2* p;
    uint2        q0, q1;
    int          of, skip; // skip: rows until the next one of this block
    __device__ __forceinline__ void open(const uint32_t* w, int lane, int my, int blocks)
    {
        p  = reinterpret_cast<const uint2*>(w) + lane, of = blocks, skip = my;
        q0 = __ldg(p);
        p += 32 * (1 + my);
        if constexpr (Ahead == 2) q1 = __ldg(p), p += 32 * of;
    }
    __device__ __forceinline__ uint2 pop()
    {
        const uint2 w = q0;
        if constexpr (Ahead == 2) q0 = q1, q1 = __ldg(p);
        else q0 = __ldg(p);
        p += 32 * of;
        return w;
    }
    template<typename F>
    __device__ __forceinline__ void run(int n, F&& unit)
    {
#pragma unroll 1
        for (; skip < n; skip += of) unit(pop());
        skip -= n;
    }
};
// Adds eight quantities, summed over the warp, to part[0..7]: the set of quantities is halved together with the lanes (9 shuffles, not 40).
__device__ __forceinline__ void addWarpSums(float (&c)[8], float scale, int lane, float* part)
{
#pragma unroll
    for (int n = 4, bit = 16; n > 0; n >>= 1, bit >>= 1)
    {
        const bool up = (lane & bit) != 0;
#pragma unroll
        for (int j = 0; j < n; ++j)
        {
            const float keep = up ? c[j + n] : c[j], give = up ? c[j] : c[j + n];
            c[j] = keep + __shfl_xor_sync(0xffffffffu, give, bit);
        }
    }
    c[0] += __shfl_xor_sync(0xffffffffu, c[0], 2);
    c[0] += __shfl_xor_sync(0xffffffffu, c[0], 1);
    if ((lane & 3) == 0) part[lane >> 2] += scale * c[0];
}
// Sum over the warp in FP64, valid in every lane. The rounding errors of the FP32 sums are added up on the way: this takes three FP64 instructions,
// one after another would take 64. On most cards each of them keeps the warp busy for 16 cycles.
__device__ __forceinline__ double exactWarpSum(float v)
{
    float e = 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        const float w = __shfl_xor_sync(0xffffffffu, v, o), s = __fadd_rn(v, w), t = __fsub_rn(s, v);
        e = __fadd_rn(__fadd_rn(e, __shfl_xor_sync(0xffffffffu, e, o)), __fadd_rn(__fsub_rn(v, __fsub_rn(s, t)), __fsub_rn(w, t)));
        v = s;
    }
    return static_cast<double>(v) + static_cast<double>(e);
}

// The sums of a block, part[warps][8], go into the accumulators: one warp for every sum.
template<int M, int K>
__device__ __forceinline__ void addBlockSums(const Args& k, const float* part, int warp, int lane)
{
    constexpr int terms = M == Planar ? 2 : M == Virial ? 6 : K == Ewald ? 8 : 7;
    if (warp >= terms) return;
    const float  share = part[8 * lane + warp];
    const double z     = exactWarpSum(share);
    if (!(fabsf(share) < 1.0e37f)) atomicOr(k.flags, static_cast<uint32_t>(kNonFinite)); // 32 of them stay finite
    if (lane) return;
    if (warp < 6) addExactly(k.vir6 + (M == Planar ? 2 * warp : warp), -0.25 * z); // directed pairs count twice, virial = -0.5 r (x) f
    else if (warp == 6) addExactly(k.energy + static_cast<int>(!charged(K) ? kEnLjSr : K == Field ? kEnCoulSr : kEnCoulRecip), 0.5 * z);
    else addExactly(k.energy + static_cast<int>(kEnCoulSr), 0.5 * z), addExactly(k.energy + static_cast<int>(kEnCoulRecip), -0.5 * z);
}

// Fewer charges than about 64 for every multiprocessor: bricks with less of them have half empty tiles, and fewer bricks leave multiprocessors without work. So several blocks
// of the launch share a brick, each takes a part of the rows of every group. The bricks are in the order of their work, and none has more blocks than one in front of it:
// so a number for each round of blocks is enough. (V100, 1,700 to 2,400 charges with a mesh: half the time.)
struct Division
{
    static constexpr int kMost = lists::kMostBlocks; // of a brick: each of them rounds the forces that it adds
    unsigned long long   more  = 0;                  // so many bricks have more than 1, 2 .. 7 blocks, 8 bits each: an array would be copied, or read by a chain of comparisons
    static_assert(kMost == 8, "seven numbers and a zero");

    struct Share
    {
        int brick, one, of; // block number `one` of `of` for that brick
    };
    __device__ __forceinline__ Share share(int block, int nBricks) const
    {
        Share              s{ block, 0, 1 };
        unsigned long long rest = more;
#pragma unroll 1
        for (; s.brick >= nBricks; ++s.one) s.brick -= nBricks, nBricks = static_cast<int>(rest) & 255, rest >>= 8;
        s.of = s.one + 1;
#pragma unroll 1
        for (; s.brick < (static_cast<int>(rest) & 255); ++s.of) rest >>= 8;
        return s;
    }
};

// b: the brick. Beside: another part of the launch adds forces to the same beads. Divided: `of` blocks share the brick, this is number `one`
template<int M, int K, int T, bool Beside = false, bool Divided = false>
__device__ __forceinline__ void pairBlock(const Args& k, const int b, const int one = 0, const int of = 1)
{
    static_assert(charged(K) || !Divided, "the first force on a bead is written, not added");
    constexpr int kShares = kThreads / T, kAhead = 2 * kShares; // so many warps of the lists for a warp of the block; halo beads per thread that are requested at once
    const int     tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, table = charged(K) ? 0 : tableOf(k.nTypes), nLj = table * table;
    // First level: everything that needs no other load.
    const int*   hl  = k.haloIdx + static_cast<std::size_t>(b) * k.haloStride;
    const int*   cp  = reinterpret_cast<const int*>(k.meta + static_cast<std::size_t>(b) * kWarps + warp);
    const int4   bd  = __ldg(reinterpret_cast<const int4*>(k.bricks + b)); // atomStart, atomCount, haloStart, haloCount = local slots in use, with the own beads
    const uint4  cen = __ldg(k.centers + b);                               // .w = pad slot, the slot behind it stands for a missing own bead
    int4         m   = __ldg(reinterpret_cast<const int4*>(cp));
    float2       ljv[kShares];
    static_assert(kFast * kFast == kThreads, "one thread per entry of the table");
#pragma unroll
    for (int u = 0; u < kShares; ++u)
    {
        const int e = tid + u * T;
        ljv[u]      = make_float2(0.0f, 0.0f);
        if constexpr (wide(K)) ljv[u] = __ldg(k.lj + (e / kFast) * k.nTypes + e % kFast);
        else if constexpr (!charged(K)) ljv[u] = e < nLj ? __ldg(k.lj + e) : ljv[u];
    }
    const float lx = static_cast<float>(k.box[0]), ly = static_cast<float>(k.box[1]), lz = static_cast<float>(k.box[2]);
    int         src[kAhead];
#pragma unroll
    for (int u = 0; u < kAhead; ++u) src[u] = tid + u * T < k.haloStride ? __ldg(hl + tid + u * T) : -1;
    uint4*  raw  = reinterpret_cast<uint4*>(forceMem + k.slotStride);
    float2* slj  = reinterpret_cast<float2*>(forceMem + k.slotStride + k.rawStride + 1); // the scale of the box sits before the table
    float*  part = reinterpret_cast<float*>(slj + nLj);
    // Second level: own beads, first list rows, halo beads.
    const auto   chargeOf = [&](int bead) __attribute__((always_inline)) { return charged(K) && bead >= 0 ? __ldg(k.charge + bead) : 0.0f; };
    uint4        mine[kShares];
    float        myCharge[kShares];
#pragma unroll
    for (int u = 0; u < kShares; ++u)
    {
        const int s = tid + u * T, me = s < bd.y ? (charged(K) ? __ldg(k.own + bd.x + s) : bd.x + s) : -1;
        mine[u] = me >= 0 ? __ldg(k.p + me) : make_uint4(0u, 0u, 0u, 0u), myCharge[u] = chargeOf(me);
    }
    constexpr int kQueue = kShares == 1 && (M != Force || wide(K)) ? 1 : 2;
    // The first parts of a group can be a row longer, so in every second one the blocks take them from behind. The last part does the near partners.
    const int my = warp & 1 ? of - 1 - one : one;
    std::conditional_t<Divided, RowSteps<kQueue>, RowQueue<kQueue>> rows;
    const auto openRows = [&](int word) __attribute__((always_inline)) {
        if constexpr (Divided) rows.open(k.words + word, lane, my, of);
        else rows.open(k.words + word, lane);
    };
    openRows(m.x);
    uint4 ext[kAhead];
    float extCharge[kAhead];
#pragma unroll
    for (int u = 0; u < kAhead; ++u) ext[u] = src[u] >= 0 ? __ldg(k.p + src[u]) : make_uint4(0u, 0u, 0u, 0u), extCharge[u] = chargeOf(src[u]);
    // The tilt as ratios of the lengths, so that no fraction has to be converted once more: conversions are slow. All beads of the block share their rounding.
    const float ry = rcpFtz(ly), rz = rcpFtz(lz), axy = k.tilt.xy * lx * ry, axz = k.tilt.xz * lx * rz, byz = k.tilt.yz * ly * rz;
    const auto  put = [&](int s, const uint4& q, float charge) __attribute__((always_inline)) {
        const float x = relCoord(static_cast<int>(q.x - cen.x), lx), y = relCoord(static_cast<int>(q.y - cen.y), ly), z = relCoord(static_cast<int>(q.z - cen.z), lz);
        const float word = charged(K) ? charge : __uint_as_float(q.w & bead::kTypeMask);
        forceMem[s] = make_float4(__fmaf_rn(axz, z, __fmaf_rn(axy, y, x)), __fmaf_rn(byz, z, y), z, word);
        if constexpr (!charged(K))
            if (s < k.rawStride) raw[s] = q;
    };
#pragma unroll
    for (int u = 0; u < kShares; ++u)
        if (tid + u * T < nLj) slj[tid + u * T] = ljv[u];
    if constexpr (!Divided) // the near rows of the beads need it
        if (tid == 0) forceMem[k.slotStride + k.rawStride] = make_float4(lx * 0x1p-32f, ly * 0x1p-32f, lz * 0x1p-32f, 0.0f);
#pragma unroll
    for (int u = 0; u < kShares; ++u)
    {
        if (M != Force && lane < 8) part[8 * (warp + u * T / 32) + lane] = 0.0f;
        if (tid + u * T < bd.y) put(tid + u * T, mine[u], myCharge[u]);
    }
    if (tid >= T - 2) // the halo list is empty at these two places
    {
        // Pad: far outside in both frames (half a box away in the raw one). Missing own bead: far away in the relative frame; in the raw frame at the centre of the
        // brick, where no difference to a partner can wrap, and switched off by the exact rows.
        const bool     pad  = tid == T - 1;
        const float    far  = pad ? kPadAt : -kPadAt;
        const uint32_t half = pad ? 0x80000000u : 0u;
        forceMem[cen.w + (pad ? 0 : 1)] = make_float4(far, far, far, 0.0f);
        if constexpr (!charged(K)) raw[cen.w + (pad ? 0 : 1)] = make_uint4(cen.x ^ half, cen.y ^ half, cen.z ^ half, 0u);
    }
#pragma unroll
    for (int u = 0; u < kAhead; ++u)
        if (src[u] >= 0) put(bd.y + tid + u * T, ext[u], extCharge[u]);
    for (int q = tid + kAhead * T; q < bd.w - bd.y; q += T) // with 1024 threads three turns in all, four in a brick with a very long halo list
    {
        const int g = __ldg(hl + q);
        if (g >= 0) put(bd.y + q, __ldg(k.p + g), chargeOf(g));
    }
    __syncthreads();

    constexpr bool kRoomy = kShares > 1 && M != Energy; // registers for four partners at a time in spite of six sums
    const uint32_t ownEnd = static_cast<uint32_t>(bd.y) * 16u;
    float          check  = 0.0f; // Force: sum of the forces
#pragma unroll 1
    for (int share = 0; share < kShares; ++share)
    {
        const int own = warp + share * T / 32; // warp of the lists
        if (share > 0) cp += T / 8, m = __ldg(reinterpret_cast<const int4*>(cp)), openRows(m.x);
#pragma unroll 1
        for (int turn = 0, g = m.y; g != 0; ++turn)
        {
            // Code of the next group: early, or late where the register is needed for the sums.
            const auto     next = [&]() __attribute__((always_inline)) { return turn < 2 ? __ldg(cp + 2 + turn) : 0; };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            constexpr bool kLate = tensor(M) || Beside; // with other work in the same kernel sm_90 would put two registers into memory
#else
            constexpr bool kLate = tensor(M);
#endif
            const int      gn   = kLate ? 0 : next();
            const bool     pure = !charged(K) && (g & (1 << 16)) != 0;
            if constexpr (Divided)
                if (turn > 0) // the second group: its rows begin behind all those of the first one
                {
                    const int was = __ldg(cp + 1);
                    openRows(__ldg(cp) + 64 * (1 + (was & 255) + ((was >> 8) & 255)));
                }
            const uint2    h    = rows.pop();
            const uint32_t i1 = lo16(h.x), i2 = hi16(h.x), n01 = h.y;
            const float4   ra = relAt(i1), rb = relAt(i2);
            const auto     word = [&](float w) __attribute__((always_inline)) { return K == Lj || K == LjSwitch ? __float_as_int(w) * k.nTypes : __float_as_int(w); };
            const Own      A{ ra.x, ra.y, ra.z, word(ra.w) }, B{ rb.x, rb.y, rb.z, word(rb.w) };
            Vec            fa{ 0.0f, 0.0f, 0.0f }, fb{ 0.0f, 0.0f, 0.0f };
            Sums<M>        q;
            const int      nS = g & 255, nX = (g >> 8) & 255;
            const auto     all = [&](auto isPure) __attribute__((always_inline)) {
                constexpr bool P = decltype(isPure)::value;
                rows.run(nS, [&](uint2 w) __attribute__((always_inline)) { row<M, K, P, true, kRoomy>(k, w, A, B, slj, fa, fb, q); });
                rows.run(nX, [&](uint2 w) __attribute__((always_inline)) { row<M, K, P, false, kRoomy>(k, w, A, B, slj, fa, fb, q); });
                if constexpr (!charged(K))
                {
                    if (k.tilted) nearRow<M, K, P, true>(k, i1, i2, n01, ownEnd, A.w, B.w, slj, fa, fb, q);
                    else nearRow<M, K, P, false>(k, i1, i2, n01, ownEnd, A.w, B.w, slj, fa, fb, q);
                }
                else if (!Divided || my == of - 1) // forces between charges are small and smooth where LJ allows them to be: no need for raw coordinates
                {
                    const float4 r0 = relAt(lo16(n01)), r1 = relAt(hi16(n01));
                    pairRel<M, K, false, false>(k, A, r0, slj, fa, q), pairRel<M, K, false, false>(k, B, r0, slj, fb, q);
                    pairRel<M, K, false, false>(k, A, r1, slj, fa, q), pairRel<M, K, false, false>(k, B, r1, slj, fb, q);
                }
            };
            if constexpr (charged(K)) all(std::false_type{});
            else if (pure) all(std::true_type{});
            else all(std::false_type{});
            const float s = pure ? k.c12ww : 1.0f;
            // Lanes 0, 1 collect A and lanes 2, 3 collect B; lanes 0 and 2 store.
            constexpr int half = kLanes / 2;
            float         fx = fa.x + __shfl_xor_sync(0xffffffffu, fb.x, half), fy = fa.y + __shfl_xor_sync(0xffffffffu, fb.y, half), fz = fa.z + __shfl_xor_sync(0xffffffffu, fb.z, half);
            fx += __shfl_xor_sync(0xffffffffu, fx, 1), fy += __shfl_xor_sync(0xffffffffu, fy, 1), fz += __shfl_xor_sync(0xffffffffu, fz, 1);
            if ((lane & (half - 1)) == 0 && i1 < ownEnd)
            {
                fx = onGrid(__fmul_rn(fx, s)), fy = onGrid(__fmul_rn(fy, s)), fz = onGrid(__fmul_rn(fz, s)); // others will add with atomics
                const int at = bd.x + static_cast<int>(i1 >> 4);
                if constexpr (charged(K)) // every charge is in one brick: if that is not divided, nobody else writes here
                {
                    float4* to = k.f + __ldg(k.own + at);
                    if constexpr (Beside || Divided) atomicAdd(&to->x, fx), atomicAdd(&to->y, fy), atomicAdd(&to->z, fz);
                    else
                    {
                        const float4 was = *to;
                        *to = make_float4(was.x + fx, was.y + fy, was.z + fz, was.w);
                    }
                }
                else if constexpr (Beside) atomicAdd(&k.f[at].x, fx), atomicAdd(&k.f[at].y, fy), atomicAdd(&k.f[at].z, fz);
                else k.f[at] = make_float4(fx, fy, fz, 0.0f);
                if constexpr (M == Force) check += fx + fy + fz;
            }
            if constexpr (M == Planar) // xx + yy in the lower half of the warp, zz in the upper one
            {
                const bool  up = (lane & 16) != 0;
                const float xy = q.v[0] - q.v[1]; // the trace costs a register less in the rows than xx + yy
                float       c  = (up ? q.v[1] : xy) + __shfl_xor_sync(0xffffffffu, up ? xy : q.v[1], 16);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
                if ((lane & 15) == 0) part[8 * own + (lane >> 4)] += s * c;
            }
            if constexpr (tensor(M))
            {
                float c[8] = { q.v[0], q.v[1], q.v[2], q.v[3], q.v[4], q.v[5], q.e, q.own };
                addWarpSums(c, s, lane, part + 8 * own);
            }
            g = kLate ? next() : gn;
        }
    }
    if constexpr (M == Force)
    {
        if (!(fabsf(check) < 3.0e38f)) atomicOr(k.flags, static_cast<uint32_t>(kNonFinite));
    }
    else
    {
        __syncthreads();
        addBlockSums<M, K>(k, part, warp, lane);
    }
}
template<int M, int K, int T = threadsOf(M, K)>
__global__ void __launch_bounds__(T, 1) pairKernel(const Args k) // 1: ptxas would rather spill than give up the room for a second block, which the shared memory rules out
{
    pairBlock<M, K, T>(k, blockIdx.x);
}
// With other work in the launch, see MeshPhases: every block starts with place(), which does the work of a block of the guest and returns -1, or returns the number
// of the block among those of the pair forces.
struct NoGuest
{
};
template<int K, class Guest>
__global__ void __launch_bounds__(kThreads, 1) pairGuestKernel(const Args k, const Guest guest)
{
    static_assert(threadsOf(Force, K) == kThreads, "a guest counts on blocks of this size");
    const int b = guest.place();
    if (b >= 0) pairBlock<Force, K, kThreads, true>(k, b);
}
// The forces of the beads on steps without virial and energies, with other work in the first blocks, whose results somebody waits for: the sums for PLUMED. place() as for a guest. That work
// leaves the forces alone, so this kernel may overwrite them as pairKernel does.
template<int K, class Front>
__global__ void __launch_bounds__(kThreads, 1) pairBehindKernel(const Args k, const Front front)
{
    static_assert(threadsOf(Force, K) == kThreads, "the work in front counts on blocks of this size");
    const int b = front.place();
    if (b >= 0) pairBlock<Force, K, kThreads>(k, b);
}
// The same for charges whose bricks are divided. With a guest also for plans in which every brick has one block.
template<int M, int K, int T = threadsOf(M, K)>
__global__ void __launch_bounds__(T, 1) dividedKernel(const Args k, const Division d)
{
    const Division::Share s = d.share(static_cast<int>(blockIdx.x), k.nBricks);
    pairBlock<M, K, T, false, true>(k, s.brick, s.one, s.of);
}
template<int K, class Guest>
__global__ void __launch_bounds__(kThreads, 1) dividedGuestKernel(const Args k, const Division d, const Guest guest)
{
    const int block = guest.place();
    if (block < 0) return;
    const Division::Share s = d.share(block, k.nBricks);
    pairBlock<Force, K, kThreads, true, true>(k, s.brick, s.one, s.of);
}
using KernelPtr = void (*)(const Args);
template<int K>
inline KernelPtr kernelOf(int mode)
{
    static const KernelPtr table[kModes] = { pairKernel<Force, K>, pairKernel<Planar, K>, pairKernel<Virial, K>, pairKernel<Energy, K> };
    return table[mode];
}
inline KernelPtr kernelFor(int kind, int mode)
{
    switch (kind)
    {
        case Lj: return kernelOf<Lj>(mode);
        case LjWide: return kernelOf<LjWide>(mode);
        case LjSwitch: return kernelOf<LjSwitch>(mode);
        case LjWideSwitch: return kernelOf<LjWideSwitch>(mode);
        case Field: return kernelOf<Field>(mode);
        default: return kernelOf<Ewald>(mode);
    }
}
using DividedPtr = void (*)(const Args, const Division);
inline DividedPtr dividedFor(int kind, int mode)
{
    static const DividedPtr table[2][kModes] = { { dividedKernel<Force, Field>, dividedKernel<Planar, Field>, dividedKernel<Virial, Field>, dividedKernel<Energy, Field> },
                                                 { dividedKernel<Force, Ewald>, dividedKernel<Planar, Ewald>, dividedKernel<Virial, Ewald>, dividedKernel<Energy, Ewald> } };
    return table[kind == Ewald][mode];
}

// All pairs of up to a few thousand points without lists: boxes too narrow for bricks with a cutoff around them, and few charges in any box. A block has 32 points,
// one per lane; each of its 32 warps takes a range of the partners. Nothing here can run full. The box has to be twice as wide as the cutoff. With a reaction field the sum
// over a range is put on the grid, so the forces have the same bits however many warps, blocks and launches share the ranges (ChargeWork). In the other cases a block rounds
// its sum once, because 32 roundings make the largest error of a force up to three times as large. So with Ewald the last bits depend on DirectArgs::split.
constexpr int kRanges = kWarps;
struct DirectArgs
{
    Args            of;   // p, own (null: the points are the beads), lj, charge, box, f, vir6, energy, flags, tilt, s, e, nTypes
    const uint32_t* mask; // [points / 32][points] bit i: this pair is excluded, or no pair at all
    int             n;
    int             split = 1; // Ewald: so many blocks share a row, each has kRanges shorter ranges of the partners and rounds their sum
};
struct DividedArgs // lists of charges, whose bricks can have several blocks
{
    Args     k;
    Division d;
};
inline Args& argsOf(Args& a) { return a; }
inline Args& argsOf(DirectArgs& d) { return d.of; }
inline Args& argsOf(DividedArgs& d) { return d.k; }
template<int K>
struct DirectPoint // point i = 32 row + lane
{
    int             me, w;
    uint4           a;
    float3          step;
    const uint32_t* mask; // of the row

    __device__ __forceinline__ DirectPoint(const DirectArgs& d, int row, int i)
    {
        const Args& k = d.of;
        step          = make_float3(static_cast<float>(k.box[0]) * 0x1p-32f, static_cast<float>(k.box[1]) * 0x1p-32f, static_cast<float>(k.box[2]) * 0x1p-32f);
        me            = i < d.n ? (charged(K) ? __ldg(k.own + i) : i) : 0;
        a             = __ldg(k.p + me);
        w             = charged(K) ? __float_as_int(__ldg(k.charge + me)) : static_cast<int>(a.w & bead::kTypeMask) * k.nTypes;
        mask          = d.mask + static_cast<std::size_t>(row) * static_cast<std::size_t>(d.n);
    }
};
template<int M, int K, bool Split = false>
__device__ __forceinline__ Vec directRange(const DirectArgs& d, const DirectPoint<K>& s, const int lane, const int range, Sums<M>& q)
{
    const Args& k     = d.of;
    const int   first = Split ? d.n * range / (kRanges * d.split) : static_cast<int>(static_cast<long long>(d.n) * range / kRanges); // n: at most 65,536
    const int   last  = Split ? d.n * (range + 1) / (kRanges * d.split) : static_cast<int>(static_cast<long long>(d.n) * (range + 1) / kRanges);
    Vec         f{ 0.0f, 0.0f, 0.0f };
#pragma unroll 1
    for (int j = first; j < last; ++j)
    {
        const int      at   = charged(K) ? __ldg(k.own + j) : j;
        const uint4    b    = __ldg(k.p + at);
        const uint32_t out  = __ldg(s.mask + j), word = charged(K) ? __float_as_uint(__ldg(k.charge + at)) : b.w & bead::kTypeMask;
        const float    u    = __int2float_rn(static_cast<int>(s.a.x - b.x)), v = __int2float_rn(static_cast<int>(s.a.y - b.y)), z = __int2float_rn(static_cast<int>(s.a.z - b.z));
        pair<M, K, false, false>(k, __fmul_rn(__fmaf_rn(k.tilt.xz, z, __fmaf_rn(k.tilt.xy, v, u)), s.step.x), __fmul_rn(__fmaf_rn(k.tilt.yz, z, v), s.step.y), __fmul_rn(z, s.step.z), s.w, word, k.lj,
                                 ((out >> lane) & 1u) == 0u, f, q);
    }
    if constexpr (K == Field) f.x = onGrid(f.x), f.y = onGrid(f.y), f.z = onGrid(f.z);
    return f;
}
template<int M, int K, bool Beside = false>
__device__ __forceinline__ void directBlock(const DirectArgs& d, const int block)
{
    constexpr bool kSplit = K == Ewald; // others may add to the same row
    const Args&  k    = d.of;
    const int    lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = kSplit ? block / d.split : block, i = row * 32 + lane;
    float4*      sum  = forceMem;                                  // [kThreads] forces
    float*       part = reinterpret_cast<float*>(forceMem + kThreads); // [kWarps][8]
    if constexpr (M != Force)
    {
        if (lane < 8) part[8 * warp + lane] = 0.0f;
    }
    __syncwarp();
    const DirectPoint<K> s(d, row, i);
    const int            me = s.me;
    Sums<M>              q;
    const Vec            f = directRange<M, K, kSplit>(d, s, lane, kSplit ? (block - row * d.split) * kWarps + warp : warp, q);
    sum[threadIdx.x] = make_float4(f.x, f.y, f.z, 0.0f);
    if constexpr (M == Planar)
    {
        float c[8] = { q.v[0] - q.v[1], q.v[1], 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        addWarpSums(c, 1.0f, lane, part + 8 * warp);
    }
    if constexpr (tensor(M))
    {
        float c[8] = { q.v[0], q.v[1], q.v[2], q.v[3], q.v[4], q.v[5], q.e, q.own };
        addWarpSums(c, 1.0f, lane, part + 8 * warp);
    }
    __syncthreads();
    if (warp == 0 && i < d.n)
    {
        float4 r = sum[lane];
#pragma unroll 4
        for (int o = 1; o < kWarps; ++o) r.x += sum[32 * o + lane].x, r.y += sum[32 * o + lane].y, r.z += sum[32 * o + lane].z;
        if constexpr (K != Field) r = make_float4(onGrid(r.x), onGrid(r.y), onGrid(r.z), 0.0f);
        if constexpr (Beside || kSplit) atomicAdd(&k.f[me].x, r.x), atomicAdd(&k.f[me].y, r.y), atomicAdd(&k.f[me].z, r.z);
        else if constexpr (charged(K))
        {
            const float4 was = k.f[me];
            k.f[me]          = make_float4(was.x + r.x, was.y + r.y, was.z + r.z, was.w);
        }
        else k.f[me] = make_float4(r.x, r.y, r.z, 0.0f);
        if (!(fabsf(r.x + r.y + r.z) < 3.0e38f)) atomicOr(k.flags, static_cast<uint32_t>(kNonFinite));
    }
    if constexpr (M != Force) addBlockSums<M, K>(k, part, warp, lane);
}
template<int M, int K>
__global__ void __launch_bounds__(kThreads, 1) directKernel(const DirectArgs d)
{
    directBlock<M, K>(d, blockIdx.x);
}
template<int K, class Front>
__global__ void __launch_bounds__(kThreads, 1) directBehindKernel(const DirectArgs d, const Front front) // see pairBehindKernel
{
    const int b = front.place();
    if (b >= 0) directBlock<Force, K>(d, b);
}
template<int K, class Guest>
__global__ void __launch_bounds__(kThreads, 1) directGuestKernel(const DirectArgs d, const Guest guest)
{
    const int b = guest.place();
    if (b >= 0) directBlock<Force, K, charged(K)>(d, b); // the forces between the beads are the first ones, they overwrite those of the step before
}
using DirectPtr = void (*)(const DirectArgs);
constexpr std::size_t kDirectShared = static_cast<std::size_t>(kThreads) * 16 + static_cast<std::size_t>(kWarps) * 32;
template<int K>
inline DirectPtr directOf(int mode)
{
    static const DirectPtr table[kModes] = { directKernel<Force, K>, directKernel<Planar, K>, directKernel<Virial, K>, directKernel<Energy, K> };
    return table[mode];
}
inline DirectPtr directFor(int kind, int mode)
{
    switch (kind)
    {
        case Lj:
        case LjWide: return directOf<Lj>(mode); // the table is in device memory anyway
        case LjSwitch:
        case LjWideSwitch: return directOf<LjSwitch>(mode);
        case Field: return directOf<Field>(mode);
        default: return directOf<Ewald>(mode);
    }
}

// Excluded pairs of charges, one thread each. With a reaction field they still have krf r^2 - crf within the cutoff. With Ewald the mesh has counted them like all
// others: within the cutoff of the run input -erf(alpha r) / r takes that back, and beyond it stock knows no exclusions, so the pair gets what the lists have left out.
// Energy: the first block also adds what every charge has with itself.
// A pair that constraints hold can't be beyond the cutoff. If it seems to be, a table on the card is damaged, and the steps have to be repeated. After a flag of the sort
// the distances mean nothing: the beads are in a mixed order then.
struct ExcludedArgs
{
    const uint4*  p;
    const int2*   pairs;       // [n] numbers in the input order, each pair once; the second one is ~b if constraints hold the pair
    const int*    slotOfInput;
    const float*  charge;      // [slots]
    const double* box;
    float4*       f;
    double *      vir6, *energy;
    uint32_t*     flags;
    Tilt          tilt;
    CoulombShape  e;
    double        selfSr, selfRecip;
    int           n;
};
constexpr int kExcludedBlock = 256;
template<int M, int K>
__device__ __forceinline__ void excludedPart(const ExcludedArgs& k, const int i) // i: the pair of this thread; the threads of a warp have 32 in a row
{
    const int lane = i & 31;
    float     v[6] = {}, en = 0.0f, own = 0.0f; // own: with the numbers of the run input
    if (i < k.n)
    {
        const int2  ab = __ldg(k.pairs + i);
        const bool  held = ab.y < 0;
        const int   sa = __ldg(k.slotOfInput + ab.x), sb = __ldg(k.slotOfInput + (held ? ~ab.y : ab.y));
        const uint4 a = __ldg(k.p + sa), b = __ldg(k.p + sb);
        const float du = __int2float_rn(static_cast<int>(a.x - b.x)), dv = __int2float_rn(static_cast<int>(a.y - b.y)), dw = __int2float_rn(static_cast<int>(a.z - b.z));
        const float dx = (du + k.tilt.xy * dv + k.tilt.xz * dw) * (static_cast<float>(k.box[0]) * 0x1p-32f), dy = (dv + k.tilt.yz * dw) * (static_cast<float>(k.box[1]) * 0x1p-32f),
                    dz = dw * (static_cast<float>(k.box[2]) * 0x1p-32f);
        const float r2 = dx * dx + dy * dy + dz * dz, qq = __ldg(k.charge + sa) * __ldg(k.charge + sb);
        const auto  tooFar = [&](uint32_t flag) { if (!(*k.flags & (kFlagsStop | kFlagsRoom))) atomicOr(k.flags, flag); };
        float       fs = 0.0f;
        if (K == Field)
        {
            if (r2 < k.e.rc2) fs = -2.0f * k.e.krf * qq, en = qq * (k.e.krf * r2 - k.e.crf);
            else if (held) tooFar(kOrder);
        }
        else
        {
            const float ri = r2 > 0.0f ? rsqrtFtz(r2) : 0.0f, r = r2 * ri;
            if (r2 < k.e.stock2)
            {
                // The polynomial reaches to the cutoff of the lists, which is not smaller.
                const auto smooth = [&](float a) { return r2 > 0.0f ? erff(a * r) * ri : 1.1283791671f * a; };
                fs = -qq * smoothForce(k.e, r2);
                if constexpr (M == Energy) en = -qq * smooth(k.e.alpha), own = -qq * smooth(k.e.beta);
            }
            else
            {
                tooFar(held ? kOrder : kWarnExcluded);
                if (r2 < k.e.rc2) fs = qq * (ri * ri * ri - smoothForce(k.e, r2)), en = M == Energy ? qq * erfcf(k.e.alpha * r) * ri : 0.0f;
            }
        }
        const float fx = onGrid(dx * fs), fy = onGrid(dy * fs), fz = onGrid(dz * fs); // atomics add them in any order
        atomicAdd(&k.f[sa].x, fx), atomicAdd(&k.f[sa].y, fy), atomicAdd(&k.f[sa].z, fz);
        atomicAdd(&k.f[sb].x, -fx), atomicAdd(&k.f[sb].y, -fy), atomicAdd(&k.f[sb].z, -fz);
        v[0] = dx * fx, v[1] = dy * fy, v[2] = dz * fz, v[3] = dx * fy, v[4] = dx * fz, v[5] = dy * fz;
    }
    if constexpr (M != Force)
    {
        if constexpr (M == Planar) v[0] += v[1], v[1] = v[2];
        constexpr int terms = M == Planar ? 2 : 6;
#pragma unroll
        for (int q = 0; q < terms; ++q)
        {
            const double z = exactWarpSum(v[q]);
            if (lane == 0) addExactly(k.vir6 + (M == Planar ? 2 * q : q), -0.5 * z);
        }
        if constexpr (M == Energy)
        {
            double sr = exactWarpSum(K == Field ? en : own), rest = K == Field ? 0.0 : exactWarpSum(en);
            if (lane == 0)
            {
                rest = K == Field ? 0.0 : rest - sr;
                if (i == 0) sr += k.selfSr, rest += k.selfRecip;
                addExactly(k.energy + static_cast<int>(kEnCoulSr), sr);
                if (K != Field) addExactly(k.energy + static_cast<int>(kEnCoulRecip), rest);
            }
        }
    }
}
template<int M, int K>
__global__ void excludedKernel(const ExcludedArgs k)
{
    excludedPart<M, K>(k, static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x));
}
struct ExcludedWork // small work for the launch of the bonded terms, see moreKernel in orion_v79_loop.cuh
{
    ExcludedArgs k{};
    int          n = 0;

    __host__ __device__ int         blocks() const { return n; }
    __host__ __device__ std::size_t shared() const { return 0; }
    __device__ __forceinline__ void run(int b) const { excludedPart<Force, Ewald>(k, b * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)); }
};
// Charges without a mesh: the forces of the excluded pairs and, if there are few charges, of all others as small work for the launch of the bonded terms, on steps
// without virial and energies. The same bits as from launches of their own. A piece takes kPiece threads, which add to f with atomics and never wait for each other, so
// blocks of any size can hold pieces: run(piece, thread of the piece). The beads have written their forces before, or f is an array of zeros.
constexpr int kPiece = 128;
struct ChargeWork
{
    DirectArgs   d{};
    ExcludedArgs x{};
    int          perRow = 1, all = 0, excluded = 0; // pieces for a row of 32 charges: 1, 2, 4 or 8; for all rows, 0 if the charges have lists; for the excluded pairs

    __host__ __device__ int         blocks() const { return all + excluded; }
    __host__ __device__ std::size_t shared() const { return 0; }
    __device__ __forceinline__ void run(int piece) const { run(piece, static_cast<int>(threadIdx.x)); } // in a block of kPiece threads
    __device__ __forceinline__ void run(const int piece, const int thread) const
    {
        if (piece >= all) return excludedPart<Force, Field>(x, (piece - all) * kPiece + thread);
        const int lane = thread & 31, row = piece / perRow, i = row * 32 + lane;
        if (i >= d.n) return;
        const DirectPoint<Field> s(d, row, i);
        Sums<Force>              q;
        Vec                      r{ 0.0f, 0.0f, 0.0f };
        const int                each = kRanges / (kPiece / 32 * perRow), first = ((piece - row * perRow) * (kPiece / 32) + (thread >> 5)) * each; // ranges of this warp
#pragma unroll 1
        for (int o = first; o < first + each; ++o)
        {
            const Vec f = directRange<Force, Field>(d, s, lane, o, q);
            r.x += f.x, r.y += f.y, r.z += f.z;
        }
        float4* to = d.of.f + s.me;
        atomicAdd(&to->x, r.x), atomicAdd(&to->y, r.y), atomicAdd(&to->z, r.z);
        if (!(fabsf(r.x + r.y + r.z) < 3.0e38f)) atomicOr(d.of.flags, static_cast<uint32_t>(kNonFinite));
    }
};
// All pair forces in one launch, on steps without virial and energies: behind the blocks of a guest those of the beads, which take the longest, then those of the charges.
// Everybody adds with atomics, so f holds forces of this step or zeros (State::clear). Args: from lists, DirectArgs: all pairs.
struct FieldGuest // charges without a mesh: their excluded pairs, a few short blocks
{
    ExcludedArgs k{};
    int          n = 0, others = 0; // blocks: these, and those of the pairs, which come first

    __host__ __device__ int         blocks() const { return n; }
    __host__ __device__ std::size_t shared() const { return 0; }
    __device__ __forceinline__ int  place() const
    {
        const int b = static_cast<int>(blockIdx.x);
        if (b < others) return b;
        excludedPart<Force, Field>(k, (b - others) * kThreads + static_cast<int>(threadIdx.x));
        return -1;
    }
};
template<int K>
__device__ __forceinline__ void besideBlock(const Args& k, int b)
{
    pairBlock<Force, K, kThreads, true>(k, b);
}
template<int K>
__device__ __forceinline__ void besideBlock(const DividedArgs& a, int b)
{
    const Division::Share s = a.d.share(b, a.k.nBricks);
    pairBlock<Force, K, kThreads, true, true>(a.k, s.brick, s.one, s.of);
}
template<int K>
__device__ __forceinline__ void besideBlock(const DirectArgs& d, int b)
{
    directBlock<Force, K, true>(d, b);
}
template<int K, int KQ, class Beads, class Charges, class Guest>
__global__ void __launch_bounds__(kThreads, 1) togetherKernel(const Beads beads, const Charges charges, const int nBeads, const Guest guest)
{
    const int b = guest.place();
    if (b < 0) return;
    if (b < nBeads) besideBlock<K>(beads, b);
    else besideBlock<KQ>(charges, b - nBeads);
}
using ExcludedPtr = void (*)(const ExcludedArgs);
inline ExcludedPtr excludedFor(int kind, int mode)
{
    static const ExcludedPtr table[2][kModes] = { { excludedKernel<Force, Field>, excludedKernel<Planar, Field>, excludedKernel<Virial, Field>, excludedKernel<Energy, Field> },
                                                  { excludedKernel<Force, Ewald>, excludedKernel<Planar, Ewald>, excludedKernel<Virial, Ewald>, excludedKernel<Energy, Ewald> } };
    return table[kind == Ewald][mode];
}
} // namespace nb
} // namespace v79
} // namespace gmx5x
#endif // GMX5X_ATLAS_V79_NB_CUH
