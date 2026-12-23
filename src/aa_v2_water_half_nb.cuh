// AA-V2 water-water forces from the brick half list of aa_v2_shd_list.cuh (ATLAS).
//
// One block works on one brick. It keeps the waters that the brick sees in shared memory, already in the periodic image in which they are
// near the brick, so no pair needs a minimum image. A thread takes one column at a time: a water i with up to 16 partners. Forces on i stay
// in registers, those on the partners go to shared memory as integers, because only integer additions are native there (a float atomicAdd in
// shared memory is a compare-and-swap loop). The sums are therefore exact and do not depend on the order of the threads. At the end each
// water of the brick gets one float atomicAdd per component; 32 threads take the words of 8 waters in a row, so that few requests go out.
//
// The Ewald terms come from the polynomials of the list workspace (kShdFit), with 1/r from the hardware as in rsqrtf: over all distances the
// force differs from FP64 by at most 9e-7 of 1/r^2, rms 1.4e-7, no more than with the tables. Half of the pairs of waters are so far apart that
// shorter polynomials give the whole force, without 1/r (AaShdKind, AaShdSmoothFit). With energies all pairs go the long way.
//
// Unit of the integers: 2^-14 kJ/mol/nm, so a sum may reach 131072 kJ/mol/nm. Oxygens closer than kShdNear, as in a start structure before
// its minimization, would come near that: the force of such a pair goes to global memory as a float, and so does a large sum on i. Forces
// of that size without such oxygens (hydrogens on top of each other), or forces that are not finite, set kFlagNonFinite.
//
// Virial: all pairs of a brick use the same shifted positions, so the sum of (xi - xj) F over its pairs is the sum of x F over its waters. It
// is taken once at the end and costs the pair loop nothing. Energies and virial are summed in pairs of floats; FP64, slow on most cards, only
// adds the sums of the warps.
#ifndef GMX5X_AA_V2_WATER_HALF_NB_CUH
#define GMX5X_AA_V2_WATER_HALF_NB_CUH

#include "aa_types.cuh"
#include "aa_v2_shd_list.cuh"
#include "aa_water_nb.cuh"

#include <stdexcept>
#include <type_traits>

namespace gmx5x
{
namespace aa
{

#ifdef __CUDACC__

constexpr float kShdForceUnit  = 1.0f / kShdForceScale;
constexpr float kShdForceLimit = 32768.0f * kShdForceScale;
constexpr float kShdNear       = 0.21f; // nm; two oxygens at this distance repel each other with 19000 kJ/mol/nm

enum AaShdEwald : int
{
    kShdDirect = 0, // erfc itself
    kShdTable  = 1, // LUT1536F2 in shared memory
    kShdPoly   = 2, // the polynomial of the caller, with a square root
    kShdFit    = 3, // AaShdFit
};

// Most threads of a block. 1024 fill a multiprocessor and leave 64 registers for each of them; a kernel within these bounds also runs with 512 threads,
// two bricks at a time (aaShdThreads). With energies, or in the slower modes, a thread needs more registers than that.
template<bool EV, int Mode>
constexpr int kShdMostThreads = !EV && Mode == kShdFit ? 1024 : 512;

// Constants of the pair loop; charges and LJ constants times kShdForceScale (a power of two: no rounding).
struct AaShdPairConst
{
    float         rc2, qOO, qOH, qHH;
    float         lj12, lj6;          // 12 * c12, 6 * c6
    float         swA, swB, rSwitch;  // force switch: (swA + swB * d) * d^2 / r with d = r - rSwitch, 0 below it
    float         c12, c6, enA, enB, enC; // energy: c12 / r^12 - c6 / r^6 - (enA + enB * d) * d^3 - enC, not scaled
    float         lutScale;
    AaEwaldPoly13  poly;
    AaShdFit       fit;
    AaShdSmoothFit smooth;
};

inline AaShdPairConst aaShdPairConst(const AaPhysicsParams& p, const AaEwaldPoly13* poly, const AaShdFit& fit, const AaShdSmoothFit& smooth)
{
    AaShdPairConst c{};
    const double   s = kShdForceScale;
    c.rc2 = p.rc2;
    c.qOO = p.fcQOO * kShdForceScale, c.qOH = p.fcQOH * kShdForceScale, c.qHH = p.fcQHH * kShdForceScale;
    c.lj12 = float(12.0 * p.c12OO * s), c.lj6 = float(6.0 * p.c6OO * s);
    c.rSwitch = p.useForceSwitch ? p.rvdwSwitch : p.rc;
    if (p.useForceSwitch)
    {
        c.swA = float((double(p.c12OO) * p.fsA12 - double(p.c6OO) * p.fsA6) * s);
        c.swB = float((double(p.c12OO) * p.fsB12 - double(p.c6OO) * p.fsB6) * s);
        c.enA = float((double(p.c12OO) * p.fsA12 - double(p.c6OO) * p.fsA6) / 3.0);
        c.enB = float((double(p.c12OO) * p.fsB12 - double(p.c6OO) * p.fsB6) / 4.0);
    }
    c.c12 = p.c12OO, c.c6 = p.c6OO, c.enC = float(double(p.c12OO) * p.fsC12 - double(p.c6OO) * p.fsC6);
    c.lutScale = float(kEwaldLutN) / p.rc2;
    if (poly) c.poly = *poly;
    c.fit = fit, c.smooth = smooth;
    return c;
}

// Sum of many floats: lo collects what the rounding of hi loses.
struct AaShdSum
{
    float hi, lo;
};

AA_D void aaShdAdd(AaShdSum& s, float x)
{
    const float a = s.hi + x, b = a - s.hi;
    s.lo += (s.hi - (a - b)) + (x - b);
    s.hi = a;
}

AA_D void aaShdAddProduct(AaShdSum& s, float x, float y)
{
    const float a = __fmul_rn(x, y); // not to be fused with the addition
    s.lo += fmaf(x, y, -a);
    aaShdAdd(s, a);
}

// Adds x F of one water: positions x from an origin near the brick, forces f in integer units.
AA_D void aaShdAddVirial(AaShdSum* vir, const float3& origin, const float (&x)[9], const float (&f)[9])
{
#pragma unroll
    for (int a = 0; a < 9; a += 3)
    {
        const float dx = x[a] - origin.x, dy = x[a + 1] - origin.y, dz = x[a + 2] - origin.z;
        aaShdAddProduct(vir[0], dx, f[a]), aaShdAddProduct(vir[1], dy, f[a + 1]), aaShdAddProduct(vir[2], dz, f[a + 2]);
        aaShdAddProduct(vir[3], dx, f[a + 1]), aaShdAddProduct(vir[4], dx, f[a + 2]), aaShdAddProduct(vir[5], dy, f[a + 2]);
    }
}

// Takes the Ewald sum between the atoms of one water out again. Returns false if a force is not finite.
template<bool EV>
AA_D bool aaShdExclusions(const AaPhysicsParams& p, const float (&x)[9], float (&f)[9], AaShdSum& energy)
{
    float most = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k)
    {
        const int   a = k == 2 ? 3 : 0, b = k == 0 ? 3 : 6;
        const float dx = x[a] - x[b], dy = x[a + 1] - x[b + 1], dz = x[a + 2] - x[b + 2], r2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx)), q = k == 2 ? p.fcQHH : p.fcQOH;
        float       e = 0.0f;
        const float s = q * aaEwaldExclKernel<EV>(r2, aaRsqrtf(r2), p.ewaldBeta, p.ewaldBeta2, p.ewaldBeta3, e);
        f[a] = fmaf(s, dx, f[a]), f[a + 1] = fmaf(s, dy, f[a + 1]), f[a + 2] = fmaf(s, dz, f[a + 2]);
        f[b] = fmaf(-s, dx, f[b]), f[b + 1] = fmaf(-s, dy, f[b + 1]), f[b + 2] = fmaf(-s, dz, f[b + 2]);
        most += fabsf(s) * (fabsf(dx) + fabsf(dy) + fabsf(dz));
        if (EV) aaShdAdd(energy, q * e);
    }
    return most < 1.0e30f;
}

// 1/r as from rsqrtf, but numbers below 1.2e-38 count as 0: no two atoms are that near.
AA_D float aaShdRsqrt(float x)
{
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

AA_D float aaShdPolynomial(const float (&c)[kShdDegree + 1], float t)
{
    float h = c[kShdDegree];
#pragma unroll
    for (int k = kShdDegree - 1; k >= 0; --k) h = fmaf(h, t, c[k]);
    return h;
}

// Pairs of one water i (positions x, forces f in integer units) with water j. The forces on j come back in g with the opposite sign.
// Returns whether the oxygens are nearer than kShdNear. eLj and eCoul: energies.
template<bool EV, int Mode>
AA_D bool aaShdPair(const AaShdPairConst& c, const AaPhysicsParams& p, const float2* __restrict__ s_g, const float (&x)[9], const float (&y)[9], float (&f)[9], float (&g)[9], float& eLj, float& eCoul)
{
    bool near = false;
#pragma unroll
    for (int a = 0; a < 3; ++a)
    {
#pragma unroll
        for (int b = 0; b < 3; ++b)
        {
            const float dx = x[3 * a] - y[3 * b], dy = x[3 * a + 1] - y[3 * b + 1], dz = x[3 * a + 2] - y[3 * b + 2];
            const float r2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
            const float ri = Mode == kShdFit ? aaShdRsqrt(r2) : aaRsqrtf(r2);
            const float t  = fmaf(r2, c.fit.scale, -1.0f);
            const float q  = a + b == 0 ? c.qOO : (a == 0 || b == 0) ? c.qOH : c.qHH;
            const bool  in = r2 < c.rc2;
            float       e  = 0.0f, s;
            if (Mode == kShdFit) s = fmaf(ri, ri * ri, -aaShdPolynomial(c.fit.force, t));
            else if (Mode == kShdTable) s = aaEwaldDirectForceLut1536F2(r2, ri, c.lutScale, s_g);
            else if (Mode == kShdPoly) s = aaEwaldDirectForcePoly13(r2, ri, c.poly);
            else s = aaEwaldDirectKernel<false>(r2, ri, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, e);
            s *= q;
            if (a + b == 0)
            {
                near            = r2 < kShdNear * kShdNear;
                const float ri2 = ri * ri, ri6 = ri2 * ri2 * ri2;
                const float d   = fmaxf(r2 * ri - c.rSwitch, 0.0f);
                s += fmaf(fmaf(c.lj12, ri6, -c.lj6), ri6 * ri2, fmaf(c.swB, d, c.swA) * (d * d * ri));
                if (EV) eLj += in ? fmaf(fmaf(c.c12, ri6, -c.c6), ri6, -fmaf(fmaf(c.enB, d, c.enA), d * d * d, c.enC)) : 0.0f;
            }
            s = in ? s : 0.0f;
            f[3 * a]     = fmaf(s, dx, f[3 * a]);
            f[3 * a + 1] = fmaf(s, dy, f[3 * a + 1]);
            f[3 * a + 2] = fmaf(s, dz, f[3 * a + 2]);
            g[3 * b]     = fmaf(s, dx, g[3 * b]);
            g[3 * b + 1] = fmaf(s, dy, g[3 * b + 1]);
            g[3 * b + 2] = fmaf(s, dz, g[3 * b + 2]);
            if (EV)
            {
                if (Mode == kShdDirect) (void)aaEwaldDirectKernel<true>(r2, ri, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, e);
                else e = ri - aaShdPolynomial(c.fit.energy, t) - p.ewaldShift;
                eCoul = fmaf(q * kShdForceUnit, in ? e : 0.0f, eCoul);
            }
        }
    }
    return near;
}

template<int Degree>
AA_D float aaShdSmoothForce(const AaShdSmooth<Degree>& c, float dx, float dy, float dz)
{
    const float u = fmaf(dz, dz, fmaf(dy, dy, fmaf(dx, dx, -c.at)));
    float       h = c.c[Degree];
#pragma unroll
    for (int k = Degree - 1; k >= 0; --k) h = fmaf(h, u, c.c[k]);
    return u < c.most ? h : 0.0f;
}

// The same as aaShdPair for middle and far pairs.
template<int Kind>
AA_D void aaShdSmoothPair(const AaShdSmoothFit& c, const float (&x)[9], const float (&y)[9], float (&f)[9], float (&g)[9])
{
    constexpr int from = Kind == kShdFarPair ? 1 : 0;
#pragma unroll
    for (int a = from; a < 3; ++a)
    {
#pragma unroll
        for (int b = from; b < 3; ++b)
        {
            const float dx = x[3 * a] - y[3 * b], dy = x[3 * a + 1] - y[3 * b + 1], dz = x[3 * a + 2] - y[3 * b + 2];
            const float s  = Kind == kShdFarPair ? aaShdSmoothForce(c.far, dx, dy, dz) : a + b == 0 ? aaShdSmoothForce(c.oo, dx, dy, dz) : (a == 0 || b == 0) ? aaShdSmoothForce(c.oh, dx, dy, dz) : aaShdSmoothForce(c.hh, dx, dy, dz);
            f[3 * a]     = fmaf(s, dx, f[3 * a]);
            f[3 * a + 1] = fmaf(s, dy, f[3 * a + 1]);
            f[3 * a + 2] = fmaf(s, dz, f[3 * a + 2]);
            g[3 * b]     = fmaf(s, dx, g[3 * b]);
            g[3 * b + 1] = fmaf(s, dy, g[3 * b + 1]);
            g[3 * b + 2] = fmaf(s, dz, g[3 * b + 2]);
        }
    }
}

// Adds f, in integer units, to the forces of water w in global memory.
AA_D void aaShdAddForce(const AaWaterArrays& W, uint32_t w, const float (&f)[9])
{
    atomicAdd(&W.fNbO[w].x, f[0] * kShdForceUnit), atomicAdd(&W.fNbO[w].y, f[1] * kShdForceUnit), atomicAdd(&W.fNbO[w].z, f[2] * kShdForceUnit);
    atomicAdd(&W.fNbH1[w].x, f[3] * kShdForceUnit), atomicAdd(&W.fNbH1[w].y, f[4] * kShdForceUnit), atomicAdd(&W.fNbH1[w].z, f[5] * kShdForceUnit);
    atomicAdd(&W.fNbH2[w].x, f[6] * kShdForceUnit), atomicAdd(&W.fNbH2[w].y, f[7] * kShdForceUnit), atomicAdd(&W.fNbH2[w].z, f[8] * kShdForceUnit);
}

template<bool EV, int Mode, int Cap>
struct AaShdForceMem
{
    float4 a[Cap], b[Cap]; // O.x O.y O.z H1.x and H1.y H1.z H2.x H2.y
    float2 g[Mode == kShdTable ? kEwaldLutSize : 1];
    AaShdSum e[9][EV ? kShdMostThreads<EV, Mode> / 32 : 1];
    float  c[Cap];         // H2.z
    int    f[Cap][9];
    int    next;
};

template<bool EV, int Mode, int Cap>
__global__ void __launch_bounds__((kShdMostThreads<EV, Mode>), 1) aaShdWaterHalfKernel(AaWaterArrays W, AaShdView v, const AaBoxState* __restrict__ d_box, AaShdPairConst c, AaPhysicsParams p, AaAccumulators* __restrict__ d_acc, const float2* __restrict__ d_g2)
{
    using Mem = AaShdForceMem<EV, Mode, Cap>;
    Mem&      mem = *reinterpret_cast<Mem*>(aaShdMem);
    float4(&s_a)[Cap] = mem.a, (&s_b)[Cap] = mem.b;
    float(&s_c)[Cap] = mem.c;
    int(&s_f)[Cap][9] = mem.f;
    float2* const s_g = mem.g;
    const int             t = threadIdx.x, T = blockDim.x, lane = t & 31;
    const int             brick = blockIdx.x;
    const AaBoxState      b = *d_box;
    const int2            size = {v.inner[brick].x, v.inner[brick].w}; // waters: all, those of the brick itself
    const uint32_t* const active = v.active + size_t(brick) * v.capActive;

    if (t == 0) mem.next = 0;
    if (Mode == kShdTable)
    {
        for (int k = t; k < kEwaldLutSize; k += T) s_g[k] = d_g2[k];
    }
    for (int s = t; s < size.x; s += T)
    {
        const uint32_t slot = active[s], w = slot & kShdWaterMask;
        const float3   k = aaShdShift(slot, b);
        const float4   o = W.wO[w], h1 = W.wH1[w], h2 = W.wH2[w];
        s_a[s] = make_float4(o.x + k.x, o.y + k.y, o.z + k.z, h1.x + k.x);
        s_b[s] = make_float4(h1.y + k.y, h1.z + k.z, h2.x + k.x, h2.y + k.y);
        s_c[s] = h2.z + k.z;
#pragma unroll
        for (int q = 0; q < 9; ++q) s_f[s][q] = 0;
    }
    __syncthreads();

    AaShdSum     sum[9] = {}; // LJ, Coulomb, exclusions, x F
    bool         bad    = false;
    const float3 origin = size.x > 0 ? make_float3(s_a[0].x, s_a[0].y, s_a[0].z) : make_float3(0.0f, 0.0f, 0.0f);
    // Eight partners of the 32 columns of a chunk: the first eight, or the others.
    const auto work = [&](auto kind, int chunk, int half) {
        constexpr int  Kind = decltype(kind)::value, from = Kind == kShdFarPair ? 3 : 0;
        const uint32_t h    = v.head[size_t(brick) * v.capCols + (chunk * 32 + lane)];
        const int      i = int(h & 0xffffu), n = min(int(h >> 16) - half, 8);
        uint4          js   = v.cols[size_t(brick) * 2u * v.capCols + (chunk * 64 + half * 4 + lane)];
        const float4   ia = s_a[i], ib = s_b[i];
        const float    x[9] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w, s_c[i]};
        float          f[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float          eLj = 0.0f, eCoul = 0.0f; // of one column
        bool           near = false;
        for (int k = 0; __any_sync(0xffffffffu, k < n); k += 2)
        {
            const uint32_t two = js.x;
            js.x = js.y, js.y = js.z, js.z = js.w;
#pragma unroll
            for (int q = 0; q < 2; ++q)
            {
                if (k + q >= n) continue;
                const int    j  = int(q ? two >> 16 : two & 0xffffu);
                const float4 ja = s_a[j], jb = s_b[j];
                const float  y[9] = {ja.x, ja.y, ja.z, ja.w, jb.x, jb.y, jb.z, jb.w, s_c[j]};
                float        g[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (Kind != kShdNearPair) aaShdSmoothPair<Kind>(c.smooth, x, y, f, g);
                else if (aaShdPair<EV, Mode>(c, p, s_g, x, y, f, g, eLj, eCoul))
                {
                    near = true;
#pragma unroll
                    for (int d = 0; d < 9; ++d) g[d] = -g[d];
                    aaShdAddForce(W, active[j] & kShdWaterMask, g);
                    if (EV) aaShdAddVirial(sum + 3, origin, y, g);
                    continue;
                }
#pragma unroll
                for (int d = from; d < 9; ++d) atomicAdd(&s_f[j][d], __float2int_rn(-g[d]));
            }
        }
        if (n <= 0) return;
        bool fits = true, finite = true;
        if (Kind == kShdNearPair) // the forces of the others are small
        {
#pragma unroll
            for (int q = 0; q < 9; ++q) fits = fits && fabsf(f[q]) < kShdForceLimit;
        }
        if (fits)
        {
#pragma unroll
            for (int q = from; q < 9; ++q) atomicAdd(&s_f[i][q], __float2int_rn(f[q]));
        }
        else
        {
            for (int q = 0; q < 9; ++q) finite = finite && fabsf(f[q]) < 1.0e30f;
            bad = bad || !near || !finite;
            aaShdAddForce(W, active[i] & kShdWaterMask, f);
            if (EV) aaShdAddVirial(sum + 3, origin, x, f);
        }
        if (EV) aaShdAdd(sum[0], eLj), aaShdAdd(sum[1], eCoul);
    };
    // The warps take turns: first the waters of this brick themselves, then its pairs, the kinds that take less time later, so that all warps are
    // through at about the same moment.
    // For each kind: chunks | chunks with more than 8 rows << 16; in few registers, because 1024 threads have only 64 each.
    const int4     two    = v.parts[2 * brick], one = v.parts[2 * brick + 1];
    const uint32_t part0 = uint32_t(two.x | two.y << 16), part1 = uint32_t(two.z | two.w << 16), part2 = uint32_t(one.x | one.y << 16);
    for (;;)
    {
        int u = 0;
        if (lane == 0) u = atomicAdd(&mem.next, 1);
        u = __shfl_sync(0xffffffffu, u, 0);
        if (u * 32 < size.y)
        {
            const int s = u * 32 + lane;
            if (s >= size.y) continue;
            const float4 a = s_a[s], d = s_b[s];
            const float  x[9] = {a.x, a.y, a.z, a.w, d.x, d.y, d.z, d.w, s_c[s]};
            float        f[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            // a water without a finite position has no pairs, because no distance to it is below a cutoff: it shows here
            bad = !aaShdExclusions<EV>(p, x, f, sum[2]) || bad;
#pragma unroll
            for (int q = 0; q < 9; ++q) atomicAdd(&s_f[s][q], __float2int_rn(f[q] * kShdForceScale));
            continue;
        }
        u -= (size.y + 31) >> 5;
        // of each kind the second halves of the long chunks, then the first halves of all
        int      kind = 0, before = 0;
        uint32_t part = part0;
        if (const int n = int((part & 0xffffu) + (part >> 16)); u >= n) u -= n, before += int(part & 0xffffu), part = part1, kind = 1;
        if (const int n = int((part & 0xffffu) + (part >> 16)); kind == 1 && u >= n) u -= n, before += int(part & 0xffffu), part = part2, kind = 2;
        if (u >= int((part & 0xffffu) + (part >> 16))) break;
        const int half = u < int(part >> 16) ? 8 : 0, chunk = before + u - (half ? 0 : int(part >> 16));
        if (EV || Mode != kShdFit || kind == 0) work(std::integral_constant<int, kShdNearPair>{}, chunk, half);
        else if (kind == 1) work(std::integral_constant<int, kShdMiddlePair>{}, chunk, half);
        else work(std::integral_constant<int, kShdFarPair>{}, chunk, half);
    }
    __syncthreads();
    if (EV)
    {
        for (int s = t; s < size.x; s += T)
        {
            const float4 a = s_a[s], d = s_b[s];
            const float  x[9] = {a.x, a.y, a.z, a.w, d.x, d.y, d.z, d.w, s_c[s]};
            float        f[9];
#pragma unroll
            for (int q = 0; q < 9; ++q) f[q] = float(s_f[s][q]);
            aaShdAddVirial(sum + 3, origin, x, f);
        }
    }
    if ((t & 3) < 3)
    {
        for (int s = t >> 2, d = t & 3; s < size.x; s += T >> 2)
        {
            const uint32_t w = active[s] & kShdWaterMask;
            atomicAdd(&W.fNbO[w].x + d, float(s_f[s][d]) * kShdForceUnit);
            atomicAdd(&W.fNbH1[w].x + d, float(s_f[s][3 + d]) * kShdForceUnit);
            atomicAdd(&W.fNbH2[w].x + d, float(s_f[s][6 + d]) * kShdForceUnit);
        }
    }
    if (__any_sync(0xffffffffu, bad) && lane == 0) atomicOr(&d_acc->overflowFlags, int(kFlagNonFinite));

    if constexpr (EV)
    {
#pragma unroll
        for (int q = 0; q < 9; ++q)
        {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                const float hi = __shfl_xor_sync(0xffffffffu, sum[q].hi, o), lo = __shfl_xor_sync(0xffffffffu, sum[q].lo, o);
                aaShdAdd(sum[q], hi), sum[q].lo += lo;
            }
            if (lane == 0) mem.e[q][t >> 5] = sum[q];
        }
        __syncthreads();
        if (t < 9)
        {
            double all = 0.0;
            for (int q = 0; q < (T >> 5); ++q) all += double(mem.e[t][q].hi) + double(mem.e[t][q].lo);
            if (t > 2) all *= -0.5 * double(kShdForceUnit);
            double* const to = t == 0 ? &d_acc->energy[kEnerLjSr] : t == 1 ? &d_acc->energy[kEnerCoulSr] : t == 2 ? &d_acc->energy[kEnerCoulExcl] : &d_acc->virialForce[t - 3];
            aaAtomicAddDouble(to, all);
            if (!(fabs(all) < 1.0e30)) atomicOr(&d_acc->overflowFlags, int(kFlagNonFinite));
        }
        // once per step, as the other water kernels do: self energy, and the background of a net charge
        if (t == 0 && blockIdx.x == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulSelf], p.ewaldSelfEnergy);
            if (fabsf(p.totalCharge) > 1.0e-4f)
            {
                const double q = double(p.totalCharge), u = -0.5 * double(p.fc) * kPi * q * q / (double(b.volume) * double(p.ewaldBeta2));
                aaAtomicAddDouble(&d_acc->energy[kEnerCoulBackground], u);
                for (int d = 0; d < 3; ++d) aaAtomicAddDouble(&d_acc->virialPme[d], -u / double(b.volume));
            }
        }
    }
}

template<bool EV, int Mode, int Cap>
inline void aaShdLaunchNb(AaWaterArrays W, const AaBoxState* d_box, const AaShdListWorkspace& sws, const AaPhysicsParams& p, const AaShdPairConst& c, AaAccumulators* d_acc, cudaStream_t stream, const float2* d_g2)
{
    constexpr size_t bytes = sizeof(AaShdForceMem<EV, Mode, Cap>);
    static_assert(Cap <= kShdActiveSmall ? bytes <= 65536 : bytes <= kShdLargeBytes, "the grid was chosen for less shared memory");
    // once per process and kernel: more shared memory than a kernel gets by itself
    static const bool ready = cudaFuncSetAttribute(aaShdWaterHalfKernel<EV, Mode, Cap>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) == cudaSuccess;
    if (!ready) throw std::runtime_error("AA-V2 water half list: the shared memory of this card is too small");
    aaShdWaterHalfKernel<EV, Mode, Cap><<<sws.nBricks, std::min(kShdMostThreads<EV, Mode>, aaShdThreads(sws, bytes)), bytes, stream>>>(W, sws.impl->v, d_box, c, p, d_acc, d_g2);
}

// Adds the short-range forces between waters and the Ewald corrections inside them to W.fNb*, which must be zero before (by the caller, or
// here with zeroWaterNbBuffers). With calcEV also energies and virial. The tables only say which way to go; whatever they hold, the kernel uses
// what allocateShdListWorkspace made for the same beta and rc: d_ewaldC64 or d_ewaldG2 (the default of the engine) the polynomials of AaShdFit,
// d_ewaldG the table LUT1536F2. ewaldPoly takes the polynomial of the caller, and nothing at all, as with EwaldForceMode::Direct, erfc itself.
inline void launchShdWaterHalfNb(AaWaterArrays W, const AaBoxState* d_box, const AaShdListWorkspace& sws, bool calcEV, const AaPhysicsParams& params, AaAccumulators* d_acc, cudaStream_t stream, bool zeroWaterNbBuffers = true, const float* d_ewaldG = nullptr, const AaEwaldPoly13* ewaldPoly = nullptr, const float2* d_ewaldG2 = nullptr, const float4* d_ewaldC64 = nullptr)
{
    if (W.nWaters <= 0 || !sws.impl) return;
    if (zeroWaterNbBuffers)
    {
        for (float4* f : {W.fNbO, W.fNbH1, W.fNbH2}) cudaMemsetAsync(f, 0, size_t(W.nWaters) * sizeof(float4), stream);
    }
    const bool fit = d_ewaldG2 || d_ewaldC64, table = !fit && !ewaldPoly && d_ewaldG;
    const AaPhysicsParams& q = sws.impl->params;
    if (params.ewaldBeta != q.ewaldBeta || params.rc != q.rc || params.fcQOO != q.fcQOO || params.fcQOH != q.fcQOH || params.fcQHH != q.fcQHH || params.c6OO != q.c6OO || params.c12OO != q.c12OO
        || params.useForceSwitch != q.useForceSwitch || params.rvdwSwitch != q.rvdwSwitch)
    {
        throw std::runtime_error("AA-V2 water half list: the forces between waters are not those the lists were made for");
    }
    const float2* const  d_table = sws.impl->ewald;
    const AaShdPairConst c = aaShdPairConst(params, ewaldPoly, sws.impl->fit, sws.impl->smooth);
    const auto           go = [&](auto mode) {
        constexpr int Mode = decltype(mode)::value;
        const bool    small = sws.impl->v.capActive <= kShdActiveSmall;
        if (calcEV && small) aaShdLaunchNb<true, Mode, kShdActiveSmall>(W, d_box, sws, params, c, d_acc, stream, d_table);
        else if (calcEV) aaShdLaunchNb<true, Mode, kShdActiveLarge>(W, d_box, sws, params, c, d_acc, stream, d_table);
        else if (small) aaShdLaunchNb<false, Mode, kShdActiveSmall>(W, d_box, sws, params, c, d_acc, stream, d_table);
        else aaShdLaunchNb<false, Mode, kShdActiveLarge>(W, d_box, sws, params, c, d_acc, stream, d_table);
    };
    if (fit) go(std::integral_constant<int, kShdFit>{});
    else if (table) go(std::integral_constant<int, kShdTable>{});
    else if (ewaldPoly) go(std::integral_constant<int, kShdPoly>{});
    else go(std::integral_constant<int, kShdDirect>{});
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V2_WATER_HALF_NB_CUH
