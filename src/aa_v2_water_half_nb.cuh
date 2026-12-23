// AA-V2 water-water forces from the brick half list of aa_v2_shd_list.cuh (ATLAS).
//
// One block works on one brick. It keeps the waters that the brick sees in shared memory, already in the periodic image in which they are
// near the brick, so no pair needs a minimum image. A thread takes one column at a time: a water i with up to 16 partners. Forces on i stay
// in registers, those on the partners go to shared memory as integers, because only integer additions are native there (a float atomicAdd in
// shared memory is a compare-and-swap loop). The sums are therefore exact and do not depend on the order of the threads. At the end each
// water of the brick gets one float atomicAdd per component.
//
// Unit of the integers: 2^-14 kJ/mol/nm, so a sum may reach 131072 kJ/mol/nm. Oxygens closer than kShdNear, as in a start structure before
// its minimization, would come near that: the force of such a pair goes to global memory as a float, and so does a large sum on i. Forces
// of that size without such oxygens (hydrogens on top of each other), or forces that are not finite, set kFlagNonFinite.
//
// Virial: all pairs of a brick use the same shifted positions, so the sum of (xi - xj) F over its pairs is the sum of x F over its waters. It
// is taken once at the end, in FP64, and costs the pair loop nothing.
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

constexpr float kShdForceScale = 16384.0f;
constexpr float kShdForceUnit  = 1.0f / kShdForceScale;
constexpr float kShdForceLimit = 32768.0f * kShdForceScale;
constexpr float kShdNear       = 0.21f; // nm; two oxygens at this distance repel each other with 19000 kJ/mol/nm

enum AaShdEwald : int
{
    kShdDirect = 0,
    kShdTable  = 1,
    kShdPoly   = 2,
};

// Constants of the pair loop; charges and LJ constants times kShdForceScale (a power of two: no rounding).
struct AaShdPairConst
{
    float         rc2, qOO, qOH, qHH;
    float         lj12, lj6;          // 12 * c12, 6 * c6
    float         swA, swB, rSwitch;  // force switch: (swA + swB * s) * s^2 / r with s = r - rSwitch
    float         lutScale;
    AaEwaldPoly13 poly;
};

inline AaShdPairConst aaShdPairConst(const AaPhysicsParams& p, const AaEwaldPoly13* poly)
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
    }
    c.lutScale = float(kEwaldLutN) / p.rc2;
    if (poly) c.poly = *poly;
    return c;
}

struct AaShdSums
{
    double lj, coul, excl, vir[6];
};

// Adds the virial -1/2 x F of one water: positions x from an origin near the brick, forces f in integer units.
AA_D void aaShdAddVirial(double (&vir)[6], const float3& origin, const float (&x)[9], const float (&f)[9])
{
    const double h = -0.5 * double(kShdForceUnit);
#pragma unroll
    for (int a = 0; a < 9; a += 3)
    {
        const double dx = double(x[a] - origin.x), dy = double(x[a + 1] - origin.y), dz = double(x[a + 2] - origin.z);
        const double fx = h * double(f[a]), fy = h * double(f[a + 1]), fz = h * double(f[a + 2]);
        vir[0] += dx * fx, vir[1] += dy * fy, vir[2] += dz * fz;
        vir[3] += dx * fy, vir[4] += dx * fz, vir[5] += dy * fz;
    }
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
            const float ri = aaRsqrtf(r2);
            const float q  = a + b == 0 ? c.qOO : (a == 0 || b == 0) ? c.qOH : c.qHH;
            const bool  in = r2 < c.rc2;
            float       e  = 0.0f, s;
            if (Mode == kShdTable) s = aaEwaldDirectForceLut1536F2(r2, ri, c.lutScale, s_g);
            else if (Mode == kShdPoly) s = aaEwaldDirectForcePoly13(r2, ri, c.poly);
            else s = aaEwaldDirectKernel<false>(r2, ri, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, e);
            s *= q;
            if (a + b == 0)
            {
                near            = r2 < kShdNear * kShdNear;
                const float ri2 = ri * ri, ri6 = ri2 * ri2 * ri2;
                const float t   = fmaxf(r2 * ri - c.rSwitch, 0.0f);
                s += fmaf(fmaf(c.lj12, ri6, -c.lj6), ri6 * ri2, fmaf(c.swB, t, c.swA) * (t * t * ri));
            }
            s = in ? s : 0.0f;
            f[3 * a]     = fmaf(s, dx, f[3 * a]);
            f[3 * a + 1] = fmaf(s, dy, f[3 * a + 1]);
            f[3 * a + 2] = fmaf(s, dz, f[3 * a + 2]);
            g[3 * b]     = fmaf(s, dx, g[3 * b]);
            g[3 * b + 1] = fmaf(s, dy, g[3 * b + 1]);
            g[3 * b + 2] = fmaf(s, dz, g[3 * b + 2]);
            if (EV && in)
            {
                (void)aaEwaldDirectKernel<true>(r2, ri, p.ewaldBeta, p.ewaldBeta2, p.twoBetaOverSqrtPi, p.ewaldShift, e);
                eCoul = fmaf(q * kShdForceUnit, e, eCoul);
                if (a + b == 0)
                {
                    float lj = 0.0f;
                    (void)aaForceSwitchLJKernel<true>(r2, ri, p.c6OO, p.c12OO, p, lj);
                    eLj += lj;
                }
            }
        }
    }
    return near;
}

// Adds f, in integer units, to the forces of water w in global memory.
AA_D void aaShdAddForce(const AaWaterArrays& W, uint32_t w, const float (&f)[9])
{
    atomicAdd(&W.fNbO[w].x, f[0] * kShdForceUnit), atomicAdd(&W.fNbO[w].y, f[1] * kShdForceUnit), atomicAdd(&W.fNbO[w].z, f[2] * kShdForceUnit);
    atomicAdd(&W.fNbH1[w].x, f[3] * kShdForceUnit), atomicAdd(&W.fNbH1[w].y, f[4] * kShdForceUnit), atomicAdd(&W.fNbH1[w].z, f[5] * kShdForceUnit);
    atomicAdd(&W.fNbH2[w].x, f[6] * kShdForceUnit), atomicAdd(&W.fNbH2[w].y, f[7] * kShdForceUnit), atomicAdd(&W.fNbH2[w].z, f[8] * kShdForceUnit);
}

template<bool EV, int Mode, int Cap, int Block>
struct AaShdForceMem
{
    float4 a[Cap], b[Cap]; // O.x O.y O.z H1.x and H1.y H1.z H2.x H2.y
    float2 g[Mode == kShdTable ? kEwaldLutSize : 1];
    double e[9][EV ? Block / 32 : 1];
    float  c[Cap];         // H2.z
    int    f[9][Cap];
    int    next;
};

template<bool EV, int Mode, int Cap, int Block>
__global__ void __launch_bounds__(Block) aaShdWaterHalfKernel(AaWaterArrays W, AaShdView v, const AaBoxState* __restrict__ d_box, AaShdPairConst c, AaPhysicsParams p, AaAccumulators* __restrict__ d_acc, const float2* __restrict__ d_g2)
{
    using Mem = AaShdForceMem<EV, Mode, Cap, Block>;
    Mem&      mem = *reinterpret_cast<Mem*>(aaShdMem);
    float4(&s_a)[Cap] = mem.a, (&s_b)[Cap] = mem.b;
    float(&s_c)[Cap] = mem.c;
    int(&s_f)[9][Cap] = mem.f;
    float2* const s_g = mem.g;
    const int             brick = blockIdx.x, t = threadIdx.x, T = blockDim.x, lane = t & 31;
    const AaBoxState      b = *d_box;
    const int4            size = v.inner[brick]; // active slots, columns, pairs, waters of its own
    const uint32_t* const active = v.active + size_t(brick) * v.capActive;
    const uint32_t* const head   = v.head + size_t(brick) * v.capCols;
    const uint4* const    cols   = v.cols + size_t(brick) * 2u * v.capCols;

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
        for (int q = 0; q < 9; ++q) s_f[q][s] = 0;
    }
    __syncthreads();

    AaShdSums    sum{};
    bool         bad    = false;
    const float3 origin = size.x > 0 ? make_float3(s_a[0].x, s_a[0].y, s_a[0].z) : make_float3(0.0f, 0.0f, 0.0f);
    for (;;)
    {
        int chunk = 0;
        if (lane == 0) chunk = atomicAdd(&mem.next, 1);
        chunk = __shfl_sync(0xffffffffu, chunk, 0);
        if (chunk * 32 >= size.y) break;
        const int      col = chunk * 32 + lane;
        const uint32_t h   = col < size.y ? head[col] : 0u;
        const int      i = int(h & 0xffffu), n = int(h >> 16);
        const int      most = __shfl_sync(0xffffffffu, n, 0); // columns are sorted: the first is the longest
        uint4          js = cols[chunk * 64 + lane];
        const float4   ia = s_a[i], ib = s_b[i];
        const float    x[9] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w, s_c[i]};
        float          f[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float          eLj = 0.0f, eCoul = 0.0f; // of one column
        bool           near = false;
        for (int k = 0; k < most; ++k)
        {
            if (k == 8) js = cols[chunk * 64 + 32 + lane];
            const int j = int(js.x & 0xffffu);
            js.x = js.x >> 16 | js.y << 16, js.y = js.y >> 16 | js.z << 16, js.z = js.z >> 16 | js.w << 16, js.w >>= 16;
            if (k < n)
            {
                const float4 ja = s_a[j], jb = s_b[j];
                const float  y[9] = {ja.x, ja.y, ja.z, ja.w, jb.x, jb.y, jb.z, jb.w, s_c[j]};
                float        g[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (aaShdPair<EV, Mode>(c, p, s_g, x, y, f, g, eLj, eCoul))
                {
                    near = true;
#pragma unroll
                    for (int q = 0; q < 9; ++q) g[q] = -g[q];
                    aaShdAddForce(W, active[j] & kShdWaterMask, g);
                    if (EV) aaShdAddVirial(sum.vir, origin, y, g);
                }
                else
                {
#pragma unroll
                    for (int q = 0; q < 9; ++q) atomicAdd(&s_f[q][j], __float2int_rn(-g[q]));
                }
            }
        }
        if (n > 0)
        {
            bool fits = true, finite = true;
#pragma unroll
            for (int q = 0; q < 9; ++q) fits = fits && fabsf(f[q]) < kShdForceLimit;
            if (fits)
            {
#pragma unroll
                for (int q = 0; q < 9; ++q) atomicAdd(&s_f[q][i], __float2int_rn(f[q]));
            }
            else
            {
                for (int q = 0; q < 9; ++q) finite = finite && fabsf(f[q]) < 1.0e30f;
                bad = bad || !near || !finite;
                aaShdAddForce(W, active[i] & kShdWaterMask, f);
                if (EV) aaShdAddVirial(sum.vir, origin, x, f);
            }
        }
        if (EV) sum.lj += double(eLj), sum.coul += double(eCoul);
    }
    __syncthreads();

    for (int s = t; s < size.x; s += T)
    {
        const uint32_t w = active[s] & kShdWaterMask;
        const float4   a = s_a[s], d = s_b[s];
        if (EV)
        {
            const float x[9] = {a.x, a.y, a.z, a.w, d.x, d.y, d.z, d.w, s_c[s]};
            const float f[9] = {float(s_f[0][s]), float(s_f[1][s]), float(s_f[2][s]), float(s_f[3][s]), float(s_f[4][s]), float(s_f[5][s]), float(s_f[6][s]), float(s_f[7][s]), float(s_f[8][s])};
            aaShdAddVirial(sum.vir, origin, x, f);
        }
        float3 fO = make_float3(float(s_f[0][s]) * kShdForceUnit, float(s_f[1][s]) * kShdForceUnit, float(s_f[2][s]) * kShdForceUnit);
        float3 f1 = make_float3(float(s_f[3][s]) * kShdForceUnit, float(s_f[4][s]) * kShdForceUnit, float(s_f[5][s]) * kShdForceUnit);
        float3 f2 = make_float3(float(s_f[6][s]) * kShdForceUnit, float(s_f[7][s]) * kShdForceUnit, float(s_f[8][s]) * kShdForceUnit);
        if (s < size.w)
        {
            aaEvalWaterIntraExcl<EV>(make_float3(a.x, a.y, a.z), make_float3(a.w, d.x, d.y), make_float3(d.z, d.w, s_c[s]), b.box, b.invBox, p, fO, f1, f2, sum.excl, sum.vir);
            // a water without a finite position has no pairs, because no distance to it is below a cutoff: it shows here
            bad = bad || !(fabsf(fO.x) + fabsf(fO.y) + fabsf(fO.z) + fabsf(f1.x) + fabsf(f1.y) + fabsf(f1.z) + fabsf(f2.x) + fabsf(f2.y) + fabsf(f2.z) < 1.0e30f);
        }
        atomicAdd(&W.fNbO[w].x, fO.x), atomicAdd(&W.fNbO[w].y, fO.y), atomicAdd(&W.fNbO[w].z, fO.z);
        atomicAdd(&W.fNbH1[w].x, f1.x), atomicAdd(&W.fNbH1[w].y, f1.y), atomicAdd(&W.fNbH1[w].z, f1.z);
        atomicAdd(&W.fNbH2[w].x, f2.x), atomicAdd(&W.fNbH2[w].y, f2.y), atomicAdd(&W.fNbH2[w].z, f2.z);
    }
    if (__any_sync(0xffffffffu, bad) && lane == 0) atomicOr(&d_acc->overflowFlags, int(kFlagNonFinite));

    if constexpr (EV)
    {
        double            e[9] = {sum.lj, sum.coul, sum.excl, sum.vir[0], sum.vir[1], sum.vir[2], sum.vir[3], sum.vir[4], sum.vir[5]};
        for (int q = 0; q < 9; ++q)
        {
            for (int o = 16; o > 0; o >>= 1) e[q] += __shfl_xor_sync(0xffffffffu, e[q], o);
            if (lane == 0) mem.e[q][t >> 5] = e[q];
        }
        __syncthreads();
        if (t < 9)
        {
            double all = 0.0;
            for (int q = 0; q < (T >> 5); ++q) all += mem.e[t][q];
            double* const to = t == 0 ? &d_acc->energy[kEnerLjSr] : t == 1 ? &d_acc->energy[kEnerCoulSr] : t == 2 ? &d_acc->energy[kEnerCoulExcl] : &d_acc->virialForce[t - 3];
            aaAtomicAddDouble(to, all);
            if (!(fabs(all) < 1.0e30)) atomicOr(&d_acc->overflowFlags, int(kFlagNonFinite));
        }
        // once per step, as the other water kernels do: self energy, and the background of a net charge
        if (t == 0 && brick == 0)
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

template<int Mode, int Cap, int Block>
inline void aaShdLaunchNb(AaWaterArrays W, const AaBoxState* d_box, const AaShdView& v, bool calcEV, const AaPhysicsParams& p, const AaShdPairConst& c, AaAccumulators* d_acc, cudaStream_t stream, const float2* d_g2)
{
    // once per process and kernel: more shared memory than a kernel gets by itself
    static const bool ready = cudaFuncSetAttribute(aaShdWaterHalfKernel<true, Mode, Cap, Block>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(AaShdForceMem<true, Mode, Cap, Block>))) == cudaSuccess
                              && cudaFuncSetAttribute(aaShdWaterHalfKernel<false, Mode, Cap, Block>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(AaShdForceMem<false, Mode, Cap, Block>))) == cudaSuccess;
    if (!ready) throw std::runtime_error("AA-V2 water half list: the shared memory of this card is too small");
    if (calcEV) aaShdWaterHalfKernel<true, Mode, Cap, Block><<<v.nBricks, Block, sizeof(AaShdForceMem<true, Mode, Cap, Block>), stream>>>(W, v, d_box, c, p, d_acc, d_g2);
    else aaShdWaterHalfKernel<false, Mode, Cap, Block><<<v.nBricks, Block, sizeof(AaShdForceMem<false, Mode, Cap, Block>), stream>>>(W, v, d_box, c, p, d_acc, d_g2);
}

// Adds the short-range forces between waters and the Ewald corrections inside them to W.fNb*, which must be zero before (by the caller, or
// here with zeroWaterNbBuffers). With calcEV also energies and virial. ewaldPoly chooses the polynomial, and any of the tables d_ewaldG,
// d_ewaldG2, d_ewaldC64 (the default of the engine) the table of this list, which allocateShdListWorkspace made for the same beta and rc.
// Only without all four, as with EwaldForceMode::Direct, does the kernel use erfc itself.
inline void launchShdWaterHalfNb(AaWaterArrays W, const AaBoxState* d_box, const AaShdListWorkspace& sws, bool calcEV, const AaPhysicsParams& params, AaAccumulators* d_acc, cudaStream_t stream, bool zeroWaterNbBuffers = true, const float* d_ewaldG = nullptr, const AaEwaldPoly13* ewaldPoly = nullptr, const float2* d_ewaldG2 = nullptr, const float4* d_ewaldC64 = nullptr)
{
    if (W.nWaters <= 0 || !sws.impl) return;
    if (zeroWaterNbBuffers)
    {
        for (float4* f : {W.fNbO, W.fNbH1, W.fNbH2}) cudaMemsetAsync(f, 0, size_t(W.nWaters) * sizeof(float4), stream);
    }
    const bool table = d_ewaldG || d_ewaldG2 || d_ewaldC64;
    if (table && (params.ewaldBeta != sws.impl->beta || params.rc != sws.impl->rc)) throw std::runtime_error("AA-V2 water half list: beta or rc differ from those of the table");
    const float2* const  d_table = sws.impl->ewald;
    const AaShdView&     v       = sws.impl->v;
    const AaShdPairConst c = aaShdPairConst(params, ewaldPoly);
    const auto           go = [&](auto mode) {
        constexpr int Mode = decltype(mode)::value;
        if (v.capActive <= kShdActiveSmall) aaShdLaunchNb<Mode, kShdActiveSmall, 256>(W, d_box, v, calcEV, params, c, d_acc, stream, d_table);
        else aaShdLaunchNb<Mode, kShdActiveLarge, 512>(W, d_box, v, calcEV, params, c, d_acc, stream, d_table);
    };
    if (table) go(std::integral_constant<int, kShdTable>{});
    else if (ewaldPoly) go(std::integral_constant<int, kShdPoly>{});
    else go(std::integral_constant<int, kShdDirect>{});
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V2_WATER_HALF_NB_CUH
