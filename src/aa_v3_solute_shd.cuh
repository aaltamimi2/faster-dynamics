// AA-v3 short-range forces of everything (ATLAS): one kernel for solute and water, from the brick list of aa_v3_shd_list.cuh.
//
// One block works on one brick. It keeps the units and waters that the brick sees in shared memory, already in the periodic image in which they are near
// the brick, so no pair needs a minimum image. A warp takes one chunk of columns after the other: 32 units or waters i with up to eight partners each. As
// in AA-V2 the forces on i stay in registers and those on the partners go to shared memory as integers in units of 2^-14 kJ/mol/nm; at the end every
// atom of the brick gets one float atomicAdd per component. A solute of 200,000 atoms therefore needs no more additions to an address than water does.
//
// Two units have 16 pairs of atoms. A missing atom lies so far away that it is beyond every cutoff, which costs less than asking for it.
// Lennard-Jones comes from the combination rule, with a unit and a water from exact constants per type. Special pairs (excluded atoms, NBFIX) read the
// full table. An excluded pair loses the 1/r^3 of the direct sum and the Lennard-Jones force and keeps what the mesh has too much.
//
// A force larger than kNbPairLimit on a partner, as in a start structure before its minimization, goes to global memory as a float; so does a large
// sum on i. Virial: the sum of x F over the brick, as in AA-V2. Energies and virial are summed in pairs of floats.
#ifndef GMX5X_AA_V3_SOLUTE_SHD_CUH
#define GMX5X_AA_V3_SOLUTE_SHD_CUH

#include "aa_v3_shd_list.cuh"
#include "aa_v3_water4_shd.cuh"

namespace gmx5x
{
namespace aa
{
namespace v3
{

#ifdef __CUDACC__

constexpr float kNbPairLimit = 16384.0f * kShdForceScale;
constexpr size_t kNbStaticBytes = 1536; // more than the __shared__ arrays of a kernel here take besides the memory asked for at launch
// Atoms of a unit i that a thread takes at a time. With all four a thread needs more than the 64 registers that it has when two blocks of 512 threads
// share a multiprocessor; with two it goes through its partners twice.
template<bool EV>
constexpr int kNbOwn = EV ? 4 : 2;
template<bool EV>
constexpr int kNbMostThreads = kNbOwn<EV> == 4 ? 512 : 1024; // for the number of registers; the kernel runs with 512

struct AaNbSmoothLj // two atoms at least r0 apart: Coulomb (unit charges), 1/r^8 and 1/r^14 parts as polynomials
{
    float          r0; // 0: none
    AaShdSmooth<9> q;
    AaShdSmooth<7> c6;
    AaShdSmooth<7> c12;
};
struct AaNbConst
{
    AaNbWater   water;
    float       charge;             // Coulomb constant times kShdForceScale
    float       q0, qH;             // charges of a water
    float       a6, b6, a12, b12;   // force switch: (C12 (a12 + b12 d) - C6 (a6 + b6 d)) d^2 / r for 12 C12 and 6 C6
    float       k6, k12;            // turn the scaled 6 C6 and 12 C12 back into C6 and C12
    int         nTypes;
    AaNbSmoothLj smooth;
};

// Shared memory of a block: tables of the types, then the units, then the waters of its brick.
struct AaNbPool
{
    int lj, ljO, ljH; // places in units of 16 bytes
    int x;
    AA_HD int types(int units) const { return x + 4 * units; }
    AA_HD int unitForces(int units) const { return types(units) + (units + 3) / 4; }
    AA_HD int waters(int units) const { return x + int((size_t(units) * kNbUnitBytes + 15) / 16); }
};
inline AaNbPool aaNbMakePool(int nTypes, bool ljOnH)
{
    const int table = (nTypes * int(sizeof(float2)) + 15) / 16;
    AaNbPool  p{};
    p.lj = 0, p.ljO = table, p.ljH = 2 * table, p.x = (ljOnH ? 3 : 2) * table;
    return p;
}

// Lennard-Jones force over r from scaled 6 C6 and 12 C12, and the energy.
template<bool EV, bool Switch>
AA_D float aaNbLjForce(const AaNbConst& c, const AaPhysicsParams& p, float s6, float s12, float r2, float ri, bool in, float& energy)
{
    const float ri2 = ri * ri, ri6 = ri2 * ri2 * ri2;
    float       s = fmaf(s12, ri6, -s6) * (ri6 * ri2);
    if (Switch)
    {
        const float d = fmaxf(r2 * ri - c.water.rSwitch, 0.0f);
        s = fmaf(fmaf(s12, fmaf(c.b12, d, c.a12), -s6 * fmaf(c.b6, d, c.a6)), d * d * ri, s);
    }
    if (EV)
    {
        float v = 0.0f;
        (void)aaForceSwitchLJKernel<true>(r2, ri, s6 * c.k6, s12 * c.k12, p, v);
        energy += in ? v : 0.0f;
    }
    return s;
}

// Atoms of unit i (positions and scaled charges x, constants l, types ti, forces f in integer units) with the four atoms y of unit j. `give(b, gx, gy, gz)`
// takes the force of i on atom b, which acts on it with the opposite sign. Middle: all pairs are far enough apart for the smooth polynomials.
// Special: `masks` are those of AaNbView::special. Returns false if an excluded pair is beyond the cutoff.
template<bool EV, int Rule, bool Switch, int Kind, int Own, class Give>
AA_D bool aaNbUnitPair(const AaNbConst& c, const AaPhysicsParams& p, const AaSoluteArrays& S, const float4 (&x)[Own], const float2 (&l)[Own], uint32_t ti, const float4* y, uint32_t tj, const float2* lj, uint32_t masks, float (&f)[3 * Own], float (&e)[3], Give&& give)
{
    constexpr bool Special = Kind == kNbKinds, Middle = Kind == kNbUnitMiddle && !EV;
    bool           found = true;
    for (int b = 0; b < 4; ++b)
    {
        const float4 yb = y[b];
        const float2 lb = lj[tj >> (8 * b) & 255u];
        float        gx = 0.0f, gy = 0.0f, gz = 0.0f;
#pragma unroll
        for (int a = 0; a < Own; ++a)
        {
            const float dx = x[a].x - yb.x, dy = x[a].y - yb.y, dz = x[a].z - yb.z;
            const float r2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx)), qq = x[a].w * yb.w;
            float       s6, s12, s;
            if (Special)
            {
                const size_t at = size_t(ti >> (8 * a) & 255u) * c.nTypes + (tj >> (8 * b) & 255u);
                s6 = S.c6Table[at] * (6.0f * kShdForceScale), s12 = S.c12Table[at] * (12.0f * kShdForceScale);
            }
            else if (Rule == kNbLorentz)
            {
                const float r = l[a].x + lb.x, r3 = r * r * r, r6 = r3 * r3;
                s6 = l[a].y * lb.y * r6, s12 = 2.0f * s6 * r6;
            }
            else s6 = l[a].x * lb.x, s12 = l[a].y * lb.y;
            if (Middle)
            {
                const float u = r2 - c.smooth.q.at;
                float       hq = c.smooth.q.c[9], h6 = c.smooth.c6.c[7], h12 = c.smooth.c12.c[7];
#pragma unroll
                for (int k = 8; k >= 0; --k) hq = fmaf(hq, u, c.smooth.q.c[k]);
#pragma unroll
                for (int k = 6; k >= 0; --k) h6 = fmaf(h6, u, c.smooth.c6.c[k]), h12 = fmaf(h12, u, c.smooth.c12.c[k]);
                s = u < c.smooth.q.most ? fmaf(qq, hq, fmaf(s12, h12, -s6 * h6)) : 0.0f;
            }
            else
            {
                const uint32_t bit  = masks >> (4 * a + b);
                const bool     excl = Special && (bit & 1u), skip = Special && (bit >> 16 & 1u), in = r2 < c.water.rc2;
                const float    ri = aaShdRsqrt(r2), t = fmaf(r2, c.water.fit.scale, -1.0f), erf = aaShdPolynomial(c.water.fit.force, t);
                float          v = 0.0f;
                const float    w = aaNbLjForce<EV, Switch>(c, p, s6, s12, r2, ri, in && !excl && !skip, v);
                s = excl ? -qq * erf : fmaf(qq, fmaf(ri, ri * ri, -erf), w);
                if (Special && excl && !skip && !in) found = false;
                s = in && !skip ? s : 0.0f;
                if (EV && in && !skip)
                {
                    e[0] += v;
                    if (excl)
                    {
                        float      k = 0.0f;
                        const float z = aaEwaldExclKernel<true>(r2, aaRsqrtf(r2), p.ewaldBeta, p.ewaldBeta2, p.ewaldBeta3, k);
                        s = qq * z, e[2] = fmaf(qq * kShdForceUnit, k, e[2]);
                    }
                    else e[1] = fmaf(qq * kShdForceUnit, ri - aaShdPolynomial(c.water.fit.energy, t) - c.water.shift, e[1]);
                }
            }
            f[3 * a] = fmaf(s, dx, f[3 * a]), f[3 * a + 1] = fmaf(s, dy, f[3 * a + 1]), f[3 * a + 2] = fmaf(s, dz, f[3 * a + 2]);
            gx = fmaf(s, dx, gx), gy = fmaf(s, dy, gy), gz = fmaf(s, dz, gz);
        }
        give(b, gx, gy, gz);
    }
    return found;
}

// Atoms of unit i with water j; lo and lh: scaled 6 C6 and 12 C12 of its atoms with O and H of the water. Forces on the water in g, with the opposite sign.
template<bool EV, int Model, bool Switch, int Kind, int Own>
AA_D void aaNbUnitWater(const AaNbConst& c, const AaPhysicsParams& p, const float4 (&x)[Own], const float2 (&lo)[Own], const float2 (&lh)[Own], float (&y)[9], float (&f)[3 * Own], float (&g)[9], float (&e)[3])
{
    constexpr bool Middle = Kind == kNbWaterMiddle && !EV;
    float          oxygen[3] = {y[0], y[1], y[2]}, go[3] = {0.0f, 0.0f, 0.0f};
    if (Model == kNbFour) aaNbToSite(c.water.a, y);
#pragma unroll
    for (int b = 0; b < (Model == kNbFour ? 4 : 3); ++b)
    {
        const bool  bare = b == 3; // the oxygen of a 4-site water: no charge
        const float q = b == 0 ? c.q0 : c.qH;
        const float yb[3] = {bare ? oxygen[0] : y[(3 * b) % 9], bare ? oxygen[1] : y[(3 * b + 1) % 9], bare ? oxygen[2] : y[(3 * b + 2) % 9]};
        float       gx = 0.0f, gy = 0.0f, gz = 0.0f;
#pragma unroll
        for (int a = 0; a < Own; ++a)
        {
            const float dx = x[a].x - yb[0], dy = x[a].y - yb[1], dz = x[a].z - yb[2];
            const float r2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
            const bool  some = Model == kNbFour ? bare : b == 0 || Model == kNbThreeLj;
            const float2 l = b == 0 || bare ? lo[a] : lh[a];
            float       s = 0.0f;
            if (Middle)
            {
                const float u = r2 - c.smooth.q.at;
                if (!bare)
                {
                    float h = c.smooth.q.c[9];
#pragma unroll
                    for (int k = 8; k >= 0; --k) h = fmaf(h, u, c.smooth.q.c[k]);
                    s = x[a].w * q * h;
                }
                if (some)
                {
                    float h6 = c.smooth.c6.c[7], h12 = c.smooth.c12.c[7];
#pragma unroll
                    for (int k = 6; k >= 0; --k) h6 = fmaf(h6, u, c.smooth.c6.c[k]), h12 = fmaf(h12, u, c.smooth.c12.c[k]);
                    s += fmaf(l.y, h12, -l.x * h6);
                }
                s = u < c.smooth.q.most ? s : 0.0f;
            }
            else
            {
                const bool  in = r2 < c.water.rc2;
                const float ri = aaShdRsqrt(r2), t = fmaf(r2, c.water.fit.scale, -1.0f), qq = x[a].w * q;
                if (!bare)
                {
                    s = qq * fmaf(ri, ri * ri, -aaShdPolynomial(c.water.fit.force, t));
                    if (EV) e[1] = fmaf(qq * kShdForceUnit, in ? ri - aaShdPolynomial(c.water.fit.energy, t) - c.water.shift : 0.0f, e[1]);
                }
                if (some) s += aaNbLjForce<EV, Switch>(c, p, l.x, l.y, r2, ri, in, e[0]);
                s = in ? s : 0.0f;
            }
            f[3 * a] = fmaf(s, dx, f[3 * a]), f[3 * a + 1] = fmaf(s, dy, f[3 * a + 1]), f[3 * a + 2] = fmaf(s, dz, f[3 * a + 2]);
            gx = fmaf(s, dx, gx), gy = fmaf(s, dy, gy), gz = fmaf(s, dz, gz);
        }
        if (bare) go[0] = gx, go[1] = gy, go[2] = gz;
        else g[(3 * b) % 9] = gx, g[(3 * b + 1) % 9] = gy, g[(3 * b + 2) % 9] = gz;
    }
    if (Model == kNbFour)
    {
        aaNbFromSite(c.water.a, g);
        g[0] += go[0], g[1] += go[1], g[2] += go[2];
    }
}

template<bool EV, int Model, int Rule, bool Switch>
__global__ void __launch_bounds__((kNbMostThreads<EV>), 1) aaNbForceKernel(AaWaterArrays W, AaSoluteArrays S, AaNbView v, AaNbPool pool, const float2* __restrict__ d_lj, const AaBoxState* __restrict__ d_box, AaNbConst c, AaPhysicsParams p, AaAccumulators* __restrict__ d_acc)
{
    __shared__ int      s_next;
    __shared__ AaShdSum s_e[EV ? 9 : 1][EV ? 16 : 1];
    const int             t = threadIdx.x, T = blockDim.x, lane = t & 31, brick = blockIdx.x;
    const AaBoxState      box = *d_box;
    const int4            size = v.inner[brick]; // units, waters, those of the brick itself
    const uint32_t* const active = v.active + size_t(brick) * v.capActive;
    const int             nU = size.x, nW = size.y, nTypes = v.nTypes;
    float2* const   s_lj  = reinterpret_cast<float2*>(aaShdMem + pool.lj);
    float2* const   s_ljO = reinterpret_cast<float2*>(aaShdMem + pool.ljO);
    float2* const   s_ljH = reinterpret_cast<float2*>(aaShdMem + pool.ljH);
    float4* const   s_x   = aaShdMem + pool.x;
    uint32_t* const s_t   = reinterpret_cast<uint32_t*>(aaShdMem + pool.types(nU));
    int* const      s_f   = reinterpret_cast<int*>(aaShdMem + pool.unitForces(nU));
    float4* const   s_a   = aaShdMem + pool.waters(nU);
    float4* const   s_b   = s_a + nW;
    float* const    s_c   = reinterpret_cast<float*>(s_b + nW);
    int* const      s_g   = reinterpret_cast<int*>(s_c + nW);

    if (t == 0) s_next = 0;
    if (nU > 0)
    {
        for (int k = t; k < nTypes * (Model == kNbThreeLj ? 3 : 2); k += T)
        {
            const int table = k / nTypes, type = k % nTypes;
            (table == 0 ? s_lj : table == 1 ? s_ljO : s_ljH)[type] = d_lj[k];
        }
    }
    for (int s = t; s < nU; s += T)
    {
        const uint32_t slot = active[s], u = slot & kShdWaterMask;
        const float3   k = aaShdShift(slot, box);
        const int4     at = v.atom[u];
        const int      atom[4] = {at.x, at.y, at.z, at.w};
        s_t[s] = v.types[u];
#pragma unroll
        for (int a = 0; a < 4; ++a)
        {
            // no atom: so far from everything, also from other missing ones, that no pair is in range
            float4 x = make_float4(1.0e15f * float(4 * s + a + 1), 0.0f, 0.0f, 0.0f);
            if (atom[a] >= 0) x = S.xq[atom[a]], x.x += k.x, x.y += k.y, x.z += k.z;
            s_x[4 * s + a] = x;
        }
#pragma unroll
        for (int q = 0; q < 12; ++q) s_f[12 * s + q] = 0;
    }
    for (int s = t; s < nW; s += T)
    {
        const uint32_t slot = active[nU + s], w = slot & kShdWaterMask;
        const float3   k = aaShdShift(slot, box);
        const float4   o = W.wO[w], h1 = W.wH1[w], h2 = W.wH2[w];
        s_a[s] = make_float4(o.x + k.x, o.y + k.y, o.z + k.z, h1.x + k.x);
        s_b[s] = make_float4(h1.y + k.y, h1.z + k.z, h2.x + k.x, h2.y + k.y);
        s_c[s] = h2.z + k.z;
#pragma unroll
        for (int q = 0; q < 9; ++q) s_g[9 * s + q] = 0;
    }
    __syncthreads();

    AaShdSum     sum[EV ? 9 : 1] = {}; // LJ, Coulomb, exclusions, x F
    bool         bad = false, lost = false;
    const float3 origin = nU > 0 ? make_float3(s_x[0].x, s_x[0].y, s_x[0].z) : nW > 0 ? make_float3(s_a[0].x, s_a[0].y, s_a[0].z) : make_float3(0.0f, 0.0f, 0.0f);
    const auto   virial = [&](const float3& x, float fx, float fy, float fz) {
        if constexpr (EV)
        {
            const float dx = x.x - origin.x, dy = x.y - origin.y, dz = x.z - origin.z;
            aaShdAddProduct(sum[3], dx, fx), aaShdAddProduct(sum[4], dy, fy), aaShdAddProduct(sum[5], dz, fz);
            aaShdAddProduct(sum[6], dx, fy), aaShdAddProduct(sum[7], dx, fz), aaShdAddProduct(sum[8], dy, fz);
        }
    };
    const auto water = [&](int j, float (&y)[9]) {
        const float4 a = s_a[j], b = s_b[j];
        y[0] = a.x, y[1] = a.y, y[2] = a.z, y[3] = a.w, y[4] = b.x, y[5] = b.y, y[6] = b.z, y[7] = b.w, y[8] = s_c[j];
    };
    // Adds the forces f on three or four atoms, which are not small enough for the integers, to global memory.
    const auto addWater = [&](int j, const float (&y)[9], const float (&f)[9], float sign) {
        const uint32_t w = active[nU + j] & kShdWaterMask;
        float4* const  to[3] = {W.fNbO, W.fNbH1, W.fNbH2};
        for (int q = 0; q < 3; ++q)
        {
            atomicAdd(&to[q][w].x, sign * f[3 * q] * kShdForceUnit), atomicAdd(&to[q][w].y, sign * f[3 * q + 1] * kShdForceUnit), atomicAdd(&to[q][w].z, sign * f[3 * q + 2] * kShdForceUnit);
            virial(make_float3(y[3 * q], y[3 * q + 1], y[3 * q + 2]), sign * f[3 * q], sign * f[3 * q + 1], sign * f[3 * q + 2]);
        }
    };
    const auto addAtom = [&](int j, int b, float fx, float fy, float fz) {
        const int4 at = v.atom[active[j] & kShdWaterMask];
        const int  atom = b == 0 ? at.x : b == 1 ? at.y : b == 2 ? at.z : at.w;
        if (atom < 0) return;
        atomicAdd(&S.fNb[atom].x, fx * kShdForceUnit), atomicAdd(&S.fNb[atom].y, fy * kShdForceUnit), atomicAdd(&S.fNb[atom].z, fz * kShdForceUnit);
        virial(make_float3(s_x[4 * j + b].x, s_x[4 * j + b].y, s_x[4 * j + b].z), fx, fy, fz);
    };
    const auto largest = [](float x, float y, float z) { return fmaxf(fabsf(x), fmaxf(fabsf(y), fabsf(z))); };
    // forces on unit i
    const auto keepUnit = [&](int i, int from, const auto& f) {
#pragma unroll
        for (int a = 0; a < int(sizeof(f) / 12); ++a)
        {
            const float fx = f[3 * a], fy = f[3 * a + 1], fz = f[3 * a + 2], most = largest(fx, fy, fz);
            int* const  to = s_f + 12 * i + 3 * (from + a);
            if (most < kShdForceLimit) atomicAdd(to, __float2int_rn(fx)), atomicAdd(to + 1, __float2int_rn(fy)), atomicAdd(to + 2, __float2int_rn(fz));
            else bad = bad || !(most < 1.0e30f), addAtom(i, from + a, fx, fy, fz);
        }
    };
    const auto giveTo = [&](int j) {
        return [&, j](int b, float gx, float gy, float gz) {
            const float most = largest(gx, gy, gz);
            if (most < kNbPairLimit) atomicAdd(&s_f[12 * j + 3 * b], __float2int_rn(-gx)), atomicAdd(&s_f[12 * j + 3 * b + 1], __float2int_rn(-gy)), atomicAdd(&s_f[12 * j + 3 * b + 2], __float2int_rn(-gz));
            else bad = bad || !(most < 1.0e30f), addAtom(j, b, -gx, -gy, -gz);
        };
    };
    const auto keepEnergy = [&](const float (&e)[3]) {
        if constexpr (EV) aaShdAdd(sum[0], e[0]), aaShdAdd(sum[1], e[1]), aaShdAdd(sum[2], e[2]);
    };
    const uint32_t* const heads = v.head + size_t(brick) * v.capCols;
    const uint4* const    cols  = v.cols + size_t(brick) * 2u * v.capCols;

    // Eight partners of the 32 columns of a chunk: the first eight, or the others. i is a unit.
    const auto unitColumns = [&](auto kind, int chunk, int half) {
        constexpr int  Kind = decltype(kind)::value, Own = kNbOwn<EV>;
        constexpr bool Water = Kind == kNbWaterNear || Kind == kNbWaterMiddle;
        const uint32_t h    = heads[chunk * 32 + lane];
        const int      i = int(h & 0xffffu), n = min(int(h >> 16) - half, 8);
        const uint32_t ti   = s_t[i];
        for (int from = 0; from < 4; from += Own)
        {
            uint4  js = cols[chunk * 64 + half * 4 + lane];
            float4 x[Own];
            float2 l[Own], lh[Own];
            float  f[3 * Own] = {}, e[3] = {};
#pragma unroll
            for (int a = 0; a < Own; ++a)
            {
                const uint32_t type = ti >> (8 * (from + a)) & 255u;
                x[a] = s_x[4 * i + from + a], x[a].w *= c.charge;
                l[a] = Water ? s_ljO[type] : s_lj[type];
                if (!Water && Rule == kNbLorentz) l[a].y *= 6.0f * kShdForceScale;
                if (!Water && Rule == kNbGeometric) l[a].x *= 6.0f * kShdForceScale, l[a].y *= 12.0f * kShdForceScale;
                lh[a] = Water && Model == kNbThreeLj ? s_ljH[type] : make_float2(0.0f, 0.0f);
            }
            for (int k = 0; __any_sync(0xffffffffu, k < n); ++k)
            {
                const uint32_t j = js.x & 0xffffu;
                js.x = js.x >> 16 | js.y << 16, js.y = js.y >> 16 | js.z << 16, js.z = js.z >> 16 | js.w << 16, js.w >>= 16;
                if (k >= n) continue;
                if constexpr (!Water) aaNbUnitPair<EV, Rule, Switch, Kind, Own>(c, p, S, x, l, ti, s_x + 4 * j, s_t[j], s_lj, 0u, f, e, giveTo(int(j)));
                else
                {
                    float y[9], g[9];
                    water(int(j), y);
                    aaNbUnitWater<EV, Model, Switch, Kind, Own>(c, p, x, l, lh, y, f, g, e);
                    const float most = fmaxf(largest(g[0], g[1], g[2]), fmaxf(largest(g[3], g[4], g[5]), largest(g[6], g[7], g[8])));
                    if (most < kNbPairLimit)
                    {
#pragma unroll
                        for (int d = 0; d < 9; ++d) atomicAdd(&s_g[9 * j + d], __float2int_rn(-g[d]));
                    }
                    else
                    {
                        water(int(j), y); // it may hold an M site
                        bad = bad || !(most < 1.0e30f), addWater(int(j), y, g, -1.0f);
                    }
                }
            }
            if (n > 0) keepUnit(i, from, f), keepEnergy(e);
        }
    };
    const auto specialPair = [&](const uint2& at) {
        const int      i = int(at.x & 0xffffu), j = int(at.x >> 16);
        const uint32_t ti = s_t[i];
        constexpr int  Own = kNbOwn<EV>;
#pragma unroll 1
        for (int from = 0; from < 4; from += Own)
        {
            float4       x[Own];
            const float2 l[Own] = {};
            float        f[3 * Own] = {}, e[3] = {};
#pragma unroll
            for (int a = 0; a < Own; ++a) x[a] = s_x[4 * i + from + a], x[a].w *= c.charge;
            const uint32_t here = Own == 4 ? at.y : (at.y >> (4 * from) & 0x00ff00ffu); // the masks of these atoms
            if (!aaNbUnitPair<EV, Rule, true, kNbKinds, Own>(c, p, S, x, l, ti >> (8 * from), s_x + 4 * j, s_t[j], s_lj, here, f, e, giveTo(j))) lost = true;
            keepUnit(i, from, f), keepEnergy(e);
        }
    };
    // the same for two waters
    const auto waterColumns = [&](auto kind, int chunk, int half) {
        constexpr int  Kind = decltype(kind)::value, from = Kind == kNbFar ? 3 : 0;
        const uint32_t h    = heads[chunk * 32 + lane];
        const int      i = int(h & 0xffffu), n = min(int(h >> 16) - half, 8);
        uint4          js   = cols[chunk * 64 + half * 4 + lane];
        float          x[9], f[9] = {}, fo[3] = {}, e[3] = {};
        water(i, x);
        const float at[9] = {x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8]}, xo[3] = {x[0], x[1], x[2]};
        if (Model == kNbFour) aaNbToSite(c.water.a, x);
        for (int k = 0; __any_sync(0xffffffffu, k < n); ++k)
        {
            const uint32_t j = js.x & 0xffffu;
            js.x = js.x >> 16 | js.y << 16, js.y = js.y >> 16 | js.z << 16, js.z = js.z >> 16 | js.w << 16, js.w >>= 16;
            if (k >= n) continue;
            float y[9], g[9] = {}, go[3] = {};
            water(int(j), y);
            const float yo[3] = {y[0], y[1], y[2]};
            if (Model == kNbFour) aaNbToSite(c.water.a, y);
            bool near = false;
            if constexpr (Kind != kNbNear && !EV) aaNbSmoothPair<Kind, Model>(c.water.smooth, x, y, xo, yo, f, g, fo, go);
            else near = aaNbWaterPair<EV, Model>(c.water, x, y, xo, yo, f, g, fo, go, e[0], e[1]);
            if (Model == kNbFour && !(Kind == kNbFar && !EV)) aaNbFromSite(c.water.a, g), g[0] += go[0], g[1] += go[1], g[2] += go[2];
            if (near)
            {
                float z[9];
                water(int(j), z);
                addWater(int(j), z, g, -1.0f);
                continue;
            }
#pragma unroll
            for (int d = EV ? 0 : from; d < 9; ++d) atomicAdd(&s_g[9 * j + d], __float2int_rn(-g[d]));
        }
        if (n <= 0) return;
        if (Model == kNbFour) aaNbFromSite(c.water.a, f), f[0] += fo[0], f[1] += fo[1], f[2] += fo[2];
        const float most = fmaxf(largest(f[0], f[1], f[2]), fmaxf(largest(f[3], f[4], f[5]), largest(f[6], f[7], f[8])));
        if (most < kShdForceLimit)
        {
#pragma unroll
            for (int d = EV ? 0 : from; d < 9; ++d) atomicAdd(&s_g[9 * i + d], __float2int_rn(f[d]));
        }
        else bad = bad || !(most < 1.0e30f), addWater(i, at, f, 1.0f);
        keepEnergy(e);
    };

    // The warps take turns, the expensive work first: columns of units, special pairs, the waters of this brick themselves, columns of waters. Of each
    // kind the second halves of the long chunks, then the first halves of all.
    const uint4 p0 = v.parts[2 * brick], p1 = v.parts[2 * brick + 1];
    const auto  chunksOf = [&](int s) { // chunks, and those with more than 8 rows << 16
        return s == 0 ? p0.x : s == 1 ? p0.y : s == 2 ? p0.z : s == 3 ? p0.w : s == 4 ? (p1.w + 31u) / 32u : s == 5 ? uint32_t(size.w + 31) / 32u : s == 6 ? p1.x : s == 7 ? p1.y : p1.z;
    };
    const uint2* const pick = v.pick + size_t(brick) * v.capPick;
    int stage = 0, passed = 0, chunk0 = 0; // work before this stage, and columns
    for (;;)
    {
        int u = 0;
        if (lane == 0) u = atomicAdd(&s_next, 1);
        u = __shfl_sync(0xffffffffu, u, 0);
        uint32_t part = 0u;
        for (; stage < 9; ++stage)
        {
            part = chunksOf(stage);
            const int many = int((part & 0xffffu) + (part >> 16));
            if (u - passed < many) break;
            passed += many;
            if (stage != 4 && stage != 5) chunk0 += int(part & 0xffffu);
        }
        if (stage == 9) break;
        const int k = u - passed, lng = int(part >> 16), half = k < lng ? 8 : 0, chunk = chunk0 + k - (half ? 0 : lng);
        if (stage == 0) unitColumns(std::integral_constant<int, kNbUnitNear>{}, chunk, half);
        else if (stage == 1) unitColumns(std::integral_constant<int, kNbUnitMiddle>{}, chunk, half);
        else if (stage == 2) unitColumns(std::integral_constant<int, kNbWaterNear>{}, chunk, half);
        else if (stage == 3) unitColumns(std::integral_constant<int, kNbWaterMiddle>{}, chunk, half);
        else if (stage == 4)
        {
            if (32 * k + lane < int(p1.w)) specialPair(pick[32 * k + lane]);
        }
        else if (stage == 5)
        {
            const int s = 32 * k + lane;
            if (s < size.w)
            {
                float    x[9], f[9] = {};
                AaShdSum none = {};
                water(s, x);
                // a water without a finite position has no pairs, because no distance to it is below a cutoff: it shows here
                bad = !aaNbWaterExclusions<EV, Model>(c.water, p, x, f, EV ? sum[EV ? 2 : 0] : none) || bad;
#pragma unroll
                for (int q = 0; q < 9; ++q) atomicAdd(&s_g[9 * s + q], __float2int_rn(f[q]));
            }
        }
        else if (stage == 6) waterColumns(std::integral_constant<int, kNbNear>{}, chunk, half);
        else if (stage == 7) waterColumns(std::integral_constant<int, kNbMiddle>{}, chunk, half);
        else waterColumns(std::integral_constant<int, kNbFar>{}, chunk, half);
    }
    __syncthreads();
    if (EV)
    {
        for (int k = t; k < 4 * nU; k += T) virial(make_float3(s_x[k].x, s_x[k].y, s_x[k].z), float(s_f[3 * k]), float(s_f[3 * k + 1]), float(s_f[3 * k + 2]));
        for (int k = t; k < 3 * nW; k += T)
        {
            float y[9];
            water(k / 3, y);
            const int q = 3 * (k % 3), at = 9 * (k / 3) + q;
            virial(make_float3(y[q], y[q + 1], y[q + 2]), float(s_g[at]), float(s_g[at + 1]), float(s_g[at + 2]));
        }
    }
    int most = 0;
    for (int k = t; k < 4 * nU; k += T)
    {
        const int4 at   = v.atom[active[k >> 2] & kShdWaterMask];
        const int  q    = k & 3, atom = q == 0 ? at.x : q == 1 ? at.y : q == 2 ? at.z : at.w;
        if (atom < 0) continue;
        const int fx = s_f[3 * k], fy = s_f[3 * k + 1], fz = s_f[3 * k + 2];
        atomicAdd(&S.fNb[atom].x, float(fx) * kShdForceUnit), atomicAdd(&S.fNb[atom].y, float(fy) * kShdForceUnit), atomicAdd(&S.fNb[atom].z, float(fz) * kShdForceUnit);
        most |= fx ^ fx >> 31 | fy ^ fy >> 31 | fz ^ fz >> 31;
    }
    if ((t & 3) < 3)
    {
        for (int s = t >> 2, d = t & 3; s < nW; s += T >> 2)
        {
            const uint32_t w = active[nU + s] & kShdWaterMask;
            const int      fO = s_g[9 * s + d], f1 = s_g[9 * s + 3 + d], f2 = s_g[9 * s + 6 + d];
            atomicAdd(&W.fNbO[w].x + d, float(fO) * kShdForceUnit), atomicAdd(&W.fNbH1[w].x + d, float(f1) * kShdForceUnit), atomicAdd(&W.fNbH2[w].x + d, float(f2) * kShdForceUnit);
            most |= fO ^ fO >> 31 | f1 ^ f1 >> 31 | f2 ^ f2 >> 31;
        }
    }
    bad = bad || most >= 1 << 30; // a sum has come near the end of the integers
    const int flags = (__any_sync(0xffffffffu, bad) ? int(kFlagNonFinite) : 0) | (__any_sync(0xffffffffu, lost) ? int(kFlagSoluteList) : 0);
    if (flags && lane == 0) atomicOr(&d_acc->overflowFlags, flags);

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
            if (lane == 0) s_e[q][t >> 5] = sum[q];
        }
        __syncthreads();
        if (t < 9)
        {
            double all = 0.0;
            for (int q = 0; q < (T >> 5); ++q) all += double(s_e[t][q].hi) + double(s_e[t][q].lo);
            if (t > 2) all *= -0.5 * double(kShdForceUnit);
            double* const to = t == 0 ? &d_acc->energy[kEnerLjSr] : t == 1 ? &d_acc->energy[kEnerCoulSr] : t == 2 ? &d_acc->energy[kEnerCoulExcl] : &d_acc->virialForce[t - 3];
            aaAtomicAddDouble(to, all);
            if (!(fabs(all) < 1.0e30)) atomicOr(&d_acc->overflowFlags, int(kFlagNonFinite));
        }
        // once per step: self energy, and the background of a net charge
        if (t == 0 && blockIdx.x == 0)
        {
            aaAtomicAddDouble(&d_acc->energy[kEnerCoulSelf], p.ewaldSelfEnergy);
            if (fabsf(p.totalCharge) > 1.0e-4f)
            {
                const double q = double(p.totalCharge), u = -0.5 * double(p.fc) * kPi * q * q / (double(box.volume) * double(p.ewaldBeta2));
                aaAtomicAddDouble(&d_acc->energy[kEnerCoulBackground], u);
                for (int d = 0; d < 3; ++d) aaAtomicAddDouble(&d_acc->virialPme[d], -u / double(box.volume));
            }
        }
    }
}


// ------------------------------------------------------------------------------------------------------- sizes, on the host
// A unit or water of the start structure.
struct AaNbItem
{
    float x[3], r; // centre as a fraction of the box, radius
    float weight;  // share in the cost of its brick
    bool  unit;
};

// What the bricks of a grid have to hold, the largest of each.
struct AaNbLoad
{
    int home = 0, slots = 0, more = 0, active = 0, activeUnits = 0, activeWaters = 0, activeColumns = 0;
    size_t pool = 0;
    double meanSlots = 0.0;
};

struct AaNbSkins
{
    float inner = 0.0f, outer = 0.0f; // nm, beyond the cutoff and the radii
};

struct AaNbChoice // for tests and tuning; the defaults decide by themselves
{
    AaNbSkins skins{};
    int       grid[3] = {0, 0, 0};
    int       join    = -1; // 0: units are heavy atoms with their hydrogens only, 1: neighbours joined, -1: joined if the box allows it
    int       perSm   = 0;  // bricks at a time on a multiprocessor
    bool      smooth  = true;
};

// The inner skin has to outlast the steps from one check to the next. The longest ways are those of free flight at about 5.2 standard deviations of a
// velocity component, for 10^5 anchors; a run of a microsecond sees 8.5 and 5 of them together, which kShdLate still covers.
inline AaNbSkins aaNbDefaultSkins(const AaSystem& s, const AaNbUnits& u)
{
    double kT = 0.0, light = double(s.water.mO) > 0.0 ? double(s.water.mO) : 16.0;
    for (int g = 0; g < s.groups.nTc; ++g) kT = std::max(kT, 0.0083144626 * s.groups.refT[g]);
    if (!(kT > 0.0)) kT = 0.0083144626 * 310.0;
    for (int a : u.anchors)
        if (s.solVM[a].w > 0.0f) light = std::min(light, 1.0 / double(s.solVM[a].w));
    const double v = std::sqrt(kT / light), t = s.run.dt * (kNbCheckSteps - 1);
    AaNbSkins    k;
    k.inner = float(std::max(0.055, 2.0 * 5.2 * 1.05 * v * t + 2.0 * kShdHaste * t + 0.010));
    k.outer = float(std::max(0.36 + (s.run.dt > 0.003 ? 0.14 : 0.0), 3.0 * double(k.inner)));
    return k;
}

// Largest radius that a unit may have (aaNbSphere): straight angles, free bonds stretched by 0.02 nm, or more if the start structure has more.
inline float aaNbLargestUnit(const AaSystem& s, const AaNbUnits& u)
{
    std::vector<std::vector<std::pair<int, float>>> bond(s.nSolute);
    for (const AaConstraint& c : s.constraints) bond[c.i].push_back({c.j, c.r0}), bond[c.j].push_back({c.i, c.r0});
    for (const AaHarmBond& b : s.bonds) bond[b.i].push_back({b.j, b.r0}), bond[b.j].push_back({b.i, b.r0});
    float most = s.nWaters > 0 ? s.water.dOH : 0.0f;
    for (int g = 0; g < u.n; ++g)
    {
        const int   a[4] = {u.anchor[g].x, u.anchor[g].y, u.anchor[g].z, u.anchor[g].w};
        const float reach[4] = {u.reach[g].x, u.reach[g].y, u.reach[g].z, u.reach[g].w};
        float       d[4][4];
        int         n = 0;
        while (n < 4 && a[n] >= 0) ++n;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
            {
                d[i][j] = i == j ? 0.0f : 9.0f;
                for (const auto& b : bond[a[i]])
                    if (b.first == a[j]) d[i][j] = std::min(d[i][j], b.second + 0.02f);
            }
        for (int k = 0; k < n; ++k)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) d[i][j] = std::min(d[i][j], d[i][k] + d[k][j]);
        for (int i = 0; i < n; ++i) // from the mean of all: at most the mean distance
        {
            float sum = 0.0f;
            for (int j = 0; j < n; ++j) sum += d[i][j];
            if (sum < 9.0f) most = std::max(most, sum / float(n) + reach[i]);
        }
        most = std::max(most, 1.02f * aaNbSphere(s.solXQ.data(), u.anchor[g], u.reach[g], s.box.box, s.box.invBox).w);
    }
    return most + 0.001f;
}

// Planes that give all bricks the same weight, with the limits that aaNbPlanKernel keeps.
inline std::vector<uint32_t> aaNbFirstPlanes(const std::vector<AaNbItem>& item, const AaNbView& v)
{
    const auto bin = [](float x) { return std::min(int(x * kShdBins), kShdBins - 1); };
    const auto cut = [&](std::vector<double>& h, int parts, float slack, uint32_t* plane) {
        double all = 0.0;
        for (double x : h) all += x;
        const double least = std::max(kNbLeast * all, 1e-9) / kShdBins, most = std::max(kNbMost * all, 1e-9) / kShdBins * 4.0;
        all = 0.0;
        for (double& x : h) all += x = std::min(std::max(x, least), most);
        plane[0] = 0u, plane[parts] = uint32_t(kShdBins);
        double below = 0.0;
        int    k = 0;
        for (int p = 1; p < parts; ++p)
        {
            for (; k < kShdBins && below + h[k] <= all * p / parts; ++k) below += h[k];
            const double wide = double(kShdBins) / parts;
            plane[p] = uint32_t(std::min(std::max(double(k), std::ceil((p - double(slack)) * wide)), std::floor((p + double(slack)) * wide)));
        }
    };
    const int             kx = v.nx + 1, ky = v.nx * (v.ny + 1);
    std::vector<uint32_t> plane(size_t(aaNbPlaneCount(v)));
    std::vector<double>   h(kShdBins, 0.0);
    for (const AaNbItem& a : item) h[bin(a.x[0])] += a.weight;
    cut(h, v.nx, v.slack[0], plane.data());
    std::vector<int> slab(item.size()), strip(item.size());
    std::vector<std::vector<int>> in(v.nx);
    for (size_t i = 0; i < item.size(); ++i) slab[i] = aaNbPart(uint32_t(bin(item[i].x[0])), plane.data(), v.nx), in[slab[i]].push_back(int(i));
    for (int x = 0; x < v.nx; ++x)
    {
        std::fill(h.begin(), h.end(), 0.0);
        for (int i : in[x]) h[bin(item[i].x[1])] += item[i].weight;
        uint32_t* const py = plane.data() + kx + x * (v.ny + 1);
        cut(h, v.ny, v.slack[1], py);
        std::vector<std::vector<int>> of(v.ny);
        for (int i : in[x]) of[aaNbPart(uint32_t(bin(item[i].x[1])), py, v.ny)].push_back(i);
        for (int y = 0; y < v.ny; ++y)
        {
            std::fill(h.begin(), h.end(), 0.0);
            for (int i : of[y]) h[bin(item[i].x[2])] += item[i].weight;
            cut(h, v.nz, v.slack[2], plane.data() + kx + ky + (x * v.ny + y) * (v.nz + 1));
        }
    }
    return plane;
}

// Everything that depends on how the box is cut.
class AaNbPlanner
{
public:
    // `least`: smallest edge that the barostat may give the box, as a share of the present one
    AaNbPlanner(const AaSystem& s, const AaNbUnits& u, const AaCard& card, const AaNbSkins& skins, float rMost, float rSmooth, double least) : s_(s), u_(u), card_(card)
    {
        const float L[3] = {s.box.box.x, s.box.box.y, s.box.box.z};
        for (int k = 0; k < u.n; ++k) add(aaNbSphere(s.solXQ.data(), u.anchor[k], u.reach[k], s.box.box, s.box.invBox), true, 2.2f);
        for (int k = 0; k < s.nWaters; ++k) add(make_float4(s.wO[k].x, s.wO[k].y, s.wO[k].z, s.water.dOH), false, 1.0f);
        AaNbView& v = view;
        v.nUnits = u.n, v.nWaters = s.nWaters, v.nSolute = s.nSolute, v.nAnchors = int(u.anchors.size()), v.nTypes = s.nTypes;
        v.exclPairs = u.exclPairs, v.hasFix = u.fixedPairs > 0 ? 1 : 0;
        v.dOH = s.water.dOH, v.dt = float(s.run.dt);
        v.rMost = rMost;
        v.skinInner = skins.inner, v.skinOuter = skins.outer;
        v.rOuter = s.params.rc + skins.outer, v.rInner = s.params.rc + skins.inner;
        v.rSmooth = rSmooth > 0.0f ? rSmooth + skins.inner : 1.0e9f;
        for (int d = 0; d < 3; ++d)
        {
            // the widest brick that sees no unit twice
            const double halo = 0.5 * (v.rOuter + 2.0 * v.rMost) + 2.0 * kShdMargin;
            widest_[d] = (least * L[d] - 2.0 * halo) / L[d];
        }
    }

    AaNbView view{};

    // Bricks for this grid: planes and loads. False if a brick could see a unit twice.
    bool cut(int nx, int ny, int nz)
    {
        AaNbView& v = view;
        v.nx = nx, v.ny = ny, v.nz = nz, v.nBricks = nx * ny * nz;
        const int n[3] = {nx, ny, nz};
        for (int d = 0; d < 3; ++d)
        {
            const double room = widest_[d] * n[d]; // widest brick in units of an even one
            if (!(room > 1.05)) return false;
            v.slack[d] = room > 1.0 / kNbLeast + 1.0 ? 1.0e6f : float(0.5 * (room - 1.0) * 0.98);
        }
        planes = aaNbFirstPlanes(item_, v);
        return true;
    }

    AaNbLoad load() const
    {
        const AaNbView& v = view;
        AaNbView        w = v;
        w.planeX = const_cast<uint32_t*>(planes.data()), w.planeY = w.planeX + v.nx + 1, w.planeZ = w.planeY + v.nx * (v.ny + 1);
        const float            L[3] = {s_.box.box.x, s_.box.box.y, s_.box.box.z};
        std::vector<int>       home(v.nBricks, 0), units(v.nBricks, 0), waters(v.nBricks, 0), more(v.nBricks, 0), inU(v.nBricks, 0), inW(v.nBricks, 0);
        const auto gap = [](float x, uint32_t lo, uint32_t hi) { // to the space between two planes, as a fraction of the box
            const float m = 0.5f * float(lo + hi) / kShdBins, h = 0.5f * float(hi - lo) / kShdBins;
            float       d = std::fabs(x - m);
            d             = std::min(d, 1.0f - d);
            return std::max(d - h, 0.0f);
        };
        for (size_t k = 0; k < item_.size(); ++k)
        {
            const AaNbItem& a = item_[k];
            const float     far = 0.5f * (v.rOuter + a.r + v.rMost) + kShdMargin, near = 0.5f * (v.rInner + a.r + v.rMost);
            const int       extra = a.unit ? (u_.anchor[k].y >= 0) + (u_.anchor[k].z >= 0) + (u_.anchor[k].w >= 0) : 0;
            for (int x = 0; x < v.nx; ++x)
            {
                const float gx = L[0] * gap(a.x[0], w.planeX[x], w.planeX[x + 1]);
                if (gx > far) continue;
                for (int y = 0; y < v.ny; ++y)
                {
                    const uint32_t* const py = w.planeY + x * (v.ny + 1) + y;
                    const float           gy = L[1] * gap(a.x[1], py[0], py[1]);
                    if (gx * gx + gy * gy > far * far) continue;
                    for (int z = 0; z < v.nz; ++z)
                    {
                        const uint32_t* const pz = w.planeZ + (x * v.ny + y) * (v.nz + 1) + z;
                        const float           gz = L[2] * gap(a.x[2], pz[0], pz[1]), g2 = gx * gx + gy * gy + gz * gz;
                        if (g2 > far * far) continue;
                        const int b = (x * v.ny + y) * v.nz + z;
                        ++(a.unit ? units : waters)[b], more[b] += extra, home[b] += g2 == 0.0f ? 1 : 0;
                        if (g2 <= near * near) ++(a.unit ? inU : inW)[b];
                    }
                }
            }
        }
        AaNbLoad l;
        for (int b = 0; b < v.nBricks; ++b)
        {
            l.home = std::max(l.home, home[b]), l.slots = std::max(l.slots, (units[b] + 31) / 32 * 32 + waters[b]), l.more = std::max(l.more, more[b]);
            l.active = std::max(l.active, inU[b] + inW[b]), l.activeUnits = std::max(l.activeUnits, inU[b]), l.activeWaters = std::max(l.activeWaters, inW[b]);
            l.activeColumns = std::max(l.activeColumns, 2 * inU[b] + 3 * inW[b]);
            l.pool = std::max(l.pool, aaNbPoolBytes(size_t(inU[b]), size_t(inW[b]))), l.meanSlots += double(units[b] + waters[b]) / v.nBricks;
        }
        return l;
    }

    // Pairs that each brick will have, the largest numbers: outer, inner, special.
    void count(int64_t& outer, int64_t& inner, int64_t& special) const
    {
        const AaNbView& v = view;
        const float     L[3] = {s_.box.box.x, s_.box.box.y, s_.box.box.z};
        std::vector<int64_t> out(v.nBricks, 0), in(v.nBricks, 0), spec(v.nBricks, 0);
        const float reach = v.rOuter + 2.0f * v.rMost;
        int         n[3];
        for (int d = 0; d < 3; ++d) n[d] = std::max(1, std::min(256, int(2.0f * L[d] / reach)));
        std::vector<int> first(size_t(n[0]) * n[1] * n[2] + 1, 0), order(item_.size()), cellOf(item_.size());
        for (size_t k = 0; k < item_.size(); ++k)
        {
            int c = 0;
            for (int d = 0; d < 3; ++d) c = c * n[d] + std::min(int(item_[k].x[d] * n[d]), n[d] - 1);
            cellOf[k] = c, ++first[c + 1];
        }
        for (size_t c = 1; c < first.size(); ++c) first[c] += first[c - 1];
        {
            std::vector<int> at(first.begin(), first.end() - 1);
            for (size_t k = 0; k < item_.size(); ++k) order[at[cellOf[k]]++] = int(k);
        }
        std::vector<AaNbItem> sorted(item_.size());
        for (size_t k = 0; k < order.size(); ++k) sorted[k] = item_[order[k]];
        const auto brickOf = [&](const float (&x)[3]) {
            uint32_t q[3];
            for (int d = 0; d < 3; ++d) q[d] = uint32_t(std::min((x[d] - std::floor(x[d])) * float(kShdBins), float(kShdBins - 1)));
            const int kx = v.nx + 1, ky = v.nx * (v.ny + 1), i = aaNbPart(q[0], planes.data(), v.nx), j = i * v.ny + aaNbPart(q[1], planes.data() + kx + i * (v.ny + 1), v.ny);
            return j * v.nz + aaNbPart(q[2], planes.data() + kx + ky + j * (v.nz + 1), v.nz);
        };
        std::vector<int> steps[3]; // each neighbour cell once, also in small boxes
        for (int d = 0; d < 3; ++d)
        {
            const int far = int(std::ceil(reach / (L[d] / n[d])));
            for (int k = -far; k <= far && int(steps[d].size()) < n[d]; ++k) steps[d].push_back(k);
        }
        const bool fix = !u_.fix.empty();
        for (int c = 0; c + 1 < int(first.size()); ++c)
        {
            const int at[3] = {c / (n[1] * n[2]), c / n[2] % n[1], c % n[2]};
            for (int x : steps[0])
                for (int y : steps[1])
                    for (int z : steps[2])
                    {
                        const int e = (((at[0] + x + 8 * n[0]) % n[0]) * n[1] + (at[1] + y + 8 * n[1]) % n[1]) * n[2] + (at[2] + z + 8 * n[2]) % n[2];
                        if (e < c) continue;
                        for (int i = first[c]; i < first[c + 1]; ++i)
                            for (int j = e == c ? i + 1 : first[e]; j < first[e + 1]; ++j)
                            {
                                const AaNbItem &a = sorted[i], &b = sorted[j];
                                float           mid[3], r2 = 0.0f;
                                for (int d = 0; d < 3; ++d)
                                {
                                    float f = b.x[d] - a.x[d];
                                    f -= std::rint(f);
                                    r2 += f * f * L[d] * L[d], mid[d] = a.x[d] + 0.5f * f;
                                }
                                const float r = a.r + b.r;
                                if (r2 >= (v.rOuter + r) * (v.rOuter + r)) continue;
                                const int k = brickOf(mid);
                                ++out[k], in[k] += r2 < (v.rInner + r) * (v.rInner + r) ? 1 : 0;
                                if (fix && a.unit && b.unit && (u_.fix[order[i]].want & u_.fix[order[j]].own)) ++spec[k];
                            }
                    }
        }
        for (int g = 0; g < u_.n; ++g)
        {
            if (u_.atom[g].y >= 0) ++spec[brickOf(item_[g].x)];
            for (int q = u_.exclStart[g]; q < u_.exclStart[g + 1]; ++q)
            {
                const int j = u_.excl[q].unit;
                float     mid[3];
                if (j < g) continue;
                for (int d = 0; d < 3; ++d)
                {
                    float f = item_[j].x[d] - item_[g].x[d];
                    mid[d]  = item_[g].x[d] + 0.5f * (f - std::rint(f));
                }
                ++spec[brickOf(mid)];
            }
        }
        outer = *std::max_element(out.begin(), out.end()), inner = *std::max_element(in.begin(), in.end()), special = *std::max_element(spec.begin(), spec.end());
    }

    // Capacities for the present grid, with room for what a run changes. False if a kernel would need too much shared memory.
    bool size(const AaNbLoad& l, size_t shared, int perSm)
    {
        AaNbView&  v = view;
        const auto even = [](double n, int most) { return int32_t(std::min<int64_t>((int64_t(n) + 32) / 32 * 32, most)); };
        const double all = double(v.nUnits) + v.nWaters;
        v.capSlots = even(1.25 * l.slots + 32, kNbMaxSlots);
        if (1.2 * l.slots + 32 > kNbMaxSlots) return false;
        v.capActive = even(1.25 * l.active + 32, 2 * kNbMaxActive);
        if (1.2 * l.activeUnits > kNbMaxActive || 1.2 * l.activeWaters > kNbMaxActive) return false;
        const int home = even(1.5 * std::max(double(l.home), all / v.nBricks) + 48, kNbMaxHome);
        v.capUnits = std::min(home, even(v.nUnits + 1.0, kNbMaxHome)), v.capWaters = std::min(home, even(v.nWaters + 1.0, kNbMaxHome));
        int64_t outer, inner, special;
        count(outer, inner, special);
        v.capInner = even(1.4 * double(inner) + 256, 65504);
        if (1.25 * double(inner) > 65504) return false;
        v.capCells   = even(1.45 * double(outer) / kShdCell + 0.8 * v.capSlots + 64, 1 << 20);
        v.capSpecial = v.capPick = even(1.6 * std::max(double(special), 1.3 * double(l.home) * (double(v.exclPairs) / std::max(v.nUnits, 1) + 1.0) * (v.nUnits > 0 ? 1.0 : 0.0)) + 64, 65504);
        v.capCols    = even(v.capInner / kNbRow + 0.85 * 1.25 * l.activeColumns + 32 * kNbKinds + 64, 65504);
        v.capMore    = 0;
        AaNbPruneMem m;
        const size_t pair = (size_t(v.capInner) + kNbRow) * sizeof(uint16_t), x = (size_t(v.capSlots) + 1) * sizeof(float4);
        v.capMore = int32_t(std::min<size_t>(std::max<size_t>(size_t(1.4 * l.more) + 32, pair > x ? (pair - x) / sizeof(float4) : 0), 16383));
        pruneBytes = aaNbPruneLayout(v, nullptr, m);
        // what is left for units and waters in the force kernel, if perSm bricks share a multiprocessor
        const size_t tables = size_t(aaNbMakePool(s_.nTypes, s_.water.ljOnH != 0).x) * 16, share = shared / size_t(perSm);
        if (share < tables + kNbStaticBytes + 16) return false;
        v.pool = int32_t((share - tables - kNbStaticBytes) / 16 * 16);
        return pruneBytes + kNbStaticBytes <= shared && sizeof(AaNbSearchMem) + kNbStaticBytes <= shared && aaNbPlanBytes(v) + kNbStaticBytes <= shared && 1.25 * double(l.pool) <= double(v.pool);
    }

    // Chooses the grid by the time of the force kernel, as aaShdPickGrid does: a brick costs its pairs and, for loading and storing, about as much as 2.7
    // pairs of waters for every slot. Then the real start structure decides whether its bricks fit.
    void choose(const AaNbChoice& want)
    {
        const double L[3] = {s_.box.box.x, s_.box.box.y, s_.box.box.z};
        struct Grid { double cost; int n[3], perSm; };
        std::vector<Grid> grids;
        double            pairs = 0.0; // in units of a pair of waters
        {
            std::vector<double> units(4096, 0.0), waters(4096, 0.0); // 16 cells along each edge: a solute may fill one part of the box only
            for (const AaNbItem& a : item_)
                (a.unit ? units : waters)[(std::min(int(a.x[0] * 16), 15) * 16 + std::min(int(a.x[1] * 16), 15)) * 16 + std::min(int(a.x[2] * 16), 15)] += 1.0;
            const double cell = L[0] * L[1] * L[2] / 4096.0, sphere = 4.0 / 3.0 * kPi * std::pow(double(view.rInner) + 0.22, 3);
            for (int c = 0; c < 4096; ++c) pairs += 0.5 * sphere / cell * (2.3 * units[c] * units[c] + 3.2 * units[c] * waters[c] + 0.85 * waters[c] * waters[c]);
        }
        const double density = double(item_.size()) / (L[0] * L[1] * L[2]);
        for (int perSm = 1; perSm <= 3; ++perSm)
        {
            if (want.perSm > 0 && perSm != want.perSm) continue;
            const double pool = double(card_.sharedBytes) / perSm - 4096.0;
            if (pool < 24000.0) continue;
            for (int x = 1; x <= 160; ++x)
                for (int y = 1; y <= 160; ++y)
                    for (int z = 1; z <= 160; ++z)
                    {
                        if (want.grid[0] > 0 && (x != want.grid[0] || y != want.grid[1] || z != want.grid[2])) continue;
                        const double e[3] = {L[0] / x, L[1] / y, L[2] / z}, n = double(x) * y * z;
                        if (want.grid[0] <= 0 && (e[0] < 0.6 || e[1] < 0.6 || e[2] < 0.6)) break;
                        if (!(widest_[0] * x > 1.1 && widest_[1] * y > 1.1 && widest_[2] * z > 1.1) || n > 1.0e6) continue;
                        const double active = 0.9 * aaShdAround(e, 0.5 * (view.rInner + 0.22), density);
                        if (want.grid[0] <= 0 && active * 85.0 * 1.15 > pool) continue;
                        const double rounds = std::ceil(n / std::max(card_.sms, 1)), one = pairs / n;
                        const double cost = perSm == 1 ? rounds * (1.15 * one + 4.0 * active + 2500.0) + 2500.0 : std::max(rounds, double(perSm)) * (one + 2.7 * active) + 5700.0;
                        grids.push_back({cost, {x, y, z}, perSm});
                    }
        }
        std::sort(grids.begin(), grids.end(), [](const Grid& a, const Grid& b) { return a.cost < b.cost; });
        int tries = 0;
        for (const Grid& g : grids)
        {
            if (++tries > 200) break;
            if (!cut(g.n[0], g.n[1], g.n[2])) continue;
            const AaNbLoad l = load();
            const size_t   tables = size_t(aaNbMakePool(s_.nTypes, s_.water.ljOnH != 0).x) * 16;
            if (1.25 * double(l.pool) + double(tables) + kNbStaticBytes > double(card_.sharedBytes) / g.perSm) continue; // before the pairs are counted
            if (size(l, card_.sharedBytes, g.perSm)) return void((perSm = g.perSm, loads = l));
        }
        throw std::runtime_error("no way to cut the box into bricks that fit this card's shared memory: " + std::to_string(L[0]) + " x " + std::to_string(L[1]) + " x " + std::to_string(L[2]) + " nm");
    }

    std::vector<uint32_t> planes;
    size_t                pruneBytes = 0;
    int                   perSm      = 1;
    AaNbLoad              loads;

private:
    void add(const float4& c, bool unit, float weight)
    {
        AaNbItem a{};
        const float p[3] = {c.x * s_.box.invBox.x, c.y * s_.box.invBox.y, c.z * s_.box.invBox.z};
        for (int d = 0; d < 3; ++d) a.x[d] = std::min(p[d] - std::floor(p[d]), 0.99999994f);
        a.r = c.w, a.weight = weight, a.unit = unit;
        item_.push_back(a);
    }
    const AaSystem&       s_;
    const AaNbUnits&      u_;
    const AaCard          card_;
    std::vector<AaNbItem> item_;
    double                widest_[3];
};

inline AaNbConst aaNbMakeConst(const AaSystem& s, const AaNbWaterFit& smooth)
{
    const AaPhysicsParams& p = s.params;
    const double           S = kShdForceScale;
    AaNbConst              c{};
    c.water  = aaNbMakeWater(p, s.water, aaShdMakeFit(p.ewaldBeta, p.rc2), smooth);
    c.charge = float(double(p.fc) * S), c.q0 = s.water.q0, c.qH = s.water.qH, c.nTypes = s.nTypes;
    if (p.useForceSwitch) c.a6 = float(p.fsA6 / 6.0), c.b6 = float(p.fsB6 / 6.0), c.a12 = float(p.fsA12 / 12.0), c.b12 = float(p.fsB12 / 12.0);
    c.k6 = float(1.0 / (6.0 * S)), c.k12 = float(1.0 / (12.0 * S));
    return c;
}

// ------------------------------------------------------------------------------------------------------ what the step loop uses
class AaPairForces
{
public:
    static constexpr int checkEvery = kNbCheckSteps, rebuildEvery = kNbRebuildSteps;

    AaPairForces() = default;
    AaPairForces(const AaPairForces&) = delete;
    AaPairForces& operator=(const AaPairForces&) = delete;
    ~AaPairForces() { release(); }

    AaNbChoice want; // set before allocate()

    void allocate(const AaSystem& s, const AaCard& card)
    {
        release();
        const float rc = s.params.rc, edge = std::min(s.box.box.x, std::min(s.box.box.y, s.box.box.z));
        if (s.nTypes > kMaxAtomTypes) throw std::runtime_error("more than 256 atom types in use");
        if (s.nSolute + s.nWaters == 0) throw std::runtime_error("the system has no atoms");
        // Joined units need fewer partners, but a small box has no room for their radii.
        double least = 0.985;
        bool   join = want.join != 0;
        for (;;)
        {
            units_       = aaNbMakeUnits(s, join);
            skins_       = aaNbDefaultSkins(s, units_);
            rMost_       = aaNbLargestUnit(s, units_);
            const float room = float(0.5 * least * edge) - rc - 2.0f * rMost_ - 5.0f * kShdMargin;
            if (want.skins.outer > 0.0f) skins_ = want.skins;
            if (skins_.outer <= room) break;
            if (want.skins.outer <= 0.0f && room > 1.8f * skins_.inner)
            {
                skins_.outer = room;
                break;
            }
            if (join && want.join < 0) join = false;
            else if (least < 0.99) least = 0.995;
            else if (want.skins.outer <= 0.0f && room > 0.04f) // lists that last for a few steps only
            {
                skins_.outer = room, skins_.inner = 0.65f * room;
                break;
            }
            else
                throw std::runtime_error("the box is too small for this cutoff: its shortest edge is " + std::to_string(edge) + " nm and has to be "
                                         + std::to_string(2.0f * (rc + 2.0f * rMost_ + (want.skins.outer > 0.0f ? want.skins.outer : 1.8f * skins_.inner)) / float(least)) + " nm");
        }
        const bool hasWater = s.nWaters > 0;
        fit_   = want.smooth && hasWater ? aaNbMakeWaterFit(s.params, s.water) : AaNbWaterFit{};
        c_     = aaNbMakeConst(s, fit_);
        model_ = aaNbModel(s.water), switch_ = s.params.useForceSwitch != 0, params_ = s.params;
        if (units_.rule == kNbGeometric && model_ == kNbThreeLj) throw std::runtime_error("Lennard-Jones on the hydrogens of water needs the Lorentz-Berthelot rule");

        AaNbPlanner plan(s, units_, card, skins_, rMost_, c_.smooth.r0, least);
        plan.choose(want);
        v_     = plan.view;
        perSm_ = plan.perSm, load_ = plan.loads;
        const float dOF = hasWater ? aaNbSiteDistance(s.water) : 0.0f;
        v_.rWater       = rc + 2.0f * v_.dOH + skins_.inner;
        v_.rWaterMiddle = fit_.r0 > 0.0f ? fit_.r0 + 2.0f * v_.dOH + skins_.inner + kShdMargin : 1.0e9f;
        v_.rWaterFar    = fit_.r0 > 0.0f ? rc + v_.dOH + dOF + skins_.inner + kShdMargin : 1.0e9f;
        pool_           = aaNbMakePool(s.nTypes, s.water.ljOnH != 0);
        forceBytes_     = size_t(pool_.x) * 16 + size_t(v_.pool);
        pruneBytes_     = plan.pruneBytes;
        sites_          = s.water.sites;

        const size_t nb = size_t(v_.nBricks), nw = size_t(s.nWaters), ns = size_t(s.nSolute), nu = size_t(units_.n);
        v_.atom = upload(units_.atom), v_.anchor = upload(units_.anchor), v_.reach = upload(units_.reach), v_.types = upload(units_.types);
        v_.selfMask = upload(units_.selfMask), v_.exclStart = upload(units_.exclStart), v_.excl = upload(units_.excl), v_.fix = upload(units_.fix), v_.anchors = upload(units_.anchors);
        v_.planeX = upload(plan.planes), v_.planeY = v_.planeX + v_.nx + 1, v_.planeZ = v_.planeY + v_.nx * (v_.ny + 1);
        v_.order = room<uint32_t>(nb * size_t(v_.capUnits + v_.capWaters)), v_.filled = zeros<uint32_t>(2 * nb), v_.home = zeros<int4>(nb);
        v_.unitOrder = zeros<int32_t>(nu), v_.sphere = zeros<float4>(nu), v_.tmpX = zeros<float4>(ns), v_.tmpId = zeros<int32_t>(nw);
        for (float4*& p : v_.tmpW) p = zeros<float4>(nw);
        v_.outer = zeros<int4>(nb), v_.inner = zeros<int4>(nb), v_.parts = zeros<uint4>(2 * nb), v_.cost = zeros<uint32_t>(nb);
        v_.slot = room<uint32_t>(nb * size_t(v_.capSlots)), v_.cell = room<uint4>(nb * size_t(v_.capCells)), v_.special = room<uint2>(nb * size_t(v_.capSpecial));
        v_.active = room<uint32_t>(nb * size_t(v_.capActive)), v_.head = room<uint32_t>(nb * size_t(v_.capCols)), v_.cols = room<uint4>(2 * nb * size_t(v_.capCols));
        v_.pick = room<uint2>(nb * size_t(v_.capPick));
        v_.refOuterW = zeros<float4>(nw), v_.refInnerW = zeros<float4>(nw), v_.refOuterS = zeros<float4>(ns), v_.refInnerS = zeros<float4>(ns);
        v_.skinFlags = zeros<uint32_t>(4), v_.ways = zeros<uint32_t>(2 * kNbWays);
        v_.stale = zeros<int32_t>(1), v_.done = zeros<int32_t>(1), v_.found = zeros<int32_t>(1);

        // Lennard-Jones: the numbers of the rule, then 6 C6 and 12 C12 with the oxygen of a water, then with its hydrogens, both scaled
        std::vector<float2> lj(units_.lj);
        for (int type : {s.water.typeO, s.water.typeH})
            for (int k = 0; k < s.nTypes; ++k)
            {
                const size_t at = size_t(k) * s.nTypes + type;
                lj.push_back(make_float2(6.0f * kShdForceScale * s.c6[at], 12.0f * kShdForceScale * s.c12[at]));
            }
        d_lj_ = upload(lj);
        check(cudaStreamSynchronize(nullptr));

        limit(aaNbPlanKernel, aaNbPlanBytes(v_)), limit(aaNbSearchKernel, sizeof(AaNbSearchMem)), limit(aaNbPruneKernel, pruneBytes_);
        kernels(false, [&](auto k) { k.limit(*this); });
        kernels(true, [&](auto k) { k.limit(*this); });
    }

    // The first list. May wait; the pointers stay the same for the whole run.
    void start(const AaWaterArrays& W, const AaSoluteArrays& S, AaBoxState* d_box, AaAccumulatorsV3* d_acc, cudaStream_t stream)
    {
        W_ = W, S_ = S, d_box_ = d_box, d_acc_ = &d_acc->base;
        rebuild(0, stream);
        prune(kNbAlways, stream);
    }

    // The two halves of enqueueLists, for a step loop that calls them one after the other.
    void enqueueCheck(cudaStream_t stream) const { skin(stream), prune(kNbIfPrune, stream); }
    void enqueueRebuild(cudaStream_t stream) const { rebuild(1, stream), prune(kNbIfAny, stream); }
    // The same with one launch less on steps with a rebuild.
    void enqueueLists(const AaStepV3& k, cudaStream_t stream) const
    {
        if (k.check) skin(stream);
        if (k.rebuild) enqueueRebuild(stream);
        else if (k.check) prune(kNbIfPrune, stream);
    }

    void enqueueForces(const AaStepV3& k, cudaStream_t stream) const
    {
        kernels(k.energies, [&](auto f) { f.launch(*this, stream); });
    }

    size_t            deviceBytes() const { return bytes_; }
    const AaNbView&   view() const { return v_; }
    const AaNbUnits&  units() const { return units_; }
    const AaNbSkins&  skins() const { return skins_; }
    const AaNbLoad&   load() const { return load_; } // of the start structure
    const AaNbConst&  constants() const { return c_; }
    int               bricksPerSm() const { return perSm_; }
    size_t            forceBytes() const { return forceBytes_; }
    size_t            pruneBytes() const { return pruneBytes_; }

    // Calls f(a, b, kind, excluded) for every pair of atoms in the lists: canonical numbers, for a water nSolute + sites * w + site, M sites included.
    // kind: AaNbKind, kNbKinds for a special pair; the outer list has no kinds (-1). For tests; waits for the stream.
    template<class F>
    void visitPairs(bool innerList, cudaStream_t stream, F&& f) const
    {
        const auto get = [&](auto* d, size_t n) {
            std::vector<std::decay_t<decltype(*d)>> h(n);
            if (n) check(cudaMemcpyAsync(h.data(), d, n * sizeof(h[0]), cudaMemcpyDeviceToHost, stream)), check(cudaStreamSynchronize(stream));
            return h;
        };
        const size_t nb   = size_t(v_.nBricks);
        const auto   orig = get(W_.origIdx, size_t(v_.nWaters));
        const auto   size = get(innerList ? v_.inner : v_.outer, nb);
        const auto   parts = get(v_.parts, 2 * nb);
        const auto   atoms = [&](bool unit, uint32_t id, int (&a)[4]) {
            if (unit) a[0] = units_.atom[id].x, a[1] = units_.atom[id].y, a[2] = units_.atom[id].z, a[3] = units_.atom[id].w;
            else
                for (int k = 0; k < 4; ++k) a[k] = k < sites_ ? v_.nSolute + sites_ * orig[id] + k : -1;
        };
        const auto pair = [&](bool unitI, uint32_t i, bool unitJ, uint32_t j, int kind, uint32_t masks) {
            int a[4], b[4];
            atoms(unitI, i, a), atoms(unitJ, j, b);
            for (int p = 0; p < 4; ++p)
                for (int q = 0; q < 4; ++q)
                    if (a[p] >= 0 && b[q] >= 0 && !(masks >> (16 + 4 * p + q) & 1u)) f(a[p], b[q], kind, bool(masks >> (4 * p + q) & 1u));
        };
        for (size_t k = 0; k < nb; ++k)
        {
            if (innerList)
            {
                const auto slot = get(v_.active + k * v_.capActive, size_t(size[k].x + size[k].y));
                const auto head = get(v_.head + k * v_.capCols, size_t(v_.capCols));
                const auto cols = get(v_.cols + 2 * k * v_.capCols, 2 * size_t(v_.capCols));
                const uint32_t many[8] = {parts[2 * k].x, parts[2 * k].y, parts[2 * k].z, parts[2 * k].w, parts[2 * k + 1].x, parts[2 * k + 1].y, parts[2 * k + 1].z, parts[2 * k + 1].w};
                size_t c = 0;
                for (int kind = 0; kind < kNbKinds; ++kind)
                {
                    const bool unitI = kind < kNbNear, unitJ = kind < kNbWaterNear;
                    for (uint32_t end = uint32_t(c) + 32u * (many[kind] & 0xffffu); c < end; ++c)
                    {
                        const uint32_t i = (head[c] & 0xffffu) + (unitI ? 0u : uint32_t(size[k].x)), n = head[c] >> 16;
                        for (uint32_t q = 0; q < n; ++q)
                        {
                            const uint4    w = cols[c / 32 * 64 + (q < 8 ? 0 : 32) + c % 32];
                            const uint32_t x = (q % 8) / 2 == 0 ? w.x : (q % 8) / 2 == 1 ? w.y : (q % 8) / 2 == 2 ? w.z : w.w, j = (q & 1u ? x >> 16 : x & 0xffffu) + (unitJ ? 0u : uint32_t(size[k].x));
                            pair(unitI, slot[i] & kShdWaterMask, unitJ, slot[j] & kShdWaterMask, kind, 0u);
                        }
                    }
                }
                for (const uint2& e : get(v_.pick + k * v_.capPick, size_t(many[7]))) pair(true, slot[e.x & 0xffffu] & kShdWaterMask, true, slot[e.x >> 16] & kShdWaterMask, kNbKinds, e.y);
            }
            else
            {
                const auto slot = get(v_.slot + k * v_.capSlots, size_t(size[k].y));
                const int  wS = (size[k].x + 31) / 32 * 32;
                for (const uint4& e : get(v_.cell + k * v_.capCells, size_t(size[k].z)))
                {
                    const uint32_t p[8] = {e.x & 0xffffu, e.x >> 16, e.y & 0xffffu, e.y >> 16, e.z & 0xffffu, e.z >> 16, e.w & 0xffffu, e.w >> 16};
                    for (int q = 1; q < 8; ++q)
                        if (p[q] != uint32_t(v_.capSlots)) pair(int(p[0]) < wS, slot[p[0]] & kShdWaterMask, int(p[q]) < wS, slot[p[q]] & kShdWaterMask, -1, 0u);
                }
                for (const uint2& e : get(v_.special + k * v_.capSpecial, size_t(size[k].w))) pair(true, slot[e.x & 0xffffu] & kShdWaterMask, true, slot[e.x >> 16] & kShdWaterMask, kNbKinds, e.y);
            }
        }
    }

private:
    template<bool EV, int Model, int Rule, bool Switch>
    struct Force
    {
        static void limit(const AaPairForces& a) { a.limit(aaNbForceKernel<EV, Model, Rule, Switch>, a.forceBytes_); }
        static void launch(const AaPairForces& a, cudaStream_t stream)
        {
            const AaNbView& v = a.v_;
            aaNbForceKernel<EV, Model, Rule, Switch><<<v.nBricks, 512, a.forceBytes_, stream>>>(a.W_, a.S_, v, a.pool_, a.d_lj_, a.d_box_, a.c_, a.params_, a.d_acc_);
        }
    };
    // The kernel for this system. Without a force switch its constants are zero, so the kernels with one serve as well where nobody needs the last percent.
    template<class F>
    void kernels(bool ev, F&& f) const
    {
        const bool plain = !switch_;
        if (units_.rule == kNbGeometric)
        {
            if (model_ == kNbFour) ev ? f(Force<true, kNbFour, kNbGeometric, true>{}) : f(Force<false, kNbFour, kNbGeometric, true>{});
            else ev ? f(Force<true, kNbThree, kNbGeometric, true>{}) : f(Force<false, kNbThree, kNbGeometric, true>{});
        }
        else if (model_ == kNbFour) ev ? f(Force<true, kNbFour, kNbLorentz, true>{}) : plain ? f(Force<false, kNbFour, kNbLorentz, false>{}) : f(Force<false, kNbFour, kNbLorentz, true>{});
        else if (model_ == kNbThreeLj) ev ? f(Force<true, kNbThreeLj, kNbLorentz, true>{}) : f(Force<false, kNbThreeLj, kNbLorentz, true>{});
        else ev ? f(Force<true, kNbThree, kNbLorentz, true>{}) : plain ? f(Force<false, kNbThree, kNbLorentz, false>{}) : f(Force<false, kNbThree, kNbLorentz, true>{});
    }

    void skin(cudaStream_t stream) const { aaNbSkinKernel<<<(v_.nWaters + v_.nAnchors + kShdBlock - 1) / kShdBlock, kShdBlock, 0, stream>>>(W_, S_, v_); }
    void rebuild(int conditional, cudaStream_t stream) const
    {
        aaNbPlanKernel<<<(v_.nWaters + v_.nUnits + kShdBlock - 1) / kShdBlock, kShdBlock, aaNbPlanBytes(v_), stream>>>(W_, S_, v_, d_box_, conditional, d_acc_);
        aaNbSortKernel<<<v_.nBricks, kShdBlock, 0, stream>>>(W_, S_, v_, d_box_, conditional);
        aaNbSearchKernel<<<v_.nBricks, 512, sizeof(AaNbSearchMem), stream>>>(W_, S_, v_, d_box_, conditional, d_acc_);
    }
    void prune(int when, cudaStream_t stream) const { aaNbPruneKernel<<<v_.nBricks, 512, pruneBytes_, stream>>>(W_, S_, v_, d_box_, when, d_acc_); }

    static void check(cudaError_t e)
    {
        if (e != cudaSuccess) throw std::runtime_error(std::string("pair forces: ") + cudaGetErrorString(e));
    }
    template<class Kernel>
    static void limit(Kernel* kernel, size_t bytes)
    {
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    }
    template<class T>
    T* room(size_t n)
    {
        void* p = nullptr;
        if (n == 0) return nullptr;
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) throw std::runtime_error("not enough memory on the card for the pair lists (" + std::to_string((bytes_ + n * sizeof(T)) >> 20) + " MB asked for so far)");
        owned_.push_back(p), bytes_ += n * sizeof(T);
        return static_cast<T*>(p);
    }
    template<class T>
    T* zeros(size_t n)
    {
        T* const p = room<T>(n);
        if (p) check(cudaMemsetAsync(p, 0, n * sizeof(T), nullptr));
        return p;
    }
    template<class T>
    T* upload(const std::vector<T>& v)
    {
        T* const p = room<T>(v.size());
        if (p) check(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, nullptr)), check(cudaStreamSynchronize(nullptr));
        return p;
    }
    void release()
    {
        for (void* p : owned_) cudaFree(p);
        owned_.clear(), bytes_ = 0;
    }

    AaNbUnits         units_;
    AaNbSkins         skins_{};
    AaNbLoad          load_{};
    AaNbWaterFit      fit_{};
    AaNbConst         c_{};
    AaNbView          v_{};
    AaNbPool          pool_{};
    AaPhysicsParams   params_{};
    float             rMost_ = 0.0f;
    int               model_ = kNbThree, sites_ = 3, perSm_ = 1;
    bool              switch_ = false;
    size_t            forceBytes_ = 0, pruneBytes_ = 0, bytes_ = 0;
    float2*           d_lj_ = nullptr;
    AaWaterArrays     W_{};
    AaSoluteArrays    S_{};
    AaBoxState*       d_box_ = nullptr;
    AaAccumulators*   d_acc_ = nullptr;
    std::vector<void*> owned_;
};

static_assert(sizeof(AaNbView) + sizeof(AaNbConst) + sizeof(AaPhysicsParams) + sizeof(AaWaterArrays) + sizeof(AaSoluteArrays) + 64 < 4096, "arguments of a kernel");

#endif // __CUDACC__

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_SOLUTE_SHD_CUH
