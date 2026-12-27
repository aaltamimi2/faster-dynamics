// AA-v3 short-range forces of everything (ATLAS): one kernel for solute and water, from the brick list of aa_v3_shd_list.cuh.
//
// One block works on one brick. It keeps the units and waters that the brick sees in shared memory, in the periodic image in which they are near the
// brick, so no pair needs a minimum image, and with positions from the middle of the brick, which loses nothing: distances and M sites in a box of 20 nm
// are as good as in one of 3 nm. A warp takes one chunk of columns after the other: 32 units or waters i with up to eight partners each. As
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

#include <array>

namespace gmx5x
{
namespace aa
{
namespace v3
{

#ifdef __CUDACC__

constexpr float kNbPairLimit = 16384.0f * kShdForceScale;
constexpr size_t kNbStaticBytes = 1536; // more than the __shared__ arrays of a kernel here take besides the memory asked for at launch
enum AaNbOut : int // what the force kernel returns besides the forces
{
    kNbForces   = 0,
    kNbVirial   = 1, // for the barostat: hardly slower, because all of it comes from the sums at the end
    kNbEnergies = 2, // energies and the virial
};
// Atoms of a unit i that a thread takes at a time. With all four a thread needs more than the 64 registers that it has when 1024 of them share a
// multiprocessor (or the 128 of the 512 with energies); with two it goes through its partners twice.
template<bool EV, bool Careful = false>
constexpr int kNbOwn = Careful && !EV ? 1 : 2;
template<bool EV>
constexpr int kNbMostThreads = EV ? 512 : 1024;

struct AaNbConst
{
    AaNbWater   water;
    float       charge;             // Coulomb constant times kShdForceScale
    float       q0, qH;             // charges of a water
    float       a6, b6, a12, b12;   // force switch: (C12 (a12 + b12 d) - C6 (a6 + b6 d)) d^2 / r for 12 C12 and 6 C6
    float       k6, k12;            // turn the scaled 6 C6 and 12 C12 back into C6 and C12
    int         nTypes;
};

// Shared memory of a block: this, then per water 18 words, the positions of O, H1 and H2 and the forces on them; four positions with charges per unit; per
// unit 13 words, the forces on four atoms and their types; from a fixed place on the tables of the types. The waters come before the units, so that the
// loops over them, the largest part of the work, need no register for their place. `__shared__` variables would need one for their address on sm_90.
struct alignas(16) AaNbForceMem
{
    volatile int here[8]; // read again where they are needed, so they take no registers in the pair loops: the brick, its units, waters of its own, special
                          // pairs, waters, second time, places of the units and of their forces
    uint32_t     part[9]; // chunks of each stage, and those of them with more than 8 rows << 16
    int          next;    // piece of work
    int          large;   // there was a force too large for the integers
    float        loose[6]; // virial of such forces
};
struct AaNbPool // places in bytes
{
    int lj, ljO, ljH;
    static AA_HD int units(int waters) { return int(sizeof(AaNbForceMem)) + (waters * kNbWaterBytes + 15) / 16 * 16; }
    static AA_HD int unitForces(int waters, int units) { return AaNbPool::units(waters) + 64 * units; }
};
AA_HD int aaNbTableBytes(int nTypes) { return (nTypes * int(sizeof(float2)) + 15) / 16 * 16; }
AA_HD int aaNbFixedBytes(int nTypes, bool ljOnH) { return int(sizeof(AaNbForceMem)) + (ljOnH ? 3 : 2) * aaNbTableBytes(nTypes); } // all but units and waters
inline AaNbPool aaNbMakePool(int nTypes, size_t itemBytes) // room for units and waters, a multiple of 16
{
    const int table = aaNbTableBytes(nTypes), first = int(sizeof(AaNbForceMem) + itemBytes);
    return {first, first + table, first + 2 * table};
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

// Atoms of unit i (positions and scaled charges x, constants l, types ti, forces f in integer units) with the first `Partners` atoms y of unit j, types tj. `give(b, gx, gy, gz)`
// takes the force of i on atom b, which acts on it with the opposite sign. Special: `masks` are those of AaNbView::special. Returns false if an excluded
// pair is beyond the cutoff.
template<bool EV, int Rule, bool Switch, bool Special, int Partners, int Own, class Give>
AA_D bool aaNbUnitPair(const AaNbConst& c, const AaPhysicsParams& p, const AaSoluteArrays& S, const float4 (&x)[Own], const float2 (&l)[Own], const uint8_t* ti, const float4* y, const uint8_t* tj, const float2* lj, uint32_t masks, float (&f)[3 * Own], float (&e)[3], Give&& give)
{
    bool found = true;
#pragma unroll (Special ? 1 : Partners) // two at once would take more registers than there are, for the values from the tables
    for (int b = 0; b < Partners; ++b)
    {
        const float4 yb = y[b];
        const float2 lb = lj[tj[b]];
        float        gx = 0.0f, gy = 0.0f, gz = 0.0f;
#pragma unroll
        for (int a = 0; a < Own; ++a)
        {
            const float dx = x[a].x - yb.x, dy = x[a].y - yb.y, dz = x[a].z - yb.z;
            const float r2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx)), qq = x[a].w * yb.w;
            float       s6, s12, s;
            if (Special)
            {
                const int at = int(ti[a]) * c.nTypes + int(tj[b]); // below 2^16
                s6 = S.c6Table[at] * (6.0f * kShdForceScale), s12 = S.c12Table[at] * (12.0f * kShdForceScale);
            }
            else if (Rule == kNbLorentz)
            {
                const float r = l[a].x + lb.x, r3 = r * r * r, r6 = r3 * r3;
                s6 = l[a].y * lb.y * r6, s12 = 2.0f * s6 * r6;
            }
            else s6 = l[a].x * lb.x, s12 = l[a].y * lb.y;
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
                    float       k = 0.0f;
                    const float z = aaEwaldExclKernel<true>(r2, aaRsqrtf(r2), p.ewaldBeta, p.ewaldBeta2, p.ewaldBeta3, k);
                    s = qq * z, e[2] = fmaf(qq * kShdForceUnit, k, e[2]);
                }
                else e[1] = fmaf(qq * kShdForceUnit, ri - aaShdPolynomial(c.water.fit.energy, t) - c.water.shift, e[1]);
            }
            f[3 * a] = fmaf(s, dx, f[3 * a]), f[3 * a + 1] = fmaf(s, dy, f[3 * a + 1]), f[3 * a + 2] = fmaf(s, dz, f[3 * a + 2]);
            gx = fmaf(s, dx, gx), gy = fmaf(s, dy, gy), gz = fmaf(s, dz, gz);
        }
        give(b, gx, gy, gz);
    }
    return found;
}

// Atoms of unit i with water j; lo and lh: scaled 6 C6 and 12 C12 of its atoms with O and H of the water. `site` and `give` as in aaNbWaterPair.
// The compiler for sm_90 needs one register more than the others for the loop over the partners, so two things are written differently there. Results: the same but
// for the rounding of a product.
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900) || defined(ATLAS_NB_TIGHT)
constexpr bool kNbTight = true;
#else
constexpr bool kNbTight = false;
#endif
template<bool EV, int Model, bool Switch, int Own, class Site, class Give>
AA_D void aaNbUnitWater(const AaNbConst& c, const AaPhysicsParams& p, const float4 (&x)[Own], const float2 (&lo)[Own], const float2 (&lh)[Own], float (&f)[3 * Own], float (&e)[3], Site&& site, Give&& give)
{
    constexpr bool Four = Model == kNbFour;
    constexpr bool kChargeLast = kNbTight && !Four; // else the products of all atoms with a charge of the water stay in registers
    float3         m = make_float3(0.0f, 0.0f, 0.0f), o = m, h = m; // position of M; forces on O and on each H from the one on M
    if (Four)
    {
        const float3 y0 = site(0), y1 = site(1), y2 = site(2);
#pragma unroll
        for (int a = 0; a < Own; ++a) // the oxygen has no charge
        {
            const float dx = x[a].x - y0.x, dy = x[a].y - y0.y, dz = x[a].z - y0.z, r2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
            const bool  in = r2 < c.water.rc2;
            float       s = aaNbLjForce<EV, Switch>(c, p, lo[a].x, lo[a].y, r2, aaShdRsqrt(r2), in, e[0]);
            s = in ? s : 0.0f;
            f[3 * a] = fmaf(s, dx, f[3 * a]), f[3 * a + 1] = fmaf(s, dy, f[3 * a + 1]), f[3 * a + 2] = fmaf(s, dz, f[3 * a + 2]);
            o.x = fmaf(s, dx, o.x), o.y = fmaf(s, dy, o.y), o.z = fmaf(s, dz, o.z);
        }
        m = make_float3(fmaf(c.water.a, (y1.x - y0.x) + (y2.x - y0.x), y0.x), fmaf(c.water.a, (y1.y - y0.y) + (y2.y - y0.y), y0.y), fmaf(c.water.a, (y1.z - y0.z) + (y2.z - y0.z), y0.z));
    }
#pragma unroll
    for (int b = 0; b < 3; ++b)
    {
        const float3 y = Four && b == 0 ? m : site(b);
        float        gx = 0.0f, gy = 0.0f, gz = 0.0f;
#pragma unroll
        for (int a = 0; a < Own; ++a)
        {
            const float dx = x[a].x - y.x, dy = x[a].y - y.y, dz = x[a].z - y.z, r2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx)), qw = b == 0 ? c.q0 : c.qH, qq = x[a].w * qw;
            const float ri = aaShdRsqrt(r2), t = fmaf(r2, c.water.fit.scale, -1.0f);
            const bool  in = r2 < c.water.rc2;
            const float pme = fmaf(ri, ri * ri, -aaShdPolynomial(c.water.fit.force, t));
            float       s   = kChargeLast ? x[a].w * (qw * pme) : qq * pme;
            if ((!Four && b == 0) || Model == kNbThreeLj) s += aaNbLjForce<EV, Switch>(c, p, b == 0 ? lo[a].x : lh[a].x, b == 0 ? lo[a].y : lh[a].y, r2, ri, in, e[0]);
            if (EV) e[1] = fmaf(qq * kShdForceUnit, in ? ri - aaShdPolynomial(c.water.fit.energy, t) - c.water.shift : 0.0f, e[1]);
            s = in ? s : 0.0f;
            f[3 * a] = fmaf(s, dx, f[3 * a]), f[3 * a + 1] = fmaf(s, dy, f[3 * a + 1]), f[3 * a + 2] = fmaf(s, dz, f[3 * a + 2]);
            gx = fmaf(s, dx, gx), gy = fmaf(s, dy, gy), gz = fmaf(s, dz, gz);
        }
        if (Four)
        {
            if (b == 0) h = make_float3(c.water.a * gx, c.water.a * gy, c.water.a * gz), gx += o.x - 2.0f * h.x, gy += o.y - 2.0f * h.y, gz += o.z - 2.0f * h.z;
            else gx += h.x, gy += h.y, gz += h.z;
        }
        give(b, gx, gy, gz);
    }
}

// Other work in the launch of the force kernel, see AaPmePhases: a guest needs blocks() more blocks, and every block of the launch calls place() first. It returns the
// number of the block among those for bricks, or -1 for a block that was one of the guest's. tilt() is how the kernel sees the box: AaNoTilt from a guest that is built for
// rectangular ones only.
struct AaNbNoGuest
{
    __host__ __device__ int blocks() const { return 0; }
    AA_D AaTilt tilt(const AaTilt& t) const { return t; }
    template<int Out>
    AA_D int place(int block) const { return block; }
};
template<int Out, int Model, int Rule, bool Switch, class Guest>
__global__ void __launch_bounds__((kNbMostThreads<Out == kNbEnergies>), 1) aaNbForceKernel(AaWaterArrays W, AaSoluteArrays S, AaNbView v, AaNbPool pool, const float2* __restrict__ d_lj, const AaBoxState* __restrict__ d_box, AaNbConst c, AaPhysicsParams p, AaAccumulators* __restrict__ d_acc, const Guest guest)
{
    const int place = guest.template place<Out>(int(blockIdx.x));
    if (place < 0) return;
    constexpr bool      EV = Out == kNbEnergies, Vir = Out != kNbForces;
    AaNbForceMem&         mem = *reinterpret_cast<AaNbForceMem*>(aaShdMem);
    const int             t = threadIdx.x, T = blockDim.x, lane = t & 31, brick = int(v.launch[place]);
    const AaBoxState      box = *d_box;
    const auto            tilt = guest.tilt(v.tilt);
    const int4            size = v.inner[brick]; // units, waters, those of the brick itself
    const uint32_t* const active = v.active + size_t(brick) * v.capActive;
    const int             nU = size.x, nW = size.y, nTypes = v.nTypes;
    uint32_t lo[3], hi[3];
    aaNbBrickBins(v, brick, lo, hi);
    const auto   middle = [&](int d, float edge) { return rintf(float(lo[d] + hi[d]) * edge * (128.0f / kShdBins)) * (1.0f / 256.0f); }; // to 2^-8 nm, so that middle - shift is exact
    const float3 mid = make_float3(middle(0, box.box.x), middle(1, box.box.y), middle(2, box.box.z));
    char* const     s_mem = reinterpret_cast<char*>(aaShdMem);
    float* const    w     = reinterpret_cast<float*>(s_mem + sizeof(AaNbForceMem)); // the waters
    float2* const   s_lj  = reinterpret_cast<float2*>(s_mem + pool.lj);
    float2* const   s_ljO = reinterpret_cast<float2*>(s_mem + pool.ljO);
    float2* const   s_ljH = reinterpret_cast<float2*>(s_mem + pool.ljH);
    const auto      unitSites = [&] { return reinterpret_cast<float4*>(s_mem + mem.here[6]); }; // after the first barrier
    const auto      unitWords = [&] { return reinterpret_cast<int*>(s_mem + mem.here[7]); };

    if (Vir && !EV && t < 6) mem.loose[t] = 0.0f;
    if (t == 0)
    {
        // The warps take turns, the expensive work first: columns of units, special pairs, the waters of this brick themselves, columns of waters.
        const uint4 p0 = v.parts[2 * brick], p1 = v.parts[2 * brick + 1];
        mem.next = 0, mem.large = 0, mem.here[0] = brick, mem.here[1] = nU, mem.here[2] = size.w, mem.here[3] = int(p1.w), mem.here[4] = nW, mem.here[5] = EV, mem.here[6] = AaNbPool::units(nW), mem.here[7] = AaNbPool::unitForces(nW, nU);
        mem.part[0] = p0.x, mem.part[1] = p0.y, mem.part[2] = p0.z, mem.part[3] = p0.w, mem.part[4] = (p1.w + 31u) / 32u, mem.part[5] = uint32_t(size.w + 31) / 32u, mem.part[6] = p1.x, mem.part[7] = p1.y, mem.part[8] = p1.z;
    }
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
        const uint32_t slot = active[s], u = slot & kNbIdMask;
        const float3   k = aaNbShift(slot, box.box, tilt), o = make_float3(mid.x - k.x, mid.y - k.y, mid.z - k.z); // first these two: x is small where k is not 0
        const float3   e = aaNbLost(mid, k, o, tilt);
        const int4     at = v.atom[u];
        const int      atom[4] = {at.x, at.y, at.z, at.w};
        float4* const  to = reinterpret_cast<float4*>(s_mem + AaNbPool::units(nW)) + 4 * s;
        int* const     f = reinterpret_cast<int*>(s_mem + AaNbPool::unitForces(nW, nU)) + 13 * s;
        f[12] = int(v.types[u]);
#pragma unroll
        for (int a = 0; a < 4; ++a)
        {
            // no atom: so far from everything, also from other missing ones, that no pair is in range
            float4 x = make_float4(1.0e15f * float(4 * s + a + 1), 0.0f, 0.0f, 0.0f);
            if (atom[a] >= 0) x = S.xq[atom[a]], x.x = (x.x - o.x) - e.x, x.y = (x.y - o.y) - e.y, x.z = (x.z - o.z) - e.z;
            to[a] = x;
        }
#pragma unroll
        for (int q = 0; q < 12; ++q) f[q] = 0;
    }
    for (int s = t; s < nW; s += T)
    {
        const uint32_t slot = active[nU + s], id = slot & kNbIdMask;
        const float3   k = aaNbShift(slot, box.box, tilt), o = make_float3(mid.x - k.x, mid.y - k.y, mid.z - k.z), e = aaNbLost(mid, k, o, tilt);
        const float4   x = W.wO[id], h1 = W.wH1[id], h2 = W.wH2[id];
        float* const   to = w + 18 * s;
        to[0] = (x.x - o.x) - e.x, to[1] = (x.y - o.y) - e.y, to[2] = (x.z - o.z) - e.z, to[3] = (h1.x - o.x) - e.x, to[4] = (h1.y - o.y) - e.y, to[5] = (h1.z - o.z) - e.z;
        to[6] = (h2.x - o.x) - e.x, to[7] = (h2.y - o.y) - e.y, to[8] = (h2.z - o.z) - e.z;
#pragma unroll
        for (int q = 9; q < 18; ++q) to[q] = 0.0f; // integers from now on
    }
    __syncthreads();

    AaShdSum     sum[Vir ? 9 : 1] = {}; // LJ, Coulomb, exclusions, x F
    const auto   fail  = [&](uint32_t flag) { atomicOr(&d_acc->overflowFlags, int(flag)); }; // at once: a variable for it would take a register in all loops
    const auto   virial = [&](const float3& x, float fx, float fy, float fz) {
        if constexpr (Vir)
        {
            aaShdAddProduct(sum[3], x.x, fx), aaShdAddProduct(sum[4], x.y, fy), aaShdAddProduct(sum[5], x.z, fz);
            aaShdAddProduct(sum[6], x.x, fy), aaShdAddProduct(sum[7], x.x, fz), aaShdAddProduct(sum[8], x.y, fz);
        }
    };
    // `g`: unitWords
    const auto site = [&](int j, int b) { return make_float3(w[18 * j + 3 * b], w[18 * j + 3 * b + 1], w[18 * j + 3 * b + 2]); }; // position of O, H1 or H2 of a water
    const auto pull = [&](int j, int b) { // and the force on it
        return kNbTight ? reinterpret_cast<int*>(s_mem + kNbWaterBytes * j) + int(sizeof(AaNbForceMem) / 4) + 9 + 3 * b : reinterpret_cast<int*>(w) + 18 * j + 9 + 3 * b;
    };
    const auto typesOf = [](const int* g, int i) { return reinterpret_cast<const uint8_t*>(g + 13 * i + 12); }; // four bytes
    const auto slotOf = [&](int k) { return v.active[size_t(mem.here[0]) * v.capActive + k] & kNbIdMask; };
    const auto largest = [](float x, float y, float z) { return fmaxf(fabsf(x), fmaxf(fabsf(y), fabsf(z))); };
    const auto add = [](int* to, float fx, float fy, float fz) { atomicAdd(to, __float2int_rn(fx)), atomicAdd(to + 1, __float2int_rn(fy)), atomicAdd(to + 2, __float2int_rn(fz)); };

    // What a thread has to know of its column in the pair loops, in one register `state`: how many partners are left of the four whose numbers it has read
    // (bits 0 to 2) and how many the next four are (3 to 5), whether these are the second four (6), whether there is a column at all (7), its unit or
    // water i (8 to 17), its place `half` (18 to 30), and whether a force was too large (31).
    constexpr uint32_t kSecond = 1u << 6, kColumn = 1u << 7, kLarge = 1u << 31;
    static_assert(kNbMaxActive < 1024, "ten bits for i");
    const auto numberOf = [](uint32_t state) { return int(state >> 8 & 1023u); };
    // Forces are added up as integers. In simulations none is too large for that, but in a structure before its minimization some are. The pair loops
    // only notice it (mem.large): then the brick does all of its pairs again, `Careful`, and what is too large goes to global memory. So the loops that
    // matter have neither the branches nor the registers for it. With energies all pairs are done carefully at once.
    const auto virialAtOnce = [&](const float3& x, float fx, float fy, float fz) {
        if constexpr (EV) virial(x, fx, fy, fz);
        else if constexpr (Vir) // sums would take registers in all loops
        {
            atomicAdd(&mem.loose[0], x.x * fx), atomicAdd(&mem.loose[1], x.y * fy), atomicAdd(&mem.loose[2], x.z * fz);
            atomicAdd(&mem.loose[3], x.x * fy), atomicAdd(&mem.loose[4], x.x * fz), atomicAdd(&mem.loose[5], x.y * fz);
        }
    };
    const auto addWater = [&](int j, int b, float fx, float fy, float fz) {
        if (!(largest(fx, fy, fz) < 1.0e30f)) fail(kFlagNonFinite);
        const uint32_t id = slotOf(mem.here[1] + j);
        float4* const  to = b == 0 ? W.fNbO : b == 1 ? W.fNbH1 : W.fNbH2;
        atomicAdd(&to[id].x, fx * kShdForceUnit), atomicAdd(&to[id].y, fy * kShdForceUnit), atomicAdd(&to[id].z, fz * kShdForceUnit);
        virialAtOnce(site(j, b), fx, fy, fz);
    };
    const auto addAtom = [&](int j, int b, float fx, float fy, float fz) {
        if (!(largest(fx, fy, fz) < 1.0e30f)) fail(kFlagNonFinite);
        const int4 at = v.atom[slotOf(j)];
        const int  atom = b == 0 ? at.x : b == 1 ? at.y : b == 2 ? at.z : at.w;
        if (atom < 0) return;
        atomicAdd(&S.fNb[atom].x, fx * kShdForceUnit), atomicAdd(&S.fNb[atom].y, fy * kShdForceUnit), atomicAdd(&S.fNb[atom].z, fz * kShdForceUnit);
        const float4 x = unitSites()[4 * j + b];
        virialAtOnce(make_float3(x.x, x.y, x.z), fx, fy, fz);
    };
    // the forces f on atoms of unit i, from atom `from` on
    const auto keepUnit = [&](auto careful, uint32_t& state, int i, int from, const auto& f) {
        int* const g = unitWords() + 13 * i;
#pragma unroll
        for (int a = 0; a < int(sizeof(f) / 12); ++a)
        {
            const float fx = f[3 * a], fy = f[3 * a + 1], fz = f[3 * a + 2];
            const bool  over = !(largest(fx, fy, fz) < kShdForceLimit);
            if constexpr (decltype(careful)::value)
            {
                if (over) addAtom(i, from + a, fx, fy, fz);
                else add(g + 3 * (from + a), fx, fy, fz);
            }
            else state |= over ? kLarge : 0u, add(g + 3 * (from + a), fx, fy, fz);
        }
    };
    // takes the force of a unit on atom b of unit j
    const auto giveUnit = [&](auto careful, uint32_t& state, int* g, int j) {
        return [&, g, j](int b, float gx, float gy, float gz) {
            const bool over = !(largest(gx, gy, gz) < kNbPairLimit);
            if constexpr (decltype(careful)::value)
            {
                if (over) addAtom(j, b, -gx, -gy, -gz);
                else add(g + 13 * j + 3 * b, -gx, -gy, -gz);
            }
            else state |= over ? kLarge : 0u, add(g + 13 * j + 3 * b, -gx, -gy, -gz);
        };
    };
    // the same for site b of water j; `over`: this one is too large
    const auto giveWater = [&](auto careful, uint32_t& state, int j, int b, bool over, float gx, float gy, float gz) {
        if constexpr (decltype(careful)::value)
        {
            if (over) addWater(j, b, -gx, -gy, -gz);
            else add(pull(j, b), -gx, -gy, -gz);
        }
        else state |= over ? kLarge : 0u, add(pull(j, b), -gx, -gy, -gz);
    };
    const auto keepEnergy = [&](const float (&e)[3]) {
        if constexpr (EV) aaShdAdd(sum[0], e[0]), aaShdAdd(sum[1], e[1]), aaShdAdd(sum[2], e[2]);
    };
    // `half`: twice the number of the chunk, and one more for the second eight partners
    const auto column = [&](int half) {
        const uint32_t head = v.head[size_t(mem.here[0]) * v.capCols + ((half >> 1) * 32 + lane)];
        const int      n    = min(int(head >> 16) - (half & 1) * 8, 8);
        return n > 0 ? uint32_t(half) << 18 | (head & 0xffffu) << 8 | kColumn | uint32_t(max(n - 4, 0)) << 3 | uint32_t(min(n, 4)) : 0u;
    };
    // Goes through the partners j of a column. Reading four numbers at a time, not all eight, leaves two more registers for the pairs.
    const auto forPartners = [&](uint32_t& state, auto&& pair) {
#pragma unroll 1
        while (state & 63u)
        {
            const size_t at = 2 * size_t(mem.here[0]) * v.capCols + ((state >> 18 & 0x1fffu) * 32 + lane);
            uint2        js = reinterpret_cast<const uint2*>(v.cols)[2 * at + (state & kSecond ? 1 : 0)];
#pragma unroll 1
            do
            {
                const int j = int(js.x & 0xffffu);
                js.x = js.x >> 16 | js.y << 16, js.y >>= 16;
                --state;
                pair(j);
            } while (state & 7u);
            state = (state & ~63u) | kSecond | (state >> 3 & 7u);
        }
    };

    // Eight partners of the 32 columns of a chunk: the first eight, or the others. i is a unit.
    // Small units have three atoms at most, which a thread takes at once.
    const auto unitColumns = [&](auto water, auto small, auto careful, int half) {
        constexpr bool Water = decltype(water)::value, Careful = decltype(careful)::value, Small = decltype(small)::value;
        constexpr int  Own = Small ? 3 : kNbOwn<EV, Careful>, Atoms = Small ? 3 : 4;
        int* const     g   = unitWords();
        float4* const  s_x = unitSites();
        for (int from = 0; from < Atoms; from += Own)
        {
            uint32_t       state = column(half);
            const int      i = numberOf(state);
            const uint8_t* const ti = typesOf(g, i) + from;
            float4 x[Own];
            float2 l[Own], lh[Own];
            float  f[3 * Own] = {}, e[3] = {};
#pragma unroll
            for (int a = 0; a < Own; ++a)
            {
                const uint32_t type = ti[a];
                x[a] = s_x[4 * i + from + a], x[a].w *= c.charge;
                l[a] = Water ? s_ljO[type] : s_lj[type];
                if (!Water && Rule == kNbLorentz) l[a].y *= 6.0f * kShdForceScale;
                if (!Water && Rule == kNbGeometric) l[a].x *= 6.0f * kShdForceScale, l[a].y *= 12.0f * kShdForceScale;
                lh[a] = Water && Model == kNbThreeLj ? s_ljH[type] : make_float2(0.0f, 0.0f);
            }
            forPartners(state, [&](int j) {
                if constexpr (!Water) aaNbUnitPair<EV, Rule, Switch, false, Atoms, Own>(c, p, S, x, l, nullptr, s_x + 4 * j, typesOf(g, j), s_lj, 0u, f, e, giveUnit(careful, state, g, j));
                else aaNbUnitWater<EV, Model, Switch, Own>(c, p, x, l, lh, f, e, [&](int b) { return site(j, b); }, [&](int b, float gx, float gy, float gz) { giveWater(careful, state, j, b, !(largest(gx, gy, gz) < kNbPairLimit), gx, gy, gz); });
            });
            if (state & kColumn) keepUnit(careful, state, numberOf(state), from, f), keepEnergy(e);
            if (!Careful && (state & kLarge)) mem.large = 1;
        }
    };
    const auto specialPair = [&](auto careful, const uint2& at) {
        constexpr bool Careful = decltype(careful)::value;
        constexpr int  Own = kNbOwn<EV, Careful>;
        const int      i = int(at.x & 0xffffu), j = int(at.x >> 16);
        int* const     g   = unitWords();
        float4* const  s_x = unitSites();
#pragma unroll 1
        for (int from = 0; from < 4; from += Own)
        {
            float4       x[Own];
            const float2 l[Own] = {};
            float        f[3 * Own] = {}, e[3] = {};
            uint32_t     state = 0u;
#pragma unroll
            for (int a = 0; a < Own; ++a) x[a] = s_x[4 * i + from + a], x[a].w *= c.charge;
            const uint32_t here = at.y >> (4 * from) & ((1u << 4 * Own) - 1u) * 0x00010001u; // the masks of these atoms
            if (!aaNbUnitPair<EV, Rule, true, true, 4, Own>(c, p, S, x, l, typesOf(g, i) + from, s_x + 4 * j, typesOf(g, j), s_lj, here, f, e, giveUnit(careful, state, g, j))) fail(kFlagSoluteList);
            keepUnit(careful, state, i, from, f), keepEnergy(e);
            if (!Careful && (state & kLarge)) mem.large = 1;
        }
    };
    // the same for two waters
    const auto waterColumns = [&](auto kind, auto careful, int half) {
        constexpr int  Kind = decltype(kind)::value, from = Kind == kNbFar ? 1 : 0;
        constexpr bool Careful = decltype(careful)::value, Smooth = Kind == kNbMiddle || Kind == kNbFar; // no two atoms of smooth ones are near each other
        uint32_t       state = column(half);
        const int      i = numberOf(state);
        const float3   x0 = site(i, 0), x1 = site(i, 1), x2 = site(i, 2);
        float          f[9] = {}, fo[3] = {}, e[3] = {};
        const AaNbSites<Careful && !EV> x{Model == kNbFour ? aaNbSiteM(c.water.a, x0, x1, x2) : x0, x1, x2, w + 18 * i};
        forPartners(state, [&](int j) {
            aaNbWaterPair<EV, Model, Kind>(c.water, x, f, fo, e, [&] { return site(numberOf(state), 0); }, [&](int b) { return site(j, b); }, [&](int b, bool near, float gx, float gy, float gz) { giveWater(careful, state, j, b, !Smooth && near, gx, gy, gz); });
        });
        if (!(state & kColumn)) return;
        if (Model == kNbFour) aaNbFromSite(c.water.a, f), f[0] += fo[0], f[1] += fo[1], f[2] += fo[2];
        const bool over = !Smooth && !(fmaxf(largest(f[0], f[1], f[2]), fmaxf(largest(f[3], f[4], f[5]), largest(f[6], f[7], f[8]))) < kShdForceLimit);
#pragma unroll
        for (int b = from; b < 3; ++b) giveWater(careful, state, numberOf(state), b, over, -f[3 * b], -f[3 * b + 1], -f[3 * b + 2]);
        keepEnergy(e);
        if (!Careful && (state & kLarge)) mem.large = 1;
    };

    for (;;) // twice if there are large forces
    {
        for (;;)
        {
            // Of each kind the second halves of the long chunks, then the first halves of all. Nothing of this stays in registers during the work.
            constexpr std::false_type no{};
            constexpr std::true_type  yes{};
            int k = 0;
            if (lane == 0) k = atomicAdd(&mem.next, 1);
            k = __shfl_sync(0xffffffffu, k, 0);
            int      stage = 0, chunk = 0;
            uint32_t part = 0u;
#pragma unroll 1
            for (; stage < 9; ++stage)
            {
                part = mem.part[stage];
                const int many = int((part & 0xffffu) + (part >> 16));
                if (k < many) break;
                k -= many;
                if (stage != 4 && stage != 5) chunk += int(part & 0xffffu);
            }
            if (stage == 9) break;
            const int lng = int(part >> 16), half = k < lng ? 2 * (chunk + k) + 1 : 2 * (chunk + k - lng);
            if (stage == 5) // the waters of the brick themselves
            {
                const int s = 32 * k + lane;
                if (s < mem.here[2])
                {
                    const float3 x0 = site(s, 0), x1 = site(s, 1), x2 = site(s, 2);
                    float        x[9] = {x0.x, x0.y, x0.z, x1.x, x1.y, x1.z, x2.x, x2.y, x2.z}, f[9] = {};
                    AaShdSum     none = {};
                    // a water without a finite position has no pairs, because no distance to it is below a cutoff: it shows here
                    if (!aaNbWaterExclusions<EV, Model>(c.water, p, x, f, EV ? sum[EV ? 2 : 0] : none)) fail(kFlagNonFinite);
#pragma unroll
                    for (int b = 0; b < 3; ++b) add(pull(s, b), f[3 * b], f[3 * b + 1], f[3 * b + 2]);
                }
            }
            else if (EV || mem.here[5])
            {
                if (stage < 2) unitColumns(no, no, yes, half);
                else if (stage < 4) unitColumns(yes, no, yes, half);
                else if (stage > 4) waterColumns(std::integral_constant<int, kNbNear>{}, yes, half);
                else if (32 * k + lane < mem.here[3]) specialPair(yes, v.pick[size_t(mem.here[0]) * v.capPick + 32 * k + lane]);
            }
            else if constexpr (!EV)
            {
                if (stage == 0) unitColumns(no, no, no, half);
                else if (stage == 1) unitColumns(no, yes, no, half);
                else if (stage == 2) unitColumns(yes, no, no, half);
                else if (stage == 3) unitColumns(yes, yes, no, half);
                else if (stage == 4)
                {
                    if (32 * k + lane < mem.here[3]) specialPair(no, v.pick[size_t(mem.here[0]) * v.capPick + 32 * k + lane]);
                }
                else if (stage == 6 && v.inside) waterColumns(std::integral_constant<int, kNbInside>{}, no, half);
                else if (stage == 6) waterColumns(std::integral_constant<int, kNbNear>{}, no, half);
                else if (stage == 7) waterColumns(std::integral_constant<int, kNbMiddle>{}, no, half);
                else waterColumns(std::integral_constant<int, kNbFar>{}, no, half);
            }
        }
        __syncthreads();
        if (EV || mem.here[5] || mem.large == 0) break;
        const int nu = mem.here[1], nw = mem.here[4];
        for (int k = t; k < 13 * nu; k += T)
            if (k % 13 < 12) unitWords()[k] = 0;
        for (int k = t; k < 18 * nw; k += T)
            if (k % 18 >= 9) w[k] = 0.0f;
        __syncthreads(); // all have seen that there is a second time
        if (t == 0) mem.next = 0, mem.here[5] = 1;
        __syncthreads();
    }
    const int units = mem.here[1], waters = mem.here[4];
    if (Vir)
    {
        for (int k = t; k < 4 * units; k += T)
        {
            const int* const g = unitWords() + 13 * (k >> 2) + 3 * (k & 3);
            const float4     x = unitSites()[k];
            virial(make_float3(x.x, x.y, x.z), float(g[0]), float(g[1]), float(g[2]));
        }
        for (int k = t; k < 3 * waters; k += T)
        {
            const int* const g = pull(k / 3, k % 3);
            virial(site(k / 3, k % 3), float(g[0]), float(g[1]), float(g[2]));
        }
#pragma unroll
        for (int q = 0; q < (EV ? 0 : 6); ++q)
            if (t == q) aaShdAdd(sum[3 + q], mem.loose[EV ? 0 : q]);
    }
    int most = 0;
    for (int k = t; k < 4 * units; k += T)
    {
        const int4 at   = v.atom[slotOf(k >> 2)];
        const int  q    = k & 3, atom = q == 0 ? at.x : q == 1 ? at.y : q == 2 ? at.z : at.w;
        if (atom < 0) continue;
        const int* const g = unitWords() + 13 * (k >> 2) + 3 * q;
        const int        fx = g[0], fy = g[1], fz = g[2];
        atomicAdd(&S.fNb[atom].x, float(fx) * kShdForceUnit), atomicAdd(&S.fNb[atom].y, float(fy) * kShdForceUnit), atomicAdd(&S.fNb[atom].z, float(fz) * kShdForceUnit);
        most |= fx ^ fx >> 31 | fy ^ fy >> 31 | fz ^ fz >> 31;
    }
    if ((t & 3) < 3)
    {
        for (int s = t >> 2, d = t & 3; s < waters; s += T >> 2)
        {
            const uint32_t id = slotOf(units + s);
            const int      fO = pull(s, 0)[d], f1 = pull(s, 1)[d], f2 = pull(s, 2)[d];
            atomicAdd(&W.fNbO[id].x + d, float(fO) * kShdForceUnit), atomicAdd(&W.fNbH1[id].x + d, float(f1) * kShdForceUnit), atomicAdd(&W.fNbH2[id].x + d, float(f2) * kShdForceUnit);
            most |= fO ^ fO >> 31 | f1 ^ f1 >> 31 | f2 ^ f2 >> 31;
        }
    }
    if (most >= 1 << 30) fail(kFlagNonFinite); // a sum has come near the end of the integers

    if constexpr (Vir)
    {
        constexpr int first = EV ? 0 : 3;
        // the sums of the warps, where the positions have been
        AaShdSum(*const s_e)[kShdMostWarps] = reinterpret_cast<AaShdSum(*)[kShdMostWarps]>(aaShdMem);
        __syncthreads();
#pragma unroll
        for (int q = first; q < 9; ++q)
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
        if (t >= first && t < 9)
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
            if (EV) aaAtomicAddDouble(&d_acc->energy[kEnerCoulSelf], p.ewaldSelfEnergy);
            if (fabsf(p.totalCharge) > 1.0e-4f)
            {
                const double q = double(p.totalCharge), volume = d_box->volume, u = -0.5 * double(p.fc) * kPi * q * q / (volume * double(p.ewaldBeta2)); // read here: it would take a register in all loops
                if (EV) aaAtomicAddDouble(&d_acc->energy[kEnerCoulBackground], u);
                for (int d = 0; d < 3; ++d) aaAtomicAddDouble(&d_acc->virialPme[d], -u / volume);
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

// What the bricks of a grid have to hold in the start structure, the largest of each.
struct AaNbLoad
{
    int     home = 0, slots = 0, more = 0, active = 0, activeUnits = 0, activeWaters = 0, activeColumns = 0;
    int64_t outer = 0, inner = 0, special = 0; // pairs
    size_t  pool = 0;                          // bytes that the units and waters of the inner list take in the force kernel
    double  meanSlots = 0.0;
    std::vector<int> heavy;                    // the bricks that probably have the most of something
};
constexpr double kNbRoom = 1.2; // space for what the start structure doesn't show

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
    float     room    = 1.0f; // times the room in all lists: more after one was full although it had just been planned
    double    shrink  = 0.0;  // by this share the barostat may make an edge shorter before new lists are planned. 0: 1.5 %. A small box gets as much of it as it has room for
};

// What the checks of aaNbSkinKernel add up to for the two fastest anchors in free flight. `steps`: from the prune to the end of the forecast; `rare`: this many
// anchors are faster on average, so small numbers mean long ways. The mass of a heavy atom is that of its group, because the hydrogens go with it.
inline double aaNbFlight(const AaSystem& s, const AaNbUnits& u, int steps, double rare)
{
    double kT = 0.0;
    for (int g = 0; g < s.groups.nTc; ++g) kT = std::max(kT, 0.0083144626 * s.groups.refT[g]);
    if (!(kT > 0.0)) kT = 0.0083144626 * 310.0;
    std::vector<double> mass(s.nSolute);
    std::vector<char>   done(s.nSolute, 0);
    for (int i = 0; i < s.nSolute; ++i) mass[i] = s.solVM[i].w > 0.0f ? 1.0 / double(s.solVM[i].w) : 1.0e9;
    const auto hydrogen = [&](int h) { return !s.solHydrogen.empty() && s.solHydrogen[h] != 0; };
    const auto carry = [&](int i, int h) {
        if (hydrogen(h) && !hydrogen(i) && !done[h]) mass[i] += mass[h], done[h] = 1;
    };
    for (const AaConstraint& c : s.constraints) carry(c.i, c.j), carry(c.j, c.i);
    for (const AaHarmBond& b : s.bonds) carry(b.i, b.j), carry(b.j, b.i);
    std::map<int, double> many; // anchors by mass, in tenths
    for (int a : u.anchors) many[int(10.0 * std::min(std::max(mass[a], 4.0), 1.0e6) + 0.5)] += 1.0;
    if (s.nWaters > 0) many[int(10.0 * double(s.water.mO + 2.0f * s.water.mH) + 0.5)] += s.nWaters;
    double low = 0.0, high = 60.0;
    for (int round = 0; round < 60; ++round)
    {
        const double v = 0.5 * (low + high);
        double       faster = 0.0;
        for (const auto& m : many) // 0.9: the group turns, too
        {
            const double x = v * std::sqrt(0.9 * 0.1 * m.first / kT);
            faster += m.second * (std::erfc(x / std::sqrt(2.0)) + std::sqrt(2.0 / kPi) * x * std::exp(-0.5 * x * x));
        }
        (faster > rare ? low : high) = v;
    }
    return 2.0 * s.run.dt * (steps * high + double(kShdHaste) * (kNbCheckSteps - 1));
}

// The smallest skins that work. The inner one has to outlast the steps from one check to the next even in a long run; kShdLate covers what is rarer still.
inline AaNbSkins aaNbDefaultSkins(const AaSystem& s, const AaNbUnits& u)
{
    AaNbSkins k;
    k.inner = float(std::max(0.055, aaNbFlight(s, u, kNbCheckSteps - 1, 0.001) + 0.010));
    k.outer = float(std::max(0.36 + (s.run.dt > 0.003 ? 0.14 : 0.0), 3.0 * double(k.inner)));
    return k;
}

// The best inner skin: one that passes the first check after a prune nine times out of ten. With the smallest one there is a prune at every check in boxes of
// 20,000 atoms and more. 0.02 nm more cost 1 to 3 % in the pair forces, and half of the prunes are 7 to 10 % (V100).
inline float aaNbBestInner(const AaSystem& s, const AaNbUnits& u) { return float(aaNbFlight(s, u, 2 * kNbCheckSteps - 1, 0.25)); }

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
        most = std::max(most, 1.02f * aaNbSphere(s.solXQ.data(), u.anchor[g], u.reach[g], s.box.box, s.box.invBox, s.tilt).w);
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
    AaNbPlanner(const AaSystem& s, const AaNbUnits& u, const AaCard& card, const AaNbSkins& skins, float rMost, double least) : s_(s), u_(u), card_(card)
    {
        const float L[3] = {s.box.box.x, s.box.box.y, s.box.box.z};
        for (int k = 0; k < u.n; ++k) add(aaNbSphere(s.solXQ.data(), u.anchor[k], u.reach[k], s.box.box, s.box.invBox, s.tilt), true, 2.2f);
        for (int k = 0; k < s.nWaters; ++k) add(make_float4(s.wO[k].x, s.wO[k].y, s.wO[k].z, s.water.dOH), false, 1.0f);
        AaNbView& v = view;
        v.nUnits = u.n, v.nWaters = s.nWaters, v.nSolute = s.nSolute, v.nAnchors = int(u.anchors.size()), v.nTypes = s.nTypes;
        v.exclPairs = u.exclPairs, v.hasFix = u.fixedPairs > 0 ? 1 : 0;
        v.dOH = s.water.dOH, v.dt = float(s.run.dt);
        v.rMost = rMost;
        v.skinInner = skins.inner, v.skinOuter = skins.outer;
        v.rOuter = s.params.rc + skins.outer, v.rInner = s.params.rc + skins.inner;
        v.tilt = s.tilt, v.tiltBins = aaTiltBins(s.tilt);
        for (int d = 0; d < 3; ++d)
        {
            // the widest brick that sees no unit twice
            const double halo = 0.5 * (v.rOuter + 2.0 * v.rMost) + 2.0 * kShdMargin;
            widest_[d] = (least * L[d] - 2.0 * halo) / L[d];
            cells_[d]  = std::max(1, std::min(256, int(L[d] / 0.8f)));
        }
        std::vector<int> cell(item_.size());
        first_.assign(size_t(cells_[0]) * cells_[1] * cells_[2] + 1, 0), sorted_.resize(item_.size());
        for (size_t k = 0; k < item_.size(); ++k)
        {
            int c = 0;
            for (int d = 0; d < 3; ++d) c = c * cells_[d] + std::min(int(item_[k].x[d] * cells_[d]), cells_[d] - 1);
            cell[k] = c, ++first_[c + 1];
        }
        for (size_t c = 1; c < first_.size(); ++c) first_[c] += first_[c - 1];
        std::vector<int> at(first_.begin(), first_.end() - 1);
        for (size_t k = 0; k < item_.size(); ++k) sorted_[at[cell[k]]++] = int(k);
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

    // What the planes balance. Many bricks per multiprocessor: all should fill their shared memory alike, because then the fewest are needed, and the
    // time of a single one doesn't matter. That is also the steady state from the first step on. Few bricks: their time in the force kernel.
    void weigh(int perSm)
    {
        AaNbView&  v    = view;
        const bool many = v.nBricks > 5 * std::max(card_.sms, 1) * perSm;
        v.costHome[0] = many ? kNbUnitBytes / 4 : 0, v.costHome[1] = many ? kNbWaterBytes / 4 : 0;
        v.costSeen[0] = many ? 0 : 2, v.costSeen[1] = many ? 0 : 1, v.costPairs = many ? 0 : 1;
    }

    // Moves the planes as the rebuilds of a run will, until they stay: a list that has room for the first planes only would overflow later.
    void settle()
    {
        AaNbView w = view;
        for (int round = 0; round < 12; ++round)
        {
            w.planeX = planes.data(), w.planeY = w.planeX + w.nx + 1, w.planeZ = w.planeY + w.nx * (w.ny + 1);
            std::vector<uint32_t> cost(w.nBricks, 0u), slab(w.nx, 0u), strip(size_t(w.nx) * w.ny, 0u);
            if (w.costPairs) load(&cost), partners();
            for (size_t k = 0; k < item_.size(); ++k)
            {
                const AaNbItem& a = item_[k];
                const auto      bin = [&](int d) { return uint32_t(std::min(int(a.x[d] * kShdBins), kShdBins - 1)); };
                const int       i = aaNbPart(bin(0), w.planeX, w.nx), j = i * w.ny + aaNbPart(bin(1), w.planeY + i * (w.ny + 1), w.ny);
                cost[j * w.nz + aaNbPart(bin(2), w.planeZ + j * (w.nz + 1), w.nz)] += w.costPairs ? pairs_[k] : uint32_t(w.costHome[a.unit ? 0 : 1]);
            }
            double all = 0.0;
            for (uint32_t c : cost) all += c;
            const float perBin = float(all) / (float(kShdBins) * float(kShdBins) * float(kShdBins));
            for (int b = 0; b < w.nBricks; ++b) cost[b] = aaNbPlaneCost(w, b, cost[b], perBin), strip[b / w.nz] += cost[b], slab[b / (w.ny * w.nz)] += cost[b];
            std::vector<uint32_t> next(planes.size());
            double                way = 0.0; // of the plane that moves most, in widths of a brick
            const int             kx = w.nx + 1, ky = w.nx * (w.ny + 1);
            for (int k = 0; k < int(planes.size()); ++k)
            {
                next[k] = aaNbMovedPlane(w, planes.data(), k, [&](int d, int row, int j) { return d == 0 ? slab[j] : d == 1 ? strip[row * w.ny + j] : cost[row * w.nz + j]; });
                way = std::max(way, std::fabs(double(next[k]) - double(planes[k])) * (k < kx ? w.nx : k < kx + ky ? w.ny : w.nz) / kShdBins);
            }
            planes = next;
            if (way < 0.03) break;
        }
    }

    // What the pairs of every unit and water cost in the units of AaNbView::cost, half of each pair for either side, from the numbers in cells nearby.
    void partners()
    {
        if (!pairs_.empty()) return;
        const float  L[3] = {s_.box.box.x, s_.box.box.y, s_.box.box.z}, far = view.rInner + 0.22f;
        const size_t nCell = first_.size() - 1;
        double       small = 0.0;
        for (const int4& a : u_.atom) small += a.w < 0 ? 1.0 / u_.n : 0.0;
        const double uu = aaNbCost(kNbUnits) + small * small * (double(aaNbCost(kNbUnitsSmall)) - aaNbCost(kNbUnits)), uw = aaNbCost(kNbUnitWater) + small * (double(aaNbCost(kNbSmallWater)) - aaNbCost(kNbUnitWater)), ww = 27.0;
        std::vector<float> many(2 * nCell, 0.0f);
        for (size_t c = 0; c < nCell; ++c)
            for (int q = first_[c]; q < first_[c + 1]; ++q) many[2 * c + (item_[sorted_[q]].unit ? 0 : 1)] += 1.0f;
        struct Near { int d[3]; float part; };
        std::vector<Near> near;
        int               reach[3];
        for (int d = 0; d < 3; ++d) reach[d] = std::min(int(std::ceil(far * cells_[d] / L[d])), (cells_[d] - 1) / 2);
        for (int x = -reach[0]; x <= reach[0]; ++x)
            for (int y = -reach[1]; y <= reach[1]; ++y)
                for (int z = -reach[2]; z <= reach[2]; ++z)
                {
                    const float dx = x * L[0] / cells_[0], dy = y * L[1] / cells_[1], dz = z * L[2] / cells_[2], part = (far + 0.4f - std::sqrt(dx * dx + dy * dy + dz * dz)) / 0.8f;
                    if (part > 0.0f) near.push_back({{x, y, z}, std::min(part, 1.0f)});
                }
        pairs_.assign(item_.size(), 0u);
        for (int x = 0; x < cells_[0]; ++x)
            for (int y = 0; y < cells_[1]; ++y)
                for (int z = 0; z < cells_[2]; ++z)
                {
                    double     nU = 0.0, nW = 0.0;
                    for (const Near& a : near)
                    {
                        // to the nearest cell across a face of a tilted box: this is an estimate of costs
                        const int    iz = z + a.d[2], kz = turns(iz, cells_[2]), iy = y + a.d[1] - int(std::lround(kz * s_.tilt.yz * cells_[1])), ky = turns(iy, cells_[1]);
                        const int    ix = x + a.d[0] - int(std::lround((kz * s_.tilt.xz + ky * s_.tilt.xy) * cells_[0])), kx = turns(ix, cells_[0]);
                        const size_t c = (size_t(ix - kx * cells_[0]) * cells_[1] + size_t(iy - ky * cells_[1])) * cells_[2] + size_t(iz - kz * cells_[2]);
                        nU += a.part * many[2 * c], nW += a.part * many[2 * c + 1];
                    }
                    const size_t c = (size_t(x) * cells_[1] + y) * cells_[2] + z;
                    for (int q = first_[c]; q < first_[c + 1]; ++q)
                        pairs_[sorted_[q]] = uint32_t(1.2 * 0.5 / 32.0 * (item_[sorted_[q]].unit ? nU * uu + nW * uw : nU * uw + nW * ww) + 0.5); // a sixth of the places in the chunks is empty
                }
    }

    // A quick count: slots as the search kernel finds them, what is in the inner list by a rule of thumb. `cost`: for what every brick loads and stores.
    AaNbLoad load(std::vector<uint32_t>* cost = nullptr) const
    {
        const AaNbView& v = view;
        const uint32_t *px = planes.data(), *py0 = px + v.nx + 1, *pz0 = py0 + v.nx * (v.ny + 1);
        const float            L[3] = {s_.box.box.x, s_.box.box.y, s_.box.box.z};
        std::vector<int>       home(v.nBricks, 0), units(v.nBricks, 0), waters(v.nBricks, 0), more(v.nBricks, 0), inU(v.nBricks, 0), inW(v.nBricks, 0);
        const bool tilted = s_.tilt.any();
        const auto gap = [tilted](float x, uint32_t lo, uint32_t hi) { // to the space between two planes, as a fraction of the box
            const float m = 0.5f * float(lo + hi) / kShdBins, h = 0.5f * float(hi - lo) / kShdBins;
            float       d = std::fabs(x - m);
            if (!tilted) d = std::min(d, 1.0f - d);
            return std::max(d - h, 0.0f);
        };
        for (size_t k = 0; k < item_.size(); ++k)
        {
            const AaNbItem& a = item_[k];
            // near: a unit without a partner across the brick is not in the list, so it reaches less far than half the longest pair
            const float     far = 0.5f * (v.rOuter + a.r + v.rMost) + kShdMargin, near = 0.5f * (v.rInner + a.r + 0.12f) - 0.03f;
            const int       extra = a.unit ? (u_.anchor[k].y >= 0) + (u_.anchor[k].z >= 0) + (u_.anchor[k].w >= 0) : 0;
            const auto      count = [&](const float (&at)[3]) {
                for (int x = 0; x < v.nx; ++x)
                {
                    const float gx = L[0] * gap(at[0], px[x], px[x + 1]);
                    if (gx > far) continue;
                    for (int y = 0; y < v.ny; ++y)
                    {
                        const uint32_t* const py = py0 + x * (v.ny + 1) + y;
                        const float           gy = L[1] * gap(at[1], py[0], py[1]);
                        if (gx * gx + gy * gy > far * far) continue;
                        for (int z = 0; z < v.nz; ++z)
                        {
                            const uint32_t* const pz = pz0 + (x * v.ny + y) * (v.nz + 1) + z;
                            const float           gz = L[2] * gap(at[2], pz[0], pz[1]), g2 = gx * gx + gy * gy + gz * gz;
                            if (g2 > far * far) continue;
                            const int b = (x * v.ny + y) * v.nz + z;
                            ++(a.unit ? units : waters)[b], more[b] += extra, home[b] += g2 == 0.0f ? 1 : 0;
                            if (g2 <= near * near) ++(a.unit ? inU : inW)[b];
                        }
                    }
                }
            };
            if (!tilted) count(a.x);
            else // every image near the block
                for (int kz = -1; kz <= 1; ++kz)
                    for (int ky = -2; ky <= 2; ++ky)
                        for (int kx = -3; kx <= 3; ++kx)
                        {
                            const float at[3] = {a.x[0] + float(kx) + float(ky) * s_.tilt.xy + float(kz) * s_.tilt.xz, a.x[1] + float(ky) + float(kz) * s_.tilt.yz, a.x[2] + float(kz)};
                            bool        ok = true;
                            for (int d = 0; d < 3; ++d) ok = ok && at[d] * L[d] > -far && (at[d] - 1.0f) * L[d] < far;
                            if (ok) count(at);
                        }
        }
        AaNbLoad         l;
        if (cost)
        {
            for (int b = 0; b < v.nBricks; ++b) (*cost)[b] = uint32_t(v.costSeen[0] * inU[b] + v.costSeen[1] * inW[b]);
            return l;
        }
        std::vector<int> order(v.nBricks);
        for (int b = 0; b < v.nBricks; ++b)
        {
            order[b] = b;
            l.home = std::max(l.home, home[b]), l.slots = std::max(l.slots, (units[b] + 31) / 32 * 32 + waters[b]), l.more = std::max(l.more, more[b]);
            l.pool = std::max(l.pool, aaNbPoolBytes(size_t(inU[b]), size_t(inW[b]))), l.meanSlots += double(units[b] + waters[b]) / v.nBricks;
        }
        const auto top = [&](auto&& weight, int many) {
            many = std::min(many, v.nBricks);
            std::partial_sort(order.begin(), order.begin() + many, order.end(), [&](int a, int b) { return weight(a) > weight(b) || (weight(a) == weight(b) && a < b); });
            l.heavy.insert(l.heavy.end(), order.begin(), order.begin() + many);
        };
        top([&](int b) { return inU[b] + inW[b]; }, 24), top([&](int b) { return 3 * inU[b] + 2 * inW[b]; }, 24), top([&](int b) { return units[b] + waters[b]; }, 24), top([&](int b) { return inU[b]; }, 24);
        std::sort(l.heavy.begin(), l.heavy.end()), l.heavy.erase(std::unique(l.heavy.begin(), l.heavy.end()), l.heavy.end());
        return l;
    }

    // Special pairs of the outer list: excluded or NBFIX, and every unit with itself. Only the place of their middle, in bins of the planes: it doesn't
    // depend on the grid. They crowd where aromatic rings meet the heads of lipids, or ions carboxylates, and such a brick need not be a heavy one.
    void special()
    {
        if (!special_.empty()) return;
        const float L[3] = {s_.box.box.x, s_.box.box.y, s_.box.box.z};
        const auto  add  = [&](const AaNbItem& a, const AaNbItem& c) {
            std::array<uint16_t, 3> bin;
            float                   r2 = 0.0f;
            if (s_.tilt.any())
            {
                const float3 b = s_.box.box, inv = s_.box.invBox, way = aaTiltImage(make_float3((c.x[0] - a.x[0]) * L[0], (c.x[1] - a.x[1]) * L[1], (c.x[2] - a.x[2]) * L[2]), b, inv, s_.tilt);
                const float3 m = make_float3(a.x[0] * L[0] + 0.5f * way.x, a.x[1] * L[1] + 0.5f * way.y, a.x[2] * L[2] + 0.5f * way.z), out = aaNbOutside(m, b, inv, s_.tilt);
                const float  in[3] = {(m.x - out.x) * inv.x, (m.y - out.y) * inv.y, (m.z - out.z) * inv.z};
                r2 = way.x * way.x + way.y * way.y + way.z * way.z;
                for (int d = 0; d < 3; ++d) bin[d] = uint16_t(std::min(std::max(int(in[d] * kShdBins), 0), kShdBins - 1));
            }
            else for (int d = 0; d < 3; ++d)
            {
                float way = c.x[d] - a.x[d];
                way -= std::rint(way);
                const float m = a.x[d] + 0.5f * way;
                r2 += way * L[d] * way * L[d], bin[d] = uint16_t(std::min(int((m - std::floor(m)) * kShdBins), kShdBins - 1));
            }
            if (r2 < (view.rOuter + a.r + c.r) * (view.rOuter + a.r + c.r)) special_.push_back(bin);
        };
        const auto excluded = [&](int a, int c) {
            for (int q = u_.exclStart[a]; q < u_.exclStart[a + 1]; ++q)
                if (u_.excl[q].unit == c) return true;
            return false;
        };
        for (int k = 0; k < u_.n; ++k)
        {
            if (u_.atom[k].y >= 0) add(item_[k], item_[k]);
            for (int q = u_.exclStart[k]; q < u_.exclStart[k + 1]; ++q)
                if (u_.excl[q].unit > k) add(item_[k], item_[u_.excl[q].unit]);
        }
        if (u_.fix.empty()) return;
        std::vector<int> start(first_.size(), 0), some; // the units with such types, by cells
        for (size_t c = 0; c + 1 < first_.size(); start[++c] = int(some.size()))
            for (int q = first_[c]; q < first_[c + 1]; ++q)
                if (item_[sorted_[q]].unit && (u_.fix[sorted_[q]].own | u_.fix[sorted_[q]].want)) some.push_back(sorted_[q]);
        for (int k : some)
        {
            const AaNbItem& a = item_[k];
            const float     far = view.rOuter + a.r + view.rMost, lo[3] = {a.x[0] * L[0] - far, a.x[1] * L[1] - far, a.x[2] * L[2] - far};
            const float     hi[3] = {a.x[0] * L[0] + far, a.x[1] * L[1] + far, a.x[2] * L[2] + far};
            cellsNear(lo, hi, [&](int c) {
                for (int q = start[c]; q < start[c + 1]; ++q)
                {
                    const int j = some[q];
                    if (j > k && ((u_.fix[k].want & u_.fix[j].own) || (u_.fix[j].want & u_.fix[k].own)) && !excluded(k, j)) add(a, item_[j]);
                }
            });
        }
    }

    // The largest number of them in a brick
    int64_t mostSpecial() const
    {
        const AaNbView&      v = view;
        const uint32_t *     px = planes.data(), *py = px + v.nx + 1, *pz = py + v.nx * (v.ny + 1);
        std::vector<int64_t> many(size_t(v.nBricks), 0);
        for (const auto& m : special_)
        {
            const int i = aaNbPart(m[0], px, v.nx), j = i * v.ny + aaNbPart(m[1], py + i * (v.ny + 1), v.ny);
            ++many[size_t(j) * v.nz + aaNbPart(m[2], pz + j * (v.nz + 1), v.nz)];
        }
        return *std::max_element(many.begin(), many.end());
    }

    // Counts the lists of the heavy bricks as the kernels make them, with spheres instead of the single anchors.
    void examine(AaNbLoad& l) const
    {
        const AaNbView& v = view;
        const float     L[3] = {s_.box.box.x, s_.box.box.y, s_.box.box.z}, out = v.rOuter, in = v.rInner;
        struct Slot
        {
            float    x[3], r;
            int      item;
            uint32_t own, want;
            bool     unit, used;
        };
        std::vector<Slot> slot;
        for (int b : l.heavy)
        {
            float mid[3], half[3];
            {
                AaNbView w = v;
                w.planeX = const_cast<uint32_t*>(planes.data()), w.planeY = w.planeX + v.nx + 1, w.planeZ = w.planeY + v.nx * (v.ny + 1);
                uint32_t lo[3], hi[3];
                aaNbBrickBins(w, b, lo, hi);
                for (int d = 0; d < 3; ++d) mid[d] = 0.5f * float(lo[d] + hi[d]) / kShdBins * L[d], half[d] = 0.5f * float(hi[d] - lo[d]) / kShdBins * L[d];
            }
            slot.clear();
            const float most = 0.5f * (out + 2.0f * v.rMost) + kShdMargin, lo[3] = {mid[0] - half[0] - most, mid[1] - half[1] - most, mid[2] - half[2] - most};
            const float hi[3] = {mid[0] + half[0] + most, mid[1] + half[1] + most, mid[2] + half[2] + most};
            cellsNear(lo, hi, [&](int c) {
                for (int q = first_[c]; q < first_[c + 1]; ++q)
                {
                    const AaNbItem& a = item_[sorted_[q]];
                    Slot            t;
                    float           g2 = 0.0f;
                    if (s_.tilt.any())
                    {
                        const float3 x = aaTiltImage(make_float3(a.x[0] * L[0] - mid[0], a.x[1] * L[1] - mid[1], a.x[2] * L[2] - mid[2]), s_.box.box, s_.box.invBox, s_.tilt);
                        t.x[0] = x.x, t.x[1] = x.y, t.x[2] = x.z;
                    }
                    for (int d = 0; d < 3; ++d)
                    {
                        if (!s_.tilt.any()) t.x[d] = a.x[d] * L[d] - mid[d], t.x[d] -= std::rint(t.x[d] / L[d]) * L[d];
                        const float g = std::max(std::fabs(t.x[d]) - half[d], 0.0f);
                        g2 += g * g;
                    }
                    const float far = 0.5f * (out + a.r + v.rMost) + kShdMargin;
                    if (g2 > far * far) continue;
                    t.r = a.r, t.item = sorted_[q], t.unit = a.unit, t.used = false;
                    t.own = a.unit && !u_.fix.empty() ? u_.fix[t.item].own : 0u, t.want = a.unit && !u_.fix.empty() ? u_.fix[t.item].want : 0u;
                    slot.push_back(t);
                }
            });
            int64_t outer = 0, inner = 0;
            int     used[2] = {0, 0};
            for (size_t i = 0; i < slot.size(); ++i)
            {
                Slot& a = slot[i];
                if (std::fabs(a.x[0]) <= half[0] && std::fabs(a.x[1]) <= half[1] && std::fabs(a.x[2]) <= half[2]) a.used = true;
                for (size_t j = i + 1; j < slot.size(); ++j)
                {
                    Slot&       c = slot[j];
                    const float dx = a.x[0] - c.x[0], dy = a.x[1] - c.x[1], dz = a.x[2] - c.x[2], r2 = dx * dx + dy * dy + dz * dz, r = a.r + c.r;
                    if (r2 >= (out + r) * (out + r) || std::fabs(a.x[0] + c.x[0]) > 2.0f * half[0] || std::fabs(a.x[1] + c.x[1]) > 2.0f * half[1] || std::fabs(a.x[2] + c.x[2]) > 2.0f * half[2]) continue;
                    bool excluded = false;
                    if (a.unit && c.unit && r2 < 1.0f)
                        for (int q = u_.exclStart[a.item]; q < u_.exclStart[a.item + 1]; ++q) excluded = excluded || u_.excl[q].unit == c.item;
                    const bool table = excluded || (a.want & c.own), near = r2 < (in + r) * (in + r);
                    if (!table) ++outer, inner += near;
                    if (near || excluded) a.used = c.used = true;
                }
                if (a.used) ++used[a.unit ? 0 : 1];
            }
            l.outer = std::max(l.outer, outer), l.inner = std::max(l.inner, inner);
            l.active = std::max(l.active, used[0] + used[1]), l.activeUnits = std::max(l.activeUnits, used[0]), l.activeWaters = std::max(l.activeWaters, used[1]);
            l.activeColumns = std::max(l.activeColumns, 2 * used[0] + 3 * used[1]);
            exact_ = std::max(exact_, aaNbPoolBytes(size_t(used[0]), size_t(used[1])));
        }
        l.pool = exact_, exact_ = 0;
    }

    // Capacities for the present grid, with room for what a run changes. False if a kernel would need too much shared memory.
    bool size(const AaNbLoad& l, size_t shared, int bricks, double more)
    {
        AaNbView&  v = view;
        const auto even = [](double n, int most) { return int32_t(std::min<int64_t>((int64_t(n) + 32) / 32 * 32, most)); };
        const double all = double(v.nUnits) + v.nWaters; // a brick sees none of them twice, so no list of them ever needs more room, whatever `more` says
        v.capSlots = even(std::min(kNbRoom * more * l.slots + 32, all), kNbMaxSlots);
        if (tooMany(l, more)) return false;
        v.capActive = even(std::min(kNbRoom * more * l.active + 32, all), 2 * kNbMaxActive);
        if (std::min(kNbRoom * more * l.activeUnits, double(v.nUnits)) > kNbMaxActive || std::min(kNbRoom * more * l.activeWaters, double(v.nWaters)) > kNbMaxActive) return false;
        const int home = even(1.5 * more * std::max(double(l.home), all / v.nBricks) + 48, kNbMaxHome);
        if (std::min(1.3 * more * l.home, all) > kNbMaxHome) return false;
        v.capUnits = std::min(home, even(v.nUnits + 1.0, kNbMaxHome)), v.capWaters = std::min(home, even(v.nWaters + 1.0, kNbMaxHome));
        v.capInner = even(1.3 * more * double(l.inner) + 256, 65504);
        if (kNbRoom * more * double(l.inner) > 65504) return false;
        v.capCells   = even(1.3 * more * double(l.outer) / kShdCell + 0.7 * v.capSlots + 64, 1 << 20);
        v.capSpecial = v.capPick = even(1.6 * more * double(l.special) + 64, 65504);
        v.capCols    = even(v.capInner / kNbRow + 0.85 * kNbRoom * more * l.activeColumns + 32 * kNbKinds + 64, 65504);
        v.capMore    = 0;
        AaNbPruneMem m;
        const size_t pair = (size_t(v.capInner) + kNbRow) * sizeof(uint16_t), x = (size_t(v.capSlots) + 1) * sizeof(float4);
        v.capMore = int32_t(std::min<size_t>(std::max<size_t>(size_t(1.4 * more * l.more) + 32, pair > x ? (pair - x) / sizeof(float4) : 0), 16383));
        pruneBytes = aaNbPruneLayout(v, nullptr, m);
        // what is left for units and waters in the force kernel, if so many bricks share a multiprocessor
        const size_t tables = size_t(aaNbFixedBytes(s_.nTypes, s_.water.ljOnH != 0)), share = shared / size_t(bricks);
        if (share < tables + kNbStaticBytes + 16) return false;
        v.pool = int32_t((share - tables - kNbStaticBytes) / 16 * 16);
        return pruneBytes + kNbStaticBytes <= shared && sizeof(AaNbSearchMem) + kNbStaticBytes <= shared && aaNbPlanBytes(v) + kNbStaticBytes <= shared && poolFor(l, more) <= double(v.pool);
    }

    bool tooMany(const AaNbLoad& l, double more) const { return std::min(1.15 * more * l.slots + 32, double(view.nUnits) + view.nWaters) > kNbMaxSlots; }
    // Shared memory of the force kernel for the units and waters of a brick, at most for all that there are.
    double poolOfAll() const { return double(aaNbPoolBytes(size_t(view.nUnits), size_t(view.nWaters))); }
    double poolFor(const AaNbLoad& l, double more) const { return std::min(kNbRoom * more * double(l.pool), poolOfAll()); }

    // Time of the force kernel for n bricks with edges e, in units of a pair of waters (4 ns on a V100, 1.2 ns on an RTX 4080). A brick costs its pairs and
    // about as much as 12 more for every unit and water in it: they are loaded and stored, and their columns are not all full. The numbers are fitted to
    // times of 24 December 2026, nine systems with up to five grids each. Two or three bricks at a time on a multiprocessor need the same time per pair.
    double time(const double (&e)[3], double n, int share, double pairs, double density, double* many = nullptr) const
    {
        const double active = 0.88 * aaShdAround(e, 0.5 * (view.rInner + 0.22), density), load = n / std::max(card_.sms, 1), rounds = std::ceil(load), brick = pairs / n + 12.0 * active;
        if (many) *many = active;
        if (share > 1) return std::max(load, double(share)) * brick + 2000.0;
        // Alone on it a brick needs more time per pair on newer cards, but less on a V100, apart from a pause in each round. The mesh then has to wait for its
        // own launch; with others it runs beside them (41 to 48 us of 240 to 560 on a V100).
        const bool old = card_.arch > 0 && card_.arch < 80;
        return (old ? rounds * (0.71 * brick + 2400.0) + 5000.0 : rounds * 1.27 * brick + 2000.0) + 10000.0;
    }

    // All pairs, in the same units, from the numbers in the cells: a solute may fill one part of the box only. In much smaller cells than these of 0.8 nm
    // most would hold one molecule or none, and its pair with itself would count.
    double pairs() const
    {
        const size_t nCell = first_.size() - 1;
        const double cell = double(s_.box.box.x) * s_.box.box.y * s_.box.box.z / double(nCell), sphere = 4.0 / 3.0 * kPi * std::pow(double(view.rInner) + 0.22, 3);
        double       sum = 0.0;
        for (size_t c = 0; c < nCell; ++c)
        {
            double units = 0.0;
            for (int q = first_[c]; q < first_[c + 1]; ++q) units += item_[sorted_[q]].unit ? 1.0 : 0.0;
            const double waters = double(first_[c + 1] - first_[c]) - units;
            sum += 0.5 * sphere / cell * (2.3 * units * units + 3.2 * units * waters + 0.85 * waters * waters);
        }
        return sum;
    }

    // Chooses the grid by the time of the force kernel. Then the real start structure decides whether its bricks fit.
    void choose(const AaNbChoice& want)
    {
        const double L[3] = {s_.box.box.x, s_.box.box.y, s_.box.box.z};
        struct Grid { double cost, active, slots; int n[3], perSm; }; // the numbers of units and waters for a uniform density
        std::vector<Grid> grids;
        const double      all = pairs();
        const double density = double(item_.size()) / (L[0] * L[1] * L[2]);
        for (int share = 1; share <= 3; ++share)
        {
            if (want.perSm > 0 && share != want.perSm) continue;
            const double pool = double(card_.sharedBytes) / share - 4096.0;
            if (pool < 24000.0) continue;
            for (int x = 1; x <= 160; ++x)
                for (int y = 1; y <= 160; ++y)
                    for (int z = 1; z <= 160; ++z)
                    {
                        if (want.grid[0] > 0 && (x != want.grid[0] || y != want.grid[1] || z != want.grid[2])) continue;
                        const double e[3] = {L[0] / x, L[1] / y, L[2] / z}, n = double(x) * y * z;
                        if (want.grid[0] <= 0 && (e[0] < 0.6 || e[1] < 0.6 || e[2] < 0.6)) break;
                        if (!(widest_[0] * x > 1.1 && widest_[1] * y > 1.1 && widest_[2] * z > 1.1) || n > 1.0e6) continue;
                        AaNbView planesOnly{};
                        planesOnly.nx = x, planesOnly.ny = y, planesOnly.nz = z, planesOnly.nBricks = x * y * z;
                        if (aaNbPlanBytes(planesOnly) + kNbStaticBytes > card_.sharedBytes) break; // many bricks in a large box, and more with the next z
                        double       active;
                        const double cost = time(e, n, share, all, density, &active);
                        if (want.grid[0] <= 0 && active * 75.0 * kNbRoom > pool) continue;
                        grids.push_back({cost, active, aaShdAround(e, 0.5 * (view.rOuter + 0.22), density), {x, y, z}, share});
                    }
        }
        std::sort(grids.begin(), grids.end(), [](const Grid& a, const Grid& b) { return a.cost < b.cost; });
        // The fullest brick of a membrane holds far more than the mean. A grid that doesn't fit tells how much, and what can't fit either is left out.
        const double tables = double(aaNbFixedBytes(s_.nTypes, s_.water.ljOnH != 0)) + double(kNbStaticBytes);
        const double more  = want.room;
        double       bytes = 0.0, most = 1.0e30; // shared memory of the force kernel per unit or water of the estimate; slots of the estimate
        int          tries = 0;
        for (const Grid& g : grids)
        {
            const double room = double(card_.sharedBytes) / g.perSm - tables;
            if (want.grid[0] <= 0 && (std::min(0.95 * kNbRoom * more * bytes * g.active, poolOfAll()) > room || g.slots > most)) continue;
            if (++tries > 200) break;
            if (!cut(g.n[0], g.n[1], g.n[2])) continue;
            weigh(g.perSm);
            if (view.costPairs == 0) settle();
            AaNbLoad   l = load();
            const bool many = tooMany(l, more);
            bytes = double(l.pool) / g.active;
            if (poolFor(l, more) <= 1.05 * room && !many)
            {
                if (view.costPairs) settle(), l = load();
                examine(l), special(), l.special = mostSpecial();
                bytes = double(l.pool) / g.active, pruneBytes = 0;
                if (size(l, card_.sharedBytes, g.perSm, more)) return void((perSm = g.perSm, loads = l));
            }
            const double over = many ? more * double(l.slots) / kNbMaxSlots : std::sqrt(double(pruneBytes + kNbStaticBytes) / double(card_.sharedBytes));
            if (many || over > 1.0) most = std::min(most, g.slots * std::min(0.995, 1.02 / over));
        }
        if (want.room > 1.0f) // then with less room: the run asks for more than usual after a full list, and new lists alone help it, too
        {
            AaNbChoice less = want;
            less.room       = std::max(1.0f, 0.8f * want.room);
            return choose(less);
        }
        throw std::runtime_error("no way to cut the box into bricks that fit this card's shared memory (" + std::to_string(card_.sharedBytes / 1024) + " KB): " + std::to_string(L[0]) + " x " + std::to_string(L[1]) + " x "
                                 + std::to_string(L[2]) + " nm, " + std::to_string(std::min(tries, 200)) + " of " + std::to_string(grids.size()) + " grids tried");
    }

    std::vector<uint32_t> planes;
    size_t                pruneBytes = 0;
    int                   perSm      = 1;
    AaNbLoad              loads;

private:
    static int turns(int a, int n) { return a >= 0 ? a / n : -((n - 1 - a) / n); } // a / n, rounded down

    // Calls f for every cell that touches the space lo to hi (nm, may reach beyond the faces of the box), each once.
    template<class F>
    void cellsNear(const float (&lo)[3], const float (&hi)[3], F&& f) const
    {
        const float  L[3] = {s_.box.box.x, s_.box.box.y, s_.box.box.z};
        const AaTilt tilt = s_.tilt;
        const bool   tilted = tilt.any();
        // Beyond a face everything is shifted, so in a tilted box a cell that is cut there has to be looked for from both sides.
        const auto range = [&](int d, float shift, int& from, int& to) {
            const float w = L[d] / cells_[d];
            from = int(std::floor((lo[d] - shift) / w)), to = from + std::min(int(std::floor((hi[d] - shift) / w)) - from + 1, cells_[d] + (tilted ? 1 : 0));
        };
        if (tilted && seen_.empty()) seen_.assign(first_.size(), 0);
        ++look_;
        int z, endZ, y, endY, x, endX;
        for (range(2, 0.0f, z, endZ); z < endZ; ++z)
        {
            const int kz = turns(z, cells_[2]);
            for (range(1, float(kz) * tilt.yz * L[1], y, endY); y < endY; ++y)
            {
                const int ky = turns(y, cells_[1]);
                for (range(0, (float(kz) * tilt.xz + float(ky) * tilt.xy) * L[0], x, endX); x < endX; ++x)
                {
                    const int c = ((x - turns(x, cells_[0]) * cells_[0]) * cells_[1] + y - ky * cells_[1]) * cells_[2] + z - kz * cells_[2];
                    if (tilted && seen_[c] == look_) continue;
                    if (tilted) seen_[c] = look_;
                    f(c);
                }
            }
        }
    }
    mutable std::vector<int> seen_; // for cellsNear in a tilted box
    mutable int              look_ = 0;

    void add(const float4& c, bool unit, float weight)
    {
        AaNbItem a{};
        const float3 out = s_.tilt.any() ? aaNbOutside(make_float3(c.x, c.y, c.z), s_.box.box, s_.box.invBox, s_.tilt) : make_float3(0.0f, 0.0f, 0.0f);
        const float  p[3] = {(c.x - out.x) * s_.box.invBox.x, (c.y - out.y) * s_.box.invBox.y, (c.z - out.z) * s_.box.invBox.z};
        for (int d = 0; d < 3; ++d) a.x[d] = s_.tilt.any() ? std::min(std::max(p[d], 0.0f), 0.99999994f) : std::min(p[d] - std::floor(p[d]), 0.99999994f);
        a.r = c.w, a.weight = weight, a.unit = unit;
        item_.push_back(a);
    }
    const AaSystem&       s_;
    const AaNbUnits&      u_;
    const AaCard          card_;
    std::vector<AaNbItem> item_;
    std::vector<int>      first_, sorted_; // items in cells of about 0.8 nm
    std::vector<uint32_t> pairs_;          // see partners()
    std::vector<std::array<uint16_t, 3>> special_; // see special()
    int                   cells_[3];
    double                widest_[3];
    mutable size_t        exact_ = 0;
};

inline AaNbConst aaNbMakeConst(const AaSystem& s, const AaNbWaterFit& smooth)
{
    const AaPhysicsParams& p = s.params;
    const double           S = kShdForceScale;
    const AaShdFit         fit = aaNbMakeFit(p.ewaldBeta, p.rc2);
    AaNbConst              c{};
    c.water  = aaNbMakeWater(p, s.water, fit, smooth);
    c.charge = float(double(p.fc) * S), c.q0 = s.water.q0, c.qH = s.water.qH, c.nTypes = s.nTypes;
    if (p.useForceSwitch) c.a6 = float(p.fsA6 / 6.0), c.b6 = float(p.fsB6 / 6.0), c.a12 = float(p.fsA12 / 12.0), c.b12 = float(p.fsB12 / 12.0);
    c.k6 = float(1.0 / (6.0 * S)), c.k12 = float(1.0 / (12.0 * S));
    return c;
}

// ------------------------------------------------------------------------------------------------------ what the step loop uses
class AaPairForces
{
public:
    static constexpr int  checkEvery = kNbCheckSteps, rebuildEvery = kNbRebuildSteps;
    static constexpr bool virialKernel = true; // AaStepV3::virial without energies has a kernel of its own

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
        // Joined units need fewer partners, but a small box has no room for their radii. With a barostat lists that last for a few steps only come before less room to
        // shrink, unless their inner skin would be too thin for the fastest atoms.
        double shrink = std::max(want.shrink, 0.015), least;
        bool   join   = want.join != 0;
        float  asked  = 0.0f; // the inner skin that the time step needs
        for (;;)
        {
            units_       = aaNbMakeUnits(s, join);
            skins_       = aaNbDefaultSkins(s, units_);
            rMost_       = aaNbLargestUnit(s, units_);
            least        = 1.0 - shrink;
            const float room = float(0.5 * least * edge) - rc - 2.0f * rMost_ - 5.0f * kShdMargin;
            if (want.skins.outer > 0.0f) skins_.outer = want.skins.outer;
            if (want.skins.inner > 0.0f) skins_.inner = want.skins.inner;
            asked = skins_.inner;
            if (skins_.outer <= room) break;
            if (want.skins.outer <= 0.0f && room > 1.8f * skins_.inner)
            {
                skins_.outer = room;
                break;
            }
            const bool few = want.skins.outer <= 0.0f && room > 0.04f; // lists that last for a few steps only
            if (join && want.join < 0) join = false;
            else if (few && (shrink < 0.01 || (s.run.pressureCoupling && 0.65f * room >= skins_.inner)))
            {
                skins_.outer = room, skins_.inner = 0.65f * room;
                break;
            }
            else if (shrink > 0.005) shrink = shrink > 0.03 ? 0.5 * shrink : shrink > 0.015 ? 0.015 : 0.005;
            else
                throw std::runtime_error((s.tilt.any() ? std::string("the tilted box is too small for this cutoff: the smallest of ax, by and cz, here ") + (edge == s.box.box.z ? "cz, its height," : edge == s.box.box.y ? "by," : "ax,")
                                                       : std::string("the box is too small for this cutoff: its shortest edge")) + " is " + std::to_string(edge) + " nm and has to be "
                                         + std::to_string(2.0f * (rc + 2.0f * rMost_ + (want.skins.outer > 0.0f ? want.skins.outer : 1.8f * skins_.inner)) / float(least)) + " nm");
        }
        // Is there less room than usual? That is 1.5 % to shrink with a barostat, inner lists that last up to the next check, and outer ones that last up to the next look (with
        // 4 fs that takes more), even for the fastest atoms.
        const float lasts = std::max(asked / 0.65f, float(aaNbFlight(s, units_, kNbRebuildSteps - 1, 0.001)) - 0.5f * kShdLate);
        if (s.run.pressureCoupling && shrink < 0.01) edgeWanted_ = 2.0f * (rc + 2.0f * rMost_ + 5.0f * kShdMargin + lasts) / 0.985f;
        else edgeWanted_ = skins_.outer < lasts ? 2.0f * (rc + 2.0f * rMost_ + 5.0f * kShdMargin + lasts) / float(least) : 0.0f;
        if (want.skins.inner <= 0.0f) skins_.inner = std::max(skins_.inner, std::min(aaNbBestInner(s, units_), 0.4f * skins_.outer));
        const bool hasWater = s.nWaters > 0;
        // Are near pairs of waters all within the cutoff as long as an inner list lasts?
        const auto inside = [&](const AaNbWaterFit& f, float inner) { return f.r0 > 0.0f && aaNbAllInside(s.params, s.water, f.r0 + 2.0f * s.water.dOH + 2.0f * inner + kShdMargin + kShdLate); };
        fit_ = AaNbWaterFit{};
        if (want.smooth && hasWater)
            for (double error : {kShdSmoothError, kNbInsideError})
            {
                // That saves 17 % of their work, and 5 % less skin costs about 1 % of the step.
                const AaNbWaterFit f = aaNbMakeWaterFit(s.params, s.water, error);
                const float fits = 0.5f * (rc - f.r0 - 4.0f * s.water.dOH - kShdLate - kShdMargin) - 1.0e-5f;
                const float inner = want.skins.inner > 0.0f ? skins_.inner : std::min(skins_.inner, std::max(fits, 0.95f * skins_.inner));
                if (error == kShdSmoothError) fit_ = f;
                if (!inside(f, inner)) continue;
                fit_ = f, skins_.inner = inner;
                break;
            }
        c_     = aaNbMakeConst(s, fit_);
        model_ = aaNbModel(s.water), switch_ = s.params.useForceSwitch != 0, params_ = s.params;
        if (units_.rule == kNbGeometric && model_ == kNbThreeLj) throw std::runtime_error("Lennard-Jones on the hydrogens of water needs the Lorentz-Berthelot rule");

        AaNbPlanner plan(s, units_, card, skins_, rMost_, least);
        plan.choose(want);
        v_     = plan.view;
        perSm_ = plan.perSm, load_ = plan.loads;
        mayShrink_ = 1.0;
        const double edges[3] = {s.box.box.x, s.box.box.y, s.box.box.z}, reach = double(v_.rOuter) + 2.0 * double(v_.rMost);
        const int    bricks[3] = {v_.nx, v_.ny, v_.nz};
        for (int d = 0; d < 3; ++d) // the test in aaNbSearchKernel, for the widest brick that the planes allow
        {
            const double wide = std::min(1.0 + 2.0 * double(v_.slack[d]), 1.0 / double(kNbLeast) + 1.0) / bricks[d];
            mayShrink_ = std::min(mayShrink_, 1.0 - std::max(2.0 * reach, (reach + 2.0 * double(kShdMargin)) / (1.0 - wide)) / edges[d]);
        }
        const float dOF = hasWater ? aaNbSiteDistance(s.water) : 0.0f;
        v_.rWater       = rc + 2.0f * v_.dOH + skins_.inner;
        v_.rWaterMiddle = fit_.r0 > 0.0f ? fit_.r0 + 2.0f * v_.dOH + skins_.inner + kShdMargin : 1.0e9f;
        v_.inside       = inside(fit_, skins_.inner);
        v_.rWaterFar    = fit_.r0 > 0.0f ? rc + v_.dOH + dOF + skins_.inner + kShdMargin : 1.0e9f;
        pool_           = aaNbMakePool(s.nTypes, size_t(v_.pool));
        forceBytes_     = size_t(aaNbFixedBytes(s.nTypes, s.water.ljOnH != 0)) + size_t(v_.pool);
        pruneBytes_     = plan.pruneBytes;
        sites_          = s.water.sites;

        const size_t nb = size_t(v_.nBricks), nw = size_t(s.nWaters), ns = size_t(s.nSolute), nu = size_t(units_.n);
        v_.atom = upload(units_.atom), v_.anchor = upload(units_.anchor), v_.reach = upload(units_.reach), v_.types = upload(units_.types);
        v_.selfMask = upload(units_.selfMask), v_.exclStart = upload(units_.exclStart), v_.excl = upload(units_.excl), v_.fix = upload(units_.fix), v_.anchors = upload(units_.anchors);
        v_.planeX = upload(plan.planes), v_.planeY = v_.planeX + v_.nx + 1, v_.planeZ = v_.planeY + v_.nx * (v_.ny + 1);
        v_.order = room<uint32_t>(nb * size_t(v_.capUnits + v_.capWaters)), v_.filled = zeros<uint32_t>(2 * nb), v_.home = zeros<int4>(nb);
        v_.unitOrder = zeros<int32_t>(nu), v_.sphere = zeros<float4>(nu), v_.tmpX = zeros<float4>(ns), v_.tmpId = zeros<int32_t>(nw);
        for (float4*& p : v_.tmpW) p = zeros<float4>(nw);
        v_.outer = zeros<int4>(nb), v_.inner = zeros<int4>(nb), v_.parts = zeros<uint4>(2 * nb), v_.cost = zeros<uint32_t>(nb), v_.launch = zeros<uint32_t>(nb);
        v_.partnerFrom = perSm_ == 2 && v_.nBricks <= 2 * card.sms ? std::min(card.sms, v_.nBricks) : INT_MAX;
        v_.slot = room<uint32_t>(nb * size_t(v_.capSlots)), v_.cell = room<uint4>(nb * size_t(v_.capCells)), v_.special = room<uint2>(nb * size_t(v_.capSpecial));
        v_.active = room<uint32_t>(nb * size_t(v_.capActive)), v_.head = room<uint32_t>(nb * size_t(v_.capCols)), v_.cols = room<uint4>(2 * nb * size_t(v_.capCols));
        v_.pick = room<uint2>(nb * size_t(v_.capPick));
        v_.refOuterW = zeros<float4>(nw), v_.refInnerW = zeros<float4>(nw), v_.refOuterS = zeros<float4>(ns), v_.refInnerS = zeros<float4>(ns), v_.refBox = zeros<float4>(2);
        v_.skinFlags = zeros<uint32_t>(4), v_.ways = zeros<uint32_t>(2 * kNbWays);
        v_.stale = zeros<int32_t>(1), v_.done = zeros<int32_t>(1), v_.found = zeros<int32_t>(1), v_.made = zeros<int32_t>(2);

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
        // 1024 threads fill a multiprocessor: in one block, or in two of 512 if their shared memory fits twice
        const auto threads = [&](size_t bytes) { return 2 * (bytes + kNbStaticBytes) <= card.sharedBytes ? 512 : 1024; };
        forceThreads_  = threads(forceBytes_);
        searchThreads_ = card.arch > 0 && card.arch < 80 ? 512 : threads(sizeof(AaNbSearchMem));
        pruneThreads_  = card.arch > 0 && card.arch < 80 ? 512 : threads(pruneBytes_);
        planThreads_   = aaNbPlanBytes(v_) > 6000 ? 1024 : kShdBlock; // every block makes all planes: fewer blocks for many planes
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

    template<class Guest = AaNbNoGuest>
    void enqueueForces(const AaStepV3& k, cudaStream_t stream, const Guest& guest = {}) const
    {
        kernels(k.energies ? kNbEnergies : k.virial ? kNbVirial : kNbForces, [&](auto f) { f.launch(*this, stream, guest); });
    }

    // How often the lists have been made anew and pruned since the start, without the start itself. Waits for the stream.
    int64_t rebuilds(cudaStream_t stream = nullptr) const { return made(0, stream); }
    int64_t prunes(cudaStream_t stream = nullptr) const { return made(1, stream); }

    size_t            deviceBytes() const { return bytes_; }
    const AaNbView&   view() const { return v_; }
    const AaNbUnits&  units() const { return units_; }
    const AaNbSkins&  skins() const { return skins_; }
    const AaNbLoad&   load() const { return load_; } // of the start structure
    const AaNbConst&  constants() const { return c_; }
    int               bricksPerSm() const { return perSm_; }
    double            mayShrink() const { return mayShrink_; } // the run stops with kFlagBoxTooSmall if an edge gets shorter by a larger share than this
    // 0, or the smallest edge with which the lists would have the usual room; without it a run can stop with kFlagBoxTooSmall or kFlagListStale
    float             edgeWanted() const { return edgeWanted_; }
    size_t            forceBytes() const { return forceBytes_; }
    size_t            pruneBytes() const { return pruneBytes_; }
    int               forceThreads() const { return forceThreads_; }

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
                    const bool unitI = kind < kNbNear, unitJ = kind < kNbUnitWater;
                    for (uint32_t end = uint32_t(c) + 32u * (many[kind] & 0xffffu); c < end; ++c)
                    {
                        const uint32_t i = (head[c] & 0xffffu) + (unitI ? 0u : uint32_t(size[k].x)), n = head[c] >> 16;
                        for (uint32_t q = 0; q < n; ++q)
                        {
                            const uint4    w = cols[c / 32 * 64 + (q < 8 ? 0 : 32) + c % 32];
                            const uint32_t x = (q % 8) / 2 == 0 ? w.x : (q % 8) / 2 == 1 ? w.y : (q % 8) / 2 == 2 ? w.z : w.w, j = (q & 1u ? x >> 16 : x & 0xffffu) + (unitJ ? 0u : uint32_t(size[k].x));
                            pair(unitI, slot[i] & kNbIdMask, unitJ, slot[j] & kNbIdMask, kind, 0u);
                        }
                    }
                }
                for (const uint2& e : get(v_.pick + k * v_.capPick, size_t(many[7]))) pair(true, slot[e.x & 0xffffu] & kNbIdMask, true, slot[e.x >> 16] & kNbIdMask, kNbKinds, e.y);
            }
            else
            {
                const auto slot = get(v_.slot + k * v_.capSlots, size_t(size[k].y));
                const int  wS = ((size[k].x & ((1 << kNbCellBit) - 1)) + 31) / 32 * 32, ofUnits = size[k].x >> kNbCellBit; // cells of units from the front, those of waters from the back
                auto       cells = get(v_.cell + k * v_.capCells, size_t(ofUnits));
                const auto ofWaters = get(v_.cell + (k + 1) * v_.capCells - (size[k].z - ofUnits), size_t(size[k].z - ofUnits));
                cells.insert(cells.end(), ofWaters.begin(), ofWaters.end());
                for (const uint4& e : cells)
                {
                    const uint32_t p[8] = {e.x & 0xffffu, e.x >> 16, e.y & 0xffffu, e.y >> 16, e.z & 0xffffu, e.z >> 16, e.w & 0xffffu, e.w >> 16};
                    for (int q = 1; q < 8; ++q)
                        if (p[q] != uint32_t(v_.capSlots)) pair(int(p[0]) < wS, slot[p[0]] & kNbIdMask, int(p[q]) < wS, slot[p[q]] & kNbIdMask, -1, 0u);
                }
                for (const uint2& e : get(v_.special + k * v_.capSpecial, size_t(size[k].w))) pair(true, slot[e.x & 0xffffu] & kNbIdMask, true, slot[e.x >> 16] & kNbIdMask, kNbKinds, e.y);
            }
        }
    }

private:
    template<int Out, int Model, int Rule, bool Switch>
    struct Force
    {
        template<class Guest>
        static void launch(const AaPairForces& a, cudaStream_t stream, const Guest& guest)
        {
            const AaNbView& v = a.v_;
            a.limit(aaNbForceKernel<Out, Model, Rule, Switch, Guest>, a.forceBytes_);
            aaNbForceKernel<Out, Model, Rule, Switch, Guest><<<v.nBricks + guest.blocks(), std::min(a.forceThreads_, kNbMostThreads<Out == kNbEnergies>), a.forceBytes_, stream>>>(a.W_, a.S_, v, a.pool_, a.d_lj_, a.d_box_, a.c_, a.params_, a.d_acc_, guest);
        }
    };
    // The kernel for this system. Without a force switch its constants are zero, so the kernels with one serve as well where nobody needs the last percent.
    template<class F>
    void kernels(AaNbOut out, F&& f) const
    {
        if (out == kNbForces && !switch_ && units_.rule == kNbLorentz && model_ != kNbThreeLj)
            model_ == kNbFour ? f(Force<kNbForces, kNbFour, kNbLorentz, false>{}) : f(Force<kNbForces, kNbThree, kNbLorentz, false>{});
        else if (out == kNbForces) models<kNbForces>(f);
        else if (out == kNbVirial) models<kNbVirial>(f);
        else models<kNbEnergies>(f);
    }
    template<int Out, class F>
    void models(F&& f) const
    {
        if (units_.rule == kNbGeometric) model_ == kNbFour ? f(Force<Out, kNbFour, kNbGeometric, true>{}) : f(Force<Out, kNbThree, kNbGeometric, true>{});
        else model_ == kNbFour ? f(Force<Out, kNbFour, kNbLorentz, true>{}) : model_ == kNbThreeLj ? f(Force<Out, kNbThreeLj, kNbLorentz, true>{}) : f(Force<Out, kNbThree, kNbLorentz, true>{});
    }

    int64_t made(int which, cudaStream_t stream) const
    {
        int32_t n = 0;
        check(cudaMemcpyAsync(&n, v_.made + which, sizeof(n), cudaMemcpyDeviceToHost, stream)), check(cudaStreamSynchronize(stream));
        return n;
    }
    void skin(cudaStream_t stream) const { aaNbSkinKernel<<<(v_.nWaters + v_.nAnchors + kShdBlock - 1) / kShdBlock, kShdBlock, 0, stream>>>(W_, S_, v_, d_box_); }
    void rebuild(int conditional, cudaStream_t stream) const
    {
        aaNbPlanKernel<<<(v_.nWaters + v_.nUnits + planThreads_ - 1) / planThreads_, planThreads_, aaNbPlanBytes(v_), stream>>>(W_, S_, v_, d_box_, conditional, d_acc_);
        aaNbSortKernel<<<v_.nBricks, kShdBlock, 0, stream>>>(W_, S_, v_, d_box_, conditional);
        aaNbSearchKernel<<<v_.nBricks, searchThreads_, sizeof(AaNbSearchMem), stream>>>(W_, S_, v_, d_box_, conditional, d_acc_);
    }
    void prune(int when, cudaStream_t stream) const { aaNbPruneKernel<<<v_.nBricks, pruneThreads_, pruneBytes_, stream>>>(W_, S_, v_, d_box_, when, d_acc_); }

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
    double            mayShrink_ = 1.0;
    float             edgeWanted_ = 0.0f;
    int               model_ = kNbThree, sites_ = 3, perSm_ = 1;
    bool              switch_ = false;
    size_t            forceBytes_ = 0, pruneBytes_ = 0, bytes_ = 0;
    int               forceThreads_ = 512, searchThreads_ = 512, pruneThreads_ = 512, planThreads_ = kShdBlock;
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
