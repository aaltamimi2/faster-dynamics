// AA-v3: the mesh part of PME (order 4) for 48^3 to 256^3 meshes, water with 3 or 4 sites, any number of solute atoms and ions (SOLIS).
// Same physics as stock and AA-V2 (aa_pme.cuh, aa_v2_pme_general.cuh); the mesh size comes from aaSelectPmeGrid.
//
//   locate     puts every charge into the list of its mesh plane and notes where it stands. It only reads positions, so it is a guest in the
//              launch of the bonded terms.
//   forward    charges -> mesh -> spectrum, everything in shared memory: no atomics in global memory, no mesh in memory
//   lines      influence function, energy and virial on energy steps
//   backward   spectrum -> potential -> forces, in the order of the lists: four partial sums for every charge with planes, otherwise its force
//   update     KIRA's launch adds these up through AaMeshForce; on energy steps aaPmeStoreKernel writes them to fPme first
// On steps without energies forward, lines and backward run as blocks in the launch of the pair forces if they fit in there (AaPmePhases).
// The step loop uses class AaMesh at the end of this file.
//
// Three ways, see aa_v3_mesh_fft.hpp. All stock mesh sizes have one of the first two:
//   Planes  3 launches, while a plane of the mesh fits in the shared memory of a block (up to 144^2 with 100 KB)
//   Beams   5 launches, for larger meshes
//   CuFft   any size; also the independent check of the other two
//
// Tilted boxes: the mesh follows the box vectors, so only 'locate' (fractions), the influence function and the way from derivatives to forces know about them.
// A rectangular box takes the same way as before, bit for bit.
//
// Charges are added up as integers, so the mesh forces are the same bit for bit in every run, whatever the order of the charges in the lists.
#ifndef GMX5X_AA_V3_PME_SCALABLE_CUH
#define GMX5X_AA_V3_PME_SCALABLE_CUH

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "aa_v2_pme_general.cuh" // aaSelectPmeGrid
#include "aa_v3_mesh_fft.hpp"
#include "aa_v3_types.hpp"

namespace gmx5x
{
namespace aa
{
namespace v3
{

enum class AaMeshMode : int
{
    Planes,
    Beams,
    CuFft,
    Automatic, // the first of these that is possible
};
constexpr int kMeshAxisMax     = 256; // points along an edge
constexpr int kMeshCounterStep = 32;  // int32 between two counters: one cache line for each
constexpr int kMeshLattice     = 3 * kMeshAxisMax; // place in AaPmeDev::d_wave of the three constants of a tilted box
constexpr int kMeshGuestBlock  = 128; // threads per block of locate

// ---------------------------------------------------------------------------------------------- places and weights (host and device)
// Place of a coordinate in the periodic box in units of 2^-32 of the edge, for any image. As accurate as the FP32 coordinate and edge: 1 / edge
// is the sum of two floats and the rounding of the product is added back.
AA_HD float aaInverseRest(float edge, float inverse)
{
    return inverse * fmaf(-edge, inverse, 1.0f);
}
AA_HD uint32_t aaMeshPlace(float x, float inverse, float rest)
{
#ifdef __CUDA_ARCH__
    const float turns = __fmul_rn(x, inverse); // not to be fused with the difference below
    const float part  = (turns - floorf(turns)) * 0x1p32f, more = fmaf(x, rest, fmaf(x, inverse, -turns)) * 0x1p32f;
    return __float2uint_rn(part) + unsigned(__float2int_rn(more));
#else
    const float turns = fmaf(x, inverse, 0.0f);
    const float part  = (turns - floorf(turns)) * 0x1p32f, more = fmaf(x, rest, fmaf(x, inverse, -turns)) * 0x1p32f;
    return (part < 0x1p32f ? uint32_t(std::nearbyint(double(part))) : 0xffffffffu) + uint32_t(int32_t(std::nearbyint(double(more))));
#endif
}
// The same with the whole turns above the 32 bits. In a tilted box the whole turns along z count for x and y, too.
AA_HD int64_t aaMeshTurns(float x, float inverse, float rest)
{
#ifdef __CUDA_ARCH__
    const float turns = __fmul_rn(x, inverse), whole = floorf(turns);
    const float more  = fmaf(x, rest, fmaf(x, inverse, -turns)) * 0x1p32f;
    return (int64_t(__float2int_rz(whole)) << 32) + int64_t(__float2uint_rn((turns - whole) * 0x1p32f)) + int64_t(__float2int_rn(more));
#else
    const float turns = fmaf(x, inverse, 0.0f), whole = floorf(turns);
    const float more  = fmaf(x, rest, fmaf(x, inverse, -turns)) * 0x1p32f;
    return int64_t(whole) * (int64_t(1) << 32) + int64_t(std::nearbyint(double(turns - whole) * 0x1p32)) + int64_t(std::nearbyint(double(more)));
#endif
}
struct AaMeshTilt // the ratios of the box, see aa_v3_tilt.hpp
{
    bool any = false;
    int  xy = 0, xz = 0, yz = 0; // in units of 2^-30, exact for ratios above 2^-7
    AaTilt ratio{};

    // 2^-32 turns * ratio
    static AA_HD int64_t share(int ratio, int64_t turns) { return int64_t(ratio) * int64_t(int32_t(turns >> 32)) * 4 + ((int64_t(ratio) * int64_t(uint32_t(turns))) >> 30); }
    AA_HD void toFractions(int64_t& x, int64_t& y, int64_t z) const
    {
        y -= share(yz, z);
        x -= share(xy, y) + share(xz, z);
    }
};
inline AaMeshTilt aaMeshTilt(const AaTilt& t)
{
    const auto units = [](float r) { return int(std::lround(double(r) * 0x1p30)); };
    return { t.any(), units(t.xy), units(t.xz), units(t.yz), t };
}
// First of the four mesh points along an edge with n points, and the rest of the way to the next point (0 to 1). Integers: the same everywhere.
AA_HD int aaMeshFirst(uint32_t place, int n)
{
    return int((uint64_t(place) * uint32_t(n)) >> 32);
}
AA_HD float aaMeshRest(uint32_t place, int n)
{
    return float(place * uint32_t(n)) * 0x1p-32f;
}
// Cubic B-spline: the weights of the four points, and their derivatives per mesh distance.
AA_HD void aaMeshWeights(float t, float (&w)[4])
{
    const float r = 1.0f - t, t2 = t * t, r2 = r * r;
    w[0] = (1.0f / 6.0f) * r2 * r;
    w[1] = fmaf(t2, fmaf(0.5f, t, -1.0f), 2.0f / 3.0f);
    w[2] = fmaf(r2, fmaf(0.5f, r, -1.0f), 2.0f / 3.0f);
    w[3] = (1.0f / 6.0f) * t2 * t;
}
AA_HD void aaMeshSlopes(float t, float (&d)[4])
{
    const float r = 1.0f - t;
    d[0] = -0.5f * r * r;
    d[1] = t * fmaf(1.5f, t, -2.0f);
    d[2] = -r * fmaf(1.5f, r, -2.0f);
    d[3] = 0.5f * t * t;
}

// ---------------------------------------------------------------------------------------------------------------- launches
constexpr AaLaunchInfo kPmeLaunches[] = {
    // name, reads, adds, writes, when
    { "pme locate (guest)", kBufSolX | kBufWatX | kBufBox, 0, kBufCharge, kPmeSteps },
    { "pme forward", kBufCharge | kBufBox, 0, kBufSpec, kPmeSteps },
    { "pme lines", kBufSpec, kBufAcc, kBufSpec | kBufCharge, kPmeSteps },
    { "pme backward", kBufSpec | kBufCharge | kBufBox, 0, kBufPot, kPmeSteps },
    { "pme store", kBufPot, 0, kBufWatFPme | kBufSolFPme, kEnergySteps },
};

// -------------------------------------------------------------------------------------------------------------------- sizes
struct AaPmeSizes
{
    AaMeshMode mode = AaMeshMode::Planes;
    fft::Plan  f{};
    int32_t    nWaters = 0, nSolute = 0;
    int32_t    lists = 0, capacity = 0;
    size_t     charges() const { return 3 * size_t(nWaters) + size_t(nSolute); }
    size_t     spectrum() const { return size_t(f.nx) * size_t(f.stride); }
    int        parts() const { return mode == AaMeshMode::Planes ? 4 : 1; } // of the force on a charge
    size_t     entries() const { return size_t(lists) * size_t(capacity); }
    size_t     places() const { return entries() + 8; } // for forces: at the last ones, behind the lists, it is always 0
};
inline size_t aaPmeDeviceBytes(const AaPmeSizes& s) // without the work area of cuFFT
{
    return s.entries() * sizeof(float4) + s.charges() * sizeof(int32_t) + size_t(s.parts()) * s.places() * sizeof(float4)
           + s.spectrum() * sizeof(float2) + size_t(s.lists) * (kMeshCounterStep + 1) * sizeof(int32_t)
           + 3 * size_t(kMeshAxisMax) * (2 * sizeof(float2) + sizeof(double) + sizeof(int32_t))
           + (s.mode == AaMeshMode::CuFft ? size_t(s.f.nx) * size_t(s.f.ny) * size_t(2 * s.f.half) * sizeof(float) : 0);
}

// How a mesh is transformed. 'shared': shared memory that a block may have on this GPU.
inline bool aaPmeChoose(AaPmeSizes& s, const AaPmeGrid& g, size_t shared, AaMeshMode wish = AaMeshMode::Automatic)
{
    const size_t limit = shared > 1024 ? shared - 512 : 0; // the sums of an energy step take 448 bytes of their own
    if (g.nx < kPmeGridMin || g.ny < kPmeGridMin || g.nz < kPmeGridMin || g.nx > kMeshAxisMax || g.ny > kMeshAxisMax || g.nz > kMeshAxisMax)
    {
        return false;
    }
    for (const AaMeshMode m : { AaMeshMode::Planes, AaMeshMode::Beams })
    {
        if ((wish == m || wish == AaMeshMode::Automatic) && fft::plan(s.f, g.nx, g.ny, g.nz, limit, m == AaMeshMode::Beams))
        {
            s.mode  = m;
            s.lists = m == AaMeshMode::Planes ? g.nx : (g.nx / s.f.beamX) * (g.ny / s.f.beamY);
            return true;
        }
    }
    if ((wish != AaMeshMode::CuFft && wish != AaMeshMode::Automatic) || g.nz % 2)
    {
        return false;
    }
    s.f         = fft::Plan{};
    s.f.nx      = g.nx;
    s.f.ny      = g.ny;
    s.f.half    = g.nz / 2;
    s.f.columns = s.f.half + 1;
    s.f.stride  = g.ny * s.f.columns;
    s.f.edgeX   = g.nx % 2 ? -1 : g.nx / 2;
    s.f.edgeY   = g.ny % 2 ? -1 : g.ny / 2;
    s.mode      = AaMeshMode::CuFft;
    s.lists     = 1;
    return true;
}

// The lists that a charge belongs to: one with planes, one to four with beams, that of its first point first. Bit k of the result: list[k] counts.
AA_HD int aaPmeListsOf(const fft::Plan& f, uint32_t placeX, uint32_t placeY, int (&list)[4])
{
    const int x = aaMeshFirst(placeX, f.nx);
    if (!fft::beams(f))
    {
        list[0] = x;
        return 1;
    }
    const int  y = aaMeshFirst(placeY, f.ny), across = fft::quotient(f.ny, f.perBeamY);
    const int  a = fft::quotient(x, f.perBeamX), b = fft::quotient(y, f.perBeamY);
    const bool moreX = x - a * f.beamX + 3 >= f.beamX, moreY = y - b * f.beamY + 3 >= f.beamY;
    const int  nextA = (a + 1) * f.beamX == f.nx ? 0 : a + 1, nextB = b + 1 == across ? 0 : b + 1;
    list[0] = a * across + b;
    list[1] = nextA * across + b;
    list[2] = a * across + nextB;
    list[3] = nextA * across + nextB;
    return 1 | (moreX ? 2 : 0) | (moreY ? 4 : 0) | (moreX && moreY ? 8 : 0);
}

// Room in the lists: a third more than the fullest one needs for these positions. A full list stops the run (kFlagListOverflow).
inline int32_t aaPmeCapacity(const AaPmeSizes& s, const AaSystem& sys)
{
    if (s.mode == AaMeshMode::CuFft)
    {
        return int32_t(s.charges());
    }
    std::vector<int32_t> count(size_t(s.lists), 0);
    const float3         box = sys.box.box, inv = sys.box.invBox;
    const AaMeshTilt     tilt = aaMeshTilt(sys.tilt);
    const auto           enter = [&](float3 x, float q) {
        int     list[4];
        int64_t a = aaMeshTurns(x.x, inv.x, aaInverseRest(box.x, inv.x)), b = aaMeshTurns(x.y, inv.y, aaInverseRest(box.y, inv.y));
        tilt.toFractions(a, b, aaMeshTurns(x.z, inv.z, aaInverseRest(box.z, inv.z)));
        const int bits = aaPmeListsOf(s.f, uint32_t(a), uint32_t(b), list);
        for (int k = 0; k < 4; ++k)
        {
            count[size_t(list[k & (bits > 1 ? 3 : 0)])] += q != 0.0f && (bits >> k & 1);
        }
    };
    const auto xyz = [](const float4& v) { return make_float3(v.x, v.y, v.z); };
    for (size_t w = 0; w < size_t(s.nWaters); ++w)
    {
        enter(aaFirstCharge(sys.water, xyz(sys.wO[w]), xyz(sys.wH1[w]), xyz(sys.wH2[w])), sys.water.q0);
        enter(xyz(sys.wH1[w]), sys.water.qH);
        enter(xyz(sys.wH2[w]), sys.water.qH);
    }
    for (size_t i = 0; i < size_t(s.nSolute); ++i)
    {
        enter(xyz(sys.solXQ[i]), sys.solXQ[i].w);
    }
    const int64_t most = *std::max_element(count.begin(), count.end());
    return int32_t(std::min<int64_t>(int64_t(s.charges()), (most * 4 / 3 + 256 + 31) / 32 * 32));
}

// Per position in the spectrum along an axis: the signed frequency, and the square of the Euler spline coefficient of its frequency.
inline void aaPmeAxisTables(const AaPmeSizes& s, std::vector<int32_t>& frequency, std::vector<double>& modulus)
{
    frequency.assign(3 * size_t(kMeshAxisMax), 0);
    modulus.assign(3 * size_t(kMeshAxisMax), 0.0);
    const bool own  = s.mode != AaMeshMode::CuFft;
    const int  n[3] = { s.f.nx, s.f.ny, 2 * s.f.half };
    for (int a = 0; a < 3; ++a)
    {
        for (int i = 0; i < (a < 2 ? n[a] : s.f.half + 1); ++i)
        {
            const int k = !own ? i : a == 0 ? fft::frequencyAt(s.f.x, i) : a == 1 ? fft::frequencyAt(s.f.y, i) : i == s.f.half ? i : fft::frequencyAt(s.f.z, i);
            const size_t at = size_t(a * kMeshAxisMax + i);
            frequency[at]   = 2 * k < n[a] || a == 2 ? k : k - n[a]; // of the highest frequencies -n/2 along x and y and n/2 along z, as in stock
            modulus[at]     = double(aaOrder4BSplineModSq(k, n[a]));
        }
    }
}

#ifdef __CUDACC__
// ------------------------------------------------------------------------------------------------------------ device arrays
struct AaPmeDev // every pointer is fixed for the life of the captured graphs
{
    fft::Plan      f{};
    int32_t        nWaters = 0, nSolute = 0;
    int32_t        lists = 0, capacity = 0;
    int32_t        parts = 0;            // AaPmeSizes::parts
    size_t         places = 0;           // AaPmeSizes::places
    int*           d_count    = nullptr; // [lists * kMeshCounterStep] charges in each list; 'lines' sets them to 0 for the next step. Beams: those
                                         // that start in the beam, then those that only reach into it
    int*           d_counted  = nullptr; // [lists] the first number without gaps, from 'forward' for 'backward'
    uint4*         d_entry    = nullptr; // [lists][capacity] place in the box (aaMeshPlace) and charge. Beams: those that only reach into the beam
                                         // stand at the end, backwards. CuFft: by number of the charge
    int*           d_where    = nullptr; // [charges] its place in d_entry and d_part. Beams: in the beam where it starts. Atoms without charge:
                                         // behind the lists. Charges: 3 w + (0: O or M, 1: H1, 2: H2), then 3 nWaters + s
    float4*        d_part     = nullptr; // [parts][places] force on the charge at this place of the lists, and in .w its energy
    float2*        d_spectrum = nullptr;
    float*         d_mesh     = nullptr; // CuFft only: charges, then the potential
    int*           d_flags    = nullptr; // what 'locate' has found, for overflowFlags
    int*           d_done     = nullptr; // [2] AaPmePhases: blocks of 'forward' and of 'lines' that have finished in this step
    float2*        d_wave     = nullptr; // [3][kMeshAxisMax] by position in the spectrum: wave number in 1/nm, influence function of the axis
    float4*        d_waveBox  = nullptr; // the box d_wave belongs to; .w: 1 if it has to be renewed for the box of this step
    const int*     d_frequency = nullptr; // [3][kMeshAxisMax]
    const double*  d_modulus   = nullptr; // [3][kMeshAxisMax]
    const float2 * d_turns = nullptr, *d_turnsX = nullptr, *d_turnsY = nullptr;
    float          q0 = 0.0f, qH = 0.0f, a = 0.0f; // of the water, see AaWaterModel; a = 0 with 3 sites
    float          fc = 0.0f, piBeta2 = 0.0f;      // pi^2 / beta^2
    AaMeshTilt     tilt{};
};

// ------------------------------------------------------------------------------------------------------------------- rectangular and tilted boxes
// The launches that the mesh shares with the bonded terms and with the pair forces have kernels for either kind of box, so that a rectangular one pays nothing for the
// tilt (0.5 % on an H100, mostly longer machine code): AaPmeLocate and AaPmePhases with Tilted. Of the mesh's own launches solve and lines have two kernels, too; forward,
// backward and gather ask p.tilt.any.
enum class AaMeshBox
{
    Rectangular,
    Tilted,
    Either,
};
template<AaMeshBox Kind>
AA_D bool aaMeshTilted(const AaPmeDev& p)
{
    return Kind == AaMeshBox::Either ? p.tilt.any : Kind == AaMeshBox::Tilted;
}

// ------------------------------------------------------------------------------------------------------------------- locate
// Blocks of kMeshGuestBlock threads that share a launch with kernels which write neither positions nor box, or a launch of their own. One
// thread per water or solute atom.
template<bool Tilted>
struct AaPmeLocate
{
    AaPmeDev          p{};
    AaWaterArrays     W{};
    AaSoluteArrays    S{};
    const AaBoxState* d_box = nullptr;

    __host__ __device__ int blocks() const { return (W.nWaters + S.nSolute + kMeshGuestBlock - 1) / kMeshGuestBlock; }
    AA_D uint4 place(const float4& x, float q, const float3& inv, const float3& rest) const
    {
        if (!(isfinite(x.x) && isfinite(x.y) && isfinite(x.z)))
        {
            atomicOr(p.d_flags, kFlagNonFinite);
        }
        if constexpr (Tilted)
        {
            int64_t       a = aaMeshTurns(x.x, inv.x, rest.x), b = aaMeshTurns(x.y, inv.y, rest.y);
            const int64_t c = aaMeshTurns(x.z, inv.z, rest.z);
            p.tilt.toFractions(a, b, c);
            return make_uint4(uint32_t(a), uint32_t(b), uint32_t(c), __float_as_uint(q));
        }
        else
        {
            return make_uint4(aaMeshPlace(x.x, inv.x, rest.x), aaMeshPlace(x.y, inv.y, rest.y), aaMeshPlace(x.z, inv.z, rest.z), __float_as_uint(q));
        }
    }
    // All threads of a warp come here with up to three charges, a number below 0 means none: one atomic operation per warp, charge and list. A counter answers after
    // about 0.5 us (RTX 4080), so all of them are asked before the warp waits for the first answer.
    AA_D void enter(const int (&charge)[3], const uint4 (&e)[3]) const
    {
        int list[3][4], bits[3];
#    pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            const bool counts = charge[c] >= 0 && __uint_as_float(e[c].w) != 0.0f;
            if (p.d_mesh && counts)
            {
                p.d_entry[charge[c]] = e[c];
            }
            bits[c] = counts && !p.d_mesh ? aaPmeListsOf(p.f, e[c].x, e[c].y, list[c]) : 0;
        }
        const int lane = threadIdx.x & 31;
        for (int k = 0; !p.d_mesh && k < (fft::beams(p.f) ? 4 : 1); ++k)
        {
            int      mine[3], leader[3], at[3];
            unsigned same[3];
#    pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                mine[c]   = bits[c] >> k & 1 ? list[c][k] : -1;
                same[c]   = __match_any_sync(0xffffffffU, mine[c]);
                leader[c] = __ffs(same[c]) - 1;
                at[c]     = 0;
                if (mine[c] >= 0 && lane == leader[c])
                {
                    at[c] = atomicAdd(p.d_count + size_t(mine[c]) * kMeshCounterStep + (k ? 1 : 0), __popc(same[c]));
                }
            }
#    pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                at[c] = __shfl_sync(0xffffffffU, at[c], leader[c]) + __popc(same[c] & ((1U << lane) - 1U));
                if (mine[c] < 0)
                {
                    continue;
                }
                if (at[c] >= p.capacity)
                {
                    atomicOr(p.d_flags, kFlagListOverflow);
                    continue;
                }
                const size_t to = size_t(mine[c]) * p.capacity + (k ? p.capacity - 1 - at[c] : at[c]);
                p.d_entry[to] = e[c];
                if (k == 0) // its force comes from the list of its first point
                {
                    p.d_where[charge[c]] = int(to);
                }
            }
        }
    }
    AA_D void operator()(int block, int /*blocks*/) const
    {
        const float3 box = d_box->box, inv = d_box->invBox;
        const float3 rest = make_float3(aaInverseRest(box.x, inv.x), aaInverseRest(box.y, inv.y), aaInverseRest(box.z, inv.z));
        const int    i    = block * int(blockDim.x) + int(threadIdx.x);
        if (i == 0)
        {
            const float4 old = *p.d_waveBox;
            *p.d_waveBox     = make_float4(box.x, box.y, box.z, old.x == box.x && old.y == box.y && old.z == box.z ? 0.0f : 1.0f);
            p.d_done[0] = p.d_done[1] = 0;
        }
        uint4 e[3]      = {};
        int   charge[3] = { -1, -1, -1 };
        if (i < W.nWaters)
        {
            const float4 o = W.wO[i], h1 = W.wH1[i], h2 = W.wH2[i];
            uint4&       first = e[0];
            first = place(o, p.q0, inv, rest);
            if (p.a != 0.0f) // the M site, aaMSite: added to the place of O, so that its FP32 rounding in a large box does no harm
            {
                const auto step = [&](float vO, float v1, float v2, float perEdge) { return p.a * ((v1 - vO) + (v2 - vO)) * perEdge; };
                float3     d    = make_float3(step(o.x, h1.x, h2.x, inv.x), step(o.y, h1.y, h2.y, inv.y), step(o.z, h1.z, h2.z, inv.z));
                if constexpr (Tilted)
                {
                    d = aaTiltFraction(d, p.tilt.ratio);
                }
                first.x += unsigned(__float2int_rn(d.x * 0x1p32f));
                first.y += unsigned(__float2int_rn(d.y * 0x1p32f));
                first.z += unsigned(__float2int_rn(d.z * 0x1p32f));
            }
            e[1]      = place(h1, p.qH, inv, rest);
            e[2]      = place(h2, p.qH, inv, rest);
            charge[0] = 3 * i, charge[1] = 3 * i + 1, charge[2] = 3 * i + 2;
        }
        else if (i < W.nWaters + S.nSolute)
        {
            const float4 x = S.xq[i - W.nWaters];
            e[0]           = place(x, x.w, inv, rest);
            charge[0]      = 2 * W.nWaters + i;
        }
        enter(charge, e);
    }
};
template<bool Tilted>
__global__ void __launch_bounds__(kMeshGuestBlock) aaPmeLocateKernel(const AaPmeLocate<Tilted> locate)
{
    locate(blockIdx.x, gridDim.x);
}

// ------------------------------------------------------------------------------------------------------------------- forward
// Planes: a block goes through the lists of its plane and of the three before. How many charges they have, and the k-th of them: its place in the
// lists, and which of its parts (AaPmeDev::d_part) belongs to this block.
struct AaPmeEntry
{
    int    part; // 4: there is no k-th charge
    size_t at;
};
AA_D int aaPmePlaneCounts(const AaPmeDev& p, const int* d_count, int step, int block, int (&count)[4])
{
    int all = 0;
#    pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const int list = block >= j ? block - j : block - j + p.f.nx;
        count[j]       = min(d_count[size_t(list) * step], p.capacity);
        all += count[j];
    }
    return all;
}
AA_D AaPmeEntry aaPmePlaneEntry(const AaPmeDev& p, const int (&count)[4], int block, int k)
{
    const fft::Turn t    = fft::turnOf(k, count);
    const int       list = block >= t.back ? block - t.back : block - t.back + p.f.nx;
    return { t.back, size_t(list) * p.capacity + t.at };
}
// First plane and row of a beam, and of a charge relative to them: -3 to beamX - 1 and beamY - 1
struct AaPmeBeam
{
    int x, y;
};
AA_D AaPmeBeam aaPmeBeam(const fft::Plan& f, int block)
{
    const int across = fft::quotient(f.ny, f.perBeamY), a = block / across;
    return { a * f.beamX, (block - a * across) * f.beamY };
}
AA_D int aaPmeRelative(int first, int from, int width, int n)
{
    const int d = first - from;
    return d < -3 ? d + n : d >= width ? d - n : d;
}

// The influence function without 1 / m^2 is a product of three functions of one axis each; that of x has the factor fc / (pi V). FP64, but
// only for a new box: one entry per thread.
// In a tilted box only the part of the splines is such a product. Along a line of the mesh m = (e.x u, y + e.y u, z + e.z u) with a unit vector e, and
// u = k s; the table has u for x, whole numbers for y and z, and behind the tables (1 / by, -yz / cz), (1 / cz, e.x), (e.y, e.z). So
// m^2 = u (u + 2 (y e.y + z e.z)) + y^2 + z^2 needs only one number more than in a rectangular box, where it is u^2 + y^2 + z^2.
template<AaMeshBox Kind = AaMeshBox::Either>
AA_D void aaPmeWaveTable(const AaPmeDev& p, int entry)
{
    const bool tilted   = aaMeshTilted<Kind>(p);
    const int  first[4] = { p.f.nx, p.f.ny, p.f.half + 1, tilted ? 3 : 0 };
    int       a = 0;
    while (a < 4 && entry >= first[a])
    {
        entry -= first[a++];
    }
    if (a == 4 || p.d_waveBox->w == 0.0f)
    {
        return;
    }
    const float4 b  = *p.d_waveBox;
    const int    at = a * kMeshAxisMax + entry;
    const double c  = a == 0 ? double(p.fc) / (kPi * double(b.x) * double(b.y) * double(b.z)) : 1.0;
    if (tilted)
    {
        const double x = 1.0 / double(b.x), y = -double(p.tilt.ratio.xy) / double(b.y);
        const double z = (double(p.tilt.ratio.yz) * double(p.tilt.ratio.xy) - double(p.tilt.ratio.xz)) / double(b.z), s = sqrt(x * x + y * y + z * z);
        if (a == 3)
        {
            p.d_wave[at] = entry == 0   ? make_float2(float(1.0 / double(b.y)), float(-double(p.tilt.ratio.yz) / double(b.z)))
                           : entry == 1 ? make_float2(float(1.0 / double(b.z)), float(x / s))
                                        : make_float2(float(y / s), float(z / s));
        }
        else
        {
            p.d_wave[at] = make_float2(float(double(p.d_frequency[at]) * (a == 0 ? s : 1.0)), float(c * p.d_modulus[at]));
        }
        return;
    }
    const double m  = double(p.d_frequency[at]) / double(a == 0 ? b.x : a == 1 ? b.y : b.z);
    p.d_wave[at]    = make_float2(float(m), float(c * p.d_modulus[at] * exp(-double(p.piBeta2) * m * m)));
}

AA_D void aaPmePassFlags(const AaPmeDev& p, int block, AaAccumulators* d_acc) // one thread per block
{
    if (block == 0 && *p.d_flags)
    {
        atomicOr(&d_acc->overflowFlags, *p.d_flags);
    }
}
// The same number, but the compiler no longer knows that. What follows from it is computed again instead of being kept in registers during a pass
// of the transform, which needs all of them.
AA_D int aaPmeAgain(int v)
{
    asm volatile("" : "+r"(v));
    return v;
}
// Block `block` of p.lists, with f.threads threads and fft::planeBytes(f) of shared memory
template<bool Beams, AaMeshBox Kind = AaMeshBox::Either>
AA_D void aaPmeForward(const AaPmeDev& p, AaAccumulators* __restrict__ d_acc, const int block)
{
    extern __shared__ float2     s_mesh[];
    const fft::Plan&             f = p.f;
    const fft::Work<Beams>       work{ f, int(threadIdx.x), s_mesh };
    [[maybe_unused]] AaPmeBeam   beam{ 0, 0 };
    int                          count[4];
    if constexpr (Beams)
    {
        beam = aaPmeBeam(f, block);
    }
    int  all;
    bool met = false;
    if constexpr (Beams)
    {
        const int* counted = p.d_count + size_t(block) * kMeshCounterStep;
        count[0] = min(counted[0], p.capacity), count[1] = min(counted[1], p.capacity - count[0]), all = count[0] + count[1];
        met      = counted[0] + counted[1] > p.capacity;
    }
    else
    {
        all = aaPmePlaneCounts(p, p.d_count, kMeshCounterStep, block, count);
    }
    if (threadIdx.x == 0)
    {
        if (met)
        {
            atomicOr(&d_acc->overflowFlags, kFlagListOverflow);
        }
        p.d_counted[block] = met ? 0 : count[0]; // charges of other beams have taken places: 'backward' must not look for them in this one
        aaPmePassFlags(p, block, d_acc);
    }
    work.clear(p.d_turns);
    __syncthreads();
    for (int k = threadIdx.x; k < all; k += f.threads)
    {
        AaPmeEntry at;
        if constexpr (Beams)
        {
            at = { 0, size_t(block) * p.capacity + (k < count[0] ? k : p.capacity - 1 - (k - count[0])) };
        }
        else
        {
            at = aaPmePlaneEntry(p, count, block, k);
        }
        const uint4 e = p.d_entry[at.at];
        float            x[4], y[4], z[4];
        aaMeshWeights(aaMeshRest(e.x, f.nx), x);
        aaMeshWeights(aaMeshRest(e.y, f.ny), y);
        aaMeshWeights(aaMeshRest(e.z, 2 * f.half), z);
        const float charge = __uint_as_float(e.w) * (1.0f / fft::chargeUnit);
        const int   firstY = aaMeshFirst(e.y, f.ny), firstZ = aaMeshFirst(e.z, 2 * f.half);
        const auto  add = [&](int point, float share) { atomicAdd(reinterpret_cast<int*>(s_mesh) + point, __float2int_rn(share)); };
        if constexpr (Beams)
        {
            fft::sumOnBeam(f, charge, aaPmeRelative(aaMeshFirst(e.x, f.nx), beam.x, f.beamX, f.nx), aaPmeRelative(firstY, beam.y, f.beamY, f.ny),
                           firstZ, x, y, z, add);
        }
        else
        {
            float along = x[0];
#    pragma unroll
            for (int j = 1; j < 4; ++j)
            {
                along = at.part == j ? x[j] : along;
            }
            fft::sumOnPlane(f, charge * along, firstY, firstZ, y, z, add);
        }
    }
    __syncthreads();
    unsigned high = 0;
    work.sums(high);
    if (high >> 31)
    {
        atomicOr(&d_acc->overflowFlags, kFlagNonFinite);
    }
    for (int step = 1; step + 1 < work.steps(); ++step)
    {
        __syncthreads();
        work.forward(step);
    }
    __syncthreads();
    if constexpr (Beams)
    {
        beam = aaPmeBeam(f, aaPmeAgain(block));
    }
    work.leave(p.d_spectrum + size_t(Beams ? beam.x : block) * f.stride + size_t(Beams ? beam.y : 0) * f.columns);
    aaPmeWaveTable<Kind>(p, block + int(threadIdx.x) * p.lists);
}
template<bool Beams>
__global__ void __launch_bounds__(fft::planeThreads, 2) aaPmeForwardKernel(const AaPmeDev p, AaAccumulators* __restrict__ d_acc)
{
    aaPmeForward<Beams>(p, d_acc, blockIdx.x);
}

// --------------------------------------------------------------------------------------------------------------------- lines
// A number as the sum of two floats, about 48 bits: FP64 would take most of the time of an energy step, cards for games are slow at it.
struct AaPmePair
{
    float hi = 0.0f, lo = 0.0f;
};
AA_D AaPmePair operator+(const AaPmePair& a, const AaPmePair& b)
{
    const float s = a.hi + b.hi, t = s - a.hi, rest = ((a.hi - (s - t)) + (b.hi - t)) + (a.lo + b.lo), sum = s + rest;
    return { sum, rest - (sum - s) };
}
AA_D AaPmePair operator*(const AaPmePair& a, float c)
{
    const float product = __fmul_rn(a.hi, c); // not to be fused with the sum below
    return { product, fmaf(a.hi, c, -product) + a.lo * c };
}
// A sum of floats that keeps its rounding errors
struct AaPmeSum : AaPmePair
{
    AA_D void add(float v)
    {
        const float s = hi + v, b = s - hi;
        lo += (hi - (s - b)) + (v - b);
        hi = s;
    }
};
// One mode after the other of a line along x: y and z are the same for all of them, so four sums give the energy and the whole tensor.
struct AaPmeModes
{
    AaPmeSum energy, g, gx, gxx; // of e, e (1/m^2 + pi^2/beta^2), and the same times x and x^2
};
// cross, only in a tilted box: 2 (y e.y + z e.z), see aaPmeWaveTable
template<bool CalcEV, bool Tilted>
AA_D float2 aaPmeMode(const float2 v, float2 u, float across, float cross, float scale, float piBeta2, bool edge, AaPmeModes& sum)
{
    const float m2     = fmaf(u.x, Tilted ? u.x + cross : u.x, across);
    const float inv    = m2 > 0.0f ? __frcp_rn(m2) : 0.0f; // 0 only at the origin
    const float weight = Tilted ? scale * u.y * inv * expf(-piBeta2 * m2) : scale * u.y * inv;
    if constexpr (CalcEV)
    {
        const float e = fmaf(v.x, v.x, v.y * v.y) * weight, g = fmaf(e, inv, e * piBeta2), gx = g * u.x;
        sum.energy.add(e);
        sum.g.add(g);
        sum.gx.add(edge && !Tilted ? 0.0f : gx); // the highest frequency stands for both signs. Stock doesn't do this, and in a tilted box we do as stock
        sum.gxx.add(gx * u.x);
    }
    return make_float2(v.x * weight, v.y * weight);
}
// Energy and virial of the modes of a thread, Xi = e ((1/m^2 + pi^2/beta^2) m m - 1/2). 'share': 1/2 for modes that are their own partner at -z
// d_unit: the constants of a tilted box, see aaPmeWaveTable
template<bool Tilted>
AA_D void aaPmeModeTotals(const AaPmeModes& m, float y, float z, bool edgeY, bool edgeZ, float share, const float2* d_unit, AaPmePair (&t)[8])
{
    const AaPmePair e = m.energy * share, half = e * -0.5f, g = m.g * share, gx = m.gx * share;
    t[0] = e;
    t[7] = AaPmePair{};
    if constexpr (Tilted)
    {
        const float     ex = d_unit[1].y, ey = d_unit[2].x, ez = d_unit[2].y;
        const AaPmePair gxx = m.gxx * share, xu = gxx * ex, yu = gx * y + gxx * ey, zu = gx * z + gxx * ez; // sums of g u m
        const AaPmePair ys = g * y + gx * ey, zs = g * z + gx * ez;                                          // sums of g m
        t[1] = xu * ex + half;
        t[2] = ys * y + yu * ey + half;
        t[3] = zs * z + zu * ez + half;
        t[4] = yu * ex;
        t[5] = zu * ex;
        t[6] = zs * y + zu * ey;
    }
    else
    {
        const float yy = edgeY ? 0.0f : y, zz = edgeZ ? 0.0f : z;
        t[1] = m.gxx * share + half;
        t[2] = g * y * y + half;
        t[3] = g * z * z + half;
        t[4] = gx * yy;
        t[5] = gx * zz;
        t[6] = g * yy * zz;
    }
}
// Adds the totals of all threads. Two threads at a time share the numbers: after three rounds every thread of a warp has one of the eight.
template<int Warps>
AA_D void aaPmeAddTotals(AaPmePair (&t)[8], AaAccumulators* d_acc)
{
    __shared__ double s_sum[Warps][8];
    const auto        other = [](const AaPmePair& v, int off) {
        return AaPmePair{ __shfl_xor_sync(0xffffffffU, v.hi, off), __shfl_xor_sync(0xffffffffU, v.lo, off) };
    };
    const int lane = threadIdx.x & 31;
#    pragma unroll
    for (int many = 4; many > 0; many >>= 1)
    {
        const bool upper = lane & (4 * many);
#    pragma unroll
        for (int c = 0; c < many; ++c)
        {
            const AaPmePair mine = upper ? t[c + many] : t[c], yours = upper ? t[c] : t[c + many];
            t[c] = mine + other(yours, 4 * many);
        }
    }
    t[0] = t[0] + other(t[0], 2);
    t[0] = t[0] + other(t[0], 1);
    if ((lane & 3) == 0)
    {
        s_sum[threadIdx.x >> 5][lane >> 2] = double(t[0].hi) + double(t[0].lo);
    }
    __syncthreads();
    if (threadIdx.x < 7)
    {
        double all = 0.0;
#    pragma unroll
        for (int w = 0; w < Warps; ++w)
        {
            all += s_sum[w][threadIdx.x];
        }
        aaAtomicAddDouble(threadIdx.x == 0 ? &d_acc->energy[kEnerPmeRecip] : &d_acc->virialPme[threadIdx.x - 1], all);
    }
}
// Block `block` of `blocks`, with Threads threads for f.lines lines and fft::lineBytes(f, f.nx, 2) of shared memory
template<bool CalcEV, int Threads, bool Tilted>
AA_D void aaPmeLines(const AaPmeDev& p, AaAccumulators* __restrict__ d_acc, const int block, const int blocks)
{
    extern __shared__ float2 s_line[];
    const fft::Plan&         f    = p.f;
    int                      y, z;
    bool                     used; // the other lines only fill a cache line
    float                    waveY, waveZ, across, cross = 0.0f, scale;
    // Inside the pair forces every pass gets its numbers anew. Otherwise the compiler keeps sums of them over all passes, and there is no register for that.
    const auto               again = [](int v) { return Threads == fft::lineThreads ? v : aaPmeAgain(v); };
    const auto               modes = [&] {
        // The mask comes from the shift: ptxas would merge f.lines - 1 with the one in fft::Line and keep it over a pass (a spill on sm_90).
        const int line = block * f.lines + int(threadIdx.x & ~(~0U << f.shift));
        y = fft::quotient(line, f.perColumns), z = line - y * f.columns;
        used = y < f.ny && z <= f.half;
        const float2 v = used ? p.d_wave[kMeshAxisMax + y] : make_float2(0.0f, 0.0f), w = used ? p.d_wave[2 * kMeshAxisMax + z] : v;
        waveY = v.x, waveZ = w.x;
        if constexpr (Tilted)
        {
            const float2 a = p.d_wave[kMeshLattice], b = p.d_wave[kMeshLattice + 1], c = p.d_wave[kMeshLattice + 2];
            waveY = v.x * a.x, waveZ = fmaf(w.x, b.x, v.x * a.y);
            cross = 2.0f * fmaf(waveY, c.x, waveZ * c.y);
        }
        across = fmaf(waveY, waveY, waveZ * waveZ), scale = v.y * w.y;
    };
    // On their way during the first passes, which have no register to spare in a step with energies, nor for 'cross' inside the pair forces.
    constexpr bool late = CalcEV || (Tilted && Threads != fft::lineThreads);
    if constexpr (!late)
    {
        modes();
    }
    for (int i = block * Threads + threadIdx.x; i < p.lists; i += blocks * Threads)
    {
        int* counted = p.d_count + size_t(i) * kMeshCounterStep; // 'forward' is done with the lists
        counted[0] = counted[1] = 0;
    }
    AaPmeModes sum;
    const auto solve = [&](int x, int, float2 u, float2& value) {
        value = used ? aaPmeMode<CalcEV, Tilted>(value, u, across, cross, scale, p.piBeta2, x == f.edgeX, sum) : make_float2(0.0f, 0.0f);
    };
    const auto lines = [&] { return fft::Line<Threads>{ f, f.x, f.stride, f.lines, again(threadIdx.x), s_line }; };
    const auto inner = [&] { return again(f.x.passes) - (CalcEV ? 1 : 2); };
    const auto at    = [&] { return p.d_spectrum + size_t(again(block)) * f.lines; };
    lines().begin(at(), p.d_turnsX, p.d_wave);
    for (int i = 1, last = inner(); i <= last; ++i)
    {
        __syncthreads();
        lines().forward(i);
    }
    __syncthreads();
    if constexpr (late)
    {
        modes();
    }
    lines().template middle<CalcEV>(solve);
    if constexpr (CalcEV) // before the way back, which needs the registers
    {
        AaPmePair t[8];
        aaPmeModeTotals<Tilted>(sum, waveY, waveZ, y == f.edgeY, z == f.half, z == 0 || z == f.half ? 0.5f : 1.0f, p.d_wave + kMeshLattice, t);
        aaPmeAddTotals<Threads / 32>(t, d_acc);
    }
    for (int i = inner(); i > 0; --i)
    {
        __syncthreads();
        lines().backward(i);
    }
    __syncthreads();
    lines().end(at());
}
// 3 blocks per SM instead of 4 with energies: 80 registers instead of 64, because the sums don't fit beside radix 13 (spills on sm_90)
template<bool CalcEV, bool Tilted>
__global__ void __launch_bounds__(fft::lineThreads, (CalcEV ? 3 : 4)) aaPmeLinesKernel(const AaPmeDev p, AaAccumulators* __restrict__ d_acc)
{
    aaPmeLines<CalcEV, fft::lineThreads, Tilted>(p, d_acc, blockIdx.x, gridDim.x);
}

// Beams only: the lines along y, a block for f.lines neighbouring columns of a plane
template<int Sign>
__global__ void __launch_bounds__(fft::lineThreads, 4) aaPmeLinesYKernel(const AaPmeDev p)
{
    extern __shared__ float2 s_line[];
    const fft::Plan&         f      = p.f;
    const int                groups = (f.half + f.lines) / f.lines, x = blockIdx.x / groups, group = blockIdx.x - x * groups;
    const fft::Line<>        lines{ f, f.y, f.columns, min(f.lines, f.half + 1 - group * f.lines), int(threadIdx.x), s_line };
    float2*                  at   = p.d_spectrum + size_t(x) * f.stride + group * f.lines;
    const int                last = f.y.passes - 1;
    if constexpr (Sign < 0)
    {
        lines.begin(at, p.d_turnsY, nullptr);
        for (int i = 1; i < last; ++i)
        {
            __syncthreads();
            lines.forward(i);
        }
        __syncthreads();
        lines.leave(at);
    }
    else
    {
        lines.enter(at, p.d_turnsY);
        for (int i = last - 1; i > 0; --i)
        {
            __syncthreads();
            lines.backward(i);
        }
        __syncthreads();
        lines.end(at);
    }
}

// ------------------------------------------------------------------------------------------------------------------ backward
AA_D float4 aaPmePart(const fft::Reading& r, float q, const float3& perNm)
{
    return make_float4(-q * perNm.x * r.alongX, -q * perNm.y * r.alongY, -q * perNm.z * r.alongZ, 0.5f * q * r.value);
}
// In a tilted box the other vectors have a part along x and y, too: aaTiltForce with edges and inverse edges multiplied in
struct AaMeshShear
{
    float xy = 0.0f, xz = 0.0f, yz = 0.0f;
    AA_D AaMeshShear(bool tilted, const AaMeshTilt& t, const float3& box, const float3& inv)
    {
        if (tilted)
        {
            xy = t.ratio.xy * box.x * inv.y, xz = t.ratio.xz * box.x * inv.z, yz = t.ratio.yz * box.y * inv.z;
        }
    }
    AA_D void operator()(float4& f) const
    {
        f.y = fmaf(-xy, f.x, f.y);
        f.z = fmaf(-xz, f.x, fmaf(-yz, f.y, f.z));
    }
};
// 'f': from fft::planBack. Planes: a part of the force on every charge that reaches into the plane. Beams: the force on every charge that starts there.
template<bool Beams, AaMeshBox Kind = AaMeshBox::Either>
AA_D void aaPmeBackward(const AaPmeDev& p, const fft::Plan& f, const AaBoxState* __restrict__ d_box, AaAccumulators* __restrict__ d_acc, const int block)
{
    extern __shared__ float2   s_mesh[];
    const fft::Work<Beams>     work{ f, int(threadIdx.x), s_mesh };
    [[maybe_unused]] AaPmeBeam beam{ 0, 0 };
    [[maybe_unused]] int       count[4];
    if constexpr (Beams)
    {
        beam = aaPmeBeam(p.f, block);
        work.enter(p.d_spectrum, p.d_turns, beam.x, beam.y);
    }
    else
    {
        work.enter(p.d_spectrum + size_t(block) * f.stride, p.d_turns);
    }
    for (int step = 1; step + 1 < work.steps(); ++step)
    {
        __syncthreads();
        work.backward(step);
    }
    __syncthreads();
    // The first charge is on its way while the last pass runs.
    int        all, k = threadIdx.x;
    uint4      e  = make_uint4(0, 0, 0, 0);
    AaPmeEntry at = { 0, 0 };
    if constexpr (Beams)
    {
        all = p.d_counted[block];
    }
    else
    {
        all = aaPmePlaneCounts(p, p.d_counted, 1, block, count);
    }
    const auto request = [&] {
        if constexpr (Beams)
        {
            at.at = size_t(block) * p.capacity + k;
        }
        else
        {
            at = aaPmePlaneEntry(p, count, block, k);
        }
        e = p.d_entry[at.at];
    };
    if (k < all)
    {
        request();
    }
    work.fill();
    __syncthreads();
    k = aaPmeAgain(int(threadIdx.x));
    if constexpr (Beams)
    {
        beam  = aaPmeBeam(p.f, aaPmeAgain(block));
        at.at = size_t(block) * p.capacity + k;
    }
    else
    {
        all = count[0] + count[1] + count[2] + count[3];
        if (k < all)
        {
            at = aaPmePlaneEntry(p, count, block, k);
        }
    }
    const float3      inv   = d_box->invBox;
    const float3      perNm = make_float3(float(f.nx) * inv.x, float(f.ny) * inv.y, float(2 * f.half) * inv.z);
    const AaMeshShear shear(aaMeshTilted<Kind>(p), p.tilt, d_box->box, inv);
    while (k < all)
    {
        float       x[4], y[4], z[4], slopeX[4], slopeY[4], slopeZ[4];
        const float restX = aaMeshRest(e.x, f.nx), restY = aaMeshRest(e.y, f.ny), restZ = aaMeshRest(e.z, 2 * f.half);
        aaMeshWeights(restX, x);
        aaMeshWeights(restY, y);
        aaMeshWeights(restZ, z);
        aaMeshSlopes(restX, slopeX);
        aaMeshSlopes(restY, slopeY);
        aaMeshSlopes(restZ, slopeZ);
        const int    firstY = aaMeshFirst(e.y, f.ny), firstZ = aaMeshFirst(e.z, 2 * f.half);
        const auto   get = [&](int point) { return reinterpret_cast<const float*>(s_mesh)[point]; };
        fft::Reading r;
        size_t       to = at.at;
        if constexpr (Beams)
        {
            r = fft::readInBeam(f, aaMeshFirst(e.x, f.nx) - beam.x, firstY - beam.y, firstZ, x, slopeX, y, slopeY, z, slopeZ, get);
        }
        else
        {
            float along = x[0], slope = slopeX[0];
#    pragma unroll
            for (int j = 1; j < 4; ++j)
            {
                along = at.part == j ? x[j] : along;
                slope = at.part == j ? slopeX[j] : slope;
            }
            r  = fft::readOnPlane(f, firstY, firstZ, along, slope, y, slopeY, z, slopeZ, get);
            to += at.part * p.places;
        }
        float4 force = aaPmePart(r, __uint_as_float(e.w), perNm);
        if (aaMeshTilted<Kind>(p))
        {
            shear(force);
        }
        if (!(isfinite(force.x) && isfinite(force.y) && isfinite(force.z)))
        {
            atomicOr(&d_acc->overflowFlags, kFlagNonFinite);
        }
        p.d_part[to] = force;
        k += f.threads;
        if (k < all)
        {
            request();
        }
    }
}

template<bool Beams>
__global__ void __launch_bounds__(fft::planeThreads, 2)
        aaPmeBackwardKernel(const AaPmeDev p, const fft::Plan f, const AaBoxState* __restrict__ d_box, AaAccumulators* __restrict__ d_acc)
{
    aaPmeBackward<Beams>(p, f, d_box, d_acc, blockIdx.x);
}

// ----------------------------------------------------------------------------------- the mesh inside the launch of the pair forces
// Planes only, steps without energies. The pair forces keep the arithmetic units busy, the mesh mostly waits for memory: side by side they take
// little more than the pair forces alone. On a V100 this also hides that the machine code of every other kernel has to come from memory again, because
// the pair forces fill the L2 cache (DHFR: 52 us per step for the mesh, inside the launch about 1).
// The order of the blocks: forward, the first `a` of the pair forces, lines, those up to `b`, backward, the rest. A phase waits for the one
// before it. That is safe because the blocks of a launch start in the order of their numbers (the scans and sorts of CUB rely on it, too),
// and a block only waits for blocks with smaller numbers. Should a card ever do it differently, the wait ends after about a second and the
// run stops with kFlagMeshPhase.
constexpr int kFlagMeshPhase = 1 << 10; // the same bit as kFlagPmePhase of AA-V2, whose text in the engine fits both
AA_D void aaPmeDone(int* d_done) // every thread, behind the last store of the block
{
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence();
        atomicAdd(d_done, 1);
    }
}
AA_D void aaPmeAwait(const int* d_done, int blocks, AaAccumulators* d_acc) // every thread, before the first load that depends on those blocks
{
    if (threadIdx.x == 0)
    {
        const volatile int *done = d_done, *flags = &d_acc->overflowFlags;
        for (int i = 0; *done < blocks; ++i)
        {
            // Hundreds of steps may be on their way when a flag comes up. They don't count, so they don't wait long. No good step waits half a millisecond.
            if ((i & 1023) == 1023 && *flags) break;
            if (i == 1 << 20)
            {
                atomicOr(&d_acc->overflowFlags, kFlagMeshPhase);
                break;
            }
            __nanosleep(100);
        }
        __threadfence(); // the loads of all threads behind the barrier see what those blocks have written
    }
    __syncthreads();
}
template<bool Tilted>
struct AaPmePhases
{
    AaPmeDev          p{}; // f.lines: twice as many as in aaPmeLinesKernel, for blocks with twice as many threads
    const AaBoxState* d_box = nullptr;
    AaAccumulators*   d_acc = nullptr;
    int               planes = 0, lines = 0;           // blocks of forward and of backward, and of lines; 0: nothing of the mesh in this launch
    int               firstLines = 0, firstBack = 0;   // block

    __host__ __device__ int blocks() const { return 2 * planes + lines; }
    AA_D auto tilt([[maybe_unused]] const AaTilt& t) const // for the pair forces, see AaNbNoGuest
    {
        if constexpr (Tilted) return t;
        else return AaNoTilt{};
    }
    // Every block of the launch starts with this. It does the block's part of the mesh and returns -1, or it returns the number of the block among
    // those of the pair forces. Out (AaNbOut): the kernels for the virial and for energies are built without the mesh.
    template<int Out>
    AA_D int place(const int n) const
    {
        if constexpr (Out == 0)
        {
            constexpr AaMeshBox kind = Tilted ? AaMeshBox::Tilted : AaMeshBox::Rectangular;
            if (n < planes)
            {
                aaPmeForward<false, kind>(p, d_acc, n);
                aaPmeDone(p.d_done);
                return -1;
            }
            if (unsigned(n - firstLines) < unsigned(lines))
            {
                aaPmeAwait(p.d_done, planes, d_acc);
                aaPmeLines<false, 2 * fft::lineThreads, Tilted>(p, d_acc, n - firstLines, lines);
                aaPmeDone(p.d_done + 1);
                return -1;
            }
            if (unsigned(n - firstBack) < unsigned(planes))
            {
                aaPmeAwait(p.d_done + 1, lines, d_acc);
                aaPmeBackward<false, kind>(p, p.f, d_box, d_acc, n - firstBack);
                return -1;
            }
            return n - planes - (n < firstLines ? 0 : lines) - (n < firstBack ? 0 : planes);
        }
        return n;
    }
};

// ------------------------------------------------------------------------------------------------------- forces for the update
// Mesh forces for single threads, see AaNoMesh: always the plain force. A weight for split time steps belongs into the kick.
struct AaMeshForce
{
    const float4* d_part      = nullptr; // see AaPmeDev
    const int*    d_where     = nullptr;
    size_t        places      = 0;
    int           parts       = 1; // 1 or 4
    int           firstSolute = 0; // 3 nWaters
    float         a           = 0.0f; // of the M site, 0 with 3 sites

    AA_D float3 charge(int i) const
    {
        const float4* at = d_part + d_where[i];
        const float4  b  = *at;
        float3        f  = make_float3(b.x, b.y, b.z);
        if (parts > 1)
        {
#    pragma unroll
            for (int k = 1; k < 4; ++k)
            {
                const float4 c = at[k * places];
                f = make_float3(f.x + c.x, f.y + c.y, f.z + c.z);
            }
        }
        return f;
    }
    AA_D void water(int w, float3 (&f)[3]) const
    {
        const float3 first = charge(3 * w);
        f[0]               = first;
        f[1]               = charge(3 * w + 1);
        f[2]               = charge(3 * w + 2);
        if (a != 0.0f)
        {
            f[0] = make_float3(0.0f, 0.0f, 0.0f);
            aaSpreadM(first, a, f[0], f[1], f[2]);
        }
    }
    AA_D float3 solute(int s) const { return charge(firstSolute + s); }
};
// Energy steps: the plain mesh forces for the arrays fPme. One thread per water or solute atom.
__global__ void __launch_bounds__(128) aaPmeStoreKernel(const AaMeshForce mesh, AaWaterArrays W, AaSoluteArrays S)
{
    const int  i  = blockIdx.x * 128 + threadIdx.x;
    const auto f4 = [](const float3& f) { return make_float4(f.x, f.y, f.z, 0.0f); };
    if (i < W.nWaters)
    {
        float3 f[3];
        mesh.water(i, f);
        W.fPmeO[i]  = f4(f[0]);
        W.fPmeH1[i] = f4(f[1]);
        W.fPmeH2[i] = f4(f[2]);
    }
    else if (i < W.nWaters + S.nSolute)
    {
        S.fPme[i - W.nWaters] = f4(mesh.solute(i - W.nWaters));
    }
}

// --------------------------------------------------------------------------------------------------------- the way with cuFFT
// One warp per charge: a lane adds to (or reads) two of the 64 points.
AA_D size_t aaPmePoint(const fft::Plan& f, const uint4& e, int jx, int jy, int jz)
{
    const int x = aaMeshFirst(e.x, f.nx) + jx, y = aaMeshFirst(e.y, f.ny) + jy, z = aaMeshFirst(e.z, 2 * f.half) + jz;
    return (size_t(x < f.nx ? x : x - f.nx) * f.ny + (y < f.ny ? y : y - f.ny)) * (2 * f.half) + (z < 2 * f.half ? z : z - 2 * f.half);
}
__global__ void __launch_bounds__(256) aaPmeClearKernel(const AaPmeDev p, AaAccumulators* __restrict__ d_acc)
{
    const size_t points = size_t(p.f.nx) * size_t(p.f.ny) * size_t(2 * p.f.half);
    for (size_t i = size_t(blockIdx.x) * 256 + threadIdx.x; i < points; i += size_t(gridDim.x) * 256)
    {
        p.d_mesh[i] = 0.0f;
    }
    if (threadIdx.x == 0)
    {
        aaPmePassFlags(p, blockIdx.x, d_acc);
    }
}
__global__ void __launch_bounds__(128) aaPmeSpreadKernel(const AaPmeDev p, const int charges)
{
    const int i = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (int(threadIdx.x + blockIdx.x * 128) < p.f.nx + p.f.ny + p.f.half + 4)
    {
        aaPmeWaveTable(p, threadIdx.x + blockIdx.x * 128);
    }
    if (i >= charges)
    {
        return;
    }
    const uint4 e = p.d_entry[i];
    const float q = __uint_as_float(e.w);
    if (q == 0.0f)
    {
        return;
    }
    float x[4], y[4], z[4];
    aaMeshWeights(aaMeshRest(e.x, p.f.nx), x);
    aaMeshWeights(aaMeshRest(e.y, p.f.ny), y);
    aaMeshWeights(aaMeshRest(e.z, 2 * p.f.half), z);
#    pragma unroll
    for (int k = 0; k < 2; ++k)
    {
        const int jz = lane & 3, jy = lane >> 2 & 3, jx = (lane >> 4) + 2 * k;
        atomicAdd(p.d_mesh + aaPmePoint(p.f, e, jx, jy, jz), q * x[jx] * y[jy] * z[jz]);
    }
}
template<bool CalcEV, bool Tilted>
__global__ void __launch_bounds__(256) aaPmeSolveKernel(const AaPmeDev p, AaAccumulators* __restrict__ d_acc)
{
    // A block for 256 columns (y, z) in the order of the memory; a thread takes one column from the first to the last x.
    const fft::Plan& f    = p.f;
    const int        line = blockIdx.x * 256 + threadIdx.x, y = line / f.columns, z = line - y * f.columns;
    const bool       used = y < f.ny;
    float2           v = used ? p.d_wave[kMeshAxisMax + y] : make_float2(0.0f, 0.0f), w = p.d_wave[2 * kMeshAxisMax + z];
    float            cross = 0.0f;
    if constexpr (Tilted)
    {
        const float2 a = p.d_wave[kMeshLattice], b = p.d_wave[kMeshLattice + 1], c = p.d_wave[kMeshLattice + 2];
        w.x   = fmaf(w.x, b.x, v.x * a.y);
        v.x   = v.x * a.x;
        cross = 2.0f * fmaf(v.x, c.x, w.x * c.y);
    }
    const float across = fmaf(v.x, v.x, w.x * w.x), scale = v.y * w.y;
    AaPmeModes       sum;
    for (int x = 0; used && x < f.nx; ++x)
    {
        float2* at = p.d_spectrum + size_t(x) * f.stride + line;
        *at        = aaPmeMode<CalcEV, Tilted>(*at, p.d_wave[x], across, cross, scale, p.piBeta2, x == f.edgeX, sum);
    }
    if constexpr (CalcEV)
    {
        AaPmePair t[8];
        aaPmeModeTotals<Tilted>(sum, v.x, w.x, y == f.edgeY, z == f.half, z == 0 || z == f.half ? 0.5f : 1.0f, p.d_wave + kMeshLattice, t);
        aaPmeAddTotals<8>(t, d_acc);
    }
}
__global__ void __launch_bounds__(128)
        aaPmeGatherKernel(const AaPmeDev p, const int charges, const AaBoxState* __restrict__ d_box, AaAccumulators* __restrict__ d_acc)
{
    const int i = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= charges)
    {
        return;
    }
    const fft::Plan& f = p.f;
    const uint4      e = p.d_entry[i];
    const float      q = __uint_as_float(e.w);
    if (q == 0.0f)
    {
        return;
    }
    float       x[4], y[4], z[4], slopeX[4], slopeY[4], slopeZ[4];
    const float restX = aaMeshRest(e.x, f.nx), restY = aaMeshRest(e.y, f.ny), restZ = aaMeshRest(e.z, 2 * f.half);
    aaMeshWeights(restX, x);
    aaMeshWeights(restY, y);
    aaMeshWeights(restZ, z);
    aaMeshSlopes(restX, slopeX);
    aaMeshSlopes(restY, slopeY);
    aaMeshSlopes(restZ, slopeZ);
    float r[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#    pragma unroll
    for (int k = 0; k < 2; ++k)
    {
        const int   jz = lane & 3, jy = lane >> 2 & 3, jx = (lane >> 4) + 2 * k;
        const float u = p.d_mesh[aaPmePoint(f, e, jx, jy, jz)];
        r[0] += u * x[jx] * y[jy] * z[jz];
        r[1] += u * slopeX[jx] * y[jy] * z[jz];
        r[2] += u * x[jx] * slopeY[jy] * z[jz];
        r[3] += u * x[jx] * y[jy] * slopeZ[jz];
    }
#    pragma unroll
    for (int c = 0; c < 4; ++c)
    {
#    pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            r[c] += __shfl_xor_sync(0xffffffffU, r[c], off);
        }
    }
    if (lane == 0)
    {
        const float3 inv   = d_box->invBox;
        float4       force = aaPmePart({ r[0], r[1], r[2], r[3] }, q, make_float3(float(f.nx) * inv.x, float(f.ny) * inv.y, float(2 * f.half) * inv.z));
        if (p.tilt.any)
        {
            AaMeshShear(true, p.tilt, d_box->box, inv)(force);
        }
        if (!(isfinite(force.x) && isfinite(force.y) && isfinite(force.z)))
        {
            atomicOr(&d_acc->overflowFlags, kFlagNonFinite);
        }
        p.d_part[i] = force;
    }
}

// --------------------------------------------------------------------------------------------------------------- the host side
class AaMesh
{
public:
    AaMesh() = default;
    AaMesh(const AaMesh&) = delete;
    AaMesh& operator=(const AaMesh&) = delete;
    ~AaMesh() { release(); }

    // Everything PME will ever need, for the mesh, the water, the charges and the start positions of 'sys'. Throws.
    void allocate(const AaSystem& sys, const AaCard& card, AaMeshMode wish = AaMeshMode::Automatic)
    {
        release();
        const AaPmeGrid grid{ sys.params.pmeNx, sys.params.pmeNy, sys.params.pmeNz };
        name_        = "PME, mesh " + std::to_string(grid.nx) + " x " + std::to_string(grid.ny) + " x " + std::to_string(grid.nz) + ": ";
        size_        = AaPmeSizes{};
        dev_         = AaPmeDev{};
        size_.nWaters = sys.nWaters;
        size_.nSolute = sys.nSolute;
        const int least = std::min({ grid.nx, grid.ny, grid.nz }), most = std::max({ grid.nx, grid.ny, grid.nz });
        require(least >= kPmeGridMin && most <= kMeshAxisMax, "needs 12 to 256 points along each edge");
        require(grid.nz % 2 == 0, "needs an even number of points along z");
        require(aaPmeChoose(size_, grid, size_t(card.sharedBytes), wish), "has no transform of the kind that was asked for");
        size_.capacity = std::max(32, aaPmeCapacity(size_, sys));
        AaPmeDev& d  = dev_;
        d.f          = size_.f;
        d.nWaters    = size_.nWaters;
        d.nSolute    = size_.nSolute;
        d.lists      = size_.lists;
        d.capacity   = size_.capacity;
        d.parts      = size_.parts();
        d.places     = size_.places();
        d.q0         = sys.water.q0;
        d.qH         = sys.water.qH;
        d.a          = sys.water.sites == 4 ? sys.water.a : 0.0f;
        d.fc         = sys.params.fc;
        d.piBeta2    = float(kPi * kPi / (double(sys.params.ewaldBeta) * double(sys.params.ewaldBeta)));
        d.tilt       = aaMeshTilt(sys.tilt);

        zeros(d.d_count, size_t(size_.lists) * kMeshCounterStep);
        zeros(d.d_counted, size_t(size_.lists));
        zeros(d.d_entry, size_.entries());
        zeros(d.d_part, size_t(size_.parts()) * size_.places());
        std::vector<int32_t> where(size_.charges(), int32_t(size_.entries()));
        if (size_.mode == AaMeshMode::CuFft)
        {
            std::iota(where.begin(), where.end(), 0);
        }
        table(d.d_where, where);
        zeros(d.d_spectrum, size_.spectrum());
        zeros(d.d_wave, size_t(kMeshLattice) + 3);
        zeros(d.d_waveBox, 1);
        zeros(d.d_flags, 1);
        zeros(d.d_done, 2);
        std::vector<int32_t> frequency;
        std::vector<double>  modulus;
        aaPmeAxisTables(size_, frequency, modulus);
        table(d.d_frequency, frequency);
        table(d.d_modulus, modulus);
        if (size_.mode != AaMeshMode::CuFft)
        {
            const fft::Plan& f = size_.f;
            table(d.d_turns, fft::planeTables(f));
            table(d.d_turnsX, fft::lineTables(f.x));
            table(d.d_turnsY, fft::lineTables(f.y));
            const size_t block = fft::planeBytes(f), back = fft::planeBytes(fft::planBack(f)), x = fft::lineBytes(f, f.nx, 2), y = fft::lineBytes(f, f.ny, 1);
            allow(aaPmeForwardKernel<false>, block);
            allow(aaPmeForwardKernel<true>, block);
            allow(aaPmeBackwardKernel<false>, back);
            allow(aaPmeBackwardKernel<true>, back);
            allow(aaPmeLinesKernel<false, false>, x);
            allow(aaPmeLinesKernel<true, false>, x);
            allow(aaPmeLinesKernel<false, true>, x);
            allow(aaPmeLinesKernel<true, true>, x);
            allow(aaPmeLinesYKernel<-1>, y);
            allow(aaPmeLinesYKernel<1>, y);
        }
        else
        {
            zeros(d.d_mesh, size_t(grid.nx) * size_t(grid.ny) * size_t(grid.nz));
            // our own work area: cuFFT then allocates nothing when it runs, as a graph capture requires
            size_t work[2] = { 0, 0 };
            haveR2c_       = cufftCreate(&r2c_) == CUFFT_SUCCESS;
            haveC2r_       = cufftCreate(&c2r_) == CUFFT_SUCCESS;
            require(haveR2c_ && haveC2r_ && cufftSetAutoAllocation(r2c_, 0) == CUFFT_SUCCESS && cufftSetAutoAllocation(c2r_, 0) == CUFFT_SUCCESS
                            && cufftMakePlan3d(r2c_, grid.nx, grid.ny, grid.nz, CUFFT_R2C, &work[0]) == CUFFT_SUCCESS
                            && cufftMakePlan3d(c2r_, grid.nx, grid.ny, grid.nz, CUFFT_C2R, &work[1]) == CUFFT_SUCCESS,
                    "cuFFT refused it");
            char* area = nullptr;
            zeros(area, std::max({ work[0], work[1], size_t(4096) }));
            require(cufftSetWorkArea(r2c_, area) == CUFFT_SUCCESS && cufftSetWorkArea(c2r_, area) == CUFFT_SUCCESS, "cuFFT refused its work area");
        }
        require(cudaDeviceSynchronize() == cudaSuccess, "the GPU reported an error");
    }

    // Calls use(guest) with the guest for the launch that runs before enqueue() in the same step. Its type depends on the kind of box, and so do the kernels.
    template<class Use>
    void locate(const AaWaterArrays& W, const AaSoluteArrays& S, const AaBoxState* d_box, Use&& use) const
    {
        const auto with = [&](auto g) { g.p = dev_, g.W = W, g.S = S, g.d_box = d_box, use(g); };
        dev_.tilt.any ? with(AaPmeLocate<true>{}) : with(AaPmeLocate<false>{});
    }
    // Can all of enqueue() for a step without energies run in a launch with blocks of `threads` threads and `shared` bytes of shared memory?
    bool fitsInto(int threads, size_t shared) const
    {
        const fft::Plan f = twice(size_.f);
        return size_.mode == AaMeshMode::Planes && f.threads == threads && threads == 2 * fft::lineThreads
               && std::max(fft::planeBytes(f), fft::lineBytes(f, f.nx, 2)) <= shared;
    }
    // What has to run in there, with `others` more blocks, of which the card runs `slots` at a time. This launch comes after the one with locate(), and
    // enqueue() is left out. inside = false: nothing of the mesh. Calls use(guest), see locate().
    template<class Use>
    void phases(bool inside, const AaBoxState* d_box, AaAccumulatorsV3* d_acc, int others, int slots, Use&& use) const
    {
        dev_.tilt.any ? use(phases<true>(inside, d_box, d_acc, others, slots)) : use(phases<false>(inside, d_box, d_acc, others, slots));
    }
    template<bool Tilted>
    AaPmePhases<Tilted> phases(bool inside, const AaBoxState* d_box, AaAccumulatorsV3* d_acc, int others, int slots) const
    {
        AaPmePhases<Tilted> g;
        if (inside)
        {
            g.p      = dev_;
            g.p.f    = twice(size_.f);
            g.d_box  = d_box;
            g.d_acc  = &d_acc->base;
            g.planes = size_.lists;
            g.lines  = g.p.f.stride / g.p.f.lines;
            // forward and a first round of the others fill the card; when lines starts, nobody has to wait any more
            g.firstLines = g.planes + std::min(others, slots);
            g.firstBack  = g.planes + std::min(others, slots + slots / 2) + g.lines;
        }
        return g;
    }
    // Charges in the lists -> what forces() reads. Energy steps: also energy[kEnerPmeRecip], virialPme and the arrays fPme.
    void enqueue(const AaStepV3& k, const AaWaterArrays& W, const AaSoluteArrays& S, const AaBoxState* d_box, AaAccumulatorsV3* d_acc,
                 cudaStream_t stream) const
    {
        const fft::Plan& f    = size_.f;
        AaAccumulators*  base = &d_acc->base;
        if (size_.mode == AaMeshMode::CuFft)
        {
            const int charges = int(size_.charges()), warps = std::max(charges, (f.nx + f.ny + f.half + 35) / 32), columns = (f.stride + 255) / 256;
            aaPmeClearKernel<<<1024, 256, 0, stream>>>(dev_, base);
            aaPmeSpreadKernel<<<(warps + 3) / 4, 128, 0, stream>>>(dev_, charges);
            require(cufftSetStream(r2c_, stream) == CUFFT_SUCCESS && cufftSetStream(c2r_, stream) == CUFFT_SUCCESS
                            && cufftExecR2C(r2c_, dev_.d_mesh, dev_.d_spectrum) == CUFFT_SUCCESS, "cuFFT refused a transform");
            const auto solve = !dev_.tilt.any ? (k.energies ? aaPmeSolveKernel<true, false> : aaPmeSolveKernel<false, false>)
                                              : (k.energies ? aaPmeSolveKernel<true, true> : aaPmeSolveKernel<false, true>);
            solve<<<columns, 256, 0, stream>>>(dev_, base);
            require(cufftExecC2R(c2r_, dev_.d_spectrum, dev_.d_mesh) == CUFFT_SUCCESS, "cuFFT refused a transform");
            aaPmeGatherKernel<<<(charges + 3) / 4, 128, 0, stream>>>(dev_, charges, d_box, base);
        }
        else
        {
            const bool   beams = size_.mode == AaMeshMode::Beams;
            const fft::Plan b = fft::planBack(f);
            const size_t block = fft::planeBytes(f), back = fft::planeBytes(b), x = fft::lineBytes(f, f.nx, 2), y = fft::lineBytes(f, f.ny, 1);
            const int    blocksX = f.stride / f.lines, blocksY = f.nx * ((f.half + f.lines) / f.lines);
            if (beams)
            {
                aaPmeForwardKernel<true><<<size_.lists, f.threads, block, stream>>>(dev_, base);
                aaPmeLinesYKernel<-1><<<blocksY, fft::lineThreads, y, stream>>>(dev_);
            }
            else
            {
                aaPmeForwardKernel<false><<<size_.lists, f.threads, block, stream>>>(dev_, base);
            }
            const auto lines = !dev_.tilt.any ? (k.energies ? aaPmeLinesKernel<true, false> : aaPmeLinesKernel<false, false>)
                                              : (k.energies ? aaPmeLinesKernel<true, true> : aaPmeLinesKernel<false, true>);
            lines<<<blocksX, fft::lineThreads, x, stream>>>(dev_, base);
            if (beams)
            {
                aaPmeLinesYKernel<1><<<blocksY, fft::lineThreads, y, stream>>>(dev_);
                aaPmeBackwardKernel<true><<<size_.lists, f.threads, back, stream>>>(dev_, b, d_box, base);
            }
            else
            {
                aaPmeBackwardKernel<false><<<size_.lists, f.threads, back, stream>>>(dev_, b, d_box, base);
            }
        }
        if (k.energies)
        {
            store(W, S, stream);
        }
    }
    // The mesh forces of the last step into the arrays fPme
    void store(const AaWaterArrays& W, const AaSoluteArrays& S, cudaStream_t stream) const
    {
        aaPmeStoreKernel<<<(W.nWaters + S.nSolute + 127) / 128, 128, 0, stream>>>(forces(), W, S);
    }
    // For the update, until the next enqueue()
    AaMeshForce forces() const
    {
        AaMeshForce m;
        m.d_part      = dev_.d_part;
        m.d_where     = dev_.d_where;
        m.places      = dev_.places;
        m.parts       = dev_.parts;
        m.firstSolute = 3 * dev_.nWaters;
        m.a           = dev_.a;
        return m;
    }
    size_t            deviceBytes() const { return bytes_; } // with the work area of cuFFT
    const AaPmeSizes& sizes() const { return size_; }
    const AaPmeDev&   device() const { return dev_; }

private:
    static fft::Plan twice(fft::Plan f) // the lines of two blocks in one
    {
        f.lines *= 2, ++f.shift;
        return f;
    }
    void require(bool good, const char* what) const
    {
        if (!good)
        {
            throw std::runtime_error(name_ + what);
        }
    }
    template<class T>
    void zeros(T*& to, size_t count)
    {
        const size_t size = std::max<size_t>(count, 1) * sizeof(T);
        void*        m    = nullptr;
        require(cudaMalloc(&m, size) == cudaSuccess, "not enough memory on the GPU");
        memory_.push_back(m);
        bytes_ += size;
        to = static_cast<T*>(m);
        require(cudaMemset(m, 0, size) == cudaSuccess, "the GPU reported an error");
    }
    template<class P, class T>
    void table(P*& to, const std::vector<T>& from)
    {
        T* m = nullptr;
        zeros(m, from.size());
        require(cudaMemcpy(m, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess, "the GPU reported an error");
        to = m;
    }
    // Shared memory for a kernel. The limit belongs to the kernel, not to this mesh: never lower it while another mesh may be in use.
    template<class Kernel>
    void allow(Kernel* kernel, size_t bytes)
    {
        cudaFuncAttributes now{};
        require(cudaFuncGetAttributes(&now, kernel) == cudaSuccess, "the GPU reported an error");
        if (size_t(now.maxDynamicSharedSizeBytes) < bytes)
        {
            require(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) == cudaSuccess,
                    "the GPU refused the shared memory");
        }
    }
    void release()
    {
        if (haveR2c_)
        {
            cufftDestroy(r2c_);
        }
        if (haveC2r_)
        {
            cufftDestroy(c2r_);
        }
        for (void* m : memory_)
        {
            cudaFree(m);
        }
        memory_.clear();
        haveR2c_ = haveC2r_ = false;
        bytes_              = 0;
    }

    AaPmeSizes         size_{};
    AaPmeDev           dev_{};
    std::vector<void*> memory_;
    std::string        name_;
    size_t             bytes_ = 0;
    cufftHandle        r2c_ = 0, c2r_ = 0;
    bool               haveR2c_ = false, haveC2r_ = false;
};
#endif // __CUDACC__

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_PME_SCALABLE_CUH
