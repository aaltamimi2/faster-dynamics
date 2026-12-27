// CG-V79: the smooth part of the Ewald sum (SOLIS), for any number of charges, any net charge, rectangular and tilted boxes. A mesh with splines of order 6,
// or a plain sum over waves for few charges (solis_v79_waves.cuh); solis_v79_mesh_plan.hpp decides. After aa_v3_pme_scalable.cuh, without cuFFT.
//
//   locate     puts every charge into the list of its mesh plane, or into those of all beams that it reaches into
//   forward    charges -> mesh -> spectrum, everything in shared memory: no atomics in global memory, no mesh in memory
//   lines      influence function; energy and virial on pressure steps
//   backward   spectrum -> potential -> partial sums for every charge: six with planes, one per beam that it reaches into with beams
//   join       adds these up, in a fixed order, to the forces of the beads, and empties the lists
//
// On steps without virial and energies, forward, lines and backward run inside the launch of the forces between the charges, see MeshPhases.
//
// Planes are used while one fits into the shared memory of a block (up to 144 x 144 points with 100 KB), beams for all others; see solis_v79_mesh_fft.hpp.
// The mesh follows the box vectors: a place on it is a fraction, State::p. So only two things know about the angles of a tilted box: the wave vectors
// H^-T (n_a, n_b, n_c) in the influence function, and H^-T that turns the derivatives along the box vectors into a force. Both are exact.
// An even number of points has one highest frequency: -n/2 along a and b, +n/2 along c, as in stock's solver. Its weight is below 1e-13 with our settings.
//
// Charges are added up as integers, energies and virials in whole steps, so everything is the same bit for bit in every run, whatever the order of the charges
// in the lists and of the blocks.
#ifndef GMX5X_SOLIS_V79_MESH_CUH
#define GMX5X_SOLIS_V79_MESH_CUH

#include "solis_v79_mesh_fft.hpp"
#include "solis_v79_waves.cuh"

namespace gmx5x
{
namespace v79
{
namespace ewald
{

constexpr int kCounterStep = 32;  // int32 between two counters: one cache line for each
constexpr int kListBlock   = 128; // threads per block of locate and join
constexpr int kLattice     = 3 * kMostMesh; // place in MeshDevice::d_wave of the constants of the box

// First of the six mesh points along an edge with n points, and the rest of the way to the next point (0 to 1). Integers: the same everywhere.
V79_HD int   firstPoint(uint32_t place, int n) { return int((uint64_t(place) * uint32_t(n)) >> 32); }
V79_HD float restOfWay(uint32_t place, int n) { return float(place * uint32_t(n)) * 0x1p-32f; }
// Cardinal B-spline of order 6: the weights of the points first ... first + 5, and their derivatives per distance of two points. Last: the order to stop at
template<bool Slopes, int Last = kOrder>
V79_HD void spline(float t, float (&w)[kOrder], float (&d)[kOrder])
{
    w[0] = 1.0f - t, w[1] = t;
#ifdef __CUDA_ARCH__
#    pragma unroll
#endif
    for (int k = 3; k <= Last; ++k)
    {
        if (Slopes && k == kOrder)
        {
            d[0] = -w[0];
#ifdef __CUDA_ARCH__
#    pragma unroll
#endif
            for (int j = 1; j < kOrder - 1; ++j) d[j] = w[j - 1] - w[j];
            d[kOrder - 1] = w[kOrder - 2];
        }
        const float scale = 1.0f / float(k - 1);
        w[k - 1] = t * w[k - 2] * scale;
#ifdef __CUDA_ARCH__
#    pragma unroll
#endif
        for (int j = k - 2; j >= 1; --j) w[j] = ((t + float(k - j - 1)) * w[j - 1] + (float(j + 1) - t) * w[j]) * scale;
        w[0] *= (1.0f - t) * scale;
    }
}
// The last step for a single point, from the weights of order kOrder - 1
V79_HD void splineAt(float t, const float (&w)[kOrder], int j, float& weight, float& slope)
{
    const float left = j > 0 ? w[j - 1] : 0.0f, right = j < kOrder - 1 ? w[j] : 0.0f;
    slope  = left - right;
    weight = ((t + float(kOrder - 1 - j)) * left + (float(j + 1) - t) * right) * (1.0f / float(kOrder - 1));
}

struct MeshSizes
{
    fft::Plan f{};
    int       lists = 0, capacity = 0, parts = 0;
    size_t    entries() const { return size_t(lists) * size_t(capacity); }
    size_t    spectrum() const { return size_t(f.nx) * size_t(f.stride); }
};
// How a mesh is transformed on this card, and how much room the lists get: 16 times as many charges as a plane or beam has on average, because aggregates and
// layers fill only a few of them, or kPlaneList and kBeamList if that is more, both times `room`. No list needs more places than there are charges.
constexpr double kPlaneList = 4096.0, kBeamList = 2048.0;
inline MeshSizes meshSizes(const std::array<int, 3>& n, int charges, int sharedBytes, double room, int way = 0) // way: 1 planes, 2 beams, 0 the first that fits
{
    MeshSizes    s;
    const size_t limit = sharedBytes > 2048 ? size_t(sharedBytes) - 1024 : 0; // the sums of a pressure step and the driver take some of it
    const bool   planes = way != 2 && fft::plan(s.f, n[0], n[1], n[2], limit, false);
    if (!planes && (way == 1 || !fft::plan(s.f, n[0], n[1], n[2], limit, true)))
        throw NoRoom("a mesh of " + std::to_string(n[0]) + " x " + std::to_string(n[1]) + " x " + std::to_string(n[2]) + " points with "
                     + std::to_string(sharedBytes) + " bytes of shared memory");
    const fft::Plan& f = s.f;
    s.lists = planes ? f.nx : (f.nx / f.beamX) * (f.ny / f.beamY);
    s.parts = planes ? kOrder : f.reachX * f.reachY;
    const double each = planes ? 1.0 : (1.0 + (kOrder - 1.0) / f.beamX) * (1.0 + (kOrder - 1.0) / f.beamY);
    const double wanted = room * std::max(planes ? kPlaneList : kBeamList, 16.0 * each * charges / s.lists);
    s.capacity = (int(std::min(wanted, double(std::max(charges, 1)))) + 31) / 32 * 32;
    return s;
}
// Per position in the spectrum along an axis: the signed frequency, and what makes up for the splines: (a / sin a)^12 with a = pi k / n
inline void meshTables(const fft::Plan& f, std::vector<int>& frequency, std::vector<double>& modulus)
{
    frequency.assign(3 * size_t(kMostMesh + 1), 0);
    modulus.assign(3 * size_t(kMostMesh + 1), 0.0);
    const int n[3] = { f.nx, f.ny, 2 * f.half };
    for (int a = 0; a < 3; ++a)
    {
        for (int i = 0; i < (a < 2 ? n[a] : f.half + 1); ++i)
        {
            const int    k  = a == 0 ? fft::frequencyAt(f.x, i) : a == 1 ? fft::frequencyAt(f.y, i) : i == f.half ? i : fft::frequencyAt(f.z, i);
            const size_t at = size_t(a) * kMostMesh + size_t(i);
            frequency[at]   = a < 2 ? (2 * k < n[a] ? k : k - n[a]) : k;
            const double angle = kPi * frequency[at] / n[a];
            modulus[at] = k ? std::pow(angle / std::sin(angle), 2 * kOrder) : 1.0;
        }
    }
}

#ifdef __CUDACC__
#    ifdef CUDA_ON_CPU
inline float2 s_mesh[1 << 15], s_line[1 << 15]; // the shared memory of a block, see tests/cuda_on_cpu
#    endif

struct MeshDevice // every address is fixed for the life of the object
{
    fft::Plan     f{};
    Charges       c{};
    int           lists = 0, capacity = 0, parts = 0; // see MeshSizes
    int*          d_count     = nullptr; // [lists * kCounterStep] charges in each list, more than `capacity` if it was full
    uint4*        d_entry     = nullptr; // [lists][capacity] fractions of the box vectors as in State::p, and the charge
    int*          d_owner     = nullptr; // [lists][capacity] number of the charge; with beams times `parts` plus the number of the part
    float4*       d_part      = nullptr; // [charges][parts] planes: value and slopes along y and z of a plane; beams: slopes along x, y and z
    float2*       d_spectrum  = nullptr;
    float2*       d_wave      = nullptr; // [3][kMostMesh] by position in the spectrum: wave number and influence function of the axis; then at kLattice the box
    double*       d_waveBox   = nullptr; // [4] the box d_wave belongs to; [3]: 1 if d_wave has to be renewed in this step
    const int*    d_frequency = nullptr; // [3][kMostMesh]
    const double* d_modulus   = nullptr; // [3][kMostMesh]
    const float2 *d_turns = nullptr, *d_turnsX = nullptr, *d_turnsY = nullptr;
    int*          d_done = nullptr; // [3 * kCounterStep] MeshPhases: blocks of each phase that have finished in this step
    bool          adds = false;     // MeshPhases only: 'backward' adds the forces to those of the beads and empties the lists, and there is no 'join'. d_owner has slots then
    double        strength = 0.0; // f / pi, times the square of the unit of charge
    double        piBeta2  = 0.0; // pi^2 / beta^2
    float         largest[3] = {}, rc = 0.0f;
    Background    background{};
    bool          tilted = false;
};

// ------------------------------------------------------------------------------------------------------------------- locate
// The list of part k of a charge, or -1 if it doesn't reach there
template<bool Beams>
__device__ __forceinline__ int listOf(const MeshDevice& m, const uint4& e, int k)
{
    const fft::Plan& f = m.f;
    const int        x = firstPoint(e.x, f.nx);
    if (!Beams) return k ? -1 : x;
    const int y = firstPoint(e.y, f.ny), alongX = fft::quotient(f.nx, f.perBeamX), alongY = fft::quotient(f.ny, f.perBeamY);
    const int a = fft::quotient(x, f.perBeamX), b = fft::quotient(y, f.perBeamY), i = f.reachY == 2 ? k >> 1 : k / f.reachY, j = k - i * f.reachY;
    // the last point of the charge is kOrder - 1 behind the first one
    if (k >= m.parts || a * f.beamX + i * f.beamX > x + kOrder - 1 || b * f.beamY + j * f.beamY > y + kOrder - 1) return -1;
    const int p = a + i >= alongX ? a + i - alongX : a + i, q = b + j >= alongY ? b + j - alongY : b + j;
    return p * alongY + q;
}
// One atomic operation per warp and list. A counter answers after about half a microsecond, so all of them are asked before the warp waits for the first one.
template<bool Beams>
__device__ __forceinline__ void locatePart(const MeshDevice& m, const State& st, const int block) // kListBlock threads
{
    const int c = block * kListBlock + threadIdx.x, lane = threadIdx.x & 31;
    if (c == 0)
    {
        bool same = true;
        for (int d = 0; d < 3; ++d) same = same && m.d_waveBox[d] == st.box[d];
        for (int d = 0; d < 3; ++d) m.d_waveBox[d] = st.box[d];
        m.d_waveBox[3] = same ? 0.0 : 1.0;
        for (int k = 0; k < 3; ++k) m.d_done[k * kCounterStep] = 0;
        checkBox(st, m.rc, m.largest);
    }
    const bool    here = c < m.c.n;
    uint4         e    = make_uint4(0u, 0u, 0u, 0u);
    constexpr int most = Beams ? fft::maxParts : 1;
    int           list[most], leader[most], at[most];
    uint32_t      same[most];
    if (here) e = st.p[m.c.d_slot[c]], e.w = __float_as_uint(m.c.d_q[c]);
#    pragma unroll
    for (int k = 0; k < most; ++k)
    {
        list[k]   = here ? listOf<Beams>(m, e, k) : -1;
        same[k]   = __match_any_sync(0xffffffffu, list[k]);
        leader[k] = __ffs(same[k]) - 1;
        at[k]     = 0;
        if (list[k] >= 0 && lane == leader[k]) at[k] = atomicAdd(m.d_count + size_t(list[k]) * kCounterStep, __popc(same[k]));
    }
#    pragma unroll
    for (int k = 0; k < most; ++k)
    {
        at[k] = __shfl_sync(0xffffffffu, at[k], leader[k]) + __popc(same[k] & ((1u << lane) - 1u));
        if (Beams && here && k < m.parts && list[k] < 0) m.d_part[size_t(c) * m.parts + k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (list[k] < 0) continue;
        if (at[k] >= m.capacity)
        {
            atomicOr(&st.acc->flags, uint32_t(kRoomCharges));
            continue;
        }
        const size_t to = size_t(list[k]) * m.capacity + at[k];
        m.d_entry[to]   = e;
        m.d_owner[to]   = Beams ? c * m.parts + k : m.adds ? m.c.d_slot[c] : c;
    }
}
template<bool Beams>
__global__ void __launch_bounds__(kListBlock) locateKernel(const MeshDevice m, const State st)
{
    locatePart<Beams>(m, st, blockIdx.x);
}

// ------------------------------------------------------------------------------------------------------------------ forward
// Planes: a block goes through the lists of its plane and of the five before. How many charges they have, and where the k-th of them stands.
__device__ __forceinline__ int planeCounts(const MeshDevice& m, int block, int (&count)[kOrder])
{
    int all = 0;
#    pragma unroll
    for (int j = 0; j < kOrder; ++j)
    {
        const int list = block >= j ? block - j : block - j + m.f.nx;
        count[j]       = min(m.d_count[size_t(list) * kCounterStep], m.capacity);
        all += count[j];
    }
    return all;
}
struct Entry
{
    int    back; // which of the planes of the charge this is; kOrder: there is no k-th charge
    size_t at;
};
__device__ __forceinline__ Entry planeEntry(const MeshDevice& m, const int (&count)[kOrder], int block, int k)
{
    const fft::Turn t    = fft::turnOf(k, count);
    const int       list = block >= t.back ? block - t.back : block - t.back + m.f.nx;
    return { t.back, size_t(list) * m.capacity + t.at };
}
// First plane and row of a beam, and of a charge relative to them: -5 to beamX - 1 and beamY - 1
struct Corner
{
    int x, y;
};
__device__ __forceinline__ Corner beamCorner(const fft::Plan& f, int block)
{
    const int across = fft::quotient(f.ny, f.perBeamY), a = block / across;
    return { a * f.beamX, (block - a * across) * f.beamY };
}
__device__ __forceinline__ int relative(int first, int from, int width, int n)
{
    const int d = first - from;
    return d <= -kOrder ? d + n : d >= width ? d - n : d;
}
// The influence function without 1 / m^2. In a rectangular box it is a product of three functions of one axis each. In a tilted one only the part of the
// splines is; the wave numbers are then whole numbers, and the box stands behind the tables: m = (u / ax, y0 + y1 u, z0 + z1 u) along a line with u = n_a.
// FP64, but only for a new box: one entry per thread.
__device__ inline void waveTable(const MeshDevice& m, const State& st, int entry)
{
    if (m.d_waveBox[3] == 0.0) return;
    const int first[4] = { m.f.nx, m.f.ny, m.f.half + 1, 3 };
    int       a = 0;
    while (a < 4 && entry >= first[a]) entry -= first[a++];
    if (a == 4) return;
    const double* box = m.d_waveBox;
    if (a == 3)
    {
        const double other[3] = { -double(st.tilt.xy) / box[1], (double(st.tilt.yz) * double(st.tilt.xy) - double(st.tilt.xz)) / box[2], -double(st.tilt.yz) / box[2] };
        m.d_wave[kLattice + entry] = make_float2(float(1.0 / box[entry]), float(other[entry]));
        return;
    }
    const int    at = a * kMostMesh + entry;
    const double n = double(m.d_frequency[at]), k = n / box[a], c = a == 0 ? m.strength / (box[0] * box[1] * box[2]) : 1.0;
    m.d_wave[at] = m.tilted ? make_float2(float(n), float(c * m.d_modulus[at])) : make_float2(float(k), float(c * m.d_modulus[at] * exp(-m.piBeta2 * k * k)));
}
// Plane or beam number `block`, with f.threads threads and fft::planeBytes(f) of shared memory
template<bool Beams>
__device__ __forceinline__ void forwardPart(const MeshDevice& m, const State& st, const int block)
{
    extern __shared__ float2    s_mesh[];
    const fft::Plan&            f = m.f;
    const fft::Work<Beams>      work{ f, int(threadIdx.x), s_mesh };
    [[maybe_unused]] Corner     beam{ 0, 0 };
    [[maybe_unused]] int        count[kOrder];
    int                         all;
    if constexpr (Beams) beam = beamCorner(f, block), all = min(m.d_count[size_t(block) * kCounterStep], m.capacity);
    else all = planeCounts(m, block, count);
    work.clear(m.d_turns);
    __syncthreads();
    for (int k = threadIdx.x; k < all; k += f.threads)
    {
        Entry at = { 0, size_t(block) * m.capacity + k };
        if constexpr (!Beams) at = planeEntry(m, count, block, k);
        const uint4 e = m.d_entry[at.at];
        float       x[kOrder] = {}, y[kOrder] = {}, z[kOrder] = {}, none[kOrder];
        spline<false>(restOfWay(e.x, f.nx), x, none);
        spline<false>(restOfWay(e.y, f.ny), y, none);
        spline<false>(restOfWay(e.z, 2 * f.half), z, none);
        const float charge = __uint_as_float(e.w) * (1.0f / fft::chargeUnit);
        const int   firstY = firstPoint(e.y, f.ny), firstZ = firstPoint(e.z, 2 * f.half);
        const auto  add = [&](int point, float share) { atomicAdd(reinterpret_cast<int*>(s_mesh) + point, __float2int_rn(share)); };
        if constexpr (Beams)
        {
            fft::sumOnBeam(f, charge, relative(firstPoint(e.x, f.nx), beam.x, f.beamX, f.nx), relative(firstY, beam.y, f.beamY, f.ny), firstZ, x, y, z, add);
        }
        else
        {
            float along = x[0];
#    pragma unroll
            for (int j = 1; j < kOrder; ++j) along = at.back == j ? x[j] : along;
            fft::sumOnPlane(f, charge * along, firstY, firstZ, y, z, add);
        }
    }
    __syncthreads();
    unsigned high = 0;
    work.sums(high);
    if (high >> 31) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
    for (int step = 1; step + 1 < work.steps(); ++step)
    {
        __syncthreads();
        work.forward(step);
    }
    __syncthreads();
    if constexpr (Beams) beam = beamCorner(f, fft::again(block));
    work.leave(m.d_spectrum + size_t(Beams ? beam.x : block) * f.stride + size_t(Beams ? beam.y : 0) * f.columns);
    waveTable(m, st, block + int(threadIdx.x) * m.lists);
}
template<bool Beams>
__global__ void __launch_bounds__(fft::planeThreads, 2) forwardKernel(const MeshDevice m, const State st)
{
    forwardPart<Beams>(m, st, blockIdx.x);
}

// -------------------------------------------------------------------------------------------------------------------- lines
// A number as the sum of two floats, about 48 bits: FP64 would take most of the time of a pressure step, cards for games are slow at it.
struct Pair
{
    float hi = 0.0f, lo = 0.0f;
};
__device__ __forceinline__ Pair operator+(const Pair& a, const Pair& b)
{
    const float s = a.hi + b.hi, t = s - a.hi, rest = ((a.hi - (s - t)) + (b.hi - t)) + (a.lo + b.lo), sum = s + rest;
    return { sum, rest - (sum - s) };
}
__device__ __forceinline__ Pair operator*(const Pair& a, float c)
{
    const float product = __fmul_rn(a.hi, c); // not to be fused with the sum below
    return { product, fmaf(a.hi, c, -product) + a.lo * c };
}
// A sum of floats that keeps its rounding errors
struct Sum : Pair
{
    __device__ __forceinline__ void add(float v)
    {
        const float s = hi + v, b = s - hi;
        lo += (hi - (s - b)) + (v - b);
        hi = s;
    }
};
// All modes of a line along x have m = (ix u, y0 + y1 u, z0 + z1 u), so four sums give the energy and the whole tensor.
struct Modes
{
    Sum energy, g, gu, guu; // of e, of g = e (1/m^2 + pi^2/beta^2), and of g u and g u^2
};
struct WaveLine // in a rectangular box u is the wave number itself, so a step without the virial needs only scale and y0^2 + z0^2
{
    float y0, z0, scale, across, ix, y1, z1;
};
template<bool Virial, bool Tilted>
__device__ __forceinline__ float2 solveMode(const float2 v, const float2 u, const WaveLine& w, float piBeta2, Modes& sum)
{
    float m2, weight = w.scale * u.y;
    if constexpr (Tilted)
    {
        const float x = w.ix * u.x, y = fmaf(w.y1, u.x, w.y0), z = fmaf(w.z1, u.x, w.z0);
        m2 = fmaf(x, x, fmaf(y, y, z * z));
        weight *= expf(-piBeta2 * m2);
    }
    else m2 = fmaf(u.x, u.x, w.across);
    const float inv = m2 > 0.0f ? __frcp_rn(m2) : 0.0f; // 0 only at the origin
    weight *= inv;
    if constexpr (Virial)
    {
        const float e = fmaf(v.x, v.x, v.y * v.y) * weight, g = fmaf(e, inv, e * piBeta2), gu = g * u.x;
        sum.energy.add(e);
        sum.g.add(g);
        sum.gu.add(gu);
        sum.guu.add(gu * u.x);
    }
    return make_float2(v.x * weight, v.y * weight);
}
// Energy and virial of the modes of a thread, Xi = e ((1/m^2 + pi^2/beta^2) m m - 1/2). share: 1/2 for modes that are their own partner at -z
template<bool Tilted>
__device__ __forceinline__ void modeTotals(const Modes& m, const WaveLine& w, float share, Pair (&t)[8])
{
    const Pair e = m.energy * share, half = e * -0.5f, g = m.g * share, gu = m.gu * share, guu = m.guu * share;
    t[0] = e;
    t[7] = Pair{};
    if constexpr (Tilted)
    {
        const Pair xu = guu * w.ix, yu = gu * w.y0 + guu * w.y1, zu = gu * w.z0 + guu * w.z1; // sums of g u m
        const Pair yy = g * w.y0 + gu * w.y1, zz = g * w.z0 + gu * w.z1;                      // sums of g m
        t[1] = xu * w.ix + half;
        t[2] = yy * w.y0 + yu * w.y1 + half;
        t[3] = zz * w.z0 + zu * w.z1 + half;
        t[4] = yu * w.ix;
        t[5] = zu * w.ix;
        t[6] = zz * w.y0 + zu * w.y1;
    }
    else
    {
        t[1] = guu + half;
        t[2] = g * w.y0 * w.y0 + half;
        t[3] = g * w.z0 * w.z0 + half;
        t[4] = gu * w.y0;
        t[5] = gu * w.z0;
        t[6] = g * w.y0 * w.z0;
    }
}
// Adds the totals of all threads of the block. Two threads at a time share the numbers: after three rounds every thread of a warp has one of the eight.
template<int Warps>
__device__ __forceinline__ void addTotals(Pair (&t)[8], const MeshDevice& m, const State& st, bool energies)
{
    __shared__ double s_sum[Warps][8];
    const auto        other = [](const Pair& v, int off) { return Pair{ __shfl_xor_sync(0xffffffffu, v.hi, off), __shfl_xor_sync(0xffffffffu, v.lo, off) }; };
    const int         lane = threadIdx.x & 31;
#    pragma unroll
    for (int many = 4; many > 0; many >>= 1)
    {
        const bool upper = lane & (4 * many);
#    pragma unroll
        for (int c = 0; c < many; ++c)
        {
            const Pair mine = upper ? t[c + many] : t[c], yours = upper ? t[c] : t[c + many];
            t[c] = mine + other(yours, 4 * many);
        }
    }
    t[0] = t[0] + other(t[0], 2);
    t[0] = t[0] + other(t[0], 1);
    if ((lane & 3) == 0) s_sum[threadIdx.x >> 5][lane >> 2] = double(t[0].hi) + double(t[0].lo);
    __syncthreads();
    if (threadIdx.x < 7)
    {
        const int i = threadIdx.x;
        double    all = 0.0;
#    pragma unroll
        for (int w = 0; w < Warps; ++w) all += s_sum[w][i];
        if (blockIdx.x == 0 && i < 4)
        {
            const double volume = st.box[0] * st.box[1] * st.box[2];
            all += i ? m.background.virial(volume) : m.background.energy(volume);
        }
        if (i) addExactly(&st.acc->sums.virialMesh[i - 1], all);
        else if (energies) addExactly(&st.acc->energy[kEnCoulRecip], all);
    }
}
// Group number `block` of f.lines lines along x, with Threads threads and fft::lineBytes(f, f.nx, 2) of shared memory
template<bool Virial, bool Tilted, int Threads>
__device__ __forceinline__ void linesPart(const MeshDevice& m, const State& st, const Step& now, const unsigned block)
{
    extern __shared__ float2 s_line[];
    const fft::Plan&         f = m.f;
    int                      z = 0;
    bool                     used = false; // the other lines only fill a cache line
    WaveLine                 w{};
    const float              piBeta2 = float(m.piBeta2);
    const auto               modes = [&] {
        const int line = block * f.lines + (threadIdx.x & (f.lines - 1)), y = fft::quotient(line, f.perColumns);
        z    = line - y * f.columns;
        used = y < f.ny && z <= f.half;
        const float2 a = used ? m.d_wave[kMostMesh + y] : make_float2(0.0f, 0.0f), b = used ? m.d_wave[2 * kMostMesh + z] : a;
        w.scale = a.y * b.y;
        if constexpr (Tilted)
        {
            const float2 p = m.d_wave[kLattice], q = m.d_wave[kLattice + 1], r = m.d_wave[kLattice + 2];
            w.ix = p.x, w.y0 = a.x * q.x, w.z0 = fmaf(b.x, r.x, a.x * r.y), w.y1 = p.y, w.z1 = q.y;
        }
        else w.y0 = a.x, w.z0 = b.x, w.across = fmaf(a.x, a.x, b.x * b.x);
    };
    constexpr bool late = Virial || (Tilted && Threads > fft::lineThreads);
    if constexpr (!late) modes(); // on their way during the first passes, which have no register to spare in a step with the virial, or for six numbers in a larger block
    Modes      sum;
    const auto solve = [&](int, int, float2 u, float2& value) { value = used ? solveMode<Virial, Tilted>(value, u, w, piBeta2, sum) : make_float2(0.0f, 0.0f); };
    const fft::Line<Threads> lines{ f, f.x, f.stride, f.lines, int(threadIdx.x), s_line };
    const int                inner = f.x.passes - (Virial ? 1 : 2);
    float2* const            at = m.d_spectrum + size_t(block) * f.lines;
    lines.begin(at, m.d_turnsX, m.d_wave);
    for (int i = 1; i <= inner; ++i)
    {
        __syncthreads();
        lines.forward(i);
    }
    __syncthreads();
    if constexpr (late) modes();
    lines.template middle<Virial>(solve);
    if constexpr (Virial) // before the way back, which needs the registers
    {
        Pair t[8];
        modeTotals<Tilted>(sum, w, z == 0 || z == f.half ? 0.5f : 1.0f, t);
        addTotals<Threads / 32>(t, m, st, now.energies);
    }
    for (int i = inner; i > 0; --i)
    {
        __syncthreads();
        lines.backward(i);
    }
    __syncthreads();
    lines.end(at);
}
template<bool Virial, bool Tilted>
__global__ void __launch_bounds__(fft::lineThreads, 4) linesKernel(const MeshDevice m, const State st, const Step now)
{
    linesPart<Virial, Tilted, fft::lineThreads>(m, st, now, blockIdx.x);
}
// Beams only: the lines along y, a block for f.lines neighbouring columns of a plane
template<int Sign>
__global__ void __launch_bounds__(fft::lineThreads, 4) linesYKernel(const MeshDevice m)
{
    extern __shared__ float2 s_line[];
    const fft::Plan&         f      = m.f;
    const int                groups = (f.half + f.lines) / f.lines, x = blockIdx.x / groups, group = blockIdx.x - x * groups;
    const fft::Line<>        lines{ f, f.y, f.columns, min(f.lines, f.half + 1 - group * f.lines), int(threadIdx.x), s_line };
    float2*                  at   = m.d_spectrum + size_t(x) * f.stride + group * f.lines;
    const int                last = f.y.passes - 1;
    if constexpr (Sign < 0)
    {
        lines.begin(at, m.d_turnsY, nullptr);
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
        lines.enter(at, m.d_turnsY);
        for (int i = last - 1; i > 0; --i)
        {
            __syncthreads();
            lines.backward(i);
        }
        __syncthreads();
        lines.end(at);
    }
}

// ----------------------------------------------------------------------------------------------------------------- backward
// Plane or beam number `block`, as in forwardPart
template<bool Beams, class Take>
__device__ __forceinline__ void backwardPart(const MeshDevice& m, const int block, const Take& take) // take(owner, number of the plane for the charge, entry, values there)
{
    extern __shared__ float2 s_mesh[];
    const fft::Plan&         f = m.f;
    const fft::Work<Beams>   work{ f, int(threadIdx.x), s_mesh };
    [[maybe_unused]] Corner  beam{ 0, 0 };
    [[maybe_unused]] int     count[kOrder];
    if constexpr (Beams) beam = beamCorner(f, block);
    work.enter(m.d_spectrum + size_t(Beams ? beam.x : block) * f.stride + size_t(Beams ? beam.y : 0) * f.columns, m.d_turns);
    for (int step = 1; step + 1 < work.steps(); ++step)
    {
        __syncthreads();
        work.backward(step);
    }
    __syncthreads();
    // The first charge is on its way while the last pass runs.
    int        all, k = threadIdx.x, owner = 0;
    uint4      e  = make_uint4(0u, 0u, 0u, 0u);
    Entry      at = { 0, 0 };
    const auto request = [&] {
        if constexpr (Beams) at.at = size_t(block) * m.capacity + k;
        else at = planeEntry(m, count, block, k);
        e     = m.d_entry[at.at];
        owner = m.d_owner[at.at];
    };
    if constexpr (Beams) all = min(m.d_count[size_t(block) * kCounterStep], m.capacity);
    else all = planeCounts(m, block, count);
    if (k < all) request();
    work.fill();
    __syncthreads();
    if constexpr (Beams) beam = beamCorner(f, fft::again(block));
    while (k < all)
    {
        const auto get = [&](int point) { return reinterpret_cast<const float*>(s_mesh)[point]; };
        float      y[kOrder] = {}, z[kOrder] = {}, slopeY[kOrder] = {}, slopeZ[kOrder] = {};
        if constexpr (Beams)
        {
            float       lower[kOrder] = {}, none[kOrder];
            const float t = restOfWay(e.x, f.nx);
            spline<false, kOrder - 1>(t, lower, none);
            spline<true>(restOfWay(e.y, f.ny), y, slopeY);
            spline<true>(restOfWay(e.z, 2 * f.half), z, slopeZ);
            const float3 r = fft::readInBeam(f, relative(firstPoint(e.x, f.nx), beam.x, f.beamX, f.nx), relative(firstPoint(e.y, f.ny), beam.y, f.beamY, f.ny),
                                             firstPoint(e.z, 2 * f.half), [&](int i, float& x, float& slope) { splineAt(t, lower, i, x, slope); }, y, slopeY, z, slopeZ, get);
            m.d_part[owner] = make_float4(r.x, r.y, r.z, 0.0f);
        }
        else
        {
            spline<true>(restOfWay(e.y, f.ny), y, slopeY);
            spline<true>(restOfWay(e.z, 2 * f.half), z, slopeZ);
            const fft::PlaneReading r = fft::readOnPlane(f, firstPoint(e.y, f.ny), firstPoint(e.z, 2 * f.half), y, slopeY, z, slopeZ, get);
            take(owner, at.back, e, r);
        }
        k += f.threads;
        if (k < all) request();
    }
}
__device__ __forceinline__ void keepShare(const MeshDevice& m, int owner, int back, const fft::PlaneReading& r) // for joinKernel
{
    m.d_part[size_t(owner) * kOrder + back] = make_float4(r.value, r.alongY, r.alongZ, 0.0f);
}
template<bool Beams>
__global__ void __launch_bounds__(fft::planeThreads, 2) backwardKernel(const MeshDevice m)
{
    backwardPart<Beams>(m, blockIdx.x, [&](int owner, int back, const uint4&, const fft::PlaneReading& r) { keepShare(m, owner, back, r); });
}

// --------------------------------------------------------------------------------------------------------------------- join
template<bool Beams, bool Tilted>
__global__ void __launch_bounds__(kListBlock) joinKernel(const MeshDevice m, const State st, const Step now)
{
    const int i = blockIdx.x * kListBlock + threadIdx.x;
    for (int list = i; list < m.lists; list += int(gridDim.x) * kListBlock)
    {
        int* count = m.d_count + size_t(list) * kCounterStep;
        if (now.search) atomicMax(&st.acc->fill[kFillOther], *count);
        *count = 0; // for the next step
    }
    if (i >= m.c.n) return;
    const int     slot = m.c.d_slot[i];
    const float4* part = m.d_part + size_t(i) * m.parts;
    float3        g    = make_float3(0.0f, 0.0f, 0.0f);
    if constexpr (Beams)
    {
        for (int k = 0; k < m.parts; ++k)
        {
            const float4 r = part[k];
            g.x += r.x, g.y += r.y, g.z += r.z;
        }
    }
    else
    {
        float x[kOrder] = {}, slope[kOrder] = {};
        spline<true>(restOfWay(st.p[slot].x, m.f.nx), x, slope);
#    pragma unroll
        for (int k = 0; k < kOrder; ++k)
        {
            const float4 r = part[k];
            g.x = fmaf(slope[k], r.x, g.x), g.y = fmaf(x[k], r.y, g.y), g.z = fmaf(x[k], r.z, g.z);
        }
    }
    const float  q = m.c.d_q[i];
    const float3 inv = inverse(edges(st.box)), s = make_float3(-q * float(m.f.nx) * g.x, -q * float(m.f.ny) * g.y, -q * float(2 * m.f.half) * g.z);
    const float3 f = Tilted ? fromGradient(s, inv, st.tilt) : make_float3(s.x * inv.x, s.y * inv.y, s.z * inv.z);
    if (!(isfinite(f.x) && isfinite(f.y) && isfinite(f.z))) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
    float4 all = st.f[slot];
    all.x += f.x, all.y += f.y, all.z += f.z;
    st.f[slot] = all;
}
// ------------------------------------------------------------------------------- the mesh inside the launch of the pair forces
// Planes only, steps without virial and energies. The mesh mostly waits for memory and for its own phases; side by side with the forces between the charges,
// which seldom fill the card, it costs little more than its longest chain. All blocks of the launch have kGuestThreads threads, more than those of the kernels
// above: m.f.threads and m.f.lines are changed for that. The radices stay, so every number is the same as from those kernels.
// Order of the blocks: forward, the first of the others, lines, the rest of the others, backward (tests can put some of the others behind it). A phase waits for the one before it. That is safe
// because the blocks of a launch start in the order of their numbers, and a block only waits for blocks with smaller numbers. Should a card ever do it
// differently, the wait ends after about a second, and the loop does these steps again (kLaunchOrder).
__device__ __forceinline__ void phaseDone(int* d_done) // every thread, behind the last store of the block
{
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence();
        atomicAdd(d_done, 1);
    }
}
__device__ __forceinline__ void phaseAwait(const int* d_done, int blocks, Accumulators* acc) // every thread, before the first load that depends on those blocks
{
    if (threadIdx.x == 0)
    {
        const volatile int*      done  = d_done;
        const volatile uint32_t* flags = &acc->flags;
        for (int i = 0; *done < blocks; ++i)
        {
            // Hundreds of steps may be on their way when a flag comes up. They don't count, so they don't wait long. No good step waits half a millisecond.
            if ((i & 1023) == 1023 && (*flags & (kFlagsStop | kFlagsRoom))) break;
            if (i == 1 << 20)
            {
                atomicOr(&acc->flags, uint32_t(kLaunchOrder));
                break;
            }
            __nanosleep(100);
        }
        __threadfence(); // the loads of all threads behind the barrier see what those blocks have written
    }
    __syncthreads();
}
// What joinKernel does, for the values on one plane. The other planes of this charge are in other blocks, and more blocks add forces at the same time: onGrid() and
// atomics give the same sum in any order.
template<bool Tilted>
__device__ __forceinline__ void addShare(const MeshDevice& m, const State& st, int slot, int back, const uint4& e, const fft::PlaneReading& r)
{
    float x[kOrder] = {}, slope[kOrder] = {}, a = 0.0f, b = 0.0f;
    spline<true>(restOfWay(e.x, m.f.nx), x, slope);
#    pragma unroll
    for (int k = 0; k < kOrder; ++k) a = k == back ? x[k] : a, b = k == back ? slope[k] : b; // an index from memory would put the arrays there, too
    const float  q   = -__uint_as_float(e.w);
    const float3 inv = make_float3(m.d_wave[kLattice].x, m.d_wave[kLattice + 1].x, m.d_wave[kLattice + 2].x);
    const float3 s   = make_float3(q * float(m.f.nx) * b * r.value, q * float(m.f.ny) * a * r.alongY, q * float(2 * m.f.half) * a * r.alongZ);
    const float3 f   = Tilted ? fromGradient(s, inv, st.tilt) : make_float3(s.x * inv.x, s.y * inv.y, s.z * inv.z);
    if (!(fabsf(f.x) + fabsf(f.y) + fabsf(f.z) < 3.0e38f)) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
    float4* to = st.f + slot;
    atomicAdd(&to->x, onGrid(f.x)), atomicAdd(&to->y, onGrid(f.y)), atomicAdd(&to->z, onGrid(f.z));
}
// The last block of 'backward' empties the lists for the next step.
__device__ __forceinline__ void phasesEnd(const MeshDevice& m, const State& st, bool search)
{
    static_assert(kMostMesh <= kGuestThreads, "one list for each thread");
    extern __shared__ float2 s_mesh[];
    int* const               s_before = reinterpret_cast<int*>(s_mesh);
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence();
        *s_before = atomicAdd(m.d_done + 2 * kCounterStep, 1);
    }
    __syncthreads();
    const int list = threadIdx.x;
    if (*s_before + 1 < m.lists || list >= m.lists) return;
    int* const count = m.d_count + size_t(list) * kCounterStep;
    if (search) atomicMax(&st.acc->fill[kFillOther], *count);
    *count = 0;
}
template<bool Tilted>
struct MeshPhases
{
    MeshDevice m{};
    State      st{};
    Step       now{};
    int        lines = 0;                     // blocks of the lines; forward and backward have m.lists each
    int        firstLines = 0, firstBack = 0; // block
    size_t     bytes = 0;                     // shared memory of a block

    __host__ __device__ int blocks() const { return 2 * m.lists + lines; }
    __host__ __device__ size_t shared() const { return bytes; }
    // Every block of the launch starts with this. It does the block's part of the mesh and returns -1, or it returns the number of the block among the others.
    __device__ __forceinline__ int place() const
    {
        const int n = blockIdx.x;
        if (n < m.lists)
        {
            forwardPart<false>(m, st, n);
            phaseDone(m.d_done);
            return -1;
        }
        if (unsigned(n - firstLines) < unsigned(lines))
        {
            phaseAwait(m.d_done, m.lists, st.acc);
            linesPart<false, Tilted, kGuestThreads>(m, st, now, n - firstLines);
            phaseDone(m.d_done + kCounterStep);
            return -1;
        }
        if (unsigned(n - firstBack) < unsigned(m.lists))
        {
            phaseAwait(m.d_done + kCounterStep, lines, st.acc);
            backwardPart<false>(m, n - firstBack, [&](int owner, int back, const uint4& e, const fft::PlaneReading& r) __attribute__((always_inline)) {
                if (m.adds) addShare<Tilted>(m, st, owner, back, e, r);
                else keepShare(m, owner, back, r);
            });
            if (m.adds) phasesEnd(m, st, now.search);
            return -1;
        }
        return n - m.lists - (n < firstLines ? 0 : lines) - (n < firstBack ? 0 : m.lists);
    }
};
struct LocateWork // small work for the launch of the bonded terms, see moreKernel in orion_v79_loop.cuh
{
    MeshDevice m{};
    State      st{};
    int        n = 0;

    __host__ __device__ int         blocks() const { return n; }
    __host__ __device__ std::size_t shared() const { return 0; }
    __device__ __forceinline__ void run(int b) const { locatePart<false>(m, st, b); }
};
#endif // __CUDACC__
} // namespace ewald

#ifdef __CUDACC__
// --------------------------------------------------------------------------------------------------------------- the host side
class Mesh
{
public:
    // way: only for tests, see ewald::meshSizes
    Mesh(const System& s, const ChargePlan& plan, const Card& card, const Room& room = {}, int way = 0) : plan_(plan), tilted_(s.box.tilted())
    {
        demand(plan.form == Coulomb::Ewald, "ewald", "a mesh needs Ewald electrostatics");
        std::vector<int>   bead;
        std::vector<float> q;
        float              most = 0.0f;
        for (size_t i = 0; i < s.charge.size(); ++i)
        {
            if (s.charge[i] == 0.0f) continue;
            bead.push_back(int(i));
            q.push_back(s.charge[i]);
            most = std::max(most, std::fabs(s.charge[i]));
        }
        largestCharge_ = most;
        // A charge above 4 e would leave too little room in the sums on the mesh: the unit is then a larger power of two, and the forces keep their bits.
        double unit = 1.0;
        while (most > 4.0 * unit) unit *= 2.0;
        for (float& v : q) v = float(v / unit);
        const double strength = s.el.epsfac * unit * unit / ewald::kPi, piBeta2 = ewald::kPi * ewald::kPi / (plan.beta * plan.beta);
        const ewald::Background background = ewald::backgroundOf(s.el, plan.beta);
        ewald::Charges c;
        c.n = int(q.size());
        try
        {
            upload(c.d_bead, bead);
            upload(c.d_q, q);
            zeros(c.d_slot, q.size());
            charges_ = c;
            if (plan.direct) direct(s, card, strength, piBeta2, background);
            else mesh(s, card, room, way, strength, piBeta2, background);
            require(cudaDeviceSynchronize(), "upload");
        }
        catch (...)
        {
            release();
            throw;
        }
    }
    Mesh(const Mesh&) = delete;
    Mesh& operator=(const Mesh&) = delete;
    ~Mesh() { release(); }

    // First launch after every new order of the beads, and after going back to an earlier step
    void remap(cudaStream_t stream, const State& st) const
    {
        if (charges_.n == 0) return;
        const int counts = plan_.direct ? 0 : mesh_.lists * ewald::kCounterStep;
        ewald::remapKernel<<<(std::max(charges_.d_chargeOfSlot ? st.n : charges_.n, counts) + 127) / 128, 128, 0, stream>>>(charges_, st, mesh_.d_count, counts);
    }
    void forces(cudaStream_t stream, const State& st, const Step& now) const
    {
        using namespace ewald;
        if (charges_.n == 0) return;
        if (plan_.direct)
        {
            if (now.couple.pressure && inside_ && alone_.units > 0)
            {
                WaveGuest g = alone_;
                g.st        = st;
                unitsKernel<><<<g.blocks(), kGuestThreads, g.shared(), stream>>>(g, now);
            }
            else if (now.couple.pressure) wavesKernel<true><<<waves_.pieces(), kWaveThreads, waves_.shared(), stream>>>(waves_, st, now.energies);
            else wavesKernel<false><<<waves_.pieces(), kWaveThreads, waves_.shared(), stream>>>(waves_, st, false);
            return;
        }
        const fft::Plan& f = mesh_.f;
        const size_t     block = fft::planeBytes(f), x = fft::lineBytes(f, f.nx, 2), y = fft::lineBytes(f, f.ny, 1);
        const int        some = (charges_.n + kListBlock - 1) / kListBlock, blocksX = f.stride / f.lines, blocksY = f.nx * ((f.half + f.lines) / f.lines);
        const bool       beams = fft::beams(f);
        if (beams)
        {
            locateKernel<true><<<some, kListBlock, 0, stream>>>(mesh_, st);
            forwardKernel<true><<<mesh_.lists, f.threads, block, stream>>>(mesh_, st);
            linesYKernel<-1><<<blocksY, fft::lineThreads, y, stream>>>(mesh_);
        }
        else
        {
            locateKernel<false><<<some, kListBlock, 0, stream>>>(mesh_, st);
            forwardKernel<false><<<mesh_.lists, f.threads, block, stream>>>(mesh_, st);
        }
        if (now.couple.pressure && tilted_) linesKernel<true, true><<<blocksX, fft::lineThreads, x, stream>>>(mesh_, st, now);
        else if (now.couple.pressure) linesKernel<true, false><<<blocksX, fft::lineThreads, x, stream>>>(mesh_, st, now);
        else if (tilted_) linesKernel<false, true><<<blocksX, fft::lineThreads, x, stream>>>(mesh_, st, now);
        else linesKernel<false, false><<<blocksX, fft::lineThreads, x, stream>>>(mesh_, st, now);
        if (beams)
        {
            linesYKernel<1><<<blocksY, fft::lineThreads, y, stream>>>(mesh_);
            backwardKernel<true><<<mesh_.lists, f.threads, block, stream>>>(mesh_);
            if (tilted_) joinKernel<true, true><<<some, kListBlock, 0, stream>>>(mesh_, st, now);
            else joinKernel<true, false><<<some, kListBlock, 0, stream>>>(mesh_, st, now);
        }
        else
        {
            backwardKernel<false><<<mesh_.lists, f.threads, block, stream>>>(mesh_);
            if (tilted_) joinKernel<false, true><<<some, kListBlock, 0, stream>>>(mesh_, st, now);
            else joinKernel<false, false><<<some, kListBlock, 0, stream>>>(mesh_, st, now);
        }
    }
    // ------ The same with forward, lines and backward inside the launch of the forces between the charges: locate(), that launch with phases(), join().
    bool inside(const Step& now) const { return inside_ && !now.couple.pressure && !now.energies; }
    void apart() { inside_ = false; } // from now on every kernel by itself: the loop asks for it if a phase has waited in vain (kLaunchOrder)
    bool tilted() const { return tilted_; }
    bool byWaves() const { return plan_.direct; } // then the guest of that launch is wavesAnd(), and there is nothing to locate or to join
    // Or the waves are small work for the launch of the bonded terms, on steps without energies. The same waves with other last bits than wavesAnd(), so a run takes one of both
    bool inPieces(const Step& now) const { return (now.couple.pressure ? virialPieces_ : pieces_) && !now.energies; }
    bool piecesPossible() const { return mayPieces_; }
    bool canHandOver() const { return mayHand_; }
    State withCharges(State st) const { return st.chargeOfSlot = charges_.d_chargeOfSlot, st.pointOfCharge = charges_.d_point, st; } // for every step of the loop
    State handed(State st) const { return st.handed = waves_.to.d_sum, st.handedStride = waves_.to.stride(), st; } // for the update of a step that hands them over
    void clearSums(cudaStream_t stream) const { if (plan_.direct && waves_.to.d_sum) require(cudaMemsetAsync(waves_.to.d_sum, 0, 3 * size_t(waves_.to.stride()) * sizeof(float), stream), "memset"); } // the last step may have ended between its forces and its update
    void sumInPieces(bool plain, bool virial = false) { pieces_ = plain && mayPieces_, virialPieces_ = virial && mayPieces_; } // plain off: the loop has all pair forces and the waves in one launch, see Loop::canGather()
    template<bool Virial = false>
    ewald::WaveWork<Virial> wavePieces(const State& st) const { return { plan_.direct ? waves_ : ewald::Waves{}, st }; }
    // others: blocks of that launch without guests. more: small work of another part, for blocks of kMoreThreads threads.
    static constexpr int kMoreThreads = ewald::kGuestThreads; // not kWaveThreads: that is the block of wavesKernel, which this class launches too
    template<class More>
    ewald::WavesAnd<More> wavesAnd(const State& st, int others, const More& more) const
    {
        if (guest_.others != others) guest_.others = others, shareWaves(guest_, slots_, most_); // the plan and the card decide: the same after a restart
        ewald::WavesAnd<More> g{ guest_, more };
        g.w.st = st;
        return g;
    }
    void locate(cudaStream_t stream, const State& st) const
    {
        using namespace ewald;
        if (plan_.direct) return;
        const LocateWork w = locateWork(st);
        locateKernel<false><<<w.n, kListBlock, 0, stream>>>(w.m, st);
    }
    ewald::LocateWork locateWork(const State& st) const
    {
        ewald::LocateWork w;
        w.m = mesh_, w.m.adds = adds_, w.st = st, w.n = plan_.direct ? 0 : (charges_.n + ewald::kListBlock - 1) / ewald::kListBlock;
        return w;
    }
    bool small() const { return small_; } // locateWork() goes into the launch of the bonded terms
    // others: blocks of that launch without the mesh. slots: how many blocks the card runs at a time.
    template<bool Tilted>
    ewald::MeshPhases<Tilted> phases(const State& st, const Step& now, int others, int slots) const
    {
        using namespace ewald;
        MeshPhases<Tilted> g;
        g.m = mesh_, g.m.adds = adds_, g.st = st, g.now = now;
        fft::Plan& f = g.m.f;
        f.threads    = kGuestThreads;
        for (int k = 0; k < 2 && (order_[0] == 0 || f.lines < order_[0] * mesh_.f.lines); ++k) // up to four times as many lines, for as many times the threads
        {
            fft::Plan more = f;
            more.lines *= 2, ++more.shift;
            if (fft::lineBytes(more, more.nx, 2) <= limit_ && more.stride % more.lines == 0) f = more;
        }
        g.lines = f.stride / f.lines;
        // The lines come when the first round of the card is full: they start when forward ends, and hold no place that another block could use before. Backward comes
        // last: its blocks are the shortest ones, and earlier they would wait in places where the others could run.
        const int before = order_[0] && order_[1] >= 0 ? order_[1] : std::max(0, slots - g.m.lists), between = order_[0] ? order_[2] : others;
        g.firstLines = g.m.lists + std::min(others, before);
        g.firstBack  = g.m.lists + std::min(others, before + between) + g.lines;
        g.bytes      = std::max(fft::planeBytes(f), fft::lineBytes(f, f.nx, 2));
        return g;
    }
    void join(cudaStream_t stream, const State& st, const Step& now) const
    {
        using namespace ewald;
        if (adds_ || plan_.direct) return;
        const int some = (charges_.n + kListBlock - 1) / kListBlock;
        if (tilted_) joinKernel<false, true><<<some, kListBlock, 0, stream>>>(mesh_, st, now);
        else joinKernel<false, false><<<some, kListBlock, 0, stream>>>(mesh_, st, now);
    }

    std::size_t bytes() const { return bytes_; }
    std::string path() const
    {
        const auto  split = [](const ewald::WaveGuest& g) { return std::to_string(g.blocks()) + "x" + std::to_string(g.atOnce) + "x" + std::to_string(1 << g.shift); }; // blocks, units in each, warps for a unit
        std::string s = plan_.direct ? "ewald=direct(columns=" + std::to_string(waves_.columns) + (pieces_ ? ",pieces=" + std::to_string(waves_.pieces()) + (waves_.keep ? "" : ",again") + (canHandOver() ? ",handed" : "") : "") + (inside_ ? ",inside=" + split(guest_) + ",virial=" + (virialPieces_ ? "pieces" : alone_.units > 0 ? split(alone_) : "old") : "") + ")"
                                     : "ewald=mesh(" + std::to_string(plan_.mesh[0]) + "x" + std::to_string(plan_.mesh[1]) + "x" + std::to_string(plan_.mesh[2])
                                               + (fft::beams(mesh_.f) ? ",beams=" + std::to_string(mesh_.f.beamX) + "x" + std::to_string(mesh_.f.beamY) + ")" : !inside_ ? ",planes)" : adds_ ? ",planes,inside)" : ",planes,inside+join)");
        char more[96];
        std::snprintf(more, sizeof(more), " rcoulomb=%.3f beta=%.5f charges=%d", plan_.rc, plan_.beta, charges_.n);
        return s + more;
    }
    std::vector<Limit> limits() const
    {
        if (plan_.direct || mesh_.capacity >= charges_.n) return {}; // can't be full
        return { { "charges of a mesh plane or beam", kFillOther, mesh_.capacity } };
    }
    const ewald::MeshDevice& device() const { return mesh_; }
    const ewald::Waves&      waves() const { return waves_; }
    const ewald::WaveGuest&  alone() const { return alone_; } // the direct sum with virial and energies, if inside()

private:
    void direct(const System& s, const Card& card, double strength, double piBeta2, const ewald::Background& background)
    {
        using namespace ewald;
        const Box  box     = boxOfWaves(plan_, s.box.tilt);
        const auto heights = box.heights();
        Waves&     w       = waves_;
        w.axis             = heights[2] <= heights[0] && heights[2] <= heights[1] ? 2 : heights[1] <= heights[0] ? 1 : 0;
        const std::vector<WaveColumn> columns = waveColumns(box, kWavesOfBeta * kGrowth * plan_.beta, w.axis);
        w.c          = charges_;
        w.columns    = int(columns.size());
        w.strength   = float(strength);
        w.piBeta2    = float(piBeta2);
        w.rc         = float(plan_.rc);
        w.background = background;
        for (size_t d = 0; d < 3; ++d) w.largest[d] = float(box.edge[d] * kGrowth);
        const char *room = std::getenv("GMX5X_WAVES_KEEP"), *each = std::getenv("GMX5X_WAVES_EACH"); // 0 or 1; 1 or 2 columns in a piece: for measurements
        w.each           = each ? (std::atoi(each) == 1 ? 1 : 2) : 2;
        w.keep           = room ? std::atoi(room) != 0 : roomForPieces(w, size_t(card.sharedBytes));
        if (w.shared() + 2048 > std::min(size_t(card.sharedBytes), size_t(48) * 1024)) w.keep = false;
        upload(w.d_column, columns);
        w.to.d_slot = charges_.d_slot, w.to.n = charges_.n;
        zeros(w.to.d_sum, 3 * size_t(w.to.stride()));
        zeros(w.to.d_finished, 1);
        if (charges_.n > 0)
        {
            std::vector<int> chargeOf(size_t(s.size()), -1);
            int              c = 0;
            for (size_t i = 0; i < chargeOf.size(); ++i) if (s.charge[i] != 0.0f) chargeOf[i] = c++;
            demand(c == charges_.n, "ewald", "the charges have been counted twice with different results");
            bool sites = false; // they give their forces to other beads before the update, so nothing is left for it then
            for (Kind kind : { Kind::Site2, Kind::Site2FD, Kind::Site3, Kind::Site3FD, Kind::Site3FAD, Kind::Site3Out, Kind::Site4FDN, Kind::SiteN })
                for (const Term& t : s.of(kind)) sites = sites || chargeOf[size_t(t.a[0])] >= 0;
            const char* hand = std::getenv("GMX5X_HAND"); // 0: the last piece gives the forces to the beads
            mayHand_ = !sites && !(hand && std::atoi(hand) == 0);
            int* of = nullptr;
            upload(of, chargeOf), charges_.d_chargeOfInput = of;
            zeros(charges_.d_chargeOfSlot, chargeOf.size());
            zeros(charges_.d_point, size_t(charges_.n));
            w.c = charges_, w.to.d_point = charges_.d_point, w.to.pairUnit = float(std::sqrt(strength * ewald::kPi));
        }
        // The same in shorter columns: guest_ on steps without virial and energies, alone_ on the others
        const std::vector<WaveColumn> units = waveColumns(box, kWavesOfBeta * kGrowth * plan_.beta, w.axis, kUnitAlong);
        WaveGuest&                    g     = guest_;
        g.c = charges_, g.units = int(units.size()), g.axis = w.axis, g.strength = w.strength, g.piBeta2 = w.piBeta2, g.rc = w.rc, g.background = background;
        for (size_t d = 0; d < 3; ++d) g.largest[d] = w.largest[d];
        const char *e = std::getenv("GMX5X_MESH_JOINT"), *few = std::getenv("GMX5X_MESH_SMALL"), *cut = std::getenv("GMX5X_WAVES_PIECES"); // 0: see mesh(); no pieces, as in V79.1
        pieces_ = mayPieces_ = charges_.n > 0 && !(e && std::strcmp(e, "0") == 0) && !(cut && std::strcmp(cut, "0") == 0);
        inside_ = charges_.n > 0 && !(e && std::strcmp(e, "0") == 0) && shareWaves(g, slots_ = card.sms, most_ = size_t(card.sharedBytes) - 1024);
        small_  = !(few && std::atoi(few) == 0);
        if (!inside_) return;
        upload(g.d_unit, units);
        const char* old = std::getenv("GMX5X_MESH_VIRIAL"); // 0: wavesKernel on steps with virial, too, as before 2026-12-26
        if (old && std::strcmp(old, "0") == 0) return;
        alone_ = g;
        shareWaves(alone_, slots_, most_, true);
        allow(unitsKernel<>, alone_.shared());
    }
    void mesh(const System& s, const Card& card, const Room& room, int way, double strength, double piBeta2, const ewald::Background& background)
    {
        using namespace ewald;
        const MeshSizes  sizes = meshSizes(plan_.mesh, charges_.n, card.sharedBytes, double(room.charges), way);
        const fft::Plan& f     = sizes.f;
        MeshDevice&      m     = mesh_;
        m.f = f, m.c = charges_, m.lists = sizes.lists, m.capacity = sizes.capacity, m.parts = sizes.parts;
        m.strength = strength, m.piBeta2 = piBeta2, m.background = background, m.tilted = tilted_, m.rc = float(plan_.rc);
        const auto length = lengths(s.box);
        for (size_t d = 0; d < 3; ++d) m.largest[d] = float(1.1 * plan_.mesh[d] * kBetaSpacing / plan_.beta * s.box.edge[d] / length[d]);
        zeros(m.d_count, size_t(m.lists) * kCounterStep);
        zeros(m.d_entry, sizes.entries());
        zeros(m.d_owner, sizes.entries());
        zeros(m.d_part, size_t(charges_.n) * size_t(m.parts));
        zeros(m.d_spectrum, sizes.spectrum());
        zeros(m.d_wave, size_t(kLattice) + 3);
        zeros(m.d_waveBox, 4);
        zeros(m.d_done, 3 * size_t(kCounterStep));
        std::vector<int>    frequency;
        std::vector<double> modulus;
        meshTables(f, frequency, modulus);
        upload(m.d_frequency, frequency);
        upload(m.d_modulus, modulus);
        upload(m.d_turns, fft::planeTables(f));
        upload(m.d_turnsX, fft::lineTables(f.x));
        upload(m.d_turnsY, fft::lineTables(f.y));
        const size_t block = fft::planeBytes(f), x = fft::lineBytes(f, f.nx, 2);
        if (fft::beams(f))
        {
            const size_t y = fft::lineBytes(f, f.ny, 1);
            allow(forwardKernel<true>, block);
            allow(backwardKernel<true>, block);
            allow(linesYKernel<-1>, y);
            allow(linesYKernel<1>, y);
        }
        else
        {
            allow(forwardKernel<false>, block);
            allow(backwardKernel<false>, block);
            limit_ = size_t(card.sharedBytes) - 1024;
            // The phases ride along as long as there are few charges for each multiprocessor. With more of them the blocks of a phase wait longer for those of the last one than
            // launches take. Time per step together against apart, RTX 4000 SFF Ada: 40 charges for each -3 %, 50 to 1,500 +4 to +6 %. V100: 30 -20 %, 136 -2 %, 880 +0.6 %. Always the same bits.
            const char* joint = std::getenv("GMX5X_MESH_JOINT");
            inside_ = charges_.n > 0 && (joint || charges_.n <= (card.arch < 86 ? 400 : 45) * card.sms);
            // For measurements: GMX5X_MESH_JOINT=0 launches of its own | 1 always together | L,B,C: L (1, 2 or 4) times as many lines per block, B blocks of the pairs in front of the
            // lines (-1: as many as fit beside forward), C between lines and backward
            if (joint)
            {
                const int read = std::sscanf(joint, "%d,%d,%d", order_, order_ + 1, order_ + 2);
                inside_        = inside_ && order_[0] != 0;
                if (read != 3) order_[0] = 0;
            }
            // Six shares of a force instead of one sum: that costs 18 atomics per charge instead of a launch. The shares have to stay well below 2^13, where sums on
            // the grid are exact: slope of a spline (at most 0.5) * potential of the charge itself * charge / spacing, and 16 times that for others nearby.
            const double potential = 2.0 * plan_.beta / std::sqrt(ewald::kPi) * s.el.epsfac * double(largestCharge_) * double(largestCharge_);
            double       points    = 0.0;
            for (size_t d = 0; d < 3; ++d) points = std::max(points, double(plan_.mesh[d]) / s.box.edge[d]);
            const char *e = std::getenv("GMX5X_MESH_ADDS"), *w = std::getenv("GMX5X_MESH_SMALL"); // for measurements. 0: with join; 0: locate and the excluded pairs in launches of their own
            small_        = w ? std::atoi(w) != 0 : charges_.n <= 32768; // with 70,400 charges a launch more is 0.6 % faster (V100)
            adds_         = charges_.n <= 16384 && 0.5 * potential * points < 512.0 && !(e && std::atoi(e) == 0);
        }
        if (tilted_) allow(linesKernel<false, true>, x), allow(linesKernel<true, true>, x);
        else allow(linesKernel<false, false>, x), allow(linesKernel<true, false>, x);
    }

    static void require(cudaError_t e, const char* what)
    {
        if (e == cudaErrorMemoryAllocation) (void)cudaGetLastError(); // the loop may go on with another plan, and the next check of a launch would find this error again
        if (e == cudaErrorMemoryAllocation) throw NoRoom(std::string("not enough memory on the GPU for the Ewald mesh: ") + what);
        if (e != cudaSuccess) throw std::runtime_error(std::string("Ewald mesh, ") + what + ": " + cudaGetErrorString(e));
    }
    template<class T>
    void zeros(T*& to, size_t count)
    {
        const size_t size = std::max<size_t>(indexable(count), 1) * sizeof(T);
        void*        a    = nullptr;
        require(cudaMalloc(&a, size), "allocation");
        memory_.push_back(a);
        bytes_ += size;
        to = static_cast<T*>(a);
        require(cudaMemset(a, 0, size), "memset");
    }
    template<class P, class T>
    void upload(P*& to, const std::vector<T>& from)
    {
        T* a = nullptr;
        zeros(a, from.size());
        if (!from.empty()) require(cudaMemcpy(a, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
        to = a;
    }
    // Shared memory for a kernel. The limit belongs to the kernel, not to this object: never lower it while another one may be in use.
    template<class Kernel>
    static void allow(Kernel* kernel, size_t bytes)
    {
        cudaFuncAttributes now{};
        require(cudaFuncGetAttributes(&now, kernel), "attributes");
        if (size_t(now.maxDynamicSharedSizeBytes) < bytes)
            require(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)), "shared memory");
    }
    void release()
    {
        for (void* a : memory_) cudaFree(a);
        memory_.clear();
    }

    ChargePlan         plan_;
    bool               tilted_ = false;
    ewald::Charges     charges_{};
    ewald::MeshDevice  mesh_{};
    ewald::Waves       waves_{};
    mutable ewald::WaveGuest guest_{}; // divided into blocks when wavesAnd() hears how many blocks the pairs have
    ewald::WaveGuest   alone_{}; // the same for unitsKernel
    int                slots_ = 1;
    size_t             most_  = 0;
    bool               inside_ = false; // steps without virial and energies: see inside()
    bool               adds_   = false; // see MeshDevice::adds
    bool               small_  = false, pieces_ = false, virialPieces_ = false, mayPieces_ = false, mayHand_ = false; // pieces_: a direct sum whose waves go into the launch of the bonded terms, see wavePieces(). virialPieces_: the same on steps with the virial
    float              largestCharge_ = 0.0f;
    int                order_[3] = {};
    size_t             limit_ = 0;      // bytes of shared memory for a block
    std::vector<void*> memory_;
    std::size_t        bytes_ = 0;
};
#endif // __CUDACC__

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_SOLIS_V79_MESH_CUH
