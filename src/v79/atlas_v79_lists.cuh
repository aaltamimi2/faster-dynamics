// CG-V79 (ATLAS): brick lists for all boxes and mixtures: rectangular or tilted, any number of types and exclusions, cards with 60 KB of shared memory or more.
// The same code makes the lists of the beads (LJ) and those of the charges. It comes from V78 (atlas_ns.cuh, atlas_rows.cuh, atlas_bricks.cuh), which stays as it is.
//
// Sort: a brick, one block of the force kernel, is cut out by planes: slabs along the first box vector, strips of a slab along the second, bricks of a strip along the
// third, all of equal weight. Beads other than water weigh more, because their rows cost the force kernel more. A strip has 2 x 2 columns; a column's part in a brick
// is two leaves of whole 16-bead tiles, at most 128 beads each. Each leaf is ordered by recursive bisection, so every run of 16, 8, 4 or 2 consecutive slots is
// compact. In small boxes a leaf is a single tile that is not full.
//   nsHistKernel, nsPlaneKernel   histograms, planes across the first two vectors
//   nsBinKernel                   beads into cells: column and top byte of the third fraction
//   nsStripKernel                 cell sums and the cuts across the third vector
//   nsLeafKernel                  slot order of a leaf and everything that belongs to a slot
//   nsExclKernel                  exclusion partners as slots
// The order depends on nothing but the fractions and float(box): the arrival order of the atomics is removed by ranking every cell by (z, id), so a run continued
// from a checkpoint finds the same slots.
// Prune: see brickRowsKernel. Whatever fails sets a bit in `status`; the results are then useless, but all indices in them stay valid.
#ifndef GMX5X_ATLAS_V79_LISTS_CUH
#define GMX5X_ATLAS_V79_LISTS_CUH

#include "atlas_v79_tail.hpp"
#include "orion_v79_state.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gmx5x
{
namespace v79
{
namespace lists
{

constexpr int      kTile       = 16;  // atoms per tile
constexpr int      kLeaf       = 128; // most atoms per leaf
constexpr int      kLeafTile   = kLeaf / kTile;
constexpr int      kBrickLeaf  = 8;
constexpr int      kZBins      = 256; // cells of a column, by the top byte of z
constexpr int      kCell       = 64;  // places of a cell
constexpr int      kXBins      = 256;
constexpr int      kXRows      = 512; // most rows of the histogram in y, by the top bits of x
constexpr int      kYBins      = 256;
constexpr int      kHist       = kXBins + kXRows * kYBins;
constexpr int      kSortBlock  = 256;
constexpr int      kHistBlock  = 1024;
constexpr int      kWaterUnits = 16;  // weight of a water bead
constexpr uint32_t kSpecial    = 0x80000000u; // with an id: other atom than water, or with exclusions

// Lab builds with ATLAS_SEEN count how full everything with a limit gets; BrickBuilder prints it at its end. Nothing otherwise.
enum Seen { kSeenCell, kSeenColumn, kSeenLeaf, kSeenNear, kSeenTiles, kSeenSlots, kSeenRaw, kSeenQueue, kSeenTest, kSeenRows, kSeenExclusive, kSeenParts, kSeenFill, kSeenTight, kSeenAll };
#ifdef ATLAS_SEEN
__device__ int gSeen[kSeenAll][256];
#    define ATLAS_NOTE(what, value, width) atomicAdd(&gSeen[what][min(static_cast<int>(value) / (width), 255)], 1)
#else
#    define ATLAS_NOTE(what, value, width) (void)0
#endif

// A tilted box has the vectors a = (ax, 0, 0), b = (xy ax, by, 0) and c = (xz ax, yz by, cz). The three ratios stay the same during a run. Positions are
// fractions along the vectors: x = ax (u + xy v + xz w), y = by (v + yz w), z = cz w. A pair within the radius has its nearest image where the differences of the
// fractions wrap, as long as the opposite faces of the box are further apart than twice the radius.
using v79::Tilt;
// The word of a bead holds more than its type (bead:: in orion_v79_system.hpp). waterType is negative if no type counts as water.
__host__ __device__ __forceinline__ bool isWater(uint32_t word, int waterType) { return static_cast<int>(word & bead::kTypeMask) == waterType; }

constexpr uint32_t kFailHalo = 1u, kFailList = 2u, kFailFrame = 4u; // too many beads around a brick, a list is full, the box is too small for the bricks

struct alignas(16) BrickDesc
{
    int atomStart, atomCount;   // slots of the brick
    int haloStart, haloCount;   // offset in haloIdx; local slots in use, those of the own beads included
    int groupStart, groupCount; // offset in meta
    int unused[2];
};
static_assert(sizeof(BrickDesc) == 32, "the kernels read it as two int4");

// Where the kernels say that something was full, and how full everything was.
struct Report
{
    uint32_t* status = nullptr;                          // kFail... bits
    uint32_t* flags  = nullptr;                          // of the engine, null in trials
    uint32_t  room = 0, box = 0;                         // its bits: a buffer was full, the box is too small
    int*      fill = nullptr;                            // of the engine, atomicMax, null in trials
    int       leaf = -1, halo = -1, rows = -1, groups = -1; // places in `fill`
    __device__ __forceinline__ void fail(uint32_t bits) const
    {
        if (status) atomicOr(status, bits);
        if (flags) atomicOr(flags, (bits & kFailFrame ? box : 0u) | (bits & ~static_cast<uint32_t>(kFailFrame) ? room : 0u));
    }
    __device__ __forceinline__ void most(int place, int value) const
    {
        if (fill && place >= 0) atomicMax(fill + place, value);
    }
};
// The distances of opposite faces.
__host__ __device__ __forceinline__ float3 heightsOf(const double* box, const Tilt& t)
{
    const float a = static_cast<float>(box[0]), b = static_cast<float>(box[1]), c = static_cast<float>(box[2]);
    if (t.xy == 0.0f && t.xz == 0.0f && t.yz == 0.0f) return make_float3(a, b, c);
    const float p = t.xy * a / b, q = (t.xy * t.yz - t.xz) * a / c, r = t.yz * b / c;
    return make_float3(a / sqrtf(1.0f + p * p + q * q), b / sqrtf(1.0f + r * r), c);
}

struct Grid
{
    Tilt tilt;
    uint3 from;             // the sort and the boxes of the bricks count from here, see Points::gap
    int n;                  // atoms
    int nx, ny, nCols;      // intervals; column = 4 * strip + 2 * (iy & 1) + (ix & 1), strip = (ix / 2) * (ny / 2) + iy / 2
    int nLeaf, nBrick;
    int most;               // most bricks in a strip
    int other;              // weight of an atom other than water
    int waterType;
    int grain;              // columns are cut at multiples of so many atoms: 16, or 1 in small boxes
    bool halves;            // a slab has two halves of the same weight, and each its own planes in y. No column then gets more than its share of the weight, wherever
                            // atoms are dense. Else both halves have the same number of atoms and common planes in y.
    bool even;              // the planes are at equal distances, so that no brick is wider than its share of a small box
    int  rowBits;           // the histogram in y has 1 << rowBits rows
};

struct NsBuffers
{
    uint32_t* hist;     // [kHist] by x, then by (x row, y): atoms | other atoms than water << 16; zero between sorts
    uint32_t* xPl;      // [nx + 1] lower U32 bounds
    uint32_t* yPl;      // [nx][ny + 1]
    uint32_t* cnt;      // [nCols * kZBins] atoms | other atoms than water << 16; zero between sorts
    uint32_t* rel;      // [nCols * kZBins] atoms in the lower cells of the column
    uint4*    cells;    // [nCols * kZBins * kCell] (x, y, z, id | kSpecial), in order of arrival
    int*      colCount; // [nCols]
    int*      cut;      // [nCols][most + 1] ranks at which the bricks start in a column
    // static
    const int4*     leafAt;    // [nLeaf] (column, 2 * brick in the strip + upper leaf, ix, iy)
    const int*      bricks;    // [nCols / 4] of a strip
    const int*      xq;        // [nx / 2 + 1] cumulative share of the slabs, in units of 2^-24
    const int*      yq;        // [nx / 2][ny / 2 + 1] of the strips
    const int*      typeOf;    // by original id, words
    const uint2*    exclHdrOf; // by original id: first entry, number
    const int*      exclAtoms; // [nExcl] original ids
    int             nExcl;
    // results
    int*      slotToOrig;
    int*      origToSlot;
    uint2*    exclHdr;  // [n] by slot
    int*      exclSlot; // [nExcl] partner slots
    int2*     leaf;     // [nLeaf] (first slot, atoms)
    uint4*    leafMid;  // [nLeaf] middle of the range that the leaf was cut from; unused for empty leaves
    uint32_t* tileFlag; // [nLeaf * 8] bit 0: has exclusions, bit 1: has other atoms than water
    Report    say;
};

// Index of the interval that holds v (n intervals, lower bounds pl[0] = 0).
__device__ __forceinline__ int planeOf(const uint32_t* pl, int n, uint32_t v)
{
    int r = 0;
    for (int q = 1; q < n; ++q) r += v >= pl[q] ? 1 : 0;
    return r;
}
// Weight of a sum (atoms | other atoms than water << 16).
__device__ __forceinline__ uint32_t weightOf(const Grid& g, uint32_t v) { return (v & 0xffffu) * kWaterUnits + (v >> 16) * static_cast<uint32_t>(g.other - kWaterUnits); }
// Replaces v by its sum over the lower ones of 256 threads, for K numbers at once; `all` returns the totals. V: a type of K words.
template<int K, typename V>
__device__ __forceinline__ void blockScan(uint32_t (&v)[K], V* tot, uint32_t (&all)[K])
{
    static_assert(sizeof(V) == 4 * K, "one word per number");
    union Words
    {
        V        x;
        uint32_t w[K];
    } y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < K; ++k)
    {
        uint32_t x = v[k];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            const uint32_t z = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += z;
        }
        y.w[k] = x, v[k] = x - v[k], all[k] = 0u;
    }
    if (lane == 31) tot[warp] = y.x;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        y.x = tot[q];
#pragma unroll
        for (int k = 0; k < K; ++k) v[k] += q < warp ? y.w[k] : 0u, all[k] += y.w[k];
    }
    __syncthreads();
}

// Blocks of 1024 threads collect the few bins in x themselves: global atomics on them would take three times as long as all the rest.
template<int = 0>
__global__ void nsHistKernel(const Grid g, const NsBuffers s, const uint4* pIn)
{
    __shared__ uint32_t x[kXBins];
    const int           t = threadIdx.x, i = static_cast<int>(blockIdx.x * blockDim.x) + t;
    static_assert(kXBins == 256 && kYBins == 256 && kXBins <= kHistBlock, "shifts");
    if (t < kXBins) x[t] = 0u;
    __syncthreads();
    if (i < g.n)
    {
        const uint4    u = __ldg(pIn + i);
        const uint32_t v = isWater(u.w, g.waterType) ? 1u : 0x10001u, ux = u.x - g.from.x, uy = u.y - g.from.y;
        atomicAdd(x + (ux >> 24), v);
        atomicAdd(s.hist + kXBins + (ux >> (32 - g.rowBits)) * kYBins + (uy >> 24), v);
    }
    __syncthreads();
    if (t < kXBins && x[t]) atomicAdd(s.hist + t, x[t]);
}

// Running sums in shared memory, c[0 .. 256] = (weight, atoms) below a bin; linear inside the bins.
struct Sums
{
    const uint2* c;
    static constexpr int bins = 256, shift = 24;
    template<int F>
    __device__ __forceinline__ uint32_t at(int i) const { return reinterpret_cast<const uint32_t*>(c + i)[F]; }
    template<int F> // where sum F reaches `want`
    __device__ __forceinline__ uint32_t find(uint32_t want) const
    {
        int lo = 0;
        for (int h = bins >> 1; h; h >>= 1) lo += at<F>(lo + h) <= want ? h : 0;
        const uint32_t from = at<F>(lo), in = at<F>(lo + 1) - from;
        const float    part = in ? static_cast<float>(want - from) / static_cast<float>(in) : 0.0f;
        return (static_cast<uint32_t>(lo) << shift) + min(static_cast<uint32_t>(part * static_cast<float>(1u << shift)), (1u << shift) - 1u);
    }
    __device__ __forceinline__ uint32_t below(int share) const // where so much of the weight is reached, in units of 2^-24
    {
        return find<0>(static_cast<uint32_t>((static_cast<unsigned long long>(at<0>(bins)) * static_cast<uint32_t>(share)) >> 24));
    }
    __device__ __forceinline__ uint32_t plane(const int* share, int k, int n, bool even) const // plane k of 0 .. n by the shares of the weight or of the box
    {
        if (k <= 0 || k >= n) return k <= 0 ? 0u : 0xffffffffu;
        return even ? static_cast<uint32_t>(share[k]) << 8 : below(share[k]);
    }
    __device__ __forceinline__ uint32_t atoms(uint32_t x) const // below x
    {
        const uint32_t b = x >> shift, from = at<1>(b);
        return from + static_cast<uint32_t>((static_cast<unsigned long long>(at<1>(b + 1) - from) * (x & ((1u << shift) - 1u))) >> shift);
    }
    __device__ __forceinline__ uint32_t middle(uint32_t lo, uint32_t hi) const // half of the atoms on each side; without atoms there find() ends behind the empty space
    {
        const uint32_t m = find<1>((atoms(lo) + atoms(hi)) >> 1);
        return min(max(m, lo), hi);
    }
};
// One block of 256 threads per interval in x: its bounds, then the planes in y for it.
template<int = 0>
__global__ void nsPlaneKernel(const Grid g, const NsBuffers s)
{
    __shared__ uint2    c[257], tot[8];
    __shared__ uint32_t edge[3]; // bounds and middle of the slab
    const int           t = threadIdx.x, ix = blockIdx.x, slab = ix >> 1;
    const Sums          sums{ c };
    static_assert(kXBins == Sums::bins && kYBins == Sums::bins && kSortBlock == Sums::bins, "bins");
    uint32_t v[2] = { weightOf(g, s.hist[t]), s.hist[t] & 0xffffu }, all[2];
    blockScan(v, tot, all);
    c[t] = make_uint2(v[0], v[1]);
    if (t == 0) c[256] = make_uint2(all[0], all[1]);
    if (t == 0 && ix == 0 && all[1] != static_cast<uint32_t>(g.n)) s.say.fail(kFailList); // more than 65,535 atoms in one bin
    __syncthreads();
    if (t < 2) edge[t] = sums.plane(s.xq, slab + t, g.nx >> 1, g.even);
    __syncthreads();
    if (t == 0) edge[2] = g.halves ? sums.below((s.xq[slab] + s.xq[slab + 1]) >> 1) : sums.middle(edge[0], edge[1]);
    __syncthreads();
    // Rows of the slab for the weight, rows of this interval for the atoms, or its rows for both; the rows at the ends count in part, in units of 1/64.
    const uint32_t lo = edge[ix & 1 ? 2 : 0], hi = edge[ix & 1 ? 1 : 2], from = g.halves ? lo : edge[0], to = g.halves ? hi : edge[1];
    const int      shift = 32 - g.rowBits;
    auto part = [shift](uint32_t r, uint32_t a, uint32_t b) {
        return r < a >> shift || r > b >> shift ? 0u : (r == b >> shift ? (b >> (shift - 6)) & 63u : 64u) - (r == a >> shift ? (a >> (shift - 6)) & 63u : 0u);
    };
    v[0] = v[1] = 0u;
#pragma unroll 8
    for (uint32_t r = from >> shift; r <= to >> shift; ++r)
    {
        const uint32_t n = s.hist[kXBins + r * kYBins + t];
        v[0] += weightOf(g, n) * part(r, from, to), v[1] += (n & 0xffffu) * part(r, lo, hi);
    }
    blockScan(v, tot, all);
    c[t] = make_uint2(v[0], v[1]);
    if (t == 0) c[256] = make_uint2(all[0], all[1]), s.xPl[ix] = lo;
    if (t == 0 && ix + 1 == g.nx) s.xPl[g.nx] = hi;
    __syncthreads();
    const int  ky = g.ny >> 1;
    const int* yq = s.yq + slab * (ky + 1);
    for (int k = t; k <= g.ny; k += kSortBlock)
    {
        const uint32_t a = sums.plane(yq, k >> 1, ky, g.even);
        s.yPl[ix * (g.ny + 1) + k] = k & 1 ? sums.middle(a, sums.plane(yq, (k >> 1) + 1, ky, g.even)) : a;
    }
}

// Also clears the histograms, which have been read.
template<int = 0>
__global__ void nsBinKernel(const Grid g, const NsBuffers s, const uint4* pIn)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), all = static_cast<int>(gridDim.x * blockDim.x);
    for (int q = i; q < kXBins + (kYBins << g.rowBits); q += all) s.hist[q] = 0u;
    if (i >= g.n) return;
    uint4 u = __ldg(pIn + i);
    u.x -= g.from.x, u.y -= g.from.y, u.z -= g.from.z;
    const bool     water = isWater(u.w, g.waterType);
    const uint32_t mark  = !water || __ldg(&s.exclHdrOf[i].y) != 0u ? kSpecial : 0u;
    const int      ix = planeOf(s.xPl, g.nx, u.x), iy = planeOf(s.yPl + ix * (g.ny + 1), g.ny, u.y);
    const int      column = 4 * ((ix >> 1) * (g.ny >> 1) + (iy >> 1)) + 2 * (iy & 1) + (ix & 1);
    static_assert(kZBins == 256, "u.z >> 24");
    const uint32_t cell = static_cast<uint32_t>(column) * kZBins + (u.z >> 24);
    const uint32_t a    = atomicAdd(s.cnt + cell, water ? 1u : 0x10001u) & 0xffffu;
    if (a < kCell) s.cells[cell * kCell + a] = make_uint4(u.x, u.y, u.z, static_cast<uint32_t>(i) | mark);
    else s.say.fail(kFailList);
}

// One block of 256 threads, one per cell along z, for the four columns of a strip. Leaves the counters at zero.
template<int = 0>
__global__ void nsStripKernel(const Grid g, const NsBuffers s)
{
    __shared__ uint4 tot[8];
    __shared__ int   cut[4][kMostZ + 1];
    const int        t = threadIdx.x, strip = blockIdx.x, m = s.bricks[strip];
    uint32_t         v[4], below[4], all[4], W = 0u, w0 = 0u, w1 = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        uint32_t* n = s.cnt + (4 * strip + j) * kZBins + t;
        v[j] = below[j] = *n;
        *n              = 0u;
    }
    blockScan(below, tot, all);
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        s.rel[(4 * strip + j) * kZBins + t] = below[j] & 0xffffu;
        ATLAS_NOTE(kSeenCell, v[j] & 0xffffu, 1);
        W += weightOf(g, all[j]), w0 += weightOf(g, below[j]), w1 += weightOf(g, below[j] + v[j]);
    }
    if (g.even) W = kZBins, w0 = t, w1 = t + 1; // every cell counts the same
    if (w1 > w0) // brick k starts at the share k / m of the weight, linear inside a cell; every column is cut at its nearest whole grain
        for (uint32_t k = (w0 * m + W - 1u) / W; k * W < w1 * m; ++k)
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const uint32_t rank = (below[j] & 0xffffu) + (v[j] & 0xffffu) * (k * W - w0 * m) / ((w1 - w0) * m);
                cut[j][k]           = static_cast<int>(min((rank + g.grain / 2) & ~static_cast<uint32_t>(g.grain - 1), all[j] & 0xffffu));
            }
    __syncthreads();
    if (t < 4)
    {
        // At most two full leaves between two cuts.
        const int n = static_cast<int>((t < 2 ? (t ? all[1] : all[0]) : (t > 2 ? all[3] : all[2])) & 0xffffu);
        s.colCount[4 * strip + t] = n;
        cut[t][m]                 = n;
        for (int k = m - 1, up = (n + g.grain - 1) & ~(g.grain - 1); k > 0; --k) cut[t][k] = up = max(W ? cut[t][k] : 0, up - 2 * kLeaf);
        cut[t][0] = 0;
        for (int k = 1, low = 0; k < m; ++k) cut[t][k] = low = min(cut[t][k], low + 2 * kLeaf);
#ifdef ATLAS_SEEN
        ATLAS_NOTE(kSeenFill, (n + m - 1) / m, 2);
        for (int k = 0; k < m; ++k) ATLAS_NOTE(kSeenColumn, cut[t][k + 1] - cut[t][k], 2);
#endif
    }
    __syncthreads();
    if (t < 4 * (m + 1)) s.cut[(4 * strip + (t & 3)) * (g.most + 1) + (t >> 2)] = cut[t & 3][t >> 2];
    static_assert(4 * (kMostZ + 1) <= kSortBlock, "one thread per cut");
}

// Left part of a segment of m atoms: whole tiles first, then 8, 4, 2.
__device__ __forceinline__ int splitLeft(int m)
{
    if (m > 16) return ((((m + 15) >> 4) + 1) >> 1) << 4;
    return m > 8 ? 8 : (m > 4 ? 4 : 2);
}
// Three fields of 10 bits: 8 bits of value under a guard bit, which is set in both arguments and in the result.
constexpr uint32_t kGuard3 = 1u << 9 | 1u << 19 | 1u << 29, kFull3 = 255u | 255u << 10 | 255u << 20;
__device__ __forceinline__ uint32_t max3(uint32_t a, uint32_t b)
{
    const uint32_t m = ((a - b + kGuard3) >> 9) & (1u | 1u << 10 | 1u << 20), mask = (m << 10) - m;
    return (a & mask) | (b & ~mask);
}
// Factor that takes 0 .. span - 1 to 0 .. 255 by the upper half of a product.
__device__ __forceinline__ uint32_t toByte(uint32_t span) { return static_cast<uint32_t>(fminf(255.9f * 4294967296.0f / static_cast<float>(span), 4.0e9f)); }

// One block of 128 threads per leaf.
template<int = 0>
__global__ void nsLeafKernel(const Grid g, const NsBuffers s, const double* box)
{
    __shared__ uint4    rec[2 * kLeaf];    // atoms of all cells the leaf has a part of
    __shared__ uint2    at[kLeaf];         // position in 1/256 of the leaf, a byte per axis; id
    __shared__ uint2    key[kLeaf / 4];    // 128 keys of 15 bits
    __shared__ int      below[kZBins + 1]; // atoms in the lower cells of the column
    __shared__ uint32_t part[kLeaf / 32];
    const int           t = threadIdx.x, l = blockIdx.x;
    const int4          lc = s.leafAt[l];
    // The atoms of a column in the brick: whole grains, the lower leaf not smaller than the upper one.
    const bool upper  = lc.y & 1;
    auto       partOf = [&](int column) {
        const int* c = s.cut + column * (g.most + 1) + (lc.y >> 1);
        const int  a = c[0], b = c[1];
        return make_int3(a, min(a + (((b - a + 2 * g.grain - 1) / g.grain) >> 1) * g.grain, b), b);
    };
    // Everything from memory at once. The slots before this leaf: earlier strips, the lower parts of the four columns, earlier leaves.
    const int      strip = lc.x & ~3;
    const uint32_t *xp = s.xPl + lc.z, *yp = s.yPl + lc.z * (g.ny + 1) + lc.w;
    uint32_t       before = 0u;
    if (t < 4)
    {
        const int3 c    = partOf(strip + t);
        const bool done = t < (lc.x & 3);
        before          = static_cast<uint32_t>(upper ? (done ? c.z : c.y) : (done ? c.y : c.x));
    }
    for (int c = t; c < strip; c += kLeaf) before += static_cast<uint32_t>(s.colCount[c]);
    const int3     own  = partOf(lc.x);
    const int      from = upper ? own.y : own.x, upTo = upper ? own.z : own.y, b0 = static_cast<int>(s.rel[lc.x * kZBins + t]), b1 = static_cast<int>(s.rel[lc.x * kZBins + t + kLeaf]);
    const uint32_t x0 = xp[0], x1 = xp[1], y0 = yp[0], y1 = yp[1];
    const float3   tall  = heightsOf(box, g.tilt); // a part of the leaf is as thick as its planes are apart
    const float    nm[3] = { tall.x * 0x1p-32f, tall.y * 0x1p-32f, tall.z * 0x1p-32f };
    if (t == 0) below[kZBins] = s.colCount[lc.x];
    below[t] = b0, below[t + kLeaf] = b1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) before += __shfl_xor_sync(0xffffffffu, before, o);
    if ((t & 31) == 0) part[t >> 5] = before;
    __syncthreads();
    const int s0 = static_cast<int>(part[0] + part[1] + part[2] + part[3]), n = min(upTo - from, kLeaf);
    if (t == 0)
    {
        s.leaf[l] = make_int2(min(s0, g.n - 1), n); // the empty leaves at the end start at the last atom: boxKernel and the prune read there
        ATLAS_NOTE(kSeenLeaf, upTo - from, 1);
        s.say.most(s.say.leaf, upTo - from);
        if (upTo - from > kLeaf) s.say.fail(kFailList);
    }
    if (n <= 0)
    {
        if (t < kLeafTile) s.tileFlag[l * kLeafTile + t] = 0u;
        return;
    }
    const bool on     = t < n;
    auto       cellOf = [&](int rank) {
        int z = 0;
#pragma unroll
        for (int h = kZBins / 2; h; h >>= 1) z += below[z + h] <= rank ? h : 0;
        return z;
    };
    const int zA = cellOf(from), zB = cellOf(from + n - 1), base = below[zA], many = min(below[zB + 1] - base, 2 * kLeaf);
    if (t == 0) s.leafMid[l] = make_uint4(g.from.x + x0 + (x1 - x0) / 2u, g.from.y + y0 + (y1 - y0) / 2u, g.from.z + (static_cast<uint32_t>(zA) << 24) + (static_cast<uint32_t>(zB - zA + 1) << 23), 0u);
    int       lo[2] = { 0, 0 }, hi[2] = { 0, 0 }; // entries of the cell
#pragma unroll
    for (int k = 0; k < 2; ++k)
    {
        const int e = t + k * kLeaf;
        if (e >= many) continue;
        const int z = cellOf(base + e);
        lo[k] = below[z] - base, hi[k] = min(below[z + 1] - base, many);
        rec[e] = __ldg(s.cells + (lc.x * kZBins + z) * kCell + min(e - lo[k], kCell - 1));
    }
    __syncthreads();
    // Exact order by (z, id), which also decides on the atoms at the ends.
    const uint32_t z0 = static_cast<uint32_t>(zA) << 24, span[3] = { x1 - x0, y1 - y0, (static_cast<uint32_t>(zB - zA + 1) << 24) - 1u };
    const uint32_t fx = toByte(span[0]), fy = toByte(span[1]), fz = toByte(span[2]);
#pragma unroll
    for (int k = 0; k < 2; ++k)
    {
        const int e = t + k * kLeaf;
        if (e >= many) continue;
        const uint4 u = rec[e];
        int         r = lo[k] + base - from;
        for (int q = lo[k]; q < hi[k]; ++q)
        {
            const uint2 v = *reinterpret_cast<const uint2*>(&rec[q].z);
            r += v.x < u.z || (v.x == u.z && v.y < u.w) ? 1 : 0;
        }
        if (r >= 0 && r < n) at[r] = make_uint2(__umulhi(u.x - x0, fx) | __umulhi(u.y - y0, fy) << 8 | __umulhi(u.z - z0, fz) << 16, u.w);
    }
    __syncthreads();
    uint2 me    = at[t];
    float en[3] = { static_cast<float>(span[0]) * nm[0], static_cast<float>(span[1]) * nm[1], static_cast<float>(span[2]) * nm[2] };
    const float per[3] = { en[0] * 0.00390625f, en[1] * 0.00390625f, en[2] * 0.00390625f };
    int   sb = 0, se = n;
    if (n > 64) // the first cut is across z, in which the atoms are sorted
    {
        const int left = splitLeft(n);
        if (t < left) se = left;
        else sb = left;
        en[2] *= 0.5f;
    }
#pragma unroll 1
    for (int width = 64; width > 2; width >>= 1) // segments have at most `width` atoms
    {
        const bool wide = width > 16; // a segment may span several warps
        const int  m    = se - sb;
        const bool cuts = on && m > 2 && m > (width >> 1);
        if (!wide) // the segment starts at a multiple of `width`
        {
            const uint32_t v = (me.x & 0xffu) | (me.x & 0xff00u) << 2 | (me.x & 0xff0000u) << 4;
            uint32_t       top = kGuard3 | (on ? v : 0u), low = kGuard3 | (on ? kFull3 - v : 0u);
            for (int o = 1; o < width; o <<= 1) top = max3(top, __shfl_xor_sync(0xffffffffu, top, o)), low = max3(low, __shfl_xor_sync(0xffffffffu, low, o));
            const uint32_t e = (top & ~kGuard3) + (low & ~kGuard3); // extent + 255 in each field
            en[0] = static_cast<float>(static_cast<int>(e & 1023u) - 255) * per[0];
            en[1] = static_cast<float>(static_cast<int>((e >> 10) & 1023u) - 255) * per[1];
            en[2] = static_cast<float>(static_cast<int>(e >> 20) - 255) * per[2];
        }
        int ax = en[1] > en[0] ? 1 : 0;
        if (en[2] > fmaxf(en[0], en[1])) ax = 2;
        if (wide && cuts) en[ax] *= 0.5f;
        const uint32_t mine = on ? ((me.x >> (8 * ax)) & 255u) << 7 | static_cast<uint32_t>(t) : 0x7fffu; // unique
        reinterpret_cast<uint16_t*>(key)[t] = static_cast<uint16_t>(mine);
        if (wide) __syncthreads();
        else __syncwarp();
        int to = t;
        if (cuts)
        {
            // Rank: in each half of the difference, bit 15 stays set where the key is not above this one.
            const uint32_t both = mine * 0x10001u + 0x80008000u;
            uint32_t       sum  = 0u;
            for (int q = sb >> 2; q < (se + 3) >> 2; ++q)
            {
                const uint2 k = key[q];
                sum += (((both - k.x) >> 15) & 0x10001u) + (((both - k.y) >> 15) & 0x10001u);
            }
            to             = sb + static_cast<int>((sum & 0xffffu) + (sum >> 16)) - 1;
            const int left = splitLeft(m);
            if (t < sb + left) se = sb + left; // this thread goes on with the atom that lands on place t
            else sb += left;
        }
        if (on) at[to] = me;
        if (wide) __syncthreads();
        else __syncwarp();
        me = at[t];
    }
    uint2    eh    = make_uint2(0u, 0u);
    bool     other = false;
    if (on)
    {
        const int slot = s0 + t, id = min(static_cast<int>(me.y & ~kSpecial), g.n - 1);
        if (me.y & kSpecial) eh = __ldg(s.exclHdrOf + id), other = !isWater(static_cast<uint32_t>(__ldg(s.typeOf + id)), g.waterType);
        s.slotToOrig[slot] = id, s.origToSlot[id] = slot, s.exclHdr[slot] = eh;
    }
    const uint32_t ex = __ballot_sync(0xffffffffu, eh.y != 0u) >> (t & 16), ot = __ballot_sync(0xffffffffu, other) >> (t & 16);
    if ((t & 15) == 0) s.tileFlag[l * kLeafTile + (t >> 4)] = ((ex & 0xffffu) ? 1u : 0u) | ((ot & 0xffffu) ? 2u : 0u);
}

template<int = 0>
__global__ void nsExclKernel(const NsBuffers s)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < s.nExcl) s.exclSlot[i] = s.origToSlot[s.exclAtoms[i]];
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------------------
// boxKernel        boxes of the 16-bead tiles and of the leaves at the current positions.
// brickRowsKernel  one brick = one block. Block b takes brick order[b] and writes the b-th entry of all lists.
//   halo   leaves, tiles and beads within r_in of the brick's box. Local slots are final before any pair is tested:
//          own beads | shell (closer than 0.5 nm to the box) | P = pad, P + 1 = absent bead | empty | all other halo beads, which fill the
//          slots from the top down.
//   tiles  numbered without gaps and handed to the warps one after the other. Tile i becomes group i & 1 of consumer warp i >> 1: the
//          consumer's warps must fill up in order, else its four schedulers get unequal work.
//          cull    chunks of 16 slots against the tile's box, then their beads, into a queue of 8 columns: column = slot & 7, the
//                  16-byte shared-memory bank the consumer will read.
//          test    a lane takes the queue column (lane & 7), every second row, against the 8 beads of half a tile.
//          rows    header with near partners, rows of shared and rows of exclusive partners, popped from the result bits.
// The pair test is conservative: it never misses a pair within r_in and may add pairs within about 1e-5 nm beyond it.

constexpr int   kMostSlots  = 4032; // chunks have numbers of 8 bits
constexpr int   kQueueRows  = 80;   // rows of a tile's queue
constexpr int   kFullQueue  = kQueueRows - 3; // no more hits are stored from here on
constexpr int   kTestRows   = 64;   // rows that the result words can hold
constexpr int   kMostBlocks = 8;    // of the force kernel that may share a brick
constexpr int   kSpareRows  = 2 * kMostBlocks + 4; // behind the list words of the last group: the force kernel loads two rows ahead, and with a shared brick each block loads its own two
constexpr int   kPool       = 16;   // per atom: partners passed between the lanes of its cluster
constexpr int   kMostExclusive = 80; // rows of exclusive partners
constexpr int   kHaloTiles  = 400;
constexpr int   kHaloTurns  = 3072; // entries of the halo list that most bricks do with: three turns for the threads of the force kernel
constexpr int   kShortHalo  = 2048; // in smaller boxes two turns do. The force kernel asks for these at once and has to wait for a third one: 0.1 to 0.9 us (V100)
// A warp of the force kernel works off one or two groups. Where few warps have work the longest chain of rows decides, so up to so many groups of a brick have a warp each.
// More of them go in pairs: a few warps with two would keep the others waiting. That cost up to 10 % of the kernel at 33 to 41 groups (RTX 4000 SFF Ada and V100).
constexpr int   kAlone      = 24;
constexpr uint32_t kInPairs = 0x80u; // Tile::flags: the groups of this brick go in pairs. Here because the prune has no register left to keep it.
constexpr int   kNearLeaves = 1024;
constexpr float kOut        = 100.0f; // where empty slots are, in list units

// What a brick needs. For the third pass of the prune: slots, raw records and halo tiles. For the first two passes the slots, or more if the raw records or the
// halo list have less room; too many tiles count as one slot too many. halo: entries of the halo list in the first pass. rows: of the longest group. groups: tiles and the parts of tiles that had to be split;
// splits: how many of them there are beyond one for each tile. Without splits a brick never has more than its 64 groups.
struct Need
{
    int   slots, raw, tiles, early[2], halo, rows, groups, splits;
    float wide[3]; // half the width of the brick across the faces of the box, in fractions of their distance
};

struct Rows
{
    Tilt          tilt;
    const double* box;       // nm, device; only its FP32 digits count, because a checkpoint stores no more
    float         perBox;    // list units per U32 unit = float(box) * perBox; the list unit is just above r_in
    float         w1, w0;    // record.w = w1 |x|^2 + w0. Pair test: w_i + w_j + m2 (x_i x_j) = big (r^2 - limit), < 0 inside, <= -2 near
    float         m2;
    float         shell2;    // squared width of the shell
    int           nLeaf;
    int           slotStride, rawStride, haloStride; // see ShdNbList
    int           groupRows; // list rows a group can hold
    int           waterType;
    bool          fourth;    // the halo list gets the fourth words of the positions, not the slots
    const uint4*    p;
    const int*      order;    // [nBrick] the bricks in the order of the launch
    const int2*     leaf;     // (first slot, atoms)
    const uint4*    leafMid;  // origin of the offsets in a leaf
    uint3           from;     // where the sort has started: counted from there, no brick wraps
    const uint32_t* tileFlag; // 1 exclusions, 2 other atoms than water
    uint4 *         boxC, *leafC; // U32 centre; .w = first slot
    float4 *        boxH, *leafH; // half extents in list units; .w = atoms | tileFlag << 8
    uint4 *         leafLo, *leafSpan; // the same leaf in fractions: lower corner, width
    const uint2*    exclHdr;
    const int*      exclSlot;
    BrickDesc* desc;
    uint4*          center;
    int*            haloIdx;  // [nBrick * haloStride]
    int4*           meta;     // [nBrick * 32]
    uint32_t*       words;    // [(nBrick * 64 * groupRows + kSpareRows) * 64]; null in trials: the rows are counted and not written
    Report          say;
    float           spare;    // so much narrower than the frame allows does a brick have to be, in list units: 0 but in trials
    int             first;    // first pass of the prune: -1, 0 or 1
    Need*           need;     // [nBrick] trials: what the bricks need; null in a run
    long long*      clk;      // phase cycles summed over warps (only with ATLAS_CLK)
};

// Pair test and shell for lists of radius rin; everything that does not depend on the box.
// u = FP32 rounding unit, n = |x|^2 in list units. Errors, in units of big * u: coordinates 3 (n_i + n_j) + 6, records 6 (n_i + n_j) + 3,
// sum of the records n_i + n_j + 1, products n_i + n_j, their sums 4 (n_i + n_j) + 3. Together 15 (n_i + n_j) + 13; 18 and 20 are taken.
// In a tilted box a coordinate is a sum of up to three products, and its error up to 2.5 times as large.
inline void setRadius(Rows& k, double rin)
{
    const double unit = rin * (1.0 + 3.0e-6), u = 1.0 / 16777216.0, near = 0.5 / unit, more = k.tilt.xy != 0 || k.tilt.xz != 0 || k.tilt.yz != 0 ? 2.5 : 1.0;
    const double lim = (rin / unit) * (rin / unit) + 20.0 * more * u, big = 2.0 / (lim - near * near);
    k.perBox = static_cast<float>(1.0 / (4294967296.0 * unit));
    k.w1 = static_cast<float>(big * (1.0 - 18.0 * more * u)), k.w0 = static_cast<float>(-0.5 * big * lim), k.m2 = static_cast<float>(-2.0 * big);
    k.shell2 = static_cast<float>(near * near * (1.0 + 1.0e-5));
}

// Phase clock for profiling builds; compiles to nothing otherwise.
#ifdef ATLAS_CLK
#    define ATLAS_PHASE(q)                                  \
        {                                                   \
            const long long now_ = clock64();               \
            phase[q] += now_ - clk0;                        \
            clk0 = now_;                                    \
        }
#else
#    define ATLAS_PHASE(q)
#endif

#ifdef CUDA_ON_CPU // the tests without a GPU, one block at a time
alignas(256) inline float4 pruneMem[16384];
#else
extern __shared__ float4 pruneMem[];
#endif

struct WarpArea
{
    uint16_t front[2][8];         // pads for streams that have run dry
    uint16_t q[kQueueRows][8];    // candidates as offsets of their records, slot << 4; column = slot & 7
    uint8_t  chunk[256];          // chunks near the tile
};
constexpr uint32_t kAtRow0 = 32;
constexpr uint32_t kAtNear = kAtRow0 + 16 * kQueueRows;
constexpr uint32_t kAtPool = kAtRow0 + 16 * kTestRows; // place k of atom d at 32 k + 2 d, spaced like the rows of one parity
static_assert(sizeof(WarpArea) == 1568 && kAtPool + 32 * kPool == sizeof(WarpArea) && kMostSlots / 16 + 4 <= 256, "layout");
constexpr uint32_t kAtNearBox = 4 * kNearLeaves; // boxes of the own leaves; like the near leaves only until the queues are used
// The shared memory of a prune with T threads: 512, or 256 on cards that have less than 96 KB of it. The queues come first: one that overflows runs into the data
// behind it, but never out of the shared memory. The slots come last, as many as the card allows.
template<int T>
struct At
{
    static constexpr uint32_t boxA = T / 32 * sizeof(WarpArea); // chunk boxes: centre, half extent x (its sign: has other atoms than water)
    static constexpr uint32_t boxB = boxA + 256 * 16;           // half extents y, z
    static constexpr uint32_t tile = boxB + 256 * 8;            // own tiles: centre | first slot, atoms, flags; half extents
    static constexpr uint32_t tab  = tile + 64 * 32;            // halo tiles: first global slot | atoms taken | first local slots
    static constexpr uint32_t count = tab + 3 * kHaloTiles * 4;
    static constexpr uint32_t next = count + 2 * T / 32 * 4;    // next tile, rounds with parts | for o = 1 .. 15: tiles with a part from atom o on (64 bits)
    static constexpr uint32_t rec  = next + 16 * 8;             // float4 (x, y, z, w) per slot, and 16 pads; last mantissa bit of w: other atom than water
    static_assert(rec % 16 == 0 && kAtNearBox + 8 * 32 <= boxA, "layout");
};
constexpr int      rowThreadsFor(int bytes) { return bytes >= 96000 ? 512 : 256; }
constexpr uint32_t recordsAt(int threads) { return threads == 512 ? At<512>::rec : At<256>::rec; }
constexpr uint32_t rowShared(int slots, int threads) { return recordsAt(threads) + 16u * static_cast<uint32_t>(slots + 16); } // shared memory of a block
constexpr int      slotsFor(int bytes) // most slots of the prune for that much shared memory
{
    const int n = ((bytes - static_cast<int>(recordsAt(rowThreadsFor(bytes)))) / 16 - 16) & ~15;
    return n < kMostSlots ? n : kMostSlots;
}

template<typename T>
__device__ __forceinline__ T& sh(uint32_t off)
{
    return *reinterpret_cast<T*>(reinterpret_cast<char*>(pruneMem) + off);
}
// Highest set bit, -1 if there is none.
__device__ __forceinline__ int topBit(uint32_t x)
{
    int r;
    asm("bfind.u32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
__device__ __forceinline__ uint32_t bitAt(int n) { return __funnelshift_lc(0u, 1u, static_cast<uint32_t>(n)); } // 0 for n = -1
// Difference of two fractions, wrapped to the nearest image.
__device__ __forceinline__ float3 turns(const uint4& u, const uint4& c)
{
    return make_float3(__int2float_rn(static_cast<int>(u.x - c.x)), __int2float_rn(static_cast<int>(u.y - c.y)), __int2float_rn(static_cast<int>(u.z - c.z)));
}
// The box in list units: s = list units per unit of the fractions, which is 2^-32.
template<bool Tilted>
struct Frame
{
    float3 s;
    Tilt   t;
    __device__ __forceinline__ float3 at(const float3& f) const
    {
        if constexpr (Tilted) return make_float3((f.x + t.xy * f.y + t.xz * f.z) * s.x, (f.y + t.yz * f.z) * s.y, f.z * s.z);
        else return make_float3(f.x * s.x, f.y * s.y, f.z * s.z);
    }
    __device__ __forceinline__ float3 at(const uint4& u, const uint4& c) const { return at(turns(u, c)); }
    // The point r away from c.
    __device__ __forceinline__ uint4 from(const uint4& c, const float3& r) const
    {
        float        x = r.x * __frcp_rn(s.x), y = r.y * __frcp_rn(s.y);
        const float  z = r.z * __frcp_rn(s.z);
        if constexpr (Tilted) y = y - t.yz * z, x = x - t.xy * y - t.xz * z;
        const auto   whole = [](float v) __attribute__((always_inline)) { return static_cast<uint32_t>(__float2ll_rn(v)); };
        return make_uint4(c.x + whole(x), c.y + whole(y), c.z + whole(z), 0u);
    }
    // Half widths in fractions that a box with half extents h has at most.
    __device__ __forceinline__ float3 wide(const float3& h) const
    {
        const float x = h.x * __frcp_rn(s.x), y = h.y * __frcp_rn(s.y), z = h.z * __frcp_rn(s.z);
        if constexpr (Tilted) return make_float3(x + fabsf(t.xy) * y + fabsf(t.xy * t.yz - t.xz) * z, y + fabsf(t.yz) * z, z);
        else return make_float3(x, y, z);
    }
    // How far one list unit reaches across the faces, in fractions.
    __device__ __forceinline__ float3 reach() const
    {
        const float x = __frcp_rn(s.x), y = __frcp_rn(s.y), z = __frcp_rn(s.z);
        if constexpr (!Tilted) return make_float3(x, y, z);
        const float p = t.xy * y, q = (t.xy * t.yz - t.xz) * z, r = t.yz * z;
        return make_float3(sqrtf(x * x + p * p + q * q), sqrtf(y * y + r * r), z);
    }
};
template<bool Tilted>
__device__ __forceinline__ Frame<Tilted> frameOf(const Rows& k)
{
    return { make_float3(__fmul_rn(static_cast<float>(k.box[0]), k.perBox), __fmul_rn(static_cast<float>(k.box[1]), k.perBox), __fmul_rn(static_cast<float>(k.box[2]), k.perBox)), k.tilt };
}
constexpr float kHalfTurn = 2147483648.0f;
// Squared distance of a box with half extents h at r from the box H around the origin; everything beyond 1 counts as 1 or more.
__device__ __forceinline__ float farOff(const float3& r, const float3& H)
{
    const float dx = __saturatef(fabsf(r.x) - H.x), dy = __saturatef(fabsf(r.y) - H.y), dz = __saturatef(fabsf(r.z) - H.z);
    return __fmaf_rn(dz, dz, __fmaf_rn(dy, dy, __fmul_rn(dx, dx)));
}
__device__ __forceinline__ float3 sum3(const float3& a, const float4& b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ bool   within3(const float3& a, const float3& limit) { return fabsf(a.x) < limit.x && fabsf(a.y) < limit.y && fabsf(a.z) < limit.z; }
// Whether the box h around c can hold an atom closer than one list unit to the box H around C, whose half widths in fractions are W. In the frame of C every atom has
// the image that is nearest in fractions. If all of the box h lies in that frame, the distance of the two boxes tells. Else a part of it appears on the other side, and
// only the fractions tell: they never call a near atom far.
template<bool Tilted>
__device__ __forceinline__ bool touches(const Frame<Tilted>& f, const float3& R, const uint4& c, const float4& h, const uint4& C, const float3& H, const float3& W)
{
    const float3 d = turns(c, C), r = f.at(d);
    if constexpr (!Tilted) // the same question in list units
    {
        constexpr float half = 0.999999f * kHalfTurn;
        if (fabsf(r.x) + h.x < half * f.s.x && fabsf(r.y) + h.y < half * f.s.y && fabsf(r.z) + h.z < half * f.s.z) return farOff(r, sum3(H, h)) < 1.0f;
    }
    const float3 w = f.wide(make_float3(h.x, h.y, h.z));
    if constexpr (Tilted)
        if (fabsf(d.x) + w.x < kHalfTurn && fabsf(d.y) + w.y < kHalfTurn && fabsf(d.z) + w.z < kHalfTurn) return farOff(r, sum3(H, h)) < 1.0f;
    return fabsf(d.x) <= W.x + w.x + R.x && fabsf(d.y) <= W.y + w.y + R.y && fabsf(d.z) <= W.z + w.z + R.z;
}

template<bool Tilted>
__global__ void boxKernel(const Rows k)
{
    __shared__ float edge[kLeafTile][6];
    __shared__ int   turn[kLeafTile][6];
    const int        t = threadIdx.x, l = blockIdx.x, q = t >> 4;
    const int2       lf  = k.leaf[l];
    const int        cnt = min(max(lf.y - q * kTile, 0), kTile);
    // A leaf that reaches across an empty region can be longer than half the box. Offsets from one of its atoms, or sums of two offsets, would then
    // wrap; so all of them are taken from the middle of the leaf's range at the sort. hi - lo is unsigned and never more than the whole box. Even if
    // an offset wraps, in a leaf as long as the box, every atom has a periodic image between lo and hi, which is all that the tests of boxes need.
    const uint4      mid = __ldg(k.leafMid + l), u = __ldg(k.p + lf.x + (t < lf.y ? t : cnt ? q * kTile : 0)); // lanes without an atom repeat the first one
    const auto       f = frameOf<Tilted>(k);
    const float3     r = f.at(u, mid);
    int              lo[3] = { static_cast<int>(u.x - mid.x), static_cast<int>(u.y - mid.y), static_cast<int>(u.z - mid.z) }, hi[3] = { lo[0], lo[1], lo[2] };
    float            a[3] = { r.x, r.y, r.z }, b[3] = { r.x, r.y, r.z };
#pragma unroll
    for (int o = 1; o < 16; o <<= 1)
#pragma unroll
        for (int d = 0; d < 3; ++d)
        {
            lo[d] = min(lo[d], __shfl_xor_sync(0xffffffffu, lo[d], o)), hi[d] = max(hi[d], __shfl_xor_sync(0xffffffffu, hi[d], o));
            a[d] = fminf(a[d], __shfl_xor_sync(0xffffffffu, a[d], o)), b[d] = fmaxf(b[d], __shfl_xor_sync(0xffffffffu, b[d], o));
        }
    // Half extents are rounded up. The coordinates here and those of the middle seen from a brick are right to a few units in the last place of their distance.
    const auto put = [&](uint4* centre, float4* half, uint32_t first, uint32_t what) {
        const float far = fmaxf(fmaxf(fmaxf(fabsf(a[0]), fabsf(b[0])), fmaxf(fabsf(a[1]), fabsf(b[1]))), fmaxf(fabsf(a[2]), fabsf(b[2]))), more = 1.0e-6f * far + 1.0e-6f;
        uint4       c   = f.from(mid, make_float3(0.5f * (a[0] + b[0]), 0.5f * (a[1] + b[1]), 0.5f * (a[2] + b[2])));
        c.w     = first;
        *centre = c, *half = make_float4(0.5f * (b[0] - a[0]) + more, 0.5f * (b[1] - a[1]) + more, 0.5f * (b[2] - a[2]) + more, __uint_as_float(what));
    };
    if ((t & 15) == 0)
    {
        const int g = l * kLeafTile + q;
        put(k.boxC + g, k.boxH + g, static_cast<uint32_t>(lf.x + q * kTile), static_cast<uint32_t>(cnt) | (k.tileFlag[g] << 8));
#pragma unroll
        for (int d = 0; d < 3; ++d) edge[q][d] = a[d], edge[q][3 + d] = b[d], turn[q][d] = lo[d], turn[q][3 + d] = hi[d];
    }
    __syncthreads();
    if (t == 0)
    {
#pragma unroll
        for (int d = 0; d < 3; ++d)
            for (int e = 1; e < kLeafTile; ++e) a[d] = fminf(a[d], edge[e][d]), b[d] = fmaxf(b[d], edge[e][3 + d]), lo[d] = min(lo[d], turn[e][d]), hi[d] = max(hi[d], turn[e][3 + d]);
        put(k.leafC + l, k.leafH + l, static_cast<uint32_t>(lf.x), static_cast<uint32_t>(lf.y));
        const auto span = [](int x, int y) { return static_cast<uint32_t>(y) - static_cast<uint32_t>(x); };
        k.leafLo[l]   = make_uint4(mid.x + static_cast<uint32_t>(lo[0]), mid.y + static_cast<uint32_t>(lo[1]), mid.z + static_cast<uint32_t>(lo[2]), 0u);
        k.leafSpan[l] = make_uint4(span(lo[0], hi[0]), span(lo[1], hi[1]), span(lo[2], hi[2]), 0u);
    }
}

// Number per warp (all lanes agree on it) -> sum over the warps before this one; `total` = sum over all warps.
template<int T>
__device__ __forceinline__ uint32_t warpScan(uint32_t mine, uint32_t at, uint32_t& total)
{
    constexpr int kRowWarps = T / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh<uint32_t>(at + 4 * warp) = mine;
    __syncthreads();
    const uint32_t v      = sh<uint32_t>(at + 4 * (lane & (kRowWarps - 1)));
    uint32_t       before = (lane & (kRowWarps - 1)) < warp ? v : 0u;
    total                 = v;
#pragma unroll
    for (int o = 1; o < kRowWarps; o <<= 1) before += __shfl_xor_sync(0xffffffffu, before, o), total += __shfl_xor_sync(0xffffffffu, total, o);
    return before;
}

struct Brick
{
    int s0, nOwn, nTiles;
};
struct Tile
{
    int      i0, cnt;  // first local slot, atoms
    int      c0, n0;   // the first n0 chunks from c0 hold the tile; they open the queue
    int      len;      // rows of this lane's column
    uint32_t flags;
};
// Result words of a lane: word e covers queue column (lane & 7) ^ 4 (e & 1) and the rows of parity ((lane >> 3) & 1) ^ (e >> 1); bit r is
// the r-th row of that parity.

// Next entry of two words of one column: the rows of `w0` start at `at`, those of `w1` lie in between. Reads a pad when both are empty.
__device__ __forceinline__ uint32_t popEntry(uint32_t& w0, uint32_t& w1, uint32_t at, bool on = true)
{
    const bool     one = w0 != 0u;
    const uint32_t x   = on ? (one ? w0 : w1) : 0u;
    const int      n   = topBit(x);
    const uint32_t m   = bitAt(n);
    if (one) w0 ^= m;
    else w1 ^= m;
    return sh<uint16_t>((one ? at : at ^ 16u) + 32u * static_cast<uint32_t>(n));
}
// Partners of one atom in the order of the rows: first those from the pool, then the two words of the lane's own column.
struct Stream
{
    uint32_t w, at, w1, at1, w2;
};
__device__ __forceinline__ uint32_t nextOf(Stream& s)
{
    if (s.w == 0u) s.w = s.w1, s.at = s.at1, s.w1 = s.w2, s.at1 ^= 16u, s.w2 = 0u;
    const int n = topBit(s.w);
    s.w ^= bitAt(n);
    return sh<uint16_t>(s.at + 32u * static_cast<uint32_t>(n));
}

// Takes the bonded exclusions out of the result words. The four lanes of a cluster share those of its two atoms: each lane looks for the queue place of every fourth
// partner and tells the lane that has the partner's column. Entries come from the memory of the card two at a time, and the next two are requested ahead.
template<int T>
__device__ __forceinline__ void dropExclusions(const Rows& k, const Brick& b, const Tile& t, uint32_t area, uint32_t (&A)[4], uint32_t (&B)[4])
{
    constexpr uint32_t kAtTab = At<T>::tab, kNews = 1u << 10; // a message: bit of the word 0-4, word 5-6, second atom 7, lane of the cluster 8-9, and this bit
    constexpr int      kLoads = 2;
    const int          lane = threadIdx.x & 31, q4 = lane & 3, d0 = (lane >> 2) * 2;
    const uint32_t     row0 = area + kAtRow0;
    const uint2        none = make_uint2(0u, 0u), h0 = d0 < t.cnt ? __ldg(k.exclHdr + b.s0 + t.i0 + d0) : none, h1 = d0 + 1 < t.cnt ? __ldg(k.exclHdr + b.s0 + t.i0 + d0 + 1) : none;
    const int          n0 = static_cast<int>(h0.y), all = n0 + static_cast<int>(h1.y);
    int                ahead[kLoads];
    const auto         load = [&](int at) __attribute__((always_inline)) {
#pragma unroll
        for (int u = 0; u < kLoads; ++u)
        {
            const int e = at + 4 * u + q4;
            ahead[u] = e < all ? __ldg(k.exclSlot + (e < n0 ? static_cast<int>(h0.x) + e : static_cast<int>(h1.x) + e - n0)) : -1;
        }
    };
    load(0);
#pragma unroll 1
    for (int at = 0; __any_sync(0xffffffffu, at < all); at += 4 * kLoads)
    {
        int now[kLoads];
#pragma unroll
        for (int u = 0; u < kLoads; ++u) now[u] = ahead[u];
        load(at + 4 * kLoads);
        uint32_t say = 0u;
#pragma unroll 1
        for (int u = 0; u < kLoads; ++u)
        {
            const int ps   = u == 0 ? now[0] : now[1];
            int       want = -1;
            if (ps >= b.s0 && ps < b.s0 + b.nOwn) want = ps - b.s0;
            else if (ps >= 0)
            {
                int lo = 0, hi = b.nTiles; // last halo tile that starts at or before the partner
                while (hi - lo > 1)
                {
                    const int mid = (lo + hi) >> 1;
                    if (sh<int>(kAtTab + 4 * mid) <= ps) lo = mid;
                    else hi = mid;
                }
                const int o = ps - sh<int>(kAtTab + 4 * lo);
                if (o >= 0 && o < 16)
                {
                    const uint32_t m = sh<uint32_t>(kAtTab + 4 * (kHaloTiles + lo)), base = sh<uint32_t>(kAtTab + 4 * (2 * kHaloTiles + lo)), below = (1u << o) - 1u;
                    if ((m >> o) & 1u) want = static_cast<int>(base & 0xffffu) + __popc(m & below);
                    else if ((m >> (16 + o)) & 1u) want = static_cast<int>(base >> 16) - __popc((m >> 16) & below);
                }
            }
            const int len = __shfl_sync(0xffffffffu, t.len, want & 7), in = want - 16 * t.c0; // the first eight lanes know the lengths of the columns
            int       row = -1;
            if (want >= 0)
            {
                if (in >= 0 && in < 16 * t.n0) row = in >> 3;
                else // behind the tile's own chunks a column ascends
                {
                    const uint32_t col = row0 + 2 * (want & 7), key = static_cast<uint32_t>(want) << 4;
                    int            lo = 2 * t.n0, hi = len;
                    while (lo < hi)
                    {
                        const int mid = (lo + hi) >> 1;
                        if (sh<uint16_t>(col + 16 * mid) < key) lo = mid + 1;
                        else hi = mid;
                    }
                    if (lo < len && sh<uint16_t>(col + 16 * lo) == key) row = lo;
                }
            }
            if (row >= 0) // the lane q of the cluster with q = want & 3 has the partner's column, see `Tile`; its first atom is d0 + q / 2
            {
                const uint32_t word = ((want ^ lane) >> 2 & 1) | ((row ^ (lane >> 3)) & 1) << 1, second = (at + 4 * u + q4 >= n0 ? 1 : 0) ^ (want >> 1 & 1);
                say |= (static_cast<uint32_t>(row >> 1) | word << 5 | second << 7 | static_cast<uint32_t>(want & 3) << 8 | kNews) << (16 * u);
            }
        }
#pragma unroll
        for (int o = 0; o < 4; ++o)
        {
            const uint32_t y = o == 0 ? say : __shfl_xor_sync(0xffffffffu, say, o);
#pragma unroll
            for (int u = 0; u < kLoads; ++u)
            {
                const uint32_t m = y >> (16 * u), keep = ~(1u << (m & 31u)), place = m >> 5 & 7u;
                const bool     mine = (m >> 8 & 7u) == (kNews >> 8 | static_cast<uint32_t>(q4));
#pragma unroll
                for (uint32_t q = 0; q < 4; ++q)
                {
                    if (mine && place == q) A[q] &= keep;
                    if (mine && place == q + 4) B[q] &= keep;
                }
            }
        }
    }
}

// Rows of one group from its result words. A, B = partners of the lane's first and second atom, V = one of the two is near.
// `boundary` = row at which a second group starts and a first group ends. Returns the group code, `start` = its first row.
__device__ __forceinline__ int emitRows(const Rows& k, const Tile& t, uint32_t area, int pad, uint32_t (&A)[4], uint32_t (&B)[4], uint32_t (&V)[4], bool pure, bool second, size_t boundary,
                                        size_t& start, uint32_t& fail, int& most_)
{
    const int      lane = threadIdx.x & 31, q4 = lane & 3, dF = 2 * (lane >> 2) + (q4 >> 1), dG = dF ^ 1;
    const uint32_t own  = area + kAtRow0 + 16u * ((lane >> 3) & 1);
    const uint32_t col[2] = { own + 2u * (lane & 7), own + 2u * ((lane & 7) ^ 4) };
    const bool     noF = dF >= t.cnt, noG = dG >= t.cnt;
    // A cluster of one atom: all partners count as shared with the absent atom.
    if (t.cnt < 16)
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            if (noF) A[e] = B[e];
            if (noG) B[e] = A[e];
        }
    uint32_t S[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
    {
        const uint32_t a = A[e], b = B[e];
        S[e] = a & b, V[e] &= a & b, A[e] = a & ~b, B[e] = b & ~a;
    }
    // Header: two partners per lane that have raw records. Near ones first, then the shared one with the lowest slot.
    uint32_t nr[2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
    {
        uint32_t x = S[h + 2];
        int      id = h + 2;
        if (S[h] != 0u) x = S[h], id = h;
        x &= 0u - x;
        if (V[(h ^ 1) + 2] != 0u) x = V[(h ^ 1) + 2], id = (h ^ 1) + 2;
        if (V[h ^ 1] != 0u) x = V[h ^ 1], id = h ^ 1;
        if (V[h + 2] != 0u) x = V[h + 2], id = h + 2;
        if (V[h] != 0u) x = V[h], id = h;
        const int n = topBit(x);
        uint32_t  m = bitAt(n);
        nr[h]       = sh<uint16_t>(((id & 1 ? col[1] : col[0]) ^ (8u * (id & 2))) + 32u * static_cast<uint32_t>(n)); // not col[id & 1]: that would put col into local memory
        if (nr[h] >= static_cast<uint32_t>(k.rawStride) << 4) nr[h] = static_cast<uint32_t>(pad) << 4, m = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e)
            if (id == e) S[e] &= ~m, V[e] &= ~m;
    }
    // Rows of shared partners: 0 to 3, whatever costs least together with the rows of exclusive partners that remain. Lane q4 of a cluster
    // tries q4 rows; partners that do not fit count twice, as exclusive partners of both atoms.
    int sc[2], fc[2], gc[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) sc[s] = __popc(S[s]) + __popc(S[s + 2]), fc[s] = __popc(A[s]) + __popc(A[s + 2]), gc[s] = __popc(B[s]) + __popc(B[s + 2]);
    const int rot = q4 >= 2 ? 16 : 0; // lanes 2 and 3 hold the cluster's atoms in reverse order
    int       nS, nX;
    {
        // tot: all partners of either atom. inRows: the shared ones that r rows take, a byte for each r; at most 48. (Not those that are left: two beads at one
        // place share all their partners, and there can be more than 255.)
        const uint32_t both = static_cast<uint32_t>(sc[0] + sc[1]);
        uint32_t       inRows = 0u, tot = (static_cast<uint32_t>(fc[0] + fc[1]) + both) | ((static_cast<uint32_t>(gc[0] + gc[1]) + both) << 16);
#pragma unroll
        for (int r = 1; r < 4; ++r) inRows |= static_cast<uint32_t>(min(sc[0], 2 * r) + min(sc[1], 2 * r)) << (8 * r);
        tot = __funnelshift_l(tot, tot, rot);
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) inRows += __shfl_xor_sync(0xffffffffu, inRows, o), tot += __shfl_xor_sync(0xffffffffu, tot, o);
        int x = static_cast<int>(max(tot & 0xffffu, tot >> 16) - ((inRows >> (8 * q4)) & 0xffu) + 7u) >> 3;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) x = max(x, __shfl_xor_sync(0xffffffffu, x, o));
        int cost = ((4 * x + 7 * q4) << 16) | (x << 8) | q4;
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) cost = min(cost, __shfl_xor_sync(0xffffffffu, cost, o));
        nS = cost & 255, nX = (cost >> 8) & 255;
    }
#pragma unroll
    for (int s = 0; s < 2; ++s)
    {
        const int over = max(sc[s] - 2 * nS, 0);
        fc[s] = noF ? 0 : fc[s] + over, gc[s] = noG ? 0 : gc[s] + over;
    }
    // Rows of exclusive partners: each stream has one place per row for either atom. What a stream has too many goes through the atom's pool
    // to free places of the cluster's other streams.
    int        uF[2], uG[2], fF[2], fG[2];
    uint32_t   before, all;
    const auto most = [](int x, int limit) __attribute__((always_inline)) { return min(max(x, 0), limit); };
#pragma unroll 1
    for (;; ++nX)
    {
#pragma unroll
        for (int s = 0; s < 2; ++s) uF[s] = most(fc[s] - nX, kPool + 1), uG[s] = most(gc[s] - nX, kPool + 1), fF[s] = most(nX - fc[s], kPool), fG[s] = most(nX - gc[s], kPool);
        // Per atom: passed on (low byte) and free places (high byte); running sums over the lanes of the cluster. More than the pool holds never counts, so eight
        // streams stay below 256.
        all    = static_cast<uint32_t>((uF[0] + uF[1]) | ((fF[0] + fF[1]) << 8)) | (static_cast<uint32_t>((uG[0] + uG[1]) | ((fG[0] + fG[1]) << 8)) << 16);
        all    = __funnelshift_l(all, all, rot);
        before = 0u;
#pragma unroll
        for (int o = 1; o < 4; o <<= 1)
        {
            const uint32_t y = __shfl_xor_sync(0xffffffffu, all, o);
            if (lane & o) before += y;
            all += y;
        }
        // Everything that is passed on needs room in the pool and a free place.
        const auto stuck = [](uint32_t v) __attribute__((always_inline)) { return (v & 0xffu) > min(static_cast<uint32_t>(kPool), (v >> 8) & 0xffu); };
        if (!__any_sync(0xffffffffu, stuck(all) || stuck(all >> 16))) break;
    }
    before = __funnelshift_l(before, before, rot), all = __funnelshift_l(all, all, rot);
    const int  rows = 1 + nS + nX;
    const bool room = rows <= k.groupRows && nX <= kMostExclusive, write = room && k.words;
    if (!room) fail |= kFailList;
    most_ = max(most_, rows);
    if (lane == 0)
    {
        ATLAS_NOTE(kSeenRows, rows, 1);
        ATLAS_NOTE(kSeenExclusive, nX, 1);
    }
    // Without room nothing is written and the group gets code 0, which ends the row loop of its warp: the force kernel runs on these lists before
    // the engine reads the status. The start stays inside the words as well.
    start      = second || !room ? boundary : boundary - static_cast<size_t>(rows);
    uint2* out = reinterpret_cast<uint2*>(k.words) + (start * 32 + static_cast<size_t>(lane));

    const uint32_t absent = static_cast<uint32_t>(pad + 1);
    const uint32_t hF = noF ? absent : static_cast<uint32_t>(t.i0 + dF), hG = noG ? absent : static_cast<uint32_t>(t.i0 + dG);
    if (write) *out = make_uint2((hF | (hG << 16)) << 4, nr[0] | (nr[1] << 16));
    out += 32;
#pragma unroll 1
    for (int r = 0; r < nS; ++r)
    {
        const uint32_t e0 = popEntry(S[0], S[2], col[0]), e1 = popEntry(S[1], S[3], col[1]), e2 = popEntry(S[0], S[2], col[0]), e3 = popEntry(S[1], S[3], col[1]);
        if (write) *out = make_uint2(e0 | (e1 << 16), e2 | (e3 << 16));
        out += 32;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) A[e] = noF ? 0u : A[e] | S[e], B[e] = noG ? 0u : B[e] | S[e];

    const uint32_t poolF = area + kAtPool + 2u * dF, poolG = area + kAtPool + 2u * dG;
    {
        uint32_t oF = poolF + 32u * (before & 0xffu), oG = poolG + 32u * ((before >> 16) & 0xffu);
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll 1
            for (int q = 0; __any_sync(0xffffffffu, q < uF[s] || q < uG[s]); ++q)
            {
                const bool     f = q < uF[s], g = q < uG[s];
                const uint32_t eF = popEntry(A[s], A[s + 2], col[s], f), eG = popEntry(B[s], B[s + 2], col[s], g);
                if (f) sh<uint16_t>(oF) = static_cast<uint16_t>(eF), oF += 32u;
                if (g) sh<uint16_t>(oG) = static_cast<uint16_t>(eG), oG += 32u;
            }
    }
    __syncwarp();
    // Places k0 .. k0 + free - 1 of the atom's pool belong to this stream, as far as they are filled.
    auto open = [&](uint32_t w0, uint32_t w1, uint32_t at, uint32_t pool, int k0, int free, int n) __attribute__((always_inline)) {
        Stream     s;
        const bool one = w0 != 0u;
        s.w = (1u << min(k0 + free, n)) - (1u << min(k0, n)), s.at = pool;
        s.w1 = one ? w0 : w1, s.at1 = one ? at : at ^ 16u, s.w2 = one ? w1 : 0u;
        return s;
    };
    const int nF = static_cast<int>(all & 0xffu), nG = static_cast<int>((all >> 16) & 0xffu), kF = static_cast<int>((before >> 8) & 0xffu), kG = static_cast<int>(before >> 24);
    Stream    F0 = open(A[0], A[2], col[0], poolF, kF, fF[0], nF), F1 = open(A[1], A[3], col[1], poolF, kF + fF[0], fF[1], nF);
    Stream    G0 = open(B[0], B[2], col[0], poolG, kG, fG[0], nG), G1 = open(B[1], B[3], col[1], poolG, kG + fG[0], fG[1], nG);
#pragma unroll 1
    for (int r = 0; r < nX; ++r)
    {
        const uint32_t e0 = nextOf(F0), e1 = nextOf(G1), e2 = nextOf(F1), e3 = nextOf(G0);
        if (write) *out = make_uint2(e0 | (e1 << 16), e2 | (e3 << 16));
        out += 32;
    }
    __syncwarp();
    return room ? nS | nX << 8 | (pure ? 1 << 16 : 0) | 1 << 17 : 0; // bit 17: there is a group
}

template<int T, bool Tilted>
__global__ void __launch_bounds__(T) brickRowsKernel(const Rows k)
{
    constexpr int      kRowThreads = T, kRowWarps = T / 32, kOwnTurns = 1024 / T; // a brick has at most 1024 own atoms
    constexpr uint32_t kAtBoxA = At<T>::boxA, kAtBoxB = At<T>::boxB, kAtTile = At<T>::tile, kAtTab = At<T>::tab, kAtCount = At<T>::count, kAtNext = At<T>::next, kAtRec = At<T>::rec;
    const int      tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.x, own = __ldg(k.order + b), leaf0 = own * 8;
    const uint32_t lt  = (1u << lane) - 1u;
    const auto     f   = frameOf<Tilted>(k);
    const float3   R   = f.reach(); // the inner radius across the faces, in fractions like W, safe and reach
#ifdef ATLAS_CLK
    long long phase[16] = {}, clk0 = clock64();
#endif
    uint32_t fail = 0u;
    // ---- Own box and centre from the leaf boxes; tiles are numbered through the leaves.
    // In the frame of the centre nothing is periodic any more. That is right on an axis if one of two things holds there; anything else is reported.
    // Either W + R < 1/2, W being half the width of the brick across the faces: an image within r_in of an own atom is then closer to the centre than half a box, so it
    // is the one that the frame has. (ORION has the proof and a brute-force test.) Or all own and all halo atoms are closer to the centre than `safe` = (1 - R) / 2:
    // then no two of them can be near each other through another image.
    const float3 safe = make_float3(kHalfTurn - 0.50001f * R.x, kHalfTurn - 0.50001f * R.y, kHalfTurn - 0.50001f * R.z);
    int    s0, nOwn, nGroups, leafTiles, tilesBefore = 0;
    uint4  cen;
    float3 H, W, reach; // half widths of the brick in list units and in fractions; reach: how far from the centre a halo atom may be
    {
        // The leaves are put together from the middle of all that they were cut from, for the same reason as the atoms of a leaf in boxKernel: a brick at the end of
        // a strip reaches across an empty region, and a leaf beyond it can be more than half a box away from the first one.
        const uint4  c = __ldg(k.leafC + leaf0 + (lane & 7)), cut = __ldg(k.leafMid + leaf0 + (lane & 7));
        const float4 q = __ldg(k.leafH + leaf0 + (lane & 7));
        const int    n = static_cast<int>(__float_as_uint(q.w));
        const uint32_t s[3] = { cut.x - k.from.x, cut.y - k.from.y, cut.z - k.from.z };
        uint32_t     least[3] = { n ? s[0] : ~0u, n ? s[1] : ~0u, n ? s[2] : ~0u }, most[3] = { n ? s[0] : 0u, n ? s[1] : 0u, n ? s[2] : 0u };
#pragma unroll
        for (int o = 1; o < 8; o <<= 1)
#pragma unroll
            for (int d = 0; d < 3; ++d) least[d] = min(least[d], __shfl_xor_sync(0xffffffffu, least[d], o)), most[d] = max(most[d], __shfl_xor_sync(0xffffffffu, most[d], o));
        const uint4  mid = make_uint4(k.from.x + least[0] + (most[0] - least[0]) / 2u, k.from.y + least[1] + (most[1] - least[1]) / 2u, k.from.z + least[2] + (most[2] - least[2]) / 2u, 0u);
        const float3 far = turns(cut, mid), moved = turns(c, cut), r = f.at(make_float3(far.x + moved.x, far.y + moved.y, far.z + moved.z));
        float        lo[3] = { r.x - q.x, r.y - q.y, r.z - q.z }, hi[3] = { r.x + q.x, r.y + q.y, r.z + q.z };
        leafTiles = (n + 15) >> 4;
        int sum   = n | (leafTiles << 16);
#pragma unroll
        for (int d = 0; d < 3; ++d)
            if (n == 0) lo[d] = 1e9f, hi[d] = -1e9f;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1)
        {
#pragma unroll
            for (int d = 0; d < 3; ++d) lo[d] = fminf(lo[d], __shfl_xor_sync(0xffffffffu, lo[d], o)), hi[d] = fmaxf(hi[d], __shfl_xor_sync(0xffffffffu, hi[d], o));
            const int y = __shfl_xor_sync(0xffffffffu, sum, o);
            if (lane & o) tilesBefore += y >> 16;
            sum += y;
        }
        s0 = static_cast<int>(__shfl_sync(0xffffffffu, c.w, 0)), nOwn = sum & 0xffff, nGroups = sum >> 16;
        cen = f.from(mid, make_float3(0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]), 0.5f * (lo[2] + hi[2])));
        H   = make_float3(0.5f * (hi[0] - lo[0]) + 3e-6f, 0.5f * (hi[1] - lo[1]) + 3e-6f, 0.5f * (hi[2] - lo[2]) + 3e-6f);
        const uint4 a = __ldg(k.leafLo + leaf0 + (lane & 7)), b = __ldg(k.leafSpan + leaf0 + (lane & 7));
        if constexpr (Tilted)
        {
            // The frame counts fractions, so its centre has to be the middle of the brick in fractions. In a rectangular box that is the middle in nm as well.
            const float3 low = turns(a, cut);
            float        v[3] = { low.x + far.x, low.y + far.y, low.z + far.z }, w[3] = { v[0] + static_cast<float>(b.x), v[1] + static_cast<float>(b.y), v[2] + static_cast<float>(b.z) };
#pragma unroll
            for (int d = 0; d < 3; ++d)
                if (n == 0) v[d] = 1e30f, w[d] = -1e30f;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1)
#pragma unroll
                for (int d = 0; d < 3; ++d) v[d] = fminf(v[d], __shfl_xor_sync(0xffffffffu, v[d], o)), w[d] = fmaxf(w[d], __shfl_xor_sync(0xffffffffu, w[d], o));
            const float3 middle = make_float3(0.5f * (v[0] + w[0]), 0.5f * (v[1] + w[1]), 0.5f * (v[2] + w[2])), p = f.at(middle);
            const auto   whole  = [](float u) __attribute__((always_inline)) { return static_cast<uint32_t>(__float2ll_rn(u)); };
            cen = make_uint4(mid.x + whole(middle.x), mid.y + whole(middle.y), mid.z + whole(middle.z), 0u);
            H   = make_float3(fmaxf(hi[0] - p.x, p.x - lo[0]) + 3e-6f, fmaxf(hi[1] - p.y, p.y - lo[1]) + 3e-6f, fmaxf(hi[2] - p.z, p.z - lo[2]) + 3e-6f);
        }
        const float3 x = turns(a, cen);
        const auto   ends = [n](float from, uint32_t span) { return n ? fmaxf(-from, from + static_cast<float>(span)) : 0.0f; };
        W = make_float3(ends(x.x, b.x), ends(x.y, b.y), ends(x.z, b.z));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) W = make_float3(fmaxf(W.x, __shfl_xor_sync(0xffffffffu, W.x, o)), fmaxf(W.y, __shfl_xor_sync(0xffffffffu, W.y, o)), fmaxf(W.z, __shfl_xor_sync(0xffffffffu, W.z, o)));
        W = make_float3(W.x * 1.000001f, W.y * 1.000001f, W.z * 1.000001f);
        const float half = 0.5f + k.spare;
        const bool  wx = !(W.x < safe.x - half * R.x), wy = !(W.y < safe.y - half * R.y), wz = !(W.z < safe.z - half * R.z), wrap = wx || wy || wz; // the halo reaches half a box from the centre
        reach = make_float3(wx ? safe.x : 1e30f, wy ? safe.y : 1e30f, wz ? safe.z : 1e30f);
        if (tid < 8)
        {
            // There offsets of halo atoms may have wrapped, away from the leaf they are near. So a leaf counts with the extent of the brick, whose far side
            // then finds them, and they are reported.
            const float3 m = f.at(c, cen);
            sh<float4>(kAtNearBox + 32 * tid)      = !n ? make_float4(kOut, kOut, kOut, 0.0f) : wrap ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : make_float4(m.x, m.y, m.z, 0.0f);
            sh<float4>(kAtNearBox + 32 * tid + 16) = wrap ? make_float4(H.x, H.y, H.z, 0.0f) : make_float4(q.x + 3e-6f, q.y + 3e-6f, q.z + 3e-6f, 0.0f);
        }
    }
    auto put = [&](int at, const float3& r, uint32_t type) __attribute__((always_inline)) {
        const float    n = __fmaf_rn(r.z, r.z, __fmaf_rn(r.y, r.y, __fmul_rn(r.x, r.x)));
        const uint32_t w = __float_as_uint(__fmaf_rn(n, k.w1, k.w0));
        sh<float4>(kAtRec + 16 * at) = make_float4(r.x, r.y, r.z, __uint_as_float((w & ~1u) | (isWater(type, k.waterType) ? 0u : 1u)));
    };
    // Third pass: squared distance of two atoms. Its error stays below 3e-5 as long as a brick with its halo is less than 20 list units long.
    constexpr float kReallyNear = 1.0001f;
    auto            apart       = [](const float3& r, const float4& a) __attribute__((always_inline)) {
        const float dx = r.x - a.x, dy = r.y - a.y, dz = r.z - a.z;
        return __fmaf_rn(dz, dz, __fmaf_rn(dy, dy, __fmul_rn(dx, dx)));
    };
    ATLAS_PHASE(0)

    // ---- Leaves near the box, ascending.
    int nNb = 0, scans = 0; // near leaves are kept where the queues will be
    for (int from = 0; from < k.nLeaf; from += 4 * kRowThreads)
    {
        const int per = min(4, (k.nLeaf - from + kRowThreads - 1) / kRowThreads);
        uint32_t  in = 0u; // a bit for each of the four: arrays of bool can end up in local memory
        int       at[4], n = 0;
        uint4     c[4];
        float4    h[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            const int  q   = from + (warp * per + u) * 32 + lane;
            const bool one = u < per && q < k.nLeaf && (q >> 3) != own;
            c[u] = __ldg(k.leafC + (one ? q : 0)), h[u] = __ldg(k.leafH + (one ? q : 0)), in |= static_cast<uint32_t>(one) << u;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            const bool     one = ((in >> u) & 1u) != 0u && __float_as_uint(h[u].w) != 0u && touches(f, R, c[u], h[u], cen, H, W);
            const uint32_t bal = __ballot_sync(0xffffffffu, one);
            if (!one) in &= ~(1u << u);
            at[u] = n + __popc(bal & lt);
            n += __popc(bal);
        }
        uint32_t  tot;
        const int before = nNb + static_cast<int>(warpScan<T>(static_cast<uint32_t>(n), kAtCount + (scans++ & 1) * 4 * kRowWarps, tot));
#pragma unroll
        for (int u = 0; u < 4; ++u)
            if (((in >> u) & 1u) != 0u && before + at[u] < kNearLeaves) sh<int>(4 * (before + at[u])) = from + (warp * per + u) * 32 + lane;
        nNb += static_cast<int>(tot);
    }
    if (tid == 0) ATLAS_NOTE(kSeenNear, nNb, 8);
    if (nNb > kNearLeaves)
    {
        fail |= kFailHalo;
        nNb = kNearLeaves;
    }
    __syncthreads();
    ATLAS_PHASE(1)

    // A halo that does not fit, or has too many tiles, is taken once more, then close to the eight leaf boxes instead of the brick's box: an atom
    // that has moved far widens one leaf, not a side of the brick. That halo is 3 to 10 % smaller, but takes longer to find. If it does not fit either,
    // the third pass takes only atoms that are near an own atom, the fewest that the rows can do with, and only their tiles. It may use the whole halo list.
    // That takes a good part of a millisecond and is rare. Trials take all three passes. If the first one mostly does not fit, a run starts with the second. Where nearly
    // all halos are short it starts with pass -1, which is the first one with less room in the halo list.
    int*         hOut = k.haloIdx + static_cast<size_t>(b) * k.haloStride;
    int          nTl, pad, low, top; // pad = first slot behind the shell; far atoms: [low, top)
#pragma unroll 1
    for (int pass = k.need ? 0 : k.first;; ++pass)
    {
        const bool tight = pass > 0;
        top              = min(k.slotStride, (min(k.haloStride, pass < 0 ? kShortHalo : pass < 2 ? kHaloTurns : kMostSlots) + nOwn) & ~15);
        // ---- Their tiles near the box; own atoms and own tile boxes come with the same round trip.
        nTl = 0;
        {
            const int    last = max(nOwn, 1) - 1, mine = (leaf0 + (tid & 7)) * 8 + ((tid >> 3) & 7);
            uint4        o[kOwnTurns];
#pragma unroll
            for (int u = 0; u < kOwnTurns; ++u) o[u] = __ldg(k.p + s0 + min(tid + u * kRowThreads, last));
            const uint4  ownC = __ldg(k.boxC + mine);
            const float4 ownH = __ldg(k.boxH + mine);
            auto         putOwn = [&]() __attribute__((always_inline)) {
#pragma unroll
                for (int u = 0; u < kOwnTurns; ++u)
                    if (tid + u * kRowThreads < nOwn) put(tid + u * kRowThreads, f.at(o[u], cen), o[u].w);
            };
            if (pass == 2)
            {
                putOwn();
                __syncthreads();
            }
            for (int from = 0; from < nNb * 8; from += 4 * kRowThreads)
            {
                const int per = min(4, (nNb * 8 - from + kRowThreads - 1) / kRowThreads);
                uint32_t  in = 0u;
                int       at[4], n = 0;
                uint4     c[4];
                float4    h[4];
#pragma unroll
                for (int u = 0; u < 4; ++u)
                {
                    const int  q   = from + (warp * per + u) * 32 + lane;
                    const bool one = u < per && q < nNb * 8;
                    const int  g   = one ? sh<int>(4 * (q >> 3)) * 8 + (q & 7) : 0;
                    c[u] = __ldg(k.boxC + g), h[u] = __ldg(k.boxH + g), in |= static_cast<uint32_t>(one) << u;
                }
                // Each leaf from its own centre: seen from the brick's, the centre of a tile can lie beyond half the box, on the wrong side.
                uint32_t close = tight ? 0u : 15u;
#pragma unroll 1
                for (int l = 0; tight && l < (pass == 2 ? 64 : 8); ++l)
                {
                    const uint4  lc = __ldg(pass == 2 ? k.boxC + leaf0 * 8 + l : k.leafC + leaf0 + l); // the third pass takes the boxes of the own tiles
                    const float4 lh = __ldg(pass == 2 ? k.boxH + leaf0 * 8 + l : k.leafH + leaf0 + l);
                    const float3 near = make_float3(lh.x + 3e-6f, lh.y + 3e-6f, lh.z + 3e-6f), wide = f.wide(near);
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        if (((close >> u) & 1u) == 0u && (__float_as_uint(lh.w) & 0xffu) != 0u && touches(f, R, c[u], h[u], lc, near, wide)) close |= 1u << u;
                }
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    if (!(((in & close) >> u) & 1u) || (__float_as_uint(h[u].w) & 0xffu) == 0u || !touches(f, R, c[u], h[u], cen, H, W)) in &= ~(1u << u);
                if (pass == 2)
                {
                    uint32_t hit = 0u;
#pragma unroll 1
                    for (int a = 0; a < kTile; ++a)
                    {
                        float3   r[4];
                        uint32_t open = 0u; // whether this atom can decide about its tile
#pragma unroll
                        for (int u = 0; u < 4; ++u)
                        {
                            const bool   one = (((in & ~hit) >> u) & 1u) != 0u && a < static_cast<int>(__float_as_uint(h[u].w) & 0xffu);
                            const float3 v   = one ? turns(__ldg(k.p + c[u].w + a), cen) : make_float3(0.0f, 0.0f, 0.0f);
                            r[u]             = one ? f.at(v) : make_float3(kOut, kOut, kOut);
                            if (one && !within3(v, reach)) hit |= 1u << u; // may have wrapped, see below
                            else if (one && farOff(r[u], H) < 1.0f) open |= 1u << u;
                        }
#pragma unroll 1
                        for (int i = 0; open && i < nOwn; ++i)
                        {
                            const float4 o = sh<float4>(kAtRec + 16 * i);
#pragma unroll
                            for (int u = 0; u < 4; ++u)
                                if (((open >> u) & 1u) != 0u && apart(r[u], o) < kReallyNear) hit |= 1u << u, open &= ~(1u << u);
                        }
                    }
                    in &= hit;
                }
#pragma unroll
                for (int u = 0; u < 4; ++u)
                {
                    const uint32_t bal = __ballot_sync(0xffffffffu, ((in >> u) & 1u) != 0u);
                    at[u]              = n + __popc(bal & lt);
                    n += __popc(bal);
                }
                uint32_t  tot;
                const int before = nTl + static_cast<int>(warpScan<T>(static_cast<uint32_t>(n), kAtCount + (scans++ & 1) * 4 * kRowWarps, tot));
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    if (((in >> u) & 1u) != 0u && before + at[u] < kHaloTiles)
                        sh<int>(kAtTab + 4 * (before + at[u])) = static_cast<int>(c[u].w), sh<uint32_t>(kAtTab + 4 * (kHaloTiles + before + at[u])) = __float_as_uint(h[u].w) & 0xffu;
                nTl += static_cast<int>(tot);
            }
            if (pass < 2) putOwn();
            if (tid < 64 && (tid >> 3) < leafTiles)
            {
                const uint32_t what = __float_as_uint(ownH.w) | (nGroups > kAlone ? kInPairs << 8 : 0u), i0 = static_cast<uint32_t>(min(static_cast<int>(ownC.w) - s0, last)), at = kAtTile + 32 * (tilesBefore + (tid >> 3));
                const float3   r = f.at(ownC, cen);
                sh<float4>(at)      = make_float4(r.x, r.y, r.z, __uint_as_float(i0 | (what << 16)));
                sh<float4>(at + 16) = make_float4(ownH.x + 2e-6f, ownH.y + 2e-6f, ownH.z + 2e-6f, 0.0f);
            }
        }
        if (tid == 0) ATLAS_NOTE(kSeenTiles, nTl, 2);
        __syncthreads();
        if (tid == 0 && k.need && pass < 2) k.need[b].early[pass] = k.slotStride + 1;
        if (tid == 0 && k.need && pass == 0) k.need[b].halo = kMostSlots;
        if (nTl > kHaloTiles)
        {
            if (pass < 2) continue;
            fail |= kFailHalo;
            nTl = kHaloTiles;
        }
        ATLAS_PHASE(2)

        // ---- Halo atoms. A warp takes consecutive tiles, so one sum over the warps numbers a whole batch.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        constexpr int kBatch = T == 512 ? 4 : 8; // Volta's compiler would put some of them into local memory
#else
        constexpr int kBatch = 8; // rounds of 32 atoms per warp
#endif
        int           nShell = 0, nFar = 0;
        for (int from = 0; from < nTl; from += 2 * kRowWarps * kBatch)
        {
            const int per = min(kBatch, (nTl - from + 2 * kRowWarps - 1) / (2 * kRowWarps));
            int       gs[kBatch];
            uint4     u4[kBatch];
            float3    r3[kBatch];
            float     d2[kBatch];
            uint32_t  bs[kBatch], bf[kBatch], mine = 0u, framed = 0u, tot; // framed: a bit for each atom that is closer than `reach`
#pragma unroll
            for (int u = 0; u < kBatch; ++u)
            {
                const int t = from + (warp * per + u) * 2 + (lane >> 4);
                gs[u]       = -1;
                if (u < per && t < nTl && (lane & 15) < static_cast<int>(sh<uint32_t>(kAtTab + 4 * (kHaloTiles + t)))) gs[u] = sh<int>(kAtTab + 4 * t) + (lane & 15);
                u4[u] = make_uint4(0u, 0u, 0u, 0u);
                if (gs[u] >= 0) u4[u] = __ldg(k.p + gs[u]);
            }
#pragma unroll
            for (int u = 0; u < kBatch; ++u)
            {
                const float3 v = turns(u4[u], cen);
                r3[u] = f.at(v), d2[u] = tight ? 2.0f : farOff(r3[u], H);
                if (within3(v, reach)) framed |= 1u << u;
            }
#pragma unroll 1
            for (int l = 0; tight && l < 8; ++l)
            {
                const float4 c = sh<float4>(kAtNearBox + 32 * l), h = sh<float4>(kAtNearBox + 32 * l + 16);
#pragma unroll
                for (int u = 0; u < kBatch; ++u) d2[u] = fminf(d2[u], farOff(make_float3(r3[u].x - c.x, r3[u].y - c.y, r3[u].z - c.z), make_float3(h.x, h.y, h.z)));
            }
            if (pass == 2)
            {
                float e2[kBatch]; // squared distance to the nearest own atom, or to one that makes it an atom of the shell
                bool  any = false;
#pragma unroll
                for (int u = 0; u < kBatch; ++u) e2[u] = gs[u] >= 0 && d2[u] < 1.0f ? 1e9f : 0.0f, any = any || e2[u] > 0.0f;
#pragma unroll 1
                for (int i = 0; any && i < nOwn; ++i)
                {
                    const float4 a = sh<float4>(kAtRec + 16 * i);
                    any            = false;
#pragma unroll
                    for (int u = 0; u < kBatch; ++u) e2[u] = fminf(e2[u], apart(r3[u], a)), any = any || e2[u] >= k.shell2;
                }
#pragma unroll
                for (int u = 0; u < kBatch; ++u) // an offset beyond `reach` may have wrapped: such an atom stays, to be reported
                    if ((framed >> u) & 1u) d2[u] = fmaxf(d2[u], e2[u] - (kReallyNear - 1.0f));
            }
#pragma unroll
            for (int u = 0; u < kBatch; ++u)
            {
                const float d = gs[u] >= 0 ? d2[u] : 2.0f;
                bs[u] = __ballot_sync(0xffffffffu, d < k.shell2), bf[u] = __ballot_sync(0xffffffffu, d < 1.0f) & ~bs[u];
                mine += static_cast<uint32_t>(__popc(bs[u])) | (static_cast<uint32_t>(__popc(bf[u])) << 16);
            }
            uint32_t at = warpScan<T>(mine, kAtCount + (scans++ & 1) * 4 * kRowWarps, tot);
            int      aS = nOwn + nShell + static_cast<int>(at & 0xffffu), aF = top - 1 - nFar - static_cast<int>(at >> 16);
#pragma unroll
            for (int u = 0; u < kBatch; ++u)
            {
                const bool shell = (bs[u] >> lane) & 1u, far = (bf[u] >> lane) & 1u;
                const int  slot = shell ? aS + __popc(bs[u] & lt) : aF - __popc(bf[u] & lt);
                if ((shell || far) && !((framed >> u) & 1u)) fail |= kFailFrame;
                if ((shell && slot < k.rawStride - 2) || (far && slot > nOwn))
                {
                    put(slot, r3[u], u4[u].w);
                    hOut[slot - nOwn] = k.fourth ? static_cast<int>(u4[u].w) : gs[u];
                }
                const int t = from + (warp * per + u) * 2 + (lane >> 4);
                if ((lane & 15) == 0 && u < per && t < nTl)
                {
                    const uint32_t ms = (bs[u] >> lane) & 0xffffu, mf = (bf[u] >> lane) & 0xffffu;
                    sh<uint32_t>(kAtTab + 4 * (kHaloTiles + t))     = ms | (mf << 16);
                    sh<uint32_t>(kAtTab + 4 * (2 * kHaloTiles + t)) = static_cast<uint32_t>(aS + __popc(bs[u] & lt)) | (static_cast<uint32_t>(aF - __popc(bf[u] & lt)) << 16);
                }
                aS += __popc(bs[u]), aF -= __popc(bf[u]);
            }
            nShell += static_cast<int>(tot & 0xffffu), nFar += static_cast<int>(tot >> 16);
        }
        pad = nOwn + nShell, low = top - nFar;
        if (tid == 0 && k.need && pass < 2) k.need[b].early[pass] = k.slotStride - (min(low, k.rawStride) - (pad + 2));
        if (tid == 0 && k.need && pass == 0) k.need[b].halo = pad + 2 - nOwn + nFar;
        if (pass == 2 || (!k.need && pad + 2 <= k.rawStride && low >= pad + 2)) break;
        if (tid == 0) ATLAS_NOTE(kSeenTight, (pad + 2 + nFar) / 16, 1);
        fail &= ~kFailFrame; // the next pass finds all atoms that count, and tests them again
        __syncthreads();
    }
    if (!(W.x < safe.x && W.y < safe.y && W.z < safe.z)) fail |= kFailFrame; // the box holds all own atoms and, below `safe`, all boxes of own tiles
    const int slotsUsed = pad + 2 + top - low;
    if (tid == 0 && k.need)
    {
        k.need[b].slots = slotsUsed, k.need[b].raw = pad + 2, k.need[b].tiles = nTl, k.need[b].rows = 0;
        k.need[b].wide[0] = W.x * 0x1p-32f, k.need[b].wide[1] = W.y * 0x1p-32f, k.need[b].wide[2] = W.z * 0x1p-32f;
    }
    if (tid == 0)
    {
        ATLAS_NOTE(kSeenSlots, pad + 2 + top - low, 16);
        ATLAS_NOTE(kSeenRaw, pad + 2, 16);
    }
    if (pad + 2 > k.rawStride || low < pad + 2)
    {
        fail |= kFailHalo;
        pad = min(pad, k.rawStride - 2), low = max(low, pad + 2);
    }
    // Empty slots: far away here, -1 in the halo list.
    const float3   out3 = make_float3(kOut, kOut, kOut);
    const uint32_t wt   = static_cast<uint32_t>(k.waterType);
    if (tid < 16) put(k.slotStride + tid, out3, wt);
    for (int i = pad + tid; i < min((pad & ~15) + 32, low); i += kRowThreads) put(i, out3, wt);
    for (int i = (low & ~15) + tid; i < low; i += kRowThreads)
        if (i >= pad) put(i, out3, wt);
    for (int i = pad + tid; i < low; i += kRowThreads) hOut[i - nOwn] = -1;
    for (int i = top - nOwn + tid; i < k.haloStride; i += kRowThreads) hOut[i] = -1;
    if (tid < 32 && (nGroups > kAlone ? 2 * tid + 1 : tid + 32) >= nGroups) k.meta[b * 32 + tid] = make_int4(0, 0, 0, 0);
    if (tid < 16) sh<unsigned long long>(kAtNext + 8 * tid) = tid == 0 ? static_cast<unsigned long long>(kRowWarps) : 0ull;
    if (tid == 0)
    {
        k.desc[b]   = BrickDesc{ s0, nOwn, b * k.haloStride, top, b * 32, nGroups, { 0, 0 } };
        k.center[b] = make_uint4(cen.x, cen.y, cen.z, static_cast<uint32_t>(pad));
    }
    __syncthreads();
    ATLAS_PHASE(3)

    // ---- Boxes of the chunks of 16 slots, numbered without the gap between shell and far atoms.
    const int nLow = (pad + 15) >> 4, up = max(low >> 4, nLow), gap = up - nLow, nCh = nLow + (top >> 4) - up;
#pragma unroll 1
    for (int turn = 0; turn < nCh; turn += kRowThreads / 2) // two threads each; there are never more than 256 chunks
    {
        const int q     = turn + (tid >> 1), first = ((q < nLow ? q : q + gap) << 4) + (tid & 1) * 8;
        float3    lo    = make_float3(1e9f, 1e9f, 1e9f), hi = make_float3(-1e9f, -1e9f, -1e9f);
        uint32_t  other = 0u;
#pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            const int    i  = first + ((r + lane) & 7); // eight neighbouring lanes read eight banks
            const bool   in = q < nCh && (i < pad || (i >= low && i < top));
            const float4 a  = sh<float4>(kAtRec + 16 * (in ? i : k.slotStride));
            if (in) lo = make_float3(fminf(lo.x, a.x), fminf(lo.y, a.y), fminf(lo.z, a.z)), hi = make_float3(fmaxf(hi.x, a.x), fmaxf(hi.y, a.y), fmaxf(hi.z, a.z)), other |= __float_as_uint(a.w);
        }
        lo = make_float3(fminf(lo.x, __shfl_xor_sync(0xffffffffu, lo.x, 1)), fminf(lo.y, __shfl_xor_sync(0xffffffffu, lo.y, 1)), fminf(lo.z, __shfl_xor_sync(0xffffffffu, lo.z, 1)));
        hi = make_float3(fmaxf(hi.x, __shfl_xor_sync(0xffffffffu, hi.x, 1)), fmaxf(hi.y, __shfl_xor_sync(0xffffffffu, hi.y, 1)), fmaxf(hi.z, __shfl_xor_sync(0xffffffffu, hi.z, 1)));
        other |= __shfl_xor_sync(0xffffffffu, other, 1);
        if ((tid & 1) == 0)
        {
            const bool  ok = lo.x <= hi.x;
            const float hx = 0.5f * (hi.x - lo.x) + 1e-6f;
            sh<float4>(kAtBoxA + 16 * q) = ok ? make_float4(0.5f * (lo.x + hi.x), 0.5f * (lo.y + hi.y), 0.5f * (lo.z + hi.z), (other & 1u) ? -hx : hx) : make_float4(kOut, kOut, kOut, 0.0f);
            sh<float2>(kAtBoxB + 8 * q)  = ok ? make_float2(0.5f * (hi.y - lo.y) + 1e-6f, 0.5f * (hi.z - lo.z) + 1e-6f) : make_float2(0.0f, 0.0f);
        }
    }
    __syncthreads();
    ATLAS_PHASE(4)

    // ---- Tiles.
    const int      bank = lane & 7;
    const uint32_t sel  = lane < 8 ? 0x4444u : 0x4440u + static_cast<uint32_t>((lane >> 3) - 1); // byte with the rank below this lane
    const uint32_t area = static_cast<uint32_t>(warp) * static_cast<uint32_t>(sizeof(WarpArea)), row0 = area + kAtRow0 + 2u * bank;
    const Brick    br{ s0, nOwn, nTl };
    const uint32_t pad2 = (static_cast<uint32_t>(pad) << 4) * 0x10001u;
    if (lane < 2) sh<uint4>(area + 16 * lane) = make_uint4(pad2, pad2, pad2, pad2);
    // A wide tile with too many partners is split: its group keeps the first 8 atoms, or the first 4, 2 or 1 if those are still too many. The rests
    // become groups behind the others. A rest from atom o on has as many atoms as the lowest bit of o; it is taken in round popc(o), after the end
    // of the round before, in the order of o and of the tiles: which warp comes first must not show in the lists.
    int round = 0, place = warp, before = 0; // place in the round, groups of the earlier rounds
    int rowsMost = 0;
    int idx = 0, from = 0, most = 0;         // this group: atoms from .. from + most - 1 of tile idx; most = 0: take the next one
#pragma unroll 1
    for (;;)
    {
        if (most == 0)
        {
            int all = nGroups;
            idx = place, from = 0;
            if (round != 0)
            {
                all = 0;
#pragma unroll 1
                for (int o = 15; o > 0; --o)
                {
                    if (__popc(static_cast<uint32_t>(o)) != round) continue;
                    unsigned long long tiles = sh<unsigned long long>(kAtNext + 8 * o);
                    const int          many = __popcll(tiles), nth = place - all;
                    if (nth >= 0 && nth < many)
                    {
#pragma unroll 1
                        for (int q = 0; q < nth; ++q) tiles &= tiles - 1ull;
                        idx = __ffsll(static_cast<long long>(tiles)) - 1, from = o;
                    }
                    all += many;
                }
            }
            if (place >= all)
            {
                __syncthreads();
                ++round, before += all, place = warp;
                if (((sh<uint32_t>(kAtNext + 4) >> round) & 1u) == 0u) break;
                continue;
            }
            if (round != 0)
            {
                if (before + place >= 64)
                {
                    fail |= kFailList, place += kRowWarps;
                    continue;
                }
                if (lane == 0) atomicMax(&k.desc[b].groupCount, before + place + 1);
            }
            most = from != 0 ? from & -from : 16;
        }
        const int group = before + place;
        float4         tc = sh<float4>(kAtTile + 32 * idx), te = sh<float4>(kAtTile + 32 * idx + 16);
        const uint32_t tw = __float_as_uint(tc.w);
        Tile           t;
        t.i0 = static_cast<int>(tw & 0xffffu), t.cnt = static_cast<int>((tw >> 16) & 0xffu), t.flags = tw >> 24;
        if (most < 16)
        {
            t.i0 += from, t.cnt = min(t.cnt - from, most);
            const float4 a = sh<float4>(kAtRec + 16 * (t.i0 + min(bank, t.cnt - 1)));
            float        lo[3] = { a.x, a.y, a.z }, hi[3] = { a.x, a.y, a.z };
#pragma unroll
            for (int o = 1; o < 8; o <<= 1)
#pragma unroll
                for (int d = 0; d < 3; ++d) lo[d] = fminf(lo[d], __shfl_xor_sync(0xffffffffu, lo[d], o)), hi[d] = fmaxf(hi[d], __shfl_xor_sync(0xffffffffu, hi[d], o));
            tc = make_float4(0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]), 0.5f * (lo[2] + hi[2]), 0.0f);
            te = make_float4(0.5f * (hi[0] - lo[0]) + 3e-6f, 0.5f * (hi[1] - lo[1]) + 3e-6f, 0.5f * (hi[2] - lo[2]) + 3e-6f, 0.0f);
        }
        t.c0 = t.i0 >> 4, t.n0 = (t.i0 & 15) + t.cnt > 16 ? 2 : 1;
#pragma unroll
        for (int q = 0; q < 3; ++q) sh<uint4>(area + kAtRow0 + 16 * (q * 32 + lane)) = make_uint4(pad2, pad2, pad2, pad2);
        __syncwarp();
        // Chunks near the tile, without those that open the queue. The test for c0 + lane matters when a run has blown up: with a box that is not a number
        // everything counts as near, also what lies behind the last chunk. All slots that the rows name are inside the shared memory, for they come from here.
        int      nc  = 0;
        uint32_t mix = 0u;
#pragma unroll 1
        for (int c0 = 0; c0 < nCh; c0 += 32)
        {
            const float4   x  = sh<float4>(kAtBoxA + 16 * (c0 + lane));
            const float2   y  = sh<float2>(kAtBoxB + 8 * (c0 + lane));
            const float    dx = __saturatef(fabsf(x.x - tc.x) - fabsf(x.w) - te.x), dy = __saturatef(fabsf(x.y - tc.y) - y.x - te.y), dz = __saturatef(fabsf(x.z - tc.z) - y.y - te.z);
            const bool     nearTile = __fmaf_rn(dz, dz, __fmaf_rn(dy, dy, __fmul_rn(dx, dx))) < 1.0f;
            const int      id  = c0 + lane < nLow ? c0 + lane : c0 + lane + gap;
            const bool     in  = nearTile && c0 + lane < nCh && static_cast<uint32_t>(id - t.c0) >= static_cast<uint32_t>(t.n0);
            const uint32_t bal = __ballot_sync(0xffffffffu, in);
            if (nearTile) mix |= __float_as_uint(x.w);
            if (in) sh<uint8_t>(area + kAtNear + nc + __popc(bal & lt)) = static_cast<uint8_t>(id);
            nc += __popc(bal);
        }
        if (lane < 3) sh<uint8_t>(area + kAtNear + nc + lane) = static_cast<uint8_t>(k.slotStride >> 4);
        __syncwarp();
        ATLAS_PHASE(5)

        // Queue. The first rows are the chunks with the tile itself, as they are.
        if (lane < 16 * t.n0) sh<uint16_t>(row0 + 16 * (lane >> 3)) = static_cast<uint16_t>((t.c0 * 16 + lane) << 4);
        uint32_t at = row0 + 32u * t.n0;
        const uint32_t stop = row0 + 16u * kFullQueue;
        {
            const uint32_t from = area + kAtNear + (lane >> 4), low4 = 16u * (lane & 15);
#pragma unroll 1
            for (int c = 0; c < nc; c += 4)
#pragma unroll
                for (int u = 0; u < 2; ++u)
                {
                    const uint32_t i  = sh<uint8_t>(from + c + 2 * u) * 256u + low4;
                    const float4   a  = sh<float4>(kAtRec + i);
                    const float    dx = __saturatef(fabsf(a.x - tc.x) - te.x), dy = __saturatef(fabsf(a.y - tc.y) - te.y), dz = __saturatef(fabsf(a.z - tc.z) - te.z);
                    const bool     in = __fmaf_rn(dz, dz, __fmaf_rn(dy, dy, __fmul_rn(dx, dx))) < 1.0f;
                    const uint32_t y  = ((__ballot_sync(0xffffffffu, in) >> bank) & 0x01010101u) * 0x10101010u; // byte r: 16 * hits of the column in rows 0..r
                    if (in && at < stop) sh<uint16_t>(at + __byte_perm(y, 0u, sel)) = static_cast<uint16_t>(i);
                    at += y >> 24;
                }
        }
        t.len = static_cast<int>(at - row0) >> 4;
        __syncwarp();
        int rows = t.len;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) rows = max(rows, __shfl_xor_sync(0xffffffffu, rows, o));
        if (lane == 0) ATLAS_NOTE(kSeenQueue, rows, 1);
        if (lane == 0 && most < 16) ATLAS_NOTE(kSeenParts, rows, 1);
        if (rows > kTestRows && rows <= kFullQueue)
        {
            // Too long for the result words: keep the candidates that are partners of at least one atom.
            at = row0 + 32u * t.n0;
#pragma unroll 1
            for (int r = 2 * t.n0; r < rows; r += 4)
            {
                const int      mine = r + (lane >> 3);
                const uint32_t i    = mine < rows ? static_cast<uint32_t>(sh<uint16_t>(row0 + 16 * mine)) : static_cast<uint32_t>(k.slotStride) << 4;
                const float4   a    = sh<float4>(kAtRec + i);
                bool           hit  = false;
#pragma unroll 4
                for (int d = 0; d < 16; ++d)
                {
                    const float4 o = sh<float4>(kAtRec + 16 * (t.i0 + d));
                    hit |= d < t.cnt && __fmaf_rn(k.m2 * o.z, a.z, __fmaf_rn(k.m2 * o.y, a.y, __fmaf_rn(k.m2 * o.x, a.x, o.w + a.w))) < 0.0f;
                }
                const uint32_t y = ((__ballot_sync(0xffffffffu, hit) >> bank) & 0x01010101u) * 0x10101010u;
                if (hit) sh<uint16_t>(at + __byte_perm(y, 0u, sel)) = static_cast<uint16_t>(i);
                at += y >> 24;
                __syncwarp();
            }
            const int was = rows;
            t.len = rows = static_cast<int>(at - row0) >> 4;
#pragma unroll 1
            for (int r = t.len + (lane >> 3); __any_sync(0xffffffffu, r < was); r += 4)
                if (r < was) sh<uint16_t>(row0 + 16 * r) = static_cast<uint16_t>(pad2);
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) rows = max(rows, __shfl_xor_sync(0xffffffffu, rows, o));
            if (lane == 0) ATLAS_NOTE(kSeenTest, rows, 1);
            __syncwarp();
        }
#ifdef ATLAS_SPLIT_AT // lab builds: splits many tiles, to test that path
        if (rows > (t.cnt > 1 ? ATLAS_SPLIT_AT : kTestRows))
#else
        if (rows > kTestRows)
#endif
        {
            if (t.cnt > 1)
            {
                most = t.cnt > 8 ? 8 : (t.cnt > 4 ? 4 : (t.cnt > 2 ? 2 : 1));
                if (lane == 0) atomicOr(&sh<unsigned long long>(kAtNext + 8 * (from + most)), 1ull << idx), atomicOr(&sh<uint32_t>(kAtNext + 4), 2u << round);
                continue;
            }
            fail |= kFailList, rows = kTestRows, t.len = min(t.len, kTestRows);
        }
        ATLAS_PHASE(6)

        // Tests, from the last row down, so that bit r belongs to row r of the lane's parity. Two bits per pair: the sign (inside) and the top
        // exponent bit, which is set for pairs inside that are near. Atom q of a lane is d0 ^ q, so that lane ^ 4 e tests cluster e for it.
        const uint32_t mineAt = row0 + 16u * ((lane >> 3) & 1);
        const int      d0 = (lane >> 2) * 2 + ((lane >> 1) & 1), last = ((rows + 3) >> 2) - 1;
        uint32_t       A[4], B[4], V[4];
        bool           pure = (t.flags & 2u) == 0u;
        {
            float    ax[8], ay[8], az[8], aw[8];
            uint32_t odd[8], even[8], IN[8];
#pragma unroll
            for (int q = 0; q < 8; ++q)
            {
                const float4 a = sh<float4>(kAtRec + 16 * (t.i0 + (d0 ^ q)));
                ax[q] = k.m2 * a.x, ay[q] = k.m2 * a.y, az[q] = k.m2 * a.z, aw[q] = a.w, odd[q] = even[q] = 0u;
            }
#pragma unroll 1
            for (int r = last; r >= 0; --r)
            {
                const uint32_t e  = mineAt + 64u * r;
                const float4   b1 = sh<float4>(kAtRec + sh<uint16_t>(e + 32)), b0 = sh<float4>(kAtRec + sh<uint16_t>(e));
#pragma unroll
                for (int q = 0; q < 8; ++q) odd[q] = __funnelshift_l(__float_as_uint(__fmaf_rn(az[q], b1.z, __fmaf_rn(ay[q], b1.y, __fmaf_rn(ax[q], b1.x, aw[q] + b1.w)))), odd[q], 2);
#pragma unroll
                for (int q = 0; q < 8; ++q) even[q] = __funnelshift_l(__float_as_uint(__fmaf_rn(az[q], b0.z, __fmaf_rn(ay[q], b0.y, __fmaf_rn(ax[q], b0.x, aw[q] + b0.w)))), even[q], 2);
            }
            constexpr uint32_t M = 0xAAAAAAAAu;
            if (t.cnt < 16)
#pragma unroll
                for (int q = 0; q < 8; ++q)
                    if ((d0 ^ q) >= t.cnt) odd[q] = even[q] = 0u;
#pragma unroll
            for (int q = 0; q < 8; ++q) IN[q] = (odd[q] & M) | ((even[q] >> 1) & ~M);
#pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const uint32_t nr = (((odd[2 * e] | odd[2 * e + 1]) << 1) & M) | ((even[2 * e] | even[2 * e + 1]) & ~M);
                A[e] = IN[2 * e], B[e] = IN[2 * e + 1], V[e] = nr;
                if (e != 0) A[e] = __shfl_xor_sync(0xffffffffu, A[e], 4 * e), B[e] = __shfl_xor_sync(0xffffffffu, B[e], 4 * e), V[e] = __shfl_xor_sync(0xffffffffu, V[e], 4 * e);
            }
            // Pure water: the tile, and the partners in use.
            if (pure && __any_sync(0xffffffffu, static_cast<int>(mix) < 0))
            {
                const uint32_t used  = IN[0] | IN[1] | IN[2] | IN[3] | IN[4] | IN[5] | IN[6] | IN[7];
                uint32_t       other = 0u;
#pragma unroll 1
                for (int r = last; r >= 0; --r)
                {
                    const uint32_t e = mineAt + 64u * r, w1 = sh<uint32_t>(kAtRec + 12 + sh<uint16_t>(e + 32)), w0 = sh<uint32_t>(kAtRec + 12 + sh<uint16_t>(e));
                    other            = (other << 2) | ((w1 & 1u) << 1) | (w0 & 1u);
                }
                pure = !__any_sync(0xffffffffu, (used & other) != 0u);
            }
        }
        ATLAS_PHASE(7)
        // An atom is not its own partner; its row is known from the way the queue starts.
        const int pF = t.i0 + d0 - 16 * t.c0, pG = t.i0 + (d0 ^ 1) - 16 * t.c0;
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            if (((pF ^ lane) & 15) == 4 * e) A[e] &= ~(1u << (pF >> 4));
            if (((pG ^ lane) & 15) == 4 * e) B[e] &= ~(1u << (pG >> 4));
        }
        if (t.flags & 1u) dropExclusions<T>(k, br, t, area, A, B);
        size_t       start;
        const int    seat = (t.flags & kInPairs) != 0u ? (group >> 1) | ((group & 1) << 5) : group; // warp of the force kernel, + 32: its second group
        const bool   second = seat >= 32;
        const int    cw = b * 32 + (seat & 31);
        const size_t boundary = (static_cast<size_t>(cw) * 2 + 1) * k.groupRows;
        const int    code = emitRows(k, t, area, pad, A, B, V, pure, second, boundary, start, fail, rowsMost);
        if (lane == 0)
        {
            int2* m = reinterpret_cast<int2*>(k.meta + cw);
            if (second) m[1] = make_int2(code, 0);
            else m[0] = make_int2(static_cast<int>(start * 64), code);
        }
        most = 0;
        if (round == 0)
        {
            int next = 0;
            if (lane == 0) next = atomicAdd(&sh<int>(kAtNext), 1);
            place = __shfl_sync(0xffffffffu, next, 0);
        }
        else place += kRowWarps;
        ATLAS_PHASE(8)
    }
    if (fail) k.say.fail(fail);
    if (lane == 0) k.say.most(k.say.rows, rowsMost);
    if (tid == 0) k.say.most(k.say.groups, before), k.say.most(k.say.halo, slotsUsed);
    if (k.need && lane == 0) atomicMax(&k.need[b].rows, rowsMost);
    if (k.need && tid == 0) k.need[b].groups = before, k.need[b].splits = before - nGroups;
#ifdef ATLAS_CLK
    __syncthreads();
    ATLAS_PHASE(9)
    if (lane == 0)
    {
        for (int q = 0; q < 10; ++q) atomicAdd(reinterpret_cast<unsigned long long*>(k.clk + q), static_cast<unsigned long long>(phase[q]));
        atomicAdd(reinterpret_cast<unsigned long long*>(k.clk + 15), 1ull);
    }
#endif
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------------------
// Layout, arrays and launches of the sort and the prune.
//   Builder b(points, r_in, layout);
//   b.order(pOrig, box, stream);   positions in original order -> b.s.slotToOrig, or other arrays
//   b.rows(p, box, stream);        positions in slot order     -> b.k.desc, center, haloIdx, meta, words: brick b.launched()[i] is entry i
// Both only launch kernels and may be captured in a graph; `box` (ax, by, cz) is read on the device. All arrays keep their addresses.
// b.k.say.status collects kFail... bits and is never cleared here.

// The arrays of one object on the card. They go back even if the constructor of that object doesn't get to its end.
class CardMemory
{
public:
    CardMemory()                  = default;
    CardMemory(const CardMemory&) = delete;
    CardMemory& operator=(const CardMemory&) = delete;
    ~CardMemory()
    {
        for (void* p : owned_) (void)cudaFree(p);
    }
    template<typename T>
    T* zeros(std::size_t many) // 0 is a valid index everywhere
    {
        const std::size_t size = std::max<std::size_t>(indexable(many), 1) * sizeof(T);
        void*             p    = nullptr;
        const cudaError_t e    = cudaMalloc(&p, size);
        if (e == cudaErrorMemoryAllocation) (void)cudaGetLastError(); // the planner may go on with another plan, and the next check of a launch would find this error again
        if (e == cudaErrorMemoryAllocation) throw NoRoom("the card has no " + std::to_string((size >> 20) + 1) + " MB left for an array of the pair lists, which have " + std::to_string(bytes_ >> 20) + " MB");
        ok(e);
        owned_.push_back(p), bytes_ += size;
        ok(cudaMemset(p, 0, size));
        return static_cast<T*>(p);
    }
    template<typename T>
    T* copy(const std::vector<T>& v)
    {
        T* p = zeros<T>(v.size());
        if (!v.empty()) ok(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    std::size_t bytes() const { return bytes_; }

private:
    static void ok(cudaError_t e)
    {
        if (e != cudaSuccess) throw std::runtime_error(std::string("arrays of the pair lists: ") + cudaGetErrorString(e));
    }
    std::vector<void*> owned_;
    std::size_t        bytes_ = 0;
};

// What the lists are made of: all beads of the box, or the charged ones alone.
struct Points
{
    std::vector<uint4> at;             // in the original order: fractions along the box vectors in units of 2^-32, and the word of the bead
    double             box[3] = {};    // ax, by, cz in nm; only the digits of FP32 count, for a checkpoint stores no more
    Tilt               tilt;
    int                waterType = -1; // type of the beads that count as water: lighter, and with rows of their own
    const std::vector<int>* exclStart = nullptr; // excluded partners of every one
    const std::vector<int>* exclAtoms = nullptr;
    // Along each box vector: the longest region that is empty or nearly so, if it takes an eighth of the box or more, else 0; and its middle. In 1/256 of the box.
    // The sort starts there. A brick that reached across the region would be as wide as the region, and might not find room in its frame.
    std::array<int, 3> gap{}, from{};
    int                size() const { return static_cast<int>(at.size()); }
    bool               water(std::size_t i) const { return isWater(at[i].w, waterType); }
    std::array<double, 3> heights() const
    {
        const double L[3] = { static_cast<float>(box[0]), static_cast<float>(box[1]), static_cast<float>(box[2]) };
        const float3 h    = heightsOf(L, tilt);
        return { h.x, h.y, h.z };
    }
};

// Fills in Points::gap and Points::from. Nearly empty: a 32nd of the box has less than an eighth of the beads that the fullest one has.
inline void findGaps(Points& h)
{
    constexpr int bins = 256, wide = 8, least = 32;
    for (std::size_t d = 0; d < 3; ++d)
    {
        std::array<int, bins>  count{};
        std::array<bool, bins> bare{};
        for (const uint4& u : h.at) ++count[(d == 0 ? u.x : d == 1 ? u.y : u.z) >> 24];
        const auto within = [&count](int i) {
            int c = 0;
            for (int k = 0; k < wide; ++k) c += count[static_cast<std::size_t>((i + k) % bins)];
            return c;
        };
        int most = 0, best = 0, start = 0;
        for (int i = 0; i < bins; ++i) most = std::max(most, within(i));
        for (int i = 0; i < bins; ++i) bare[static_cast<std::size_t>(i)] = 8ll * within(i) < most;
        for (int i = 0, run = 0; i < 2 * bins; ++i)
        {
            run = bare[static_cast<std::size_t>(i % bins)] ? run + 1 : 0;
            if (run > best && run < bins) best = run, start = i - run + 1;
        }
        const int length = best > 0 ? best + wide - 1 : 0;
        h.gap[d] = length >= least ? std::min(length, bins) : 0, h.from[d] = h.gap[d] ? (start + length / 2) % bins : 0;
    }
}

struct Layout
{
    int nBricks    = 0;
    int kx = 0, ky = 0; // strips; 0: see stripsFor
    bool even      = false; // see Grid
    int other      = kWaterUnits; // weight of a bead other than water, in 1/16 of a water bead
    int slotStride = 0, rawStride = 0, haloStride = 0; // capacities in local slots, see ShdNbList; haloStride 0 = slotStride
    int groupRows  = 32; // rows of a group of 16 beads: dense boxes need up to 23 at 1.28 nm and 28 at 1.40 nm, whatever the number of bricks
    int threads    = 512; // of the prune, see rowThreadsFor
    int first      = 0;   // pass that the prune begins with, see brickRowsKernel
    std::array<int, 3> from{}; // where the sort starts along the box vectors, in 1/256 of them: see Points::from
    std::vector<int> launch; // the bricks in the order of their launch, each as often as it has blocks of the force kernel; empty: as they are, one block each

    bool operator==(const Layout& o) const
    {
        return nBricks == o.nBricks && kx == o.kx && ky == o.ky && even == o.even && other == o.other && slotStride == o.slotStride && rawStride == o.rawStride && haloStride == o.haloStride
               && groupRows == o.groupRows && threads == o.threads && first == o.first && from == o.from && launch == o.launch;
    }
};
constexpr int kGoodFill = 118; // beads of water alone that a leaf may get, of its 128 places

inline long long weightOf(const Points& h, int other)
{
    long long w = 0;
    for (std::size_t i = 0; i < h.at.size(); ++i) w += h.water(i) ? kWaterUnits : other;
    return w;
}
// Whether that many bricks have room for all beads.
inline bool leavesHold(const Points& h, int nBricks, int other) { return weightOf(h, other) <= static_cast<long long>(kGoodFill) * kWaterUnits * kBrickLeaf * nBricks; }
// As few bricks as the leaves allow, in multiples of the number of SMs.
inline int bricksFor(const Points& h, int sms, int other)
{
    const long long each = static_cast<long long>(kGoodFill) * kWaterUnits * kBrickLeaf * sms;
    return static_cast<int>(std::max(1ll, (weightOf(h, other) + each - 1) / each)) * sms;
}

// For trials, see Builder::fits: the system at another place in the box, and every bead a little away from where the sort has seen it.
template<int = 0>
__global__ void trialShiftKernel(const uint4* at, uint4* out, uint3 by, int n)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const uint4 u = at[i];
    out[i]        = make_uint4(u.x + by.x, u.y + by.y, u.z + by.z, u.w);
}
// The sum of eight uniform numbers of 16 bits is close to normal, with 53510.2 rms, and the same on every card.
template<int = 0>
__global__ void trialMoveKernel(const uint4* in, const int* slotToOrig, uint4* out, float3 step, uint32_t seed, int n)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int  from   = slotToOrig[i];
    uint4      u      = in[from];
    uint64_t   state  = (static_cast<uint64_t>(seed) << 32 | static_cast<uint32_t>(from)) * 0x9e3779b97f4a7c15ull;
    const auto normal = [&] {
        int sum = -262140;
#pragma unroll
        for (int q = 0; q < 2; ++q)
        {
            uint64_t v = state += 0x9e3779b97f4a7c15ull;
            v = (v ^ v >> 30) * 0xbf58476d1ce4e5b9ull, v = (v ^ v >> 27) * 0x94d049bb133111ebull, v ^= v >> 31;
            sum += static_cast<int>(v & 0xffffu) + static_cast<int>(v >> 16 & 0xffffu) + static_cast<int>(v >> 32 & 0xffffu) + static_cast<int>(v >> 48);
        }
        return static_cast<float>(sum);
    };
    u.x += static_cast<uint32_t>(__float2int_rn(normal() * step.x)), u.y += static_cast<uint32_t>(__float2int_rn(normal() * step.y)), u.z += static_cast<uint32_t>(__float2int_rn(normal() * step.z));
    out[i] = u;
}

class Builder
{
public:
    // `trial`: only for fits() and work(). Without the words of the rows, up to 4 MB for a brick, which are nearly all that lists need: small boxes full of charges are tried
    // with hundreds of bricks, and other runs may share the card.
    Builder(const Points& h, double rin, const Layout& y, bool fourth = false, bool trial = false) : threads_(y.threads)
    {
        const int n = h.size(), nB = y.nBricks;
        launched_.resize(static_cast<std::size_t>(nB));
        if (n < 1 || nB < 1) throw std::runtime_error("brick lists: no beads or no bricks");
        if (y.slotStride > kMostSlots || y.rawStride > y.slotStride || y.slotStride % 16 || y.rawStride % 16 || y.haloStride % 8 || y.groupRows > 255 || (y.threads != 512 && y.threads != 256))
            throw std::runtime_error("brick lists: strides");
        const Shape cut = y.kx > 0 ? Shape{ y.kx, y.ky, y.even } : stripsFor(h.heights(), rin, n, nB)[0];
        const int   kx = cut.kx, ky = cut.ky;
        g.tilt = h.tilt, g.from = make_uint3(static_cast<uint32_t>(y.from[0]) << 24, static_cast<uint32_t>(y.from[1]) << 24, static_cast<uint32_t>(y.from[2]) << 24);
        g.n = n, g.nx = 2 * kx, g.ny = 2 * ky, g.nCols = g.nx * g.ny, g.nBrick = nB, g.nLeaf = nB * kBrickLeaf, g.other = y.other, g.waterType = h.waterType, g.even = cut.even;
        g.grain = g.even || n < kFewBeads * nB ? 1 : kTile;
        g.halves = !g.even && 2 * n > kLeaf * g.nLeaf, g.rowBits = g.halves ? 9 : 7; // half empty leaves never run full. Common planes keep the bricks of small boxes narrower.
        std::vector<int4> leafAt;
        std::vector<int>  bricks, xq{ 0 }, yq; // cumulative shares in units of 2^-24
        auto              q24    = [](long long part, long long all) { return static_cast<int>((part << 24) / all); };
        const auto        inSlab = share(nB, kx);
        for (int i = 0, x = 0; i < kx; ++i)
        {
            const int  here    = inSlab[static_cast<std::size_t>(i)];
            const auto inStrip = share(here, ky);
            xq.push_back(q24(x += here, nB)), yq.push_back(0);
            for (int j = 0, y0 = 0; j < ky; ++j)
            {
                const int nz = inStrip[static_cast<std::size_t>(j)], column = 4 * (i * ky + j);
                bricks.push_back(nz), yq.push_back(q24(y0 += nz, here));
                for (int q = 0; q < nz * kBrickLeaf; ++q) leafAt.push_back(make_int4(column + (q & 3), q >> 2, 2 * i + (q & 1), 2 * j + ((q >> 1) & 1))); // x, y, z
            }
        }
        g.most = *std::max_element(bricks.begin(), bricks.end()), inColumn_ = bricks;
        if (g.most > kMostZ || g.nx > kSortBlock || g.ny > kSortBlock) throw std::runtime_error("brick lists: too many bricks along an axis");

        std::vector<int>   word(static_cast<std::size_t>(n));
        std::vector<uint2> excl(word.size());
        for (std::size_t i = 0; i < word.size(); ++i)
            word[i] = static_cast<int>(h.at[i].w), excl[i] = make_uint2(static_cast<uint32_t>((*h.exclStart)[i]), static_cast<uint32_t>((*h.exclStart)[i + 1] - (*h.exclStart)[i]));
        const std::size_t N = word.size(), cols = static_cast<std::size_t>(g.nCols), leaves = static_cast<std::size_t>(g.nLeaf), blocks = static_cast<std::size_t>(nB);
        const std::size_t cells = cols * kZBins, partners = h.exclAtoms->size();
        s.hist = array<uint32_t>(kHist), s.xPl = array<uint32_t>(static_cast<std::size_t>(g.nx) + 1), s.yPl = array<uint32_t>(static_cast<std::size_t>(g.nx * (g.ny + 1)));
        s.cnt = array<uint32_t>(cells), s.rel = array<uint32_t>(cells), s.cells = array<uint4>(cells * kCell), s.colCount = array<int>(cols);
        s.cut = array<int>(cols * static_cast<std::size_t>(g.most + 1)), s.leafAt = table(leafAt), s.bricks = table(bricks), s.xq = table(xq), s.yq = table(yq);
        s.typeOf = table(word), s.exclHdrOf = table(excl), s.exclAtoms = table(*h.exclAtoms), s.nExcl = static_cast<int>(partners);
        s.slotToOrig = array<int>(N), s.origToSlot = array<int>(N), s.exclHdr = array<uint2>(N), s.exclSlot = array<int>(partners);
        s.leaf = array<int2>(leaves), s.leafMid = array<uint4>(leaves), s.tileFlag = array<uint32_t>(leaves * kLeafTile), s.say.status = array<uint32_t>(1);

        k.tilt = g.tilt;
        setRadius(k, rin);
        k.nLeaf = g.nLeaf, k.slotStride = y.slotStride, k.rawStride = y.rawStride, k.haloStride = y.haloStride > 0 ? y.haloStride : y.slotStride, k.groupRows = y.groupRows, k.waterType = g.waterType;
        k.leaf = s.leaf, k.leafMid = s.leafMid, k.tileFlag = s.tileFlag, k.exclHdr = s.exclHdr, k.exclSlot = s.exclSlot, k.say = s.say, k.first = y.first, k.fourth = fourth;
        k.boxC = array<uint4>(leaves * kLeafTile), k.boxH = array<float4>(leaves * kLeafTile), k.leafC = array<uint4>(leaves), k.leafH = array<float4>(leaves);
        k.leafLo = array<uint4>(leaves), k.leafSpan = array<uint4>(leaves);
        k.desc = array<BrickDesc>(blocks), k.center = array<uint4>(blocks), k.haloIdx = array<int>(blocks * static_cast<std::size_t>(k.haloStride));
        if (y.launch.empty()) std::iota(launched_.begin(), launched_.end(), 0);
        else
        {
            launched_ = y.launch, launched_.erase(std::unique(launched_.begin(), launched_.end()), launched_.end());
            if (launched_.size() != blocks) throw std::runtime_error("brick lists: the launch leaves out a brick, or one comes back later");
        }
        k.order = table(launched_), need_ = array<Need>(blocks);
        k.meta = array<int4>(blocks * 32), k.words = trial ? nullptr : array<uint32_t>(rowWords(nB, y.groupRows)), k.clk = array<long long>(16);
        tilted_ = g.tilt.xy != 0.0f || g.tilt.xz != 0.0f || g.tilt.yz != 0.0f;
        ok(cudaFuncSetAttribute(rowsKernel(), cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(rowShared(y.slotStride, threads_))), "shared memory");
        ok(cudaStreamSynchronize(nullptr), "upload");
    }
    Builder(const Builder&) = delete;
    Builder& operator=(const Builder&) = delete;
    // For a trial that has passed: NoRoom if the card has no memory for the rows that the lists of a run will have, so many for a group, beside all that it holds now.
    // They go with this builder, which makes none itself.
    void demandRows(int groupRows) { (void)array<uint32_t>(rowWords(g.nBrick, groupRows)); }

    // `inputOfSlot`, `slotOfInput`: where the order goes. `say`: who hears of full buffers.
    void order(const uint4* pOrig, const double* box, cudaStream_t stream) const { order(pOrig, box, stream, s.slotToOrig, s.origToSlot, s.say); }
    void order(const uint4* pOrig, const double* box, cudaStream_t stream, int* inputOfSlot, int* slotOfInput, const Report& say) const
    {
        NsBuffers s  = this->s;
        s.slotToOrig = inputOfSlot, s.origToSlot = slotOfInput, s.say = say;
        nsHistKernel<><<<(g.n + kHistBlock - 1) / kHistBlock, kHistBlock, 0, stream>>>(g, s, pOrig);
        nsPlaneKernel<><<<g.nx, kSortBlock, 0, stream>>>(g, s);
        nsBinKernel<><<<(g.n + kSortBlock - 1) / kSortBlock, kSortBlock, 0, stream>>>(g, s, pOrig);
        nsStripKernel<><<<g.nCols / 4, kSortBlock, 0, stream>>>(g, s);
        nsLeafKernel<><<<g.nLeaf, kLeaf, 0, stream>>>(g, s, box);
        if (s.nExcl) nsExclKernel<><<<(s.nExcl + kSortBlock - 1) / kSortBlock, kSortBlock, 0, stream>>>(s);
        ok(cudaGetLastError(), "sort");
    }
    void rows(const uint4* p, const double* box, cudaStream_t stream) const { rows(p, box, stream, k.say); }
    void rows(const uint4* p, const double* box, cudaStream_t stream, const Report& say) const
    {
        Rows q = k;
        q.say  = say;
        q.p = p, q.box = box, q.from = g.from;
        if (tilted_) boxKernel<true><<<g.nLeaf, kLeaf, 0, stream>>>(q);
        else boxKernel<false><<<g.nLeaf, kLeaf, 0, stream>>>(q);
        const auto kernel = rowsKernel();
        kernel<<<g.nBrick, threads_, rowShared(q.slotStride, threads_), stream>>>(q);
        ok(cudaGetLastError(), "prune");
    }

    // Whether the lists for these points fit, with `leafRoom` percent to spare in the leaves.
    // `origin` moves the system through the box, so that the bricks cut it elsewhere; along an axis with an empty region only so far that the sort still starts
    // there, as it will in the run. `spread` moves the beads after the sort by a random distance, in nm rms along
    // each box vector. Both are fixed numbers: the answer depends on the points alone, as a bitwise restart needs it. `frameRoom`, in nm: how far half the width of a
    // brick has to stay below the limit of its frame, which matters in small boxes. With `need` the prune takes all its passes and tells what every brick needs.
    // For constructors: waits for the device and clears the status, whose bits are in `lastStatus` afterwards. All trials of a builder have the same points.
    bool fits(const Points& h, int leafRoom, int origin = 0, double spread = 0, double frameRoom = 0, std::vector<Need>* need = nullptr)
    {
        const double L[3] = { static_cast<float>(h.box[0]), static_cast<float>(h.box[1]), static_cast<float>(h.box[2]) };
        if (!trialAt_)
        {
            trialAt_ = table(h.at), trialBox_ = table(std::vector<double>(L, L + 3));
            trialIn_ = array<uint4>(h.at.size()), trialSlot_ = array<uint4>(h.at.size());
            ok(cudaStreamSynchronize(nullptr), "upload");
        }
        const uint32_t o    = static_cast<uint32_t>(origin);
        const auto     move = [&h](uint32_t all, std::size_t d) { return h.gap[d] ? static_cast<uint32_t>((static_cast<long long>(static_cast<int>(all)) * h.gap[d]) >> 11) : all; };
        const uint3    by   = make_uint3(move(3518319155u * o, 0), move(2882110345u * o, 1), move(2360945575u * o, 2)); // 0.819, 0.671, 0.550
        const auto     fraction = [&](double edge) { return static_cast<float>(spread / edge * 4294967296.0 / 53510.2); }; // 53510.2: see trialMoveKernel
        const float3   step     = make_float3(fraction(L[0]), fraction(L[1]), fraction(L[2]));
        const int      blocks   = (g.n + kSortBlock - 1) / kSortBlock;
        trialShiftKernel<><<<blocks, kSortBlock, 0, nullptr>>>(trialAt_, trialIn_, by, g.n);
        order(trialIn_, trialBox_, nullptr);
        trialMoveKernel<><<<blocks, kSortBlock, 0, nullptr>>>(trialIn_, s.slotToOrig, trialSlot_, step, o + 1u, g.n);
        k.spare = static_cast<float>(frameRoom * 4294967296.0) * k.perBox, k.need = need ? need_ : nullptr;
        rows(trialSlot_, trialBox_, nullptr);
        k.spare = 0.0f, k.need = nullptr;
        std::vector<int> atoms(static_cast<std::size_t>(g.nCols));
        ok(cudaMemcpy(atoms.data(), s.colCount, atoms.size() * sizeof(int), cudaMemcpyDeviceToHost), "trial");
        bool room = true; // a column has two leaves per brick
        fullest = 0;
        for (std::size_t c = 0; c < atoms.size(); ++c)
        {
            const int m = inColumn_[c / 4];
            room        = room && atoms[c] * (100 + leafRoom) <= m * 2 * kLeaf * 100, fullest = std::max(fullest, (16 * atoms[c] + m - 1) / m);
        }
        if (need)
        {
            need->resize(static_cast<std::size_t>(g.nBrick));
            ok(cudaMemcpy(need->data(), need_, need->size() * sizeof(Need), cudaMemcpyDeviceToHost), "trial");
        }
        lastStatus = 0u;
        ok(cudaMemcpy(&lastStatus, k.say.status, sizeof(lastStatus), cudaMemcpyDeviceToHost), "trial");
        ok(cudaMemset(k.say.status, 0, sizeof(lastStatus)), "trial");
        return room && lastStatus == 0u;
    }

    // Cycles that the LJ kernel needs for each entry of the lists of the last trial. The numbers per brick, group and row come from 12 kernel times of four
    // systems on RTX 4000 SFF Ada, RTX A4500 and V100, which they give within 4 % rms.
    static constexpr int kBlockCycles = 4000; // of a block without rows
    std::vector<int>     work() const
    {
        const std::size_t nB = static_cast<std::size_t>(g.nBrick);
        std::vector<int4> meta(nB * 32);
        std::vector<int>  w(nB, kBlockCycles);
        ok(cudaMemcpy(meta.data(), k.meta, meta.size() * sizeof(int4), cudaMemcpyDeviceToHost), "trial");
        for (std::size_t i = 0; i < meta.size(); ++i)
            for (const int code : { meta[i].y, meta[i].z })
                if (code) w[i / 32] += (60 + 40 * (code & 255) + 24 * ((code >> 8) & 255)) * ((code >> 16) & 1 ? 10 : 11) / 10; // bit 16: water alone
        return w;
    }
    // Cycles until all bricks are done, if every SM takes the next one as soon as it is free.
    static long long span(const std::vector<int>& w, int sms)
    {
        std::priority_queue<long long, std::vector<long long>, std::greater<long long>> until(std::greater<long long>(), std::vector<long long>(static_cast<std::size_t>(sms), 0ll));
        long long                                                                       last = 0;
        for (const int cycles : w)
        {
            const long long end = until.top() + cycles;
            until.pop(), until.push(end), last = std::max(last, end);
        }
        return last;
    }
    // From now on the entries are launched in the order of `cycles`, one number for each present entry, longest first. A long brick that starts last
    // leaves the other SMs without work. For constructors.
    void longestFirst(const std::vector<int>& cycles)
    {
        std::vector<int> at(launched_.size()), next;
        std::iota(at.begin(), at.end(), 0);
        std::stable_sort(at.begin(), at.end(), [&cycles](int a, int b) { return cycles[static_cast<std::size_t>(a)] > cycles[static_cast<std::size_t>(b)]; });
        for (const int i : at) next.push_back(launched_[static_cast<std::size_t>(i)]);
        launched_ = next;
        ok(cudaMemcpy(const_cast<int*>(k.order), launched_.data(), launched_.size() * sizeof(int), cudaMemcpyHostToDevice), "order");
        ok(cudaStreamSynchronize(nullptr), "order");
    }
    const std::vector<int>& launched() const { return launched_; }
    std::size_t             bytes() const { return memory_.bytes(); } // on the device
    double                  radius() const { return 1.0 / (4294967296.0 * static_cast<double>(k.perBox)); } // of the lists, nm, rounded up a little

    Grid      g{};
    NsBuffers s{};
    Rows      k{};
    int       fullest    = 0;  // column of leaves in the last trial, in 1/16 bead per brick; its two leaves hold 2 * kLeaf beads per brick
    uint32_t  lastStatus = 0u; // of the last trial

private:
    static std::size_t rowWords(int nBrick, int groupRows) { return (static_cast<std::size_t>(nBrick) * 64 * static_cast<std::size_t>(groupRows) + kSpareRows) * 64; }
    static void ok(cudaError_t e, const char* what)
    {
        if (e != cudaSuccess) throw std::runtime_error(std::string("brick lists, ") + what + ": " + cudaGetErrorString(e));
    }
    using RowsPtr = void (*)(const Rows);
    RowsPtr rowsKernel() const
    {
        static const RowsPtr table[2][2] = { { brickRowsKernel<256, false>, brickRowsKernel<256, true> }, { brickRowsKernel<512, false>, brickRowsKernel<512, true> } };
        return table[threads_ == 512][tilted_];
    }
    static std::vector<int> share(int total, int parts)
    {
        std::vector<int> v(static_cast<std::size_t>(parts), total / parts);
        for (int i = 0; i < total % parts; ++i) ++v[static_cast<std::size_t>(i)];
        return v;
    }
    template<typename T>
    T* array(std::size_t many)
    {
        return memory_.zeros<T>(many);
    }
    template<typename T>
    T* table(const std::vector<T>& v)
    {
        return memory_.copy(v);
    }
    CardMemory         memory_;
    int                threads_;
    bool               tilted_ = false;
    Need*              need_ = nullptr; // [nBrick] of trials
    std::vector<int>   launched_; // bricks in the order of the launch
    std::vector<int>   inColumn_; // bricks of a strip
    uint4 *            trialAt_ = nullptr, *trialIn_ = nullptr, *trialSlot_ = nullptr;
    double*            trialBox_ = nullptr;
};
} // namespace lists
} // namespace v79
} // namespace gmx5x
#endif // GMX5X_ATLAS_V79_LISTS_CUH
