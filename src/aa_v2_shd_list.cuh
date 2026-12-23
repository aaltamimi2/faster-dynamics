// AA-V2 water half list on the GPU (ATLAS): whole waters in bricks, every pair of waters exactly once.
//
// A brick is one block of the force kernel (aa_v2_water_half_nb.cuh). Planes cut the box into bricks with equal numbers of waters: slabs in x,
// strips of a slab in y, bricks of a strip in z. A pair of waters belongs to the brick that holds the midpoint of its two oxygens. A brick
// therefore needs only the waters within half a list radius around it, and no pair can be listed twice or by nobody: midpoints are integers
// (fractions of the box in units of 2^-32) that do not depend on who computes them, and the planes leave no gap.
//
//   aaShdPlanKernel          planes; the waters of every brick, in any order
//   aaShdSortKernel          waters of a brick in order of z, as whole molecules with the oxygen inside the box
//   aaShdSearchKernel        slots of a brick (its own waters, then those around it) and the outer list
//   aaShdSoluteWaterKernel   waters around every solute atom
//   aaShdPruneKernel         inner list: columns of one water i with up to 16 partners, one column for one thread of the force kernel
//   aaShdSkinKernel          longest way of an atom since the lists were made
//   aaShdAudit...Kernel      the pairs of atoms below rc in the inner list against all there are
//
// Global indices are 32 bits wide and all offsets into arrays size_t. The 16-bit numbers in the pair lists are places inside one brick
// (< kShdMaxSlots, see the static_assert), never waters. Between two rebuilds nobody may move a water to another periodic image; the skin
// check sees such a jump as a long way and asks for a rebuild. Whatever does not fit sets a bit in overflowFlags; indices stay valid.
#ifndef GMX5X_AA_V2_SHD_LIST_CUH
#define GMX5X_AA_V2_SHD_LIST_CUH

#include "aa_list.cuh"
#include "aa_types.cuh"
#include "aa_water_nb.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace gmx5x
{
namespace aa
{

struct AaShdListConfig
{
    float   rOuterOO       = 1.6515f; // rc + 2*dOH + bufOuterOO
    float   rInnerOO       = 1.4465f; // rc + 2*dOH + bufInnerOO
    float   skinOuterOO    = 0.26f;   // rebuild trigger: 2 * maxDispO_outer >= skinOuterOO
    float   skinInnerOO    = 0.055f;  // prune trigger:   2 * maxDispO_inner >= skinInnerOO
    float   skinOuterSW    = 0.36f;   // solute-water guard: maxDispS_outer + maxDispO_outer >= skinOuterSW
    int32_t watersPerBrick = 0;       // 0 = chosen from the number of SMs
    int32_t grid[3]        = {0, 0, 0}; // bricks along x, y, z; 0 = chosen by allocateShdListWorkspace
};

struct AaShdListWorkspace
{
    int32_t         nWaters   = 0;
    int32_t         nSolute   = 0;
    int32_t         nBricks   = 0; // fixed after allocate(): captured graphs hold it
    int32_t         maxBricks = 0;
    int32_t         smCount   = 0;
    int32_t         smemLimit = 0;
    AaShdListConfig cfg{};

    int32_t*  d_brickStart   = nullptr; // [maxBricks] first water of a brick in the sorted order
    int32_t*  d_brickEnd     = nullptr; // [maxBricks] one past its last water
    float4*   d_refWO_outer  = nullptr; // [nWaters] oxygens at the last rebuild
    float4*   d_refWO_inner  = nullptr; // [nWaters] oxygens at the last prune or rebuild
    float4*   d_refSol_outer = nullptr; // [nSolute] solute atoms at the last rebuild
    uint32_t* d_skinFlags    = nullptr; // [4]: rebuild needed, prune needed, longest way of an oxygen since rebuild and since prune (float bits)

    struct Impl;
    Impl* impl = nullptr;
};

#ifdef __CUDACC__

constexpr int      kShdMaxHome   = 512;         // waters of a brick
constexpr int      kShdMaxSlots  = 1024;        // waters that a brick sees in the outer list
constexpr int      kShdMaxRuns   = 1024;        // runs of up to 32 waters that a brick tests
constexpr int      kShdMaxPairs  = 49152;       // outer pairs of a brick
constexpr int      kShdRow       = 16;          // partners in a column
constexpr int      kShdBinShift  = 23;          // planes lie on multiples of 2^23
constexpr int      kShdBins      = 512;
constexpr int      kShdBlock     = 256;         // threads of the list kernels
constexpr int      kShdImageBit  = 27;          // a slot: water in the lower bits, periodic image above
constexpr uint32_t kShdWaterMask = (1u << kShdImageBit) - 1u;
constexpr float    kShdMargin    = 1.0e-4f;     // nm, far above the rounding of a position
static_assert(kShdMaxSlots <= 4096, "places in a brick are kept in 16 bits");
static_assert((uint64_t(kShdBins) << kShdBinShift) == (uint64_t(1) << 32), "bins cover the box");

// What the kernels get.
struct AaShdView
{
    int32_t nWaters, nSolute, nBricks;
    int32_t nx, ny, nz;
    int32_t capSlots, capPairs;   // of a brick in the outer list
    int32_t capActive, capCols;   // of a brick in the inner list
    float   rOuter, rInner;
    float   skinOuter, skinInner, skinSW;
    // planes in bins, and the first water behind each of them
    uint32_t* planeX;   // [nx + 1]
    uint32_t* planeY;   // [nx][ny + 1]
    uint32_t* planeZ;   // [nx * ny][nz + 1]
    uint32_t* startX;
    uint32_t* startY;
    uint32_t* startZ;
    uint32_t* hist;     // [1 + nx + nx * ny][kShdBins], x then y then z
    uint32_t* part;     // same shape: slab, strip or brick that a bin belongs to
    uint32_t* order;    // [nWaters] waters by brick
    uint32_t* filled;   // [nBricks]
    int32_t*  brickStart;
    int32_t*  brickEnd;
    // outer list
    int32_t*  slotCount; // [nBricks]
    uint32_t* slot;      // [nBricks][capSlots]
    uint32_t* row;       // [nBricks][capSlots + 1] first partner of a slot
    uint16_t* outerJ;    // [nBricks][capPairs] partner places
    // inner list
    int4*     inner;     // [nBricks] active slots, columns, pairs, waters of its own
    uint32_t* active;    // [nBricks][capActive]
    uint32_t* head;      // [nBricks][capCols] place of i | partners << 16
    uint4*    cols;      // [nBricks][2 * capCols] in chunks of 32 columns: the first 8 partners of each, then the last 8
    // guard
    float4*   refOuter;
    float4*   refInner;
    float4*   refSol;
    uint32_t* skinFlags;
    int32_t*  done;      // [1] blocks of the last kernel that are through
    uint32_t* seen;      // [2][nWaters] audit: pairs of atoms below rc in the list, and their hash; zero between two audits
};

struct AaShdListWorkspace::Impl
{
    AaShdView          v{};
    float2*            ewald = nullptr;           // table of the direct Ewald force for beta and rc
    float              beta = 0.0f, rc = 0.0f;
    std::vector<void*> memory;
};

// Shared memory of the kernels that need more than the 48 KiB which may be declared in them.
extern __shared__ float4 aaShdMem[];

// Position as a fraction of the box. The same bits give the same answer in every kernel.
AA_D uint32_t aaShdFraction(float x, float invL)
{
    float f = x * invL;
    f -= floorf(f);
    return f < 1.0f ? static_cast<uint32_t>(f * 4294967296.0f) : 0u;
}

// Replaces x by the sum over the lower threads of the block; returns the sum over all.
AA_D uint32_t aaShdScan(uint32_t& x, uint32_t* __restrict__ s_warp)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nWarp = blockDim.x >> 5;
    uint32_t  y    = x;
    for (int o = 1; o < 32; o <<= 1)
    {
        const uint32_t z = __shfl_up_sync(0xffffffffu, y, o);
        if (lane >= o) y += z;
    }
    if (lane == 31) s_warp[warp] = y;
    __syncthreads();
    uint32_t below = 0u, all = 0u;
    for (int q = 0; q < nWarp; ++q)
    {
        const uint32_t z = s_warp[q];
        if (q < warp) below += z;
        all += z;
    }
    x = below + y - x;
    __syncthreads();
    return all;
}

// Periodic image of a slot as a shift.
AA_D float3 aaShdShift(uint32_t slot, const AaBoxState& b)
{
    const int code = static_cast<int>(slot >> kShdImageBit);
    return make_float3(float(code % 3 - 1) * b.box.x, float(code / 3 % 3 - 1) * b.box.y, float(code / 9 - 1) * b.box.z);
}

// Place of a partner in `cols`, in 16-bit steps.
AA_D size_t aaShdColumnPlace(uint32_t col, uint32_t k)
{
    return (size_t(col >> 5) * 64u + (k >> 3) * 32u + (col & 31u)) * 8u + (k & 7u);
}

// One warp cuts a histogram into `parts` runs of about equal sums. plane[p]: first bin of run p; start[p]: base + sum before it.
AA_D void aaShdCut(const uint32_t* __restrict__ hist, uint32_t* __restrict__ part, int parts, uint32_t base, uint32_t* __restrict__ plane, uint32_t* __restrict__ start)
{
    const int lane  = threadIdx.x & 31;
    uint32_t  total = 0u;
    for (int r = 0; r < kShdBins; r += 32) total += hist[r + lane];
    for (int o = 16; o > 0; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
    const uint64_t twice = 2u * uint64_t(total > 0u ? total : 1u);
    uint32_t       below = 0u;  // sum of the rows before
    int            last  = -1;  // run of the bin before this row
    for (int r = 0; r < kShdBins; r += 32)
    {
        const uint32_t c = hist[r + lane];
        uint32_t       s = c;
        for (int o = 1; o < 32; o <<= 1)
        {
            const uint32_t z = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += z;
        }
        const uint32_t before = below + s - c;
        // by the middle of the bin: never decreases from bin to bin
        const int run  = min(int((2u * uint64_t(before) + c) * uint64_t(parts) / twice), parts - 1);
        const int left = __shfl_up_sync(0xffffffffu, run, 1);
        part[r + lane] = uint32_t(run);
        for (int p = (lane == 0 ? last : left) + 1; p <= run; ++p)
        {
            plane[p] = uint32_t(r + lane);
            start[p] = base + before;
        }
        last  = __shfl_sync(0xffffffffu, run, 31);
        below = __shfl_sync(0xffffffffu, below + s, 31);
    }
    if (lane == 0)
    {
        for (int p = last + 1; p <= parts; ++p)
        {
            plane[p] = uint32_t(kShdBins);
            start[p] = base + total;
        }
    }
}

__global__ void aaShdPlanKernel(AaWaterArrays W, AaShdView v, const AaBoxState* __restrict__ d_box, int conditional)
{
    if (conditional && v.skinFlags[0] == 0u) return;
    const int        t = threadIdx.x, T = blockDim.x, warp = t >> 5, nWarp = T >> 5;
    const AaBoxState b = *d_box;
    const int        strips = v.nx * v.ny;
    uint32_t* const  histY = v.hist + kShdBins;
    uint32_t* const  histZ = histY + size_t(v.nx) * kShdBins;
    uint32_t* const  partY = v.part + kShdBins;
    uint32_t* const  partZ = partY + size_t(v.nx) * kShdBins;

    for (size_t k = t; k < size_t(1 + v.nx + strips) * kShdBins; k += T) v.hist[k] = 0u;
    for (int k = t; k < v.nBricks; k += T) v.filled[k] = 0u;
    __syncthreads();

    for (int w = t; w < v.nWaters; w += T) atomicAdd(&v.hist[aaShdFraction(W.wO[w].x, b.invBox.x) >> kShdBinShift], 1u);
    __syncthreads();
    if (warp == 0) aaShdCut(v.hist, v.part, v.nx, 0u, v.planeX, v.startX);
    __syncthreads();

    for (int w = t; w < v.nWaters; w += T)
    {
        const float4 o = W.wO[w];
        const size_t s = v.part[aaShdFraction(o.x, b.invBox.x) >> kShdBinShift];
        atomicAdd(&histY[s * kShdBins + (aaShdFraction(o.y, b.invBox.y) >> kShdBinShift)], 1u);
    }
    __syncthreads();
    for (int s = warp; s < v.nx; s += nWarp)
    {
        aaShdCut(histY + size_t(s) * kShdBins, partY + size_t(s) * kShdBins, v.ny, v.startX[s], v.planeY + size_t(s) * (v.ny + 1), v.startY + size_t(s) * (v.ny + 1));
    }
    __syncthreads();

    for (int w = t; w < v.nWaters; w += T)
    {
        const float4 o = W.wO[w];
        const size_t s = v.part[aaShdFraction(o.x, b.invBox.x) >> kShdBinShift];
        const size_t c = s * v.ny + partY[s * kShdBins + (aaShdFraction(o.y, b.invBox.y) >> kShdBinShift)];
        atomicAdd(&histZ[c * kShdBins + (aaShdFraction(o.z, b.invBox.z) >> kShdBinShift)], 1u);
    }
    __syncthreads();
    for (int c = warp; c < strips; c += nWarp)
    {
        const uint32_t base = v.startY[size_t(c / v.ny) * (v.ny + 1) + c % v.ny];
        aaShdCut(histZ + size_t(c) * kShdBins, partZ + size_t(c) * kShdBins, v.nz, base, v.planeZ + size_t(c) * (v.nz + 1), v.startZ + size_t(c) * (v.nz + 1));
    }
    __syncthreads();

    for (int k = t; k < v.nBricks; k += T)
    {
        const size_t at = size_t(k / v.nz) * (v.nz + 1) + k % v.nz;
        v.brickStart[k] = int32_t(v.startZ[at]);
        v.brickEnd[k]   = int32_t(v.startZ[at + 1]);
    }
    __syncthreads();
    for (int w = t; w < v.nWaters; w += T)
    {
        const float4 o = W.wO[w];
        const size_t s = v.part[aaShdFraction(o.x, b.invBox.x) >> kShdBinShift];
        const size_t c = s * v.ny + partY[s * kShdBins + (aaShdFraction(o.y, b.invBox.y) >> kShdBinShift)];
        const size_t k = c * v.nz + partZ[c * kShdBins + (aaShdFraction(o.z, b.invBox.z) >> kShdBinShift)];
        v.order[size_t(v.brickStart[k]) + atomicAdd(&v.filled[k], 1u)] = uint32_t(w);
    }
}

__global__ void aaShdSortKernel(AaWaterArrays W, AaListWorkspace ws, AaShdView v, const AaBoxState* __restrict__ d_box, int conditional, AaAccumulators* __restrict__ d_acc)
{
    if (conditional && v.skinFlags[0] == 0u) return;
    __shared__ uint32_t s_z[kShdMaxHome];
    __shared__ int      s_id[kShdMaxHome];
    const int        t = threadIdx.x, T = blockDim.x;
    const AaBoxState b = *d_box;
    const int        first = v.brickStart[blockIdx.x], n = v.brickEnd[blockIdx.x] - first, nSort = min(n, kShdMaxHome);
    for (int k = t; k < nSort; k += T)
    {
        const uint32_t w = v.order[first + k];
        s_z[k]  = aaShdFraction(W.wO[w].z, b.invBox.z);
        s_id[k] = W.origIdx[w];
    }
    __syncthreads();
    for (int k = t; k < n; k += T)
    {
        int rank = k; // what does not fit stays behind the sorted ones
        if (k < nSort)
        {
            rank = 0;
            const uint32_t z  = s_z[k];
            const int      id = s_id[k];
            for (int q = 0; q < nSort; ++q)
            {
                const uint32_t y = s_z[q];
                rank += (y < z || (y == z && s_id[q] < id)) ? 1 : 0;
            }
        }
        const uint32_t w   = v.order[first + k];
        const int      dst = first + rank;
        float4         o = W.wO[w], h1 = W.wH1[w], h2 = W.wH2[w];
        // whole molecule first, then the oxygen into the box (as aaListScatterWatersKernel)
        h1.x -= rintf((h1.x - o.x) * b.invBox.x) * b.box.x;
        h1.y -= rintf((h1.y - o.y) * b.invBox.y) * b.box.y;
        h1.z -= rintf((h1.z - o.z) * b.invBox.z) * b.box.z;
        h2.x -= rintf((h2.x - o.x) * b.invBox.x) * b.box.x;
        h2.y -= rintf((h2.y - o.y) * b.invBox.y) * b.box.y;
        h2.z -= rintf((h2.z - o.z) * b.invBox.z) * b.box.z;
        const float sx = floorf(o.x * b.invBox.x) * b.box.x, sy = floorf(o.y * b.invBox.y) * b.box.y, sz = floorf(o.z * b.invBox.z) * b.box.z;
        o.x -= sx, o.y -= sy, o.z -= sz;
        h1.x -= sx, h1.y -= sy, h1.z -= sz;
        h2.x -= sx, h2.y -= sy, h2.z -= sz;
        ws.d_tmpWO[dst]      = o;
        ws.d_tmpWH1[dst]     = h1;
        ws.d_tmpWH2[dst]     = h2;
        ws.d_tmpVO[dst]      = W.vO[w];
        ws.d_tmpVH1[dst]     = W.vH1[w];
        ws.d_tmpVH2[dst]     = W.vH2[w];
        ws.d_tmpOrigIdx[dst] = W.origIdx[w];
    }
    if (t == 0 && n > kShdMaxHome) atomicOr(&d_acc->overflowFlags, int(kFlagCellOverflow));
}

// Brick k in bins.
AA_D void aaShdBrickBins(const AaShdView& v, int k, uint32_t (&lo)[3], uint32_t (&hi)[3])
{
    const int    strip = k / v.nz, slab = strip / v.ny;
    const size_t y = size_t(slab) * (v.ny + 1) + strip % v.ny, z = size_t(strip) * (v.nz + 1) + k % v.nz;
    lo[0] = v.planeX[slab], hi[0] = v.planeX[slab + 1];
    lo[1] = v.planeY[y], hi[1] = v.planeY[y + 1];
    lo[2] = v.planeZ[z], hi[2] = v.planeZ[z + 1];
}

struct AaShdSearchMem
{
    float4   x[kShdMaxSlots];
    uint32_t u[3][kShdMaxSlots];
    uint32_t bits[kShdMaxSlots / 64][kShdBlock];
    uint32_t first[kShdMaxRuns], mask[kShdMaxRuns], at[kShdMaxRuns];
    uint32_t warp[kShdBlock / 32];
};

__global__ void aaShdSearchKernel(AaWaterArrays W, AaListWorkspace ws, AaShdView v, const AaBoxState* __restrict__ d_box, int conditional, AaAccumulators* __restrict__ d_acc)
{
    if (conditional && v.skinFlags[0] == 0u) return;
    AaShdSearchMem& mem = *reinterpret_cast<AaShdSearchMem*>(aaShdMem);
    float4(&s_x)[kShdMaxSlots] = mem.x;
    uint32_t(&s_u)[3][kShdMaxSlots] = mem.u;
    uint32_t(&s_bits)[kShdMaxSlots / 64][kShdBlock] = mem.bits;
    uint32_t(&s_first)[kShdMaxRuns] = mem.first, (&s_mask)[kShdMaxRuns] = mem.mask, (&s_at)[kShdMaxRuns] = mem.at;
    uint32_t(&s_warp)[kShdBlock / 32] = mem.warp;
    const int        brick = blockIdx.x, t = threadIdx.x, T = blockDim.x, lane = t & 31, warp = t >> 5, nWarp = T >> 5;
    const AaBoxState b = *d_box;
    const float      box[3] = {b.box.x, b.box.y, b.box.z}, inv[3] = {b.invBox.x, b.invBox.y, b.invBox.z};
    const int        first = v.brickStart[brick], home = v.brickEnd[brick] - first;
    int              flags = 0;

    // sorted waters go back to their arrays; everybody else reads the staging copy
    for (int k = first + t; k < first + home; k += T)
    {
        const float4 o = ws.d_tmpWO[k];
        W.wO[k] = o, v.refOuter[k] = o;
        W.wH1[k] = ws.d_tmpWH1[k], W.wH2[k] = ws.d_tmpWH2[k];
        W.vO[k] = ws.d_tmpVO[k], W.vH1[k] = ws.d_tmpVH1[k], W.vH2[k] = ws.d_tmpVH2[k];
        W.origIdx[k] = ws.d_tmpOrigIdx[k];
    }

    uint32_t lo[3], hi[3];
    aaShdBrickBins(v, brick, lo, hi);
    const float halo = 0.5f * v.rOuter + kShdMargin, halo2 = halo * halo;
    float       mid[3], half[3];
    for (int d = 0; d < 3; ++d)
    {
        const float step = box[d] * (1.0f / kShdBins);
        mid[d]  = 0.5f * float(lo[d] + hi[d]) * step;
        half[d] = 0.5f * float(hi[d] - lo[d]) * step;
        // a water may be near a brick in one image only, and a pair may be in range in one image only
        if (!(2.0f * (half[d] + halo) < box[d]) || !(2.0f * v.rOuter < box[d])) flags |= kFlagBoxTooSmall;
    }

    // runs of waters to test: this brick, then the bricks nearby in the order of their numbers
    const int own = (home + 31) / 32;
    int       nRun = min(own, kShdMaxRuns);
    for (int r = t; r < nRun; r += T) s_first[r] = uint32_t(first + 32 * r), s_mask[r] = uint32_t(min(32, home - 32 * r));
    for (int q = 0; q < v.nBricks; q += T)
    {
        const int k = q + t;
        uint32_t  runs = 0u;
        int       from = 0, many = 0;
        if (k < v.nBricks && k != brick)
        {
            uint32_t lo1[3], hi1[3];
            aaShdBrickBins(v, k, lo1, hi1);
            float gap2 = 0.0f;
            for (int d = 0; d < 3; ++d)
            {
                const float step = box[d] * (1.0f / kShdBins);
                float       x    = fabsf(0.5f * float(lo1[d] + hi1[d]) * step - mid[d]);
                x                = fminf(x, box[d] - x) - half[d] - 0.5f * float(hi1[d] - lo1[d]) * step;
                x                = fmaxf(x, 0.0f);
                gap2 += x * x;
            }
            from = v.brickStart[k], many = v.brickEnd[k] - from;
            if (gap2 <= halo2 + kShdMargin) runs = uint32_t(many + 31) / 32u;
        }
        uint32_t       at  = runs;
        const uint32_t all = aaShdScan(at, s_warp);
        for (uint32_t r = 0; r < runs; ++r)
        {
            const uint32_t p = uint32_t(nRun) + at + r;
            if (p < uint32_t(kShdMaxRuns)) s_first[p] = uint32_t(from) + 32u * r, s_mask[p] = uint32_t(min(32, many - 32 * int(r)));
        }
        nRun += int(all);
    }
    if (nRun > kShdMaxRuns) flags |= kFlagCellOverflow, nRun = kShdMaxRuns;
    __syncthreads();

    // the waters of a run that are near enough
    for (int r = warp; r < nRun; r += nWarp)
    {
        bool ok = lane < int(s_mask[r]);
        if (ok && r >= own)
        {
            const float4 o    = ws.d_tmpWO[s_first[r] + lane];
            const float  p[3] = {o.x, o.y, o.z};
            float        gap2 = 0.0f;
            for (int d = 0; d < 3; ++d)
            {
                float x = p[d] - mid[d];
                x -= rintf(x * inv[d]) * box[d];
                x = fmaxf(fabsf(x) - half[d], 0.0f);
                gap2 += x * x;
            }
            ok = gap2 <= halo2;
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (lane == 0) s_at[r] = mask;
    }
    __syncthreads();
    for (int r = t; r < nRun; r += T) s_mask[r] = s_at[r];
    __syncthreads();
    int ns = 0;
    for (int q = 0; q < nRun; q += T)
    {
        const int      r   = q + t;
        uint32_t       x   = r < nRun ? __popc(s_mask[r]) : 0u;
        const uint32_t all = aaShdScan(x, s_warp);
        if (r < nRun) s_at[r] = uint32_t(ns) + x;
        ns += int(all);
    }
    if (ns > v.capSlots) flags |= kFlagListOverflow, ns = v.capSlots;
    __syncthreads();
    uint32_t* const slot = v.slot + size_t(brick) * v.capSlots;
    for (int r = warp; r < nRun; r += nWarp)
    {
        const uint32_t mask = s_mask[r];
        const int      s    = int(s_at[r]) + __popc(mask & ((1u << lane) - 1u));
        if ((mask >> lane & 1u) && s < ns)
        {
            const uint32_t w  = s_first[r] + lane;
            const float4   o  = ws.d_tmpWO[w];
            const float    kx = -rintf((o.x - mid[0]) * inv[0]), ky = -rintf((o.y - mid[1]) * inv[1]), kz = -rintf((o.z - mid[2]) * inv[2]);
            slot[s] = w | uint32_t((int(kx) + 1) + 3 * (int(ky) + 1) + 9 * (int(kz) + 1)) << kShdImageBit;
            s_x[s]  = make_float4(o.x + kx * box[0], o.y + ky * box[1], o.z + kz * box[2], 0.0f);
            s_u[0][s] = aaShdFraction(o.x, inv[0]), s_u[1][s] = aaShdFraction(o.y, inv[1]), s_u[2][s] = aaShdFraction(o.z, inv[2]);
        }
    }
    __syncthreads();

    // all pairs of slots once: slot i with the slots i + 1, i + 2, ... half way round
    uint32_t* const row    = v.row + size_t(brick) * (v.capSlots + 1);
    uint16_t* const outerJ = v.outerJ + size_t(brick) * v.capPairs;
    const float     r2max  = v.rOuter * v.rOuter;
    uint32_t        nPair  = 0u;
    for (int i0 = 0; i0 < ns; i0 += T)
    {
        const int i    = i0 + t;
        const int nOff = i < ns ? (ns - 1) / 2 + (((ns & 1) == 0 && i < ns / 2) ? 1 : 0) : 0;
        uint32_t  many = 0u;
        if (nOff > 0)
        {
            const float4   xi = s_x[i];
            const uint32_t ux = s_u[0][i], uy = s_u[1][i], uz = s_u[2][i];
            for (int w = 0; w < nOff; w += 32)
            {
                uint32_t  bits = 0u;
                const int m    = min(32, nOff - w);
                for (int q = 0; q < m; ++q)
                {
                    int j = i + 1 + w + q;
                    if (j >= ns) j -= ns;
                    const float4 xj = s_x[j];
                    const float  dx = xi.x - xj.x, dy = xi.y - xj.y, dz = xi.z - xj.z;
                    if (dx * dx + dy * dy + dz * dz < r2max)
                    {
                        // the midpoint is the same number from both ends: x + floor((y - x) / 2)
                        const uint32_t mx = (ux + uint32_t(int32_t(s_u[0][j] - ux) >> 1)) >> kShdBinShift;
                        const uint32_t my = (uy + uint32_t(int32_t(s_u[1][j] - uy) >> 1)) >> kShdBinShift;
                        const uint32_t mz = (uz + uint32_t(int32_t(s_u[2][j] - uz) >> 1)) >> kShdBinShift;
                        if (mx - lo[0] < hi[0] - lo[0] && my - lo[1] < hi[1] - lo[1] && mz - lo[2] < hi[2] - lo[2]) bits |= 1u << q;
                    }
                }
                s_bits[w >> 5][t] = bits;
                many += __popc(bits);
            }
        }
        uint32_t       at  = many;
        const uint32_t all = aaShdScan(at, s_warp);
        at += nPair;
        if (i < ns) row[i] = min(at, uint32_t(v.capPairs));
        for (int w = 0; w < nOff; w += 32)
        {
            for (uint32_t bits = s_bits[w >> 5][t]; bits; bits &= bits - 1u)
            {
                int j = i + w + __ffs(int(bits));
                if (j >= ns) j -= ns;
                if (at < uint32_t(v.capPairs)) outerJ[at] = uint16_t(j);
                ++at;
            }
        }
        nPair += all;
        __syncthreads();
    }
    if (nPair > uint32_t(v.capPairs)) flags |= kFlagListOverflow, nPair = uint32_t(v.capPairs);
    if (t == 0) row[ns] = nPair, v.slotCount[brick] = ns;
    if (t == 0 && flags) atomicOr(&d_acc->overflowFlags, flags);
}

using AaShdNbr = std::remove_pointer_t<decltype(AaListWorkspace::d_nbrSW)>;

// As aaListBuildSoluteWaterKernel, with the condition and the reference positions.
__global__ void aaShdSoluteWaterKernel(AaSoluteArrays S, const float4* __restrict__ wO, AaShdView v, const AaBoxState* __restrict__ d_box, AaShdNbr* __restrict__ d_nbrSW, int* __restrict__ d_countSW, float rOuterSW, int maxSolWater, int conditional, AaAccumulators* __restrict__ d_acc)
{
    if (conditional && v.skinFlags[0] == 0u) return;
    __shared__ uint32_t s_warp[4];
    const int        s = blockIdx.x, t = threadIdx.x, T = blockDim.x, lane = t & 31;
    const AaBoxState b = *d_box;
    const float4     x = S.xq[s];
    if (t == 0) v.refSol[s] = x;
    AaShdNbr* const list = d_nbrSW + size_t(s) * maxSolWater;
    const float     r2max = rOuterSW * rOuterSW;
    int             n = 0;
    for (int w0 = 0; w0 < v.nWaters; w0 += T)
    {
        const int w   = w0 + t;
        bool      hit = false;
        if (w < v.nWaters)
        {
            const float4 o = wO[w];
            const float3 d = aaMinImage(make_float3(x.x, x.y, x.z), make_float3(o.x, o.y, o.z), b.box, b.invBox);
            hit = d.x * d.x + d.y * d.y + d.z * d.z < r2max;
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) s_warp[t >> 5] = __popc(mask);
        __syncthreads();
        int at = n, all = 0;
        for (int q = 0; q < (T >> 5); ++q)
        {
            const int c = int(s_warp[q]);
            if (q < (t >> 5)) at += c;
            all += c;
        }
        at += __popc(mask & ((1u << lane) - 1u));
        if (hit && at < maxSolWater) list[at] = AaShdNbr(w);
        n += all;
        __syncthreads();
    }
    if (t == 0)
    {
        d_countSW[s] = min(n, maxSolWater);
        if (n > maxSolWater) atomicOr(&d_acc->overflowFlags, int(kFlagListOverflow));
    }
}

// flag: -1 always, 0 as the end of a conditional rebuild, 1 as a conditional prune
__global__ void aaShdPruneKernel(AaWaterArrays W, AaShdView v, const AaBoxState* __restrict__ d_box, int flag, int rebuilt, AaAccumulators* __restrict__ d_acc)
{
    if (flag >= 0 && v.skinFlags[flag] == 0u) return;
    __shared__ float    s_x[3][kShdMaxSlots];
    __shared__ uint32_t s_row[kShdMaxSlots + 1];
    __shared__ uint32_t s_mask[kShdMaxPairs / 32 + kShdMaxSlots];
    __shared__ uint32_t s_len[kShdMaxSlots];
    __shared__ uint32_t s_new[kShdMaxSlots]; // first: is in a pair; then: its place in the inner list
    __shared__ uint32_t s_col[kShdMaxSlots]; // first full column of a slot | its last, shorter one << 16
    __shared__ uint32_t s_class[2][kShdRow];
    __shared__ uint32_t s_warp[kShdBlock / 32];
    const int             brick = blockIdx.x, t = threadIdx.x, T = blockDim.x, lane = t & 31, warp = t >> 5, nWarp = T >> 5;
    const AaBoxState      b = *d_box;
    const int             first = v.brickStart[brick], home = v.brickEnd[brick] - first, ns = v.slotCount[brick];
    const uint32_t* const slot   = v.slot + size_t(brick) * v.capSlots;
    const uint32_t* const row    = v.row + size_t(brick) * (v.capSlots + 1);
    const uint16_t* const outerJ = v.outerJ + size_t(brick) * v.capPairs;

    if (t < kShdRow) s_class[0][t] = 0u, s_class[1][t] = 0u;
    for (int s = t; s <= ns; s += T) s_row[s] = row[s];
    for (int s = t; s < ns; s += T)
    {
        const uint32_t c = slot[s];
        const float4   o = W.wO[c & kShdWaterMask];
        const float3   k = aaShdShift(c, b);
        s_x[0][s] = o.x + k.x, s_x[1][s] = o.y + k.y, s_x[2][s] = o.z + k.z;
        s_new[s] = s < home ? 1u : 0u;
        if (s < home) v.refInner[first + s] = o;
    }
    __syncthreads();

    const float r2max = v.rInner * v.rInner;
    for (int i = warp; i < ns; i += nWarp)
    {
        const uint32_t from = s_row[i], to = s_row[i + 1];
        const float    x = s_x[0][i], y = s_x[1][i], z = s_x[2][i];
        uint32_t       n = 0u, at = (from >> 5) + i;
        for (uint32_t k = from; k < to; k += 32u, ++at)
        {
            bool in = false;
            if (k + lane < to)
            {
                const int   j = outerJ[k + lane];
                const float dx = x - s_x[0][j], dy = y - s_x[1][j], dz = z - s_x[2][j];
                in = dx * dx + dy * dy + dz * dz < r2max;
                if (in) s_new[j] = 1u;
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, in);
            if (lane == 0) s_mask[at] = mask;
            n += __popc(mask);
        }
        if (lane == 0)
        {
            s_len[i] = n;
            if (n) s_new[i] = 1u;
            if (n % kShdRow) atomicAdd(&s_class[0][n % kShdRow], 1u);
        }
    }
    __syncthreads();

    // places: full columns in the order of the slots, then the others, longest first (which of two equally long ones comes first is open)
    uint32_t nActive = 0u, nFull = 0u, nPair = 0u;
    for (int s0 = 0; s0 < ns; s0 += T)
    {
        const int s = s0 + t;
        uint32_t  a = s < ns ? s_new[s] : 0u, f = s < ns ? s_len[s] / kShdRow : 0u, p = s < ns ? s_len[s] : 0u;
        const bool     used = a != 0u;
        const uint32_t allA = aaShdScan(a, s_warp), allF = aaShdScan(f, s_warp), allP = aaShdScan(p, s_warp);
        if (s < ns) s_new[s] = used ? nActive + a : 0xffffffffu, s_col[s] = nFull + f;
        nActive += allA, nFull += allF, nPair += allP;
    }
    __syncthreads();
    uint32_t nCol = nFull;
    for (int k = 1; k < kShdRow; ++k) nCol += s_class[0][k];
    const bool fits = nActive <= uint32_t(v.capActive) && nCol <= uint32_t(v.capCols);
    __syncthreads();
    if (fits)
    {
        for (int s = t; s < ns; s += T)
        {
            const uint32_t rest = s_len[s] % kShdRow;
            if (rest)
            {
                uint32_t c = nFull + atomicAdd(&s_class[1][rest], 1u);
                for (uint32_t k = rest + 1u; k < uint32_t(kShdRow); ++k) c += s_class[0][k];
                s_col[s] |= c << 16;
            }
            if (s_new[s] != 0xffffffffu) v.active[size_t(brick) * v.capActive + s_new[s]] = slot[s];
        }
        __syncthreads();
        uint32_t* const head = v.head + size_t(brick) * v.capCols;
        uint16_t* const cols = reinterpret_cast<uint16_t*>(v.cols + size_t(brick) * 2u * v.capCols);
        for (int i = warp; i < ns; i += nWarp)
        {
            const uint32_t len = s_len[i], from = s_row[i], to = s_row[i + 1], full = len / kShdRow, rest = len % kShdRow, me = s_new[i];
            const uint32_t col = s_col[i] & 0xffffu, end = s_col[i] >> 16;
            for (uint32_t c = lane; c < full; c += 32u) head[col + c] = me | uint32_t(kShdRow) << 16;
            if (lane == 0 && rest) head[end] = me | rest << 16;
            uint32_t n = 0u, at = (from >> 5) + i;
            for (uint32_t k = from; k < to && n < len; k += 32u, ++at)
            {
                const uint32_t mask = s_mask[at];
                if (mask >> lane & 1u)
                {
                    const uint32_t p = n + __popc(mask & ((1u << lane) - 1u)), c = p / kShdRow;
                    cols[aaShdColumnPlace(c < full ? col + c : end, p % kShdRow)] = uint16_t(s_new[outerJ[k + lane]]);
                }
                n += __popc(mask);
            }
        }
    }
    if (t == 0)
    {
        v.inner[brick] = fits ? make_int4(int(nActive), int(nCol), int(nPair), home) : make_int4(0, 0, 0, 0);
        if (!fits) atomicOr(&d_acc->overflowFlags, int(kFlagListOverflow));
        // the last block clears the flags: all others have read them by then
        if (atomicAdd(v.done, 1) == v.nBricks - 1)
        {
            *v.done = 0;
            if (rebuilt) v.skinFlags[0] = 0u, v.skinFlags[2] = 0u;
            v.skinFlags[1] = 0u, v.skinFlags[3] = 0u;
        }
    }
}

// Both maxima grow until the lists are made again. A sum of two ways above a skin needs one of them above its share, so every atom can be
// judged alone: 2 * way of an oxygen against its skin, and a solute atom against what the oxygens leave of the solute-water skin.
__global__ void aaShdSkinKernel(AaWaterArrays W, AaSoluteArrays S, AaShdView v)
{
    __shared__ float s_max[2][kShdBlock / 32];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, k = int(blockIdx.x * blockDim.x) + t;
    float     way[2] = {0.0f, 0.0f};
    bool      again  = false;
    if (k < v.nWaters)
    {
        const float4 o = W.wO[k], p = v.refOuter[k], q = v.refInner[k];
        way[0] = (o.x - p.x) * (o.x - p.x) + (o.y - p.y) * (o.y - p.y) + (o.z - p.z) * (o.z - p.z);
        way[1] = (o.x - q.x) * (o.x - q.x) + (o.y - q.y) * (o.y - q.y) + (o.z - q.z) * (o.z - q.z);
    }
    else if (k - v.nWaters < v.nSolute)
    {
        const float4 x = S.xq[k - v.nWaters], p = v.refSol[k - v.nWaters];
        const float  limit = v.skinSW - 0.5f * v.skinOuter;
        again = !((x.x - p.x) * (x.x - p.x) + (x.y - p.y) * (x.y - p.y) + (x.z - p.z) * (x.z - p.z) < limit * limit);
    }
    // written so that a NaN asks for new lists
    const float a = fminf(v.skinOuter, 2.0f * v.skinSW), i = v.skinInner;
    again         = again || (k < v.nWaters && !(4.0f * way[0] < a * a));
    const bool prune = k < v.nWaters && !(4.0f * way[1] < i * i);
    if (__any_sync(0xffffffffu, again) && lane == 0) v.skinFlags[0] = 1u;
    if (__any_sync(0xffffffffu, prune) && lane == 0) v.skinFlags[1] = 1u;
    for (int d = 0; d < 2; ++d)
    {
        for (int o = 16; o > 0; o >>= 1) way[d] = fmaxf(way[d], __shfl_xor_sync(0xffffffffu, way[d], o));
        if (lane == 0) s_max[d][warp] = way[d];
    }
    __syncthreads();
    if (t < 2)
    {
        float m = 0.0f;
        for (int q = 0; q < int(blockDim.x >> 5); ++q) m = fmaxf(m, s_max[t][q]);
        atomicMax(&v.skinFlags[2 + t], __float_as_uint(sqrtf(m)));
    }
}

// Pairs of atoms below rc between two waters, the same number whichever comes first.
AA_D int aaShdHits(const AaWaterArrays& W, uint32_t i, uint32_t j, const AaBoxState& b, float rc2, float rOO2)
{
    const uint32_t p = i < j ? i : j, q = i < j ? j : i;
    const float4   x = W.wO[p], y = W.wO[q];
    const float    k[3] = {rintf((x.x - y.x) * b.invBox.x) * b.box.x, rintf((x.y - y.y) * b.invBox.y) * b.box.y, rintf((x.z - y.z) * b.invBox.z) * b.box.z};
    const float    d[3] = {x.x - k[0] - y.x, x.y - k[1] - y.y, x.z - k[2] - y.z};
    if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] >= rOO2) return 0;
    const float4 u[3] = {x, W.wH1[p], W.wH2[p]}, v[3] = {y, W.wH1[q], W.wH2[q]};
    int          n = 0;
    for (int a = 0; a < 3; ++a)
    {
        for (int c = 0; c < 3; ++c)
        {
            const float e[3] = {u[a].x - k[0] - v[c].x, u[a].y - k[1] - v[c].y, u[a].z - k[2] - v[c].z};
            n += e[0] * e[0] + e[1] * e[1] + e[2] * e[2] < rc2 ? 1 : 0;
        }
    }
    return n;
}

AA_D uint32_t aaShdHash(uint32_t x)
{
    x = (x ^ x >> 16) * 0x7feb352du;
    x = (x ^ x >> 15) * 0x846ca68bu;
    return x ^ x >> 16;
}

// First what the inner list holds, for both waters of every pair.
__global__ void aaShdAuditListKernel(AaWaterArrays W, AaShdView v, const AaBoxState* __restrict__ d_box, float rc2, float rOO2, int* __restrict__ d_auditPasses)
{
    const size_t     brick = blockIdx.x;
    const int        nCol = v.inner[brick].y;
    const AaBoxState b = *d_box;
    if (brick == 0 && threadIdx.x == 0) atomicAdd(d_auditPasses, 1);
    const uint32_t* const active = v.active + brick * v.capActive;
    const uint16_t* const cols   = reinterpret_cast<const uint16_t*>(v.cols + brick * 2u * v.capCols);
    for (int c = threadIdx.x; c < nCol; c += blockDim.x)
    {
        const uint32_t head = v.head[brick * v.capCols + c], i = active[head & 0xffffu] & kShdWaterMask;
        for (uint32_t k = 0; k < head >> 16; ++k)
        {
            const uint32_t j = active[cols[aaShdColumnPlace(uint32_t(c), k)]] & kShdWaterMask;
            const uint32_t n = uint32_t(aaShdHits(W, i, j, b, rc2, rOO2));
            if (n)
            {
                atomicAdd(&v.seen[i], n), atomicAdd(&v.seen[j], n);
                atomicAdd(&v.seen[size_t(v.nWaters) + i], n * aaShdHash(j)), atomicAdd(&v.seen[size_t(v.nWaters) + j], n * aaShdHash(i));
            }
        }
    }
}

// Then what every water really has. A pair that is missing for one and double for another shows in the hash.
__global__ void aaShdAuditAllKernel(AaWaterArrays W, AaShdView v, const AaBoxState* __restrict__ d_box, float rc2, float rOO2, AaAccumulators* __restrict__ d_acc)
{
    const int        lane = threadIdx.x & 31, i = int(blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const AaBoxState b = *d_box;
    if (i >= v.nWaters) return; // whole warps
    uint32_t n = 0u, hash = 0u;
    for (int j = lane; j < v.nWaters; j += 32)
    {
        const uint32_t m = j != i ? uint32_t(aaShdHits(W, uint32_t(i), uint32_t(j), b, rc2, rOO2)) : 0u;
        n += m, hash += m * aaShdHash(uint32_t(j));
    }
    for (int o = 16; o > 0; o >>= 1) n += __shfl_xor_sync(0xffffffffu, n, o), hash += __shfl_xor_sync(0xffffffffu, hash, o);
    if (lane == 0)
    {
        const size_t   at   = size_t(v.nWaters) + i;
        const uint32_t list = v.seen[i];
        const bool     same = hash == v.seen[at];
        v.seen[i] = 0u, v.seen[at] = 0u;
        if (list < n || (list == n && !same)) atomicAdd(&d_acc->missedPairs, max(int(n - list), 1)), atomicOr(&d_acc->overflowFlags, int(kFlagListStale));
        if (list > n || (list == n && !same)) atomicAdd(&d_acc->dupPairs, max(int(list - n), 1)), atomicOr(&d_acc->overflowFlags, int(kFlagListDup));
    }
}

// Waters expected within `far` around a box of the edges e, by volume.
inline double aaShdAround(const double e[3], double far, double density)
{
    return density * (e[0] * e[1] * e[2] + 2.0 * far * (e[0] * e[1] + e[1] * e[2] + e[2] * e[0]) + kPi * far * far * (e[0] + e[1] + e[2]) + 4.0 / 3.0 * kPi * far * far * far);
}

// The same where the box also holds solute or vacuum. Bricks hold equal numbers of waters, so where the water is as dense as in the bulk they
// are smaller than the mean brick: along one edge (a slab) or along all (a droplet). The worst of these cases counts.
constexpr double kShdBulk = 34.0; // waters per nm^3
inline double aaShdAroundDense(const double e[3], double far, double density)
{
    const double bulk = std::max(density, kShdBulk), less = density / bulk;
    double       most = 0.0;
    for (int d = 0; d < 4; ++d)
    {
        double q[3] = {e[0], e[1], e[2]};
        for (int k = 0; k < 3; ++k) q[k] *= d == k ? less : d == 3 ? std::cbrt(less) : 1.0;
        most = std::max(most, aaShdAround(q, far, bulk));
    }
    return most;
}

constexpr int kShdActiveSmall = 480; // sizes of the inner list that the force kernel is built for
constexpr int kShdActiveLarge = 704;

// Bricks along x, y, z: as many as the SMs can work on at a time, with short edges. False if the box is too small.
inline bool aaShdPickGrid(int nWaters, const AaBoxState& box, int smCount, double rOuter, double rInner, int watersPerBrick, int32_t (&grid)[3])
{
    const double L[3] = {box.box.x, box.box.y, box.box.z}, density = nWaters / (L[0] * L[1] * L[2]);
    int          least[3];
    for (int d = 0; d < 3; ++d)
    {
        if (!(L[d] > 2.0 * rOuter)) return false;
        least[d] = std::max(2, int(std::ceil(1.15 * L[d] / (L[d] - rOuter - 0.01))));
    }
    const double pairs = 0.5 * nWaters * density * 4.0 / 3.0 * kPi * rInner * rInner * rInner;
    double       best  = 1e300;
    for (int x = least[0]; x <= 128 && L[0] / x > 0.5; ++x)
    {
        for (int y = least[1]; y <= 128 && L[1] / y > 0.5; ++y)
        {
            for (int z = least[2]; z <= 128 && L[2] / z > 0.5; ++z)
            {
                const double e[3] = {L[0] / x, L[1] / y, L[2] / z}, n = double(x) * y * z;
                const double active = 0.88 * aaShdAroundDense(e, 0.5 * rInner, density);
                if (1.12 * active > kShdActiveLarge || 1.12 * aaShdAroundDense(e, 0.5 * rOuter, density) > kShdMaxSlots || 1.3 * nWaters / n > kShdMaxHome) continue;
                double cost = std::ceil(n / smCount) * (1.1 * pairs / n + 0.5 * active + 1000.0);
                if (watersPerBrick > 0) cost = std::fabs(nWaters / n / watersPerBrick - 1.0) + 1e-4 * active;
                if (cost < best) best = cost, grid[0] = x, grid[1] = y, grid[2] = z;
            }
        }
    }
    return best < 1e300;
}

inline void destroyShdListWorkspace(AaShdListWorkspace& sws)
{
    if (sws.impl)
    {
        for (void* p : sws.impl->memory) cudaFree(p);
        delete sws.impl;
    }
    sws = AaShdListWorkspace{};
}

// Once, before a graph is captured. The box gives the bricks their shape; later it may change as far as a barostat takes it.
inline bool allocateShdListWorkspace(AaShdListWorkspace& sws, int32_t nWaters, int32_t nSolute, const AaListConfig& lcfg, const AaPhysicsParams& params, const AaBoxState& box0, int device = 0)
{
    const AaShdListConfig asked = sws.cfg;
    destroyShdListWorkspace(sws);
    sws.cfg     = asked;
    sws.nWaters = nWaters, sws.nSolute = nSolute;
    sws.cfg.rOuterOO = lcfg.rOuterOO, sws.cfg.rInnerOO = lcfg.rInnerOO;
    sws.cfg.skinOuterOO = lcfg.bufOuterOO, sws.cfg.skinInnerOO = lcfg.bufInnerOO, sws.cfg.skinOuterSW = lcfg.bufOuterSW;
    if (nWaters <= 0) return true;
    if (nWaters > int32_t(kShdWaterMask) || !(box0.volume > 0.0f)) return false;
    if (cudaDeviceGetAttribute(&sws.smCount, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&sws.smemLimit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) return false;
    int32_t(&grid)[3] = sws.cfg.grid;
    if (grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0)
    {
        if (!aaShdPickGrid(nWaters, box0, sws.smCount, lcfg.rOuterOO, lcfg.rInnerOO, sws.cfg.watersPerBrick, grid)) return false;
    }
    sws.nBricks = sws.maxBricks = grid[0] * grid[1] * grid[2];

    sws.impl     = new AaShdListWorkspace::Impl;
    AaShdView& v = sws.impl->v;
    v.nWaters = nWaters, v.nSolute = nSolute, v.nBricks = sws.nBricks;
    v.nx = grid[0], v.ny = grid[1], v.nz = grid[2];
    const double e[3]    = {double(box0.box.x) / v.nx, double(box0.box.y) / v.ny, double(box0.box.z) / v.nz};
    const double density = nWaters / (double(box0.box.x) * box0.box.y * box0.box.z);
    const double pairs   = 0.5 * nWaters * std::max(density, kShdBulk) * 4.0 / 3.0 * kPi / v.nBricks;
    const auto   even    = [](double n, int most) { return int32_t(std::min<int64_t>((int64_t(n) + 32) / 32 * 32, most)); };
    v.capSlots  = even(1.2 * aaShdAroundDense(e, 0.5 * lcfg.rOuterOO, density), kShdMaxSlots);
    v.capPairs  = even(1.5 * pairs * std::pow(double(lcfg.rOuterOO), 3) + 256.0, kShdMaxPairs);
    v.capActive = 1.12 * 0.88 * aaShdAroundDense(e, 0.5 * lcfg.rInnerOO, density) <= kShdActiveSmall ? kShdActiveSmall : kShdActiveLarge;
    v.capCols   = even(1.5 * pairs * std::pow(double(lcfg.rInnerOO), 3) / kShdRow + v.capActive, 65504);

    bool       ok   = true;
    const auto make = [&](auto*& p, size_t n) {
        void* q = nullptr;
        ok      = ok && cudaMalloc(&q, std::max<size_t>(n, 1) * sizeof(*p)) == cudaSuccess;
        if (q) sws.impl->memory.push_back(q);
        p = static_cast<std::remove_reference_t<decltype(p)>>(q);
    };
    const size_t nb = size_t(v.nBricks), strips = size_t(v.nx) * v.ny;
    make(v.planeX, size_t(v.nx) + 1), make(v.startX, size_t(v.nx) + 1);
    make(v.planeY, size_t(v.nx) * (v.ny + 1)), make(v.startY, size_t(v.nx) * (v.ny + 1));
    make(v.planeZ, strips * (v.nz + 1)), make(v.startZ, strips * (v.nz + 1));
    make(v.hist, (1 + v.nx + strips) * kShdBins), make(v.part, (1 + v.nx + strips) * kShdBins);
    make(v.order, size_t(nWaters)), make(v.filled, nb);
    make(v.brickStart, nb), make(v.brickEnd, nb);
    make(v.slotCount, nb), make(v.slot, nb * v.capSlots), make(v.row, nb * (v.capSlots + 1)), make(v.outerJ, nb * v.capPairs);
    make(v.inner, nb), make(v.active, nb * v.capActive), make(v.head, nb * v.capCols), make(v.cols, nb * 2 * v.capCols);
    make(v.refOuter, size_t(nWaters)), make(v.refInner, size_t(nWaters)), make(v.refSol, size_t(std::max(nSolute, 0)));
    make(v.skinFlags, 4), make(v.done, 1), make(v.seen, size_t(nWaters) * 2);
    make(sws.impl->ewald, size_t(kEwaldLutSize));
    std::vector<float2> table(kEwaldLutSize);
    aaBuildEwaldG2LutHost(table.data(), params.ewaldBeta, params.rc);
    sws.impl->beta = params.ewaldBeta, sws.impl->rc = params.rc;
    ok = ok && cudaMemcpy(sws.impl->ewald, table.data(), table.size() * sizeof(float2), cudaMemcpyHostToDevice) == cudaSuccess;
    ok = ok && cudaMemset(v.seen, 0, size_t(nWaters) * 2 * sizeof(uint32_t)) == cudaSuccess;
    ok = ok && cudaMemset(v.skinFlags, 0, 4 * sizeof(uint32_t)) == cudaSuccess && cudaMemset(v.done, 0, sizeof(int32_t)) == cudaSuccess;
    ok = ok && cudaFuncSetAttribute(aaShdSearchKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(AaShdSearchMem))) == cudaSuccess;
    ok = ok && cudaMemset(v.inner, 0, nb * sizeof(int4)) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    if (!ok)
    {
        destroyShdListWorkspace(sws);
        return false;
    }
    sws.d_brickStart = v.brickStart, sws.d_brickEnd = v.brickEnd;
    sws.d_refWO_outer = v.refOuter, sws.d_refWO_inner = v.refInner, sws.d_refSol_outer = v.refSol, sws.d_skinFlags = v.skinFlags;
    return true;
}

inline AaShdView aaShdViewFor(const AaShdListWorkspace& sws, const AaListConfig& lcfg)
{
    AaShdView v = sws.impl->v;
    v.rOuter = lcfg.rOuterOO, v.rInner = lcfg.rInnerOO;
    v.skinOuter = lcfg.bufOuterOO, v.skinInner = lcfg.bufInnerOO, v.skinSW = lcfg.bufOuterSW;
    return v;
}

// Sorts the waters and makes both lists and listWs.d_nbrSW. Can be captured in a graph; no host synchronization. With `conditional` the kernels
// return at once while d_skinFlags[0] is 0 (five empty launches).
inline void launchShdFullRebuild(AaWaterArrays W, AaSoluteArrays S, AaListWorkspace& listWs, AaShdListWorkspace& sws, const AaBoxState* d_box, const AaListConfig& lcfg, AaAccumulators* d_acc, cudaStream_t stream, bool conditional = false)
{
    if (W.nWaters <= 0 || !sws.impl) return;
    const AaShdView v = aaShdViewFor(sws, lcfg);
    const int       c = conditional ? 1 : 0;
    aaShdPlanKernel<<<1, 512, 0, stream>>>(W, v, d_box, c);
    aaShdSortKernel<<<v.nBricks, kShdBlock, 0, stream>>>(W, listWs, v, d_box, c, d_acc);
    aaShdSearchKernel<<<v.nBricks, kShdBlock, sizeof(AaShdSearchMem), stream>>>(W, listWs, v, d_box, c, d_acc);
    if (S.nSolute > 0)
    {
        aaShdSoluteWaterKernel<<<S.nSolute, 128, 0, stream>>>(S, W.wO, v, d_box, listWs.d_nbrSW, listWs.d_countSW, lcfg.rOuterSW, lcfg.maxSolWater, c, d_acc);
    }
    aaShdPruneKernel<<<v.nBricks, kShdBlock, 0, stream>>>(W, v, d_box, conditional ? 0 : -1, 1, d_acc);
}

// Makes the inner list again from the outer one; no water changes its place. With `conditional` only if d_skinFlags[1] is set.
inline void launchShdPrune(AaWaterArrays W, AaShdListWorkspace& sws, const AaBoxState* d_box, const AaListConfig& lcfg, AaAccumulators* d_acc, cudaStream_t stream, bool conditional = false)
{
    if (W.nWaters <= 0 || !sws.impl) return;
    const AaShdView v = aaShdViewFor(sws, lcfg);
    aaShdPruneKernel<<<v.nBricks, kShdBlock, 0, stream>>>(W, v, d_box, conditional ? 1 : -1, 0, d_acc);
}

inline void launchShdCheckSkin(AaWaterArrays W, AaSoluteArrays S, AaShdListWorkspace& sws, const AaBoxState* /*d_box*/, const AaListConfig& lcfg, cudaStream_t stream)
{
    if (W.nWaters <= 0 || !sws.impl) return;
    const AaShdView v = aaShdViewFor(sws, lcfg);
    aaShdSkinKernel<<<(v.nWaters + v.nSolute + kShdBlock - 1) / kShdBlock, kShdBlock, 0, stream>>>(W, S, v);
}

// Compares the inner list with all pairs of atoms below rc (rOO_check2: square of a distance beyond which two waters have none). What is
// missing is added to missedPairs and sets kFlagListStale, what is double to dupPairs and sets kFlagListDup, counted once for each water.
inline void launchShdAuditBoundary(AaWaterArrays W, const AaBoxState* d_box, const AaShdListWorkspace& sws, float rc2, float rOO_check2, AaAccumulators* d_acc, int* d_auditPasses, cudaStream_t stream)
{
    if (W.nWaters <= 0 || !sws.impl) return;
    const AaShdView& v = sws.impl->v;
    aaShdAuditListKernel<<<v.nBricks, kShdBlock, 0, stream>>>(W, v, d_box, rc2, rOO_check2, d_auditPasses);
    aaShdAuditAllKernel<<<(v.nWaters + 3) / 4, 128, 0, stream>>>(W, v, d_box, rc2, rOO_check2, d_acc);
}

// Every pair of waters that launchShdWaterHalfNb evaluates, as two numbers soluteOffset + hOrig[water], and the outer pairs if asked for.
inline void exportShdWaterPairsHost(const AaShdListWorkspace& sws, const std::vector<int32_t>& hOrig, int32_t soluteOffset, std::vector<int32_t>& innerPairsOut, std::vector<int32_t>* outerPairsOut = nullptr)
{
    if (!sws.impl) return;
    const AaShdView& v    = sws.impl->v;
    const auto       copy = [](const auto* p, size_t n) {
        std::vector<std::remove_const_t<std::remove_pointer_t<decltype(p)>>> h(n);
        if (cudaMemcpy(h.data(), p, n * sizeof(*p), cudaMemcpyDeviceToHost) != cudaSuccess) h.clear();
        return h;
    };
    cudaDeviceSynchronize();
    const size_t nb = size_t(v.nBricks);
    const auto   id = [&](uint32_t slot) { return soluteOffset + hOrig[slot & kShdWaterMask]; };
    {
        const auto inner = copy(v.inner, nb);
        const auto active = copy(v.active, nb * v.capActive), head = copy(v.head, nb * v.capCols);
        const auto cols = copy(v.cols, nb * 2 * v.capCols);
        for (size_t b = 0; b < inner.size() && b < cols.size(); ++b)
        {
            const uint32_t* const a = active.data() + b * v.capActive;
            const uint16_t* const c = reinterpret_cast<const uint16_t*>(cols.data() + b * 2 * v.capCols);
            for (int k = 0; k < inner[b].y; ++k)
            {
                const uint32_t h = head[b * v.capCols + k];
                for (uint32_t q = 0; q < h >> 16; ++q)
                {
                    const size_t place = (size_t(k >> 5) * 64 + (q >> 3) * 32 + (k & 31)) * 8 + (q & 7);
                    innerPairsOut.push_back(id(a[h & 0xffffu])), innerPairsOut.push_back(id(a[c[place]]));
                }
            }
        }
    }
    if (outerPairsOut)
    {
        const auto count = copy(v.slotCount, nb);
        const auto slot = copy(v.slot, nb * v.capSlots), row = copy(v.row, nb * (v.capSlots + 1));
        const auto outerJ = copy(v.outerJ, nb * v.capPairs);
        for (size_t b = 0; b < count.size() && b < nb && !outerJ.empty(); ++b)
        {
            const uint32_t* const s = slot.data() + b * v.capSlots;
            const uint32_t* const r = row.data() + b * (v.capSlots + 1);
            for (int i = 0; i < count[b]; ++i)
            {
                for (uint32_t k = r[i]; k < r[i + 1]; ++k) outerPairsOut->push_back(id(s[i])), outerPairsOut->push_back(id(s[outerJ[b * v.capPairs + k]]));
            }
        }
    }
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V2_SHD_LIST_CUH
