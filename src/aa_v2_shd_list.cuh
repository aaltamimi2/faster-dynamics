// AA-V2 water half list on the GPU (ATLAS): whole waters in bricks, every pair of waters exactly once.
//
// A brick is one block of the force kernel (aa_v2_water_half_nb.cuh). Planes cut the box into bricks of about equal volume: slabs in x,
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
#include <utility>
#include <vector>

// The skin check looks ahead: a prune check every 5 steps and a rebuild check every 10 are enough.
#define GMX5X_AA_SHD_SKIN_CADENCE_5_10 1

namespace gmx5x
{
namespace aa
{

constexpr int kShdPruneSteps   = 5;  // most steps from one check of the inner list to the next
constexpr int kShdRebuildSteps = 10; // the same for the outer list

struct AaShdListConfig
{
    float   rOuterOO       = 1.6515f; // rc + 2*dOH + bufOuterOO
    float   rInnerOO       = 1.4465f; // rc + 2*dOH + bufInnerOO
    float   skinOuterOO    = 0.26f;   // rebuild when the two longest ways of oxygens may add up to this before the next check
    float   skinInnerOO    = 0.055f;  // prune, the same
    float   skinOuterSW    = 0.36f;   // rebuild when the longest ways of a solute atom and of an oxygen may add up to this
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
    uint32_t* d_skinFlags    = nullptr; // [4]: rebuild needed, prune needed, longest way of an oxygen since rebuild and since prune at the last check (float bits)

    struct Impl;
    Impl* impl = nullptr;
};

// The skins that suit this list, for the time step of params: the inner list lasts for 5 steps, the outer one for about 50 (2 fs) or 30 (4 fs).
// The engine has to use them: with the inner skin of makeDefaultListConfig a run at 4 fs would soon stop with kFlagListStale.
inline AaListConfig aaShdListConfig(AaListConfig c, const AaPhysicsParams& params)
{
    const float x = params.dt > 0.003f ? 1.0f : 0.0f;
    c.bufInnerOO = 0.075f + 0.015f * x, c.bufOuterOO = 0.36f + 0.14f * x, c.bufOuterSW = 0.42f + 0.14f * x;
    c.rInnerOO = params.rc + 2.0f * params.dOH + c.bufInnerOO, c.rOuterOO = params.rc + 2.0f * params.dOH + c.bufOuterOO;
    c.rOuterSW = params.rc + params.dOH + c.bufOuterSW;
    return c;
}

#ifdef __CUDACC__

constexpr int      kShdMaxHome   = 512;         // waters of a brick
constexpr int      kShdMaxSlots  = 1472;        // waters that a brick sees in the outer list
constexpr int      kShdMaxRuns   = 1024;        // runs of up to 32 waters that a brick tests
constexpr int      kShdMaxCells  = 16384;       // cells of the outer list of a brick
constexpr int      kShdCell      = 7;           // partners in a cell
constexpr int      kShdRow       = 16;          // partners in a column
constexpr int      kShdBinShift  = 20;          // planes lie on multiples of 2^20
constexpr int      kShdBins      = 4096;
constexpr float    kShdMove      = 0.08f;       // how far a plane may leave its place in an even grid, in widths of a brick
constexpr int      kShdBlock     = 256;         // threads of the small list kernels; the others: see aaShdThreads
constexpr int      kShdMostWarps = 32;          // of a block
constexpr int      kShdGroups    = kShdMaxSlots / 32;
constexpr int      kShdImageBit  = 27;          // a slot: water in the lower bits, periodic image above
constexpr uint32_t kShdWaterMask = (1u << kShdImageBit) - 1u;
constexpr float    kShdMargin    = 1.0e-4f;     // nm, far above the rounding of a position
constexpr float    kShdHaste     = 0.35f;       // nm/ps, see aaShdSkinKernel
constexpr float    kShdSwing     = 0.03f;       // nm, by which a hydrogen of the solute swings
constexpr float    kShdLate      = 0.02f;       // nm, by which the ways may exceed a skin before the run stops
constexpr int      kShdWays      = 8;
static_assert(kShdMaxSlots < 65536, "places in a brick are kept in 16 bits, those of the inner list for a moment in 10");
static_assert((uint64_t(kShdBins) << kShdBinShift) == (uint64_t(1) << 32), "bins cover the box");

// What the kernels get.
struct AaShdView
{
    int32_t nWaters, nSolute, nBricks;
    int32_t nx, ny, nz;
    int32_t capHome;              // waters of a brick
    int32_t capSlots, capCells;   // of a brick in the outer list
    int32_t capActive, capCols, capInner; // of a brick in the inner list: waters, columns, pairs
    float   rOuter, rInner;
    float   rMiddle, rFar;        // where these kinds of pairs begin
    float   skinOuter, skinInner, skinSW;
    float   dt;
    // planes in bins, and the first water behind each of them
    uint32_t* planeX;   // [nx + 1]; planeY and planeZ follow behind it
    uint32_t* planeY;   // [nx][ny + 1]
    uint32_t* planeZ;   // [nx * ny][nz + 1]
    uint32_t* order;    // [nBricks][capHome] waters of each brick
    uint32_t* filled;   // [nBricks] how many; zero between two rebuilds
    int32_t*  brickStart;
    int32_t*  brickEnd;
    // outer list
    int32_t*  slotCount; // [nBricks]
    int32_t*  cellCount; // [nBricks]
    uint32_t* slot;      // [nBricks][capSlots]
    uint4*    cell;      // [nBricks][capCells] eight 16-bit places: a water, then seven partners (capSlots: none)
    // inner list
    int4*     inner;     // [nBricks] active slots, columns, pairs, waters of its own
    int4*     parts;     // [nBricks][2] chunks of near pairs, those with more than 8 rows, the same for middle pairs | for far pairs
    uint32_t* active;    // [nBricks][capActive]
    uint32_t* head;      // [nBricks][capCols] place of i | partners << 16; near pairs, middle, far, each kind with whole chunks, the longest first
    uint4*    cols;      // [nBricks][2 * capCols] in chunks of 32 columns: the first 8 partners of each, then the last 8
    // guard
    float4*   refOuter;
    float4*   refInner;
    float4*   refSol;
    uint32_t* skinFlags;
    uint32_t* ways;      // [kShdWays][2] longest and second longest of each kind (float bits); zero between two checks
    int32_t*  stale;     // [1] a list has not lasted until the last step before a check
    int32_t*  done;      // [1] blocks of the last kernel that are through
    uint32_t* seen;      // [2][nWaters] audit: pairs of atoms below rc in the list, and their hash; zero between two audits
};

// What the erf part of the Ewald sum takes away, for unit charges, as polynomials in t = scale * r^2 - 1, which is -1 at r = 0 and 1 at the
// cutoff: the direct force over r is 1/r^3 - force(t), the direct energy 1/r - energy(t).
constexpr int kShdDegree = 12;
struct AaShdFit
{
    float scale, force[kShdDegree + 1], energy[kShdDegree + 1];
};

// Pairs of waters, by the distance of their oxygens at the prune. Between atoms that are not close the whole force is a smooth function of r^2: a
// polynomial without a square root gives it, with fewer terms the longer the shortest distance is. In a middle pair no two atoms come nearer than
// AaShdSmoothFit::r0 before the next prune; in a far pair the oxygens are out of reach, only hydrogens can be within the cutoff of each other.
enum AaShdKind : int
{
    kShdNearPair   = 0,
    kShdMiddlePair = 1,
    kShdFarPair    = 2,
    kShdKinds      = 3,
};

// Force over r, with the charges, as a polynomial in u = r^2 - at up to the cutoff (u = most). Unit: 2^-14 kJ/mol/nm^2, see aa_v2_water_half_nb.cuh.
template<int Degree>
struct AaShdSmooth
{
    float at, most, c[Degree + 1];
};

struct AaShdSmoothFit
{
    float          r0; // 0: these parameters allow no such pairs
    AaShdSmooth<6> oo; // with Lennard-Jones
    AaShdSmooth<7> oh;
    AaShdSmooth<9> hh;
    AaShdSmooth<4> far; // two hydrogens of a far pair
};
constexpr double kShdSmoothError = 2.0e-7; // of these polynomials, as a share of the Coulomb force between the two charges

struct AaShdListWorkspace::Impl
{
    AaShdView          v{};
    float2*            ewald = nullptr;           // table of the direct Ewald force for beta and rc
    AaShdFit           fit{};                     // the same as polynomials
    AaShdSmoothFit     smooth{};
    AaPhysicsParams    params{};                  // what these were made for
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
template<typename U>
AA_D U aaShdScan(U& x, U* __restrict__ s_warp)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nWarp = blockDim.x >> 5;
    U         y    = x;
    for (int o = 1; o < 32; o <<= 1)
    {
        const U z = __shfl_up_sync(0xffffffffu, y, o);
        if (lane >= o) y += z;
    }
    if (lane == 31) s_warp[warp] = y;
    __syncthreads();
    U below = 0, all = 0;
    for (int q = 0; q < nWarp; ++q)
    {
        const U z = s_warp[q];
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

AA_HD int aaShdPlaneCount(const AaShdView& v)
{
    return v.nx + 1 + v.nx * (v.ny + 1) + v.nx * v.ny * (v.nz + 1);
}

// Shared memory of aaShdPlanKernel: all planes, the pairs of slabs and strips.
AA_HD size_t aaShdPlanBytes(const AaShdView& v)
{
    return (size_t(aaShdPlaneCount(v)) + size_t(v.nx) + size_t(v.nx) * v.ny) * sizeof(uint32_t);
}

// Which of the parts between the planes x belongs to. No plane is far from its place in an even grid.
AA_D int aaShdPart(uint32_t x, const uint32_t* __restrict__ plane, int parts)
{
    int p = int(x * uint32_t(parts) >> (32 - kShdBinShift));
    if (p + 1 < parts && plane[p + 1] <= x) ++p;
    if (plane[p] > x) --p;
    return p;
}

// Puts every water into a brick. The planes between the bricks are spaced evenly, so no brick is much larger than the others, not even beside a
// hole in the water. But the force kernel is only through when its fullest brick is: so each plane moves a little, by at most kShdMove, to give the
// bricks equal numbers of pairs, as counted at the last prune. In water the fullest one then has 1.02 times the mean instead of 1.08. A brick with
// few pairs counts as much as an average one, else the planes would move into a hole and make other bricks of the same slab too large (ORION).
__global__ void aaShdPlanKernel(AaWaterArrays W, AaShdView v, const AaBoxState* __restrict__ d_box, int conditional, AaAccumulators* __restrict__ d_acc)
{
    if (conditional && v.skinFlags[0] == 0u) return;
    __shared__ uint32_t s_warp[kShdBlock / 32];
    __shared__ uint32_t s_last;
    __shared__ unsigned long long s_sum[2]; // of the pairs of all bricks, in units of 64, and of their squares
    const int        t = threadIdx.x, T = blockDim.x, strips = v.nx * v.ny, nPlane = aaShdPlaneCount(v), kx = v.nx + 1, ky = v.nx * (v.ny + 1);
    const AaBoxState b = *d_box;
    uint32_t* const  s_plane = reinterpret_cast<uint32_t*>(aaShdMem);
    uint32_t* const  s_slab  = s_plane + nPlane;
    uint32_t* const  s_strip = s_slab + v.nx;

    for (int k = t; k < v.nx + strips; k += T) s_slab[k] = 0u;
    if (t == 0) s_sum[0] = 0ull, s_sum[1] = 0ull;
    __syncthreads();
    unsigned long long q1 = 0ull, q2 = 0ull;
    for (int k = t; k < v.nBricks; k += T)
    {
        const unsigned long long q = uint32_t(v.inner[k].z) >> 6;
        q1 += q, q2 += q * q;
    }
    atomicAdd(&s_sum[0], q1), atomicAdd(&s_sum[1], q2);
    __syncthreads();
    const uint32_t least = s_sum[0] > 0ull ? uint32_t(64.0f * (float(s_sum[1]) / float(s_sum[0]))) + 32u : 0u; // 0: no prune yet, even planes
    const auto     pairs = [&](int k) { return max(uint32_t(v.inner[k].z), least); };
    for (int k = t; k < v.nBricks; k += T)
    {
        const uint32_t n = pairs(k);
        atomicAdd(&s_strip[k / v.nz], n), atomicAdd(&s_slab[k / (v.ny * v.nz)], n);
    }
    __syncthreads();
    // every block finds the same planes; the last one keeps them
    for (int k = t; k < nPlane; k += T)
    {
        const int             d = k < kx ? 0 : k < kx + ky ? 1 : 2, parts = d == 0 ? v.nx : d == 1 ? v.ny : v.nz;
        const int             q = k - (d > 0 ? kx : 0) - (d > 1 ? ky : 0), row = q / (parts + 1), p = q % (parts + 1);
        const auto            n    = [&](int j) { return d == 0 ? s_slab[j] : d == 1 ? s_strip[row * parts + j] : pairs(row * parts + j); };
        const uint32_t* const old  = v.planeX + (k - p);
        const float           even = float(kShdBins) * float(p) / float(parts), most = kShdMove * float(kShdBins) / float(parts);
        uint32_t              all  = 0u;
        for (int j = 0; j < parts; ++j) all += n(j);
        float x = even;
        if (all > 0u && p > 0 && p < parts)
        {
            const float want  = float(all) * float(p) / float(parts);
            uint32_t    below = 0u;
            int         j     = 0;
            for (uint32_t z; j < parts - 1 && float(below + (z = n(j))) < want; ++j) below += z;
            // as if the pairs were spread evenly between the planes of before
            const float lo = float(old[j]), hi = float(old[j + 1]);
            x = lo + (hi - lo) * fminf((want - float(below)) / fmaxf(float(n(j)), 1.0f), 1.0f);
            x = fminf(fmaxf(x, even - most), even + most);
        }
        s_plane[k] = uint32_t(x + 0.5f);
    }
    __syncthreads();

    const int w = int(blockIdx.x) * T + t;
    if (w < v.nWaters)
    {
        const float4 o = W.wO[w];
        const int    i = aaShdPart(aaShdFraction(o.x, b.invBox.x) >> kShdBinShift, s_plane, v.nx);
        const int    j = i * v.ny + aaShdPart(aaShdFraction(o.y, b.invBox.y) >> kShdBinShift, s_plane + kx + i * (v.ny + 1), v.ny);
        const int    k = j * v.nz + aaShdPart(aaShdFraction(o.z, b.invBox.z) >> kShdBinShift, s_plane + kx + ky + j * (v.nz + 1), v.nz);
        const uint32_t at = atomicAdd(&v.filled[k], 1u);
        if (at < uint32_t(v.capHome)) v.order[size_t(k) * v.capHome + at] = uint32_t(w);
    }
    __threadfence(); // the last block reads what all threads of all blocks have counted
    __syncthreads();
    if (t == 0) s_last = atomicAdd(v.done, 1) == int(gridDim.x) - 1 ? 1u : 0u;
    __syncthreads();
    if (s_last == 0u) return;

    if (t == 0) *v.done = 0;
    for (int k = t; k < nPlane; k += T) v.planeX[k] = s_plane[k];
    uint32_t base = 0u;
    for (int k0 = 0; k0 < v.nBricks; k0 += T)
    {
        const int      k   = k0 + t;
        const uint32_t n   = k < v.nBricks ? v.filled[k] : 0u;
        uint32_t       x   = n;
        const uint32_t all = aaShdScan(x, s_warp);
        if (k < v.nBricks)
        {
            v.brickStart[k] = int32_t(base + x), v.brickEnd[k] = int32_t(base + x + n), v.filled[k] = 0u;
            if (n > uint32_t(v.capHome)) atomicOr(&d_acc->overflowFlags, int(kFlagCellOverflow));
        }
        base += all;
    }
}

__global__ void aaShdSortKernel(AaWaterArrays W, AaListWorkspace ws, AaShdView v, const AaBoxState* __restrict__ d_box, int conditional, AaAccumulators* __restrict__ d_acc)
{
    if (conditional && v.skinFlags[0] == 0u) return;
    __shared__ uint32_t s_z[kShdMaxHome];
    __shared__ int      s_id[kShdMaxHome];
    const int        t = threadIdx.x, T = blockDim.x;
    const AaBoxState b = *d_box;
    const int        first = v.brickStart[blockIdx.x], n = v.brickEnd[blockIdx.x] - first, nSort = min(n, v.capHome);
    const uint32_t* const mine = v.order + size_t(blockIdx.x) * v.capHome;
    for (int k = t; k < nSort; k += T)
    {
        const uint32_t w = mine[k];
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
        const uint32_t w   = mine[min(k, nSort - 1)];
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
    float4   x[kShdMaxSlots];                   // from the middle of the brick
    float4   mid[kShdGroups], half[kShdGroups]; // boxes around 32 slots each
    uint32_t first[kShdMaxRuns], mask[kShdMaxRuns], at[kShdMaxRuns];
    uint32_t warp[kShdMostWarps];
    int      next, cells;
};

__global__ void __launch_bounds__(1024) aaShdSearchKernel(AaWaterArrays W, AaListWorkspace ws, AaShdView v, const AaBoxState* __restrict__ d_box, int conditional, AaAccumulators* __restrict__ d_acc)
{
    if (conditional && v.skinFlags[0] == 0u) return;
    AaShdSearchMem& mem = *reinterpret_cast<AaShdSearchMem*>(aaShdMem);
    float4(&s_x)[kShdMaxSlots] = mem.x;
    uint32_t(&s_first)[kShdMaxRuns] = mem.first, (&s_mask)[kShdMaxRuns] = mem.mask, (&s_at)[kShdMaxRuns] = mem.at;
    uint32_t(&s_warp)[kShdMostWarps] = mem.warp;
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

    // the waters of a run that are near enough; four runs at a time, so that their loads overlap
    for (int r0 = 4 * warp; r0 < nRun; r0 += 4 * nWarp)
    {
        float4 o[4];
        bool   ok[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            const int r = r0 + q;
            ok[q]       = r < nRun && lane < int(s_mask[r]);
            o[q]        = ws.d_tmpWO[ok[q] ? s_first[r] + lane : 0u];
        }
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            const float p[3] = {o[q].x, o[q].y, o[q].z};
            float       gap2 = 0.0f;
            for (int d = 0; d < 3; ++d)
            {
                float x = p[d] - mid[d];
                x -= rintf(x * inv[d]) * box[d];
                x = fmaxf(fabsf(x) - half[d], 0.0f);
                gap2 += x * x;
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, ok[q] && (r0 + q < own || gap2 <= halo2));
            if (lane == 0 && r0 + q < nRun) s_at[r0 + q] = mask;
        }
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
    for (int r0 = 4 * warp; r0 < nRun; r0 += 4 * nWarp)
    {
        float4 o[4];
        int    s[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            const int      r    = r0 + q;
            const uint32_t mask = r < nRun ? s_mask[r] : 0u;
            s[q]                = mask >> lane & 1u ? int(s_at[r]) + __popc(mask & ((1u << lane) - 1u)) : ns;
            o[q]                = ws.d_tmpWO[s[q] < ns ? s_first[r] + lane : 0u];
        }
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            if (s[q] >= ns) continue;
            const float x = o[q].x - mid[0], y = o[q].y - mid[1], z = o[q].z - mid[2];
            const float kx = -rintf(x * inv[0]), ky = -rintf(y * inv[1]), kz = -rintf(z * inv[2]);
            slot[s[q]] = (s_first[r0 + q] + lane) | uint32_t((int(kx) + 1) + 3 * (int(ky) + 1) + 9 * (int(kz) + 1)) << kShdImageBit;
            s_x[s[q]]  = make_float4(x + kx * box[0], y + ky * box[1], z + kz * box[2], 0.0f);
        }
    }
    const int nGroup = (ns + 31) / 32;
    for (int s = ns + t; s < 32 * nGroup; s += T) s_x[s] = make_float4(1.0e18f, 1.0e18f, 1.0e18f, 0.0f); // near nobody, and no midpoint in the brick
    __syncthreads();
    for (int g = warp; g < nGroup; g += nWarp)
    {
        const float4 x    = s_x[32 * g + lane];
        const bool   ok   = 32 * g + lane < ns;
        const float  p[3] = {x.x, x.y, x.z};
        float        c[3], h[3];
#pragma unroll
        for (int d = 0; d < 3; ++d)
        {
            float low = ok ? p[d] : 1.0e30f, high = ok ? p[d] : -1.0e30f;
            for (int o = 16; o > 0; o >>= 1) low = fminf(low, __shfl_xor_sync(0xffffffffu, low, o)), high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, o));
            c[d] = 0.5f * (low + high), h[d] = 0.5f * (high - low);
        }
        if (lane == 0) mem.mid[g] = make_float4(c[0], c[1], c[2], 0.0f), mem.half[g] = make_float4(h[0], h[1], h[2], 0.0f);
    }
    if (t == 0) mem.next = 0, mem.cells = 0;
    __syncthreads();

    // All pairs of slots once: a group of 32 with itself and with the groups after it, half way round. A warp takes one group at a time.
    // Midpoints are judged in floats here; those within kShdMargin of a face of the brick are looked at again below.
    uint4* const cell  = v.cell + size_t(brick) * v.capCells;
    const float  r2max = v.rOuter * v.rOuter;
    const float  out[3] = {2.0f * (half[0] + kShdMargin), 2.0f * (half[1] + kShdMargin), 2.0f * (half[2] + kShdMargin)};
    for (;;)
    {
        int g = 0;
        if (lane == 0) g = atomicAdd(&mem.next, 1);
        g = __shfl_sync(0xffffffffu, g, 0);
        if (g >= nGroup) break;
        const int    i    = 32 * g + lane;
        const int    nOff = (nGroup - 1) / 2 + (((nGroup & 1) == 0 && g < nGroup / 2) ? 1 : 0);
        const float4 xi   = s_x[i];
        // eight places of 16 bits enter a cell from above, the water itself first
        const uint4 fresh = make_uint4(0u, 0u, 0u, uint32_t(i) << 16);
        uint4       e     = fresh;
        int         fill  = 1;
        const auto  push  = [&](uint32_t j) { e.x = e.x >> 16 | e.y << 16, e.y = e.y >> 16 | e.z << 16, e.z = e.z >> 16 | e.w << 16, e.w = e.w >> 16 | j << 16, ++fill; };
        int         to    = 0;
        const auto  store = [&]() {
            if (to < v.capCells) cell[to] = e;
            e = fresh, fill = 1, ++to;
        };
        // places in the list for the cells of all lanes, one request for the warp
        const auto  ask   = [&](int cells) {
            int at = cells;
#pragma unroll
            for (int q = 1; q < 32; q <<= 1)
            {
                const int z = __shfl_up_sync(0xffffffffu, at, q);
                if (lane >= q) at += z;
            }
            const int all  = __shfl_sync(0xffffffffu, at, 31);
            int       base = 0;
            if (all > 0 && lane == 0) base = atomicAdd(&mem.cells, all);
            to = __shfl_sync(0xffffffffu, base, 0) + at - cells;
        };
        for (int o = 0; o <= nOff; ++o)
        {
            const int    h  = g + o < nGroup ? g + o : g + o - nGroup;
            const float4 c0 = mem.mid[g], h0 = mem.half[g], c1 = mem.mid[h], h1 = mem.half[h]; // read again for each tile: registers are scarce
            const float  sx = h0.x + h1.x, sy = h0.y + h1.y, sz = h0.z + h1.z;
            const float  gx = fmaxf(fabsf(c0.x - c1.x) - sx, 0.0f), gy = fmaxf(fabsf(c0.y - c1.y) - sy, 0.0f), gz = fmaxf(fabsf(c0.z - c1.z) - sz, 0.0f);
            if (gx * gx + gy * gy + gz * gz > r2max + kShdMargin || fabsf(c0.x + c1.x) > sx + out[0] || fabsf(c0.y + c1.y) > sy + out[1] || fabsf(c0.z + c1.z) > sz + out[2]) continue;
            uint32_t bits = 0u;
#pragma unroll 8
            for (int q = 0; q < 32; ++q)
            {
                const float4 xj = s_x[32 * h + q];
                const float  dx = xi.x - xj.x, dy = xi.y - xj.y, dz = xi.z - xj.z;
                const bool   ok = (dx * dx + dy * dy + dz * dz < r2max) & (fabsf(xi.x + xj.x) < out[0]) & (fabsf(xi.y + xj.y) < out[1]) & (fabsf(xi.z + xj.z) < out[2]);
                bits |= ok ? 1u << q : 0u;
            }
            if (o == 0) bits &= ~((2u << lane) - 1u); // inside a group: with the slots behind
            const int cells = ((fill - 1 + __popc(bits)) * 37) >> 8; // by 7, for less than 40
            ask(cells);
            const int end = to + cells;
            for (; bits; bits &= bits - 1u)
            {
                const int    j  = 32 * h + __ffs(int(bits)) - 1;
                const float4 xj = s_x[j];
                if (!((fabsf(xi.x + xj.x) < out[0] - 4.0f * kShdMargin) & (fabsf(xi.y + xj.y) < out[1] - 4.0f * kShdMargin) & (fabsf(xi.z + xj.z) < out[2] - 4.0f * kShdMargin)))
                {
                    // the midpoint as an integer is the same number from both ends and for every brick: x + floor((y - x) / 2)
                    const float4 a = ws.d_tmpWO[slot[i] & kShdWaterMask], c = ws.d_tmpWO[slot[j] & kShdWaterMask];
                    const float  pa[3] = {a.x, a.y, a.z}, pc[3] = {c.x, c.y, c.z};
                    bool         mine  = true;
                    for (int d = 0; d < 3; ++d)
                    {
                        const uint32_t ua = aaShdFraction(pa[d], inv[d]), uc = aaShdFraction(pc[d], inv[d]);
                        mine = mine && ((ua + uint32_t(int32_t(uc - ua) >> 1)) >> kShdBinShift) - lo[d] < hi[d] - lo[d];
                    }
                    if (!mine) continue;
                }
                push(uint32_t(j));
                if (fill == 8) store();
            }
            while (to < end) // pairs of other bricks were among them
            {
                while (fill < 8) push(uint32_t(v.capSlots)); // nobody
                store();
            }
        }
        ask(fill > 1 ? 1 : 0);
        if (fill > 1)
        {
            while (fill < 8) push(uint32_t(v.capSlots));
            store();
        }
    }
    __syncthreads();
    if (mem.cells > v.capCells) flags |= kFlagListOverflow;
    if (t == 0) v.slotCount[brick] = ns, v.cellCount[brick] = mem.cells <= v.capCells ? mem.cells : 0;
    if (t == 0 && flags) atomicOr(&d_acc->overflowFlags, flags);
}

using AaShdNbr = std::remove_pointer_t<decltype(AaListWorkspace::d_nbrSW)>;

// The waters around every atom of the solute, in rising order: first the bricks that are near enough, then the waters in them.
__global__ void __launch_bounds__(1024) aaShdSoluteWaterKernel(AaSoluteArrays S, const float4* __restrict__ wO, AaShdView v, const AaBoxState* __restrict__ d_box, AaShdNbr* __restrict__ d_nbrSW, int* __restrict__ d_countSW, float rOuterSW, int maxSolWater, int conditional, AaAccumulators* __restrict__ d_acc)
{
    if (conditional && v.skinFlags[0] == 0u) return;
    __shared__ uint32_t s_first[kShdMaxRuns], s_mask[kShdMaxRuns], s_at[kShdMaxRuns], s_warp[kShdMostWarps];
    const int        s = blockIdx.x, t = threadIdx.x, T = blockDim.x, lane = t & 31, warp = t >> 5, nWarp = T >> 5;
    const AaBoxState b = *d_box;
    const float4     x = S.xq[s];
    const float      p[3] = {x.x, x.y, x.z}, box[3] = {b.box.x, b.box.y, b.box.z}, inv[3] = {b.invBox.x, b.invBox.y, b.invBox.z}, r2max = rOuterSW * rOuterSW;
    if (t == 0) v.refSol[s] = x;
    int nRun = 0;
    for (int q = 0; q < v.nBricks; q += T)
    {
        const int k = q + t;
        uint32_t  runs = 0u;
        int       from = 0, many = 0;
        if (k < v.nBricks)
        {
            uint32_t lo[3], hi[3];
            aaShdBrickBins(v, k, lo, hi);
            float gap2 = 0.0f;
            for (int d = 0; d < 3; ++d)
            {
                const float step = box[d] * (1.0f / kShdBins);
                float       y    = p[d] - 0.5f * float(lo[d] + hi[d]) * step;
                y -= rintf(y * inv[d]) * box[d];
                y = fmaxf(fabsf(y) - 0.5f * float(hi[d] - lo[d]) * step, 0.0f);
                gap2 += y * y;
            }
            from = v.brickStart[k], many = v.brickEnd[k] - from;
            if (gap2 < r2max + kShdMargin) runs = uint32_t(many + 31) / 32u;
        }
        uint32_t       at  = runs;
        const uint32_t all = aaShdScan(at, s_warp);
        for (uint32_t r = 0; r < runs; ++r)
        {
            const uint32_t z = uint32_t(nRun) + at + r;
            if (z < uint32_t(kShdMaxRuns)) s_first[z] = uint32_t(from) + 32u * r, s_mask[z] = uint32_t(min(32, many - 32 * int(r)));
        }
        nRun += int(all);
    }
    const bool fits = nRun <= kShdMaxRuns;
    nRun            = min(nRun, kShdMaxRuns);
    __syncthreads();
    for (int r = warp; r < nRun; r += nWarp)
    {
        bool hit = false;
        if (lane < int(s_mask[r]))
        {
            const float4 o = wO[s_first[r] + lane];
            const float3 d = aaMinImage(make_float3(x.x, x.y, x.z), make_float3(o.x, o.y, o.z), b.box, b.invBox);
            hit = d.x * d.x + d.y * d.y + d.z * d.z < r2max;
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) s_mask[r] = mask;
    }
    __syncthreads();
    int n = 0;
    for (int q = 0; q < nRun; q += T)
    {
        const int      r   = q + t;
        uint32_t       y   = r < nRun ? __popc(s_mask[r]) : 0u;
        const uint32_t all = aaShdScan(y, s_warp);
        if (r < nRun) s_at[r] = uint32_t(n) + y;
        n += int(all);
    }
    __syncthreads();
    AaShdNbr* const list = d_nbrSW + size_t(s) * maxSolWater;
    for (int r = warp; r < nRun; r += nWarp)
    {
        const uint32_t mask = s_mask[r];
        const int      at   = int(s_at[r]) + __popc(mask & ((1u << lane) - 1u));
        if ((mask >> lane & 1u) && at < maxSolWater) list[at] = AaShdNbr(s_first[r] + lane);
    }
    if (t == 0)
    {
        d_countSW[s] = min(n, maxSolWater);
        if (n > maxSolWater || !fits) atomicOr(&d_acc->overflowFlags, int(kFlagListOverflow));
    }
}

// Shared memory of aaShdPruneKernel: arrays as long as the capacities ask for. Returns its size.
struct AaShdPruneMem
{
    float4*   x;    // [capSlots + 1] positions
    uint16_t* pair; // [capInner + kShdRow] partners of one slot after the other, near, middle, far; in the place of x, which is done with by then
    uint32_t* len;  // [capSlots] how many partners, ten bits for each kind; then the place of the next one behind from
    uint16_t* from; // [capSlots] the first of them in pair
    uint32_t* head; // [capCols] a column: first partner | its water << 16 | number of partners << 26
    uint16_t* to;   // [capSlots] first: is in a pair; then: place in the inner list
    uint16_t* test; // [capCells] two bits for each partner: 0 is too far away, else kind + 1
};

AA_HD size_t aaShdPruneLayout(const AaShdView& v, char* at, AaShdPruneMem& m)
{
    const auto take = [&](size_t bytes) { char* const p = at; at += (bytes + 15) / 16 * 16; return p; };
    char* const start = at;
    const size_t x = (size_t(v.capSlots) + 1) * sizeof(float4), pair = (size_t(v.capInner) + kShdRow) * sizeof(uint16_t);
    m.x    = reinterpret_cast<float4*>(take(x > pair ? x : pair));
    m.pair = reinterpret_cast<uint16_t*>(m.x);
    m.len  = reinterpret_cast<uint32_t*>(take(size_t(v.capSlots) * sizeof(uint32_t)));
    m.from = reinterpret_cast<uint16_t*>(take(size_t(v.capSlots) * sizeof(uint16_t)));
    m.head = reinterpret_cast<uint32_t*>(take(size_t(v.capCols) * sizeof(uint32_t)));
    m.to   = reinterpret_cast<uint16_t*>(take(size_t(v.capSlots) * sizeof(uint16_t)));
    m.test = reinterpret_cast<uint16_t*>(take(size_t(v.capCells) * sizeof(uint16_t)));
    return size_t(at - start);
}

// flag: -1 always, 0 as the end of a conditional rebuild, 1 as a conditional prune
__global__ void __launch_bounds__(1024) aaShdPruneKernel(AaWaterArrays W, AaShdView v, const AaBoxState* __restrict__ d_box, int flag, int rebuilt, AaAccumulators* __restrict__ d_acc)
{
    if (flag >= 0 && v.skinFlags[flag] == 0u) return;
    __shared__ uint32_t s_class[kShdKinds][kShdRow]; // columns with 16 (at 0), 1, 2, ... 15 partners; then the place of the next such column
    __shared__ uint32_t s_many[kShdKinds], s_long[kShdKinds]; // all columns of a kind, those with more than 8 partners
    __shared__ uint32_t s_warp[kShdMostWarps], s_bad;
    AaShdPruneMem       m;
    aaShdPruneLayout(v, reinterpret_cast<char*>(aaShdMem), m);
    const int             brick = blockIdx.x, t = threadIdx.x, T = blockDim.x;
    const AaBoxState      b = *d_box;
    const int             first = v.brickStart[brick], home = v.brickEnd[brick] - first, ns = v.slotCount[brick], nCell = v.cellCount[brick];
    const uint32_t* const slot = v.slot + size_t(brick) * v.capSlots;
    const uint4* const    cell = v.cell + size_t(brick) * v.capCells;

    if (t < kShdKinds * kShdRow) s_class[t / kShdRow][t % kShdRow] = 0u;
    if (t == 0) s_bad = 0u, m.x[v.capSlots] = make_float4(1.0e18f, 1.0e18f, 1.0e18f, 0.0f); // nobody
    for (int s = t; s < ns; s += T)
    {
        const uint32_t c = slot[s];
        const float4   o = W.wO[c & kShdWaterMask];
        const float3   k = aaShdShift(c, b);
        m.x[s]   = make_float4(o.x + k.x, o.y + k.y, o.z + k.z, 0.0f);
        m.len[s] = 0u, m.to[s] = s < home ? 1u : 0u;
        if (s < home) v.refInner[first + s] = o;
    }
    __syncthreads();

    const float r2max = v.rInner * v.rInner, r2middle = v.rMiddle * v.rMiddle, r2far = v.rFar * v.rFar;
    uint4       next  = cell[t < nCell ? t : 0]; // each cell is asked for one round ahead
    for (int c = t; c < nCell; c += T)
    {
        const uint4 e = next;
        next          = cell[c + T < nCell ? c + T : c];
        const uint32_t p[8] = {e.x & 0xffffu, e.x >> 16, e.y & 0xffffu, e.y >> 16, e.z & 0xffffu, e.z >> 16, e.w & 0xffffu, e.w >> 16};
        const float4   xi   = m.x[p[0]];
        uint32_t       kinds = 0u, many = 0u;
#pragma unroll
        for (int k = 1; k < 8; ++k)
        {
            const float4 xj = m.x[p[k]];
            const float  dx = xi.x - xj.x, dy = xi.y - xj.y, dz = xi.z - xj.z, r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < r2max)
            {
                const uint32_t kind = (r2 >= r2middle ? 1u : 0u) + (r2 >= r2far ? 1u : 0u);
                kinds |= (kind + 1u) << (2 * k - 2), many += 1u << (10u * kind), m.to[p[k]] = 1u;
            }
        }
        m.test[c] = uint16_t(kinds);
        // a water has at most 460 neighbours within rInner, no kind has more than half of them: 512 of one kind would be wrong, 1024 would not fit
        if (kinds && (m.to[p[0]] = 1u, atomicAdd(&m.len[p[0]], many) & 0x20080200u)) s_bad = 1u;
    }
    __syncthreads();
    for (int s = t; s < ns; s += T)
    {
        const uint32_t len = m.len[s];
#pragma unroll
        for (int k = 0; k < kShdKinds; ++k)
        {
            const uint32_t n = len >> (10 * k) & 1023u;
            if (n / kShdRow) atomicAdd(&s_class[k][0], n / kShdRow);
            if (n % kShdRow) atomicAdd(&s_class[k][n % kShdRow], 1u);
        }
    }
    __syncthreads();
    if (t < kShdKinds)
    {
        uint32_t at = 0u;
        for (int q = 0; q < kShdRow; ++q)
        {
            const int      c = q == 0 ? 0 : kShdRow - q; // the longest first
            const uint32_t n = s_class[t][c];
            s_class[t][c] = at, at += n;
            if (q == kShdRow / 2 - 1) s_long[t] = at;
        }
        s_many[t] = at;
    }

    // places in the order of the slots: waters in 11 bits, pairs in 21
    uint32_t sum = 0u;
    for (int s0 = 0; s0 < ns; s0 += T)
    {
        const int      s    = s0 + t;
        const uint32_t len  = s < ns ? m.len[s] : 0u;
        const bool     used = s < ns && m.to[s] != 0u;
        uint32_t       x    = (used ? 1u : 0u) + (((len & 1023u) + (len >> 10 & 1023u) + (len >> 20)) << 11);
        const uint32_t all  = aaShdScan(x, s_warp);
        x += sum, sum += all;
        if (s < ns)
        {
            const uint32_t me = x & 2047u;
            m.to[s] = uint16_t(me), m.from[s] = uint16_t(x >> 11);
            if (used && me < uint32_t(v.capActive)) v.active[size_t(brick) * v.capActive + me] = slot[s];
        }
    }
    __syncthreads();
    // columns: whole chunks for each kind, the last of them with empty columns
    const uint32_t nActive = sum & 2047u, nPair = sum >> 11;
    uint32_t       start[kShdKinds + 1];
    start[0] = 0u;
#pragma unroll
    for (int k = 0; k < kShdKinds; ++k) start[k + 1] = start[k] + (s_many[k] + 31u) / 32u * 32u;
    const uint32_t nCol = start[kShdKinds];
    const bool     fits = s_bad == 0u && nActive <= uint32_t(v.capActive) && nCol <= uint32_t(v.capCols) && nPair <= uint32_t(v.capInner);
    if (fits)
    {
#pragma unroll
        for (int k = 0; k < kShdKinds; ++k)
        {
            const uint32_t c = start[k] + s_many[k] + uint32_t(t);
            if (c < start[k + 1]) m.head[c] = 0u;
        }
        for (int s = t; s < ns; s += T)
        {
            const uint32_t len = m.len[s], me = uint32_t(m.to[s]) << 16;
            uint32_t       from = m.from[s];
#pragma unroll
            for (int k = 0; k < kShdKinds; ++k)
            {
                const uint32_t n = len >> (10 * k) & 1023u, full = n / kShdRow, rest = n % kShdRow;
                if (full)
                {
                    const uint32_t c = start[k] + atomicAdd(&s_class[k][0], full);
                    for (uint32_t q = 0u; q < full; ++q) m.head[c + q] = (from + kShdRow * q) | me | uint32_t(kShdRow) << 26;
                }
                if (rest) m.head[start[k] + atomicAdd(&s_class[k][rest], 1u)] = (from + kShdRow * full) | me | rest << 26;
                from += n;
            }
            m.len[s] = (len & 1023u) << 10 | ((len & 1023u) + (len >> 10 & 1023u)) << 20;
        }
        __syncthreads();
        next = cell[t < nCell ? t : 0];
        for (int c = t; c < nCell; c += T)
        {
            const uint4 e = next;
            next          = cell[c + T < nCell ? c + T : c];
            const uint32_t p[8] = {e.x & 0xffffu, e.x >> 16, e.y & 0xffffu, e.y >> 16, e.z & 0xffffu, e.z >> 16, e.w & 0xffffu, e.w >> 16};
            const uint32_t kinds = m.test[c], low = kinds & 0x1555u, high = kinds >> 1 & 0x1555u;
            if (!kinds) continue;
            const uint32_t many = uint32_t(__popc(low & ~high)) | uint32_t(__popc(high & ~low)) << 10 | uint32_t(__popc(low & high)) << 20;
            const uint32_t was = atomicAdd(&m.len[p[0]], many), from = m.from[p[0]];
            uint32_t       a = from + (was & 1023u), d = from + (was >> 10 & 1023u), f = from + (was >> 20);
#pragma unroll
            for (int k = 1; k < 8; ++k)
            {
                const uint32_t q = kinds >> (2 * k - 2) & 3u;
                if (q) m.pair[q == 1u ? a : q == 2u ? d : f] = m.to[p[k]];
                a += q == 1u ? 1u : 0u, d += q == 2u ? 1u : 0u, f += q == 3u ? 1u : 0u;
            }
        }
        __syncthreads();
        uint32_t* const head = v.head + size_t(brick) * v.capCols;
        uint4* const    cols = v.cols + size_t(brick) * 2u * v.capCols;
        for (uint32_t c = t; c < nCol; c += T)
        {
            const uint32_t        h = m.head[c];
            const uint16_t* const q = m.pair + (h & 0xffffu); // behind the partners of the column others follow, which nobody reads
            uint32_t              w[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) w[k] = uint32_t(q[2 * k]) | uint32_t(q[2 * k + 1]) << 16;
            const size_t at = size_t(c >> 5) * 64u + (c & 31u);
            head[c]       = (h >> 16 & 1023u) | h >> 26 << 16;
            cols[at]      = make_uint4(w[0], w[1], w[2], w[3]);
            cols[at + 32] = make_uint4(w[4], w[5], w[6], w[7]);
        }
    }
    if (t == 0)
    {
        const auto chunks = [&](uint32_t n) { return fits ? int((n + 31u) / 32u) : 0; };
        v.inner[brick]         = fits ? make_int4(int(nActive), int(nCol), int(nPair), home) : make_int4(0, 0, 0, 0);
        v.parts[2 * brick]     = make_int4(chunks(s_many[0]), chunks(s_long[0]), chunks(s_many[1]), chunks(s_long[1]));
        v.parts[2 * brick + 1] = make_int4(chunks(s_many[2]), chunks(s_long[2]), 0, 0);
        if (!fits) atomicOr(&d_acc->overflowFlags, int(kFlagListOverflow));
        __threadfence();
        if (atomicAdd(v.done, 1) == v.nBricks - 1)
        {
            // the last block clears the flags: all others have read them by now
            *v.done = 0;
            if (rebuilt) v.skinFlags[0] = 0u, v.skinFlags[2] = 0u;
            v.skinFlags[1] = 0u, v.skinFlags[3] = 0u;
            if (*v.stale) *v.stale = 0, atomicOr(&d_acc->overflowFlags, int(kFlagListStale));
        }
    }
}

// Largest and second largest of a warp, in every lane: before each exchange the two lanes know separate halves of the numbers.
AA_D void aaShdTwo(float& a, float& b)
{
    for (int o = 16; o > 0; o >>= 1)
    {
        const float c = __shfl_xor_sync(0xffffffffu, a, o), d = __shfl_xor_sync(0xffffffffu, b, o);
        b = fmaxf(fminf(a, c), fmaxf(b, d));
        a = fmaxf(a, c);
    }
}

AA_D float aaShdWay(float x, float y, float z)
{
    const float r2 = x * x + y * y + z * z;
    return r2 < 1.0e30f ? sqrtf(r2) : 1.0e15f; // NaN is far away
}

// Do the lists still last? Two waters cannot have come nearer by more than the two longest ways of all oxygens together, so a list has every
// pair while its skin is larger than this sum. The next check comes some steps later. So the ways are forecast for the last step before it, from the
// velocities of now, and kShdHaste is added for each of the two, for what the forces do meanwhile (DDAO at 2 and 4 fs: never more than 0.23 nm/ps).
// The next check then knows how far the atoms had come at the last forces. The rule is much stricter than need be: a pair is lost only if the two
// fastest waters of the box meet head on, hydrogens first. So a little more than the skin is no harm, but beyond kShdLate something is wrong (time
// step, checks left out, a system that heats up) and the run stops with kFlagListStale.
__global__ void aaShdSkinKernel(AaWaterArrays W, AaSoluteArrays S, AaShdView v)
{
    __shared__ float s_two[kShdWays][2][kShdBlock / 32];
    const int   t = threadIdx.x, lane = t & 31, warp = t >> 5, k = int(blockIdx.x * blockDim.x) + t;
    const float ahead[2] = {v.dt * float(kShdRebuildSteps - 1), v.dt * float(kShdPruneSteps - 1)};
    // forecast since rebuild and since prune; at the last forces, the same two; solute: forecast and at the last forces; now, since rebuild and since prune
    float way[kShdWays] = {};
    if (k < v.nWaters)
    {
        const float4 x = W.wO[k], u = W.vO[k], ref[2] = {v.refOuter[k], v.refInner[k]};
#pragma unroll
        for (int q = 0; q < 2; ++q)
        {
            const float dx = x.x - ref[q].x, dy = x.y - ref[q].y, dz = x.z - ref[q].z;
            way[6 + q]     = aaShdWay(dx, dy, dz);
            way[q]         = fmaxf(way[6 + q], aaShdWay(dx + u.x * ahead[q], dy + u.y * ahead[q], dz + u.z * ahead[q]));
            way[2 + q]     = aaShdWay(dx - u.x * v.dt, dy - u.y * v.dt, dz - u.z * v.dt);
        }
    }
    else if (k - v.nWaters < v.nSolute)
    {
        const float4 x = S.xq[k - v.nWaters], u = S.vm[k - v.nWaters], ref = v.refSol[k - v.nWaters];
        const float  dx = x.x - ref.x, dy = x.y - ref.y, dz = x.z - ref.z;
        way[4] = fmaxf(aaShdWay(dx, dy, dz), aaShdWay(dx + u.x * ahead[0], dy + u.y * ahead[0], dz + u.z * ahead[0]));
        way[5] = aaShdWay(dx - u.x * v.dt, dy - u.y * v.dt, dz - u.z * v.dt);
    }
#pragma unroll
    for (int d = 0; d < kShdWays; ++d)
    {
        float second = 0.0f;
        aaShdTwo(way[d], second);
        if (lane == 0) s_two[d][0][warp] = way[d], s_two[d][1][warp] = second;
    }
    __syncthreads();
    if (t < kShdWays)
    {
        float a = 0.0f, b = 0.0f;
        for (int q = 0; q < int(blockDim.x >> 5); ++q)
        {
            const float c = s_two[t][0][q], d = s_two[t][1][q];
            b = fmaxf(fminf(a, c), fmaxf(b, d));
            a = fmaxf(a, c);
        }
        // what is not the longest of all goes on to the second place, whichever block comes first
        const uint32_t bits = __float_as_uint(a), was = atomicMax(&v.ways[2 * t], bits);
        atomicMax(&v.ways[2 * t + 1], max(min(was, bits), __float_as_uint(b)));
        __threadfence();
    }
    __syncthreads();
    if (t == 0 && atomicAdd(v.done, 1) == int(gridDim.x) - 1)
    {
        *v.done = 0;
        __threadfence();
        float first[kShdWays], second[kShdWays];
        for (int d = 0; d < kShdWays; ++d)
        {
            const volatile uint32_t* const w = v.ways + 2 * d;
            first[d] = __uint_as_float(w[0]), second[d] = __uint_as_float(w[1]);
            v.ways[2 * d] = 0u, v.ways[2 * d + 1] = 0u;
        }
        const bool  solute = v.nSolute > 0;
        const float most = first[0] + second[0] + 2.0f * kShdHaste * ahead[0], mostSW = first[0] + first[4] + 2.0f * kShdHaste * ahead[0] + kShdSwing;
        const bool  late = first[2] + second[2] > v.skinOuter + kShdLate || first[3] + second[3] > v.skinInner + kShdLate || (solute && first[2] + first[5] > v.skinSW + kShdLate);
        if (most >= v.skinOuter || (solute && mostSW >= v.skinSW)) v.skinFlags[0] = 1u;
        if (late || first[1] + second[1] + 2.0f * kShdHaste * ahead[1] >= v.skinInner) v.skinFlags[1] = 1u;
        v.skinFlags[2] = __float_as_uint(first[6]), v.skinFlags[3] = __float_as_uint(first[7]);
        if (late) *v.stale = 1; // the prune that follows tells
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

constexpr double kShdBulk = 34.0; // waters per nm^3

// The polynomial in t with the least largest error of weight * (polynomial - f) for x in [x0, x1], t = -1 to 1 there, lowest power first: Lawson's
// iteration on Chebyshev points. Returns this error.
template<int N, typename F, typename G>
inline double aaShdFitPolynomial(double (&c)[N], double x0, double x1, F&& f, G&& weight, int rounds = 60)
{
    constexpr int       M = 200;
    std::vector<double> t(M), y(M), w(M), l(M, 1.0 / M);
    for (int i = 0; i < M; ++i)
    {
        t[i] = std::cos(kPi * (i + 0.5) / M);
        const double x = 0.5 * (x0 + x1) + 0.5 * (x1 - x0) * t[i];
        y[i] = f(x), w[i] = weight(x);
    }
    double a[N] = {}, most = 0.0; // a: of Chebyshev polynomials
    for (int round = 0; round < rounds; ++round)
    {
        long double A[N][N + 1] = {};
        for (int i = 0; i < M; ++i)
        {
            double T[N + 1] = {1.0, t[i]};
            for (int k = 2; k < N; ++k) T[k] = 2.0 * t[i] * T[k - 1] - T[k - 2];
            const double u = l[i] * w[i] * w[i];
            for (int k = 0; k < N; ++k)
            {
                for (int q = 0; q < N; ++q) A[k][q] += u * T[k] * T[q];
                A[k][N] += u * T[k] * y[i];
            }
        }
        for (int k = 0; k < N; ++k)
        {
            int best = k;
            for (int q = k + 1; q < N; ++q) best = std::fabs(double(A[q][k])) > std::fabs(double(A[best][k])) ? q : best;
            for (int q = 0; q <= N; ++q) std::swap(A[k][q], A[best][q]);
            for (int q = 0; q < N; ++q)
            {
                if (q == k) continue;
                const long double z = A[q][k] / A[k][k];
                for (int j = k; j <= N; ++j) A[q][j] -= z * A[k][j];
            }
        }
        for (int k = 0; k < N; ++k) a[k] = double(A[k][N] / A[k][k]);
        double sum = 0.0;
        most       = 0.0;
        for (int i = 0; i < M; ++i)
        {
            double T0 = 1.0, T1 = t[i], e = a[0] + (N > 1 ? a[1] * t[i] : 0.0);
            for (int k = 2; k < N; ++k)
            {
                const double T2 = 2.0 * t[i] * T1 - T0;
                e += a[k] * T2, T0 = T1, T1 = T2;
            }
            const double off = std::fabs(e - y[i]) * w[i];
            most = std::max(most, off), l[i] *= off + 1e-14, sum += l[i];
        }
        for (double& z : l) z /= sum;
    }
    double T[N + 1][N + 1] = {}; // Chebyshev polynomials in powers of t
    T[0][0] = 1.0, T[1][1] = 1.0;
    for (int k = 2; k < N; ++k)
        for (int m = 0; m < N; ++m) T[k][m] = (m > 0 ? 2.0 * T[k - 1][m - 1] : 0.0) - T[k - 2][m];
    for (int m = 0; m < N; ++m)
    {
        c[m] = 0.0;
        for (int k = 0; k < N; ++k) c[m] += a[k] * T[k][m];
    }
    return most;
}

// erf(beta r) / r and what it takes away from the force over r, for unit charges and x = r^2
inline double aaShdErfEnergy(double beta, double x)
{
    const double u = beta * beta * x, k = 2.0 * beta / std::sqrt(kPi);
    if (u < 0.05) return k * (1.0 + u * (-1.0 / 3 + u * (1.0 / 10 + u * (-1.0 / 42 + u * (1.0 / 216 + u * (-1.0 / 1320 + u / 9360))))));
    return std::erf(std::sqrt(u)) / std::sqrt(x);
}
inline double aaShdErfForce(double beta, double x)
{
    const double u = beta * beta * x, k = 2.0 * beta / std::sqrt(kPi);
    if (u < 0.05) return 2.0 / 3 * beta * beta * k * (1.0 + u * (-3.0 / 5 + u * (3.0 / 14 + u * (-1.0 / 18 + u * (1.0 / 88 + u * (-1.0 / 520 + u / 3600))))));
    return (std::erf(std::sqrt(u)) / std::sqrt(x) - k * std::exp(-u)) / x;
}

// The errors of force / (1/r^2) and energy / (1/r) are 1.3e-7 and 3e-8 at beta * rc = 3.1, less than a float has.
inline AaShdFit aaShdMakeFit(double beta, double rc2)
{
    AaShdFit fit{};
    double   c[kShdDegree + 1];
    fit.scale = float(2.0 / rc2);
    // the constant in the weights keeps the polynomials from running away at r = 0
    aaShdFitPolynomial(c, 0.0, rc2, [&](double x) { return aaShdErfEnergy(beta, x); }, [](double x) { return std::sqrt(x) + 0.002; }, 200);
    for (int k = 0; k <= kShdDegree; ++k) fit.energy[k] = float(c[k]);
    aaShdFitPolynomial(c, 0.0, rc2, [&](double x) { return aaShdErfForce(beta, x); }, [](double x) { return x * std::sqrt(x) + 0.002; }, 200);
    for (int k = 0; k <= kShdDegree; ++k) fit.force[k] = float(c[k]);
    return fit;
}

constexpr float kShdForceScale = 16384.0f; // forces between waters are summed as integers in units of 2^-14 kJ/mol/nm

// One of the polynomials of AaShdSmoothFit, for atoms at least r0 apart: charges (times the Coulomb constant), Lennard-Jones or not. Returns its error.
template<int Degree>
inline double aaShdMakeSmooth(AaShdSmooth<Degree>& fit, const AaPhysicsParams& p, double r0, double charges, bool lj)
{
    const double rc2 = double(p.rc) * p.rc, x0 = r0 * r0, half = 0.5 * (rc2 - x0), beta = p.ewaldBeta, s = kShdForceScale;
    if (!(x0 < rc2) || charges == 0.0) // always beyond the cutoff
    {
        fit = AaShdSmooth<Degree>{float(rc2), -1.0f, {}};
        return x0 < rc2 ? 1.0 : 0.0;
    }
    double       c[Degree + 1];
    const double error = aaShdFitPolynomial(c, x0, rc2, [&](double x) {
        const double r = std::sqrt(x);
        double       f = charges * (1.0 / (x * r) - aaShdErfForce(beta, x));
        if (lj)
        {
            const double x4 = 1.0 / (x * x * x * x), d = p.useForceSwitch ? std::max(r - double(p.rvdwSwitch), 0.0) : 0.0;
            f += double(p.c12OO) * (12.0 * x4 / (x * x * x) + (p.fsA12 + p.fsB12 * d) * d * d / r) - double(p.c6OO) * (6.0 * x4 + (p.fsA6 + p.fsB6 * d) * d * d / r);
        }
        return f;
    }, [&](double x) { return x * std::sqrt(x) / std::fabs(charges); });
    fit.at = float(x0 + half), fit.most = float(rc2 - double(fit.at));
    double z = s;
    for (int k = 0; k <= Degree; ++k, z /= half) fit.c[k] = float(c[k] * z);
    return error;
}

// The shortest distance r0 from which these polynomials are good enough.
inline AaShdSmoothFit aaShdMakeSmoothFit(const AaPhysicsParams& p)
{
    AaShdSmoothFit fit{};
    const auto     make = [&](double r0) {
        return std::max(aaShdMakeSmooth(fit.hh, p, r0, p.fcQHH, false), std::max(aaShdMakeSmooth(fit.oh, p, r0 + p.dOH, p.fcQOH, false), aaShdMakeSmooth(fit.oo, p, r0 + 2.0 * p.dOH, p.fcQOO, true)));
    };
    double low = 0.4 * p.rc, high = double(p.rc) - p.dOH;
    if (!(aaShdMakeSmooth(fit.far, p, high, p.fcQHH, false) < kShdSmoothError) || !(make(high) < kShdSmoothError)) return AaShdSmoothFit{};
    for (int k = 0; k < 8; ++k)
    {
        const double r0 = 0.5 * (low + high);
        (make(r0) < kShdSmoothError ? high : low) = r0;
    }
    make(high);
    fit.r0 = float(high);
    return fit;
}

constexpr int kShdActiveSmall = 480; // sizes of the inner list that the force kernel is built for
constexpr int kShdActiveLarge = 832;
constexpr int kShdLargeBytes  = 76000; // shared memory that the large one needs in every mode; sm_75 has only 64 KiB
constexpr int kShdStaticBytes = 1024;  // more than the __shared__ arrays of a kernel take besides the memory asked for at launch; the limit holds for both
static_assert(kShdActiveLarge <= 1024, "10 bits in AaShdPruneMem::head");

inline size_t aaShdPruneBytes(const AaShdView& v)
{
    AaShdPruneMem m;
    return aaShdPruneLayout(v, nullptr, m);
}

// Threads for a block that needs so much shared memory: all that a multiprocessor can hold if the block has it for itself, else half of them.
inline int aaShdThreads(const AaShdListWorkspace& sws, size_t bytes)
{
    return sws.nBricks > sws.smCount && 2 * (bytes + kShdStaticBytes) <= size_t(sws.smemLimit) ? 512 : 1024;
}

// Mean number of waters in the inner list of a brick with the edges e.
inline double aaShdActive(const double (&e)[3], const AaListConfig& lcfg, double density)
{
    return 0.88 * aaShdAround(e, 0.5 * lcfg.rInnerOO, density);
}

constexpr double kShdRoom = 1.25; // the waters in the lists of a brick have a standard deviation of 3 % of the mean: again at least 8 of these

// Bricks have equal volumes, so grid and sizes are those of a box full of water, whatever else it holds.
inline int32_t aaShdFull(int nWaters, const AaBoxState& box)
{
    return int32_t(std::min(std::max(double(nWaters), kShdBulk * box.box.x * box.box.y * box.box.z), double(kShdWaterMask)));
}

// Sizes of all arrays for nx * ny * nz bricks.
inline AaShdView aaShdSizes(int nWaters, const AaBoxState& box, const AaListConfig& lcfg, int nx, int ny, int nz)
{
    AaShdView v{};
    v.nWaters = nWaters, v.nBricks = nx * ny * nz, v.nx = nx, v.ny = ny, v.nz = nz;
    const double L[3] = {box.box.x, box.box.y, box.box.z}, e[3] = {L[0] / nx, L[1] / ny, L[2] / nz}, density = nWaters / (L[0] * L[1] * L[2]);
    const double pairs = 0.5 * nWaters * density * 4.0 / 3.0 * kPi / v.nBricks;
    // The pairs in a brick have a standard deviation of about 0.3 / sqrt(waters of a brick) of the mean, if the planes follow counts that are out of
    // date. The limits lie at least 8 of these above the mean, also beside a hole: a run asks 1e7 to 1e9 times.
    const double wide  = 1.04 + 2.0 / std::sqrt(double(nWaters) / v.nBricks);
    const auto   even  = [](double n, int most) { return int32_t(std::min<int64_t>((int64_t(n) + 32) / 32 * 32, most)); };
    v.capHome   = even(1.7 * nWaters / v.nBricks + 24.0, kShdMaxHome);
    v.capSlots  = even(1.4 * aaShdAround(e, 0.5 * lcfg.rOuterOO, density), kShdMaxSlots); // bricks at a solute are longer than others
    v.capCells  = even(wide * pairs * std::pow(double(lcfg.rOuterOO), 3) / kShdCell + 0.4 * v.capSlots, kShdMaxCells);
    v.capActive = kShdRoom * aaShdActive(e, lcfg, density) <= kShdActiveSmall ? kShdActiveSmall : kShdActiveLarge;
    v.capInner  = even(wide * pairs * std::pow(double(lcfg.rInnerOO), 3), 65504);
    v.capCols   = even(v.capInner / kShdRow + 0.55 * kShdKinds * v.capActive + 96, 65504); // most waters have one short column of each kind
    return v;
}

// Bricks along x, y, z, chosen by the time of the force kernel. A brick has a multiprocessor for itself, or two share it if there are more bricks than
// multiprocessors and the shared memory allows. Weights in units of one pair (0.9 ns), from an RTX 4080 with 72 to 378 bricks for 7018 waters (25 to
// 41 us, met within 5 %). False if the box is too small.
inline bool aaShdPickGrid(int nWaters, const AaBoxState& box, int smCount, int smemLimit, const AaListConfig& lcfg, int watersPerBrick, int32_t (&grid)[3])
{
    const double L[3] = {box.box.x, box.box.y, box.box.z}, density = nWaters / (L[0] * L[1] * L[2]), rInner = lcfg.rInnerOO;
    int          least[3];
    for (int d = 0; d < 3; ++d)
    {
        if (!(L[d] > 2.0 * lcfg.rOuterOO)) return false;
        least[d] = std::max(2, int(std::ceil(1.15 * L[d] / (L[d] - lcfg.rOuterOO - 0.01))));
    }
    const double pairs = 0.5 * nWaters * density * 4.0 / 3.0 * kPi * rInner * rInner * rInner;
    const int    room  = smemLimit >= kShdLargeBytes ? kShdActiveLarge : kShdActiveSmall;
    double       best  = 1e300;
    for (int x = least[0]; x <= 128 && L[0] / x > 0.5; ++x)
    {
        for (int y = least[1]; y <= 128 && L[1] / y > 0.5; ++y)
        {
            for (int z = least[2]; z <= 128 && L[2] / z > 0.5; ++z)
            {
                const double e[3] = {L[0] / x, L[1] / y, L[2] / z}, n = double(x) * y * z, active = aaShdActive(e, lcfg, density);
                if (kShdRoom * active > room || kShdRoom * aaShdAround(e, 0.5 * lcfg.rOuterOO, density) > kShdMaxSlots || 1.7 * nWaters / n + 24.0 > kShdMaxHome) continue;
                const double rounds = std::ceil(n / smCount);
                const bool   two  = rounds > 1.0 && 2.05 * 72.0 * (kShdRoom * active > kShdActiveSmall ? kShdActiveLarge : kShdActiveSmall) < smemLimit;
                double       cost = two ? rounds * (pairs / n + 1300.0) + 5700.0 : rounds * (pairs / n + 4700.0) + 2500.0;
                if (watersPerBrick > 0) cost = std::fabs(nWaters / n / watersPerBrick - 1.0) + 1e-4 * active;
                if (cost >= best || aaShdPruneBytes(aaShdSizes(nWaters, box, lcfg, x, y, z)) + kShdStaticBytes > size_t(smemLimit)) continue;
                best = cost, grid[0] = x, grid[1] = y, grid[2] = z;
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
        if (!aaShdPickGrid(aaShdFull(nWaters, box0), box0, sws.smCount, sws.smemLimit, lcfg, sws.cfg.watersPerBrick, grid)) return false;
    }
    sws.nBricks = sws.maxBricks = grid[0] * grid[1] * grid[2];

    sws.impl     = new AaShdListWorkspace::Impl;
    AaShdView& v = sws.impl->v;
    v          = aaShdSizes(aaShdFull(nWaters, box0), box0, lcfg, grid[0], grid[1], grid[2]);
    v.nWaters  = nWaters, v.nSolute = nSolute, v.dt = params.dt;

    bool       ok   = true;
    const auto make = [&](auto*& p, size_t n) {
        void* q = nullptr;
        ok      = ok && cudaMalloc(&q, std::max<size_t>(n, 1) * sizeof(*p)) == cudaSuccess;
        if (q) sws.impl->memory.push_back(q);
        p = static_cast<std::remove_reference_t<decltype(p)>>(q);
    };
    const size_t nb = size_t(v.nBricks);
    make(v.planeX, size_t(aaShdPlaneCount(v)));
    v.planeY = v.planeX + v.nx + 1, v.planeZ = v.planeY + size_t(v.nx) * (v.ny + 1);
    make(v.order, nb * v.capHome), make(v.filled, nb);
    make(v.brickStart, nb), make(v.brickEnd, nb);
    make(v.slotCount, nb), make(v.cellCount, nb), make(v.slot, nb * v.capSlots), make(v.cell, nb * v.capCells);
    make(v.inner, nb), make(v.parts, 2 * nb), make(v.active, nb * v.capActive), make(v.head, nb * v.capCols), make(v.cols, nb * 2 * v.capCols);
    make(v.refOuter, size_t(nWaters)), make(v.refInner, size_t(nWaters)), make(v.refSol, size_t(std::max(nSolute, 0)));
    make(v.skinFlags, 4), make(v.ways, 2 * kShdWays), make(v.stale, 1), make(v.done, 1), make(v.seen, size_t(nWaters) * 2);
    make(sws.impl->ewald, size_t(kEwaldLutSize));
    std::vector<float2> table(kEwaldLutSize);
    aaBuildEwaldG2LutHost(table.data(), params.ewaldBeta, params.rc);
    sws.impl->beta = params.ewaldBeta, sws.impl->rc = params.rc;
    sws.impl->fit = aaShdMakeFit(params.ewaldBeta, params.rc2);
    sws.impl->smooth = aaShdMakeSmoothFit(params), sws.impl->params = params;
    ok = ok && cudaMemcpy(sws.impl->ewald, table.data(), table.size() * sizeof(float2), cudaMemcpyHostToDevice) == cudaSuccess;
    ok = ok && cudaMemset(v.seen, 0, size_t(nWaters) * 2 * sizeof(uint32_t)) == cudaSuccess;
    ok = ok && cudaMemset(v.skinFlags, 0, 4 * sizeof(uint32_t)) == cudaSuccess && cudaMemset(v.done, 0, sizeof(int32_t)) == cudaSuccess;
    ok = ok && cudaMemset(v.ways, 0, 2 * kShdWays * sizeof(uint32_t)) == cudaSuccess && cudaMemset(v.stale, 0, sizeof(int32_t)) == cudaSuccess;
    ok = ok && cudaFuncSetAttribute(aaShdSearchKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(AaShdSearchMem))) == cudaSuccess;
    ok = ok && cudaFuncSetAttribute(aaShdPruneKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(aaShdPruneBytes(v))) == cudaSuccess;
    ok = ok && std::max(aaShdPlanBytes(v), aaShdPruneBytes(v)) + kShdStaticBytes <= size_t(sws.smemLimit);
    ok = ok && cudaFuncSetAttribute(aaShdPlanKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(aaShdPlanBytes(v))) == cudaSuccess;
    ok = ok && cudaMemset(v.planeX, 0, size_t(aaShdPlaneCount(v)) * sizeof(uint32_t)) == cudaSuccess && cudaMemset(v.filled, 0, nb * sizeof(uint32_t)) == cudaSuccess;
    ok = ok && cudaMemset(v.inner, 0, nb * sizeof(int4)) == cudaSuccess && cudaMemset(v.parts, 0, 2 * nb * sizeof(int4)) == cudaSuccess;
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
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
    const float r0 = sws.impl->smooth.r0, dOH = sws.impl->params.dOH;
    v.rFar    = r0 > 0.0f ? std::min(sws.impl->rc + dOH + v.skinInner + kShdMargin, v.rInner) : v.rInner;
    v.rMiddle = r0 > 0.0f ? std::min(r0 + 2.0f * dOH + v.skinInner + kShdMargin, v.rFar) : v.rInner;
    return v;
}

// Sorts the waters and makes both lists and listWs.d_nbrSW. Can be captured in a graph; no host synchronization. With `conditional` the kernels
// return at once while d_skinFlags[0] is 0 (five empty launches).
inline void launchShdFullRebuild(AaWaterArrays W, AaSoluteArrays S, AaListWorkspace& listWs, AaShdListWorkspace& sws, const AaBoxState* d_box, const AaListConfig& lcfg, AaAccumulators* d_acc, cudaStream_t stream, bool conditional = false)
{
    if (W.nWaters <= 0 || !sws.impl) return;
    const AaShdView v = aaShdViewFor(sws, lcfg);
    const int       c = conditional ? 1 : 0;
    aaShdPlanKernel<<<(v.nWaters + kShdBlock - 1) / kShdBlock, kShdBlock, aaShdPlanBytes(v), stream>>>(W, v, d_box, c, d_acc);
    aaShdSortKernel<<<v.nBricks, kShdBlock, 0, stream>>>(W, listWs, v, d_box, c, d_acc);
    aaShdSearchKernel<<<v.nBricks, aaShdThreads(sws, sizeof(AaShdSearchMem)), sizeof(AaShdSearchMem), stream>>>(W, listWs, v, d_box, c, d_acc);
    if (S.nSolute > 0)
    {
        aaShdSoluteWaterKernel<<<S.nSolute, 512, 0, stream>>>(S, W.wO, v, d_box, listWs.d_nbrSW, listWs.d_countSW, lcfg.rOuterSW, lcfg.maxSolWater, c, d_acc);
    }
    aaShdPruneKernel<<<v.nBricks, aaShdThreads(sws, aaShdPruneBytes(v)), aaShdPruneBytes(v), stream>>>(W, v, d_box, conditional ? 0 : -1, 1, d_acc);
}

// Makes the inner list again from the outer one; no water changes its place. With `conditional` only if d_skinFlags[1] is set.
inline void launchShdPrune(AaWaterArrays W, AaShdListWorkspace& sws, const AaBoxState* d_box, const AaListConfig& lcfg, AaAccumulators* d_acc, cudaStream_t stream, bool conditional = false)
{
    if (W.nWaters <= 0 || !sws.impl) return;
    const AaShdView v = aaShdViewFor(sws, lcfg);
    aaShdPruneKernel<<<v.nBricks, aaShdThreads(sws, aaShdPruneBytes(v)), aaShdPruneBytes(v), stream>>>(W, v, d_box, conditional ? 1 : -1, 0, d_acc);
}

// To be called every kShdPruneSteps steps, then the conditional prune, and between them every kShdRebuildSteps steps the conditional rebuild.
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
        const auto count = copy(v.cellCount, nb);
        const auto slot  = copy(v.slot, nb * v.capSlots);
        const auto cell  = copy(v.cell, nb * v.capCells);
        for (size_t b = 0; b < count.size() && b < nb && !cell.empty(); ++b)
        {
            const uint32_t* const s = slot.data() + b * v.capSlots;
            for (int c = 0; c < count[b]; ++c)
            {
                const uint16_t* const p = reinterpret_cast<const uint16_t*>(&cell[b * v.capCells + c]);
                for (int k = 1; k < 8; ++k)
                    if (int(p[k]) < v.capSlots) outerPairsOut->push_back(id(s[p[0]])), outerPairsOut->push_back(id(s[p[k]]));
            }
        }
    }
}

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V2_SHD_LIST_CUH
