// CG-V79: what KIRA's kernels share: device arrays, tables from beads to slots, sums over a block.
#ifndef GMX5X_KIRA_V79_COMMON_CUH
#define GMX5X_KIRA_V79_COMMON_CUH

#include "kira_v79_physics.hpp"
#include "orion_v79_cv.hpp" // Two
#include "orion_v79_state.cuh"

#include <algorithm>

namespace gmx5x
{
namespace v79
{
namespace kira
{

// ------------------------------------------------------------------------------------------------------ device arrays
// They belong to one part, are made in its constructor and live as long as it does.
class Arrays
{
public:
    Arrays() = default;
    Arrays(const Arrays&) = delete;
    Arrays& operator=(const Arrays&) = delete;
    ~Arrays()
    {
        for (void* p : owned_) cudaFree(p);
    }
    template<class T>
    T* make(std::size_t n)
    {
        if (n == 0) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, indexable(n) * sizeof(T)) != cudaSuccess)
        {
            (void)cudaGetLastError(); // the loop may go on with another plan, and the next check of a launch would find this error again
            throw NoRoom("no memory left on the card for bonded terms, virtual sites, pulling and the update");
        }
        owned_.push_back(p), bytes_ += n * sizeof(T);
        return static_cast<T*>(p);
    }
    template<class T>
    T* upload(const std::vector<T>& v)
    {
        T* p = make<T>(v.size());
        if (p && cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("copy to the device failed");
        return p;
    }
    std::size_t bytes() const { return bytes_; }

private:
    std::vector<void*> owned_;
    std::size_t        bytes_ = 0;
};
// Forces on groups of beads that the host knows when it queues the update, and that ride there: each bead of group g gets weight * force[g]. In numbers of 48 bits, and the bead's force is rounded once more,
// so the bits are those of centreForcesKernel. For PLUMED's forces on centres of mass, see Centres::ride()
constexpr int kMostGroups = 8;
struct alignas(16) GroupShare
{
    Two weight;
    int group; // -1: none
};
} // namespace kira
struct GroupForces
{
    const kira::GroupShare* shares = nullptr;               // [places of all blocks of the update], null: there are no such forces
    unsigned                some   = 0;                     // bit g: group g has a force
    Two                     force[kira::kMostGroups][3] = {};
};
namespace kira
{
inline int blocksFor(std::size_t items, int threads, int most) { return int(std::min<std::size_t>((items + std::size_t(threads) - 1) / std::size_t(threads), std::size_t(std::max(1, most)))); }

// ------------------------------------------------------------------------------------------------ beads and their slots
// A list of beads in input order and their slots of the moment. Every remap() writes the slots anew.
struct SlotList
{
    const int* beads = nullptr;
    int*       slots = nullptr;
    int        n     = 0;
};
template<int = 0>
__global__ void __launch_bounds__(256) slotsKernel(const SlotList l, const int* __restrict__ slotOfInput)
{
    for (int i = int(blockIdx.x) * 256 + int(threadIdx.x); i < l.n; i += int(gridDim.x) * 256)
    {
        const int b = l.beads[i];
        l.slots[i]  = b < 0 ? -1 : slotOfInput[b];
    }
}
// All bead numbers that one part works with. The part adds its lists, uploads them, and then takes the places of the slots; remap() writes all of them in one launch.
class SlotTable
{
public:
    std::size_t add(const std::vector<int>& beads) // returns the place of the first one
    {
        const std::size_t first = beads_.size();
        beads_.insert(beads_.end(), beads.begin(), beads.end());
        return first;
    }
    void upload(Arrays& a)
    {
        if (beads_.size() > std::size_t(INT32_MAX) / 2) throw NoRoom("more than 2^30 bead numbers in the bonded lists");
        list_.beads = a.upload(beads_), list_.slots = a.make<int>(beads_.size()), list_.n = int(beads_.size());
        std::vector<int>().swap(beads_);
    }
    const int* at(std::size_t first) const { return list_.slots + first; }
    void       remap(cudaStream_t stream, const State& st) const
    {
        if (list_.n) slotsKernel<><<<blocksFor(std::size_t(list_.n), 256, 1024), 256, 0, stream>>>(list_, st.slotOfInput);
    }

private:
    std::vector<int> beads_;
    SlotList         list_{};
};

// ------------------------------------------------------------------------------------------------------------- device
__device__ __forceinline__ Vec<float> xyz(const float4& a) { return { a.x, a.y, a.z }; }
__device__ __forceinline__ Vec<float> xyz(const float3& a) { return { a.x, a.y, a.z }; }
__device__ __forceinline__ Cell<float> cellOf(const State& st)
{
    const float3 len = edges(st.box);
    return { { len.x, len.y, len.z }, st.tilt.xy, st.tilt.xz, st.tilt.yz };
}
// Nothing about the rounding of the next two is left to the compiler, see fused(): the same difference has the same bits in every kernel.
struct Around // finds the image of d nearest to the origin, if that is nearer than half of the smallest height of the box
{
    Cell<float> cell;
    Vec<float>  inv;
    __device__ __forceinline__ Vec<float> nearest(Vec<float> d, Vec<float>& k) const // k: box vectors that it took away
    {
        k.z = rintf(d.z * inv.z);
        d   = { fused(-k.z, cell.xz * cell.edge.x, d.x), fused(-k.z, cell.yz * cell.edge.y, d.y), fused(-k.z, cell.edge.z, d.z) };
        k.y = rintf(d.y * inv.y);
        d.x = fused(-k.y, cell.xy * cell.edge.x, d.x), d.y = fused(-k.y, cell.edge.y, d.y);
        k.x = rintf(d.x * inv.x);
        d.x = fused(-k.x, cell.edge.x, d.x);
        return d;
    }
    __device__ __forceinline__ Vec<float> nearest(Vec<float> d) const
    {
        Vec<float> k;
        return nearest(d, k);
    }
};
__device__ __forceinline__ Around aroundOf(const State& st)
{
    const Cell<float> cell = cellOf(st);
    return { cell, { 1.0f / cell.edge.x, 1.0f / cell.edge.y, 1.0f / cell.edge.z } };
}
template<bool Tilted>
__device__ __forceinline__ Vec<float> unpacked(uint4 a, uint4 b, float3 step, const Tilt& t) // nearest image of a - b; step: edges of the box / 2^32
{
    Vec<float> d{ float(int32_t(a.x - b.x)), float(int32_t(a.y - b.y)), float(int32_t(a.z - b.z)) };
    if (Tilted) d.x = fused(t.xz, d.z, fused(t.xy, d.y, d.x)), d.y = fused(t.yz, d.z, d.y);
    return { times(d.x, step.x), times(d.y, step.y), times(d.z, step.z) };
}
// Many threads add to the same bead. Forces on the grid have the same sum in any order, see onGrid() in orion_v79_state.cuh.
__device__ __forceinline__ Vec<float> onGrid(Vec<float> f) { return { v79::onGrid(f.x), v79::onGrid(f.y), v79::onGrid(f.z) }; }
__device__ __forceinline__ void       addForce(float4* f, int slot, Vec<float> v)
{
    atomicAdd(&f[slot].x, v.x), atomicAdd(&f[slot].y, v.y), atomicAdd(&f[slot].z, v.z);
}
// Virial of a force f at the place d relative to a fixed point of its term: -1/2 d f, order xx, yy, zz, xy, xz, yz
__device__ __forceinline__ void addVirial(float (&vir)[6], Vec<float> d, Vec<float> f)
{
    const Vec<float> h{ -0.5f * d.x, -0.5f * d.y, -0.5f * d.z };
    vir[0] = fmaf(h.x, f.x, vir[0]), vir[1] = fmaf(h.y, f.y, vir[1]), vir[2] = fmaf(h.z, f.z, vir[2]);
    vir[3] = fmaf(h.x, f.y, vir[3]), vir[4] = fmaf(h.x, f.z, vir[4]), vir[5] = fmaf(h.y, f.z, vir[5]);
}
// Lane 0 gets the sum of its warp; all 32 lanes have to come here. Sums are FP32, pair by pair, and become FP64 once: most cards do 2 FP64 operations per clock and SM.
template<class R>
__device__ __forceinline__ R warpSum(R v)
{
    KIRA_UNROLL
    for (int o = 16; o > 0; o >>= 1) v = v + __shfl_down_sync(0xffffffffU, v, o);
    return v;
}
// N sums over a block of Block threads; thread k hands sum k to put(k, sum). A second call with the same N, Block and R needs a barrier in front of it.
template<int N, int Block, class R, class Put>
__device__ __forceinline__ void blockSum(const R (&v)[N], Put put)
{
    static_assert(Block % 32 == 0 && N <= Block, "one thread for each sum");
    __shared__ R part[N][Block / 32];
    const int    lane = threadIdx.x & 31, warp = threadIdx.x >> 5, k = threadIdx.x;
    KIRA_UNROLL
    for (int n = 0; n < N; ++n)
    {
        const R s = warpSum(v[n]);
        if (lane == 0) part[n][warp] = s;
    }
    __syncthreads();
    if (k >= N) return;
    R all = R(0);
    KIRA_UNROLL
    for (int w = 0; w < Block / 32; ++w) all = all + part[k][w];
    put(k, all);
}

} // namespace kira
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_COMMON_CUH
