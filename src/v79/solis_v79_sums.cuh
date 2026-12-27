// CG-V79.2: the forces on the charges of a direct Ewald sum, added up by all pieces of a launch (SOLIS)
//
// The beads of the charges lie anywhere among the others, and with pieces that add to them directly a launch spent most of its time in atomics. Here the charges lie side by side, in rows of 32: what a
// warp adds goes to three lines of the memory instead of up to 96 places. Every charge gives its sum to its bead once, in the piece that ends last.
// Each part is rounded to the grid of the forces (onGrid), so the order of the pieces doesn't matter, and the bits are the same as if every piece had added to the beads.
#ifndef GMX5X_SOLIS_V79_SUMS_CUH
#define GMX5X_SOLIS_V79_SUMS_CUH

#include "orion_v79_state.cuh"

namespace gmx5x
{
namespace v79
{
namespace ewald
{
struct ChargeSums
{
    float*     d_sum      = nullptr; // [3][stride()] kJ/(mol nm), zero between the launches
    int*       d_finished = nullptr; // pieces, zero between the launches
    const int* d_slot     = nullptr; // [n] where the beads are
    const uint4* d_point  = nullptr; // [n] State::pointOfCharge: position, and the charge as the bits of a float, in the unit of Charges::d_q
    float      pairUnit = 1.0f;    // times such a charge: the charge of the pair forces, whose products need no other factor
    bool       leave = false;        // the update of this step takes the sums, see State::handed
    int        n = 0, others = 0;    // charges, in the order of their beads in the input; pieces of another kind that add to the same sums in the same launch

    static constexpr int kThreads = 128, kRound = 8; // of a block; charges of a thread whose reads are on their way at the same time

    __host__ __device__ int stride() const { return (n + 31) & ~31; }
#ifdef __CUDACC__
    __device__ __forceinline__ void add(const int charge, const float x, const float y, const float z) const
    {
        float* const to = d_sum + charge;
        const size_t s  = size_t(stride());
        atomicAdd(to, onGrid(x)), atomicAdd(to + s, onGrid(y)), atomicAdd(to + 2 * s, onGrid(z));
    }
    // At the end of each piece that may have added something, by all kThreads threads of its block. own: pieces of its kind
    __device__ __forceinline__ void finish(const int own, float4* force) const
    {
        if (leave) return;
        __shared__ int s_last;
        const int      t = threadIdx.x;
        __threadfence();
        __syncthreads();
        if (t == 0)
        {
            __threadfence(); // for the sums of all threads of this block
            s_last = atomicAdd(d_finished, 1) == own + others - 1;
            __threadfence();
        }
        __syncthreads();
        if (!s_last) return;
        if (t == 0) *d_finished = 0;
        const size_t s = size_t(stride());
        for (int first = t; first < n; first += kRound * kThreads)
        {
            int    slot[kRound];
            float3 f[kRound];
#    pragma unroll
            for (int g = 0; g < kRound; ++g)
            {
                const int i = first + g * kThreads;
                slot[g] = -1;
                if (i >= n) continue;
                float* const at = d_sum + i;
                slot[g] = d_slot[i], f[g] = make_float3(at[0], at[s], at[2 * s]);
                at[0] = 0.0f, at[s] = 0.0f, at[2 * s] = 0.0f;
            }
#    pragma unroll
            for (int g = 0; g < kRound; ++g)
            {
                if (slot[g] < 0) continue;
                float4* const to = force + slot[g];
                atomicAdd(&to->x, f[g].x), atomicAdd(&to->y, f[g].y), atomicAdd(&to->z, f[g].z);
            }
        }
    }
#endif
};
} // namespace ewald
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_SOLIS_V79_SUMS_CUH
