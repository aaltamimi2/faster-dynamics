// AA-v3: sums over the threads of a warp or a block in FP32 (KIRA).
//
// Most cards are 64 times slower in FP64 than in FP32: an RTX 4080 does 2 FP64 operations or conversions per clock and SM (CUDA Best Practices Guide,
// section 12.1.1). So energies, virials, kinetic energies and momenta of a block are added pair by pair in FP32, which keeps the error near 1e-7 of
// the sum of the magnitudes, and only the sum of the block becomes FP64.
#ifndef GMX5X_AA_V3_BLOCK_SUM_CUH
#define GMX5X_AA_V3_BLOCK_SUM_CUH

#include "aa_v3_types.hpp"

namespace gmx5x
{
namespace aa
{
namespace v3
{

// Virial of a force f at the place d relative to a fixed point of its term: Xi_ab = -1/2 d_a f_b, order of the contract (xx, yy, zz, xy, xz, yz)
AA_HD void aaAddVirial(float (&vir)[6], float3 d, float3 f)
{
    const float3 h = make_float3(-0.5f * d.x, -0.5f * d.y, -0.5f * d.z);
    vir[0] = fmaf(h.x, f.x, vir[0]), vir[1] = fmaf(h.y, f.y, vir[1]), vir[2] = fmaf(h.z, f.z, vir[2]);
    vir[3] = fmaf(h.x, f.y, vir[3]), vir[4] = fmaf(h.x, f.z, vir[4]), vir[5] = fmaf(h.y, f.z, vir[5]);
}

#ifdef __CUDACC__
// Lane 0 gets the sum of the warp. All 32 lanes have to come here.
AA_D float aaWarpSumF(float v)
{
#    pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = v + __shfl_down_sync(0xffffffffU, v, o);
    return v;
}

// Sums of N numbers per thread over the block; thread k hands sum k (FP64) to put(k, sum) unless it is zero. All threads of the block have to come here, and a
// second call with the same N and Block needs a __syncthreads() in front of it.
template<int N, int Block, class Put>
AA_D void aaBlockSum(const float (&val)[N], Put put)
{
    static_assert(Block % 32 == 0 && N <= Block, "one thread for each sum");
    __shared__ float part[N][Block / 32];
    const int        lane = threadIdx.x & 31, warp = threadIdx.x >> 5, k = threadIdx.x;
#    pragma unroll
    for (int n = 0; n < N; ++n)
    {
        const float s = aaWarpSumF(val[n]);
        if (lane == 0) part[n][warp] = s;
    }
    __syncthreads();
    if (k >= N) return;
    float all = 0.0f;
#    pragma unroll
    for (int w = 0; w < Block / 32; ++w) all = all + part[k][w];
    if (all != 0.0f) put(k, double(all));
}
#endif // __CUDACC__

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_BLOCK_SUM_CUH
