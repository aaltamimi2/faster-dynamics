// The end of a plain step in one launch: mesh force, water update and solute update (SOLIS, AA-V2 2026-12-23).
//
// With one stream these three kernels run one after the other, although the solute update is one chain of dependent
// operations in very few blocks and a water needs nothing but the mesh forces of its own three atoms. Here every water and
// every star of the solute (an atom with the hydrogens bound to it, see aa_lincs.cuh) gathers the mesh forces of its atoms
// and is then updated by the same threads, stars and waters side by side. fPme is neither read nor written.
//
// For plain steps only (AaMdIntegrator::plainStepOk) without output of forces: energies, virial, coupling and COM removal
// need the separate kernels. Both ways share the update itself: aaWaterUpdatePlain and aaSoluteUpdateLincsBody.
#ifndef GMX5X_AA_V2_FINISH_CUH
#define GMX5X_AA_V2_FINISH_CUH

#include "aa_integrator.cuh"
#include "aa_lincs.cuh"
#include "aa_types.cuh"
#include "aa_v2_pme_general.cuh"

namespace gmx5x
{
namespace aa
{

#ifdef __CUDACC__

AA_D float aaPick4(const float (&v)[4], const int i) { return i == 0 ? v[0] : i == 1 ? v[1] : i == 2 ? v[2] : v[3]; }

// One lane's share of the mesh force on an atom, before the factors of aaMeshForce: its 4 x 4 mesh cells with z cell kz.
// Four neighbouring lanes take kz = 0..3, so that they read one row of the mesh in one memory request.
AA_D float3 aaMeshSumZ(const float3 pos, const int kz, const float3 invBox, const AaMeshView& m)
{
    int   gx, gy, gz;
    float fx, fy, fz;
    aaPmeGridCoord(pos.x, invBox.x, m.nx, gx, fx);
    aaPmeGridCoord(pos.y, invBox.y, m.ny, gy, fy);
    aaPmeGridCoord(pos.z, invBox.z, m.nz, gz, fz);
    float wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
    aaOrder4BSplineValDeriv(fx, wx[0], wx[1], wx[2], wx[3], dx[0], dx[1], dx[2], dx[3]);
    aaOrder4BSplineValDeriv(fy, wy[0], wy[1], wy[2], wy[3], dy[0], dy[1], dy[2], dy[3]);
    aaOrder4BSplineValDeriv(fz, wz[0], wz[1], wz[2], wz[3], dz[0], dz[1], dz[2], dz[3]);
    const int iz  = aaWrapGrid(gz + kz, m.nz);
    float     sum = 0.0f, sumX = 0.0f, sumY = 0.0f;
#pragma unroll
    for (int kx = 0; kx < 4; ++kx)
    {
        const int plane = aaWrapGrid(gx + kx, m.nx) * m.ny;
        float     row = 0.0f, rowY = 0.0f;
#pragma unroll
        for (int ky = 0; ky < 4; ++ky)
        {
            const float p = __ldg(&m.d_pot[(plane + aaWrapGrid(gy + ky, m.ny)) * m.nz + iz]);
            row           = fmaf(wy[ky], p, row);
            rowY          = fmaf(dy[ky], p, rowY);
        }
        sum  = fmaf(wx[kx], row, sum);
        sumX = fmaf(dx[kx], row, sumX);
        sumY = fmaf(wx[kx], rowY, sumY);
    }
    const float w = aaPick4(wz, kz);
    return make_float3(sumX * w, sumY * w, sum * aaPick4(dz, kz));
}

// The mesh force on an atom of charge q, in the first of its four lanes.
AA_D float3 aaMeshForce(float3 g, const float q, const float3 invBox, const AaMeshView& m)
{
#pragma unroll
    for (int o = 2; o > 0; o >>= 1)
    {
        g.x += __shfl_down_sync(0xffffffffU, g.x, o);
        g.y += __shfl_down_sync(0xffffffffU, g.y, o);
        g.z += __shfl_down_sync(0xffffffffU, g.z, o);
    }
    return make_float3(-q * float(m.nx) * invBox.x * g.x, -q * float(m.ny) * invBox.y * g.y, -q * float(m.nz) * invBox.z * g.z);
}

constexpr int c_finishStars = 4, c_finishWaters = 32;  // per block of 128 threads: a warp per star, four lanes per water
constexpr int c_finishMaxStars = 1024;  // see AaMdIntegrator::plainStepTogetherOk

// Called by one thread: a launch with too few blocks would leave atoms where they are.
AA_D void aaCheckFinishBlocks(const int nSoluteBlocks, const int starsPerBlock, const int watersPerBlock, const int nStars,
                              const int nWaters, AaAccumulators* __restrict__ acc)
{
    if (int64_t(nSoluteBlocks) * starsPerBlock < nStars || (int64_t(gridDim.x) - nSoluteBlocks) * watersPerBlock < nWaters)
    {
        atomicOr(&acc->overflowFlags, int(kFlagListOverflow));
    }
}

// Blocks 0 .. nSoluteBlocks - 1: stars of the solute, the rest: waters.
template<bool ZeroNb>
__global__ void __launch_bounds__(128) aaMeshForceUpdateKernel(const int                          nSoluteBlocks,
                                                               AaWaterArrays                      W,
                                                               AaSoluteArrays                     S,
                                                               const AaLincsView                  L,
                                                               const AaMeshView                   m,
                                                               const AaSettleParams               sp,
                                                               const float                        dt,
                                                               const float                        invdt,
                                                               const float                        invMO,
                                                               const float                        invMH,
                                                               const AaBoxState* __restrict__     d_box,
                                                               gmx5x::CouplingState* __restrict__ cs,
                                                               AaAccumulators* __restrict__       acc,
                                                               const float                        wPme)
{
    if (blockIdx.x == gridDim.x - 1 && threadIdx.x == 127)
    {
        aaCheckFinishBlocks(nSoluteBlocks, c_finishStars, c_finishWaters, L.nStars, W.nWaters, acc);
        aaAdvancePlainStep(cs, wPme, acc);
    }
    const float3 box = d_box->box, invBox = d_box->invBox;
    const int    lane = threadIdx.x & 31, kz = lane & 3;
    if (int(blockIdx.x) < nSoluteBlocks)
    {
        // four lanes for each atom of the star, whose first lane then updates all of them
        constexpr int nAt  = 1 + c_starMaxArms;
        const int     st   = blockIdx.x * c_finishStars + (threadIdx.x >> 5), k = lane >> 2;
        const bool    used = st < L.nStars;
        const int4    a = L.starAtoms[used ? st : 0], b = L.starMore[used ? st : 0];
        const int     atom = k == 0 ? a.x : k == 1 ? a.y : k == 2 ? a.z : k == 3 ? a.w : b.x;
        const float4  xq = used && k <= b.y ? S.xq[atom] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float3        own = make_float3(0.0f, 0.0f, 0.0f), f[nAt];
        if (xq.w != 0.0f)
        {
            own = aaMeshSumZ(make_float3(xq.x, xq.y, xq.z), kz, invBox, m);
        }
        own = aaMeshForce(own, xq.w, invBox, m);
#pragma unroll
        for (int j = 0; j < nAt; ++j)
        {
            f[j] = make_float3(__shfl_sync(0xffffffffU, own.x, 4 * j), __shfl_sync(0xffffffffU, own.y, 4 * j),
                               __shfl_sync(0xffffffffU, own.z, 4 * j));
        }
        aaSoluteUpdateLincsBody<true, false>(lane == 0 ? st : L.nStars, false, 0, S, L, dt, invdt, d_box, nullptr, 0, cs, acc,
                                             1, wPme, c_solutePassFull, f);
        return;
    }
    const int  w    = (int(blockIdx.x) - nSoluteBlocks) * c_finishWaters + (threadIdx.x >> 2);
    const bool used = w < W.nWaters;
    float3     f[3] = { make_float3(0.0f, 0.0f, 0.0f), make_float3(0.0f, 0.0f, 0.0f), make_float3(0.0f, 0.0f, 0.0f) };
    if (used)
    {
        const float4 x[3] = { W.wO[w], W.wH1[w], W.wH2[w] };
#pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            f[k] = aaMeshSumZ(make_float3(x[k].x, x[k].y, x[k].z), kz, invBox, m);
        }
    }
#pragma unroll
    for (int k = 0; k < 3; ++k)
    {
        f[k] = aaMeshForce(f[k], k == 0 ? m.qO : m.qH, invBox, m);
    }
    if (used && kz == 0)
    {
        aaWaterUpdatePlain<ZeroNb>(w, W, sp, dt, invdt, invMO, invMH, box, invBox, acc, wPme, f);
    }
}

// The same without mesh forces in the kick (the steps in between of a split time step): one thread per star or water.
template<bool ZeroNb>
__global__ void __launch_bounds__(128) aaUpdateTogetherKernel(const int                          nSoluteBlocks,
                                                              AaWaterArrays                      W,
                                                              AaSoluteArrays                     S,
                                                              const AaLincsView                  L,
                                                              const AaSettleParams               sp,
                                                              const float                        dt,
                                                              const float                        invdt,
                                                              const float                        invMO,
                                                              const float                        invMH,
                                                              const AaBoxState* __restrict__     d_box,
                                                              gmx5x::CouplingState* __restrict__ cs,
                                                              AaAccumulators* __restrict__       acc)
{
    if (blockIdx.x == gridDim.x - 1 && threadIdx.x == 127)
    {
        aaCheckFinishBlocks(nSoluteBlocks, 128, 128, L.nStars, W.nWaters, acc);
        aaAdvancePlainStep(cs, 0.0f, acc);
    }
    if (int(blockIdx.x) < nSoluteBlocks)
    {
        aaSoluteUpdateLincsBody<true, false>(blockIdx.x * 128 + threadIdx.x, false, 0, S, L, dt, invdt, d_box, nullptr, 0, cs,
                                             acc, 1, 0.0f, c_solutePassFull);
        return;
    }
    const int w = (int(blockIdx.x) - nSoluteBlocks) * 128 + threadIdx.x;
    if (w < W.nWaters)
    {
        aaWaterUpdatePlain<ZeroNb>(w, W, sp, dt, invdt, invMO, invMH, d_box->box, d_box->invBox, acc, 0.0f);
    }
}
#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V2_FINISH_CUH
