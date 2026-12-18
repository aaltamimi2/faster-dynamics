// [OPUS] L5: CG-tuned, zero-charge, LJ-only (potential-shift) nonbonded kernels for the gmx5x engine.
//
// Contract (astra_step.cuh, confirmed 2026-12-17 12:56 CST):
//   gmx5x::launchNonbonded(const CgStep&, const StepFlags&, cudaStream_t)
//   - ADDS LJ forces to step.slots.f (slot order). Exclusions are already masked in the list.
//   - Reads list/box/table from device memory on every launch: safe under CUDA-graph replay
//     (list contents change at NS/prune, box at pressure coupling, pointers are stable).
//   - flags.bCalcEner: potTerms6[0] += sum_pairs c12s/12 (r^-12 + repShift) - c6s/6 (r^-6 + dispShift)
//     (GROMACS nbfp scaling {6 C6, 12 C12}; shifts additive, i.e. -rc^-12 and -rc^-6).
//   - flags.bCalcVir : forceVir6[xx,yy,zz,xy,xz,yz] += -1/2 sum_pairs r_ij (x) f_ij  (site virial;
//     the VS3OUT atom-virial correction for system A is added by the vsite spread in L6).
//   - failure bit 1 (value 2) if any per-atom force sum is non-finite.
// Valid only if all charges are exactly zero (exporter asserts qAllZero from the TPR) and the box is
// orthorhombic with every edge >= 2 * rlist (minimum image per pair).
#ifndef GMX5X_OPUS_NONBONDED_CUH
#define GMX5X_OPUS_NONBONDED_CUH

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "astra_pbc.cuh"
#include "astra_step.cuh"

namespace gmx5x
{
namespace opus_nb
{

constexpr int      c_warp      = 32;
constexpr int      c_blockSize = 256; // 8 warps
constexpr int      c_warps     = c_blockSize / c_warp;
constexpr unsigned c_fullMask  = 0xffffffffU;

struct NbParams
{
    const float4*     x;
    float4*           f;
    const CgPairList* list; // device pointer, contents read in-kernel
    const double*     box;  // orthorhombic diagonal, device
    const float2*     lj;   // nTypes*nTypes, {6*C6, 12*C12}
    double*           forceVir6;
    double*           potTerms6;
    int*              failure;
    int               nAtoms;
    int               nTypes;
    float             cutoff2;
    float             dispShift;
    float             repShift;
};

// One warp per row of CI i-slots; lane = jl*CI + il handles i-slot il against entry base+jl.
// FULL: every i owns its row (i != j over the full list), no atomics for f.
// !FULL: half list (i < j); f_j is reduced over the CI i-lanes, then one atomic triple per entry.
template<int CI, bool FULL, bool VIR, bool ENER>
__global__ void __launch_bounds__(c_blockSize) nbLjKernel(NbParams p)
{
    static_assert(CI == 1 || CI == 2 || CI == 4 || CI == 8, "CI must divide the warp");
    constexpr int JL = c_warp / CI; // entries processed per warp iteration

    extern __shared__ float2 s_lj[];
    const int nTypes = p.nTypes;
    for (int t = threadIdx.x; t < nTypes * nTypes; t += blockDim.x)
    {
        s_lj[t] = p.lj[t];
    }
    [[maybe_unused]] __shared__ double s_red[c_warps][7];

    const int*           rowStart = p.list->rowStart;
    const std::uint32_t* entries  = p.list->entries;
    const int            nGroups  = p.list->nGroups;

    const float bx = static_cast<float>(p.box[0]), by = static_cast<float>(p.box[1]),
                bz = static_cast<float>(p.box[2]);
    const float ibx = 1.0F / bx, iby = 1.0F / by, ibz = 1.0F / bz;
    __syncthreads();

    const int lane = threadIdx.x & (c_warp - 1);
    const int warp = threadIdx.x / c_warp;
    const int il   = lane % CI;
    const int jl   = lane / CI;

    // Contiguous rows per block (spatial locality of Morton-sorted slots), round-robin over warps.
    const int rowsPerBlock = (nGroups + gridDim.x - 1) / gridDim.x;
    const int rowBegin     = blockIdx.x * rowsPerBlock;
    const int rowEnd       = min(rowBegin + rowsPerBlock, nGroups);

    [[maybe_unused]] float eAcc = 0.0F;
    [[maybe_unused]] float vxx = 0.0F, vyy = 0.0F, vzz = 0.0F, vxy = 0.0F, vxz = 0.0F, vyz = 0.0F;

    for (int g = rowBegin + warp; g < rowEnd; g += c_warps)
    {
        const int    iSlot  = g * CI + il;
        const bool   iValid = iSlot < p.nAtoms;
        const float4 xi     = iValid ? p.x[iSlot] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        const int    tiRow  = (iValid ? __float_as_int(xi.w) : 0) * nTypes;
        float        fix = 0.0F, fiy = 0.0F, fiz = 0.0F;

        const int start = rowStart[g];
        const int end   = pairEnd(*p.list, g); // v2: inner rows may end inside their outer span
        for (int base = start; base < end; base += JL)
        {
            const int           e      = base + jl;
            const bool          eValid = e < end;
            const std::uint32_t ent    = eValid ? entries[e] : 0U;
            const int           j      = pairJ(ent);
            const bool          use    = (pairMask(ent) >> il) & 1U;

            float fx = 0.0F, fy = 0.0F, fz = 0.0F;
            if (use)
            {
                const float4 xj = p.x[j];
                // GROMACS nbnxm PBC parity (c_pbcShiftBackward): shift the position, then subtract
                // (Astra, src/astra_pbc.cuh); reassociating moves contacts at rvdw in float32.
                const float3 d  = pairCentral(ent) // v2: zero-shift row entry, no PBC arithmetic
                                          ? make_float3(xi.x - xj.x, xi.y - xj.y, xi.z - xj.z)
                                          : nbnxmDisplacement(xi, xj, make_float3(bx, by, bz), make_float3(ibx, iby, ibz));
                const float  dx = d.x, dy = d.y, dz = d.z;
                const float  r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < p.cutoff2)
                {
                    const float2 c     = s_lj[tiRow + __float_as_int(xj.w)];
                    const float  rinv  = rsqrtf(r2); // as the GROMACS CUDA kernel: inv_r2 = rinv * rinv
                    const float  rinv2 = rinv * rinv;
                    const float  rinv6 = rinv2 * rinv2 * rinv2;
                    const float  fscal = (c.y * rinv6 - c.x) * rinv6 * rinv2;
                    fx                 = fscal * dx;
                    fy                 = fscal * dy;
                    fz                 = fscal * dz;
                    if constexpr (ENER)
                    {
                        eAcc += c.y * (rinv6 * rinv6 + p.repShift) * (1.0F / 12.0F)
                                - c.x * (rinv6 + p.dispShift) * (1.0F / 6.0F);
                    }
                    if constexpr (VIR)
                    {
                        vxx += dx * fx;
                        vyy += dy * fy;
                        vzz += dz * fz;
                        vxy += dx * fy;
                        vxz += dx * fz;
                        vyz += dy * fz;
                    }
                }
            }
            fix += fx;
            fiy += fy;
            fiz += fz;
            if constexpr (!FULL)
            {
                // Reduce the reaction on j over the CI lanes that share this entry.
#pragma unroll
                for (int m = 1; m < CI; m <<= 1)
                {
                    fx += __shfl_xor_sync(c_fullMask, fx, m);
                    fy += __shfl_xor_sync(c_fullMask, fy, m);
                    fz += __shfl_xor_sync(c_fullMask, fz, m);
                }
                // Entries beyond the cutoff for all CI lanes contribute exactly zero: skip their atomics.
                if (il == 0 && (fx != 0.0F || fy != 0.0F || fz != 0.0F))
                {
                    atomicAdd(&p.f[j].x, -fx);
                    atomicAdd(&p.f[j].y, -fy);
                    atomicAdd(&p.f[j].z, -fz);
                }
            }
        }
        // Reduce f_i over the JL lanes that share the same i-lane.
#pragma unroll
        for (int m = CI; m < c_warp; m <<= 1)
        {
            fix += __shfl_xor_sync(c_fullMask, fix, m);
            fiy += __shfl_xor_sync(c_fullMask, fiy, m);
            fiz += __shfl_xor_sync(c_fullMask, fiz, m);
        }
        if (jl == 0 && iValid)
        {
            if (!isfinite(fix + fiy + fiz))
            {
                atomicOr(p.failure, 2);
            }
            if constexpr (FULL)
            {
                float4 fi = p.f[iSlot]; // this row owns i: plain read-modify-write
                fi.x += fix;
                fi.y += fiy;
                fi.z += fiz;
                p.f[iSlot] = fi;
            }
            else
            {
                atomicAdd(&p.f[iSlot].x, fix);
                atomicAdd(&p.f[iSlot].y, fiy);
                atomicAdd(&p.f[iSlot].z, fiz);
            }
        }
    }

    if constexpr (VIR || ENER)
    {
        // Full lists visit every pair twice.
        constexpr float pairWeight = FULL ? 0.5F : 1.0F;
        float           red[7]     = { eAcc, vxx, vyy, vzz, vxy, vxz, vyz };
#pragma unroll
        for (int k = 0; k < 7; k++)
        {
#pragma unroll
            for (int m = c_warp / 2; m > 0; m >>= 1)
            {
                red[k] += __shfl_xor_sync(c_fullMask, red[k], m);
            }
        }
        if (lane == 0)
        {
#pragma unroll
            for (int k = 0; k < 7; k++)
            {
                s_red[warp][k] = static_cast<double>(red[k]);
            }
        }
        __syncthreads();
        if (threadIdx.x < 7)
        {
            double sum = 0.0;
#pragma unroll
            for (int w = 0; w < c_warps; w++)
            {
                sum += s_red[w][threadIdx.x];
            }
            if (threadIdx.x == 0)
            {
                if constexpr (ENER)
                {
                    atomicAdd(&p.potTerms6[0], pairWeight * sum);
                }
            }
            else if constexpr (VIR)
            {
                // virial = -1/2 sum_pairs r_ij (x) f_ij
                atomicAdd(&p.forceVir6[threadIdx.x - 1], -0.5 * pairWeight * sum);
            }
        }
    }
}

//! Thread-group-per-row variant for Ci=1 FULL lists (HOOMD-style atom lists): TPR lanes share one i-atom,
//! interleaved over its entries (adjacent lanes read adjacent entries), fi reduced with log2(TPR) shuffles,
//! no j-scatter, non-persistent grid for occupancy. Same physics/PBC/energy/virial conventions as nbLjKernel.
template<int TPR, bool VIR, bool ENER>
__global__ void __launch_bounds__(c_blockSize) nbLjRowKernel(NbParams p)
{
    static_assert(TPR >= 1 && TPR <= 32 && (TPR & (TPR - 1)) == 0, "TPR must be a power of two <= 32");
    extern __shared__ float2 s_lj[];
    const int nTypes = p.nTypes;
    for (int t = threadIdx.x; t < nTypes * nTypes; t += blockDim.x)
    {
        s_lj[t] = p.lj[t];
    }
    [[maybe_unused]] __shared__ double s_red[c_warps][7];
    const int*           rowStart = p.list->rowStart;
    const std::uint32_t* entries  = p.list->entries;
    const int            nGroups  = p.list->nGroups;
    const float3 box  = make_float3(float(p.box[0]), float(p.box[1]), float(p.box[2]));
    const float3 ibox = make_float3(1.0F / box.x, 1.0F / box.y, 1.0F / box.z);
    __syncthreads();

    [[maybe_unused]] const int lane = threadIdx.x & (c_warp - 1);
    [[maybe_unused]] const int warp = threadIdx.x / c_warp;
    const int sub  = threadIdx.x % TPR;
    const int row  = blockIdx.x * (c_blockSize / TPR) + threadIdx.x / TPR;

    [[maybe_unused]] float eAcc = 0.0F;
    [[maybe_unused]] float vxx = 0.0F, vyy = 0.0F, vzz = 0.0F, vxy = 0.0F, vxz = 0.0F, vyz = 0.0F;
    float fix = 0.0F, fiy = 0.0F, fiz = 0.0F;
    if (row < nGroups)
    {
        const float4 xi    = p.x[row];
        const int    tiRow = __float_as_int(xi.w) * nTypes;
        const int    end   = pairEnd(*p.list, row);
#pragma unroll 4
        for (int e = rowStart[row] + sub; e < end; e += TPR)
        {
            const std::uint32_t ent = entries[e];
            if (pairMask(ent) & 1U)
            {
                const float4 xj = p.x[pairJ(ent)];
                const float3 d  = pairCentral(ent) ? make_float3(xi.x - xj.x, xi.y - xj.y, xi.z - xj.z)
                                                   : nbnxmDisplacement(xi, xj, box, ibox);
                const float  r2 = d.x * d.x + d.y * d.y + d.z * d.z;
                if (r2 < p.cutoff2)
                {
                    const float2 c     = s_lj[tiRow + __float_as_int(xj.w)];
                    const float  rinv  = rsqrtf(r2);
                    const float  rinv2 = rinv * rinv;
                    const float  rinv6 = rinv2 * rinv2 * rinv2;
                    const float  fscal = (c.y * rinv6 - c.x) * rinv6 * rinv2;
                    const float  fx = fscal * d.x, fy = fscal * d.y, fz = fscal * d.z;
                    fix += fx;
                    fiy += fy;
                    fiz += fz;
                    if constexpr (ENER)
                    {
                        eAcc += c.y * (rinv6 * rinv6 + p.repShift) * (1.0F / 12.0F)
                                - c.x * (rinv6 + p.dispShift) * (1.0F / 6.0F);
                    }
                    if constexpr (VIR)
                    {
                        vxx += d.x * fx;
                        vyy += d.y * fy;
                        vzz += d.z * fz;
                        vxy += d.x * fy;
                        vxz += d.x * fz;
                        vyz += d.y * fz;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = TPR / 2; m > 0; m >>= 1)
    {
        fix += __shfl_xor_sync(c_fullMask, fix, m);
        fiy += __shfl_xor_sync(c_fullMask, fiy, m);
        fiz += __shfl_xor_sync(c_fullMask, fiz, m);
    }
    if (row < nGroups && sub == 0)
    {
        float4 fo = p.f[row]; // FULL list: this group owns f[row]
        fo.x += fix;
        fo.y += fiy;
        fo.z += fiz;
        p.f[row] = fo;
        if (!(isfinite(fix) && isfinite(fiy) && isfinite(fiz)))
        {
            atomicOr(p.failure, 2);
        }
    }
    if constexpr (VIR || ENER)
    {
        float red[7] = { eAcc, vxx, vyy, vzz, vxy, vxz, vyz };
#pragma unroll
        for (int k = 0; k < 7; k++)
        {
#pragma unroll
            for (int m = c_warp / 2; m > 0; m >>= 1)
            {
                red[k] += __shfl_xor_sync(c_fullMask, red[k], m);
            }
        }
        if (lane == 0)
        {
#pragma unroll
            for (int k = 0; k < 7; k++)
            {
                s_red[warp][k] = static_cast<double>(red[k]);
            }
        }
        __syncthreads();
        if (threadIdx.x < 7)
        {
            double sum = 0.0;
            for (int w = 0; w < c_warps; w++)
            {
                sum += s_red[w][threadIdx.x];
            }
            if (threadIdx.x == 0)
            {
                if constexpr (ENER)
                {
                    atomicAdd(&p.potTerms6[0], 0.5 * sum);
                }
            }
            else if constexpr (VIR)
            {
                atomicAdd(&p.forceVir6[threadIdx.x - 1], -0.25 * sum); // -1/2 * (1/2 full-list double count)
            }
        }
    }
}

template<int TPR>
inline void launchNbLjRowT(const NbParams& p, int nGroups, bool vir, bool ener, cudaStream_t s)
{
    const int    rowsPerBlock = c_blockSize / TPR;
    const int    grid         = std::max(1, (nGroups + rowsPerBlock - 1) / rowsPerBlock);
    const size_t shmem        = sizeof(float2) * p.nTypes * p.nTypes;
    if (vir && ener) { nbLjRowKernel<TPR, true, true><<<grid, c_blockSize, shmem, s>>>(p); }
    else if (vir) { nbLjRowKernel<TPR, true, false><<<grid, c_blockSize, shmem, s>>>(p); }
    else if (ener) { nbLjRowKernel<TPR, false, true><<<grid, c_blockSize, shmem, s>>>(p); }
    else { nbLjRowKernel<TPR, false, false><<<grid, c_blockSize, shmem, s>>>(p); }
}

//! Lanes per row for launchNonbonded's Ci=1 full-list path; <= 0 selects the size heuristic.
inline int g_rowTpr = 0;

//! Ci=1 FULL list only. nGroups must equal the list's nGroups (host copy; the kernel re-reads it on device).
inline void launchNbLjRow(const NbParams& p, int nGroups, int tpr, bool vir, bool ener, cudaStream_t s)
{
    switch (tpr)
    {
        case 1: launchNbLjRowT<1>(p, nGroups, vir, ener, s); break;
        case 2: launchNbLjRowT<2>(p, nGroups, vir, ener, s); break;
        case 4: launchNbLjRowT<4>(p, nGroups, vir, ener, s); break;
        case 8: launchNbLjRowT<8>(p, nGroups, vir, ener, s); break;
        default: launchNbLjRowT<16>(p, nGroups, vir, ener, s); break;
    }
}

#ifdef GMX5X_LIST_V2
//! Fused rolling prune + LJ forces (Ci=1 FULL lists, TPR lanes per row, v2 list ABI).
//! Streams the OUTER row once: entries with r2 < inner2 are compacted (whole entry: mask + central tag)
//! into target.entries inside the row's outer span, exactly like DeviceList v2 filterInner; forces for
//! r2 < cutoff2 in the same pass. Writes target.rowEnd[row]; row 0 publishes *target.list.
template<int TPR, bool VIR, bool ENER>
__global__ void __launch_bounds__(c_blockSize)
        nbLjRowPruneKernel(NbParams p, const CgPairList* outer, CgListTarget target, float innerRadius)
{
    static_assert(TPR >= 1 && TPR <= 32 && (TPR & (TPR - 1)) == 0, "TPR must be a power of two <= 32");
    extern __shared__ float2 s_lj[];
    const int nTypes = p.nTypes;
    for (int t = threadIdx.x; t < nTypes * nTypes; t += blockDim.x)
    {
        s_lj[t] = p.lj[t];
    }
    [[maybe_unused]] __shared__ double s_red[c_warps][7];
    const int*           rowStart = outer->rowStart;
    const std::uint32_t* entries  = outer->entries;
    const int            nGroups  = outer->nGroups;
    const float3 box    = make_float3(float(p.box[0]), float(p.box[1]), float(p.box[2]));
    const float3 ibox   = make_float3(1.0F / box.x, 1.0F / box.y, 1.0F / box.z);
    const float  inner2 = innerRadius * innerRadius;
    __syncthreads();

    const int      lane   = threadIdx.x & (c_warp - 1);
    const int      warp   = threadIdx.x / c_warp;
    const int      sub    = threadIdx.x % TPR;
    const int      row    = blockIdx.x * (c_blockSize / TPR) + threadIdx.x / TPR;
    const unsigned gmask  = TPR == 32 ? c_fullMask : (((1U << TPR) - 1U) << (lane & ~(TPR - 1)));
    const unsigned ltmask = (1U << lane) - 1U;

    [[maybe_unused]] float eAcc = 0.0F;
    [[maybe_unused]] float vxx = 0.0F, vyy = 0.0F, vzz = 0.0F, vxy = 0.0F, vxz = 0.0F, vyz = 0.0F;
    float fix = 0.0F, fiy = 0.0F, fiz = 0.0F;
    if (row < nGroups) // uniform within a lane group: the ballot below only names this group's lanes
    {
        const float4 xi    = p.x[row];
        const int    tiRow = __float_as_int(xi.w) * nTypes;
        const int    start = rowStart[row];
        const int    end   = pairEnd(*outer, row);
        int          used  = 0;
        for (int base = start; base < end; base += TPR)
        {
            const int     e    = base + sub;
            std::uint32_t ent   = 0U;
            bool          valid = false;
            float3        d     = make_float3(0.0F, 0.0F, 0.0F);
            float         r2    = 0.0F;
            int           tj    = 0;
            if (e < end)
            {
                ent = entries[e];
                if (pairMask(ent) & 1U)
                {
                    const float4 xj = p.x[pairJ(ent)];
                    d  = pairCentral(ent) ? make_float3(xi.x - xj.x, xi.y - xj.y, xi.z - xj.z)
                                          : nbnxmDisplacement(xi, xj, box, ibox);
                    r2    = d.x * d.x + d.y * d.y + d.z * d.z;
                    valid = true;
                    tj    = __float_as_int(xj.w);
                }
            }
            const bool keep = valid && r2 < inner2;
            // Converged neighbouring groups may contribute bits to a partial-mask ballot: keep only ours.
            const unsigned votes = __ballot_sync(gmask, keep) & gmask;
            if (keep)
            {
                target.entries[start + used + __popc(votes & ltmask)] = ent;
            }
            {
                if (valid && r2 < p.cutoff2) // independent of innerRadius: forces always come from the outer list
                {
                    const float2 c     = s_lj[tiRow + tj];
                    const float  rinv  = rsqrtf(r2);
                    const float  rinv2 = rinv * rinv;
                    const float  rinv6 = rinv2 * rinv2 * rinv2;
                    const float  fscal = (c.y * rinv6 - c.x) * rinv6 * rinv2;
                    const float  fx = fscal * d.x, fy = fscal * d.y, fz = fscal * d.z;
                    fix += fx;
                    fiy += fy;
                    fiz += fz;
                    if constexpr (ENER)
                    {
                        eAcc += c.y * (rinv6 * rinv6 + p.repShift) * (1.0F / 12.0F)
                                - c.x * (rinv6 + p.dispShift) * (1.0F / 6.0F);
                    }
                    if constexpr (VIR)
                    {
                        vxx += d.x * fx;
                        vyy += d.y * fy;
                        vzz += d.z * fz;
                        vxy += d.x * fy;
                        vxz += d.x * fz;
                        vyz += d.y * fz;
                    }
                }
            }
            used += __popc(votes);
        }
        if (sub == 0)
        {
            target.rowEnd[row] = start + used;
            if (row == 0)
            {
                *target.list = CgPairList{ outer->rowStart, target.entries, outer->nGroups, outer->nEntries,
                                           outer->Ci,       innerRadius,    target.rowEnd };
            }
        }
    }
#pragma unroll
    for (int m = TPR / 2; m > 0; m >>= 1)
    {
        fix += __shfl_xor_sync(c_fullMask, fix, m);
        fiy += __shfl_xor_sync(c_fullMask, fiy, m);
        fiz += __shfl_xor_sync(c_fullMask, fiz, m);
    }
    if (row < nGroups && sub == 0)
    {
        float4 fo = p.f[row];
        fo.x += fix;
        fo.y += fiy;
        fo.z += fiz;
        p.f[row] = fo;
        if (!(isfinite(fix) && isfinite(fiy) && isfinite(fiz)))
        {
            atomicOr(p.failure, 2);
        }
    }
    if constexpr (VIR || ENER)
    {
        float red[7] = { eAcc, vxx, vyy, vzz, vxy, vxz, vyz };
#pragma unroll
        for (int k = 0; k < 7; k++)
        {
#pragma unroll
            for (int m = c_warp / 2; m > 0; m >>= 1)
            {
                red[k] += __shfl_xor_sync(c_fullMask, red[k], m);
            }
        }
        if (lane == 0)
        {
#pragma unroll
            for (int k = 0; k < 7; k++)
            {
                s_red[warp][k] = static_cast<double>(red[k]);
            }
        }
        __syncthreads();
        if (threadIdx.x < 7)
        {
            double sum = 0.0;
            for (int w = 0; w < c_warps; w++)
            {
                sum += s_red[w][threadIdx.x];
            }
            if (threadIdx.x == 0)
            {
                if constexpr (ENER)
                {
                    atomicAdd(&p.potTerms6[0], 0.5 * sum);
                }
            }
            else if constexpr (VIR)
            {
                atomicAdd(&p.forceVir6[threadIdx.x - 1], -0.25 * sum);
            }
        }
    }
}

template<int TPR>
inline void launchNbLjRowPruneT(const NbParams& p, int nGroups, const CgPairList* outer, CgListTarget target,
                                float innerRadius, bool vir, bool ener, cudaStream_t s)
{
    const int    rowsPerBlock = c_blockSize / TPR;
    const int    grid         = std::max(1, (nGroups + rowsPerBlock - 1) / rowsPerBlock);
    const size_t shmem        = sizeof(float2) * p.nTypes * p.nTypes;
    if (vir && ener) { nbLjRowPruneKernel<TPR, true, true><<<grid, c_blockSize, shmem, s>>>(p, outer, target, innerRadius); }
    else if (vir) { nbLjRowPruneKernel<TPR, true, false><<<grid, c_blockSize, shmem, s>>>(p, outer, target, innerRadius); }
    else if (ener) { nbLjRowPruneKernel<TPR, false, true><<<grid, c_blockSize, shmem, s>>>(p, outer, target, innerRadius); }
    else { nbLjRowPruneKernel<TPR, false, false><<<grid, c_blockSize, shmem, s>>>(p, outer, target, innerRadius); }
}

inline void launchNbLjRowPrune(const NbParams& p, int nGroups, int tpr, const CgPairList* outer, CgListTarget target,
                               float innerRadius, bool vir, bool ener, cudaStream_t s)
{
    switch (tpr)
    {
        case 1: launchNbLjRowPruneT<1>(p, nGroups, outer, target, innerRadius, vir, ener, s); break;
        case 2: launchNbLjRowPruneT<2>(p, nGroups, outer, target, innerRadius, vir, ener, s); break;
        case 4: launchNbLjRowPruneT<4>(p, nGroups, outer, target, innerRadius, vir, ener, s); break;
        case 8: launchNbLjRowPruneT<8>(p, nGroups, outer, target, innerRadius, vir, ener, s); break;
        default: launchNbLjRowPruneT<16>(p, nGroups, outer, target, innerRadius, vir, ener, s); break;
    }
}
#endif // GMX5X_LIST_V2

//! Number of resident blocks to launch: persistent-style grid so FP64 reductions stay cheap.
inline int nbGridSize(int nGroups, int blocksPerSm)
{
    static int numSms = 0;
    if (numSms == 0)
    {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&numSms, cudaDevAttrMultiProcessorCount, dev);
    }
    const int maxUseful = (nGroups + c_warps - 1) / c_warps;
    return std::max(1, std::min(numSms * blocksPerSm, maxUseful));
}

template<int CI, bool FULL>
inline void launchNbLjFlags(const NbParams& p, int nGroups, bool vir, bool ener, int blocksPerSm, cudaStream_t s)
{
    const int    grid  = nbGridSize(nGroups, blocksPerSm);
    const size_t shmem = sizeof(float2) * p.nTypes * p.nTypes;
    if (vir && ener)
    {
        nbLjKernel<CI, FULL, true, true><<<grid, c_blockSize, shmem, s>>>(p);
    }
    else if (vir)
    {
        nbLjKernel<CI, FULL, true, false><<<grid, c_blockSize, shmem, s>>>(p);
    }
    else if (ener)
    {
        nbLjKernel<CI, FULL, false, true><<<grid, c_blockSize, shmem, s>>>(p);
    }
    else
    {
        nbLjKernel<CI, FULL, false, false><<<grid, c_blockSize, shmem, s>>>(p);
    }
}

template<int CI>
inline void launchNbLjCi(const NbParams& p, int nGroups, bool full, bool vir, bool ener, int blocksPerSm, cudaStream_t s)
{
    if (full)
    {
        launchNbLjFlags<CI, true>(p, nGroups, vir, ener, blocksPerSm, s);
    }
    else
    {
        launchNbLjFlags<CI, false>(p, nGroups, vir, ener, blocksPerSm, s);
    }
}

//! Explicit-arguments entry point, also used by the microbenchmark.
inline void launchNbLj(const NbParams& p, int ci, bool fullList, bool vir, bool ener, cudaStream_t stream, int blocksPerSm = 4)
{
    const int nGroups = (p.nAtoms + ci - 1) / ci;
    switch (ci)
    {
        case 1: launchNbLjCi<1>(p, nGroups, fullList, vir, ener, blocksPerSm, stream); break;
        case 4: launchNbLjCi<4>(p, nGroups, fullList, vir, ener, blocksPerSm, stream); break;
        case 8: launchNbLjCi<8>(p, nGroups, fullList, vir, ener, blocksPerSm, stream); break;
        default: break; // unsupported cluster size: caller must check (CgPairList.Ci is 1, 4 or 8)
    }
}

} // namespace opus_nb

//! gmx5x engine entry point (contract above).
inline void launchNonbonded(const CgStep& step, const StepFlags& flags, cudaStream_t stream)
{
    opus_nb::NbParams p;
    p.x         = step.slots.x;
    p.f         = step.slots.f;
    p.list      = step.list;
    p.box       = step.box;
    p.lj        = step.lj;
    p.forceVir6 = step.forceVir6;
    p.potTerms6 = step.potTerms6;
    p.failure   = step.failure;
    p.nAtoms    = step.nAtoms;
    p.nTypes    = step.nTypes;
    p.cutoff2   = step.cutoff2;
    p.dispShift = step.dispShift;
    p.repShift  = step.repShift;
    if (step.ci == 1 && step.fullList)
    {
        // Thread-group-per-row kernel (L5 bench 2026-12-17: B 22.5 us at TPR=4 vs stock NB 36.5 us;
        // A 5.0 us at TPR=8). Small systems need more lanes per row to fill the GPU.
        const int tpr = opus_nb::g_rowTpr > 0 ? opus_nb::g_rowTpr : (step.nAtoms >= 32768 ? 4 : 8);
        opus_nb::launchNbLjRow(p, step.nAtoms, tpr, flags.bCalcVir, flags.bCalcEner, stream);
        return;
    }
    opus_nb::launchNbLj(p, step.ci, step.fullList, flags.bCalcVir, flags.bCalcEner, stream);
}

#ifdef GMX5X_LIST_V2
//! Prune step (bNS || doPrune): fused inner-list prune (outer -> target, v2 in-span layout) + forces from the
//! OUTER list. Replaces DeviceList::prune + launchNonbonded on those steps. Ci=1 full lists only.
inline void launchPruneAndNonbonded(const CgStep& step, const StepFlags& flags, const CgPairList* outer,
                                    CgListTarget target, float innerRadius, cudaStream_t stream)
{
    if (!(step.ci == 1 && step.fullList))
    {
        throw std::invalid_argument("launchPruneAndNonbonded: only Ci=1 full lists are fused");
    }
    opus_nb::NbParams p;
    p.x         = step.slots.x;
    p.f         = step.slots.f;
    p.list      = step.list;
    p.box       = step.box;
    p.lj        = step.lj;
    p.forceVir6 = step.forceVir6;
    p.potTerms6 = step.potTerms6;
    p.failure   = step.failure;
    p.nAtoms    = step.nAtoms;
    p.nTypes    = step.nTypes;
    p.cutoff2   = step.cutoff2;
    p.dispShift = step.dispShift;
    p.repShift  = step.repShift;
    const int tpr = opus_nb::g_rowTpr > 0 ? opus_nb::g_rowTpr : (step.nAtoms >= 32768 ? 4 : 8);
    opus_nb::launchNbLjRowPrune(p, step.nAtoms, tpr, outer, target, innerRadius, flags.bCalcVir, flags.bCalcEner, stream);
}
#endif

} // namespace gmx5x

#endif // GMX5X_OPUS_NONBONDED_CUH
