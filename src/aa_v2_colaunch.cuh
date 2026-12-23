// Solute forces in the same launch as the PME charge spread (SOLIS, AA-V2 2026-12-23).
//
// With one stream the kernels of a step run one after the other, and the three solute force kernels (solute-water,
// solute-solute, bonded) take 10 us although they use only a few of the GPU's block slots: they are short chains of
// memory reads. In one launch the solute blocks run beside each other and beside the spread. RTX 4080, DDAO: 8.3 us for
// all four together, 7.1 us for the spread alone. On steps without mesh forces (r-RESPA) the same kernel runs with its
// solute blocks only, 3.0 us.
//
// Order within a step: water-water first, because it sets the water forces (the full list stores them, the half lists clear
// them and add) and the solute blocks add to them; then this launch; then transform and gather. Steps with energies and
// very large solutes use the separate kernels (aaCoLaunchFits).
// The physics is that of aaSoluteWaterNbBlock, aaSoluteSoluteBlock and aaBondedBlock, which both ways share.
#ifndef GMX5X_AA_V2_COLAUNCH_CUH
#define GMX5X_AA_V2_COLAUNCH_CUH

#include "aa_bonded.cuh"
#include "aa_solute_nb.cuh"
#include "aa_types.cuh"
#include "aa_v2_pme_general.cuh"

namespace gmx5x
{
namespace aa
{

// Blocks of 128 threads for the solute forces.
struct AaSoluteBlocks
{
    int chunks = 1;  // blocks per solute atom, together they walk through its list of waters
    int water = 0, solute = 0, bonded = 0;
    int total() const { return water + solute + bonded; }
};

// rList: radius of the solute-water list. A list of about 4.19 rList^3 * 33.4 waters gets one block per 128 waters, so a
// thread has one water. From about 100 solute atoms on they fill the GPU with fewer blocks per atom.
inline AaSoluteBlocks aaPlanSoluteBlocks(int nSolute, int nWaters, const AaBondedLists& B, double rList)
{
    AaSoluteBlocks n;
    if (nSolute <= 0)
    {
        return n;
    }
    if (nWaters > 0)
    {
        const double waters = 4.19 * rList * rList * rList * 33.4;
        const int    most   = waters < 1024.0 ? int(waters / 128.0) + 1 : 8;
        const int    room   = 512 / nSolute;
        n.chunks            = room < 1 ? 1 : (room < most ? room : most);
        n.water             = nSolute * n.chunks;
    }
    n.solute = nSolute > 1 ? aaSoluteSoluteBlocks(nSolute) : 0;
    n.bonded = aaBondedBlocks(B);
    return n;
}

inline int aaSpreadBlocks(int nWaters, int nSolute) { return (nWaters + 3) / 4 + (nSolute + 7) / 8; }

// One launch was faster at every size tested (35 to 1,400 solute atoms beside 7,000 waters, by 9 to 12 us). Far above that
// the solute alone fills the GPU for many times the spread, and the separate kernels stay in charge.
inline bool aaCoLaunchFits(const AaSoluteBlocks& n, int nWaters, int nSolute)
{
    return n.total() > 0 && n.total() / 4 <= aaSpreadBlocks(nWaters, nSolute);
}

#ifdef __CUDACC__
__global__ void __launch_bounds__(128) aaSoluteAndSpreadKernel(const AaSoluteBlocks           n,
                                                               const int                      nSpreadWaterBlocks,
                                                               AaSoluteArrays                 S,
                                                               AaWaterArrays                  W,
                                                               AaBondedLists                  B,
                                                               AaSoluteExclTable              excl,
                                                               const uint32_t* __restrict__   d_nbrSW,
                                                               const int* __restrict__        d_countSW,
                                                               const int                      maxSolWater,
                                                               const AaBoxState* __restrict__ d_box,
                                                               const int nx, const int ny, const int nz,
                                                               const AaPhysicsParams        p,
                                                               float* __restrict__          d_charge,
                                                               AaAccumulators* __restrict__ d_acc)
{
    int block = int(blockIdx.x);
    if (block < n.water)
    {
        const int s = block / n.chunks;
        aaSoluteWaterNbBlock<false>(s, block - s * n.chunks, n.chunks, S, W, d_box, d_nbrSW, d_countSW, maxSolWater, p, d_acc);
        return;
    }
    block -= n.water;
    if (block < n.solute)
    {
        aaSoluteSoluteBlock<false>(block, n.solute, S, excl, d_box, p, d_acc);
        return;
    }
    block -= n.solute;
    if (block < n.bonded)
    {
        aaBondedBlock<false>(block, n.bonded, S, B, d_box, d_acc);
        return;
    }
    aaPmeSpreadGroupedBlock(block - n.bonded, W, S, nSpreadWaterBlocks, d_box, nx, ny, nz, p.qO, p.qH, d_charge, d_acc);
}

// Adds the solute forces to fNb of solute and waters; with `spread` also puts all charges on the (empty) mesh.
inline void launchSoluteAndSpread(const AaSoluteBlocks& n, bool spread, AaPmeGeneral& pme, AaSoluteArrays S, AaWaterArrays W,
                                  AaBondedLists B, AaSoluteExclTable excl, const uint32_t* d_nbrSW, const int* d_countSW,
                                  int maxSolWater, const AaBoxState* d_box, const AaPhysicsParams& p, AaAccumulators* d_acc,
                                  cudaStream_t stream)
{
    if (spread)
    {
        launchPmeClearCharges(pme, stream);
    }
    const int blocks = n.total() + (spread ? aaSpreadBlocks(W.nWaters, S.nSolute) : 0);
    aaSoluteAndSpreadKernel<<<blocks, 128, 0, stream>>>(n, (W.nWaters + 3) / 4, S, W, B, excl, d_nbrSW, d_countSW, maxSolWater,
                                                        d_box, pme.nx, pme.ny, pme.nz, p, pme.d_real, d_acc);
}
#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V2_COLAUNCH_CUH
