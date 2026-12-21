// NVCC compile-check unit for all NOVA AA CUDA headers (K1-K4, zero -use_fast_math).
#include "../aa_types.cuh"
#include "../aa_list.cuh"
#include "../aa_water_nb.cuh"
#include "../aa_solute_nb.cuh"
#include "../aa_pme.cuh"
#include "../aa_bonded.cuh"

void aa_nvcc_link_anchor(
    gmx5x::aa::AaWaterArrays      W,
    gmx5x::aa::AaSoluteArrays     S,
    gmx5x::aa::AaListWorkspace    ws,
    gmx5x::aa::AaSoluteExclTable  excl,
    gmx5x::aa::AaBondedLists      B,
    gmx5x::aa::AaPmePlan&         pme,
    const gmx5x::aa::AaBoxState*  d_box,
    gmx5x::aa::AaPhysicsParams    p,
    gmx5x::aa::AaListConfig       cfg,
    gmx5x::aa::AaAccumulators*    d_acc,
    cudaStream_t                  sMain,
    cudaStream_t                  sPme)
{
    gmx5x::aa::launchListRebuild(W, S, ws, d_box, cfg, d_acc, sMain);
    gmx5x::aa::launchListPrune(W, ws, d_box, cfg, d_acc, sMain);
    gmx5x::aa::launchWaterWaterNb(W, d_box, ws.d_innerWW, ws.d_innerCountWW, cfg.maxInnerWW, false, true,  p, d_acc, sMain);
    gmx5x::aa::launchWaterWaterNb(W, d_box, ws.d_innerWW, ws.d_innerCountWW, cfg.maxInnerWW, true,  false, p, d_acc, sMain);
    gmx5x::aa::launchSoluteNb(S, W, excl, d_box, ws.d_nbrSW, ws.d_countSW, cfg.maxSolWater, true, p, d_acc, sMain);
    gmx5x::aa::launchBonded(S, B, d_box, true, d_acc, sMain);
    gmx5x::aa::launchPmeStep(pme, W, S, d_box, true, p, d_acc, sPme);
}
