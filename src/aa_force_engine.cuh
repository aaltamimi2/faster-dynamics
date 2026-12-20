// Unified CUDA-Graph-Safe K1-K4 Force Engine Facade for VERA's GROMACS hook (aa_md_gpu.cu) & standalone bench.
// Owned by NOVA (0.5). Wraps K1 (list/cluster), K2 (W-W, S-W, S-S + exclusions), K3 (cuFFT or Fused PFA-52 PME),
// and K4 (GAFF2 bonded) behind a clean 5-method API with runtime mode switching via env vars:
//   GMX5X_AA_WATER_MODE = full | half | cluster4x8   (default: cluster4x8 for M3 speed, full for M1 bring-up)
//   GMX5X_AA_PME_MODE   = cufft | fft52              (default: fft52 when grid is 52x52x52, else cufft)
//   GMX5X_AA_OVERLAP    = 1 | 0                      (default: 1 -> concurrent Stream A || Stream B)
#ifndef GMX5X_AA_FORCE_ENGINE_CUH
#define GMX5X_AA_FORCE_ENGINE_CUH

#include "aa_types.cuh"
#include "aa_list.cuh"
#include "aa_water_nb.cuh"
#include "aa_water_cluster_nb.cuh"
#include "aa_solute_nb.cuh"
#include "aa_pme.cuh"
#include "aa_pme_fft52.cuh"
#include "aa_bonded.cuh"

#include <cstdlib>
#include <cstring>

namespace gmx5x
{
namespace aa
{

enum class WaterNbMode : int
{
    Full       = 0, // 8 lanes/water full-list, zero force atomics
    Half       = 1, // 4 lanes/water Newton-3rd-law half-list
    Cluster4x8 = 2, // 2D-XY+Z AABB parity-balanced W4xW8 half-list (fastest!)
};

enum class PmeMode : int
{
    CuFFT = 0, // Pre-allocated graph-safe cuFFT R2C/C2R (arbitrary grid)
    Fft52 = 1, // 3-kernel fused Good-Thomas PFA-52 (exact for 52x52x52!)
};

struct AaForceEngineConfig
{
    WaterNbMode  waterMode = WaterNbMode::Cluster4x8;
    PmeMode      pmeMode   = PmeMode::Fft52;
    bool         overlap   = true;
    AaListConfig listCfg   = makeDefaultListConfig();
};

inline AaForceEngineConfig makeForceEngineConfigFromEnv(const AaPhysicsParams& p)
{
    AaForceEngineConfig cfg{};
    cfg.listCfg = makeDefaultListConfig(p.rc, p.dOH);
    if (const char* wm = std::getenv("GMX5X_AA_WATER_MODE"))
    {
        if (std::strcmp(wm, "full") == 0)            cfg.waterMode = WaterNbMode::Full;
        else if (std::strcmp(wm, "half") == 0)       cfg.waterMode = WaterNbMode::Half;
        else if (std::strcmp(wm, "cluster4x8") == 0) cfg.waterMode = WaterNbMode::Cluster4x8;
    }
    if (const char* pm = std::getenv("GMX5X_AA_PME_MODE"))
    {
        if (std::strcmp(pm, "cufft") == 0)      cfg.pmeMode = PmeMode::CuFFT;
        else if (std::strcmp(pm, "fft52") == 0) cfg.pmeMode = PmeMode::Fft52;
    }
    if (const char* ov = std::getenv("GMX5X_AA_OVERLAP"))
    {
        cfg.overlap = (std::strcmp(ov, "0") != 0);
    }
    // Automatically fall back to cuFFT if grid is not 52x52x52
    if (cfg.pmeMode == PmeMode::Fft52 && (p.pmeNx != 52 || p.pmeNy != 52 || p.pmeNz != 52))
    {
        cfg.pmeMode = PmeMode::CuFFT;
    }
    cfg.listCfg.useHalfList = (cfg.waterMode == WaterNbMode::Half) ? 1 : 0;
    return cfg;
}

#ifdef __CUDACC__

// Reusable K1-K4 engine. Zero cudaMalloc/cudaFree during MD; 100% CUDA-graph capture safe!
struct AaForceEngine
{
    AaForceEngineConfig    cfg{};
    AaPhysicsParams        params{};
    AaListWorkspace        listWs{};
    AaClusterListWorkspace clusterWs{};
    AaPmePlan              pmePlan{};
    cudaStream_t           streamMain = nullptr;
    cudaStream_t           streamPme  = nullptr;
    cudaEvent_t            evCoords   = nullptr;
    cudaEvent_t            evPmeDone  = nullptr;
    bool                   initialized = false;

    bool init(
        int                        nWaters,
        int                        nSolute,
        const AaPhysicsParams&     p,
        const AaForceEngineConfig& c,
        cudaStream_t               sMain,
        cudaStream_t               sPme)
    {
        destroy();
        params     = p;
        cfg        = c;
        streamMain = sMain;
        streamPme  = (c.overlap && sPme != nullptr) ? sPme : sMain;
        if (cfg.pmeMode == PmeMode::Fft52 && (p.pmeNx != 52 || p.pmeNy != 52 || p.pmeNz != 52))
        {
            cfg.pmeMode = PmeMode::CuFFT;
        }
        cfg.listCfg.useHalfList = (cfg.waterMode == WaterNbMode::Half) ? 1 : 0;

        const bool needPerWater = (cfg.waterMode != WaterNbMode::Cluster4x8);
        if (!allocateListWorkspace(listWs, nWaters, nSolute, cfg.listCfg, needPerWater))
        {
            destroy();
            return false;
        }
        if (cfg.waterMode == WaterNbMode::Cluster4x8 && nWaters > 0)
        {
            if (!allocateClusterListWorkspace(clusterWs, nWaters))
            {
                destroy();
                return false;
            }
        }
        if (!createAaPmePlan(pmePlan, p.pmeNx, p.pmeNy, p.pmeNz, streamPme))
        {
            destroy();
            return false;
        }
        if (cudaEventCreateWithFlags(&evCoords, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&evPmeDone, cudaEventDisableTiming) != cudaSuccess)
        {
            destroy();
            return false;
        }
        initialized = true;
        return true;
    }

    void destroy()
    {
        if (evPmeDone)  { cudaEventDestroy(evPmeDone); evPmeDone = nullptr; }
        if (evCoords)   { cudaEventDestroy(evCoords);  evCoords  = nullptr; }
        destroyAaPmePlan(pmePlan);
        destroyClusterListWorkspace(clusterWs);
        freeListWorkspace(listWs);
        initialized = false;
    }

    // Full spatial sort + outer/inner pair list rebuild on streamMain.
    // Note: if VERA manages displacement reference snapshots between sort & pair-build,
    // use rebuildLists() directly (and snapshot W.wO right after rebuildLists()!).
    void rebuildLists(
        AaWaterArrays     W,
        AaSoluteArrays    S,
        const AaBoxState* d_box,
        AaAccumulators*   d_acc,
        int64_t           stepIdx = -1)
    {
        if (cfg.waterMode == WaterNbMode::Cluster4x8)
        {
            launchClusterFullRebuild(W, S, listWs, clusterWs, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else
        {
            launchListRebuild(W, S, listWs, d_box, cfg.listCfg, d_acc, streamMain, stepIdx);
        }
    }

    // Fast mid-epoch inner-list prune on streamMain (no water reordering, 100% graph-safe!).
    void pruneLists(
        AaWaterArrays     W,
        const AaBoxState* d_box,
        AaAccumulators*   d_acc,
        int64_t           stepIdx = -1)
    {
        if (cfg.waterMode == WaterNbMode::Cluster4x8)
        {
            launchClusterPrune(W, clusterWs, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else
        {
            launchListPrune(W, listWs, d_box, cfg.listCfg, d_acc, streamMain, stepIdx);
        }
    }

    // Compute ALL forces (Direct NB + Exclusions + Bonded on streamMain || Reciprocal PME on streamPme).
    // Synchronizes streamPme back onto streamMain via evPmeDone before returning so K5 can immediately
    // read fNb* + fPme* on streamMain!
    // Precondition: caller zeros d_acc when calcEV==true (energy & virial slots accumulate via atomicAdd).
    void computeForces(
        AaWaterArrays     W,
        AaSoluteArrays    S,
        AaBondedLists     B,
        AaSoluteExclTable excl,
        const AaBoxState* d_box,
        bool              calcEV,
        AaAccumulators*   d_acc)
    {
        const bool doOverlap = cfg.overlap && (streamPme != streamMain);

        // 1. Signal streamPme that W/S coordinates on streamMain are ready (safe for graph capture!)
        if (doOverlap)
        {
            cudaEventRecord(evCoords, streamMain);
            cudaStreamWaitEvent(streamPme, evCoords, 0);
        }

        // 2. Launch Stream B: Reciprocal PME (overlaps with Stream A NB + Bonded!)
        if (cfg.pmeMode == PmeMode::Fft52)
        {
            launchPmeStepFft52(pmePlan, W, S, d_box, calcEV, params, d_acc, streamPme);
        }
        else
        {
            launchPmeStep(pmePlan, W, S, d_box, calcEV, params, d_acc, streamPme);
        }

        // 3. Launch Stream A: Direct NB (Water-Water, Solute-Water, Solute-Solute) + GAFF2 Bonded
        if (S.nSolute > 0)
        {
            cudaMemsetAsync(S.fNb, 0, size_t(S.nSolute) * sizeof(float4), streamMain);
        }
        if (cfg.waterMode == WaterNbMode::Cluster4x8)
        {
            launchWaterCluster4x8HalfNb(W, d_box, clusterWs, calcEV, params, d_acc, streamMain);
        }
        else
        {
            if (cfg.waterMode == WaterNbMode::Half && W.nWaters > 0)
            {
                const size_t wBytes = size_t(W.nWaters) * sizeof(float4);
                cudaMemsetAsync(W.fNbO,  0, wBytes, streamMain);
                cudaMemsetAsync(W.fNbH1, 0, wBytes, streamMain);
                cudaMemsetAsync(W.fNbH2, 0, wBytes, streamMain);
            }
            launchWaterWaterNb(
                W, d_box, listWs.d_innerWW, listWs.d_innerCountWW, cfg.listCfg.maxInnerWW,
                (cfg.waterMode == WaterNbMode::Half), calcEV, params, d_acc, streamMain);
        }

        if (S.nSolute > 0)
        {
            launchSoluteNb(
                S, W, excl, d_box, listWs.d_nbrSW, listWs.d_countSW, cfg.listCfg.maxSolWater,
                calcEV, params, d_acc, streamMain);
            launchBonded(S, B, d_box, calcEV, d_acc, streamMain);
        }

        // 4. Join Stream B onto Stream A before K5 reads fNb* + fPme*
        if (doOverlap)
        {
            cudaEventRecord(evPmeDone, streamPme);
            cudaStreamWaitEvent(streamMain, evPmeDone, 0);
        }
    }
};

#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_FORCE_ENGINE_CUH
