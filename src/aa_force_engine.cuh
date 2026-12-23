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
#include "aa_water_quad_nb.cuh"
#include "aa_water_tile16_nb.cuh"
#include "aa_water_cellslot_nb.cuh"
#include "aa_solute_nb.cuh"
#include "aa_pme.cuh"
#include "aa_pme_fft52.cuh"
#include "aa_bonded.cuh"

// Feature-detection macros for parallel AA-V2 multi-lane integration (ASTRA / ATLAS / SOLIS / KIRA / ORION):
#define GMX5X_AA_V2_FORCE_ENGINE_API 1
#define GMX5X_AA_HAS_RESPA_HOOK      1
#if defined(__has_include)
#    if __has_include("aa_v2_shd_list.cuh") && __has_include("aa_v2_water_half_nb.cuh")
#        include "aa_v2_shd_list.cuh"
#        include "aa_v2_water_half_nb.cuh"
#        define GMX5X_AA_HAS_SHD_HALF 1
#    else
#        define GMX5X_AA_HAS_SHD_HALF 0
#    endif
#    if __has_include("aa_v2_pme_general.cuh")
#        include "aa_v2_pme_general.cuh"
#        ifdef __CUDACC__
#            include "aa_v2_colaunch.cuh"
#        endif
#        define GMX5X_AA_HAS_PME_GENERAL 1
#    else
#        define GMX5X_AA_HAS_PME_GENERAL 0
#    endif
#else
#    define GMX5X_AA_HAS_SHD_HALF    0
#    define GMX5X_AA_HAS_PME_GENERAL 0
#endif

#include <cstdlib>
#include <cstring>

namespace gmx5x
{
namespace aa
{

enum class WaterNbMode : int
{
    Full       = 0, // 8 lanes/water full-list, zero force atomics (M5: live Core/Shell + float2 LUT)
    Half       = 1, // 8 lanes/water Newton-3rd-law parity half-list
    Cluster4x8 = 2, // 2D-XY+Z AABB parity-balanced W4xW8 half-list (legacy M1)
    Quad4x8    = 3, // M5 Q4xW8 warp-reduced half-list with exact individual j-water union list
    Tile16     = 4, // M5-2 16x16 shared-memory compacted Core/Shell cluster half-list (coalesced atomics!)
    CellSlot   = 5, // ZeroAtomic-Turbo 3x3x3 CellSlot-PairHalf (0 global atomics, 0 ATOMS, 100% bitwise!)
    ShdHalf    = 6, // AA-V2 32-bit SHD Whole-Water Brick Half-List (ATLAS: smem intra + shfl inter + adaptive skin)
};

enum class PmeMode : int
{
    CuFFT   = 0, // Pre-allocated graph-safe cuFFT R2C/C2R (arbitrary grid)
    Fft52   = 1, // 5-kernel zero-smem Good-Thomas PFA-52 (exact for 52x52x52!)
    General = 2, // AA-V2 smooth radix-2/3/5 cuFFT + K3a_spread_fused6 + fast 6.3 us gather (SOLIS)
};

enum class EwaldForceMode : int
{
    Direct    = 0, // Exact degree-8 shifted erfcx (zero table)
    Lut1536   = 1, // Minimax N=1536 shared-memory g(r^2) LUT (6,152 B smem)
    Poly13    = 2, // Zero-smem/zero-LDS pure-FMA Chebyshev degree-13 g(r^2) (8.93e-7 <= 1e-6!)
    Lut1536F2 = 3, // M5 Packed float2 LUT1536 (1 LDS.64 instead of 2 LDS + FSUB; bitwise equal to Lut1536!)
    Cubic64   = 4, // M5-1b Ultra-compact 64-segment piecewise cubic (1 KB smem, 1 LDS.128 + 3 FMAs, 2.08e-7 <= 1e-6!)
};

struct AaForceEngineConfig
{
#if GMX5X_AA_HAS_SHD_HALF
    WaterNbMode    waterMode   = WaterNbMode::ShdHalf;
#else
    WaterNbMode    waterMode   = WaterNbMode::Full;
#endif
#if GMX5X_AA_HAS_PME_GENERAL
    PmeMode        pmeMode     = PmeMode::General;
#else
    PmeMode        pmeMode     = PmeMode::Fft52;
#endif
    bool           overlap         = true;  // Proven +26 us/step overlap in m1b (auto-forced false on Euler driver 580)
    bool           overlapExplicit = false; // True when GMX5X_AA_OVERLAP was explicitly set in env or CLI
    bool           oneChainAuto    = false; // True when aaNeedsOneChain() auto-forced single-stream graph
    int            npme            = 1;     // Mode 2 r-RESPA reciprocal cadence (1 = every step, 2 = every 2nd step)
    bool           useEwaldLut = true;  // Legacy flag (mapped to ewaldMode when GMX5X_AA_EWALD_MODE unset)
    EwaldForceMode ewaldMode   = EwaldForceMode::Cubic64;
    bool           overlapSolute = true; // M5: overlap K2_SW/SS + K4 on streamPme after K3c (all water modes!)
    bool           useTileK1     = false; // FullTurbo v2: Tile-K1 (retired)
    bool           useTwoZone    = false; // FullTurbo v2: single-kernel TwoZone (retired)
    bool           useCoreShell  = false; // M5u Pillar 1: Separate Lean Core + Warp-Compacted Shell (retired)
    bool           use3Zone      = false; // M5v Pillar 2: Lean Branchless 3-Zone [Core|Mid|Far] Full K2_WW (ATOM*=0, RED*=0!)
    bool           useFastK1     = false; // M5v Pillar 3: FastK1 v2 (Hybrid Tile16->d_outerWW 256-thr rebuild + 32-lane prune!)
    bool           useFastPme    = false; // M5v Pillar 1: Lean 6-thr/water fused K3a spread (+ fast 6.3 us gather; fused2 retired)
    bool           useFastSolute = true;  // AA-V2: Multi-block L1 LUT1536 K2_SW_fast_only (7.76 us) + multi-block K2_SS/K4 (2.96 us)
    bool           coLaunch      = true;  // AA-V2: solute forces in the launch of the charge spread (plain steps, one stream)
    bool           joinFinish    = true;  // AA-V2: mesh force and both updates of a plain step in one launch (one stream)
    AaListConfig   listCfg       = makeDefaultListConfig();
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
        else if (std::strcmp(wm, "quad4x8") == 0)    cfg.waterMode = WaterNbMode::Quad4x8;
        else if (std::strcmp(wm, "tile16") == 0)     cfg.waterMode = WaterNbMode::Tile16;
        else if (std::strcmp(wm, "cellslot") == 0)   cfg.waterMode = WaterNbMode::CellSlot;
        else if (std::strcmp(wm, "shd_half") == 0 || std::strcmp(wm, "shd") == 0)
            cfg.waterMode = WaterNbMode::ShdHalf;
    }
    if (const char* pm = std::getenv("GMX5X_AA_PME_MODE"))
    {
        if (std::strcmp(pm, "cufft") == 0)        cfg.pmeMode = PmeMode::CuFFT;
        else if (std::strcmp(pm, "fft52") == 0)   cfg.pmeMode = PmeMode::Fft52;
        else if (std::strcmp(pm, "general") == 0) cfg.pmeMode = PmeMode::General;
    }
    if (const char* ov = std::getenv("GMX5X_AA_OVERLAP"))
    {
        cfg.overlap         = (std::strcmp(ov, "1") == 0);  // an empty value or "false" must not add a stream
        cfg.overlapExplicit = true;
    }
    if (const char* np = std::getenv("GMX5X_AA_NPME"))
    {
        const int v = std::atoi(np);
        if (v >= 1 && v <= 4) cfg.npme = v;
    }
    if (const char* os = std::getenv("GMX5X_AA_OVERLAP_SOLUTE"))
    {
        cfg.overlapSolute = (std::strcmp(os, "0") != 0);
    }
    if (const char* tk = std::getenv("GMX5X_AA_TILE_K1"))
    {
        cfg.useTileK1 = (std::strcmp(tk, "0") != 0);
    }
    if (const char* tz = std::getenv("GMX5X_AA_TWO_ZONE"))
    {
        cfg.useTwoZone = (std::strcmp(tz, "0") != 0);
    }
    if (const char* cs = std::getenv("GMX5X_AA_CORE_SHELL"))
    {
        cfg.useCoreShell = (std::strcmp(cs, "0") != 0);
    }
    if (const char* z3 = std::getenv("GMX5X_AA_3ZONE"))
    {
        cfg.use3Zone = (std::strcmp(z3, "0") != 0);
    }
    if (const char* fk = std::getenv("GMX5X_AA_FAST_K1"))
    {
        cfg.useFastK1 = (std::strcmp(fk, "0") != 0);
    }
    if (const char* pf = std::getenv("GMX5X_AA_PME_FAST"))
    {
        cfg.useFastPme = (std::strcmp(pf, "0") != 0);
    }
    if (const char* sf = std::getenv("GMX5X_AA_SOLUTE_FAST"))
    {
        cfg.useFastSolute = (std::strcmp(sf, "0") != 0);
    }
    if (const char* cl = std::getenv("GMX5X_AA_COLAUNCH"))
    {
        cfg.coLaunch = (std::strcmp(cl, "0") != 0);
    }
    if (const char* jf = std::getenv("GMX5X_AA_FINISH"))
    {
        cfg.joinFinish = (std::strcmp(jf, "0") != 0);
    }
    if (const char* lt = std::getenv("GMX5X_AA_EWALD_LUT"))
    {
        cfg.useEwaldLut = (std::strcmp(lt, "0") != 0);
        if (!cfg.useEwaldLut) cfg.ewaldMode = EwaldForceMode::Direct;
    }
    if (const char* em = std::getenv("GMX5X_AA_EWALD_MODE"))
    {
        if (std::strcmp(em, "direct") == 0)         cfg.ewaldMode = EwaldForceMode::Direct;
        else if (std::strcmp(em, "lut1536") == 0)   cfg.ewaldMode = EwaldForceMode::Lut1536;
        else if (std::strcmp(em, "lut1536f2") == 0) cfg.ewaldMode = EwaldForceMode::Lut1536F2;
        else if (std::strcmp(em, "poly13") == 0)    cfg.ewaldMode = EwaldForceMode::Poly13;
        else if (std::strcmp(em, "cubic64") == 0)   cfg.ewaldMode = EwaldForceMode::Cubic64;
    }
    // Automatically fall back from Fft52 if grid is not 52x52x52
    if (cfg.pmeMode == PmeMode::Fft52 && (p.pmeNx != 52 || p.pmeNy != 52 || p.pmeNz != 52))
    {
#if GMX5X_AA_HAS_PME_GENERAL
        cfg.pmeMode = PmeMode::General;
#else
        cfg.pmeMode = PmeMode::CuFFT;
#endif
    }
    cfg.listCfg = makeDefaultListConfig(p.rc, p.dOH, (cfg.waterMode == WaterNbMode::Half));
#if GMX5X_AA_HAS_SHD_HALF && defined(GMX5X_AA_SHD_SKIN_CADENCE_5_10)
    if (cfg.waterMode == WaterNbMode::ShdHalf)
    {
        cfg.listCfg = aaShdListConfig(cfg.listCfg, p);
    }
#endif
    return cfg;
}

#ifdef __CUDACC__

// Euler driver 580.159.04 (CUDA driver version 13000) auto single-stream guard (V76.1b 9c219e1b):
// Avoids concurrent graph-branch Xid 31 faults under multi-proc time-slicing on sm_80+ GPUs.
inline bool aaNeedsOneChain(int device = 0)
{
    int drv = 0;
    if (cudaDriverGetVersion(&drv) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return false;
    return (prop.major >= 8) && ((drv / 10) == 1300);
}

inline void aaResolveOneChain(AaForceEngineConfig& cfg, int device = 0)
{
    if (!cfg.overlapExplicit && aaNeedsOneChain(device))
    {
        cfg.overlap      = false;
        cfg.oneChainAuto = true;
    }
}

// Reusable K1-K4 engine. Zero cudaMalloc/cudaFree during MD; 100% CUDA-graph capture safe!
struct AaForceEngine
{
    AaForceEngineConfig    cfg{};
    AaPhysicsParams        params{};
    AaListWorkspace        listWs{};
    AaClusterListWorkspace clusterWs{};
    AaQuadListWorkspace     quadWs{};
    AaTile16ListWorkspace   tile16Ws{};
    AaCellSlotListWorkspace cellSlotWs{};
#if GMX5X_AA_HAS_SHD_HALF
    AaShdListWorkspace      shdWs{};
#endif
    AaPmePlan               pmePlan{};
#if GMX5X_AA_HAS_PME_GENERAL
    AaPmeGeneral            pmeGen{};
#endif
    unsigned long long*     d_swFix    = nullptr; // [nWaters * 9] exact int64 fixed-point K2_SW water accum (0-bit repeat!)
    float*                 d_ewaldG   = nullptr; // [kEwaldLutSize] minimax g(r^2) LUT
    float2*                d_ewaldG2  = nullptr; // [kEwaldLutSize] M5 packed float2 LUT (1 LDS.64!)
    float4*                d_ewaldC64 = nullptr; // [kEwaldCubicN]  M5-1b 1 KB Cubic-64 LUT (1 LDS.128 + 3 FMAs!)
    AaEwaldPoly13          ewaldPoly{};          // Zero-smem/zero-LDS degree-13 Chebyshev g(r^2)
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
        cudaStream_t               sPme,
        int                        device = 0,
        const AaBoxState*          box0   = nullptr)
    {
        destroy();
        params     = p;
        cfg        = c;
        aaResolveOneChain(cfg, device);
        streamMain = sMain;
        streamPme  = (cfg.overlap && sPme != nullptr) ? sPme : sMain;
        if (cfg.pmeMode == PmeMode::Fft52 && (p.pmeNx != 52 || p.pmeNy != 52 || p.pmeNz != 52))
        {
#if GMX5X_AA_HAS_PME_GENERAL
            cfg.pmeMode = PmeMode::General;
#else
            cfg.pmeMode = PmeMode::CuFFT;
#endif
        }
        cfg.listCfg.useHalfList = (cfg.waterMode == WaterNbMode::Half) ? 1 : 0;

        const bool needPerWater = (cfg.waterMode != WaterNbMode::Cluster4x8 &&
                                   cfg.waterMode != WaterNbMode::Quad4x8 &&
                                   cfg.waterMode != WaterNbMode::Tile16 &&
                                   cfg.waterMode != WaterNbMode::CellSlot &&
                                   cfg.waterMode != WaterNbMode::ShdHalf);
        if (!allocateListWorkspace(listWs, nWaters, nSolute, cfg.listCfg, needPerWater))
        {
            destroy();
            return false;
        }
        if (cfg.waterMode == WaterNbMode::Full && (cfg.useFastK1 || cfg.useTileK1) &&
            !aaColumnsCanHold(nWaters, kTile16Nxy * kTile16Nxy))
        {
            cfg.useFastK1 = false;
            cfg.useTileK1 = false;
        }
        if (cfg.waterMode == WaterNbMode::ShdHalf)
        {
#if GMX5X_AA_HAS_SHD_HALF
            if (nWaters > 0)
            {
                if (!box0 || box0->volume <= 0.0f ||
                    !allocateShdListWorkspace(shdWs, nWaters, nSolute, cfg.listCfg, params, *box0, device))
                {
                    destroy();
                    return false;
                }
            }
#else
            (void)box0;
            destroy();
            return false;
#endif
        }
#ifdef GMX5X_AA_LEGACY_M5_MODES
        else if (cfg.waterMode == WaterNbMode::Cluster4x8 && nWaters > 0)
        {
            if (!allocateClusterListWorkspace(clusterWs, nWaters))
            {
                destroy();
                return false;
            }
        }
        else if (cfg.waterMode == WaterNbMode::Quad4x8 && nWaters > 0)
        {
            if (!allocateQuadListWorkspace(quadWs, nWaters))
            {
                destroy();
                return false;
            }
        }
        else if ((cfg.waterMode == WaterNbMode::Tile16 || (cfg.waterMode == WaterNbMode::Full && (cfg.useTileK1 || cfg.useFastK1))) && nWaters > 0)
        {
            if (!allocateTile16ListWorkspace(tile16Ws, nWaters))
            {
                destroy();
                return false;
            }
        }
        else if (cfg.waterMode == WaterNbMode::CellSlot && nWaters > 0)
        {
            if (!allocateCellSlotWorkspace(cellSlotWs, nWaters))
            {
                destroy();
                return false;
            }
            cellSlotWs.cellCap = (cfg.ewaldMode == EwaldForceMode::Poly13)
                                     ? kCsCellCapPoly
                                     : ((cfg.ewaldMode == EwaldForceMode::Cubic64) ? kCsCellCapC64 : kCsCellCapLut);
        }
#else
        else if (cfg.waterMode == WaterNbMode::Half ||
                 cfg.waterMode == WaterNbMode::Cluster4x8 ||
                 cfg.waterMode == WaterNbMode::Quad4x8 ||
                 cfg.waterMode == WaterNbMode::Tile16 ||
                 cfg.waterMode == WaterNbMode::CellSlot ||
                 cfg.useTileK1 || cfg.useCoreShell || cfg.use3Zone)
        {
            // Retired M5 experimental modes disabled by default in AA-V2 (compile with -DGMX5X_AA_LEGACY_M5_MODES to enable)
            destroy();
            return false;
        }
        else if (cfg.waterMode == WaterNbMode::Full && cfg.useFastK1 && nWaters > 0)
        {
            if (!allocateTile16ListWorkspace(tile16Ws, nWaters))
            {
                destroy();
                return false;
            }
        }
#endif
        if (cfg.pmeMode == PmeMode::General)
        {
#if GMX5X_AA_HAS_PME_GENERAL
            if (!createAaPmeGeneral(pmeGen, p.pmeNx, p.pmeNy, p.pmeNz, streamPme))
            {
                destroy();
                return false;
            }
#else
            destroy();
            return false;
#endif
        }
        else if (!createAaPmePlan(pmePlan, p.pmeNx, p.pmeNy, p.pmeNz, streamPme))
        {
            destroy();
            return false;
        }
        {
            ewaldPoly = aaBuildEwaldPoly13Host(double(p.ewaldBeta), double(p.rc));
            float h_g[kEwaldLutSize];
            aaBuildEwaldGLutHost(h_g, double(p.ewaldBeta), double(p.rc));
            float2 h_g2[kEwaldLutSize];
            aaBuildEwaldG2LutHost(h_g2, double(p.ewaldBeta), double(p.rc));
            float4 h_c64[kEwaldCubicN];
            aaBuildEwaldCubic64Host(h_c64, double(p.ewaldBeta), double(p.rc));
            if (cudaMalloc(&d_ewaldG, size_t(kEwaldLutSize) * sizeof(float)) != cudaSuccess ||
                cudaMemcpy(d_ewaldG, h_g, size_t(kEwaldLutSize) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMalloc(&d_ewaldG2, size_t(kEwaldLutSize) * sizeof(float2)) != cudaSuccess ||
                cudaMemcpy(d_ewaldG2, h_g2, size_t(kEwaldLutSize) * sizeof(float2), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMalloc(&d_ewaldC64, size_t(kEwaldCubicN) * sizeof(float4)) != cudaSuccess ||
                cudaMemcpy(d_ewaldC64, h_c64, size_t(kEwaldCubicN) * sizeof(float4), cudaMemcpyHostToDevice) != cudaSuccess)
            {
                destroy();
                return false;
            }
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
        if (d_ewaldC64) { cudaFree(d_ewaldC64);        d_ewaldC64 = nullptr; }
        if (d_ewaldG2)  { cudaFree(d_ewaldG2);         d_ewaldG2 = nullptr; }
        if (d_ewaldG)   { cudaFree(d_ewaldG);          d_ewaldG  = nullptr; }
        if (d_swFix)    { cudaFree(d_swFix);           d_swFix   = nullptr; }
#if GMX5X_AA_HAS_PME_GENERAL
        destroyAaPmeGeneral(pmeGen);
#endif
        destroyAaPmePlan(pmePlan);
#if GMX5X_AA_HAS_SHD_HALF
        destroyShdListWorkspace(shdWs);
#endif
        destroyCellSlotWorkspace(cellSlotWs);
        destroyTile16ListWorkspace(tile16Ws);
        destroyQuadListWorkspace(quadWs);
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
        int64_t           stepIdx     = -1,
        bool              conditional = false)
    {
        if (cfg.waterMode == WaterNbMode::ShdHalf)
        {
#if GMX5X_AA_HAS_SHD_HALF
            launchShdFullRebuild(W, S, listWs, shdWs, d_box, cfg.listCfg, d_acc, streamMain, conditional);
#else
            (void)conditional;
#endif
        }
#ifdef GMX5X_AA_LEGACY_M5_MODES
        else if (cfg.waterMode == WaterNbMode::Cluster4x8)
        {
            launchClusterFullRebuild(W, S, listWs, clusterWs, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else if (cfg.waterMode == WaterNbMode::Quad4x8)
        {
            launchQuadFullRebuild(W, S, listWs, quadWs, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else if (cfg.waterMode == WaterNbMode::Tile16)
        {
            launchTile16FullRebuild(W, S, listWs, tile16Ws, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else if (cfg.waterMode == WaterNbMode::CellSlot)
        {
            launchCellSlotFullRebuild(W, S, listWs, cellSlotWs, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else if (cfg.waterMode == WaterNbMode::Full && cfg.useFastK1)
        {
            const int zMode = cfg.use3Zone ? 2 : (cfg.useCoreShell ? 1 : 0);
            launchHybridFullRebuild(W, S, listWs, tile16Ws, d_box, cfg.listCfg, d_acc, streamMain, zMode);
        }
        else if (cfg.waterMode == WaterNbMode::Full && cfg.useTileK1)
        {
            launchTile16FullListRebuild(W, S, listWs, tile16Ws, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else
        {
            launchListRebuild(W, S, listWs, d_box, cfg.listCfg, d_acc, streamMain, stepIdx);
            if (cfg.waterMode == WaterNbMode::Full && (cfg.use3Zone || cfg.useCoreShell))
            {
                const int zMode = cfg.use3Zone ? 2 : 1;
                launchListPrune32(W, listWs, d_box, cfg.listCfg, d_acc, streamMain, stepIdx, zMode);
            }
        }
#else
        else if (cfg.waterMode == WaterNbMode::Full && cfg.useFastK1)
        {
            launchHybridFullRebuild(W, S, listWs, tile16Ws, d_box, cfg.listCfg, d_acc, streamMain, 0);
        }
        else
        {
            launchListRebuild(W, S, listWs, d_box, cfg.listCfg, d_acc, streamMain, stepIdx);
        }
#endif
    }

    // Fast mid-epoch inner-list prune on streamMain (no water reordering, 100% graph-safe!).
    void pruneLists(
        AaWaterArrays     W,
        const AaBoxState* d_box,
        AaAccumulators*   d_acc,
        int64_t           stepIdx     = -1,
        bool              conditional = false)
    {
        if (cfg.waterMode == WaterNbMode::ShdHalf)
        {
#if GMX5X_AA_HAS_SHD_HALF
            launchShdPrune(W, shdWs, d_box, cfg.listCfg, d_acc, streamMain, conditional);
#else
            (void)conditional;
#endif
        }
#ifdef GMX5X_AA_LEGACY_M5_MODES
        else if (cfg.waterMode == WaterNbMode::Cluster4x8)
        {
            launchClusterPrune(W, clusterWs, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else if (cfg.waterMode == WaterNbMode::Quad4x8)
        {
            launchQuadPrune(W, quadWs, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else if (cfg.waterMode == WaterNbMode::Tile16)
        {
            launchTile16Prune(W, tile16Ws, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else if (cfg.waterMode == WaterNbMode::CellSlot)
        {
            launchCellSlotPrune(W, cellSlotWs, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else if (cfg.waterMode == WaterNbMode::Full && cfg.useFastK1)
        {
            const int zMode = cfg.use3Zone ? 2 : (cfg.useCoreShell ? 1 : 0);
            launchHybridFullPrune(W, listWs, d_box, cfg.listCfg, d_acc, streamMain, zMode);
        }
        else if (cfg.waterMode == WaterNbMode::Full && cfg.useTileK1)
        {
            launchTile16FullListPrune(W, listWs, tile16Ws, d_box, cfg.listCfg, d_acc, streamMain);
        }
        else
        {
            if (cfg.waterMode == WaterNbMode::Full && (cfg.use3Zone || cfg.useCoreShell))
            {
                const int zMode = cfg.use3Zone ? 2 : 1;
                launchListPrune32(W, listWs, d_box, cfg.listCfg, d_acc, streamMain, stepIdx, zMode);
            }
            else
                launchListPrune(W, listWs, d_box, cfg.listCfg, d_acc, streamMain, stepIdx);
        }
#else
        else if (cfg.waterMode == WaterNbMode::Full && cfg.useFastK1)
        {
            launchHybridFullPrune(W, listWs, d_box, cfg.listCfg, d_acc, streamMain, 0);
        }
        else
        {
            launchListPrune(W, listWs, d_box, cfg.listCfg, d_acc, streamMain, stepIdx);
        }
#endif
    }

    // Adaptive GPU skin check on streamMain (graph-safe, zero host sync; active in ShdHalf mode).
    void checkSkin(
        AaWaterArrays     W,
        AaSoluteArrays    S,
        const AaBoxState* d_box)
    {
#if GMX5X_AA_HAS_SHD_HALF
        if (cfg.waterMode == WaterNbMode::ShdHalf)
        {
            launchShdCheckSkin(W, S, shdWs, d_box, cfg.listCfg, streamMain);
        }
#else
        (void)W; (void)S; (void)d_box;
#endif
    }

    const uint32_t* skinFlagsPtr() const
    {
#if GMX5X_AA_HAS_SHD_HALF
        return (cfg.waterMode == WaterNbMode::ShdHalf) ? shdWs.d_skinFlags : nullptr;
#else
        return nullptr;
#endif
    }

#if GMX5X_AA_HAS_PME_GENERAL
    // The mesh for the joint end of a plain step (aa_v2_finish.cuh); without d_pot the step ends with the separate kernels.
    AaMeshView finishMesh() const
    {
        const bool ok = cfg.joinFinish && streamPme == streamMain && cfg.pmeMode == PmeMode::General;
        return ok ? aaMeshView(pmeGen, params) : AaMeshView{};
    }
#endif

    // Compute ALL forces (Direct NB + Exclusions + Bonded on streamMain || Reciprocal PME on streamPme).
    // Synchronizes streamPme back onto streamMain via evPmeDone before returning so K5 can immediately
    // read fNb* + fPme* on streamMain!
    // Mode 2 r-RESPA: pass doPme=false on non-PME steps to skip K3 completely; when cfg.npme > 1 or !doPme,
    // solOnPme is forced false so W.fPme*/S.fPme remain 100% pure reciprocal PME forces!
    // Precondition: caller zeros d_acc when calcEV==true (energy & virial slots accumulate via atomicAdd).
    // gatherPme = false: PME stops after the transform back, because the update gathers the mesh forces (see finishMesh).
    void computeForces(
        AaWaterArrays     W,
        AaSoluteArrays    S,
        AaBondedLists     B,
        AaSoluteExclTable excl,
        const AaBoxState* d_box,
        bool              calcEV,
        AaAccumulators*   d_acc,
        bool              zeroWaterNbBuffers = true,
        bool              zeroSoluteNbBuffer = true,
        bool              doPme              = true,
        bool              gatherPme          = true)
    {
        if (!gatherPme && (calcEV || streamPme != streamMain || cfg.pmeMode != PmeMode::General))
        {
            throw std::runtime_error("computeForces: only PmeMode::General with one stream and without energies can leave out the gather");
        }
        const bool doOverlap = cfg.overlap && (streamPme != streamMain) && doPme;

        // 1. Signal streamPme that W/S coordinates on streamMain are ready (safe for graph capture!)
        if (doOverlap)
        {
            cudaEventRecord(evCoords, streamMain);
            cudaStreamWaitEvent(streamPme, evCoords, 0);
        }

        // Solute forces in the launch of the charge spread: then all of PME follows K2_WW, which sets the water forces the
        // solute part adds to. Not with energies, a second stream or a solute that would dominate the launch.
        bool together = false;
#if GMX5X_AA_HAS_PME_GENERAL
        const AaSoluteBlocks solBlocks = aaPlanSoluteBlocks(S.nSolute, W.nWaters, B, double(cfg.listCfg.rOuterSW));
        together = cfg.coLaunch && !calcEV && streamPme == streamMain && cfg.pmeMode == PmeMode::General
                   && aaCoLaunchFits(solBlocks, W.nWaters, S.nSolute);
#endif

        // 2. Launch Stream B: Reciprocal PME (overlaps with Stream A NB + Bonded when doOverlap!)
        if (doPme && !together)
        {
            if (cfg.pmeMode == PmeMode::General)
            {
#if GMX5X_AA_HAS_PME_GENERAL
                launchPmeGeneral(pmeGen, W, S, d_box, calcEV, params, d_acc, streamPme, gatherPme);
#endif
            }
            else if (cfg.pmeMode == PmeMode::Fft52)
            {
                launchPmeStepFft52(pmePlan, W, S, d_box, calcEV, params, d_acc, streamPme, cfg.useFastPme);
            }
            else
            {
                launchPmeStep(pmePlan, W, S, d_box, calcEV, params, d_acc, streamPme, cfg.useFastPme);
            }
        }

        // 3. Launch Stream A: Direct NB (Water-Water) + Solute NB/Bonded
        // M5-1b Pillar 1b: when overlap && doPme && npme==1 && overlapSolute, run K2_SW/SS + K4 on streamPme
        // right after K3c (adding water reaction forces into W.fPme*). Under r-RESPA (npme > 1) or !doPme,
        // solOnPme MUST be false so W.fPme* stays 100% pure reciprocal PME force!
        const bool solOnPme = (S.nSolute > 0) && doOverlap && doPme && (cfg.npme == 1) && cfg.overlapSolute;
        if (S.nSolute > 0 && zeroSoluteNbBuffer)
        {
            cudaMemsetAsync(S.fNb, 0, size_t(S.nSolute) * sizeof(float4), solOnPme ? streamPme : streamMain);
        }
        const float*         lutPtr   = (cfg.ewaldMode == EwaldForceMode::Lut1536)   ? d_ewaldG   : nullptr;
        const float2*        lutF2Ptr = (cfg.ewaldMode == EwaldForceMode::Lut1536F2) ? d_ewaldG2  : nullptr;
        const float4*        c64Ptr   = (cfg.ewaldMode == EwaldForceMode::Cubic64)   ? d_ewaldC64 : nullptr;
        const AaEwaldPoly13* polyPtr  = (cfg.ewaldMode == EwaldForceMode::Poly13)    ? &ewaldPoly : nullptr;
        if (cfg.waterMode == WaterNbMode::ShdHalf)
        {
#if GMX5X_AA_HAS_SHD_HALF
            // Default Cubic64 routes to packed float2 LUT1536F2 (d_ewaldG2) so ShdHalf never silently falls back to slow Direct erfc!
            const float2* shdLutF2 = (cfg.ewaldMode == EwaldForceMode::Cubic64) ? d_ewaldG2 : lutF2Ptr;
            const float4* shdC64   = (cfg.ewaldMode == EwaldForceMode::Cubic64) ? nullptr   : c64Ptr;
            launchShdWaterHalfNb(W, d_box, shdWs, calcEV, params, d_acc, streamMain, zeroWaterNbBuffers,
                                 lutPtr, polyPtr, shdLutF2, shdC64);
#else
            (void)zeroWaterNbBuffers;
#endif
        }
#ifdef GMX5X_AA_LEGACY_M5_MODES
        else if (cfg.waterMode == WaterNbMode::Cluster4x8)
        {
            launchWaterCluster4x8HalfNb(W, d_box, clusterWs, calcEV, params, d_acc, streamMain, zeroWaterNbBuffers,
                                        (cfg.ewaldMode != EwaldForceMode::Direct) ? d_ewaldG : nullptr);
        }
        else if (cfg.waterMode == WaterNbMode::Quad4x8)
        {
            launchWaterQuad4x8HalfNb(W, d_box, quadWs, calcEV, params, d_acc, streamMain, zeroWaterNbBuffers,
                                     lutPtr, polyPtr, lutF2Ptr, c64Ptr);
        }
        else if (cfg.waterMode == WaterNbMode::Tile16)
        {
            // Tile16 supports Poly13 (default), LUT1536, and Direct (falls back to Poly13 if cubic64/lut1536f2 requested)
            const AaEwaldPoly13* tPoly = (cfg.ewaldMode == EwaldForceMode::Direct || cfg.ewaldMode == EwaldForceMode::Lut1536)
                                             ? nullptr : &ewaldPoly;
            const float* tLut = (cfg.ewaldMode == EwaldForceMode::Lut1536) ? d_ewaldG : nullptr;
            launchWaterTile16HalfNb(W, d_box, tile16Ws, calcEV, params, d_acc, streamMain, zeroWaterNbBuffers, tLut, tPoly);
        }
        else if (cfg.waterMode == WaterNbMode::CellSlot)
        {
            const float*         csLut  = (cfg.ewaldMode == EwaldForceMode::Lut1536 || cfg.ewaldMode == EwaldForceMode::Lut1536F2) ? d_ewaldG : nullptr;
            const AaEwaldPoly13* csPoly = (cfg.ewaldMode == EwaldForceMode::Poly13)  ? &ewaldPoly : nullptr;
            const float4*        csC64  = (cfg.ewaldMode == EwaldForceMode::Cubic64) ? d_ewaldC64 : nullptr;
            launchWaterCellSlotHalfNb(W, d_box, cellSlotWs, calcEV, params, d_acc, streamMain, csLut, csPoly, csC64);
        }
        else
        {
            if (cfg.waterMode == WaterNbMode::Half && zeroWaterNbBuffers && W.nWaters > 0)
            {
                const size_t wBytes = size_t(W.nWaters) * sizeof(float4);
                cudaMemsetAsync(W.fNbO,  0, wBytes, streamMain);
                cudaMemsetAsync(W.fNbH1, 0, wBytes, streamMain);
                cudaMemsetAsync(W.fNbH2, 0, wBytes, streamMain);
            }
            if (cfg.waterMode == WaterNbMode::Full && cfg.use3Zone)
            {
                const float* csLut = (cfg.ewaldMode == EwaldForceMode::Lut1536 || cfg.ewaldMode == EwaldForceMode::Lut1536F2) ? d_ewaldG : nullptr;
                launchWaterWater3ZoneFullNb(
                    W, d_box, listWs.d_innerWW, listWs.d_coreCountWW, listWs.d_midCountWW, listWs.d_innerCountWW, cfg.listCfg.maxInnerWW,
                    calcEV, params, d_acc, streamMain, csLut, polyPtr, c64Ptr);
            }
            else if (cfg.waterMode == WaterNbMode::Full && cfg.useCoreShell)
            {
                const float* csLut = (cfg.ewaldMode == EwaldForceMode::Lut1536 || cfg.ewaldMode == EwaldForceMode::Lut1536F2) ? d_ewaldG : nullptr;
                launchWaterWaterCoreShellFullNb(
                    W, d_box, listWs.d_innerWW, listWs.d_coreCountWW, listWs.d_innerCountWW, cfg.listCfg.maxInnerWW,
                    calcEV, params, d_acc, streamMain, csLut, polyPtr, c64Ptr);
            }
            else
            {
                const int* coreCntPtr = (cfg.waterMode == WaterNbMode::Full && cfg.useTwoZone) ? listWs.d_coreCountWW : nullptr;
                launchWaterWaterNb(
                    W, d_box, listWs.d_innerWW, listWs.d_innerCountWW, cfg.listCfg.maxInnerWW,
                    (cfg.waterMode == WaterNbMode::Half), calcEV, params, d_acc, streamMain, lutPtr, polyPtr, lutF2Ptr, c64Ptr, coreCntPtr);
            }
        }
#else
        else
        {
            const int* coreCntPtr = (cfg.waterMode == WaterNbMode::Full && cfg.useTwoZone) ? listWs.d_coreCountWW : nullptr;
            launchWaterWaterNb(
                W, d_box, listWs.d_innerWW, listWs.d_innerCountWW, cfg.listCfg.maxInnerWW,
                /*useHalfList=*/false, calcEV, params, d_acc, streamMain, lutPtr, polyPtr, lutF2Ptr, c64Ptr, coreCntPtr);
        }
#endif

#if GMX5X_AA_HAS_PME_GENERAL
        if (together)
        {
            launchSoluteAndSpread(solBlocks, doPme, pmeGen, S, W, B, excl, listWs.d_nbrSW, listWs.d_countSW,
                                  cfg.listCfg.maxSolWater, d_box, params, d_acc, streamMain);
            if (doPme)
            {
                launchPmeSolveGeneral(pmeGen, d_box, false, params, d_acc, streamMain);
                if (gatherPme)
                {
                    launchPmeGatherGeneral(pmeGen, W, S, d_box, params, streamMain);
                }
            }
        }
#endif
        if (S.nSolute > 0 && !together)
        {
            cudaStream_t solStream = solOnPme ? streamPme : streamMain;
            if (cfg.useFastSolute)
            {
                // AA-V2: Multi-block L1 LUT1536 K2_SW_fast_only (7.76 us) + multi-block K2_SS + multi-block K4 (2.96 us)
                // (Retires m5v 1-block fused K2_SS+K4 which stalled at 23.09 us!)
                launchSoluteNbFast(
                    S, W, excl, d_box, listWs.d_nbrSW, listWs.d_countSW, cfg.listCfg.maxSolWater,
                    calcEV, params, d_acc, solStream, solOnPme, d_ewaldG, /*skipSoluteSolute=*/false);
                launchBonded(S, B, d_box, calcEV, d_acc, solStream);
            }
            else
            {
                launchSoluteNb(
                    S, W, excl, d_box, listWs.d_nbrSW, listWs.d_countSW, cfg.listCfg.maxSolWater,
                    calcEV, params, d_acc, solStream, solOnPme);
                launchBonded(S, B, d_box, calcEV, d_acc, solStream);
            }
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
