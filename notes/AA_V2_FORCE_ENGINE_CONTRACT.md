# `AA-V2` Master Force-Engine Integration & 6-Arch Container Contract (v1.0)

- **Owner:** `NOVA` (`:0.5`, `src/aa_force_engine.cuh`, 6-arch CUDA `12.2.2 -Werror` 0-spill gatekeeper, `container/Dockerfile.aa_v2_multiarch`, `container/build_and_publish_aa_v2_sif.sh`)
- **Timestamp:** `2026-12-23 02:05 CST` | **Branch:** `aa-v2` (`/home/aaltamimi2/gmx5x-aa`)
- **Cross-Lane Alignment:** `NEON-SHD (:0.10)` / `ATLAS (:0.9)` / `ORION (:0.11)` ([AA_V2_SHD_INTERFACE_CONTRACT.md](AA_V2_SHD_INTERFACE_CONTRACT.md)), `SOLIS (:0.8)`, `KIRA (:0.7)`, `ASTRA (:0.1)`, `LYRA (:0.4)`, `VERA (:0.3)`

---

## 1. Baseline 6-Arch CUDA `12.2.2` Audit on `9411601` (`src/aa_md_cli.cu`)

Compiled offline (`nvidia/cuda:12.2.2-devel-ubuntu22.04`, `-std=c++17 -O3 -lineinfo -Xcompiler=-Wall,-Wextra -Xptxas -v`, zero `-use_fast_math`):
- **Warnings:** **`0` warnings** across ALL 6 architectures (`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90`) -> `-Werror all-warnings` is green from Day 1.
- **Spills (`206` baseline kernels — ALL 7 spills are in retired/legacy M5 kernels!):**
  - `sm_70`: `2` spills — `aaPmeGatherWaterFused2Kernel<1,0>` (`44B/44B`), `aaWaterTile16HalfKernel<0,2,16>` (`4B/4B`)
  - `sm_75`: `1` spill — `aaPmeGatherWaterFused2Kernel<1,0>` (`44B/44B`)
  - `sm_80`: `2` spills — `aaPmeGatherWaterFused2Kernel<1,0>` (`44B/44B`), `aaWaterQuad4x8HalfKernel<0,4,64,16>` (`8B/20B`)
  - `sm_86`: **`0` spills** | `sm_89`: **`0` spills**
  - `sm_90`: `2` spills — `aaWaterWaterNbHalfKernel<0,2,8>` (`4B/4B`), `aaWaterWater3ZoneFullNbKernel<0,2,0,0,0,0>` (`4B/4B`)
- **Action:** Every active M4+V2 baseline kernel (`Full` K2_WW, `FastK1`, `K3a_spread_fused6`, `6.3 us` gather, `K2_SW_fast_only`, `K2_SS`, `K4`, `K5`, `K6`) is **already `0/0` spills across all 6 arches**. Once retired M5 dead-end water modes (`Cluster4x8`, `Quad4x8`, `Tile16Half`, `CellSlot`, `CoreShell`, `3Zone`, `TwoZone`, legacy `Half`) and `aaPmeGatherWaterFused2Kernel` are gated out under `#ifdef GMX5X_AA_LEGACY_M5_MODES` (default OFF in AA-V2), baseline drops immediately to **`0/0` spills across `sm_70..90`** and cuts compile time ~3×.

---

## 2. `src/aa_force_engine.cuh` V2 Integration Contract (All 4 Lanes)

**Feature-Detection Macros Exported by `src/aa_force_engine.cuh` (for `ASTRA` `aa_md_cli.cu` & cross-lane compilation):**
- `GMX5X_AA_V2_FORCE_ENGINE_API` = `1` (live now: `WaterNbMode::ShdHalf`, `PmeMode::General`, `cfg.npme`, `cfg.overlapExplicit`, `cfg.oneChainAuto`, `aaNeedsOneChain()`, `aaResolveOneChain()`, `eng.checkSkin()`, `eng.skinFlagsPtr()`, `computeForces(..., bool doPme = true)`).
- `GMX5X_AA_HAS_RESPA_HOOK` = `1` (live now: `computeForces(..., bool doPme = true)` + `solOnPme` forced `false` when `cfg.npme > 1 || !doPme`).
- `GMX5X_AA_HAS_SHD_HALF` = `1` automatically via `__has_include("aa_v2_shd_list.cuh") && __has_include("aa_v2_water_half_nb.cuh")` (`0` until `ATLAS` lands both headers; gates `eng.shdWs` and `exportShdWaterPairsHost`).
- `GMX5X_AA_HAS_PME_GENERAL` = `1` automatically via `__has_include("aa_v2_pme_general.cuh")` (`0` until `SOLIS` lands it).

1. **`ATLAS / NEON-SHD / ORION` (SHD Half-List + Adaptive Skin — locked to `AA_V2_SHD_INTERFACE_CONTRACT.md` v1.0.2):**
   - Add `WaterNbMode::ShdHalf = 6` (`GMX5X_AA_WATER_MODE=shd_half`) and `AaShdListWorkspace shdWs{}` to `AaForceEngine`.
   - `AaForceEngine::init(..., int device = 0, const AaBoxState* box0 = nullptr)` fails closed when `ShdHalf && nWaters > 0 && (!box0 || box0->volume <= 0.0f)`, and forwards `*box0` to `allocateShdListWorkspace(..., *box0, device)`.
   - `rebuildLists(..., int64_t stepIdx = -1, bool conditional = false)` and `pruneLists(..., int64_t stepIdx = -1, bool conditional = false)` forward `conditional` to `launchShdFullRebuild` / `launchShdPrune` for zero-sync graph-safe adaptive skin.
   - `allocateListWorkspace(..., needPerWater = false)` for `ShdHalf` (skips `d_outerWW`/`d_innerWW` while keeping `uint32_t* listWs.d_nbrSW` for `nSolute > 0`).
   - Add `AaForceEngine::checkSkin(W, S, d_box)` forwarding to `launchShdCheckSkin(...)` and `const uint32_t* skinFlagsPtr() const` (`shdWs.d_skinFlags`).
   - Add `aaNeedsOneChain(int device = 0)` (`prop.major >= 8 && (drv / 10) == 1300`) + `cfg.overlapExplicit` so Euler driver `580.159.04` auto-defaults to `cfg.overlap = false` (single-stream graph) unless `GMX5X_AA_OVERLAP=1` is explicitly set.
2. **`SOLIS` (General Smooth-Radix `cuFFT` PME + Mode 2 `r-RESPA`):**
   - Wire `src/aa_v2_pme_general.cuh` (`PmeMode::General`, smooth radix-2/3/5 grids `48³..256³`, `K3a_spread_fused6` `<=64–80` regs + fast `6.3 us` gather; **retire `aaPmeGatherWaterFused2Kernel`**!). Keep `PmeMode::Fft52` optional only when `52³`.
   - Add `int npme = 1;` to `AaForceEngineConfig` and defaulted `bool doPme = true` to `AaForceEngine::computeForces(...)`.
   - **CRITICAL `r-RESPA` INVARIANT:**
     `const bool solOnPme = (S.nSolute > 0) && doOverlap && doPme && (cfg.npme == 1) && cfg.overlapSolute;`
     When `cfg.npme > 1` or `!doPme`, `solOnPme` MUST be `false` so `K2_SW` short-range reaction forces go strictly into `W.fNb*` and `W.fPme*`/`S.fPme` stay **100% pure reciprocal PME forces** (prevents `2×` double-counting short-range solute-water forces on `r-RESPA` PME steps!).
3. **`KIRA` (`32`-bit `K2_SW_fast_only` + Multi-Block `K2_SS`/`K4` + HMR):**
   - `uint32_t* d_nbrSW` in `launchSoluteNb` & `launchSoluteNbFast` + `size_t` solute pair indexing.
   - Retire the slow 1-block fused `launchSoluteSoluteAndBondedFused` (`23.09 us` in `m5v`): when `cfg.useFastSolute == true` (AA-V2 default), call `launchSoluteNbFast(..., /*skipSoluteSolute=*/false)` + multi-block `launchBonded(...)` (`7.76 + 2.96 us`!).
4. **`ASTRA` (`aa_md_cli.cu` & `container/gmx5x_aa_hpc_run.sh`):**
   - `gmx5x_aa_v2` binary is compiled from `src/aa_md_cli.cu` with `-lcufft` and launched by `container/gmx5x_aa_hpc_run.sh` (entrypoint `/opt/gmx5x_aa/bin/gmx5x_aa_hpc_run.sh`).
   - Environment paths inside `.sif`: `GMX5X_AA_ROOT=/opt/gmx5x_aa`, `GMX5X_AA_BIN=/opt/gmx5x_aa/bin/gmx5x_aa_v2`, `LD_LIBRARY_PATH=/opt/gmx5x_aa/cuda_libs`.
   - `aa_hmr_top.py` (when present in `src/`) is auto-bundled into `/opt/gmx5x_aa/bin/aa_hmr_top.py` alongside `python3`.

---

## 3. Container & 6-Arch Gatekeeper Deliverables (Ready Offline)

- **`container/aa_v2_6arch_gate.sh`**: Reusable `--cpus=2` CUDA `12.2.2` gatekeeper (`-Werror all-warnings`, `0`-spill across `sm_70..90`, zero `-use_fast_math`, optional `--strict-32bit`, writes JSON receipt).
- **`container/Dockerfile.aa_v2_multiarch`**: Thin 2-stage CUDA `12.2.2` multi-arch (`sm_70..90` + `compute_90` PTX) container bundling `gmx5x_aa_v2`, `libcudart.so*`, `libcufft.so*`, `gmx5x_aa_hpc_run.sh`, `aa_hmr_top.py`, `cuobjdump` arch manifest, `ldd` check, and `BUILD_MANIFEST.txt`.
- **`container/build_and_publish_aa_v2_sif.sh`**: Runs `aa_v2_6arch_gate.sh`, builds multi-arch Docker image + `.sif`, writes `SHA256SUMS.txt`, prunes dangling images, and atomically publishes & SHA-verifies to `--publish-r` (`/mnt/r/gmx5x-lab/releases/<tag>/`), `--publish-euler` (`euler:~/gmx5x_sif/<tag>/`), and `--publish-expanse` (`expanse:/expanse/lustre/scratch/$USER/temp_project/gmx5x_sif/<tag>/`).
