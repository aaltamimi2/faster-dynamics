# L2 (Device Coupling) & L8 (Async Output) Integration Contract (`[NEON]`)

**Date:** 2026-12-17  
**Owner:** NEON (`gmx5x-triad:0.0`) · **Target fork:** `origin/main` (`05a553da8ab70cec2657bb669adbc3927ba42d64`)  
**Files:** `src/neon_coupling_kernels.cuh`, `src/neon_epoch_scheduler.hpp`, `src/neon_test_coupling.cpp`  
**Compatible with:** Opus Layout ABI v0 (`inbox/astra/20261217_1156_from_opus_layout_spec_and_answers.md`).

---

## 1. Particle-Layout & Tensor Conventions

- **Sorted-slot arrays** (owned by L3/L5, refreshed at `bNS` = `step % nstlist == 0`):
  - `xSlot[slot]`: `float4(x, y, z, __int_as_float(ljType))`
  - `vSlot[slot]`: `float4(vx, vy, vz, invMass)` (`invMass == 0.0f` for virtual sites and any padding slots)
  - `origOfSlot[slot]`, `slotOfOrig[orig]`
  - Optional `tcGroupSlot[slot]` (refreshed at `bNS`); if `nullptr`, kernels read `tcGroupOrig[origOfSlot[slot]]`.
  - Optional `massOrig[orig]`; if `nullptr`, kernels compute `1.0 / double(vSlot.w)`.
  - All `float4` coupling kernels preserve `.w` (`ljType` in `xSlot`, `invMass` in `vSlot`).
- **Box (orthorhombic only):** `state->box[3]` in FP64 (`nm`), living in device memory. Assert `rlist_outer < 0.5 * min(box) - margin` at NS boundary.
- **Virial (FP64, 6-element symmetric):** `(xx, yy, zz, xy, xz, yz)` in `kJ/mol`, GROMACS convention `vir = -0.5 * Σ r_ij ⊗ f_ij`.
  - `d_forceVir6`: accumulated by NB + bonded + vsite-spread kernels on `bCalcVir` steps (zeroed before force).
  - `d_shakeVir6`: accumulated by LINCS on `bCalcVir` steps (zeroed before LINCS).
- **Potential energies (FP64, 6 elements):** `d_potTerms6 = { LJ_SR, Coul_SR (=0 when q==0), Bond, Angle, ProperDih, ImproperDih }` in `kJ/mol`, zeroed before force on `bCalcEner` steps.

---

## 2. Exact Per-Step Kernel Ordering (Matches `md.cpp` `05a553da8a`)

For step `s` (stored in `state->currentStep` for parameter-free CUDA-graph replay):
Let `nstglobalcomm = gcd(nstcalcenergy, nsttcouple, nstpcouple)` (`10` for Sys A, `5` for Sys B).

1. **`bNS` (`s % nstlist == 0`):** L3 GPU cell sort / Morton key / permute `xSlot, vSlot` (plus `tcGroupSlot` if used) / build outer CSR pairlist (`rlist_outer`) / prune inner CSR pairlist (`rlist_inner`). Check device overflow flag on host only at the NS epoch boundary (outside the graph).
2. **`doPrune` (`!bNS && s % nstlistPrune == 0`):** L3 GPU inner-list prune from outer list into inner list (using device `state->box`).
3. **`doXtc` (`s % nstxout_compressed == 0`):** **BEFORE update** (matches `md.cpp:1367`!), run `unpermuteCoordsForXtcKernel` on `computeStream` into double-buffered device staging slot `buf = xtcCount & 1`, record CUDA event `xtcReady[buf]`, and enqueue async D2H to pinned host buffer on `ioStream` (all `5,259` atoms for Sys A; contiguous `NONWATER` `0..2386` for Sys B). Note: because `nstxout_compressed` (`25,000` / `10,000`) is a multiple of `nstlist` (`25` / `50`), `doXtc` **always** lands on `offset == 0` of an epoch — i.e., **outside** or at the start of the captured graph!
4. **Forces (L5/L6/L1):**
   - If `s > 0` and vsites exist (Sys A): `VS3OUT` construct (already done after previous step's LINCS/C-rescale, or before force on step 0).
   - Zero `fSlot` (plus `d_forceVir6` if `bCalcVir`, `d_potTerms6` if `bCalcEner`).
   - Run NB (LJ-only when all `q == 0`, template flags `<CalcEner, CalcVir>`) and bonded (bonds, angles, impropers; concurrent stream if split).
   - If vsites exist: `VS3OUT` force spread onto `(C1, R2, R1)` (note: include vsite spread virial if needed).
5. **Pre-update `V-rescale` (`doTC` = `(s + nsttcouple - 1) % nsttcouple == 0`, i.e., `s ≡ 1 mod 10`):**
   - `updateVRescaleFromStateKernel<<<1,1>>>(d_params, d_state)` (reads `ekinh` from `s-1`, uses exact `ThreeFry2x64<64>(ldSeed, kDomainThermostat)` restarted at `(s, 0)`, writes `state->lambda[g]`, updates `thermIntegral[g]`).
   - Non-`doTC` steps use leapfrog with `lambda = 1` (template `ApplyLambda = false`).
6. **Leap-Frog + LINCS (L6/L1):**
   - `v = (ApplyLambda ? lambda[g] : 1) * v + f * (dt * invMass)`
   - `x = x + v * dt`
   - If constraints exist (Sys A): GPU triangle LINCS (`order=8, iter=2`, writing `d_shakeVir6` if `bCalcVir` and `d_constrRmsd[0]` if `bCalcEner`).
7. **Post-update `E_kin` / `Stop-CM` (`needKE` = `bGStat || needHalfStepKE`, where `bGStat` = `bCalcVir || bCalcEner || bStopCM || (s % nstglobalcomm == 0)` and `needHalfStepKE` = `((s + 1) % nstglobalcomm == 0)`):**
   - `zeroEkinVcmAccumKernel<<<1, 64>>>(d_state, ngtc)`
   - `reduceEkinVcmFloat4Kernel<MaxTcGroups, ComputeVcm>(...)` (`<2, bStopCM>` Sys A, `<1, bStopCM>` Sys B)
   - `finalizeVcmAndCommitEkinKernel<<<1, 1>>>(d_state, ngtc, bStopCM)` (rolls `ekinhOld = ekinh; ekinh = ekinAccum;`; on very first call `s == 0`, initializes `ekinhOld = ekinh` — matches `md_support.cpp:570`!)
   - If `bStopCM` (`s % nstcomm == 0`): `stopCmLinearFloat4Kernel` (subtracts `vcm` from all `vSlot`).
8. **Pressure & `C-rescale` (`doPC` = `s % nstpcouple == 0`, or `bGStat` needing `pres`/`T`):**
   - `updatePcoupleCRescaleFromStateKernel<<<1, 1>>>(d_params, d_state, d_forceVir6, d_shakeVir6, /*doPressure=*/bGStat)` (saves `lastBox = box`, computes `ekinf/T/pres`, and if `doPC` computes `mu`/`invMu` via `ThreeFry2x64<64>(ldSeed, kDomainBarostat)` at `(s, 0)`, updates `box *= mu` & `barosIntegral`).
   - If `doPC`: `scaleCoordsVelsCRescaleFloat4Kernel` (`x.xyz *= mu`, `v.xyz *= invMu`, preserving `.w`).
9. **Post-step `VS3OUT` construct (Sys A):** Reconstruct 480 `VS3OUT` positions from updated `(C1, R2, R1)` (ready for next step's `doXtc` and force!).
10. **Energy sample (`bCalcEner` = `s % nstcalcenergy == 0`):**
    - `recordRawEnergySampleFromStateKernel<<<1, 1>>>(d_params, d_state, d_potTerms6, d_forceVir6, d_shakeVir6, d_constrRmsd, d_rawRing, d_rawRingCount, rawRingCap)` — appends one **`RawEnergySample`** (`1,072 B`) to the device ring buffer. **Zero host sync!**
11. **Advance step:** `advanceStepKernel<<<1, 1>>>(d_state)` (`currentStep += 1`).

*(Note: verify `s == 0` initial `ekinhOld`: run step 0 pre-loop KE reduction or let `haveEkinhOld == 0` duplicate `ekinh` into `ekinhOld`, matching stock `md.cpp` `compute_globals` pre-step when `continuation = yes`.)*

---

## 3. Whole-NS-Period CUDA Graph Cache (Zero Host Sync per Epoch!)

Because all varying quantities (`box`, `lambda`, `mu`, `currentStep`, `CgPairList`, `rawRingCount`) live in **device memory**, an entire `nstlist`-step NS epoch is captured once and replayed with a single `cudaGraphLaunch`:

- **System A (`nstlist=25, nsttcouple=10, nstpcouple=10, nstcomm=100, nstcalcenergy=100`):**
  - `lcm(25, 10) = 50` → **2 coupling phases** (`epoch % 2`):
    - Phase 0 (`s0 % 50 == 0`): `s%10==0` at offsets `{0, 10, 20}`, `(s+1)%10==0` at `{9, 19}`, `TC` at `{1, 11, 21}`.
    - Phase 1 (`s0 % 50 == 25`): `s%10==0` at offsets `{5, 15}`, `(s+1)%10==0` at `{4, 14, 24}`, `TC` at `{6, 16}`.
  - `bStopCM` & `bCalcEner` both fire only when `s0 % 100 == 0` (offset `0` of every 4th epoch).
  - **Total cached graphs for all 25M steps:** **3** `(phase=0, plain)`, `(phase=1, plain)`, `(phase=0, stopCM+calcE)`!
- **System B (`nstlist=50, nsttcouple=10, nstpcouple=5, nstcomm=100, nstcalcenergy=1000`):**
  - `lcm(50, 10) = 50` → **1 coupling phase**!
  - `bStopCM` fires on `s0 % 100 == 0` (offset `0`); `bCalcEner` fires on `s0 % 1000 == 0` (offset `0`).
  - **Total cached graphs for all 2.5M steps:** **3** `(plain)`, `(stopCM)`, `(stopCM+calcE)`!
- `src/neon_epoch_scheduler.hpp` computes the exact `StepFlags` array and deterministic `uint64_t graphKey` for any arbitrary `(nstlist, nsttcouple, nstpcouple, nstcomm, nstcalcenergy, nstlistPrune, epochStartStep)` — verified step-by-step against `md.cpp` over `50,000` steps.

*(Important: because `doTC` is `s ≡ 1 mod 10`, on System A Phase 1 offset `24` is `s ≡ 9 mod 10` → sets `ekinhOld`, and next epoch Phase 0 offset `0` is `s ≡ 0 mod 10` → sets `ekinh` and runs `PC`, offset `1` is `s ≡ 1 mod 10` → runs `TC`. State carries seamlessly across graph boundaries because `ekinhOld`/`ekinh`/`currentStep` stay on device!)*

---

## 4. L8 Async Host Drain (100% Native GROMACS `.edr` / `.xtc` / `.log` / `.cpt`)

- **Do NOT write a custom `.edr` XDR writer.** Instead, store every `nstcalcenergy` `RawEnergySample` (`1,072 B`) in a GPU ring buffer (`cap = 512` → `549 KB`):
  - Sys A: 50 samples per `.edr` frame (`nstenergy=5000`), 250 samples per `.xtc` frame (`25,000` steps = `268 KB`).
  - Sys B: 10 samples per `.xtc` frame (`10,000` steps = `10.7 KB`), 25 samples per `.edr` frame (`25,000` steps = `26.8 KB`).
- Flush on `ioStream` every `min(nstxout_compressed, nstenergy)` (or every `nstxout_compressed` if buffering multiple `.edr` frames — `25,000` steps A / `10,000` steps B) **and** at the final step / checkpoint step:
  1. Async D2H `d_rawRing[0..count-1]` → pinned `h_rawRing`, reset `d_rawRingCount = 0` on `computeStream` (double-buffered so `computeStream` immediately launches the next 25–50-step epoch graph!).
  2. Once `ioStream` event finishes, host replays each `RawEnergySample` (plus `nstcalcenergy - 1` calls to `energyOutput.recordNonEnergyStep()` between samples) into GROMACS's own:
     - `enerd_->term[InteractionFunction::{LJSR, CoulSR, Bond, Angle, ProperDihedrals, ImproperDihedrals, PotentialEnergy, KineticEnergy, TotalEnergy, ConservedEnergy, Temperature}]`
     - `ekind_->tcstat[g].{ekinh, ekinh_old, ekinf, T, Th}` and `ekind_->ekin`
     - `state_->therm_integral[g]`, `state_->baros_integral`, `lastbox`, `total_vir`, `pres`
     - `energyOutput.addDataAtEnergyStep(..., bSum=true, ...)`
     - If `step % nstenergy == 0 || step % nstlog == 0`: `energyOutput.printStepToEnergyFile(...)`.
  3. On `doXtc` epochs, write pinned `h_xtcBuf[buf]` directly via `do_md_trajectory_writing` (or `mdoutf_write_to_trajectory_files` with `MDOF_XTC`), passing `state_->box = sample_box_at_step`.
  4. On final step / checkpoint step: run `unpermuteStateForCptKernel` → copy `x, v` back to `state_`, sync `ekind_`/`enerd_`/`box`/`therm_integral`/`baros_integral`, and call standard `do_md_trajectory_writing(..., isCheckpointingStep=true, bLastStep=true)`.
- **Constraint RMSD (`Constr. rmsd`):** `energyoutput.cpp:868` calls `constr->rmsd()`. Pass a tiny setter callback `setConstrRmsd` to `replayRawEnergySamples(...)` so replay injects `sample.constrRmsd` before `addDataAtEnergyStep`.

---

## 5. Ultra-Low-Latency Fused Single-Kernel L2 Path (Recommended for Phase 3 Graphs!)

Per Opus's `nsys` breakdown (§10), each CUDA graph node adds `~1–2 µs` of launch/barrier gap on Ada. Instead of launching 6 separate nodes on coupling steps + 1 `advanceStepKernel` on every plain step, use the **fused path** in `src/neon_coupling_kernels.cuh`:
- **Plain step:** **0** L2/step-counter nodes! Use `state->epochStartStep + offsetInEpoch` and call `advanceEpochKernel<<<1, 1>>>(d_state, ep.length)` **once per NS epoch** (`~0.04 µs/step`).
- **Half-step-KE / coupling step (`f.needKE`):** **1** `fusedReduceAndCoupleFloat4Kernel<MaxTcGroups, ComputeVcm, DoPressure, DoCRescale, PrecomputeNextVRescale, RecordRawEnergy>` launch (1D grid `gridDim.y == gridDim.z == 1`, last-block atomic retirement with `__threadfence()` + `__ldcg` L2-coherent loads, self-zeroing `ekinAccum`/`vcmAccum`/`retireCount`). Setting `PrecomputeNextVRescale = f.precomputeNextTC` (`s % nsttcouple == 0`) precomputes `state->lambda[]` for step `s + 1` inside step `s`'s epilogue, removing the `updateVRescale` node on step `s + 1` completely! *(Verified against `main` `md.cpp:1471, 1836–1875, 1903`: `C-rescale` does not modify `ekind->tcstat[g].ekinh`, and `RecordRawEnergy` runs **before** `PrecomputeNextVRescale` so `Conserved-En.` captures `thermIntegral` for `step`, not `step + 1`! Before saving a `.cpt` after `lastCompletedStep`, call `syncCommittedThermIntegral(cs, lastCompletedStep, state)` in `neon_energy_replay.hpp` to emit `prevThermIntegral` whenever `precomputedTcForStep == lastCompletedStep + 1`.)*
- **Post-couple `Stop-CM` + `C-rescale` (`f.bStopCM || f.doPC`):** **1** `postCoupleScaleAndStopCmFloat4Kernel<f.bStopCM, f.doPC>` single-pass kernel (`v -= vcm` then `x *= mu; v *= invMu`, preserving `.w`). *(**System A `VS3OUT` requirement, per Opus:** because `VS3OUT` cross products scale as `μ²`, reconstruct `VS3OUT` positions on GPU right after `postCoupleScaleAndStopCmFloat4Kernel` on every `f.doPC` step!)*
- **Pre-epoch-0 init & exact first/last step boundaries (updated for Astra's `md.cpp` integration):**
  - Enter the fast path immediately **after** `md.cpp:620–665`'s pre-step `compute_globals(..., startStep - 1)` loop, and call `importInitialCouplingState(ir, state, ekind, startStep, params, couplingState)` in `src/neon_energy_replay.hpp`. This copies the exact pre-step `ekind->tcstat[g].ekinh` (`KE(v(startStep - dt/2))`, already post-initial-`Stop-CM` or `.cpt`-loaded) with `haveEkinhOld = 1`, `therm_integral`, `baros_integral`, `box`, and `CouplingParams`. Zero `fSlot`, `forceVir6`, `potTerms6` once before `startStep`, and set `lastReplayedStep = ir->init_step - 1`.
  - GROMACS `mdrun -nsteps N` runs `step_rel = 0, 1, ..., N` (**`N + 1` iterations inclusive**). `buildEpochPlan(cfg, startStep, maxLen, isFirstEpoch)` in `src/neon_epoch_scheduler.hpp` computes `stepRel = s - cfg.initStep`, aligns unaligned continuations to the next `nstlist` boundary, and clamps inclusively to `cfg.initStep + cfg.nsteps`.
  - Use `ep.canGraphWholeEpoch` (`!hasFirstStep && !hasLastStep && !hasMidEpochOutput`) to decide whether to capture/replay a whole-epoch steady-state graph (**3** cached `graphKey`s each for A & B; boundary/shortened epochs run ungraphed or split before `doPreUpdateOutput`).
  - On `f.isLastStep` (and `f.doXtc`), `md.cpp:1369` calls `do_md_trajectory_writing` **after** force evaluation and **before** update (calling `syncCommittedThermIntegral(cs, step - 1, state)` beforehand), then updates, runs `compute_globals`, and replays post-update energy/log (`f.bCalcEner = true`, `f.bCalcEnerStep = (step % nstcalcenergy == 0)` — `false` on unscheduled final steps so `ebin` running-average counts stay exact, `f.isUnscheduledLastOutput = isLastStep && (step % nstenergy != 0)`, `f.precomputeNextTC = false`). On `step_rel == nsteps - 1`, `f.needHalfStepKE = f.needKE = true` (`md.cpp:1133`).
  - Real `v2026.4` `md.log` dual-list rolling inner stride is `4` for both A and B (now the default in `makeSystemASchedule` and `makeSystemBSchedule`).
- **Ultra-fused System B (unconstrained, `0` LINCS/`0` vsites):** `fusedLeapFrogZeroFAndCoupleFloat4Kernel<MaxTcGroups, ApplyLambda, ZeroForce, ReduceEkin, ComputeVcm, DoPressure, DoCRescale, PrecomputeNextVRescale, RecordRawEnergy>` merges leap-frog update + `fSlot = 0` + FP64 Ekin/VCM reduction + last-block coupling epilogue + self-zeroing of `forceVir6`/`potTerms6` into **1 kernel**! On System B, plain and `r4` steps become **2 serial kernels** (`NB || bonded` → `fusedLeapFrogZeroFAndCouple`), and `r0` adds only `postCoupleScaleAndStopCmFloat4Kernel` (~2.5 graph nodes/step avg across a 50-step epoch!). *(Compatible with `src/astra_pairlist.cuh` `CgSlots` — `float4 x, v, f`, no padding slots, `numAtoms == nAtoms`.)*
- **`DeviceList` (`src/astra_device_list.cuh`) compatibility:** Pass `&d_state->box[0]` directly as `const double* box` to `rebuild`/`prune`. On System B, `ZeroForce = true` guarantees `fSlot` is already zeroed before each epoch's `rebuild`. On System A (`MaxTcGroups = 2`), because `rebuild` re-sorts `x, v, origOfSlot, slotOfOrig`, pass `tcGroupSlot = nullptr, tcGroupOrig = d_tcGroupOrig` to `fusedReduceAndCoupleFloat4Kernel` so TC-group lookup stays valid without re-sorting `tcGroupSlot`.
- **Host replay:** `#include "neon_energy_replay.hpp"` and call `replayRawEnergySamples(...)` + `flushTrailingNonEnergySteps(...)` directly against `origin/main` `05a553da8a`'s `EnergyOutput` & `NPT_energy`.

---

## 6. L2 v2 Leaf-Kernel Optimizations (100% Backward-Compatible, `2026-12-17 13:52 CST`)

Both `fusedReduceAndCoupleFloat4Kernel` (Sys A) and `fusedLeapFrogZeroFAndCoupleFloat4Kernel` (Sys B) remain source-compatible with existing call sites and gain two defaulted trailing template parameters:
```cpp
bool           CachedRngOnly = false,
EkinReduceMode Mode          = EkinReduceMode::Full6 // Full6 | Diag3 | Trace1
```
- **Always call `advanceEpochAndPrefetchRngKernel<<<1, 64, 0, stream>>>(params, state, 0)` before epoch 0 and `advanceEpochAndPrefetchRngKernel<<<1, 64, 0, stream>>>(params, state, ep.length)` at every epoch end for BOTH System A (`nstlist=25 ≤ 64`) and System B (`nstlist=50 ≤ 64`).** It now also pre-multiplies `cDrift[3]`, `cRefP[3]`, `cNoise[64][2]`, `vFac[8]`, `vC1[64][8]`, `vC2[64][8]` (`sizeof(CouplingState) = 15,936 B`, all prior field offsets preserved).
- **2-level warp-shuffle + scalar-register reduction:** Replaces shared-memory FP64 `atomicCAS` and dynamic `locEk[base+k]` arrays with `__shared__ double shWarp[kTotSlots][8]` and explicit scalar `float` accumulators for `MaxTcGroups ∈ {1, 2}` (widened to FP64 before warp shuffle; `0 B` stack frame, `0` spills on every kernel).
- **`CachedRngOnly = true`:** Drops `__noinline__` `update{C,V}RescaleSlow` calls (making every kernel a pure leaf) and uses `applyCRescaleCachedFast` (exact `<1-ULP` 6-term Horner `exp` for `|arg| < 0.01`, single `mu` iso / `muXY, muZ` semiiso, reusing `rsqrt(vol)` from pressure) and `applyVRescaleGroupCachedFast` (`0` FP64 `exp`, `0` divides). Any unpopulated epoch increments `state->rngCacheMissCount` (assert `== 0`). Host 500-step parity vs on-the-fly: `maxExpErr = 0.00e+00`, `maxBoxRel = 0.00e+00`, `maxLam = 0.00e+00`, `maxTherm = 0.00e+00`, `maxBaros = 4.37e-11`.
- **`Mode` (`StepFlags::needFullEkinTensor`):**
  - `src/neon_epoch_scheduler.hpp` adds `StepFlags::needFullEkinTensor` (and packs bit 13 into `packGraphStepMask`, increasing steady-state cached `graphKey`s from `3 → 4` on both A & B to distinguish the pre-energy epoch `s=99`/`s=999`).
  - When `f.needFullEkinTensor == true`: pass `EkinReduceMode::Full6` (required on `RecordRawEnergy`, `isFirstStep`, `isLastStep`, and `s - 1` before any energy/XTC/last step).
  - When `f.needFullEkinTensor == false`: pass `EkinReduceMode::Trace1` on System B (`MaxTcGroups == 1`, isotropic — 1 scalar double, 1 `__syncthreads()`, `64 B` smem, `24/51/60` regs; `commitHalfStepEkinL2<Trace1>` sums `ekinh[0][0..2]` so `Full6 → Trace1` transitions are exact) and `EkinReduceMode::Diag3` on System A (`MaxTcGroups == 2`, semiisotropic — 3 diag/group, `54` regs vs `116` in v1!).
- **`massOrig = nullptr`:** `float(1.0f / float(1.0f / m)) == m` is **0-ULP bit-exact** for all 6 System A/B masses (`36, 54, 72, 115.2, 157, 159.8`; System B uses only `{54, 72}`), so passing `massOrig = nullptr` avoids indirect `origOfSlot` + `massOrig` gathers (`__frcp_rn(vi.w)`).
- **Optional async `r4_KE` / `r9_KE` overlap:** `reduceEkinOnlyFloat4Kernel<MaxTcGroups, Mode>` (`16` regs, `64 B` smem for `<1, Trace1>`) reduces `vSlot` + commits `ekinh` + self-zeros `ekinAccum`/`retireCount` on a sibling CUDA stream behind step `s + 1`'s `NB+bonded` (since `NB+bonded` never touch `vSlot`). Wait on the sibling event before step `s + 1`'s coupling epilogue or pre-update `snapshot`.
- **Vsites:** `postCoupleScaleAndStopCmFloat4Kernel` applies `v -= vcm`, `x *= mu`, `v *= invMu` to all `slot < numSlots` (including `invMass == 0` vsites, preserving `.w`), while all reductions skip `invM <= 0.0f` — matching `main`.


