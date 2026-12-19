# Reaction-Field (RF) Martini 3 GPU Speedup Guide (`V70`)

This standalone guide documents the frozen **`V70` (`native48`)** opt-in GPU-resident GROMACS engine for uncharged Martini 3 coarse-grained (`coulombtype = reaction-field`) MD simulations, including exact verified benchmarks, `.mdp` invariance, physical equivalence receipts, caveats for near-term production adoption, and a clean drop-in patch/build/run recipe.

- **Drop-in patch:** [`patches/gromacs-05a553da8a-gmx5x-v70-rf.patch`](../patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) (`579,348 B`, SHA-256 `5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7`, byte-identical to the frozen `V70` `native48` patch archived off-repo)
- **Upstream GROMACS base:** `origin/main` commit `05a553da8ab70cec2657bb669adbc3927ba42d64` (6 upstream files edited, 28 files added under `src/gromacs/gmx5x/`)
- **Machine-readable verdict (sanitized):** [`results/public_v70/verdict.json`](../results/public_v70/verdict.json)
- **Original closeout & engineering detail:** [`FINAL_REPORT.md`](../FINAL_REPORT.md), [`notes/astra_v70_build.md`](../notes/astra_v70_build.md), [`notes/astra_phase4_results.md`](../notes/astra_phase4_results.md)

> **Operational safety warning (discovered during System C audit, 2026-12-18):** **Always launch `V70` in a fresh, empty directory and never invoke `-cpi` against existing output files.** Frozen `V70` refuses checkpoint restarts inside `do_md`, after GROMACS opens output files; it shares this startup path with frozen `C03`, where a rejected default `-append` probe truncated a disposable `md.edr` (`1,680 → 1,140 B`) and rewrote `md.log` (`24,102 → 26,438 B`, `20,754 B` shared prefix) before exiting (see [`notes/astra_sysC_energy_diagnostics.md`](../notes/astra_sysC_energy_diagnostics.md#operational-checks)). Frozen `V70` also shares the `Lamb-*` EDR reporting defect (stale cached thermostat multiplier written to output on non-coupling frames; `ekinstate_t` does not store V-rescale `λ`, only output-only EDR history sums can carry it; both fixes are deferred post-freeze).
>
> **Post-freeze erratum (2026-12-18) — `subcell(t)` 1-ULP seam bug & `V71.3` successor:** Frozen `V70` (`5fdd67b5…`) also shares a 1-ULP IEEE-RN `subcell(t)` wrapping bug (`[6.2483, 8)`, `[12.4966, 16)`, `[24.9933, 32)` nm boxes under `uniformStrips`, `N >= 32,768`, `cellsPerRlist == 2`, without `-use_fast_math`) and missing `cellDimension` `max(1e-4 nm, L * 2^-19)` margin. Systems A (`findFour`) and B (`[19.788, 20.322] nm`) were unaffected, but other boxes in those bands (e.g. a `32,768`-bead water box at `15.834 nm`) can lose pairs. `V70` remains frozen; for new neutral RF runs use [`patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch`](../patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch) (`bcbe3416bb76…`), which fixes both boundary defects plus any-point `-cpi`/preemption resume and `Lamb-*` reporting ([`notes/astra_v713_seam.md`](../notes/astra_v713_seam.md), [`notes/astra_s2_rfada01.md`](../notes/astra_s2_rfada01.md)). Keep `-use_fast_math` disabled on custom CUDA units.
>
> **2026-12-18 `V72D` progress note:** On an RTX 4080 SUPER + Ryzen 9 5950X, the experimental `V72D` `p9 tri-early` build reached **`11.005×`** median paired speedup (`10.743–11.068×`, `3/3` pairs, `161,055` vs. `14,642 ns/day`, `3.2M` steps, `-resetstep 5000`) on System A vs. tuned stock `v2026.4`, with `0` structure failures and `6/6` checkpoints; dynamic-stock thermo diagnostics failed (`59/72`, retained verbatim), while a single reused supplemental `64 ns` static-pruned (`GMX_DISABLE_DYNAMICPRUNING=1`) stock control passed `71/72` thermal + `30/30` structural checks vs. `V72D` (sole fail: `C3 Box-Z`) vs. `58/72` + `30/30` vs. dynamic stock. See [`results/astra_s2/public/v72d_a_20261218/`](../results/astra_s2/public/v72d_a_20261218/) and [`notes/astra_s3_a_kernels.md`](../notes/astra_s3_a_kernels.md); the unified `V72D` patch is held out of `patches/` (superseded by `V72D-slim` below).
>
> **2026-12-18 `V72D-slim` experimental release:** [`patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch`](../patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch) (`835,632 B`, SHA-256 `5d4edd425261cd37d367f1cec3a80fac3a05b7c36e1a91ebc29da9bfc8da2836`, `9` upstream files edited + `43` files under `src/gromacs/gmx5x/`, independent from `V70`/`V71.3`/`C03`) drops the dead `tri-defer` path, links the frozen `V72B2` coupling header (`7f872102…`), adds [`src/opus_bonded_v72d_slim.cuh`](../src/opus_bonded_v72d_slim.cuh) with a pre-capture bitwise `invDt` check, and keeps `refreshV` load hoisting disabled (`p9 tri-early`). It reached **`10.892×`** median paired speedup (`10.89214603×`, range `10.833–11.015×`, `3/3` pairs `≥ 10×`, `160,677` vs. `14,701 ns/day`, `3.2M` steps, `-resetstep 5000`, min wall `34.096 s`) on System A vs. tuned stock `v2026.4` on the same RTX 4080 SUPER + Ryzen 9 5950X, with `168/168` bitwise parity, `70/70` short gates, `3/3` refusals, `12/12` restarts, `30/30` structure, and `6/6` checkpoints. **Retained failures (no equivalence claim):** separate `64 ns` dynamic-stock thermal diagnostics failed (`54/72`; pair 2 dynamic stock trips five extra energy terms also present vs. the static control), while the single reused `64 ns` static-pruned stock control (correlated errors) passed `69/72` thermal + `30/30` structural vs. `V72D-slim` (failing `C1`/`C2` `Box-Z`, `C3` `APL std`) vs. `55/72` + `30/30` vs. dynamic stock; in addition, the standalone `sm_89` compiler-resource checker returned `rc=1` (`FAIL`, retained) due to an **`8 B` stack frame (`0 B` spill stores, `0 B` spill loads, `128` regs)** on `3/86` entries (virial-only key `010` `slim-F` and both original `V72D` `tri-early` variants). See [`notes/astra_v72d_slim_formal.md`](../notes/astra_v72d_slim_formal.md) and [`results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json`](../results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json); keep using `V71.3` for neutral RF runs today.

---

## 1. Executive Summary & Verified Speedup Table

### Hardware & Software Stack (All Trials)
| Component | Version / Model |
|---|---|
| GPU | 1× unshared NVIDIA GeForce RTX 4070 Ti SUPER (Ada, `sm_89`, `285 W` TDP, automatic boost enabled) |
| CPU | AMD Ryzen 9 5950X (16 cores / 32 threads, AVX2_256; OS container quota disabled GROMACS thread pinning on all arms) |
| OS / Container | Ubuntu 24.04 (`nvidia/cuda:12.8.1-devel-ubuntu24.04`), Linux `6.8.0-155-generic` |
| NVIDIA Driver / CUDA | Driver `595.112.07`, CUDA driver `13.20`, CUDA toolkit / `nvcc` `12.8.93` (runtime `12.80`) |
| Host Compiler / Build | GCC `13.3.0`, Ninja, CMake, FFTW `3.3.10`, thread-MPI (`GMX_MPI=OFF`), mixed precision, shared `libgromacs` |
| Custom CUDA Flags | `-std=c++17 -O3 -arch=sm_89 -lineinfo --expt-relaxed-constexpr` — **no `-use_fast_math`** on `astra_md_gpu.cu` / `astra_device_list.cu` (stock NBNxM keeps upstream `-use_fast_math`) |
| Patched Artifacts | `gmx` (`26f313b6...`), `libgromacs.so.13.0.0` (`c1ca82ba...`, `2028.0-dev-20261201-05a553d-dirty-unknown`) |

### Benchmark Systems (`100%` Unchanged `.mdp` Settings)
- **System A (`sc_membrane_1x1_cg`):** `5,259` CG beads (`96` XCER + `96` CHOL with triangle constraints & 5 `VSITE3OUT` virtual sites + `96` LGA + `2,475` W), all charges `0`, `dt = 0.020 ps`, `coulombtype = reaction-field` (`epsilon-rf = inf`, `epsilon-r = 15`), `rcoulomb = rvdw = 1.1 nm`, `vdw-modifier = Potential-shift`, `nstlist = 25`, `V-rescale` (`303.15 K`, 2 groups `SC_LIPID`/`W`, `nsttcouple = 10`), `C-rescale` semiisotropic (`1 bar`, `tau-p = 8 ps`, `nstpcouple = 10`), `LINCS` `8/2/90°`, `nstcalcenergy = 100`, `nstenergy = 5000`, `nstxout-compressed = 25000`.
- **System B (`sp2_surf1268_rf`, `SP2_SURF1268_v21`):** `67,566` CG beads (`217 × SURF1268` [11 beads] + `65,179 × W`), all charges `0`, `0` constraints, `0` virtual sites, `dt = 0.020 ps`, `coulombtype = reaction-field` (`epsilon-rf = inf`, `epsilon-r = 15`), `rcoulomb = rvdw = 1.1 nm`, `vdw-modifier = Potential-shift`, `nstlist = 50`, `V-rescale` (`300 K`, 1 group `System`, `nsttcouple = 10`), `C-rescale` isotropic (`1 bar`, `tau-p = 4 ps`, `nstpcouple = 5`), `nstcalcenergy = 1000`, `nstenergy = 25000`, `nstxout-compressed = 10000` (`NONWATER`, `2,387` beads).

### Complete Timing Results (`6/6` Interleaved Suites, `36/36` Trials)
Every row is `3 × stock` alternating with `3 × V70` (`S1 < C1 < S2 < C2 < S3 < C3`, zero overlap), identical stock-built `.tpr`, `-resetstep 5000`, `≥ 30 s` measured wall time per trial (shortest measured: `A/v2025.6` `33.863 s`; all `B` `≥ 35.259 s`), and full scheduled `.edr`/`.xtc`/`.log`/`.cpt` output (no `-nstlist`, `-noconfout`, or `/dev/null`).

> **Instant stdlib-only check (no GPU, no private logs):** run `python3 -B -I -S src/astra_public_check.py` to independently recompute all 36 trial wall times and all 6 ratios below, verify patch/MDP/smoke hashes, and confirm both verdicts (`src/astra_report.py --check-public` performs the deeper check against private trial logs, clocks, and UUIDs; see [`notes/astra_release_replay.md`](../notes/astra_release_replay.md)).

| System · Stock Release | Role | Steps / Run | Stock Median (`ns/day`) | Stock (`µs/step`) | `V70` Median (`ns/day`) | `V70` (`µs/step`) | Paired | vs. Locked Best | Full Process | Worst Cross |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A · `v2026.4`** | **Primary** | 2,000,000 | 16,563.842 | 104.324 | **101,329.729** | **17.053** | **6.118×** | **6.044×** | 6.061× | 6.058× |
| A · `main` | Secondary | 2,000,000 | 16,123.714 | 107.171 | 101,552.374 | 17.016 | 6.298× | 6.057× | 6.241× | 6.269× |
| A · `v2025.6` | Secondary | 2,000,000 | 16,105.366 | 107.294 | 101,381.346 | 17.045 | 6.295× | 6.047× | 6.237× | 6.258× |
| **B · `main`** | **Primary** | 2,000,000 | 11,006.774 | 156.994 | **57,902.715** | **29.843** | **5.261×** | **5.117×** | 5.233× | 5.215× |
| B · `v2026.4` | Secondary | 1,200,000 | 11,098.306 | 155.699 | 58,190.728 | 29.695 | 5.243× | 5.143× | 5.199× | 5.206× |
| B · `v2025.6` | Secondary | 1,200,000 | 10,878.571 | 158.844 | 58,186.555 | 29.698 | 5.349× | 5.143× | 5.302× | 5.302× |

- **Earlier locked best baselines:** `16,765.401 ns/day` (A, `v2026.4` tuned) and `11,314.791 ns/day` (B, `main` tuned).
- **Default-offload `v2026.4` (informational only):** `13,466.630 ns/day` (A → `7.525×`), `9,057.875 ns/day` (B → `6.393×`).
- **Clocks & power:** A: `V70` `2835 MHz / 130 W / 100%` vs. stock `2640 MHz / 56 W / 32%` host-bound (`5.697×` even under conservative linear clock scaling); B: `V70` TDP-limited `2700–2715 MHz / 284 W / 100%` vs. stock `2820 MHz / 133 W / 64%`. Energy efficiency (`ns/day/W`): **`2.64×` (A)**, **`2.46×` (B)**.
- **Untimed `p = 4` footnote (A only, not a timing claim):** `97,075–97,189 ns/day` across 3 `50 ns` sensitivity runs.

### Why It Is Fast (2,000-Step `nsys` Kernel Breakdown, `µs/step`)
From [`results/public_v70/profile_kernels.tsv`](../results/public_v70/profile_kernels.tsv) (note GPU kernel sum vs. wall time reflects stock's massive CPU/host synchronization & D2H coupling latency, eliminated by whole-NS-period CUDA graphs with `gpu_loop.graphs = 4`):

| Stage | A Stock (`v2026.4`, wall `104.3 µs`) | A `V70` (wall `17.1 µs`) | B Stock (`main`, wall `157.0 µs`) | B `V70` (wall `29.8 µs`) |
|---|---:|---:|---:|---:|
| Short-range nonbonded | `11.58` (`ElecRF_VdwLJ`) | `5.47` (`lj`) | `38.89` (`ElecRF_VdwLJ`) | `16.80` (`ljI16Kernel`) |
| Prune / pairlist / sort | `2.00` | `3.85` (`findFour`+`splitInner`+sort) | `7.33` | `8.88` (`shortPrune`+`uniformStrips`+`findFour`+sort) |
| Bonded (overlapped in `V70`) | `4.96` | `3.50` | `6.69` | `4.05` |
| Update / constraints / vsites / coupling | `2.32` GPU *(+CPU update/sync)* | `6.77` GPU-resident | `10.83` GPU *(+D2H sync `nstpcouple=5`)* | `5.15` GPU-resident |
| **Host/launch/sync overhead (wall − crit. GPU)** | **`~83 µs/step` (80%!)** | **eliminated (4 CUDA graphs)** | **`~93 µs/step` (59%!)** | **eliminated (4 CUDA graphs)** |

### Negative Standalone Ablation: `ElecRF → ElecNone` Alone
Unmodified GROMACS dispatches `ElecRF_VdwLJ` even when every atomic charge is `0` (`ElecNone` is gated behind `GMX_USE_EXT_FMM`). We tested the minimal 182-line dispatcher-only patch [`patches/ablation-neutral-rf-elecnon-only.patch`](../patches/ablation-neutral-rf-elecnon-only.patch) (`GMX5X_NEUTRAL_RF=1`, verified `q2sum[0] == 0 && q2sum[1] == 0` with FEP off):
- System A median NB kernel: `11.520 → 12.096 µs` (**slower**).
- System B median NB kernel: `36.673 → 41.073 µs` (**slower**).
- **Conclusion:** Do **not** deploy `ElecNone` alone expecting a speedup; use the full `V70` GPU-resident engine (where `ljI16Kernel` drops B nonbonded from `38.89 → 16.80 µs` and CUDA graphs + GPU coupling remove the `~93 µs/step` host sync tax).

---

## 2. How `V70` Works (Opt-In, Zero `.mdp` Changes)

1. **Whole-NS-period GPU-resident loop & CUDA graphs:** Runs entire neighbor-search epochs (`25` steps A, `50` steps B) inside captured CUDA graphs (`gpu_loop.graphs = 4`), removing host launch/sync latency every step and on `nstpcouple`/`nsttcouple` steps.
2. **Runtime-verified zero-charge RF omission:** Checks both topology charge states (`A` and `B`) of every particle; rejects any charged topology and skips zero-valued RF arithmetic in the custom LJ-only kernels.
3. **CG-tuned dual-radius Verlet lists:** Outer + synchronous inner pairlists (`A`: `1.411 / 1.224 nm`, `25 / 8` steps; `B`: `1.843 / 1.257 nm`, `50 / 10` steps) sized via GROMACS's own `calcVerletBufferSize()` and `verletBufferPressureError()` at the unchanged `verlet-buffer-tolerance = 0.005` and `verlet-buffer-pressure-tolerance = 0.5 bar`.
4. **Anton-style `I16-U32` nonbonded (System B / `N ≥ 32,768`):** Stores wrapped 32-bit fractional coordinates (`uint32`, `~4.7e-9 nm` LSB, invariant under isotropic `C-rescale` scaling) with ghost-padded signed 16-bit circular neighbor offsets (`neon_i16_nb.cuh`) and `opus_short_prune.cuh` v3 (`2.3×` faster than stock 8×8 `ElecRF_VdwLJ`).
5. **GPU `VSITE3OUT` + triangle LINCS (System A):** Keeps CHOL virtual-site construction/spreading and isolated-triangle LINCS (`8/2/90°`) on GPU (`opus_bonded.cuh`), removing stock's CPU-update fallback.
6. **Device-resident coupling & lossless host replay:** Single-kernel fused leap-frog + FP64 KE/virial/pressure + exact GROMACS `ThreeFry2x64<64>` `V-rescale` + iso/semiisotropic `C-rescale` + `Stop-CM` (`neon_coupling_kernels.cuh`), streaming compact FP64 `RawEnergySample` records back to native `EnergyOutput` (`neon_energy_replay.hpp`) so `.edr`/`.xtc`/`.log`/`.cpt` files are written by GROMACS itself.

---

## 3. `.mdp` Invariance & Physical Validation Summary

- **Input integrity:** All 29 benchmark files (`18` A, `11` B) verified byte-for-byte against locked `SHA256SUMS.txt` (`A` `prod.mdp` SHA-256 `835a997d...`, `B` `cd9a4395...`). All `nst*`, cutoffs, coupling constants, and tolerances verified unchanged inside `md.log`.
- **Verlet buffer & contact audit:** `216/216` combinations pass `e_outer + e_inner ≤ 0.005` and `p_outer + p_inner ≤ 0.5 bar` ([`results/neon_verlet_energy_audit_20261217.md`](../results/neon_verlet_energy_audit_20261217.md): `A p=8` `0.49955 bar` / `31.70%` E; `A p=4` `0.49937 bar` / `31.57%` E; `B` `0.49972 bar` / `49.45%` E). Exhaustive B contact check: `18,612 / 32,415,591,194` directed contacts missed (`0.574 ppm`), all at ages `6–9` (`0` at `0–5`).
- **Step-0 & short-run parity (`7/7` prechecks PASS across all 6 pairings; `0` LINCS warnings):**
  - **A:** rel force `L2 = 6.102e-7`, `|ΔV| = 0.03125 kJ/mol`, rel virial `2.258e-5`, `|v_cm|(101) = 2.86e-9 nm/ps`, early divergence `CONSISTENT` (`3.51`).
  - **B:** rel force `L2 = 1.329e-6`, `|ΔV| = 1.0 kJ/mol`, rel virial `5.025e-6`, `|v_cm|(101) = 1.74e-9 nm/ps`, early divergence `CONSISTENT` (`3.23`).
- **Multi-ns ensemble validation (`all_primary_ensemble_checks_passed = false` — all failures retained & disclosed):**
  - **System B (surfactant micelle):** **`50 ns` primary (`2.5M` steps) PASS** (thermo + structure + `.cpt`) vs. **both** tuned stock (`com_r2 = 1.52%`) and static-list `GMX_DISABLE_DYNAMICPRUNING=1` stock (`com_r2 = 1.41%`); conserved drift `+0.08264` vs. `+0.08340 / +0.08984 kJ/mol/ns/bead`. Across three identical-seed `20 ns` repeats, Trial 1 failed 3 cluster metrics (`com_r2 = 6.43%`, `tail06/07 N_agg_w`) after a single micelle merger at `12.8 ns` (also seen in unmodified static-list stock `20 ns` at `9.0 ns`), while Trials 2 and 3 passed.
  - **System A (gel membrane):** Passed `100%` of structural checks and `26/26` same-state unmodified stock CPU `mdrun -rerun` rescores (worst `.cpt` `|Δ|` on V70 vs. stock GPU: `Improper` `1.91e-5` vs. `1.53e-5`, `Angle` `0.00171` vs. `0.00146`, `LJ` `0.0938` vs. `0.1875 kJ/mol`). However, at timed `p = 8`, `2/3` `50 ns` pairs failed `Improper Dih.` and `1/3` failed `Angle` vs. static-list stock (note tuned stock's rolling dynamic pruning flips drift sign to `−1.706` vs. `+1.174 kJ/mol/ns/bead` on unmodified static-list stock). Pre-registered `p = 4` (`3 × 50 ns`, untimed) cleared `3/3` energy/T/P checks, leaving `1` `APL std` fail (`+29.3% > 15%`) and an unresolved `~−1.1 kJ/mol` (`−1.8%`) order-conditioned `Improper Dih.` deficit in the `|Δξ − μ| ≥ 20°` tail (tail-state gradients not yet force-certified).

---

## 4. Supported Scope & Near-Term Production Caveats

| Requirement / Feature | `V70` Status |
|---|---|
| Neutral Martini 3 (`q == 0` in states A & B, FEP off) | **Supported** (runtime-verified; charged topologies rejected) |
| `coulombtype = reaction-field`, `vdw-type = cut-off`, `Potential-shift`, `rcoulomb = rvdw = 1.1 nm`, `dt = 0.020 ps` | **Supported** |
| Unconstrained isotropic (1 TC group, `V-rescale` + `C-rescale`, like System B) | **Supported** — strongest near-term adoption candidate |
| CHOL triangle constraints (`LINCS 8/2/90°`) + `VSITE3OUT`, semiisotropic 2 TC groups (like System A) | **Experimental** — do not adopt for production without resolving `p = 4` / tail-gradient check & `n ≥ 10` repeats |
| `-cpi` checkpoint restart | **Unsupported in `V70`** (refused by the native guard inside `do_md`; checkpoint *contents* verified only. **Keep prior output files isolated** — because `V70` shares the post-`mdoutf_init` startup guard where frozen `C03` truncated `md.edr` on default `-append` before exiting, avoid `-cpi` against existing files pending explicit verification. Guarded `-cpi -noappend` on `nstenergy` boundaries is only in experimental `C03`.) |
| `Lamb-*` EDR output | **Known reporting defect** (shared with `C03`; writes stale/latched V-rescale `λ` to output on non-coupling frames — see [`notes/astra_sysC_energy_diagnostics.md`](../notes/astra_sysC_energy_diagnostics.md#tracking-the-thermostat-multiplier); deferred post-freeze; check explicitly before production use) |
| Charged systems / PME | **Not in `V70`** (see experimental System C sparse-Ewald closeout in [`FINAL_REPORT_SYSC.md`](../FINAL_REPORT_SYSC.md)) |
| Multi-rank DD / triclinic boxes / arbitrary `nst*` schedules | **Not supported** (single-rank orthorhombic; rejects unaudited schedules) |
| Atom count / row limits | 17-bit atom index (`kMaxListAtoms = 1 << 17 = 131,072` under `GMX5X_LIST_V70`; rejects `N > 131,072`); `I16-U32` path triggers at `N ≥ 32,768`; `int16` circular ghost offset overflow fails closed |
| GPU architecture | **Hardcoded `-arch=sm_89`** in the `src/gromacs/CMakeLists.txt` custom command for `astra_md_gpu.cu` and `astra_device_list.cu` — update `-arch=` when targeting other SMs (e.g., `sm_80`, `sm_86`, `sm_90`) and **re-run full parity + timing** |
| Default behavior without `GMX5X_NATIVE` | Unchanged stock GROMACS `mdrun` path |

---

## 5. Minimal Drop-In Patch, Build, Run & Smoke-Test Recipe

Only **6 upstream files** are modified (`src/gromacs/CMakeLists.txt`, `mdlib/energyoutput.{h,cpp}`, `mdlib/sim_util.cpp`, `mdrun/md.cpp`, `nbnxm/nbnxm_gpu_data_mgmt.cpp`); all engine code is isolated under `src/gromacs/gmx5x/`.

### 5.1 Build from Clean Upstream GROMACS
```bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
BASE=05a553da8ab70cec2657bb669adbc3927ba42d64
PATCH="$PWD/patches/gromacs-05a553da8a-gmx5x-v70-rf.patch"

# 1. Verify exact frozen patch digest
echo "5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7  $PATCH" | sha256sum -c -

# 2. Shallow-fetch upstream GROMACS and apply cleanly
mkdir -p gmx5x-release
git -C gmx5x-release init
git -C gmx5x-release fetch --depth=1 https://github.com/gromacs/gromacs.git "$BASE"
git -C gmx5x-release checkout --detach "$BASE"
git -C gmx5x-release apply --check "$PATCH"
git -C gmx5x-release apply "$PATCH"

# (If targeting a GPU other than sm_89 Ada, update -arch=sm_89 in gmx5x-release/src/gromacs/CMakeLists.txt
#  AND -DCMAKE_CUDA_ARCHITECTURES below, then re-validate parity and performance.)

# 3. Configure & build (remove ccache flags if ccache is not installed)
cmake -S gmx5x-release -B gmx5x-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGMX_FFT_LIBRARY=fftw3 -DGMX_GPU=CUDA \
    -DCMAKE_CUDA_ARCHITECTURES=89-real -DGMX_MPI=OFF -DGMX_THREAD_MPI=ON \
    -DGMX_SIMD=AVX2_256 -DGMX_USE_TNG=OFF -DGMX_HWLOC=OFF -DGMXAPI=OFF \
    -DBUILD_TESTING=OFF -DGMX_BUILD_UNITTESTS=OFF -DGMX_INSTALL_NBLIB_API=OFF \
    -DGMX_USE_PLUMED=OFF -DGMX_USE_COLVARS=NONE -DGMX_USE_RDTSCP=ON
cmake --build gmx5x-build --target gmx --parallel 16
gmx5x-build/bin/gmx --version
```

### 5.2 Run (Single Simulation, Opt-In Env Vars)
Use the **same stock-built `.tpr`** and `-update cpu` (to run standard host init before the opt-in GPU-resident loop takes over). Unset all `GMX5X_*` variables to run unmodified stock.

```bash
ENGINE="$PWD/gmx5x-build/bin/gmx"

# System B (unconstrained isotropic RF, 67,566 beads):
GMX5X_NATIVE=graph GMX5X_FULL=1 GMX5X_CI=4 GMX5X_CELLS=2 GMX5X_PRUNE=10 \
    "$ENGINE" mdrun -s prod.tpr -deffnm md -ntmpi 1 -ntomp 8 -pin on \
    -nb gpu -bonded gpu -update cpu -nsteps 2000000 -resetstep 5000

# System A (constrained semiisotropic RF, 5,259 beads — use GMX5X_PRUNE=4 for sensitivity testing):
GMX5X_NATIVE=graph GMX5X_FULL=1 GMX5X_CI=4 GMX5X_CELLS=1 GMX5X_PRUNE=8 \
    "$ENGINE" mdrun -s prod.tpr -deffnm md -ntmpi 1 -ntomp 8 -pin on \
    -nb gpu -bonded gpu -update cpu -nsteps 2000000 -resetstep 5000
```

### 5.3 Portable Smoke Test & Step-0 Verification (Before Any Production Run)

- **Recommended — automated 14-run-per-system portable smoke wrapper:** [`src/astra_rf_smoke.py`](../src/astra_rf_smoke.py) (unit tests: [`src/tests/test_astra_rf_smoke.py`](../src/tests/test_astra_rf_smoke.py), full instructions & flags: **[`notes/astra_rf_smoke.md`](../notes/astra_rf_smoke.md)**). Runs fresh stock vs. `V70` comparisons across steps `0, 1, 5, 10, 100, 101, 25,000` (step-0 all-atom force parity via `LD_PRELOAD` interposer cross-checked against `-pforce 0`, full energies + virial, `Stop-CM` at step `101`, full-precision `.cpt` geometry, and CUDA graph replay counts at `25,000`). Verified **28/28 fresh MD runs PASS** on both original primary TPR hashes with frozen `V70` (`libgromacs.so` `c1ca82ba...`):
  - **System A (`v2026.4` TPR `6b62795f...`):** [`results/astra_sysC/rf-smoke/test1A/summary.json`](../results/astra_sysC/rf-smoke/test1A/summary.json) — `ok=true`, step-0 `relF = 6.096e-7`, `asym = 0.0`, post-`Stop-CM` `|v_cm|(101) = 3.17e-9 nm/ps` (stock `4.00e-9`), `4` graphs / `999` replays at `25k`.
  - **System B (`main` TPR `025a9ae7...`):** [`results/astra_sysC/rf-smoke/test1B/summary.json`](../results/astra_sysC/rf-smoke/test1B/summary.json) — `ok=true`, step-0 `relF = 1.329e-6`, `asym = 0.0`, post-`Stop-CM` `|v_cm|(101) = 1.69e-9 nm/ps` (stock `1.95e-9`), `4` graphs / `497` replays at `25k`.
  - *(Note: passing the smoke test does not establish a throughput ratio, restarts, 20–50 ns ensemble equivalence, or production readiness; retain all §3–§4 caveats.)*

```bash
# Quick standalone 1,000-step scalar check (when testing a B-compatible prod.tpr
# without the full 14-run LD_PRELOAD runner above):
mkdir -p smoke_stock smoke_v70
(cd smoke_stock && env -u GMX5X_NATIVE "$ENGINE" mdrun -s "$PWD/../prod.tpr" -deffnm md \
    -ntmpi 1 -ntomp 8 -nb gpu -bonded gpu -update gpu -nsteps 1000)
(cd smoke_v70 && GMX5X_NATIVE=graph GMX5X_FULL=1 GMX5X_CI=4 GMX5X_CELLS=2 GMX5X_PRUNE=10 \
    "$ENGINE" mdrun -s "$PWD/../prod.tpr" -deffnm md \
    -ntmpi 1 -ntomp 8 -nb gpu -bonded gpu -update cpu -nsteps 1000)

# Confirm V70 actually executed and replayed graphs with 0 warnings/failures:
grep -E "GMX5X_NATIVE|Performance:" smoke_v70/md.log
! grep -iE "LINCS WARNING|fatal error|non-finite" smoke_v70/md.log

# Extract step-0 energies in double precision and verify numerically (matches verify_equiv.py tolerances):
printf "Potential\nLJ-(SR)\nTemperature\nPressure\n" | "$ENGINE" energy -f smoke_stock/md.edr -o smoke_stock/e.xvg -dp
printf "Potential\nLJ-(SR)\nTemperature\nPressure\n" | "$ENGINE" energy -f smoke_v70/md.edr   -o smoke_v70/e.xvg   -dp
python3 - <<'PY'
import re, sys
def step0(path):
    names, vals = [], None
    for ln in open(path):
        m = re.match(r'^@\s+s\d+\s+legend\s+"(.*)"\s*$', ln)
        if m: names.append(m.group(1))
        elif ln.strip() and not ln.lstrip().startswith(("@", "#")):
            vals = [float(x) for x in ln.split()][1:]; break
    return dict(zip(names, vals))
s, c = step0("smoke_stock/e.xvg"), step0("smoke_v70/e.xvg")
tols = {"Potential": (0.005, 2e-5), "LJ (SR)": (0.005, 2e-5), "Temperature": (0.0, 1e-5), "Pressure": (0.05, 5e-5)}
ok = True
for k, (atol, rtol) in tols.items():
    diff, lim = abs(c[k] - s[k]), atol + rtol * abs(s[k])
    print(f"{k:12s}: stock={s[k]:.6f}  v70={c[k]:.6f}  |diff|={diff:.6g}  limit={lim:.6g}  {'PASS' if diff <= lim else 'FAIL'}")
    ok &= diff <= lim
sys.exit(0 if ok else 1)
PY
```
For full harness-certified verification (step-0 all-atom force parity, 101-step `Stop-CM`, 25k-step `.cpt` geometry, divergence, `20/50 ns` thermo + structure, and interleaved `3×` timing), see [`notes/astra_harness.md`](../notes/astra_harness.md) and [`src/verify_equiv.py`](../src/verify_equiv.py).
