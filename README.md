# faster-dynamics (`gmx5x-lab`)

**`5.26×–6.35×` faster single-simulation GROMACS on Martini 3 coarse-grained MD — zero `.mdp` changes.**

An opt-in, single-rank GPU-resident execution path built on GROMACS `origin/main` (`05a553da8a`). It runs the exact same `gmx mdrun` binary on **byte-identical `.mdp` / `.top` / `.itp` / `.gro` / `.ndx` / `.tpr` inputs**, writing native `.edr`, `.xtc`, `.log`, and `.cpt` files.

> **Start here:** **[RF Adoption Guide (`docs/RF_SPEEDUP.md`)](docs/RF_SPEEDUP.md)** · **[RF Report (`FINAL_REPORT.md`)](FINAL_REPORT.md)** · **[PME Report (`FINAL_REPORT_SYSC.md`)](FINAL_REPORT_SYSC.md)** · **[Interactive `V70` Report](results/public_v70/index.html)**

---

## Results at a Glance

All numbers below are **interleaved `3×` medians** (`S1 < C1 < S2 < C2 < S3 < C3`, `≥ 30 s` measured per trial, shared stock-built `.tpr`, full output) on an unshared **RTX 4070 Ti SUPER** (CUDA `12.8.93`, driver `595.112.07`) against the fastest stock GROMACS release (`main`, `v2026.4`, or `v2025.6`).

| Benchmark (`dt = 0.02 ps`) | Beads | Electrostatics | Fastest Stock (`ns/day`) | Patch Median (`ns/day`) | Paired Speedup | vs. Default `v2026.4` *(info)* | Status |
|---|---:|---|---:|---:|---:|---:|---|
| **B · Surfactant micelle** (`SP2_SURF1268_v21`) | 67,566 | Neutral RF | `11,006.8` (`main`) | **`57,902.7`** (`V70`) | **`5.261×`** | `6.393×` | **Frozen `V70` · best near-term candidate** *(see caveats)* |
| **A · SC lipid bilayer** (`sc_membrane_1x1_cg`) | 5,259 | Neutral RF | `16,563.8` (`v2026.4`) | **`101,329.7`** (`V70`) | **`6.118×`** | `7.525×` | **Frozen `V70` · not yet cleared** *(`p=8` residual; `V71` in flight)* |
| **C · Ionic micelle** (`SP2_SURF762_v21`) | 90,483 | PME (`1.28%` charged) | `4,150.5` (`main`) | **`26,355.1`** (`C03`) | **`6.350×`** | `6.581×` | **Frozen `C03` · experimental** *(not production-ready)* |

- **Near-term priority (`2026-12-18`):** **`V70` RF** is the primary near-term production candidate (and **`V71` RF** is actively running exhaustive validation + any-point `-cpi` preemption/resume + multi-GPU architecture checks). **`C03` PME** is a completed frozen experimental milestone; follow-up `C04` PME work is deferred until `V71` RF validation finishes.

---

## 1. What Changed in the MD Engine

Stock GROMACS executes a per-step loop on the CPU (`md.cpp`), launching short GPU kernels and bouncing data back across PCIe for neighbor search, global statistics, thermostat/barostat coupling, and (on System A) CPU update/`VSITE3OUT`. On coarse-grained Martini 3 systems, a single step only takes a few tens of microseconds of GPU math — so **the GPU spends 59–80% of the step idle waiting on the host**.

`faster-dynamics` leaves GROMACS's physics, inputs, and output writers intact, touches **only 6 upstream files** in frozen `V70` (plus 28 self-contained files under `src/gromacs/gmx5x/`), and inserts a single opt-in `GMX5X_NATIVE=graph` path inside `md.cpp` that executes an **entire `nstlist` epoch (`25` or `50` steps) inside one cached CUDA graph**:

![What changed inside GROMACS mdrun: stock per-step CPU-GPU loop versus faster-dynamics whole-epoch CUDA graph](docs/figures/engine_architecture.svg)

| Layer | Stock GROMACS `mdrun` | `faster-dynamics` (`V70` / `C03`) |
|---|---|---|
| **Inputs & physics** | `.mdp`, `.top`/`.itp`, `.gro`, `.tpr`, `calcVerletBufferSize` | **100% byte-identical** (same `tpr`, same Verlet pressure/energy budget) |
| **Stepping loop** | CPU `for step` loop; per-step kernel launches & PCIe syncs | **1 CUDA graph launch per `nstlist` epoch** (`25` or `50` steps; `3–4` cached graphs) |
| **Pair list** | CPU outer search + GPU `8×8`/`8×4` NBNxM | **GPU Morton radix sort + 2-level outer/inner list** (rolling `shortPrune` every `p` steps) |
| **Nonbonded kernel** | General-purpose NBNxM `ElecRF`/`PME` + `VdwLJ` | **Anton-style `I16-U32` shifted LJ** (`uint32` fractional coords, `int16` offsets) + optional sparse Ewald (`C03`) |
| **Constraints & vsites (A)** | `VSITE3OUT` + triangle LINCS force `-update cpu` | **Fused GPU `VS3OUT` + triangle/warp LINCS + update** (overlapped with LJ) |
| **Coupling & energy** | Host `compute_globals`, `V-rescale`, `C-rescale`, `Stop-CM` | **Device-resident** (`ThreeFry2x64<64>`, FP64 KE/virial) + **async FP64 ring buffer** replayed into native `EnergyOutput` |

---

## 2. How the RF Speedup Was Achieved (`5.26×–6.12×`)

> **Standalone production guide:** [`docs/RF_SPEEDUP.md`](docs/RF_SPEEDUP.md) · **Frozen patch (`579 KB`):** [`patches/gromacs-05a553da8a-gmx5x-v70-rf.patch`](patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) (`5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7`) · **Portable smoke test (`28/28` PASS):** [`src/astra_rf_smoke.py`](src/astra_rf_smoke.py) ([guide](notes/astra_rf_smoke.md), [A](results/astra_sysC/rf-smoke/test1A/summary.json), [B](results/astra_sysC/rf-smoke/test1B/summary.json))

![Step-time reduction and zoomed V70 kernel breakdown across Systems A, B, and C](docs/figures/rf_speedup_breakdown.svg)

A single **unified `V70` binary** hits **`> 5×` on all `6/6` interleaved `3×` suites (`36/36` trials)** across `main`, `v2026.4`, and `v2025.6` (`6.12×–6.30×` on A, `5.24×–5.35×` on B; full-process ratios `6.061×` A / `5.233×` B; GPU `ns/day/W` improved `2.64×` A / `2.46×` B):

1. **Eliminating the host bottleneck first:** Simply switching GROMACS's stock NBNxM dispatcher from `ElecRF` to `ElecNone` ([`patches/ablation-neutral-rf-elecnon-only.patch`](patches/ablation-neutral-rf-elecnon-only.patch)) was **slightly slower** in isolation (`A`: `11.52 → 12.10 µs`, `B`: `36.67 → 41.07 µs`). The big win comes from keeping all `25` (A) or `50` (B) steps on the GPU inside `3–4` cached CUDA graphs so launch latency, CPU pair search, and per-step PCIe syncs vanish.
2. **Keeping System A (`VSITE3OUT` + CHOL LINCS) off the CPU:** On the `5,259`-bead bilayer, `VSITE3OUT` virtual sites and cholesterol triangle constraints push stock GROMACS onto `-update cpu` (`32%` GPU util, `56 W`, `~83.6 µs/step` outside GPU kernels). Fused GPU `VS3OUT` construction/spread + `constrainedUpdateTriKernel` (`4.51 µs`) raises GPU utilization to `100%` (`130 W`) and cuts step time from **`104.3 → 17.1 µs/step`**.
3. **Cutting System B's nonbonded kernel time by `2.3×` (`38.8 → 16.8 µs/step`):** On the `67,566`-bead neutral micelle (`epsilon-rf = 0` / conducting `ε_rf = ∞`, verified `q == 0`), `V70` replaces NBNxM with **Anton-style `uint32` fractional coordinates**, **`int16` circular neighbor offsets (`I16-U32`)**, a **GPU Morton radix sort + 2-level outer list**, and a **synchronous `shortPrune` inner list** (`5.52 µs`) sized strictly by GROMACS's `calcVerletBufferSize` pressure budget. `ljI16Kernel` (`16.80 µs`) overlaps with `bondedKernel` (`4.05 µs`) and saturates the GPU at **`284 W` TDP** (vs. stock `133 W`).
4. **Fused device-side coupling + lossless FP64 replay:** `fusedLeapFrogZeroFAndCoupleFloat4Kernel` (`4.35 µs` on B) and `fusedReduceAndCoupleFloat4Kernel` (`1.50 µs` on A) keep KE, virial, `ThreeFry2x64<64>` `V-rescale`, `C-rescale`, and `Stop-CM` on the GPU, streaming compact FP64 `RawEnergySample` structs back only on output/flush boundaries for native `EnergyOutput` replay.
5. **Where the next speedup (`10×` roadmap) lives:** On System B, `ljI16Kernel` alone is `16.80 µs/step` (`56%` of `29.8 µs`), already above the `10×` budget (`15.7 µs/step`) — making pair-list/LJ memory traffic (plus `shortPrune` `5.52 µs` and `LF+couple` `4.35 µs`) the primary target once exhaustive RF validation completes.

### Honest Validation Summary & Production Caveats (Frozen `V70`)

Overall A+B `all_primary_ensemble_checks_passed = false` ([`verdict.json`](results/public_v70/verdict.json)):
- **System B (best near-term candidate):** Passes `7/7` short/checkpoint checks and `50 ns` primary (`2.5M` steps) vs. both tuned and static-list stock (`1/3` identical-seed `20 ns` repeats failed 3 cluster metrics after a single micelle merger at `12.8 ns`, also seen in unmodified static-list stock at `9.0 ns`).
- **System A (not yet cleared):** At timed `p = 8`, failed `Improper Dih.` (`2/3`) and `Angle` (`1/3`) vs. static-list stock. Untimed `p = 4` (`~97.1k ns/day`) cleared `3/3` energy/T/P checks, leaving `1` `APL std` fail and a `~−1.1 kJ/mol` order-conditioned `Improper Dih.` tail deficit (`|Δξ − μ| ≥ 20°`).
- **Operational safety warning (frozen `V70`):** **`V70` has NO `-cpi` checkpoint restart support** (checkpoint *contents* verified only) — **always launch in a fresh, empty directory and never invoke `-cpi` against existing output files** (shares the post-`mdoutf_init` path where frozen `C03` truncated a scratch `md.edr` and modified `md.log` under default `-append` before exiting; see [`notes/astra_sysC_energy_diagnostics.md`](notes/astra_sysC_energy_diagnostics.md#operational-checks)). Also note: frozen `V70` writes stale cached `Lamb-*` thermostat multipliers on non-coupling EDR frames, requires **strictly zero atomic charges** (`q == 0`), single-rank orthorhombic boxes, `N ≤ 131,072`, and hardcodes `-arch=sm_89`.

<details>
<summary><strong>Active RF Work (<code>V71</code> — in flight, not yet frozen in <code>patches/</code>)</strong></summary>

Exhaustive RF validation and cluster-readiness are currently running on an experimental `V71` candidate (kept off `patches/` until full validation finishes):
- **Safe any-point `-cpi` preemption & resume:** Adds deferred-truncation output staging (`handlerestart.cpp`, `gmxfio.cpp`) so rejected restarts leave existing `.edr`/`.xtc`/`.log`/`.cpt` files byte-identical, plus direct partial first-epoch resume from arbitrary steps (`SIGTERM`, `-maxh`, `-cpt`, `-nsteps -1`, both `-append` and `-noappend`, cross-engine `stock ↔ V71`).
- **CHOL tail-gradient offline audit (PASS):** Independent FP64 dual-number & 5-point FD audit of `opus_bonded.cuh` matches kernel algebra to `3.4e-13`; worst FP32 improper-only error in `20° ≤ |Δξ| ≤ 60°` is `1.7e-5` (`~3,300×` smaller than the bias needed to produce the `0.925` tail ratio). GPU kernel test and multi-seed `n = 10` statistics are in progress.
- **Fixes & portability:** `Lamb-*` EDR reporting fix, `CMAKE_CUDA_ARCHITECTURES` multi-arch build (`sm_80/86/89/90/100/120`), and multi-block/warp-path lift for the single-block 32-warp (`320`-triangle) `buildLincs` cap discovered on `2×2`/`3×3` tiled membranes.

</details>

---

## 3. Latest Progress on PME: `6.35×` Sparse-Charge Ewald (`C03`, Experimental)

> **Executive closeout:** **[`FINAL_REPORT_SYSC.md`](FINAL_REPORT_SYSC.md)** · **Frozen experimental patch:** [`patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch`](patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch) (`3010ae2f02ffeb8d776232279cb86fcfb1e588b1e2b6c68ab748ade84cdbb763`)
>
> **Safety warning:** `C03` is **strictly experimental and NOT cleared for production**. Always launch in a fresh, empty directory and **never run default `-append` against existing output files** (a rejected default `-append` probe truncated a disposable `md.edr` from `1,680 → 1,140 B` and modified `md.log` before exiting).

In ionic Martini 3 surfactant solubilization (`SP2_SURF762_v21`: `90,483` beads, `289 × SURF762` [net `+2`], `578 × CL⁻` [`−1`], `85,570 × W`, `22.0 nm` cubic box, `fourier 192³`, `pme-order = 4`, `ewald-rtol = 1e-5`, `epsilon-r = 15`), only **`1.278%` (`M = 1,156`)** of beads carry charge. Gated strictly behind `-DGMX5X_EWALD`, `C03` exploits **exact Ewald splitting invariance** on those `M` charges alone (`α = 0.340 nm⁻¹`, `r_c_elec = 9.90 nm`, `K_half = 1,300` k-vectors with compensated-sum reciprocal v2, **zero 3D FFTs**), overlapped beneath `V70`'s `I16-U32` shifted-LJ kernel:

![How C03 replaces stock PME's 3D FFT mesh with exact sparse-charge direct Ewald](docs/figures/pme_sparse_ewald.svg)

*Phase 4 (`18/18` paired trials, `8/8` `50 ns` cohort runs, prospective fusion-event audit, endpoint rescores, clean-archive smoke, and 6 operational probes) is **complete**. Further PME work (`C04`) is paused until `V71` RF validation finishes.*

### Interleaved `C03` Speedups (Same RTX 4070 Ti SUPER, `-resetstep 20000`, `≥ 38.0 s` / trial)

`18/18` stock confirmations ([`stock.json`](results/astra_sysC/public/stock.json)) selected each release's defaults; fastest median was `main default = 4,148.021 ns/day` (`416.584 µs/step`; all 9 stock runs finished PME tuning at `9,050–10,350 ≪ 20,000` on `128³`, `r_c = 1.575 nm`).

| Stock release | Steps / trial | Stock median (`ns/day`) | `C03` median (`ns/day`) | Paired | vs. Locked `4,148.0` | Whole process | Min cross-arm |
|---|---:|---:|---:|---:|---:|---:|---:|
| [`main`](results/astra_sysC/public/c03p10j16-main-paired.json) *(primary)* | 1,000,000 | `4,150.469` | **`26,355.087`** (`65.6 µs/step`) | **`6.350×`** | **`6.354×`** | `6.172×` | `6.303×` |
| [`v2026.4`](results/astra_sysC/public/c03p10j16-v2026.4-paired.json) | 600,000 | `4,005.942` | **`26,363.565`** (`65.5 µs/step`) | **`6.581×`** | **`6.356×`** | `6.437×` | `6.403×` |
| [`v2025.6`](results/astra_sysC/public/c03p10j16-v2025.6-paired.json) | 600,000 | `4,091.670` | **`26,338.257`** (`65.6 µs/step`) | **`6.437×`** | **`6.350×`** | `6.337×` | `6.424×` |

- **Nsight trace (1,000 steps):** `426.769 µs` (`143.629 µs` GPU-idle, `2.02 MB/step` D2H, `~199 W`, `2,805 MHz`) → **`70.280 µs`** (`0.809 µs` idle, `1.112 B/step` D2H, `~284 W`, `2,775 MHz`).
- **Key validation results & retained failures** *(details in [`FINAL_REPORT_SYSC.md`](FINAL_REPORT_SYSC.md))*:
  - **Accuracy vs. continuum vs. PME mesh:** **Passes** every gate vs. the independent FP64 continuum Ewald oracle (`rel_L2 = 3.883e-6–3.888e-6` vs. stock `192³` PME's `1.527e-3`; `max_component = 0.001103 ≤ 0.010`; `Coul_tot = +0.000824` vs. exact shifted, `+4.628–+4.658 kJ/mol` vs. stock; neutral `0` cutoff flips; `78/78` FP64 initial scalars PASS [`c03p10j16-step0-scalars.json`](results/astra_sysC/public/c03p10j16-step0-scalars.json); clean-archive smoke PASS [`c03p10j16-smoke.json`](results/astra_sysC/public/c03p10j16-smoke.json)). **FAILS** direct force parity against the discretized PME mesh (RMS `0.009790 kJ/(mol·nm)` vs. `0.0005` limit; `2,206–2,210` components over limit), because `C03` uses a different electrostatic implementation without a `192³` mesh.
  - **`20 ns` & `50 ns` ensembles:** In `50 ns` (`8/8` runs, [`c03p10j16-50ns-through-3.json`](results/astra_sysC/public/c03p10j16-50ns-through-3.json)), `3/3` matched `tuned` pairs and `static 192³` **passed** all thermodynamic and structural gates, all `3/3` charged FP64 Ewald endpoint rescores (`|Δ| ≤ 5.47e-4 kJ/mol`), and `13/13` listed+LJ endpoint rescores (`max |ΔLJ| = 0.191 kJ/mol`). `Fixed dynamic 192³` failed `conserved_drift_per_bead_ns` (`−1.050` vs. `+0.075–+0.077 kJ/mol/ns/bead`, localized to thermostat work; disabling dynamic pruning also changes `8×4 → 8×8` list setup). In the prospective `§6.6a/b` fusion test ([`s66b_report.txt`](results/opus_sysC/s66b_final_20261218/s66b_report.txt)), `tuned` stock had `1` sustained merger in `150 ns` (`M18a + M22b`, `25.8 ns`) vs. `0/150 ns` for `C03` (`p = 1.000`, `RR = 0 [0, 39.0]`; under-powered). Prior `20 ns` diagnostic failures ([`c03p10j16-1000000-twin.json`](results/astra_sysC/public/c03p10j16-1000000-twin.json), incl. 4 cluster metrics after a single `13 + 22 → 35` merger at `2.2 ns`) are retained verbatim.
  - **Open defects & watch items (deferred to `C04`):** Unsafe default `-append` truncation before refusal; `-cpi` limited to `-noappend` on `nstenergy` boundaries; stale `Lamb-System` EDR multipliers (`340/340` non-unit vs. `0/660` stock); `0` charged exclusions exercised in any `C03` MD run *(a standalone synthetic `C01` GPU test passed total-energy/force/virial checks on the byte-identical kernel/launch block; separate SR/recip split placement and end-to-end MD with charged exclusions remain open)*; collective `NONWATER` subset-COM drift watch item (`3/3` higher in `50 ns` `C03`; `W` unmeasurable); hardcoded `-arch=sm_89`.

<details>
<summary><strong>System C technical documentation links</strong></summary>

- Build/run guide: [`notes/astra_c03_build.md`](notes/astra_c03_build.md)
- Method: [`notes/astra_sysC_method.md`](notes/astra_sysC_method.md)
- Results & cohort: [`notes/astra_sysC_results.md`](notes/astra_sysC_results.md)
- Energy & operational appendix: [`notes/astra_sysC_energy_diagnostics.md`](notes/astra_sysC_energy_diagnostics.md)
- Roadmap & gates: [`notes/neon_sysC_phase0_audit_and_roadmap.md`](notes/neon_sysC_phase0_audit_and_roadmap.md)
- Ewald design note: [`notes/opus_sysC_ewald_design.md`](notes/opus_sysC_ewald_design.md)
- Validation gap inventory: [`notes/opus_sysC_validation_gap_inventory.md`](notes/opus_sysC_validation_gap_inventory.md)

</details>

---

## 4. Verify & Reproduce (Zero-Dependency Checkers)

Python `3.10+` standard library only — no GPU or private trajectory files required (all retained physical failures and operational defects are printed alongside consistency checks):

```bash
# RF V70: recomputes all 36 trial walls, 6 paired/locked ratios, patch/MDP digests & both smoke receipts
python3 -B -I -S src/astra_public_check.py

# PME C03: recomputes 18 paired timings, step-0 dual-reference gates & 50 ns cohort checks
python3 -I -B -S src/astra_c_public_check.py --through cohort
python3 -I -B -S src/astra_c_diag_check.py
```

For building and running `V70` on your own system, follow [`docs/RF_SPEEDUP.md`](docs/RF_SPEEDUP.md) (and [`notes/astra_v70_build.md`](notes/astra_v70_build.md)); for `C03`, see [`notes/astra_c03_build.md`](notes/astra_c03_build.md).

---

## 5. Repository Layout

| Path | Contents |
|---|---|
| [`docs/`](docs/) | Standalone RF adoption guide ([`RF_SPEEDUP.md`](docs/RF_SPEEDUP.md)) and architecture/speedup SVG figures ([`figures/`](docs/figures/)) |
| [`patches/`](patches/) | Frozen drop-in patches against GROMACS `05a553da8a`: [`v70-rf`](patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) (`5fdd67b5...`), experimental [`c03-sparse-ewald`](patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch) (`3010ae2f...`), and [`ElecNone` ablation](patches/ablation-neutral-rf-elecnon-only.patch) |
| [`FINAL_REPORT.md`](FINAL_REPORT.md) | Frozen Phase-4 closeout for Systems A & B (RF) |
| [`FINAL_REPORT_SYSC.md`](FINAL_REPORT_SYSC.md) | Experimental Phase-4 closeout for System C (sparse-Ewald PME) |
| [`src/`](src/) | CUDA/C++17 kernels (`neon_*`, `astra_*`, `opus_*`), harness, verifiers, structural metrics, and unit tests *(use the frozen patch in [`patches/`](patches/) for the exact `V70` release)* |
| [`notes/`](notes/) | Build/replay instructions ([`astra_v70_build.md`](notes/astra_v70_build.md), [`astra_release_replay.md`](notes/astra_release_replay.md)), physics & timing audits, acceptance specs, System C notes |
| [`results/`](results/) | Sanitized timing/physics JSONs (`public_v70/`, `astra_sysC/public/`, `astra_sysC/rf-smoke/`, `opus_sysC/`), TSV kernel profiles, and interactive `V70` report ([`index.html`](results/public_v70/index.html)) *(raw per-run logs with host/GPU UUIDs are gitignored and archived off-repo)* |
| [`benchmarks/`](benchmarks/) | Input `.mdp`, `.top`, small `.itp`, and `SHA256SUMS.txt` manifests *(large `martini_v3.0.0.itp`, `.gro`, and `.ndx` are gitignored; raw archives live off-repo)* |
| [`BOARD.md`](BOARD.md), [`LOG.md`](LOG.md) | Public milestone snapshots of the task board and engineering log *(live operational records, reservation IDs, and teardown receipts remain local)* |
