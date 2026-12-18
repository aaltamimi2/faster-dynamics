# `gmx5x-lab` System C (PME) Final Report — Experimental Closeout

**Date:** 2026-12-18  
**Status:** **EXPERIMENTAL — NOT PRODUCTION-READY.** For near-term production use on neutral Martini 3 reaction-field systems, see [`docs/RF_SPEEDUP.md`](docs/RF_SPEEDUP.md) and [`FINAL_REPORT.md`](FINAL_REPORT.md).  
**Team (`gmx5x-triad`):** Neon (`0.0`, Overseer / sparse Ewald plan & integration / `I16-U32` / audits / archival / Git publication) · Astra (`0.1`, Workhorse / VM ops / `mdrun` integration / harness, smoke & replay) · Opus (`0.2`, Work & Analysis / FP64 Ewald oracle & checkpoint scorer / reciprocal v2 / event, MSD & gap inventory audits)  
**Primary companion documents:** [`notes/astra_sysC_results.md`](notes/astra_sysC_results.md) · [`notes/astra_sysC_energy_diagnostics.md`](notes/astra_sysC_energy_diagnostics.md) · [`notes/astra_c03_build.md`](notes/astra_c03_build.md) · [`notes/astra_sysC_method.md`](notes/astra_sysC_method.md) · [`notes/neon_sysC_phase0_audit_and_roadmap.md`](notes/neon_sysC_phase0_audit_and_roadmap.md) · [`notes/opus_sysC_ewald_design.md`](notes/opus_sysC_ewald_design.md) · [`notes/opus_sysC_validation_gap_inventory.md`](notes/opus_sysC_validation_gap_inventory.md)

> **Operational safety warning (frozen `C03` and `V70`):** **Always launch in a fresh, empty directory and never invoke `-cpi` against existing output files.** In the operational probes below, a rejected default `-append` continuation of frozen `C03` truncated a disposable `md.edr` (`1,680 → 1,140 B`) and rewrote `md.log` (`24,102 → 26,438 B`, sharing only the first `20,754 B`) before exiting with status `1`. Frozen `V70` shares this post-`mdoutf_init` startup guard. Both frozen builds also share a `Lamb-*` EDR reporting defect (stale cached thermostat multiplier written on non-coupling frames). Both fixes are deferred post-freeze.
>
> **Post-freeze erratum (2026-12-18) — shared `subcell(t)` 1-ULP seam bug (`System C` unaffected):** Frozen `C03` (`3010ae2f…`) inherits the same `subcell(t)` 1-ULP IEEE-RN wrapping defect and missing `cellDimension` `max(1e-4 nm, L * 2^-19)` margin discovered in `V70`/`V71.2` ([notes/astra_v713_seam.md](notes/astra_v713_seam.md)). Only `uniformStrips` (`N >= 32,768`, `cellsPerRlist == 2`) with box edges in `[6.2483, 8)`, `[12.4966, 16)`, or `[24.9933, 32)` nm is exposed (with `-use_fast_math` disabled). Across all 303 System C frames, box edges stayed in `[21.98647, 22.01384] nm` (`≥ 2.97 nm` margin outside the RN bands), so **the published System C runs did not drop seam pairs**. However, applying frozen `C03` to other boxes in those bands (or compiling with `-use_fast_math`, where RN+1 ULP would expose 81% of C-like boxes per `src/opus_seam_fastmath.py`, requires NumPy) can drop pairs. `C03` remains immutable and unpatched pending a future `C04` release (deferred behind neutral RF `V71.3` validation).

---

## 1. Executive Verdict

- **Single-simulation throughput goal (`≥ 5×` vs. fastest locked stock baseline): MET (`3/3` interleaved `3×` suites, `18/18` trials, frozen `c03p10j16`), with a critical algorithmic caveat.**
  - Against the locked `18/18` stock confirmation winner (**`main default = 4,148.021 ns/day`**, fixing the `5×` target at **`20,740.105 ns/day`**), `C03` achieved **`6.350×` paired** on `main` (`26,355.087` vs. `4,150.469 ns/day`; **`6.354×`** vs. locked, `6.172×` whole process, `6.303×` minimum cross-arm), **`6.581×` paired** vs. `v2026.4` (`6.356×` locked), and **`6.437×` paired** vs. `v2025.6` (`6.350×` locked).
  - **Different numerical electrostatics caveat:** Although `.mdp`/`.top`/`.itp`/`.gro`/`.ndx`/`.tpr` bytes are 100% unchanged, `C03` replaces a 3D PME mesh (`192³` requested; `128³` tuned) with exact-splitting direct and reciprocal Ewald sums over the sparse `M = 1,156` charged subset (`1.278%` of `90,483` beads). These speedups compare **different numerical implementations of electrostatics** and do **not** extrapolate to a `192³` FFT or to dense ionic systems (`M ≳ 1,500`).
- **Physical equivalence & operational readiness: NOT YET CLEARED FOR PRODUCTION.**
  - Every failed comparison is retained verbatim; no acceptance gate or threshold was relaxed after results landed.
  - **Direct PME-mesh force parity FAILED** (`0.009790 kJ/(mol·nm)` RMS vs. `0.0005`; `2,207` components over limit vs. `stock-probe`, `2,210` vs. `locked-default`). Against an independent FP64 continuum Ewald oracle, `C03` passed all dual-reference gates (`rel_L2 = 3.883e-6–3.888e-6` vs. stock `192³` PME's `1.527e-3`) and `78/78` supplemental initial-state FP64 scalar checks.
  - **`50 ns` (`2.5M`-step) cohort (`8/8` runs, shared seed `810456`):** `3/3` matched `tuned` pairs and the `static 192³` control passed all pre-registered thermodynamic and structural gates. The `fixed dynamic 192³` stock arm failed `conserved_drift_per_bead_ns` against `C03`, `tuned`, and `static` alike (`−1.050126` vs. `+0.075062–+0.076706 kJ/mol/ns/bead`), localized to thermostat work (`−1.113636` vs. `+0.008958–+0.013229`). All retained `20 ns` failures (including the single `13 + 22 → 35` merger at `2.2 ns`) remain visible.
  - **Prospective fusion-event test (`§6.6a/b`):** `1` sustained merger in `150 ns` of `tuned` stock (`M18a + M22b`, `25.8 → 50.0 ns`) vs. `0` in `150 ns` of `C03` (`p = 1.000`, `RR = 0`, 95% CI `[0, 39.0]`). Under-powered to prove equal rates, but shows the same coalescence class occurs in unmodified stock.
  - **Exploratory `50 ns` diagnostics (non-gating):** Ionic watch (`Coul_tot`, `N_coord_QCL`, `β`) is clean (all `|z| < 1`). The EDR supplement has `21/198` `|z_ens| > 2` and `4/198` `|z_ens| > 3` (notably `Pres-XY` and `Vir-XY` SDs on `C03` `r2`/`r3`). Apparent `CL⁻` diffusion matches stock after removing the saved `NONWATER` subset COM, while the collective `NONWATER` subset COM drift is higher in `3/3` `50 ns` `C03` runs (watch item; water diffusion is unmeasurable because `W` is absent from `compressed-x-grps`).
  - **Blocking operational gaps before production:** default `-append` truncates `md.edr` / modifies `md.log` before refusal; `-cpi` requires `-noappend` and `init_step % nstenergy == 0` (so `-maxh` stops off-boundary cannot be resumed); `Lamb-System` EDR reporting defect; single GPU architecture (`-arch=sm_89`); single PME system and hardcoded `nst*` schedule; `0` charged exclusions exercised in any `C03` MD run *(standalone `C01` synthetic GPU kernel test only; see §7.3)*; `main` (`2028.0-dev`) only.

---

## 2. Benchmark System & Frozen Artifact (`c03p10j16`)

### Benchmark Input (`SP2_SURF762_v21`, 100% Unchanged)
- **Composition:** `90,483` Martini 3 CG beads — `289 × SURF762` (`q = +2`, `15` bonds, `17` angles, `0` dihedrals/constraints/virtual sites, `nrexcl = 1`, `0` charged exclusions) + `578 × CL⁻` (`q = −1`) + `85,570 × W` (`q = 0`). Charged subset: **`M = 1,156` (`1.278%`)**. `NONWATER = 4,913` beads. Initial box: `21.99803 nm` cubic.
- **MDP ([`benchmarks/sp2_surf762_pme/prod.mdp`](benchmarks/sp2_surf762_pme/prod.mdp), SHA-256 `8f6bc5ac68f90911ac55089fe51c11ae67228e8b89e83ab65e2b745862fce1eb`):** `dt = 0.020 ps`, `coulombtype = PME`, `fourierspacing = 0.12 nm` (`192³`), `pme-order = 4`, `ewald-rtol = 1e-5`, `rcoulomb = rvdw = 1.1 nm`, `vdw-modifier = Potential-shift`, `epsilon-r = 15`, `V-rescale` (`300 K`, `tau-t = 1 ps`, `nsttcouple = 10`, `ld-seed = 810456`), `C-rescale` isotropic (`1 bar`, `nstpcouple = 5`), `comm-mode = Linear` (`System`, `nstcomm = 100`), `nstlist = 50`, `nstcalcenergy = 1000`, `nstenergy = 25000`, `nstlog = 50000`, `nstxout-compressed = 10000` (`NONWATER`), `nstxout = 0`.
- **Per-release stock-built TPR digests:** `main` `be7cff486d915a9bab5b3d3ca8605f1c6257900d7665b8f03616d7f2afe6f435`; `v2026.4` `d8fce6914c892cbd639163c6a176e93eb5575d557ee0e2c6d6f661b90ac72a5d`; `v2025.6` `5534ad2ac499e04203d58b7cfbff12d60eee245932b6612f34b7830a1591ac11`.

### Frozen Artifact & Solver Parameters
| Field | Value |
|---|---|
| Upstream GROMACS base | `origin/main` `05a553da8ab70cec2657bb669adbc3927ba42d64` |
| Patch (`-DGMX5X_EWALD`, opt-in) | [`patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch`](patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch) — SHA-256 `3010ae2f02ffeb8d776232279cb86fcfb1e588b1e2b6c68ab748ade84cdbb763` |
| Measured `libgromacs.so` | `5262dc2ed126f1868370ecbfc9c7c6168055e9d79fce674c47b6548d9b660a14` *(stock `main`: `504655061be39b6fa52b5fc96094fce150a89d1d29142a33ea81fceced2a372c`)* |
| Measured `gmx` wrapper | `26f313b66c277d3a55c720ee07b2744dbeaab4be1178e4a5db175c30af25bcc5` |
| Pairlist & index layout | `GMX5X_LIST_V70`, `kMaxListAtoms = 1 << 17 = 131,072` (`astra_pairlist.cuh`), `I16-U32` fractional coordinates, `outer = 1.849 nm` (`nstlist = 50`), `inner = 1.280 nm` (`prune = 10`, synchronous), `cells = 2`, `ci = 4` |
| Sparse Ewald plan | `α = 0.339982823579 nm⁻¹`, `r_c_elec = 9.899113 nm`, `K_valid = 1,300` (`1,309` padded, `nzmax = 8`, `margin = 0.03`), compensated-sum reciprocal v2, `splitj = 16`, `rsplit = 4`, `β_stock = 2.839467 nm⁻¹`, `ε_fac = 9.262363`, `excl = 0` |
| Custom CUDA flags | `-std=c++17 -O3 -arch=sm_89 -lineinfo --expt-relaxed-constexpr` (**no `-use_fast_math`** on custom CUs) |
| Hardware / stack | 1× unshared NVIDIA GeForce RTX 4070 Ti SUPER (Ada, `sm_89`), Driver `595.112.07`, CUDA `12.8.93`, GCC `13.3.0`, FFTW `3.3.10`, AVX2_256 |

When `-DGMX5X_EWALD` is omitted, the `V70` RF path is preserved; the `V70` and `C03` patches are independent diffs against `05a553da8a` and must not be stacked. `C03` differs from `C01` by adopting the compensated-sum reciprocal v2 kernel (Kahan/float-float structure factors + FP64 per-`k` energy/virial) and from `C02` by the bitwise-verified local gather optimization (`1,387,200/1,387,200` checks). On `nstcalcenergy` steps, the stock-`β` `Coulomb (SR)` / `Coul. recip.` split is reconstructed while the total continuum Ewald sum is invariant.

---

## 3. Formal Interleaved Timing Results (`3/3` Suites, `18/18` Trials)

The `18/18` locked stock confirmation sweep ([`results/astra_sysC/public/stock.json`](results/astra_sysC/public/stock.json), following an `81`-point tuning screen) selected each release's default settings over manual flags; the fastest median was **`main default = 4,148.021 ns/day` (`416.584 µs/step`)**, fixing the `5×` target at **`20,740.105 ns/day`**. Each formal suite alternates `3 × stock` (`-ntomp 16`, default `-tunepme`) with `3 × C03` (`-ntomp 8`, `-update cpu`, opt-in `GMX5X_*`) as `S1 < C1 < S2 < C2 < S3 < C3` with zero wall-clock overlap, shared stock-built `.tpr`, **`-resetstep 20000`** on both arms (all 9 stock trials completed PME tuning at steps `9,050–10,350`, settling on `128³` / `r_c = 1.575 nm`), full `.edr`/`.xtc`/`.log`/`.cpt` output, and shortest measured window **`37.998 s ≥ 30 s`**. All 18 trials were independently recomputed to full precision by all three agents (`gpu_loop.graphs = 4`, `19,900` replays per `1M`-step `main` run).

| Stock release | Steps / trial | Stock median (`ns/day`) | `C03` median (`ns/day`) | `C03` (`µs/step`) | Paired | vs. Locked `4,148.021` | Whole process | Min cross-arm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [`main`](results/astra_sysC/public/c03p10j16-main-paired.json) *(primary)* | 1,000,000 | `4,150.469` | **`26,355.087`** | `65.566` | **`6.350×`** (`6.349906×`) | **`6.354×`** (`6.353653×`) | `6.172×` | `6.303×` |
| [`v2026.4`](results/astra_sysC/public/c03p10j16-v2026.4-paired.json) | 600,000 | `4,005.942` | **`26,363.565`** | `65.545` | **`6.581×`** (`6.581115×`) | **`6.356×`** (`6.355697×`) | `6.437×` | `6.403×` |
| [`v2025.6`](results/astra_sysC/public/c03p10j16-v2025.6-paired.json) | 600,000 | `4,091.670` | **`26,338.257`** | `65.608` | **`6.437×`** (`6.437043×`) | **`6.350×`** (`6.349596×`) | `6.337×` | `6.424×` |

- **Clocks & profiling:** `C03` ran at `2,775 MHz` / `~284 W` vs. stock `2,805 MHz` / `~199 W` (no GPU boost bias). In separate 1,000-step Nsight Systems traces ([`notes/astra_sysC_results.md`](notes/astra_sysC_results.md#where-the-gpu-time-went)), full profiled step time dropped from `426.769 µs` (`stock main`: `143.629 µs` with no active kernel, `217.057 µs` summed PME kernels, `2.02 MB/step` D2H) to `70.280 µs` (`C03`: `0.809 µs` idle, `30.108 µs` summed sparse real + reciprocal, `26.384 µs` LJ, `8.743 µs` search/prune, `1.112 B/step` D2H).

---

## 4. Short-Run Gates, `20 ns` Failures & Clean-Archive Smoke

- **Step-0 dual-reference parity ([`c03p10j16-gates.json`](results/astra_sysC/public/c03p10j16-gates.json)):**
  - **Direct PME-mesh force parity — FAILED (retained verbatim):** All-atom RMS difference vs. fixed-mesh `192³` PME is `0.009790 kJ/(mol·nm)` (limit `0.0005`); `2,207` components exceed individual limits vs. `stock-probe` (`2,206` on `v2025.6`) and `2,210` vs. `locked-default` (`2,209` on `v2025.6`).
  - **FP64 continuum Ewald oracle — PASS (all 3 releases):** Charged-site `rel_L2 = 3.883e-6–3.888e-6` vs. stock `192³` PME's `1.527e-3` (`~395×` tighter); `max_component = 0.001103 ≤ 0.010`; `Coul_tot` difference `+0.000824 kJ/mol` vs. exact shifted (`+4.628–+4.658 kJ/mol` vs. stock); neutral `rel_L2 = 1.318e-6–1.331e-6`, `0` cutoff flips (stock z-last `norm2` order matched).
  - **Supplemental FP64 initial-state scalars ([`c03p10j16-step0-scalars.json`](results/astra_sysC/public/c03p10j16-step0-scalars.json)):** **`78/78` PASS** (`26` per release; `ΔT = −0.000155 K`, `ΔP = +0.000332 bar`, `max |ΔP_ij| < 0.000824 bar`).
- **Short-run dynamics & Verlet contact gates:** `Stop-CM` `|v_cm| = 3.10e-9 nm/ps` (step 100) and `2.28e-9 nm/ps` (step 101); charged step-1 impulse velocity cosine `0.999996` (`all`); early divergence max ratio to stock-vs-stock envelope `2.254` (step 10); 5,000-step exhaustive contact audit `1,386 / 22,112,291,342` missing directed contacts (`0.06268 ppm`, `rms_force = 9.99e-4 kJ/(mol·nm)`); `25k → 26k` `-cpi -noappend` restarts passed for both stock and native checkpoints (see §7 for the `Lamb-System` seam shift).
- **Retained `20 ns` (`1M`-step) failures ([`c03p10j16-1000000-twin.json`](results/astra_sysC/public/c03p10j16-1000000-twin.json)):** Passed thermodynamics vs. default `tuned`, `tuned-twin`, and `static 192³`, but **failed** `Coul. recip.` and `conserved_drift_per_bead_ns` vs. `fixed dynamic 192³` stock (`+0.075446` vs. `−1.051241 kJ/mol/ns/bead`; `static 192³` = `+0.076268`). Also **failed** 4 cluster-size metrics (`n_agg`, `N_agg_w`, `f_max`, `tail07_N_agg_w`) vs. all 4 stock controls following a single persistent `13 + 22 → 35` micelle merger (`M13 + M22a`) at `2.2 ns`.
- **Clean-archive 4-run live smoke ([`c03p10j16-smoke.json`](results/astra_sysC/public/c03p10j16-smoke.json)):** Executed strictly from a 13-file `git archive` of `82d63260a60481fed7a395aac05abde9f7d7305e` (manifest `a5e863d53529404d1ac8104edfa94acbe614793ce0acb79df982031fa5623ef9`, no private force arrays) using the original stock and `C03` libraries (`2 ×` step 0 + `2 ×` 25,000 steps). **`ok = true`** under the dual-reference contract (`rel_l2 = 3.890e-6`, `max_component = 0.001103`, `4` graphs / `497` replays at `25k`, `|v_cm| = 9.74e-10 nm/ps`), with direct mesh-force parity again failing at `2,206` components over limit (vs. `2,207` on the earlier run).

---

## 5. `50 ns` Cohort (`8/8` Runs), Work Split & Endpoint Rescores

All eight untimed `50 ns` (`2.5M`-step) runs shared the same `main` TPR and `ld-seed = 810456` (repeat executions, not independent seeds; `251` `NONWATER` XTC frames and `101` EDR frames per run; [`c03p10j16-50ns-through-3.json`](results/astra_sysC/public/c03p10j16-50ns-through-3.json)).

| Reference | Comparison arm | Thermodynamics | Structure |
|---|---|---|---|
| `Tuned 1` / `2` / `3` | `C03 1` / `2` / `3` | **PASS (3/3)** | **PASS (3/3)** |
| `Fixed static 192³` | `C03 1` | **PASS** | **PASS** |
| `Fixed dynamic 192³` | `C03 1` | **FAIL** (`conserved_drift_per_bead_ns`) | **PASS** |
| `Fixed dynamic 192³` | `Tuned 1` | **FAIL** (`conserved_drift_per_bead_ns`) | **PASS** |
| `Fixed dynamic 192³` | `Fixed static 192³` | **FAIL** (`conserved_drift_per_bead_ns`) | **PASS** |

- **Pair 2 nuance:** `Tuned 2` underwent a persistent `18 + 22 → 40` merger at `25.8 ns` (`122` frames) while `C03 2` stayed at `14` clusters across all `251` frames, yet aggregate gates still passed (`Δn_agg = 0.494 ≤ 1.0`, `ΔN_agg_w = 1.354 ≤ 2.377`, `n_eff_stock ≈ 3.0`), confirming the need for the event-level analysis in §6.
- **Drift & unrounded checkpoint-work split ([`c03p10j16-energy-distributions.json`](results/astra_sysC/public/c03p10j16-energy-distributions.json), [`c03p10j16-checkpoint-work.json`](results/astra_sysC/public/c03p10j16-checkpoint-work.json), [`src/astra_c_work.cpp`](src/astra_c_work.cpp)):** Full-window `50 ns` conserved OLS slopes are `−1.050126` (`fixed dynamic`) vs. `+0.076706` (`static`), `+0.076431 / +0.076404 / +0.076294` (`tuned 1–3`), and `+0.075062 / +0.075209 / +0.075340 kJ/mol/ns/bead` (`C03 1–3`). Unrounded endpoint checkpoint integrals show isotropic barostat rates clustered at **`+0.06293` to `+0.06331`** across all 8 `50 ns` runs, while the thermostat rate accounts for the divergence: **`−1.113636`** (`fixed dynamic`) vs. **`+0.008958–+0.009267`** (`tuned 1–3`), **`+0.011555–+0.011703`** (`C03 1–3`), and **`+0.013229`** (`static`) (`|mismatch|` to final EDR `Conserved − Total` including final `C-rescale` update: `≤ 0.1704 kJ/mol` at `50 ns`, `≤ 0.1505` at `20 ns`).
  - *Dual-list caveat:* Both dynamic and static `192³` stock run the `8×4` GPU kernel, while `GMX_DISABLE_DYNAMICPRUNING=1` changes the pair-list setup from dual `8×4` rolling (`1.673 / 1.146 nm`) to single `8×8` (`1.673 nm`, no inner list). Disabling the dual-list path removes the cooling drift, but these controls do **not** isolate rolling pruning as a unique single cause.
- **Independent same-state endpoint rescores (all evaluated at rebuild boundaries; do not test missing pairs between rebuilds):**
  - **Charged FP64 Ewald** (locked [`src/opus_ewald_score.py`](src/opus_ewald_score.py), `31884cc3ca4d`, `ok_model = true` on `4/4` `C03` endpoints): `d_total_vs_exact_shifted` = `+0.000645` (`20 ns`), **`−6.24e-5`** (`50 ns r1`), **`−4.24e-4`** (`r2`), **`−5.47e-4 kJ/mol`** (`r3`) ([`r1`](results/astra_sysC/public/c03p10j16-2500000-charged.json), [`r2`](results/astra_sysC/public/c03p10j16-r2-2500000-charged.json), [`r3`](results/astra_sysC/public/c03p10j16-r3-2500000-charged.json)).
  - **Listed + LJ FP64** (`13/13` endpoints, [`c03p10j16-listed-endpoints.json`](results/astra_sysC/public/c03p10j16-listed-endpoints.json)): `C03` (`4` endpoints) `max |ΔLJ| = 0.191307`, `Bond = 0.000941`, `Angle = 0.001483 kJ/mol`; stock (`9` endpoints) `max |ΔLJ| = 5.808932`, `Bond = 0.002859`, `Angle = 0.001937 kJ/mol`.

---

## 6. Prospective Fusion-Event Analysis (`§6.6a/b`) & Exploratory `50 ns` Diagnostics

### 6.1 Micelle Fusion-Event Test ([`s66b_report.txt`](results/opus_sysC/s66b_final_20261218/s66b_report.txt))
During `50 ns` review, the `static 192³` control showed a 4-frame `N_clusters` dip (`47.4–48.0 ns`, frames `237–240`) ending in a simultaneous `ΔN = 0` swap (`M16 + M8` ×3 → `M19 + M22c` ×1). The locked script [`src/opus_c_events.py`](src/opus_c_events.py) (`34abbbc4...`, untouched) halted tracking without closing `open_merges`, stranding an artifactual `14`-frame fusion despite `N = 14` on frames `241–250`. **Before** `50 ns` Pairs 2 and 3 completed, addendum `§6.6b` was locked in commit `e90f0921` designating **Rule (A)** (direct `≥ 5` consecutive-frame `N_clusters` drop, with XTC identity companion) as primary and **Rule (B)** (locked script verbatim) as companion. Rule (A) matches Rule (B) on **`14/14`** clean runs (`0` unresolved); `0` fissions occurred anywhere. All `3` `50 ns` `C03` runs stayed at `14` clusters in all `753` frames (`0` contacts). `Tuned r3` had 1 single-frame contact (`43.4 ns`) and 1 right-censored contact at the final frame (`50.0 ns`, `22 + 31`). `Tuned r2`'s merger (`M18a + M22b`, `25.8 ns`, `122` frames) is the same genuine coalescence class as the `20 ns` `C03` trigger (`M13 + M22a`, `2.2 ns`, `90` frames).

| Cohort | Rule (A) Primary (stock vs. cand) | `(A)` `p` (2-sided) | `(A)` `RR` `[95% CI]` | Rule (B) Locked (stock vs. cand) | `(B)` `p` (2-sided) | `(B)` `RR` `[95% CI]` |
|---|---|---:|---|---|---:|---|
| **Primary (`tuned 3×50` vs. `C03 3×50`)** | `1 / 150` vs. `0 / 150 ns` | `1.000` | `0.00 [0, 39.0]` | `1 / 150` vs. `0 / 150 ns` | `1.000` | `0.00 [0, 39.0]` |
| Secondary (`all-50 ns stock` vs. `C03`) | `1 / 250` vs. `0 / 150 ns` | `1.000` | `0.00 [0, 65.0]` | `2 / 250` vs. `0 / 150 ns` | `0.531` | `0.00 [0, 8.87]` |
| Pooled `C03` *(incl. `20 ns` `[TRIGGER]`)* | `1 / 330` vs. `1 / 170 ns` | `1.000` | `1.94 [0.025, 152]` | `2 / 330` vs. `1 / 170 ns` | `1.000` | `0.97 [0.016, 18.6]` |
| Pooled all-cand *(+ `c01`, `c02` `20 ns`)* | `1 / 330` vs. `1 / 210 ns` | `1.000` | `1.57 [0.020, 123]` | `2 / 330` vs. `1 / 210 ns` | `1.000` | `0.79 [0.013, 15.1]` |

*Low-power caveat:* With only `1–2` events total, the confidence intervals span orders of magnitude; `p = 1.000` does **not** prove equal fusion rates.

### 6.2 Exploratory `50 ns` Ionic Watch, EDR Supplement & MSD (Not Gates)
*Calibration note:* Because all `n = 5` stock runs share one starting structure/seed and mix methods (`3 × tuned`, `fixed dynamic`, `fixed static`), and the `3` `C03` scores share the same fitted stock mean and SD, all `z`-scores below are **descriptive only** (no formal null inference). Note the scaling distinction: `z_ens` / `z_pred = (x − μ_stock) / (s_stock · √(1 + 1/5))` includes the finite-sample prediction factor (for a single iid normal draw against `n = 5`, `|z_pred| > 2` has `t(4)` two-sided tail `0.116`, whereas raw `z = (x − μ_stock) / s_stock` has `P(|z| > 2) = 0.1419` and `P(|z| > 3) = 0.0520`).

- **Ionic watch (`50 ns`, raw `z`):** `Coul_tot` (`−11,224.6 ± 40.9 kJ/mol`, `C03 r1/r2/r3`: `+0.23 / −0.73 / +0.67`), `N_coord_QCL` (`0.9255 ± 0.0090`, `−0.17 / +0.34 / −0.85`), counterion condensation `β` (`0.7393 ± 0.0034`, `−0.35 / +0.70 / −0.98`) — all `|z| < 1`.
- **EDR supplement ([`edr_supp_50ns_20261218.json`](results/opus_sysC/edr_supp_50ns_20261218.json), `198` finite `z_ens` scores; `6` `None` for `Lamb-System` where stock SD = `0`):** `21/198` have `|z_ens| > 2` and `4/198` have `|z_ens| > 3` (using raw `z`: `27/198 > 2`, `5/198 > 3`). All four `|z_ens| > 3` entries are the same off-diagonal shear-fluctuation pair: `Pres-XY|sd` (`C03 r3 = 7.944 bar`, `z_ens = −3.93`; `r2 = 7.985`, `−3.54` vs. stock `8.358 ± 0.096 bar`) and `Vir-XY|sd` (`r2 = −3.17`, `r3 = −3.07`). `C03 r1` `Pres-XY|sd` (`8.33 bar`), `XZ`/`YZ` SDs, and `20 ns` tuned stock (`7.99 bar`) are lower/comparable; this outlier and its ambiguity are retained without claiming it is ruled out.
- **MSD / apparent diffusion ([`msd_50ns_20261218.json`](results/opus_sysC/msd_50ns_20261218.json), fixed `1–10 ns` fit, `nm²/ns`):** Water (`W`) is **not measurable** (absent from `compressed-x-grps`, `nstxout = 0`). Toroidal-view-preserving NPT unwrapping passes the exact stride-2 image-count identity on `8/8` runs (max `0.2 ns` `CL⁻` jump `3.64–4.44 nm ≪ L/2 = 10.99 nm`). `CL⁻` log-log slopes are `0.823–0.852` (`1–10 ns`) and `0.634–0.821` (`10–25 ns`), so dynamics remain **subdiffusive** (apparent `D` only, no Yeh–Hummer correction):

| Apparent `D` (`nm²/ns`, `1–10 ns`) | Stock (`n = 5`, mean ± SD) | `C03 r1 / r2 / r3` | Descriptive `z_pred` | Descriptive raw `z` |
|---|---|---|---|---|
| `CL⁻`, lab frame *(primary)* | `0.2721 ± 0.0062` | `0.2798 / 0.2784 / 0.2881` | `+1.14 / +0.93 / +2.36` | `+1.25 / +1.02 / +2.58` |
| `CL⁻` minus `NONWATER` subset COM | `0.2606 ± 0.0051` | `0.2593 / 0.2559 / 0.2643` | `−0.24 / −0.84 / +0.67` | `−0.26 / −0.92 / +0.73` |
| `SURF762` COM, lab frame | `0.0682 ± 0.0063` | `0.0751 / 0.0725 / 0.0728` | `+0.99 / +0.62 / +0.66` | `+1.09 / +0.68 / +0.72` |

  - **Disclosed collective-COM watch item:** In the companion subset-COM MSD breakdown, the collective `NONWATER` subset COM apparent `D` is `0.0218 / 0.0230 / 0.0231` in `C03` vs. `0.0118 ± 0.0039 nm²/ns` in stock (`3/3` higher; first-`20 ns` intervals `0.025–0.038` vs. `0.004–0.022` are **disjoint**), and `SURF762` COM minus subset COM is `0.0532 / 0.0495 / 0.0497` vs. `0.0564 ± 0.0033` (raw `z = −0.96 / −2.08 / −2.00`). Endpoint subset-COM displacements span `1.049–3.004 nm` (`C03`) vs. `0.781–2.500 nm` (stock). By contrast, the separate `20 ns` `C03` run (which shares the same start and seed, so is not fully independent) has `0.0011 nm²/ns` (lowest of 11 runs). Note that box-wide `stopcm` on `System` cannot exclude equal-and-opposite impulses between `NONWATER` and `W` or transient drifts between `nstcomm = 100` removals, and individual displacements decompose into relative + collective + `2×` cross moment (lab-frame minus relative `CL⁻` `D` matches the collective `D` to within `0.0012 nm²/ns` across all 8 runs); this remains an open watch item for multi-seed, full-system testing.

---

## 7. Output Defect, Operational Probes & Known Gaps

### 7.1 `Lamb-System` EDR Reporting Defect (Shared by Frozen `C03` & `V70`)
Post-initial `Lamb-System` differed from `1.0` on **`340/340`** `C03` EDR frames vs. **`0/660`** stock frames ([`notes/astra_sysC_energy_diagnostics.md`](notes/astra_sysC_energy_diagnostics.md#tracking-the-thermostat-multiplier)). Root cause (two parts, both deferred post-freeze):
1. `PrecomputeNextVRescale` (`src/neon_coupling_kernels.cuh`) caches `state->lambda[g]` at `s % 10 == 0` for `s + 1` and never resets it to `1.0f` after `f.doTC` executes (`s ≡ 1 mod 10`). At pre-update snapshots, `syncCouplingStateToGromacs` (`src/neon_energy_replay.hpp`) writes `1.0` when `precomputedTcForStep == saved` (opposite-sign bug on `s ≡ 1 mod 10` final steps) and otherwise copies the stale cached multiplier (e.g., `λ(19,991)` at a `20,000`-step snapshot).
2. `RawEnergySample` has no `lambda` field, and `replayRawEnergySamples` never writes `ekind->tcstat[g].lambda`, latching it until the next snapshot.

- **Upstream & dynamics wording:** In upstream GROMACS `05a553da8a`, `NPT_energy` and `energyVrescale` read only `baros_integral` and `therm_integral` (not `lambda`), and **`ekinstate_t` (`mdtypes/state.h:175–193`, `fileio/checkpoint.cpp:1459ff`) stores no V-rescale `λ`** (only unrelated Nose–Hoover scaling fields; only output-only EDR history sums in a checkpoint can carry stale `λ`, accounting for the `−0.000435233116` shift across the `25,000`-step restart seam). Across `src/`, every GPU velocity-scaling read of `state->lambda` is compile-time-gated by `f.doTC`, and the unrounded step-1 reconstruction ([`c03p10j16-step1-lambda.json`](results/astra_sysC/public/c03p10j16-step1-lambda.json)) confirms `C03` inferred `λ(1) = 0.9993830323219299` (KE error `+0.019` vs. `+204.812 kJ/mol` with `λ = 1`) while reporting `1.0` at step 1 and `0.99938303` at step 5. Strictly stated, this is **code reading plus one-step evidence** — not certification of all later steps.

### 7.2 Six Operational Contract Probes ([`c03p10j16-operational.json`](results/astra_sysC/public/c03p10j16-operational.json))
1. **Default `-append` (`C03` `step = 25,000` `.cpt`, scratch copies):** Exit `1` (refused), **after truncating `md.edr` (`1,680 → 1,140 B`, exact prefix) and rewriting `md.log` (`24,102 → 26,438 B`, `20,754 B` shared prefix)** (`md.gro`/`md.xtc` unchanged). Original files untouched.
2. **Off-boundary restart (`C03` `step = 100` `.cpt`, `-noappend`):** Exit `1` (refused; requires `init_step % nstenergy == 0`).
3. **`-maxh 0.0005` (`100k` requested):** Exit `0`, stopped cleanly at **`step = 27,200`** — off the `25,000`-step `nstenergy` schedule, so not resumable by `C03`.
4. **Cross-engine resume (`stock` `50465506` `step = 25,000` `.cpt` → `C03` `-noappend`):** Exit `0`, reached `26,000`, box agreement `1.81e-13 nm`, `|v_cm| = 7.69e-10 nm/ps`; seam jumps (first new minus last old) `+6.0` Potential, `+5.75` Conserved/Total, `+4.6113` `Coul. recip.`, `−0.03125` KE, `−0.01077 bar` Pressure.
5. **Two ranks + `-update gpu` (`-ntmpi 2 -update gpu`):** Exit `1` (refused; combined probe does not separate the two flags; the `"maximum allowed"` log text refers to cell counts / interaction distances, not wall time).
6. **Compressed box guard (`0.932×` scratch GRO, unmodified velocities, `-resetstep 2`):** Exit `1`, `unsafe_epoch = true`, `ewald_range_bit = true`, `force = 65536`, `3` pressure warnings, `list = 0`, `rng_misses = 0` (combined stress; does not isolate the range guard alone).

### 7.3 Ewald Envelope & Deferred Post-Freeze Gaps
- **Offline Ewald `(L, M, q)` envelope ([`src/opus_ewald_envelope.py`](src/opus_ewald_envelope.py)):** Across 10 FP64 fixtures (`L = 12–40 nm`, `M = 200–3,000`, micelle, dipolar with exclusions, slab), `F rel_rms = 2.3e-7–3.9e-6`, `rel_max ≤ 1.05e-5`. Cubic boxes yield `K_half = 1,300` independent of `L`. Fail-closed box aspect limits: long `x`/`y > ~3.98`, long `z > ~3.85`, wide slab `Lx = Ly > ~2.0 Lz` (generic error message `"Failed to allocate sparse electrostatics plan"`). System C has no excluded charged pairs, so none of the `C03` MD runs exercised the exclusion correction. A standalone synthetic `C01` GPU test (`sm_89`, `m = 6` charges, `nexcl = 4` directed CSR entries / 2 under-cutoff excluded pairs, `10 nm` box, full step, `splitJ = 4`; private receipt SHA-256 `07fd952742bf...`) passed total electrostatic energy, force, and virial checks against FP64 (`|ΔE| = 3.377e-6`, `max |ΔF| = 1.881e-5`, `max |ΔV| = 3.500e-6`, `0` failures) on the kernel template and `nExcl > 0` launch block that are byte-identical between `C01` and `C03` (`fa132580` vs. `264a77ed`). Because that test checked only summed `pG[1] + pG[6]` without a TPR, plain-step mode, or the far branch, independent verification of separate SR/recip energy-split placement and a full end-to-end `C03` MD run with a charged-exclusion topology remain open.
- **Deferred next-patch (`V71` / `C04`) scope:** (1) move `-append` / restart validation ahead of `mdoutf_init` so refused launches cannot touch `md.log`/`md.edr`; (2) support safe `-append` and arbitrary `nstlist`-boundary `-cpi` restarts (incl. `-maxh` stops and `V70`); (3) record `lambda[g]` in `RawEnergySample`, replay it in `replayRawEnergySamples`, and fix `syncCouplingStateToGromacs`; (4) replace hardcoded `-arch=sm_89` with `CMAKE_CUDA_ARCHITECTURES` and validate across Ampere/Hopper/Blackwell; (5) verify separate SR/recip charged-exclusion split placement and run end-to-end `C03` MD on a charged-exclusion topology, diverse PME topologies, and multiple independent seeds (incl. the `NONWATER` COM watch item).

---

## 8. Offline Verification Commands (No GPU Required)

**Zero-dependency checks (Python 3.10+ standard library only):**
```bash
python3 -I -B -S src/astra_c_public_check.py --through cohort
python3 -I -B -S src/astra_c_diag_check.py
python3 -B -I -S src/astra_public_check.py
```

**Full unit-test suite (requires Python 3.10+, NumPy, SciPy, a C compiler, GNU `tar`, and `zstd`):**
```bash
python3 -B -m unittest discover -s src/tests
```

*(In a clean Git checkout without the private raw archives, full-fixture tests skip explicitly while verifying every published manifest member and exclusion set. Raw trajectories, force arrays, logs, Nsight SQLite traces, and compiled binaries are archived off-repo across 13 verified `.tar.zst` volumes with independent SHA-256 verification, full streaming member audit [`7,806` unique members, `275` run/operational objects against `2,743` bound files, `0` mismatches], and independent non-GROMACS XTC re-decode via MDAnalysis `2.10.0` reproducing all `13` trajectories [`2,513` frames] and `266` structure checks including all `16` `20 ns` `C03` failures; does not check `.cpt` velocities. To re-run the non-GROMACS XTC check directly from `01_source_01` + `03_ensembles_01` in a clean checkout [requires Python 3.10+, NumPy, SciPy, MDAnalysis 2.10, and `zstd`], run `python3 -B src/astra_c_xtc_replay.py --archive "$ARCHIVE" --scratch "$SCRATCH"`. See [`notes/astra_sysC_results.md`](notes/astra_sysC_results.md#from-the-original-private-archive) for full raw archive replay instructions.)*
