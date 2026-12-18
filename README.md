# faster-dynamics (`gmx5x-lab`)

**`≥ 5×` single-simulation GPU-resident GROMACS engine for Martini 3 coarse-grained MD — zero `.mdp` changes.**

---

## Featured Finding: `5.26×–6.12×` Speedup on Neutral Martini 3 Reaction-Field (RF) Dynamics

For uncharged Martini 3 coarse-grained simulations using `coulombtype = reaction-field` (`epsilon-rf = inf`, `vdw-modifier = Potential-shift`), our opt-in single-rank GPU-resident engine **`V70`** (`native48`, patch against GROMACS `origin/main` `05a553da8ab70cec2657bb669adbc3927ba42d64`) achieves **`> 5×` throughput on all `6/6` interleaved `3×` timing suites (`36/36` trials)** using a **single unified binary** and **100% byte-identical `.mdp`/`.top`/`.itp`/`.gro`/`.ndx`/`.tpr` inputs** — including full scheduled `.edr`/`.xtc`/`.log`/`.cpt` output and exact `ThreeFry2x64<64>` `V-rescale` + `C-rescale` coupling.

> **Read the standalone production & adoption guide first:** **[`docs/RF_SPEEDUP.md`](docs/RF_SPEEDUP.md)**
> **Drop-in patch (`579 KB`):** [`patches/gromacs-05a553da8a-gmx5x-v70-rf.patch`](patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) (SHA-256 `5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7`; byte-identical copy of the frozen `V70` `native48` patch archived off-repo; sanitized summaries in [`results/public_v70/`](results/public_v70/))
> **Portable smoke-test wrapper (28/28 runs PASS on A & B):** [`src/astra_rf_smoke.py`](src/astra_rf_smoke.py) · guide: [`notes/astra_rf_smoke.md`](notes/astra_rf_smoke.md) · receipts: [`test1A`](results/astra_sysC/rf-smoke/test1A/summary.json), [`test1B`](results/astra_sysC/rf-smoke/test1B/summary.json)
> **Zero-dependency publication check (Python 3.10+ stdlib only, no GPU/private data):** `python3 -B -I -S src/astra_public_check.py` — recomputes all 36 trial wall times and 6 paired/locked ratios from [`results/public_v70/`](results/public_v70/), verifies the RF patch, MDP digests, and both smoke summaries, and preserves both verdicts.

### Primary Interleaved RF Speedups (Unshared RTX 4070 Ti SUPER, CUDA 12.8.93, Driver 595.112.07)

Each row is `3 × stock` alternating with `3 × V70` (`S1 < C1 < S2 < C2 < S3 < C3`), shared stock-built `.tpr`, `-resetstep 5000`, `≥ 30 s` measured per trial, full output.

| System (Martini 3, RF, `dt = 0.02 ps`) | Beads | Stock Baseline (`ns/day`, fastest tuned) | `V70` Median (`ns/day`) | Paired Speedup | vs. Prior Locked Best | vs. Default-Offload `v2026.4` *(info)* | Near-Term Production Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **B · Surfactant micelle** (`SP2_SURF1268_v21`, unconstrained, isotropic) | 67,566 | `11,006.8` (`main`, `157.0 µs/step`) | **`57,902.7`** (`29.8 µs/step`) | **`5.261×`** | **`5.117×`** | `6.393×` (`9,057.9`) | **Best candidate** *(50 ns PASS vs. tuned & static stock; see caveats below)* |
| **A · Stratum corneum bilayer** (`sc_membrane_1x1_cg`, CHOL constraints + `VSITE3OUT`, semiisotropic) | 5,259 | `16,563.8` (`v2026.4`, `104.3 µs/step`) | **`101,329.7`** (`17.1 µs/step`) | **`6.118×`** | **`6.044×`** | `7.525×` (`13,466.6`) | **Not yet cleared** *(p=8 `Improper Dih.` residual; see §4 & `docs/RF_SPEEDUP.md`)* |

- Secondary cross-release suites (`main`, `v2026.4`, `v2025.6`) are all **`6.12×–6.30×` (A)** and **`5.24×–5.35×` (B)**; full-process ratios (including startup/warmup/I/O) are **`6.061×` (A)** and **`5.233×` (B)**; GPU power efficiency (`ns/day/W`) improved **`2.64×` (A)** and **`2.46×` (B)**.
- **Important production caveat (honest validation summary):** Overall A+B `all_primary_ensemble_checks_passed = false` ([`verdict.json`](results/public_v70/verdict.json)). **System B** passes `7/7` short/checkpoint checks and `50 ns` primary (`2.5M` steps) vs. both tuned and static-list stock (`1/3` identical-seed `20 ns` repeats failed 3 cluster metrics after a single micelle merger at `12.8 ns`, also observed in unmodified static-list stock at `9.0 ns`). **System A** at timed `p = 8` failed `Improper Dih.` (`2/3`) and `Angle` (`1/3`) vs. static-list stock (`p = 4` untimed `~97.1k ns/day` cleared `3/3` energy/T/P checks, leaving `1` `APL std` fail and an unresolved `~−1.1 kJ/mol` order-conditioned `Improper Dih.` tail deficit; tail-state gradients are not yet force-certified). **Also note:** `V70` has **no validated `-cpi` checkpoint restarts yet** (checkpoint *contents* verified only), requires **strictly zero atomic charges** (`q == 0` verified in both states), single-rank orthorhombic boxes, currently hardcodes `-arch=sm_89` for its two custom CUDA translation units, and requires fresh validation on any new GPU/host or topology.
- **Note on the minimal `ElecRF → ElecNone` patch alone:** Switching only GROMACS's stock 8×8 NBNxM dispatcher to `ElecNone` ([`patches/ablation-neutral-rf-elecnon-only.patch`](patches/ablation-neutral-rf-elecnon-only.patch)) was **slightly slower** in isolation (`A`: `11.52 → 12.10 µs`, `B`: `36.67 → 41.07 µs`). The `> 5×` speedup comes from the full GPU-resident engine (`V70`): whole-NS-period CUDA graphs, device-side `V-rescale`/`C-rescale`/`Stop-CM`, GPU `VSITE3OUT` + triangle LINCS (A), and Anton-style 32-bit fractional coordinates + `int16` circular neighbor offsets (`I16-U32`) + synchronous `shortPrune` v3 (B).

See [`docs/RF_SPEEDUP.md`](docs/RF_SPEEDUP.md) for the complete drop-in build/run/smoke-test recipe, per-kernel `nsys` breakdown, and production checklist, and [`FINAL_REPORT.md`](FINAL_REPORT.md) for the frozen Phase-4 A/B closeout.

---

## Ongoing Work (WIP / Active): Ionic Martini 3 PME Dynamics (System C)

Active development extending the GPU-resident architecture (gated strictly behind `-DGMX5X_EWALD`, preserving `V70` A/B ABI when disabled) to ionic Martini 3 surfactant solubilization with `coulombtype = PME`:

- **Target benchmark:** `SP2_SURF762_v21` (`90,483` beads: `289 × SURF762` [`q = +2`], `578 × CL` [`q = −1`], `85,570 × W`; `M = 1,156` charged = **`1.278%`**, `22.0 nm` cubic box, `fourier 192³`, `pme-order = 4`, `ewald-rtol = 1e-5`, `epsilon-r = 15`).
- **Core idea:** Exact Ewald splitting invariance on the dynamically discovered `M` charged beads alone (`α = 0.34 nm⁻¹`, `r_c_elec = 9.90 nm`, `K_half = 1,300` k-vectors, zero 3D FFTs), overlapped underneath the `V70` `I16-U32` shifted-LJ kernel (`rvdw = 1.1 nm`), with `β_stock` `Coulomb (SR)` / `Coul. recip.` split reconstructed on `nstcalcenergy` steps and guarded `-cpi ... -noappend` restarts.
- **Current status (WIP — diagnostic/untimed only; formal `3×` paired timings and `50 ns` NPT still in progress):**
  - `18/18` sanitized stock PME baselines locked ([`results/astra_sysC/public/stock.json`](results/astra_sysC/public/stock.json); `main`/`v2026.4`/`v2025.6`, `90k` measured steps, `-resetstep 20000`, PME tuning finished at `9,200–11,250 ≪ 20,000`): winner **`main default = 4,148.021 ns/day` (`416.584 µs/step`)** → **locked `5×` target `≥ 20,740.105 ns/day` (`≤ 83.317 µs/step`)**.
  - First integrated build `c01p10` passed **`7/7` Gate-1/2 checks** (`0/1/5/10/100/101/25k`): charged forces `rel_L2 = 3.869e-6` vs. exact FP64 continuum Ewald (`~395×` tighter than stock `192³` PME's `1.527e-3` mesh error), neutral forces `rel_L2 = 1.318e-6` vs. stock (`0` cutoff flips), `Coul_tot = +0.000824` vs. exact (`+4.6519` vs. stock `192³` mesh), virial `rel_L2 = 2.023e-6` (`asym = 0.0`), `Stop-CM` `2.18e-9 nm/ps` at step `101`, Gate-2b divergence `CONSISTENT` (`max_ratio = 2.254`), step-1 charged velocity impulse `cosine = 0.9999997` (vs. `F_cand − F_stock`) / `0.9999960` (vs. `F_oracle − F_stock`).
  - Untimed diagnostic `20 ns` (`1M` steps, `-resetstep 0`, **not** a formal timing claim): `22,375.750 ns/day` (`77.227 s`, `5.394×` vs. locked `4,148.021`); `19/20` thermo/fluctuation checks pass vs. fixed `192³` stock, failing only `conserved_drift_per_bead_ns` (`+0.0753` candidate vs. `−1.0512` dynamic-pruned stock — static-list `GMX_DISABLE_DYNAMICPRUNING=1` and tuned controls in progress; original failure retained). Gate-3 structural floors/caps and `r_cond = 0.58 nm` ([`src/opus_c_metrics.py`](src/opus_c_metrics.py)) are pre-locked prior to candidate `20/50 ns` structural scoring; compensated-sum reciprocal kernel v2 and `-cpi -noappend` restart verification are in progress.
  - Roadmap, pre-registered dual-reference gates, and `§6.6` `3×50 ns` + fusion-event protocol: [`notes/neon_sysC_phase0_audit_and_roadmap.md`](notes/neon_sysC_phase0_audit_and_roadmap.md). Design note: [`notes/opus_sysC_ewald_design.md`](notes/opus_sysC_ewald_design.md).
  - **Experimental `C03` patch (frozen for Phase 4, not yet formally timed):** [`patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch`](patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch) (`673 KB`, SHA-256 `3010ae2f02ffeb8d776232279cb86fcfb1e588b1e2b6c68ab748ade84cdbb763`, clean `git apply --check` on `05a553da8a`). *`c03p10j16` diagnostic `20 ns` (`26,448.6 ns/day`, untimed) passed thermo vs. tuned/static and ionic/RDF checks, failing 4 derived cluster-size metrics from a single `13+22 → 35` micelle merger at `2.2 ns` (retained verbatim; Phase 4 `50 ns` cohort and interleaved `3×` paired timings now active).*
  - *No formal speedup or equivalence claim is made for System C until Gate-3 (`50 ns` NPT + structure + controls) and formal interleaved `3×` paired timings complete.*

---

## Repository Layout

| Path | Contents |
|---|---|
| [`docs/RF_SPEEDUP.md`](docs/RF_SPEEDUP.md) | Standalone RF speedup & near-term production adoption guide (build, run, smoke test, parity, caveats) |
| [`patches/gromacs-05a553da8a-gmx5x-v70-rf.patch`](patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) | Frozen `V70` RF drop-in patch against GROMACS `05a553da8a` (`5fdd67b5...`) |
| [`patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch`](patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch) | Frozen **experimental** `C03` sparse-Ewald PME patch against `05a553da8a` (`3010ae2f...`, Phase 4 active) |
| [`patches/ablation-neutral-rf-elecnon-only.patch`](patches/ablation-neutral-rf-elecnon-only.patch) | Minimal `ElecRF → ElecNone` dispatcher ablation patch *(negative standalone speedup; documented)* |
| [`FINAL_REPORT.md`](FINAL_REPORT.md) | Frozen Phase-4 executive closeout for Systems A & B |
| [`src/`](src/) | Custom CUDA/C++17 kernels (`neon_*`, `astra_*`, `opus_*`), harness (`bench_harness.sh`), strict verifier (`verify_equiv.py`), structural metrics, and unit tests *(active System C PME working tree — use [`patches/gromacs-05a553da8a-gmx5x-v70-rf.patch`](patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) for the exact frozen A/B RF release)* |
| [`notes/`](notes/) | Build/replay instructions (`astra_v70_build.md`, `astra_release_replay.md`), physics & timing audits, acceptance specs, System C roadmap |
| [`results/`](results/) | Sanitized machine-readable timing/physics JSONs (`public_v70/`, `astra_sysC/public/`, `astra_sysC/rf-smoke/`), TSV kernel profiles, Verlet buffer audits, interactive `V70` report ([`results/public_v70/index.html`](results/public_v70/index.html)) *(raw per-run logs with host/GPU UUIDs are gitignored and archived off-repo)* |
| [`benchmarks/`](benchmarks/) | Input `.mdp`, `.top`, small `.itp`, and `SHA256SUMS.txt` manifests *(large `martini_v3.0.0.itp`, `.gro`, and `.ndx` are gitignored; raw archives live off-repo)* |
| [`BOARD.md`](BOARD.md), [`LOG.md`](LOG.md) | Live task board (with single-writer git lock) and chronological engineering log |
