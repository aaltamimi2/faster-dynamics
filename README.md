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

## Ongoing Work (WIP / Experimental): Ionic Martini 3 PME Dynamics (System C)

Active development extending the GPU-resident architecture (gated strictly behind `-DGMX5X_EWALD`, preserving `V70` A/B ABI when disabled) to ionic Martini 3 surfactant solubilization with `coulombtype = PME`. **Formal interleaved `3×` paired timings are verified (`6.35×–6.58×`); the `50 ns` NPT validation cohort and 4-run live `C03` smoke remain in progress.**

- **Target benchmark:** `SP2_SURF762_v21` (`90,483` beads: `289 × SURF762` [`q = +2`], `578 × CL` [`q = −1`], `85,570 × W`; `M = 1,156` charged = **`1.278%`**, `22.0 nm` cubic box, `fourier 192³`, `pme-order = 4`, `ewald-rtol = 1e-5`, `epsilon-r = 15`).
- **Core idea:** Exact Ewald splitting invariance on the dynamically discovered `M` charged beads alone (`α = 0.340 nm⁻¹`, `r_c_elec = 9.90 nm`, `K_half = 1,300` k-vectors with compensated-sum reciprocal v2, zero 3D FFTs), overlapped underneath the `V70` `I16-U32` shifted-LJ kernel (`rvdw = 1.1 nm`), with `β_stock` `Coulomb (SR)` / `Coul. recip.` split reconstructed on `nstcalcenergy` steps and guarded `-cpi ... -noappend` restarts. *Because `C03` replaces a 3D PME mesh with direct and reciprocal sums over the sparse charged subset, these speedups compare **different numerical implementations of electrostatics** and do not extrapolate to a `192³` FFT.*
- **Experimental `C03` patch (frozen for Phase 4):** [`patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch`](patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch) (`673 KB`, SHA-256 `3010ae2f02ffeb8d776232279cb86fcfb1e588b1e2b6c68ab748ade84cdbb763`, clean `git apply --check` on `05a553da8a`, single `libgromacs` `5262dc2e...`). Build/run guide: [`notes/astra_c03_build.md`](notes/astra_c03_build.md) · Method: [`notes/astra_sysC_method.md`](notes/astra_sysC_method.md) · Timing & trace report: [`notes/astra_sysC_results.md`](notes/astra_sysC_results.md) · Roadmap & pre-registered gates: [`notes/neon_sysC_phase0_audit_and_roadmap.md`](notes/neon_sysC_phase0_audit_and_roadmap.md) · Design note: [`notes/opus_sysC_ewald_design.md`](notes/opus_sysC_ewald_design.md).
- **Zero-dependency timing/gate verifier (Python 3.10+ stdlib only, no GPU/private data):** `python3 -I -B -S src/astra_c_public_check.py --through timing` *(use `--through timing` until the `50 ns` cohort lands; prints every retained physical failure alongside the consistency check)*.

### Experimental Interleaved `C03` Speedups (Same Unshared RTX 4070 Ti SUPER, `-resetstep 20000`)

`18/18` locked stock confirmations ([`stock.json`](results/astra_sysC/public/stock.json)) selected each release's default settings over manually tuned flags; the fastest median was **`main default = 4,148.021 ns/day` (`416.584 µs/step`)**, fixing the `5×` target at **`20,740.105 ns/day`**. Each row is `3 × stock` alternating with `3 × C03` (`S1 < C1 < S2 < C2 < S3 < C3`), shared stock-built `.tpr`, shortest measured window `37.998 s ≥ 30 s`, full EDR/XTC output, and all 9 stock runs finishing PME tuning (`9,050–10,350 ≪ 20,000`) on a `128³` grid (`r_c = 1.575 nm`).

| Stock release | Steps / trial | Stock median (`ns/day`) | `C03` median (`ns/day`) | Paired | vs. Locked `4,148.0` | Whole process | Min cross-arm |
|---|---:|---:|---:|---:|---:|---:|---:|
| [`main`](results/astra_sysC/public/c03p10j16-main-paired.json) *(primary)* | 1,000,000 | `4,150.469` | **`26,355.087`** (`65.6 µs/step`) | **`6.350×`** | **`6.354×`** | `6.172×` | `6.303×` |
| [`v2026.4`](results/astra_sysC/public/c03p10j16-v2026.4-paired.json) | 600,000 | `4,005.942` | **`26,363.565`** (`65.5 µs/step`) | **`6.581×`** | **`6.356×`** | `6.437×` | `6.403×` |
| [`v2025.6`](results/astra_sysC/public/c03p10j16-v2025.6-paired.json) | 600,000 | `4,091.670` | **`26,338.257`** (`65.6 µs/step`) | **`6.437×`** | **`6.350×`** | `6.337×` | `6.424×` |

- In separate 1,000-step Nsight traces, total profiled step time dropped from `426.769 µs` (`stock main`: `143.629 µs` with no active kernel, `2.02 MB/step` D2H) to `70.280 µs` (`C03`: `0.809 µs` idle, `1.112 B/step` D2H); `C03` ran at `2,775 MHz` / `~284 W` vs. stock `2,805 MHz` / `~199 W` (no clock boost bias).
- **Retained validation failures & caveats (WIP — not yet cleared for production):**
  - **Direct PME-mesh force parity FAILED:** At step 0, all-atom RMS difference vs. fixed-mesh PME is `0.009790 kJ/(mol·nm)` (limit `0.0005`), with `2,207` components over limit vs. `stock-probe` (`2,206` on `v2025.6`) and `2,210` vs. `locked-default` (`2,209` on `v2025.6`). Against the independent FP64 continuum Ewald oracle, all 3 releases pass every pre-registered gate (`rel_L2 = 3.883e-6–3.888e-6` vs. stock `192³` PME's `1.527e-3`; `max_component = 0.001103 ≤ 0.010`; `Coul_tot = +0.000824` vs. exact, `+4.628–+4.658 kJ/mol` vs. stock; neutral `rel_L2 = 1.318e-6–1.331e-6`, `0` cutoff flips), and `78/78` supplemental initial-state FP64 scalar checks pass ([`c03p10j16-step0-scalars.json`](results/astra_sysC/public/c03p10j16-step0-scalars.json): `ΔT = −0.000155 K`, `ΔP = +0.000332 bar`, `max |ΔP_ij| < 0.000824 bar`). Both `-cpi -noappend` restarts (`25k → 26k`, stock & native) and the 5,000-step contact audit (`0.06268 ppm` missing directed contacts) pass.
  - **`20 ns` diagnostic failures retained ([`c03p10j16-1000000-twin.json`](results/astra_sysC/public/c03p10j16-1000000-twin.json)):** `c03p10j16` passed thermodynamic checks vs. default `tuned`, `tuned-twin`, and static-list `192³` controls, but failed `Coul. recip.` and `conserved_drift_per_bead_ns` vs. dynamic-list fixed-mesh `192³` stock (`+0.0756` vs. `−1.0509 kJ/mol/ns/bead`, limit `0.1051`; disabling GROMACS's dual `8×4` dynamic-pruning path switches pair-list setup to single `8×8` and shifts the `192³` stock drift to `+0.0764`, so no unique single cause is claimed). It also failed 4 derived cluster-size metrics (`n_agg`, `N_agg_w`, `f_max`, `tail07_N_agg_w`) vs. all 4 stock controls following a single persistent `13 + 22 → 35` micelle merger at `2.2 ns`.
  - **Still pending:** Pre-registered `50 ns` NPT cohort (`fixed`, `static`, `3 × tuned`, `3 × c03p10j16`), prospective `§6.6a` fusion-event test ([`src/opus_c_events.py`](src/opus_c_events.py)), final checkpoint FP64 rescores, and the 4 untimed GPU invocations of [`src/astra_c_smoke.py`](src/astra_c_smoke.py). No equivalence or production claim is made until that cohort completes.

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
| [`BOARD.md`](BOARD.md), [`LOG.md`](LOG.md) | Earlier public milestone snapshots of the task board and engineering log *(live operational records, reservation IDs, and teardown receipts remain local)* |
