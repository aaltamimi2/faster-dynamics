# Faster Dynamics for GROMACS

Two CUDA patches change how GROMACS advances a Martini 3 simulation. **V70** keeps the reaction-field (RF) step on the GPU for neutral systems. **C03** uses direct Ewald sums for a system with few charged beads.

<picture>
  <source media="(max-width: 660px)" srcset="docs/figures/workloads-narrow.png">
  <img src="docs/figures/workloads.png" alt="Speedups against the locked stock baselines on one RTX 4070 Ti SUPER. A, membrane, 6.044×. B, neutral micelles, 5.117×. C, ionic micelles with sparse Ewald, 6.354×.">
</picture>

*Speedup vs. the fastest stock baseline locked before testing. C03 is experimental. Drawings omit water.*

| System | Paired gain | Patched | Paired stock | Locked stock | Stock build |
|---|---:|---:|---:|---:|---|
| [A · Membrane](results/public_v70/timing_A_v2026.4.json) | **6.118×** | 101,330 | 16,564 | 16,765 | v2026.4 |
| [B · Neutral micelles](results/public_v70/timing_B_main.json) | **5.261×** | 57,903 | 11,007 | 11,315 | main |
| [C · Ionic micelles](results/astra_sysC/public/c03p10j16-main-paired.json) | **6.350×** | 26,355 | 4,150 | 4,148 | main |

Rates are median **ns/day** on one RTX 4070 Ti SUPER (`sm_89`), rounded here. For each paired comparison we alternated three stock and three patched runs on the same GPU, using the same stock-built `.tpr`, byte-identical `.mdp` and full scheduled output. Ratios use unrounded rates. **All three exceeded 5×. Some physics checks failed.**

[RF walkthrough](docs/RF_CHANGES_EXPLAINED.md) · [RF validation](FINAL_REPORT.md) · [C03 validation](FINAL_REPORT_SYSC.md) · [Verify the results](#verify-the-results)

> [!WARNING]
> **Start in an empty directory and keep prior outputs isolated when using frozen V70 or C03.** V70 refuses `-cpi`. C03 accepts restart only with `-noappend` on an `nstenergy` boundary. In a disposable test, C03 truncated `md.edr` and rewrote `md.log` **before** rejecting an append request. Both patches can write stale `Lamb-*` thermostat values on non-coupling frames. [Operational tests](results/astra_sysC/public/c03p10j16-operational.json)

**2026-12-18 erratum (`subcell(t)` 1-ULP boundary bug) and `V71.3` RF release.** Frozen **V70**, **C03**, and interim `V71.1`/`V71.2` share an IEEE round-to-nearest rounding defect in `subcell(t)` (`astra_device_list.cu`): when a bead sits 1 FP32 ULP below box length `L` and `y * (1/L) == 1.0f` (`522,301 / 8,388,607` = `6.23%` of significands in `(1, 2)`, i.e. box edges in `[6.2483, 8)`, `[12.4966, 16)`, `[24.9933, 32)` nm without `-use_fast_math`), the key wraps to subcell `0`. Only the `uniformStrips` path (`N >= 32,768`, `cellsPerRlist == 2`) can lose pairs from this; `cellDimension` also lacked a `max(1e-4 nm, L * 2^-19)` margin against opposite rounding near integer grid transitions. **None of the three published benchmark systems dropped seam pairs:** **A** (`5,259` beads) runs `findFour` (so V70 A's drift and improper residual have a different cause), **B** stayed in `[19.788, 20.322] nm`, and **C** stayed in `[21.98647, 22.01384] nm` (both outside the affected bands). Other boxes in those bands (such as a `32,768`-bead water box at `15.834 nm`, where `V71.2` missed 438 directed entries for bead 23523 at step 4100) are affected. Frozen `V70` and `C03` remain unchanged for reproducibility. For neutral RF runs, prefer **[V71.3](patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch)** (adds any-point `-cpi`/preemption resume with `-append`/`-noappend` and zero truncation/creation on refusal, fixes `Lamb-*`, and repairs both boundary defects; [seam and release verification](notes/astra_v713_seam.md), [RTX 4080 SUPER timing & FP64 short-run controls](notes/astra_s2_rfada01.md); long-run validation of `V71.3` is ongoing). Keep `-use_fast_math` disabled (`src/opus_seam_fastmath.py`, requires NumPy, shows RN+1 ULP would expose 64% of B and 81% of C boxes). `C03` (PME) remains unpatched pending a future `C04`.

**2026-12-18 update (`V72D` System A `10×` RF timing milestone & ongoing `V71.3` validation).** On an RTX 4080 SUPER + Ryzen 9 5950X (`sm_89`), the experimental **`V72D` `p9 tri-early`** RF build (hoisting stage-1/2 global loads and precomputing `invDt` in [neon_bonded_v72d.cuh](src/neon_bonded_v72d.cuh) atop the `V72` hybrid coupling/sort pipeline; `168/168` bitwise parity; `tri-defer` disabled after regressing) achieved a **median paired speedup of `11.005×`** (`11.00466337×`, range `10.743–11.068×`, `3/3` pairs `≥ 10×`, `161,055` vs. `14,642 ns/day`, `3.2M` steps / `64 ns` with `-resetstep 5000`, min measured wall `34.264 s ≥ 30 s`, byte-identical `.mdp`/`.tpr`) over tuned stock `v2026.4` on **System A**. On separate diagnostics over those shared-TPR timing legs, all structural (`0` failures) and checkpoint (`6/6`) checks passed, **while thermodynamic equivalence against dynamic-pruned stock failed** (`59/72`: `Temperature`, `T-SC_LIPID`, `T-W`, and `conserved_drift_per_bead_ns` `−1.71 → +1.19 kJ mol⁻¹ bead⁻¹ ns⁻¹` on `3/3`, plus pair 2 `APL std`). A single reused supplemental `64 ns` **static-pruned** (`GMX_DISABLE_DYNAMICPRUNING=1`) `v2026.4` control passed **`71/72` thermal and `30/30` structural checks** against `V72D` (sole fail: `C3 Box-Z`, `0.048234 > 0.047035 nm`) versus **`58/72` thermal and `30/30` structural** against dynamic-pruned stock (correlated errors, no equivalence/timing claim, all failures retained verbatim). The unified `V72D` patch (`b592c9ff…`) is archived off-repo (`102.2 MB`, `7/7` readback verified) and **held out of `patches/`** (superseded by the published `V72D-slim` patch below). On **System B**, offline design ([notes/opus_p3_lb3_design.md](notes/opus_p3_lb3_design.md)) projects `6.21–6.33×` for `L-B3` (full-board ceiling `6.5–7.3×`, since nonbonded work alone consumes `93%` of the `10×` budget). Separately, extended **`V71.3` validation** (`511`-run plan on an RTX 4070 Ti SUPER + Ryzen 9 9900X) is underway (`40` done, `0` failed): all `11/11` `V71.3` runs so far—including `3/3` full `1 µs` (`50M`-step) runs (`A p8` `98,272`, `A p4` `94,211`, `B p10` `57,307 ns/day`, exact frames, `-append` seams at `500 ns` on `A p8` and `B p10`, and `5a/5b` seam checks passing `4/4`)—plus both System A stock `1 µs` controls (`26,934` tuned / `27,515 ns/day` static) and System B tuned stock `1 µs` (`11,264 ns/day`, exact frames, `0` warnings) have completed cleanly; System B static stock `1 µs`, remaining water/solvent suites, and formal locked scoring are pending.

**2026-12-18 release ([V72D-slim](patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch) — experimental System A `10×` RF patch, thermal & compiler-resource caveats).** Drops the dead `tri-defer` path from `V72D`, retains the frozen `V72B2` hybrid coupling header ([neon_coupling_kernels_v72b2.cuh](src/neon_coupling_kernels_v72b2.cuh)), adds [opus_bonded_v72d_slim.cuh](src/opus_bonded_v72d_slim.cuh) with a pre-capture bitwise `invDt` check, and keeps `refreshV` load hoisting disabled (`p9 tri-early`, after `20 × 150k` paired screens missed the pre-registered `−0.030 µs/step` threshold at `p9`: `−0.029534 µs/step`; `p8`: `−0.063970 µs/step`). Qualification passed `168/168` bitwise parity, `70/70` short gates, `3/3` refusals, and `12/12` restarts, and on the same RTX 4080 SUPER + Ryzen 9 5950X (`sm_89`) **`V72D-slim` `p9 tri-early` achieved `10.892×` median paired speedup** (`10.89214603×`, range `10.833–11.015×`, `3/3` pairs `≥ 10×`, `160,677` vs. `14,701 ns/day`, `3.2M` steps / `64 ns`, `-resetstep 5000`, min measured wall `34.096 s ≥ 30 s`, byte-identical `.mdp`/`.tpr`) over tuned stock `v2026.4` on **System A**. **Two failures remain retained verbatim (no equivalence claim):** (1) on separate `64 ns` shared-TPR diagnostics, structure (`30/30`) and checkpoints (`6/6`) passed, while **thermodynamic checks against dynamic-pruned stock failed (`54/72`)** (`Temperature`, `T-SC_LIPID`, `T-W`, and `conserved_drift_per_bead_ns` on `3/3`, plus `Angle`, `Box-Z`, `Improper Dih.`, `LJ (SR)`, `Potential`, and `Total Energy` on pair 2); against the single reused `64 ns` static-pruned `v2026.4` control (correlated errors), `V72D-slim` passed **`69/72` thermal + `30/30` structural** (failing `C1`/`C2` `Box-Z` and `C3` `APL std`) versus **`55/72` + `30/30`** for dynamic-pruned stock (`S2` trips the same five extra energy terms); and (2) the standalone `sm_89` compiler-resource checker **returned `rc=1` (`FAIL`, retained)**: `3/86` entries use an **`8-byte` stack frame with `0 B` spill stores and `0 B` spill loads** (`128` registers) on virial-only key `010` (`slim-F`, `224 B` smem, matching both original `V72D` `tri-early` variants identically; `010` is scheduled on `288,000 / 3,200,001` steps by host replay). See [notes/astra_v72d_slim_formal.md](notes/astra_v72d_slim_formal.md) and [v72d-slim-p9.json](results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json); for neutral RF runs today, prefer [V71.3](patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch).

## How V70 saves time

Stock GROMACS already computes forces on the GPU. On A, cholesterol virtual sites forced a return to the CPU for updates. On B, pressure coupling required synchronization every five steps. V70 keeps coordinates, velocities and the box on the device across a whole neighbor-search interval. It replays a CUDA graph for eligible intervals and sends energy samples and snapshots to the usual GROMACS writers.

<picture>
  <source media="(max-width: 660px)" srcset="docs/figures/rf-step-narrow.png">
  <img src="docs/figures/rf-step.png" alt="V70 data flow. The host checks the input and handles output. GPU work branches into bonded and Lennard-Jones forces, joins at integration, then loops on the device. Inner lists refresh every 8 of 25 steps on A and every 10 of 50 on B.">
</picture>

- **A · Membrane.** GPU kernels construct cholesterol virtual sites, distribute their forces and apply LINCS to constrained triangles.
- **B · Neutral micelles.** Wrapped 32-bit fractional coordinates and signed 16-bit neighbor offsets reduce memory traffic. Bonded work can run alongside short-range forces.
- **Both.** V70 checks that every bead is uncharged in both topology states before skipping RF arithmetic. It sizes the two Verlet lists with GROMACS buffer estimates and still evaluates forces at the original 1.1 nm cutoff.

<picture>
  <source media="(max-width: 660px)" srcset="docs/figures/rf-times-narrow.png">
  <img src="docs/figures/rf-times.png" alt="Elapsed time fell from 104.32 to 17.05 microseconds per step on A and 156.99 to 29.84 on B. Separate GPU profiles show little change in A's summed kernel time, while B's nonbonded work fell from 38.89 to 16.80 microseconds.">
</picture>

*Each panel has its own scale. [Profiles](results/public_v70/profile_kernels.tsv) were collected separately. V70 overlaps bonded and nonbonded kernels, so their times contribute to a sum that can exceed elapsed time.*

On A, summed kernel time barely changed while each step ran six times faster. Simply [switching off RF arithmetic](patches/ablation-neutral-rf-elecnon-only.patch) made the nonbonded kernel **slower on both systems**.

### Which RF systems are worth testing?

**B is the strongest candidate for further testing.** It uses isotropic pressure coupling, one temperature group and no constraints or virtual sites. [B passed the 50 ns comparisons](results/public_v70/paired_physics_B.json) against tuned and static-list stock. One of three 20 ns runs failed three structural checks after a micelle merger. The other two passed.

**A remains experimental.** With the timed eight-step pruning interval, two of three 50 ns pairs failed the improper-dihedral check against static-list stock. [Refreshing every four steps](results/public_v70/paired_physics_A_stride4.json) cleared the energy checks but left one failure in area-per-lipid fluctuations and a cholesterol improper-energy residual of about −1.1 kJ/mol. The speedup above uses the eight-step interval.

[Build and run V70](docs/RF_SPEEDUP.md) · [Check your build](notes/astra_rf_smoke.md) · [Full RF evidence](FINAL_REPORT.md)

## C03 replaces the PME mesh

Only **1,156 of 90,483 beads** carry charge in C. Stock GROMACS tuned the requested particle mesh Ewald (PME) grid from 192³ to 128³. C03 gathers the charged beads and computes real-space and reciprocal-space Ewald sums directly. Its speedup measures that solver change on this sparse system.

<picture>
  <source media="(max-width: 660px)" srcset="docs/figures/reciprocal-space-narrow.png">
  <img src="docs/figures/reciprocal-space.png" alt="Stock PME uses a regular grid. C03 sums 1,300 reciprocal vectors over 1,156 charged beads. The plot on the right shows the actual half-space vector set.">
</picture>

- **Forces.** C03 failed direct comparison with the 192³ PME forces. It passed the [independent double-precision Ewald checks](results/astra_sysC/public/c03p10j16-gates.json) with the original potential shift.
- **Ensembles.** All three 50 ns pairs passed against tuned stock, as did the static-list comparison. Stock with a fixed 192³ grid and dynamic pruning showed a cooling drift against all three alternatives.
- **Micelles.** Two micelles of 13 and 22 surfactants merged in the 20 ns C03 run. Four cluster metrics failed. Across three 50 ns repeats per arm, C03 had zero sustained mergers in 150 ns and tuned stock had one. The sample cannot establish equal rates (`p = 1.000`).
- **Scope.** Only a synthetic C01 GPU test exercised charged exclusions. C03 MD and the separate short-range and reciprocal energy terms remain unverified for those exclusions.

[C03 build](notes/astra_c03_build.md) · [Ewald derivation](notes/opus_sysC_ewald_design.md) · [Full C03 evidence](FINAL_REPORT_SYSC.md)

## Verify the results

Run from a clean checkout with Python 3.10 or later. These checks read the public records and require only the standard library. Running new simulations also requires a compatible CUDA build and the original input files.

```bash
python3 -B -I -S src/astra_public_check.py
python3 -I -B -S src/astra_c_public_check.py --through cohort
python3 -I -B -S src/astra_c_diag_check.py
python3 -B -I -S src/astra_s3_a_receipt.py results/astra_s2/public/v72d_a_20261218/v72d-p9-paired.json
python3 -B -I -S src/astra_s3_a_static_receipt.py results/astra_s2/public/v72d_a_20261218/v72d-p9-paired.json results/astra_s2/public/v72d_a_20261218/supplement.json
python3 -B -I -S src/astra_v72d_slim_receipt.py results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json
```

Apply **one** patch to a fresh GROMACS checkout at `05a553da8ab70cec2657bb669adbc3927ba42d64`. [V70 for RF](patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) (historical frozen baseline), [V71.3 for RF](patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch) (recommended RF patch), [V72D-slim for RF](patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch) (experimental System A `10×` RF patch; retains thermal & standalone `sm_89` `rc=1` caveats above), and [C03 for sparse Ewald](patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch) (experimental, unpatched for the seam bug) are independent and must not be stacked. The headline table above measures frozen `V70` and `C03` only; see [notes/astra_v713_seam.md](notes/astra_v713_seam.md) and [notes/astra_s2_rfada01.md](notes/astra_s2_rfada01.md) for `V71.1`/`V71.3` RTX 4080 SUPER checks.

<details>
<summary>SHA-256 digests of the published patches</summary>

```text
5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7  gromacs-05a553da8a-gmx5x-v70-rf.patch
bcbe3416bb76c370110caa9ee150eb266e9bd6abe0895e97ba2f5d4517e0ea7e  gromacs-05a553da8a-gmx5x-v71.3-rf.patch
5d4edd425261cd37d367f1cec3a80fac3a05b7c36e1a91ebc29da9bfc8da2836  gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch
3010ae2f02ffeb8d776232279cb86fcfb1e588b1e2b6c68ab748ade84cdbb763  gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch
bae252699283a7d871d755ddab964e067ce47aabd371fecaec63d9f50c944a15  ablation-neutral-rf-elecnon-only.patch
```

The standalone seam-audit scripts ([opus_seam_check.py](src/opus_seam_check.py), [opus_seam_fastmath.py](src/opus_seam_fastmath.py)) and the `OA-2`/`OA-3` scorer ([opus_p2_oa23_score.py](src/opus_p2_oa23_score.py)) require NumPy (`opus_p2_optiona_score.py` and the three public checks above are stdlib-only). [Regenerate the figures](src/astra_readme_figures.py) from the public records with NumPy, Pillow and Fontconfig.
</details>
