[Faster Dynamics](../../README.md) / [Benchmarks](README.md) / Reproduce

# Rebuild the figures from the published files

Check all 36 PNGs on a CPU from an existing Linux checkout. Install Python 3.10 or newer, NumPy, SciPy, Pillow, CairoSVG, system Cairo, fontconfig and Liberation Sans regular and bold. The commands run offline.

> **Missing benchmark inputs.** The published samples support figure checks. Original force-field includes, index files and starting coordinates are missing from the audited checkout. Endpoint structures cannot replace them. See the [input inventory](#public-input-gap) before attempting any MD rerun.

From the repository root, run both checks. They leave the published files in place.

~~~bash
python3 -B docs/validation/tools/test_figures.py
OPENBLAS_NUM_THREADS=1 python3 -B docs/validation/tools/render.py --check
~~~

The first command runs 23 tests. The second checks 69 files across ten manifests and compares regenerated pixels, dimensions and resolution tags for all 18 figures. The page selects the narrow version at 660 px and below. Font and library versions can change edge pixels.

[Input checks](#verify-the-inputs) · [Figure sources](#files-behind-each-figure) · [GROMACS checks](#independent-checks-with-gromacs) · [Missing inputs](#public-input-gap)

<details>
<summary>Software and data versions</summary>

Rebuild the [validation figures](README.md) and the [solubilization pilot](SOLUBILIZATION.md) on a CPU with the evidence deposited through [21cfffa](https://github.com/aaltamimi2/faster-dynamics/commit/21cfffab591a0c3b6508ed69698e610e252921a0). Use a checkout that contains these scripts as well as the deposited evidence. The build runs no MD and needs no network or cloud account after installing its dependencies. Use an isolated checkout for regeneration.

Use Python 3.10 or newer with NumPy, SciPy, Pillow, CairoSVG, the system Cairo library, fontconfig and Liberation Sans regular and bold. The current readback used Python 3.11.9, NumPy 2.4.6, SciPy 1.17.0, Pillow 12.2.0, CairoSVG 2.8.2 and Cairo 1.18.0 on x86-64 Linux. Font and library differences can change edge pixels even when all numerical results agree.

</details>

## Verify the inputs

The [reader](tools/evidence.py) pins each manifest digest before checking its members. The [three-system bundle](../../results/public_samples_abc/SHA256SUMS.txt) supplies saved frames and energies. Some historical profiles use additional files listed below.

The separate [VAL-S6 manifest](../../results/public_val_s6_20261219/SHA256SUMS.txt) covers 12 files for the newer 2×2 study. The figure suite checks 69 inputs across ten manifests. The [study’s archive audit](../../results/public_val_s6_20261219/README.md) reports 1,328 checksum checks on its archive. These three counts describe different collections.

<details>
<summary>Verify 69 files in 10 manifests</summary>

From the repository root on Linux, verify the ten input manifests. In order, they cover 27, 12, 2, 1, 1, 1, 8, 4, 2 and 11 files, **69 in total**.

~~~bash
set -eu
for d in release results/public_samples_abc results/public_val_s5_20261219 \
  results/astra_s2/public/binary2_pilot_20261219 \
  results/astra_s2/public/c04d_pme_20261219 \
  results/astra_s2/public/v714_o1_20261219 \
  results/public_val_s2_a_20261219 results/public_val_s5_stock_compare_20261219 \
  results/public_4arch_stock_20261219 results/public_binary2_stock_20261219
do
  (cd "$d" && sha256sum -c SHA256SUMS.txt)
done
~~~

The [evidence reader](tools/evidence.py) pins each manifest digest and verifies its members. The [ABC manifest](../../results/public_samples_abc/SHA256SUMS.txt) covers the README, five GRO files, three XTCs and three EDRs. The other bundles contain public exports and summaries. The historical profiles and micelle tables also use the separately linked inputs below.

</details>

## Generate the tables and figures

For regeneration, use a fresh working directory or an isolated checkout. The default command can write missing CSVs and replace images. The separate export below keeps the artwork outside the published directory.

<details>
<summary>Export screen and print figures</summary>

By default, PNGs and vector chart SVGs go to `docs/validation/figures/`. The checked-in pictures are PNGs. To keep all outputs separate, including PDF and SVG masters, use fresh output directories.

~~~bash
set -eu
export OPENBLAS_NUM_THREADS=1
v=docs/validation
work=$(mktemp -d)
for mode in editorial print
do
  python3 -B "$v/tools/render.py" --mode "$mode" --masters --out "$work/$mode"
  python3 -B "$v/tools/verify_figures.py" --mode "$mode" --masters --out "$work/$mode"
done
printf 'Artwork in %s\n' "$work"
~~~

The default editorial background is `#FAF9F5`. With `--mode print` the background is `#FFFFFF` and the default output directory is `figures/print/`. The 800- and 360-unit layouts produce RGB PNGs at 3× resolution and 300 dpi. Molecular SVG and PDF files embed opaque depth-tested raster plates. Labels and plot marks remain vector objects. Encoded files can vary across graphics libraries. The [readback](tools/verify_figures.py) checks the palette, labels, bar scale, point counts, canvas dimensions and resolution.

</details>

<details>
<summary>In-place rebuild and overlays</summary>

To regenerate the two layouts of all 18 figures (36 PNGs) in place, run the following command.

~~~bash
OPENBLAS_NUM_THREADS=1 python3 -B docs/validation/tools/render.py
~~~

The [build script](tools/render.py) checks the public evidence, regenerates any missing tables and compares existing CSVs byte for byte. A mismatch stops the build and leaves that file intact. The script creates W32768, M and Y in a temporary directory using [seed 317101](../../validation/inputs/build_cg_fixtures.py), checks all three coordinate hashes and verifies the selected XTC frames against the GRO endpoints. No MD run is involved.

To reuse a fixture root, pass its path as the positional argument to `render.py`. It needs `W32768`, `M` and `Y` with their `seed_317101/init.gro` files. Both stock inputs default to the published paths. `--rates-stock` accepts the reviewed `release/tables/table2_performance.csv` with its parent release bundle. `--screen-stock` accepts the reviewed `paired_20.tsv` with its three companion files and manifest. `--no-screen-stock` suppresses the stock overlay in the stress plot only. The pilot page always requires controls. Use a separate `--out` directory for that variant.

</details>

Before building or running a patch, read [which build applies](ENGINE.md#which-build-applies). Use a fresh directory and one patch on the specified unmodified revision. Never stack patches. Historical V70 and C03 have a boundary defect and restart hazards. C04-D failed synthetic drift and restart checks. No build has established general production equivalence.

## Files behind each figure

The [benchmark chart](README.md#throughput-against-stock-gromacs) uses nine paired estimates and five single runs. RTX 4090 Y has only five pairs. The RTX 3090 and H100 comparisons in the full survey used other hosts. The H100 bilayer ratio is a lower bound.

The [1 µs bilayer checks](../../results/public_val_s2_a_20261219/score_long_A.json) failed at P4 and P8. The [neutral micelle result](../../results/public_val_s2_a_20261219/rows_B_PRELIMINARY.tsv) is provisional, with six inconclusive screens and no static stock control. The surfactant audit retains a numerical `BLOCK`. Neither binary stock control stabilized.

<details>
<summary>Speed and survey sources</summary>

| Output | Source and method | Expected result |
|---|---|---|
| [Current timing figure](figures/paired.png) | [Paired export](../../release/figures/measured.csv), [1 µs rates](../../results/public_val_s2_a_20261219/throughput.json) and [mixture rates](../../results/public_binary2_stock_20261219/rates.tsv) | Nine estimates with intervals, including one provisional five-pair estimate, and five single-run ratios. |
| [Four-GPU survey](figures/throughput.png) | [Official table](../../release/tables/table2_performance.csv) and [four-GPU stock export](../../results/public_4arch_stock_20261219/) | 20 stock bars, 18 six-trial patched ranges and two supplemental DMSO runs. Preserve the H100 CPU caveat. |
| [rates.csv](data/rates.csv), [long-runs.csv](data/long-runs.csv) | [Ledger](../../release/ledger.csv) joined by ID to [the plan](benchmark-matrix.json) | 18 timing medians and 18 longer runs. Six transfer duration differences. |
| [Historical timing CSV](data/paired-timing.csv) | [Timing reader](tools/measurements.py) | Four earlier repeated comparisons. Retain these separately from the current timing figure. |

The additional [VAL-S2-A verdicts](../../results/public_val_s2_a_20261219/score_long_A.json) cited in the captions come from a separate 1 µs assessment. Verify that deposit with `(cd results/public_val_s2_a_20261219 && sha256sum -c SHA256SUMS.txt)`. The scoring categories are in [rows_A.tsv](../../results/public_val_s2_a_20261219/rows_A.tsv). The [B observable table](../../results/public_val_s2_a_20261219/rows_B_PRELIMINARY.tsv) supplies a preliminary result against tuned stock only. Its 15 required passes leave the absent static comparison and six inconclusive screens open.

</details>

<details>
<summary>Step and solver sources</summary>

| Output | Source and method | Expected result |
|---|---|---|
| [neutral-kernels.csv](data/neutral-kernels.csv) · [time per step](figures/stepcost.png) | [64 kernel entries](../../results/public_v70/profile_kernels.tsv) plus earlier [CPU summaries](../RF_CHANGES_EXPLAINED.md) | Each GPU row belongs to exactly one stage. Amortize over 2,001 evaluations including sparse work. CPU values are transcribed separately. |
| [ionic-profile.csv](data/ionic-profile.csv) · [C profile](figures/charged.png) | [Stock main](../../results/astra_sysC/public/stock.json) and [C03](../../results/astra_sysC/public/c03p10j16-gates.json) | 14 groups and ten interval fields. Check active time, overlap, idle gaps and total. |
| [Sorting and replay](figures/layout.png) · [Ewald](figures/sparse.png) | [Mechanism drawings](tools/mechanisms.py) | Schematics only. Site counts and partitions checked against the C03 plan. |

[GPU loop](figures/engine.png) · [Chart entry point](tools/charts.py) · [Phone layouts](tools/mobile.py)

</details>

<details>
<summary>Systems and trajectory sources</summary>

| Output | Source and method | Expected result |
|---|---|---|
| [views.csv](data/views.csv), [systems.png](figures/systems.png), [timepoints.png](figures/timepoints.png) | [Frame decoder](tools/frames.py) and [box renderer](tools/boxes.py) | Full boxes and nine trajectory views. Endpoint agreement within 0.001 nm per coordinate after periodic wrapping. |
| [closeup-selection.csv](data/closeup-selection.csv), [closeups.png](figures/closeups.png) | [Minimum-image tail graph](tools/systems.py) | Secondary display of 146 B and 31 C molecules. |
| [fixtures.png](figures/fixtures.png) | Fresh seed-317101 coordinates checked against three SHA-256 values in the renderer | Three complete starting boxes. |

</details>

<details>
<summary>Drift and control sources</summary>

| Output | Source and method | Expected result |
|---|---|---|
| [drift.csv](data/drift.csv), [energy-samples.csv](data/energy-samples.csv), [drift-windows.csv](data/drift-windows.csv) | [EDR extraction](tools/evidence.py) | Three runs, 1,243 samples, 15 windows. Signed slopes +1.187500, +0.082060, +0.074774. |
| [micelle-criteria.csv](data/micelle-criteria.csv) · [drift comparisons](figures/micelles.png) | [B long-run score](../../results/public_val_s2_a_20261219/score_long_B_PRELIMINARY_no_stock_static.json), [earlier B summary](../../results/public_v70/paired_physics_B.json) and [C03 cohort](../../results/astra_sysC/public/c03p10j16-50ns-through-3.json) | 18 temperature and drift records. Preserve sign, fit or increment, CI, reference, limit and original verdict. |
| [bilayer-control.csv](data/bilayer-control.csv) | [Receipt reader for the figure](tools/tables.py) | Six timed legs and one shared control. Median paired gain 10.892146×. |

[Drift traces](figures/drift.png) · [Bilayer diagnostic](figures/controls.png)

</details>

<details>
<summary>Surfactant pilot sources</summary>

| Output | Source and method | Expected result |
|---|---|---|
| [screen.csv](data/screen.csv) | [S5 TSV](../../results/public_val_s5_20261219/runs.tsv) joined to [summary](../../results/public_val_s5_20261219/summary.json) | 20 unique systems, 12,350 ns. Validate the separate [stock file](../../results/public_val_s5_stock_compare_20261219/paired_20.tsv) by digest, then check the cross-host rate ratios. |
| [Pilot structures](figures/solubilization-structure.png) | [Pure summaries](../../results/public_val_s5_20261219/summary.json) and [late-window mixtures](../../results/astra_s2/public/binary2_pilot_20261219/summary.json) | Check 20 box comparisons, late means in two 13-frame halves and three contact cutoffs. |
| [Pilot rates](figures/solubilization-speed.png) | [Pure runs](../../results/public_val_s5_20261219/runs.tsv), [stock controls](../../results/public_val_s5_stock_compare_20261219/paired_20.tsv) and [two mixtures](../../results/public_binary2_stock_20261219/rates.tsv) | 20 cross-host comparisons and two same-host exploratory ratios. |
| [Pilot energies](figures/solubilization-energies.png) | [Pure terms](../../results/public_val_s5_stock_compare_20261219/paired_20_terms.tsv), [binary terms](../../results/public_binary2_stock_20261219/paired.tsv) and [stock decisions](../../results/public_binary2_stock_20261219/gate_checks.tsv) | Restrict to 2 ns through the stock endpoint. Eleven pure controls and neither mixture stabilized. |

[Stress screen](figures/screen.png) · [Throughput](figures/throughput.png)

</details>

### Numerical details

Draw the points and intervals at full precision. Round each speedup once for its label. Drift estimates use the full site count. The shorter B records supply flags without numeric limits.

<details>
<summary>Timing methods and windows</summary>

The [comparison reader](tools/comparisons.py) verifies the release against the ledger and [stock summary](../../results/public_4arch_stock_20261219/stock_vs_patched_4arch_comparison.json). The [pilot reader](tools/pilot_data.py) validates identities, windows, terms and cutoff sensitivity. The [readback checks](tools/check_comparisons.py) bind each label and plotted position to its system. The [negative tests](tools/test_figures.py) cover broken hashes, invalid block identities, swapped rates, marker positions and incorrect build labels.

- For [the benchmark chart](README.md#throughput-against-stock-gromacs), average the log ratios over the matched blocks, apply the Student *t* interval on the log scale and exponentiate. Use the full estimates and endpoints to position the dots and whiskers. Round each speedup once to one decimal place for its label. For example, A P8 gives 3.6× from 3.645538×. The [timing table](../../release/tables/table2_performance.csv) reports stock and patched medians separately. The [audit](AUDIT.md#single-gpu-throughput) identifies supplementary trials and fallback hosts. `long_rates()` sums the wall time across all segments of each 1 µs run.
- For a 20 fs step, dividing 1,728 by simulated µs/day yields wall µs per step. In `paired-timing.csv` the historical 4070 Ti SUPER ratios use separate medians and the 4080 SUPER ratio uses the median of paired ratios.
- In the [pilot figures](SOLUBILIZATION.md) percentages use 100 × (patch − stock) / absolute stock mean. For prior box comparisons, use the reported fraction relative to the prior length multiplied by 100. The 20-system panel uses the [pinned stock packet](tools/stock_screen.py). The binary pilot uses 37 early matched energy samples and 26 later structural frames per system.

- `neutral-kernels.csv` preserves raw kernel names, counts and total nanoseconds. `ionic-profile.csv` keeps the coarser categories available for C. Neither contains exclusive CPU time. Subtotals use unrounded source values.

- `rates.csv` contains the six-trial minimum, median and maximum of the steady-state rate, a separate measured distance per whole-process day, median peak memory and reported GPU joules divided by measured simulated distance. The latter two metrics are descriptive. The process column uses the **same measured distance** in the numerator, including reset overhead only in elapsed time.

</details>

<details>
<summary>Reading energies and trajectories</summary>

- `micelle-criteria.csv` records temperature in K and conserved drift in kJ mol⁻¹ bead⁻¹ ns⁻¹. Blank fields mean no applicable or available value. The original shorter B records contain flags without numeric limits. Use `reference_fit` and `candidate_fit` only to compare the fitted C03 slopes. The ionic tests use the increments in `reference` and `candidate`.

- `drift.csv` uses ns for time and kJ/mol for energy. `conserved_ols_box` is per ns. Rate fields ending in `per_bead` are per ns per bead, except `conserved_change_per_bead`, which is the integrated change. All 5,259, 67,566 and 90,483 sites are counted respectively. `energy-samples.csv` contains box energies before normalization.
- `evidence.py` reads the deposited mixed-precision v5 EDR layout. It validates frame headers, time versus step, regular spacing, energy units, total versus potential plus kinetic energy and the endpoint box. It reads instantaneous values and skips accumulated sums. See [GROMACS energy I/O](https://github.com/gromacs/gromacs/blob/v2026.4/src/gromacs/fileio/enxio.cpp).
- `frames.py` reads the specific compressed XTC format used by these examples. It checks the compressed coordinate bounds, counts, times and final positions. GRO and XTC can use different periodic images. A minimum-image difference is required. Use a general trajectory library for other formats.

</details>

## Independent checks with GROMACS

You can inspect the headers and sampled values with GROMACS. The figure checks above use the Python reader. GROMACS summaries can use accumulated statistics or report the change across a fitted interval.

<details>
<summary>Inspect and export energy data</summary>

When a GROMACS installation is available, inspect the original headers with `gmx check` and export individual time series. These commands are an additional check. The deposited figures use the Python reader above.

~~~bash
work=$(mktemp -d)
for e in results/public_samples_abc/system_*/*.edr
do
  name=$(basename "$e" .edr)
  gmx check -e "$e"
  gmx check -f "${e%.edr}.xtc"
  printf '%s\n' 'Conserved-En.' 'Total-Energy' 'Temperature' 'Pressure' 'Density' '0' |
    gmx energy -f "$e" -o "$work/$name.xvg" -xvg none -dp
done
~~~

Confirm the selected term names against the menu for the installed version. Use the sampled values in the XVG, with time converted from ps to ns. The GROMACS summary can use accumulated statistics and can report the change of its fitted line across the interval. An interval change must be divided by its duration and full bead count before comparing with the normalized slope. [Analysis command conventions](https://manual.gromacs.org/documentation/2026.4/onlinehelp/gmx-energy.html)

</details>

## Replay the archived bilayer decisions

These readers verify the archived decisions, including their failures. They cannot reconstruct the six 64 ns trajectories from the published V71.3 sample. V72D-slim failed its temperature and drift comparisons with dynamic stock.

<details>
<summary>Replay V72D bilayer checks</summary>

~~~bash
p=results/astra_s2/public/v72d_a_20261218
python3 -B -I -S src/astra_s3_a_receipt.py "$p/v72d-p9-paired.json"
python3 -B -I -S src/astra_s3_a_static_receipt.py "$p/v72d-p9-paired.json" "$p/supplement.json"
python3 -B -I -S src/astra_v72d_slim_receipt.py \
  results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json
~~~

The three checkers read compact evidence. They do not re-extract those six 64 ns trajectories. In particular, the A EDR in the new samples belongs to a different V71.3 run.

</details>

<details>
<summary>RF and charged cross-checks</summary>

To check the timing and physics summaries independently of the figure renderer, run the public readers. A successful exit confirms consistency of the record, including its reported failures.

~~~bash
python3 -B -I -S src/astra_public_check.py
python3 -I -B -S src/astra_c_public_check.py --through cohort
~~~

</details>

## Public input gap

The scoped review passed 10/10 analysis tests and 69/70 source tests. `test_prepare_ab_starts_dry_run_and_wsl_guard` failed at the input checksums, even in a dry run. These counts refer to the selected modules only.

| Benchmark directory | Missing inputs |
|---|---|
| [A](../../benchmarks/sc_membrane_1x1_cg/SHA256SUMS.txt) | `ff/martini_v3.0.0.itp`, `index.ndx`, `prod_unrestr.gro` |
| [B](../../benchmarks/sp2_surf1268_rf/SHA256SUMS.txt) | `ff/martini_v3.0.0.itp`, `index.ndx`, `prod.gro`, `surf/SURF1268.gro` |
| [C](../../benchmarks/sp2_surf762_pme/SHA256SUMS.txt) | `ff/martini_v3.0.0.itp`, `index.ndx`, `prod.gro`, `surf/SURF762.gro` |

Restore verified originals or supply a redistribution-compatible retrieval procedure with matching hashes. If a different start must be used, assign a new input identity. Keep checks enabled. The uploaded final frames and the original reference coordinates are different stages in the simulation.

<details>
<summary>Reproduce the input failure</summary>

The offline review used a source subset checked against the public Git tree. It covered `analysis/tests/test_analysis_pipeline.py`, the four `src/tests/test_nova_*.py` modules, `test_neon_v72d.py`, `test_astra_c04d_checks.py` and the three `test_astra_*receipt.py` modules for S3 A, its static control and V72D-slim. That subset gave 10/10 analysis tests and 69/70 source tests on the final run. No blanket CI result is implied. A brief signal-handling test was timing-sensitive during setup and passed on the final run.

To repeat the scoped tests without including unrelated modules, run from the repository root.

~~~bash
python3 -B -m unittest discover -s analysis/tests -p 'test_analysis_pipeline.py'
PYTHONPATH=src/tests:src python3 -B -m unittest \
  test_nova_gates test_nova_harness test_nova_inputs test_nova_queue_and_figs \
  test_neon_v72d test_astra_c04d_checks test_astra_s3_a_receipt \
  test_astra_s3_a_static_receipt test_astra_v72d_slim_receipt
~~~

`test_prepare_ab_starts_dry_run_and_wsl_guard` failed at the source checksum check. The manifests expect the missing files listed above.

</details>

[2×2 drift study](DRIFT.md#22-bilayers) · [System trajectories](SYSTEMS.md#what-changes-over-a-trajectory) · [Return to the audit](AUDIT.md)
