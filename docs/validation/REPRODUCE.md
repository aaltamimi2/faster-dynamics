[Faster Dynamics](README.md) / Reproduction

# Rebuild the figures from the published files

Rebuild the [validation figures](README.md) and the [solubilization pilot](SOLUBILIZATION.md) on a CPU with the evidence deposited through [21cfffa](https://github.com/aaltamimi2/faster-dynamics/commit/21cfffab591a0c3b6508ed69698e610e252921a0). Use a checkout that contains these scripts as well as the deposited evidence. The build runs no MD and needs no network or cloud account after installing its dependencies. Use an isolated checkout for regeneration.

## Verify the inputs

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

## Generate the tables and figures

Use Python 3.10 or newer with NumPy, SciPy, Pillow, CairoSVG, the system Cairo library, fontconfig and Liberation Sans regular and bold. The current readback used Python 3.11.9, NumPy 2.4.6, SciPy 1.17.0, Pillow 12.2.0, CairoSVG 2.8.2 and Cairo 1.18.0 on x86-64 Linux. Font and library differences can change edge pixels even when all numerical results agree.

From the repository root, check the existing pictures without replacing any files. The first command exercises the guard checks. The second regenerates the artwork in temporary storage and checks every published PNG pixel, dimension and resolution tag. Use the reference environment for this exact comparison.

~~~bash
python3 -B docs/validation/tools/test_figures.py
OPENBLAS_NUM_THREADS=1 python3 -B docs/validation/tools/render.py --check
~~~

To regenerate the two layouts of all 18 figures (36 PNGs) in place, run the following command.

~~~bash
OPENBLAS_NUM_THREADS=1 python3 -B docs/validation/tools/render.py
~~~

The [build script](tools/render.py) checks the public evidence, regenerates any missing tables and compares existing CSVs byte for byte. A mismatch stops the build and leaves that file intact. The script creates W32768, M and Y in a temporary directory using [seed 317101](../../validation/inputs/build_cg_fixtures.py), checks all three coordinate hashes and verifies the selected XTC frames against the GRO endpoints. No MD run is involved.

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

To reuse a fixture root, pass its path as the positional argument to `render.py`. It needs `W32768`, `M` and `Y` with their `seed_317101/init.gro` files. Both stock inputs default to the published paths. `--rates-stock` accepts the reviewed `release/tables/table2_performance.csv` with its parent release bundle. `--screen-stock` accepts the reviewed `paired_20.tsv` with its three companion files and manifest. `--no-screen-stock` suppresses the stock overlay in the stress plot only. The pilot page always requires controls. Use a separate `--out` directory for that variant.

The [comparison reader](tools/comparisons.py) verifies the release against the ledger and [stock summary](../../results/public_4arch_stock_20261219/stock_vs_patched_4arch_comparison.json). The [pilot reader](tools/pilot_data.py) validates identities, windows, terms and cutoff sensitivity. The [readback checks](tools/check_comparisons.py) bind each label and plotted position to its system. The [negative tests](tools/test_figures.py) cover broken hashes, invalid block identities, swapped rates, marker positions and incorrect build labels.

| Output | Source and method | Expected result |
|---|---|---|
| [Current timing figure](figures/paired.png) | [Paired export](../../release/figures/measured.csv), [1 µs rates](../../results/public_val_s2_a_20261219/throughput.json) and [mixture rates](../../results/public_binary2_stock_20261219/rates.tsv) | Nine estimates with intervals, including one provisional five-pair estimate, and five single-run ratios. |
| [Four-GPU survey](figures/throughput.png) | [Official table](../../release/tables/table2_performance.csv) and [four-GPU stock export](../../results/public_4arch_stock_20261219/) | 20 stock bars, 18 six-trial patched ranges and two supplemental DMSO runs. Preserve the H100 CPU caveat. |
| [Historical timing CSV](data/paired-timing.csv) | [Timing reader](tools/measurements.py) | Four earlier repeated comparisons. Retain these separately from the current timing figure. |
| [Pilot rates](figures/solubilization-speed.png) | [Pure runs](../../results/public_val_s5_20261219/runs.tsv), [stock controls](../../results/public_val_s5_stock_compare_20261219/paired_20.tsv) and [two mixtures](../../results/public_binary2_stock_20261219/rates.tsv) | 20 cross-host comparisons and two same-host exploratory ratios. |
| [Pilot energies](figures/solubilization-energies.png) | [Pure terms](../../results/public_val_s5_stock_compare_20261219/paired_20_terms.tsv), [binary terms](../../results/public_binary2_stock_20261219/paired.tsv) and [stock decisions](../../results/public_binary2_stock_20261219/gate_checks.tsv) | Restrict to 2 ns through the stock endpoint. Eleven pure controls and neither mixture stabilized. |
| [Pilot structures](figures/solubilization-structure.png) | [Pure summaries](../../results/public_val_s5_20261219/summary.json) and [late-window mixtures](../../results/astra_s2/public/binary2_pilot_20261219/summary.json) | Check 20 box comparisons, late means in two 13-frame halves and three contact cutoffs. |
| [micelle-criteria.csv](data/micelle-criteria.csv) · [drift comparisons](figures/micelles.png) | [B long-run score](../../results/public_val_s2_a_20261219/score_long_B_PRELIMINARY_no_stock_static.json), [earlier B summary](../../results/public_v70/paired_physics_B.json) and [C03 cohort](../../results/astra_sysC/public/c03p10j16-50ns-through-3.json) | 18 temperature and drift records. Preserve sign, fit or increment, CI, reference, limit and original verdict. |
| [neutral-kernels.csv](data/neutral-kernels.csv) · [time per step](figures/stepcost.png) | [64 kernel entries](../../results/public_v70/profile_kernels.tsv) plus earlier [CPU summaries](../RF_CHANGES_EXPLAINED.md) | Each GPU row belongs to exactly one stage. Amortize over 2,001 evaluations including sparse work. CPU values are transcribed separately. |
| [ionic-profile.csv](data/ionic-profile.csv) · [C profile](figures/charged.png) | [Stock main](../../results/astra_sysC/public/stock.json) and [C03](../../results/astra_sysC/public/c03p10j16-gates.json) | 14 groups and ten interval fields. Check active time, overlap, idle gaps and total. |
| [Sorting and replay](figures/layout.png) · [Ewald](figures/sparse.png) | [Mechanism drawings](tools/mechanisms.py) | Schematics only. Site counts and partitions checked against the C03 plan. |
| [drift.csv](data/drift.csv), [energy-samples.csv](data/energy-samples.csv), [drift-windows.csv](data/drift-windows.csv) | [EDR extraction](tools/evidence.py) | Three runs, 1,243 samples, 15 windows. Signed slopes +1.187500, +0.082060, +0.074774. |
| [rates.csv](data/rates.csv), [long-runs.csv](data/long-runs.csv) | [Ledger](../../release/ledger.csv) joined by ID to [the plan](benchmark-matrix.json) | 18 timing medians and 18 longer runs. Six transfer duration differences. |
| [bilayer-control.csv](data/bilayer-control.csv) | [Receipt reader for the figure](tools/tables.py) | Six timed legs and one shared control. Median paired gain 10.892146×. |
| [screen.csv](data/screen.csv) | [S5 TSV](../../results/public_val_s5_20261219/runs.tsv) joined to [summary](../../results/public_val_s5_20261219/summary.json) | 20 unique systems, 12,350 ns. Validate the separate [stock file](../../results/public_val_s5_stock_compare_20261219/paired_20.tsv) by digest, then check the cross-host rate ratios. |
| [views.csv](data/views.csv), [systems.png](figures/systems.png), [timepoints.png](figures/timepoints.png) | [Frame decoder](tools/frames.py) and [box renderer](tools/boxes.py) | Full boxes and nine trajectory views. Endpoint agreement within 0.001 nm per coordinate after periodic wrapping. |
| [closeup-selection.csv](data/closeup-selection.csv), [closeups.png](figures/closeups.png) | [Minimum-image tail graph](tools/systems.py) | Secondary display of 146 B and 31 C molecules. |
| [fixtures.png](figures/fixtures.png) | Fresh seed-317101 coordinates checked against three SHA-256 values in the renderer | Three complete starting boxes. |
| [Engine diagram](figures/engine.png), [throughput](figures/throughput.png), [drift](figures/drift.png), [controls](figures/controls.png), [stress screen](figures/screen.png) | [Chart entry point](tools/charts.py) and [phone layouts](tools/mobile.py) | Eleven charts and schematics plus four molecular figures. Each has its own portrait layout through 660 px. |

The additional [VAL-S2-A verdicts](../../results/public_val_s2_a_20261219/score_long_A.json) cited in the captions come from a separate 1 µs assessment. Verify that deposit with `(cd results/public_val_s2_a_20261219 && sha256sum -c SHA256SUMS.txt)`. The scoring categories are in [rows_A.tsv](../../results/public_val_s2_a_20261219/rows_A.tsv). The [B observable table](../../results/public_val_s2_a_20261219/rows_B_PRELIMINARY.tsv) supplies a preliminary result against tuned stock only. Its 15 required passes leave the absent static comparison and six inconclusive screens open.

To check the timing and physics summaries independently of the figure renderer, run the public readers. A successful exit confirms consistency of the record, including its reported failures.

~~~bash
python3 -B -I -S src/astra_public_check.py
python3 -I -B -S src/astra_c_public_check.py --through cohort
~~~

### Numerical details

- For [Figure 3](README.md#throughput-against-stock-gromacs), average the log ratios over the matched blocks, apply the Student *t* interval on the log scale and exponentiate. Use the full estimates and endpoints to position the dots and whiskers. Round each speedup once to one decimal place for its label. For example, A P8 gives 3.6× from 3.645538×. The [timing table](../../release/tables/table2_performance.csv) reports stock and patched medians separately. The [audit](AUDIT.md#single-gpu-throughput) identifies supplementary trials and fallback hosts. `long_rates()` sums the wall time across all segments of each 1 µs run.
- For a 20 fs step, dividing 1,728 by simulated µs/day yields wall µs per step. In `paired-timing.csv` the historical 4070 Ti SUPER ratios use separate medians and the 4080 SUPER ratio uses the median of paired ratios.
- In the [pilot figures](SOLUBILIZATION.md) percentages use 100 × (patch − stock) / absolute stock mean. For prior box comparisons, use the reported fraction relative to the prior length multiplied by 100. The 20-system panel uses the [pinned stock packet](tools/stock_screen.py). The binary pilot uses 37 early matched energy samples and 26 later structural frames per system.
- `micelle-criteria.csv` records temperature in K and conserved drift in kJ mol⁻¹ bead⁻¹ ns⁻¹. Blank fields mean no applicable or available value. The original shorter B records contain flags without numeric limits. Use `reference_fit` and `candidate_fit` only to compare the fitted C03 slopes. The ionic tests use the increments in `reference` and `candidate`.
- `neutral-kernels.csv` preserves raw kernel names, counts and total nanoseconds. `ionic-profile.csv` keeps the coarser categories available for C. Neither contains exclusive CPU time. Subtotals use unrounded source values.

- `rates.csv` contains the six-trial minimum, median and maximum of the steady-state rate, a separate measured distance per whole-process day, median peak memory and reported GPU joules divided by measured simulated distance. The latter two metrics are descriptive. The process column uses the **same measured distance** in the numerator, including reset overhead only in elapsed time.
- `drift.csv` uses ns for time and kJ/mol for energy. `conserved_ols_box` is per ns. Rate fields ending in `per_bead` are per ns per bead, except `conserved_change_per_bead`, which is the integrated change. All 5,259, 67,566 and 90,483 sites are counted respectively. `energy-samples.csv` contains box energies before normalization.
- `evidence.py` reads the deposited mixed-precision v5 EDR layout. It validates frame headers, time versus step, regular spacing, energy units, total versus potential plus kinetic energy and the endpoint box. It reads instantaneous values and skips accumulated sums. See [GROMACS energy I/O](https://github.com/gromacs/gromacs/blob/v2026.4/src/gromacs/fileio/enxio.cpp).
- `frames.py` reads the specific compressed XTC format used by these examples. It checks the compressed coordinate bounds, counts, times and final positions. GRO and XTC can use different periodic images. A minimum-image difference is required. Use a general trajectory library for other formats.

## Independent checks with GROMACS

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

## Replay the archived bilayer decisions

~~~bash
p=results/astra_s2/public/v72d_a_20261218
python3 -B -I -S src/astra_s3_a_receipt.py "$p/v72d-p9-paired.json"
python3 -B -I -S src/astra_s3_a_static_receipt.py "$p/v72d-p9-paired.json" "$p/supplement.json"
python3 -B -I -S src/astra_v72d_slim_receipt.py \
  results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json
~~~

The three checkers read compact evidence. They do not re-extract those six 64 ns trajectories. In particular, the A EDR in the new samples belongs to a different V71.3 run.

## Public input gap

The offline review used a source subset checked against the public Git tree. It covered `analysis/tests/test_analysis_pipeline.py`, the four `src/tests/test_nova_*.py` modules, `test_neon_v72d.py`, `test_astra_c04d_checks.py` and the three `test_astra_*receipt.py` modules for S3 A, its static control and V72D-slim. That subset gave 10/10 analysis tests and 69/70 source tests on the final run. No blanket CI result is implied. A brief signal-handling test was timing-sensitive during setup and passed on the final run.

To repeat the scoped tests without including unrelated modules, run from the repository root.

~~~bash
python3 -B -m unittest discover -s analysis/tests -p 'test_analysis_pipeline.py'
PYTHONPATH=src/tests:src python3 -B -m unittest \
  test_nova_gates test_nova_harness test_nova_inputs test_nova_queue_and_figs \
  test_neon_v72d test_astra_c04d_checks test_astra_s3_a_receipt \
  test_astra_s3_a_static_receipt test_astra_v72d_slim_receipt
~~~

`test_prepare_ab_starts_dry_run_and_wsl_guard` failed at the source checksum check. The manifests expect the following files, absent at the audited commit.

| Benchmark directory | Missing inputs |
|---|---|
| [A](../../benchmarks/sc_membrane_1x1_cg/SHA256SUMS.txt) | `ff/martini_v3.0.0.itp`, `index.ndx`, `prod_unrestr.gro` |
| [B](../../benchmarks/sp2_surf1268_rf/SHA256SUMS.txt) | `ff/martini_v3.0.0.itp`, `index.ndx`, `prod.gro`, `surf/SURF1268.gro` |
| [C](../../benchmarks/sp2_surf762_pme/SHA256SUMS.txt) | `ff/martini_v3.0.0.itp`, `index.ndx`, `prod.gro`, `surf/SURF762.gro` |

Restore verified originals or supply a redistribution-compatible retrieval procedure with matching hashes. If a different start must be used, assign a new input identity. Keep checks enabled. The uploaded final frames and the original reference coordinates are different stages in the simulation.

[Return to the audit](AUDIT.md) · [Landing-page design](REDESIGN.md)
