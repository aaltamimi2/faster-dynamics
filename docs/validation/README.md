<a name="faster-dynamics-for-gromacs"></a>[Faster Dynamics](../../README.md) / Benchmarks

# Single-GPU benchmarks

<a name="performance-against-gromacs-20264"></a>On an RTX 4090, [2×2 bilayer tests](AUDIT.md#2×2-bilayer-timings) recorded 51.2–52.5 µs/day with V71.4-SC13 P4 and 11.8–12.0 with GROMACS 2026.4. These descriptive ranges come from 20 ns patch runs and 5 ns stock runs.

## Earlier comparisons against stock

<a name="throughput-against-stock-gromacs"></a>V71.3 ran 8.2–11.4× as fast as tuned GROMACS 2026.4 across eight complete same-board comparisons on the RTX 4090 and 5090. These tests measured **throughput only**.

<a name="start-with-the-evidence"></a>[Stock and patch in µs/day](AUDIT.md#single-gpu-throughput) · [Paired estimates](AUDIT.md#same-board-and-input)

<picture>
  <source media="(max-width: 660px)" srcset="figures/paired-narrow.png">
  <img src="figures/paired.png" alt="Eight complete V71.3 comparisons span 8.2 to 11.4 times stock throughput. The RTX 4090 branched result has five pairs. Mixture pilots used shorter controls. At one microsecond both bilayer settings failed and neutral micelles passed provisionally.">
</picture>

Dots show geometric mean speedups with 95% confidence intervals. Each uses six pairs except the provisional RTX 4090 branched result with five. Squares show single runs. Both [mixture pilots](SOLUBILIZATION.md#timing-and-retries) used shorter stock controls that did not stabilize. DTAB / SDS compared C04-C sparse Ewald with tuned PME. C04-D failed synthetic drift and restart checks.

## Checks at 1 µs

<a name="a-diagnostic-test-of-the-bilayer-neighbor-list"></a>[Both original bilayer settings](DRIFT.md#the-1-µs-bilayer-comparison) failed against a shared tuned control. <a name="what-a-passing-micelle-comparison-looks-like"></a>[Neutral micelles](DRIFT.md#neutral-micelles) passed 15 required checks provisionally. Six more were inconclusive. Each system had one start. <a name="keeping-the-next-step-on-the-gpu"></a>P counts steps between inner-list refreshes.

<a name="what-the-energy-files-reveal"></a>[Earlier 1 µs rates](AUDIT.md#long-run-throughput) · <a name="why-sparsity-matters"></a>[Charged solver limits](AUDIT.md#charged-systems-and-exploratory-mixtures)

<a name="technical-index"></a>

<details>
<summary>Data and methods</summary>

- Eight complete dots, six pairs each. [Estimates and 95% intervals](../../release/figures/measured.csv) · [Rates in ns/day](../../release/tables/table2_performance.csv)
- One provisional dot, five pairs. [Trial ledger](../../release/ledger.csv) · [Paired calculation](tools/comparisons.py)
- Two mixture squares. [Pilot rates and primary stock segments](../../results/public_binary2_stock_20261219/rates.tsv)
- Three 1 µs squares. [Whole-process rates](../../results/public_val_s2_a_20261219/throughput.json) use `ns_day_wall` and a shared tuned bilayer control.

[GPU electricity](AUDIT.md#time-and-electricity-can-favor-different-hosts) · [Drift comparisons](DRIFT.md#micelle-comparisons) · [Input scope](ENGINE.md#which-build-applies) · [Figure reproduction](REPRODUCE.md#files-behind-each-figure)

</details>

<details>
<summary>Plans and design history</summary>

The [earlier proposal](drift-study/README.md) specified a 2×1 bilayer. The [completed study](../../results/public_val_s6_20261219/README.md) used 2×2 bilayers.

[Validation plan](GROMACS-validation.md) · [Plan PDF](GROMACS-validation.pdf) · [NVIDIA figure companion](NVIDIA-figure-companion.pdf) · [Benchmark matrix](benchmark-matrix.json) · [Figure kit](figure-kit.zip) · [Landing-page design](REDESIGN.md) · [Release style](PUBLIC-RELEASE-STYLE.md) · [Second release review](PUBLIC-RELEASE-STYLE-2.md)

</details>
