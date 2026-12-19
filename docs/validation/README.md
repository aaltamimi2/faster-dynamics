# Performance against GROMACS 2026.4

<a name="faster-dynamics-for-gromacs"></a><a name="throughput-against-stock-gromacs"></a>The survey timed V71.3, the predecessor to V71.4, on one GPU at a time. Eight complete same-host comparisons measure **throughput only**. Rates reached 8.2–10.1× stock on the RTX 4090 and 9.3–11.4× on the RTX 5090.

<picture>
  <source media="(max-width: 660px)" srcset="figures/paired-narrow.png">
  <img src="figures/paired.png" alt="Speedups over stock GROMACS range from 8.2× to 11.4× in paired trials. The two mixture pilots reached 6.9× and 9.2×. At 1 µs both bilayer settings failed. Neutral micelles reached 5.1× and passed all 15 required checks provisionally.">
</picture>

Dots show geometric mean speedups. Whiskers show 95% confidence intervals. Each estimate uses six pairs except the provisional RTX 4090 branched result, which has five. Squares mark single runs. Mixture pilots used shorter stock controls. DTAB / SDS used C04-C against tuned PME.

<a name="start-with-the-evidence"></a>[Exact rates](../../release/tables/table2_performance.csv) · [Methods](AUDIT.md#single-gpu-throughput) · [GPU energy](AUDIT.md#time-and-electricity-can-favor-different-hosts) · [Mixture pilot](SOLUBILIZATION.md)

## Checks at 1 µs

<a name="a-diagnostic-test-of-the-bilayer-neighbor-list"></a><a name="what-a-passing-micelle-comparison-looks-like"></a>[Neutral micelles](DRIFT.md#neutral-micelles) passed all 15 required checks provisionally. [Both bilayer settings](DRIFT.md#the-1-µs-bilayer-comparison) failed against a shared stock control. Each system had one start. Six additional micelle checks were inconclusive. P gives the steps between inner-list refreshes.

<a name="what-the-energy-files-reveal"></a>[Drift tests](DRIFT.md#micelle-comparisons) · <a name="keeping-the-next-step-on-the-gpu"></a>[Supported inputs](ENGINE.md#which-build-applies) · <a name="why-sparsity-matters"></a>[Charged solver limitations](AUDIT.md#charged-systems-and-exploratory-mixtures)

The [earlier drift study plan](drift-study/README.md) specifies a 2×1 bilayer. The newer target is 2×2.

<a name="technical-index"></a>**Planning documents**

[Validation plan](GROMACS-validation.md) · [Plan PDF](GROMACS-validation.pdf) · [NVIDIA figure companion](NVIDIA-figure-companion.pdf) · [Benchmark matrix](benchmark-matrix.json) · [Figure kit](figure-kit.zip) · [Design brief](REDESIGN.md) · [Release style](PUBLIC-RELEASE-STYLE.md)
