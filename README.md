# Faster Dynamics for GROMACS

<a name="keeping-the-next-step-on-the-gpu"></a>V71.4-SC13 keeps neighbor searches, forces and integration on one NVIDIA GPU for selected neutral Martini 3 systems. Both 2×2 bilayers reached 1 µs.

<a name="start-with-the-evidence"></a><a name="throughput-against-stock-gromacs"></a>[Benchmarks](docs/validation/README.md) · [How it works](docs/validation/ENGINE.md) · <a name="technical-index"></a>[Supported inputs](docs/validation/ENGINE.md#which-build-applies)

**Experimental.** Use a fresh working directory. General production use remains unverified.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/systems-narrow.png">
  <img src="docs/validation/figures/systems.png" alt="Three earlier periodic cells, each scaled separately. The original 5,259-bead bilayer and 67,566-bead neutral micelles are shown at 100 ns. The separate 90,483-bead ionic system is shown at 20 ns.">
</picture>

[Earlier trajectories](docs/validation/SYSTEMS.md#what-changes-over-a-trajectory) · The bilayer shown here is the original 1×1 cell. <a name="why-sparsity-matters"></a>A separate solver ran the ionic micelles.

## What the tests show

<a name="what-the-energy-files-reveal"></a>In the [2×2 study](docs/validation/DRIFT.md), mean area per lipid differed by at most 0.020% from stock GROMACS 2025.4. For the surfactant bilayer, the drift difference depended on the analysis method and reference intervals. Structural checks remain open.

<a name="a-diagnostic-test-of-the-bilayer-neighbor-list"></a>An earlier build failed both 1 µs tests of the smaller bilayer. <a name="what-a-passing-micelle-comparison-looks-like"></a>Neutral micelles passed provisionally. The charged solver failed synthetic drift and restart tests.

[Surfactant pilot](docs/validation/SOLUBILIZATION.md) · [Reproduce the figures](docs/validation/REPRODUCE.md)
