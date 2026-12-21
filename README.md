# Faster Dynamics for GROMACS

<a name="keeping-the-next-step-on-the-gpu"></a>V71.4-SC13 keeps neighbor searches, forces and integration on one NVIDIA GPU for selected neutral Martini 3 systems. Both 2×2 bilayers reached 1 µs.

<a name="start-with-the-evidence"></a><a name="throughput-against-stock-gromacs"></a>[Benchmarks](docs/validation/README.md) · [How it works](docs/validation/ENGINE.md) · <a name="technical-index"></a>[Supported inputs](docs/validation/ENGINE.md#which-build-applies)

**Experimental.** Use a fresh working directory. General production use remains unverified.

## Architecture walkthrough (2:54, silent)

[![How much of a simulation step can stay on the GPU? Watch the 2:54 silent walkthrough](docs/validation/media/architecture-v6-poster.png)](https://github.com/aaltamimi2/faster-dynamics/raw/main/docs/validation/media/gmx5x_architecture_v6.mp4)
https://github.com/user-attachments/assets/5afe7955-0165-4b40-bdfc-6c34858cd57f
[Watch MP4 (2:54, silent)](https://github.com/aaltamimi2/faster-dynamics/raw/main/docs/validation/media/gmx5x_architecture_v6.mp4) · [Beat-timed transcript](docs/validation/media/transcript_v6.md) · [26-beat contact sheet](docs/validation/media/contact_sheet_v6.png) · [Virtual-site GPU detail](docs/validation/media/virtual_sites_v6.png) · [Director's brief](docs/validation/ARCHITECTURE-VIDEO-V6.md)

Stock GROMACS already runs forces on the GPU, and often the update too. In one example schedule the CPU launches all 50 steps, pressure control needs it on 20, and the neighbor search on 1. Faster Dynamics moves search, coupling, and cholesterol virtual-site updates onto the GPU and submits each eligible block with one launch. Diagram motion is schematic and measures nothing; the mixture pilot and four-GPU survey used earlier build V71.3, and only the RTX 4090 and RTX 5090 rows used the same board for both engines.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/systems-narrow.png">
  <img src="docs/validation/figures/systems.png" alt="Three earlier periodic cells, each scaled separately. The original 5,259-bead bilayer and 67,566-bead neutral micelles are shown at 100 ns. The separate 90,483-bead ionic system is shown at 20 ns.">
</picture>

[Earlier trajectories](docs/validation/SYSTEMS.md#what-changes-over-a-trajectory) · The bilayer shown here is the original 1×1 cell. <a name="why-sparsity-matters"></a>A separate solver ran the ionic micelles.

## What the tests show

<a name="what-the-energy-files-reveal"></a>In the [2×2 study](docs/validation/DRIFT.md), mean area per lipid differed by at most 0.020% from stock GROMACS 2025.4. For the surfactant bilayer, the drift difference depended on the analysis method and reference intervals. Structural checks remain open.

<a name="a-diagnostic-test-of-the-bilayer-neighbor-list"></a>An earlier build failed both 1 µs tests of the smaller bilayer. <a name="what-a-passing-micelle-comparison-looks-like"></a>Neutral micelles passed provisionally. The charged solver failed synthetic drift and restart tests.

[Surfactant pilot](docs/validation/SOLUBILIZATION.md) · [Reproduce the figures](docs/validation/REPRODUCE.md)
