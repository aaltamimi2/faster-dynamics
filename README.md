# Faster Dynamics for GROMACS

<a name="keeping-the-next-step-on-the-gpu"></a>The V71.4 patch keeps neighbor searches, forces and integration on one NVIDIA GPU for selected neutral Martini 3 simulations.

<a name="start-with-the-evidence"></a><a name="throughput-against-stock-gromacs"></a>[Benchmarks](docs/validation/README.md) · [How it works](docs/validation/ENGINE.md) · <a name="technical-index"></a>[Supported inputs](docs/validation/ENGINE.md#which-build-applies)

**Experimental.** Use a fresh working directory. General production use remains unverified.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/systems-narrow.png">
  <img src="docs/validation/figures/systems.png" alt="Full periodic cells with solvent, all lipids, surfactants and ions. The 5,259-bead bilayer and 67,566-bead neutral system were sampled at 100 ns. The 90,483-bead ionic system was sampled at 20 ns.">
</picture>

[Explore the systems](docs/validation/SYSTEMS.md) · Each box has its own scale. <a name="why-sparsity-matters"></a>The ionic micelles used a separate experimental solver.

## What the tests show

All 16 surfactant simulations assigned to this build finished, including four systems that previously exceeded the neighbor-list limit.

<a name="a-diagnostic-test-of-the-bilayer-neighbor-list"></a><a name="what-a-passing-micelle-comparison-looks-like"></a>The four-GPU survey timed the previous neutral build on one device at a time. In separate 1 µs tests of that build, neutral micelles passed provisionally and both bilayer settings failed. The experimental charged solver failed synthetic drift and restart tests.

<a name="what-the-energy-files-reveal"></a>[Energy drift](docs/validation/DRIFT.md) · [Surfactant pilot](docs/validation/SOLUBILIZATION.md) · [Reproduce the figures](docs/validation/REPRODUCE.md)
