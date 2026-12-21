# Faster Dynamics for GROMACS

<a name="keeping-the-next-step-on-the-gpu"></a>V71.4-SC13 keeps neighbor searches, forces, coupling, and cholesterol virtual-site updates on one NVIDIA GPU for neutral Martini 3 reaction-field systems — achieving **8.3×–11.2×** same-board speedups over stock GROMACS 2026.4.

<a name="start-with-the-evidence"></a><a name="throughput-against-stock-gromacs"></a><a name="technical-index"></a>**[How it works](docs/validation/ENGINE.md)** · [Benchmarks & validation](docs/validation/README.md)

**Experimental.** Use a fresh working directory. General production use remains unverified.

## Architecture walkthrough (2:54, silent)

https://github.com/user-attachments/assets/6f374b40-165e-4bde-9a77-7ea4742c349a

Stock GROMACS already runs forces on the GPU, and often the update too. In one example schedule the CPU launches all 50 steps, pressure control needs it on 20, and the neighbor search on 1. Faster Dynamics moves search, coupling, and cholesterol virtual-site updates onto the GPU and submits each eligible block with one launch. Diagram motion is schematic and measures nothing; the 20-surfactant throughput comparison uses separate RTX 4090 hosts (V71.3/V71.4), the four-GPU survey used earlier build V71.3, and only the RTX 4090 and RTX 5090 survey rows used the same board for both engines.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/systems-narrow.png">
  <img src="docs/validation/figures/systems.png" alt="Three earlier periodic cells, each scaled separately. The original 5,259-bead bilayer and 67,566-bead neutral micelles are shown at 100 ns. The separate 90,483-bead ionic system is shown at 20 ns.">
</picture>

<a name="why-sparsity-matters"></a>Three representative Martini 3 periodic cells: a skin-lipid bilayer, neutral surfactant micelles, and an ionic micelle benchmark (separate solver).

## What the tests show

- **Neutral surfactants (`20` pure + `33` binary mixtures):** Zero engine bias across the `16` non-flip pure systems (`mean ΔP = +0.0018`, `median |ΔP| = 0.0198`, seed noise `σ = 0.0245`), matched box lengths within `0.007%`, potential energies within `0.041%`, and `8.6×–9.7×` throughput on RTX 4090 (`83.87` vs `9.14 µs/day` median).
- **Skin-lipid membranes (`1 µs`):** Mean area per lipid agreed within `0.002%` (pure bilayer) and `0.020%` (bilayer + surfactant) of stock GROMACS 2025.4, with `51.2–52.5` vs `11.8–12.0 µs/day` on one RTX 4090.
- **Same-board four-GPU survey (V71.3):** Paired speedups of **8.3× [7.9–8.7]** on RTX 4090 and **11.2× [11.0–11.4]** on RTX 5090.

<a name="what-the-energy-files-reveal"></a><a name="a-diagnostic-test-of-the-bilayer-neighbor-list"></a><a name="what-a-passing-micelle-comparison-looks-like"></a>See **[How it works](docs/validation/ENGINE.md)** for full architecture sections, supported inputs, walkthrough transcript & contact sheet, validation reports, and reproducibility instructions.
