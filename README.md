# Faster Dynamics for GROMACS

<a name="keeping-the-next-step-on-the-gpu"></a>GPU-resident CUDA-graph execution for coarse-grained Martini 3 simulations in GROMACS 2026.4 — keeping neighbor search, pair forces, barostat/thermostat coupling, electrostatics, and cholesterol virtual-site updates on one NVIDIA GPU for **4.1×–11.2×** same-board speedups over stock GROMACS.

<a name="start-with-the-evidence"></a><a name="throughput-against-stock-gromacs"></a><a name="technical-index"></a>**[How it works](docs/validation/ENGINE.md)** · [Benchmarks & validation](docs/validation/README.md) · [All-atom CUDA solver (`aa-gpu-kernel`)](https://github.com/aaltamimi2/faster-dynamics/tree/aa-gpu-kernel)

**Experimental.** Use a fresh working directory. The `main` branch hosts the unified GROMACS 2026.4 coarse-grained patch (`V73`, `b89ec619`) alongside archived benchmark builds; the standalone all-atom CHARMM36/TIP3P CUDA solver lives separately on branch `aa-gpu-kernel`.

## Architecture walkthrough (2:54, silent)

https://github.com/user-attachments/assets/6f374b40-165e-4bde-9a77-7ea4742c349a

Stock GROMACS already runs forces on the GPU, and often the update too. In one example schedule the CPU launches all 50 steps, pressure control needs it on 20, and the neighbor search on 1. Faster Dynamics moves search, coupling, and cholesterol virtual-site updates onto the GPU and submits each eligible block with one launch. Diagram motion is schematic and measures nothing; the 20-surfactant throughput comparison uses separate RTX 4090 hosts (`V71.3`/`V71.4`), the four-GPU survey used earlier build `V71.3`, and the pairlist-buffer ablation ran strictly same-board on one RTX 4090 (`V71.4-SC13`).

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/systems-narrow.png">
  <img src="docs/validation/figures/systems.png" alt="Three earlier periodic cells, each scaled separately. The original 5,259-bead bilayer and 67,566-bead neutral micelles are shown at 100 ns. The separate 90,483-bead ionic system is shown at 20 ns.">
</picture>

<a name="why-sparsity-matters"></a>Three representative Martini 3 periodic cells: a skin-lipid bilayer, neutral surfactant micelles, and an ionic micelle benchmark.

## What the tests show

- **Zero-shortening pairlist ablation (same RTX 4090, `r_c = 1.10 nm` unchanged):** Even with two-tier pruning completely disabled at stock's full `1.84 nm` outer radius, GPU residency alone delivers **4.15×** (surfactant), **3.37×** (SC13 bilayer), and **4.63×** (bulk water) — **88.7%–93.4%** of per-step wall-time saved. Adding GROMACS's own two-tier `calcVerletBufferSize` split (`P=10`, `r_inner = 1.26–1.27 nm`) lifts throughput to **4.05×–6.91×** while conserving NVT energy **8.5×–10,600× better** than Stock `v2026.4` (`0 / 3.06B` outer misses, `0.15–0.59 ppm` inner misses, `< 0.3%` 100 ns NPT structural parity).
- **Neutral surfactants (`20` pure + `33` binary) & skin-lipid membranes (`1 µs`):** Zero engine bias across `16` non-flip pure systems (`mean ΔP = +0.0018`, `median |ΔP| = 0.0198`, box within `0.007%`, potential energy within `0.041%`, `8.6×–9.7×` RTX 4090 throughput); SC13 bilayer area per lipid within `0.002%–0.020%` of stock (`51.2–52.5` vs `11.8–12.0 µs/day`); paired four-GPU survey (`V71.3`) **8.3× [7.9–8.7]** on RTX 4090 and **11.2× [11.0–11.4]** on RTX 5090.
- **Unified coarse-grained engine (`V73`, `b89ec619`, experimental):** Consolidates neutral RF, charged RF (`|q| = 1..4` gemini surfactants & zwitterions), neutral & charged membranes (`SC13`, `POPC`, `POPC:POPG`), Swarm-CG, and Two-Tier Sparse-Ewald PME (`M <= 16,384`) into one patch. Dual-arch `sm_89` + `sm_86` `G-0` (`120/120`) and `G-1` (`127/127`) PASS, `G-3.6` neutral zero-regression `2/2` PASS, `G-2.3 v2` restart family PASS (`p = 0.621`), and `26/26` `2–4 ns` terminal endpoints match the FP64 oracle within `0.000891 bar`; full charged long-trajectory ensemble certification remains open.

<a name="what-the-energy-files-reveal"></a><a name="a-diagnostic-test-of-the-bilayer-neighbor-list"></a><a name="what-a-passing-micelle-comparison-looks-like"></a>See **How it works** above for architecture sections, pairlist-buffer ablation figures, unified `V73` build & audit records, walkthrough media, and reproduction guides.
