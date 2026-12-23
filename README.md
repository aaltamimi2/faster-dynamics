# Faster Dynamics for GROMACS

<a name="keeping-the-next-step-on-the-gpu"></a>GPU-resident CUDA-graph execution for coarse-grained Martini 3 simulations in GROMACS 2026.4 — keeping neighbor search, Spatial Hash-Directory (`SHD`) pair forces, barostat/thermostat coupling, Two-Tier Sparse-Ewald PME (`direct` + `3.4 nm` `SPME`), constraints, and virtual-site updates on one NVIDIA GPU.

<a name="start-with-the-evidence"></a><a name="throughput-against-stock-gromacs"></a><a name="technical-index"></a>**[How it works](docs/validation/ENGINE.md)** · **[Benchmarks & validation (`V76`)](docs/validation/README.md)** · **[All-atom CUDA solver (`aa-gpu-kernel`)](https://github.com/aaltamimi2/faster-dynamics/tree/aa-gpu-kernel)**

**Current official release:** Unified **`V76.1b`** (`patches/gromacs-05a553da8a-gmx5x-v76_1b.patch`, SHA-256 `f1f3af3432a98cd9c645e9a76b1f696d12767299c9040145728afc9e73811973`; multi-arch container `gmx5x_v76_1b_f1f3af34_sm70-90.sif`, SHA-256 `5feaddc26a74a85f428330a4a2ccb1b016762d3303891b6a518427c4b97b633f`). The standalone all-atom CHARMM36/TIP3P CUDA solver lives separately on branch [`aa-gpu-kernel`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-gpu-kernel).

## Architecture walkthrough (2:54, silent)

https://github.com/user-attachments/assets/6f374b40-165e-4bde-9a77-7ea4742c349a

Stock GROMACS already runs forces on the GPU, and often the update too, but CPU-orchestrated step scheduling, neighbor search, and barostat/thermostat coupling bottleneck Martini 3 coarse-grained simulations. **Faster Dynamics `V76`** moves neighbor-list construction (`DeviceBricks`), nonbonded pair forces (`SHD` + fused exclusions), Two-Tier Sparse-Ewald PME, coupling, constraints, and virtual-site updates onto the GPU and launches each eligible block inside a single CUDA graph.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/systems-narrow.png">
  <img src="docs/validation/figures/systems.png" alt="Representative Martini 3 periodic cells: a skin-lipid bilayer, neutral surfactant micelles, and an ionic micelle benchmark.">
</picture>

<a name="why-sparsity-matters"></a>Three representative Martini 3 periodic cells: a skin-lipid bilayer, neutral surfactant micelles, and an ionic micelle benchmark.

## Unified `V76` Release Highlights

- **Single multi-arch patch (`sm_70`..`sm_90`):** Applies cleanly (`--fuzz=0`) to upstream GROMACS [`05a553da8a`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64) with **`0` compiler warnings and `0 / 516` production register spills** across all six CUDA architectures (`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, CUDA `12.2.2 -Werror`).
- **Complete Martini 3 coarse-grained coverage:** Neutral and charged (`|q| = 1..4`, zwitterions, gemini surfactants, charged closed-triangle rigid rings) Reaction-Field and Two-Tier Sparse-Ewald PME (`direct` + `3.4 nm` `SPME`, `M <= 16,384`), fluid & skin-lipid membranes (`POPC:DOPE`, `POPC:POPG`, `SC13`), wide boxes (`N > 131,072` 31-bit addressing), generalized `C-rescale` / `V-rescale` schedules, and Swarm-CG.
- **Independent multi-architecture qualification (`PI-signed 2026-12-22`):**
  - **Force, scheduling, and restart verification (`LYRA`):** `91/91` PASS on `sm_89` (`RTX 4080`), `87/87` PASS on `sm_70` (`Expanse V100`), `3/3` `SHD + PME/SPME` step-0 bead-by-bead forces vs exact FP64 (`relF = 1.31–1.35e-6`, `100×` closer to FP64 than Stock CPU PME), and **`11/11`** binary-`.cpt` `SHD` graph-vs-direct replay PASS across `RTX 4080` (`76 SMs`), `Expanse V100` (`80 SMs`), and bare-metal `Euler RTX 4000 Ada` (`48 SMs`, ratios `0.72–1.14`, limit `10.0`).
  - **Thermodynamic & energy-drift verification (`OPUS`, `scorer_v18`):** `7/7` fluid membranes PASS on `Expanse V100` (`42` runs, `12.6M` steps; `0` systematic diffs across 88 checks; `SC13` within `1.3σ` of 3-run `Stock 2026.4`); `8/9` auto-pure bulk rows PASS on `sm_89` (`54` runs, `16.2M` steps: `7/7` charged RF/PME/SPME PASS + neutral `B_rf` with `verlet-buffer-pressure-tolerance = 0.1` PASS `-1.1 ± 0.2 / 1k` beads; within `0.8σ` of 3-run `Stock 2026.4`).
  - **Bare-metal production parity & throughput:** On `Euler RTX 4000 Ada` (`48 SMs`), `6/6` `350 ns` paired production runs agree across **`48/48`** matched `50–350 ns` energy/T/P/Box/Volume/Density metrics within `<= 1.71σ` (`0` `> 2σ` outliers) at **`12.89–26.99 µs/day`**, with `2/2` real `SIGTERM` preemption (`exit 99`) -> auto `-cpi -append` resumes verified on `SHD` (`+17%` to `+113%` faster than the prior GPU-resident baseline on `Euler`, and `+27%` to `+101%` faster on `Expanse V100`).

See **[V76-UNIFIED.md](docs/validation/V76-UNIFIED.md)** for the full signed validation summary and production scope limits, **[ENGINE.md](docs/validation/ENGINE.md)** for architecture details, **[patches/README.md](patches/README.md)** and **[release/README.md](release/README.md)** for cryptographic manifests, and **[REPRODUCE.md](docs/validation/REPRODUCE.md)** to build and run `V76`.
