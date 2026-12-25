# Faster Dynamics for GROMACS

<a name="keeping-the-next-step-on-the-gpu"></a>GPU-resident CUDA-graph execution for coarse-grained Martini 3 simulations in GROMACS 2026.4 — keeping neighbor search, Spatial Hash-Directory (`SHD`) pair forces, barostat/thermostat coupling, Two-Tier Sparse-Ewald PME (`direct` + `3.4 nm` `SPME`), constraints, and virtual-site updates on one NVIDIA GPU.

<a name="start-with-the-evidence"></a><a name="throughput-against-stock-gromacs"></a><a name="technical-index"></a>**[How it works](docs/validation/ENGINE.md)** · **[CG-V78 Certificate (`V78-UNIFIED.md`)](docs/validation/V78-UNIFIED.md)** · **[6-Card Roofline (`V78`)](docs/validation/GPU_NORMALIZED_EFFICIENCY_V78.md)** · **[All-atom CUDA solver (`aa-v2` / `aa-v3`)](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v2)**

**Current official release:** Unified **`CG-V78`** (`v78_rc4_55ac5f27`, PI-signed `2026-12-25` — [`patches/gromacs-05a553da8a-gmx5x-v78_rc4_55ac5f27.patch`](patches/gromacs-05a553da8a-gmx5x-v78_rc4_55ac5f27.patch), SHA-256 `55ac5f270aa95caac9129f1f0413342484efe3ab7b4583acad52ec82d3508bee`; multi-arch container `gmx5x_v78_rc4_55ac5f27_sm70-90.sif`, SHA-256 `59f7d948c943661c16c88e31d5c1342177d39b8baf5f0f48c701988ba14f7dbf`; sealed certificate [`docs/validation/V78-UNIFIED.md`](docs/validation/V78-UNIFIED.md), SHA-256 `a31086edf6a79456bcbea10d628acd438b0a4efa88c8fbef728da4f25f5d8a95`).
- **6-Card Single-SHA Zero-Waiver Qualification (`RELEASE_QUAL_GATE_PASS 95/95`, `6,008/6,008` `0`-spill kernels across `sm_70..sm_90`, `FAST_MATH=OFF`):** `LYRA` `6/6` real hardware cards (`RTX 4080`, `V100`, `A4500`, `70W SFF Ada`, `A100`, `H100` — `5` architectures) + `36/36` GPU mesh renewal + `270,264`-bead neutral (`110`-bead chains) + `SURF1263` (`187,563` beads, `105`-bead chains) PASS; `OPUS` `54/54` single-SHA drift PASS (`46/46` RTX 4080 + `7/7` V100 + `270,264`-bead `20 fs`, `0` remarks); `KIRA` `72`-row 6-card roofline `1.065×–1.242×` geomean over `V77` (`69/72` faster; `4.4×–34×` over Stock `2028.0-dev` on `5` native Linux cards; RTX 4080 is WSL2-only with no Stock ratio claimed).
- **Mandatory Scope & Limits (verbatim with [`V78-UNIFIED.md`](docs/validation/V78-UNIFIED.md)):**
  - Leave `GMX5X_SHD_EXTRA_BRICKS` and `GMX5X_PRUNE` unset (`CUDA_DISABLE_PTX_JIT=1`).
  - Tiny cubic boxes (`< 8.0 nm` shortest height on `76–132` SMs / `< 10.0 nm` on `48–56` SMs at inner radius `1.29 nm`, `+2.7 nm` per `+1 nm` larger inner radius) require `GMX5X_NB=i16`. **Swarm-CG fits (`5.5–5.9 nm`) stay on sealed `V77` (`kit_v3`) / `V73` production until `CG-V79`** (no Swarm-CG speedup is claimed for `V78`).
  - Charged boxes with PME where `>= ~4,000` charges gather in a single aggregate can stop fail-closed (`exit 83`, flag `0x80000` `charge_brick_lists_full`, shared with `V77`) before writing wrong forces and can continue from checkpoint (`GMX5X_SHD_EXTRA_BRICKS` does not change charge lists).
  - Previous official releases [`V77`](docs/validation/V77-UNIFIED.md) and [`V76.1b`](docs/validation/V76_1B-UNIFIED.md) remain intact. The standalone all-atom CUDA solver lives separately on branches [`aa-v2`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v2) and [`aa-v3`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v3).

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
