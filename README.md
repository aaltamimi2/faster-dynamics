# Faster Dynamics for GROMACS

Faster Dynamics is a set of experimental CUDA patches for **Martini 3 molecular dynamics on a single NVIDIA GPU**. It keeps the simulation state on the GPU between output steps, so the CPU spends less time coordinating thousands of short calculations.

In a skin lipid bilayer, moving cholesterol updates onto the GPU and replaying steps together cut the time from **104.3 to 17.1 µs per step** in an early [RTX 4070 Ti SUPER experiment](results/public_v70/timing_A_v2026.4.json). A later optimization ran **10.89× faster** than tuned GROMACS 2026.4 on an RTX 4080 SUPER, yet **all three pairs failed temperature and energy-drift checks**.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/systems-narrow.png">
  <img src="docs/validation/figures/systems.png" alt="Full periodic cells with solvent, all lipids, surfactants and ions. The 5,259-bead bilayer and 67,566-bead neutral system were sampled at 100 ns. The 90,483-bead ionic system was sampled at 20 ns.">
</picture>

*Figure 1. The final saved frame is at 100 ns for* **a** *the bilayer and* **b** *neutral micelles, and at 20 ns for* **c** *ionic micelles. Each projection has its own scale. Pale blue marks water, warm gray marks tails and gold marks cholesterol. Terracotta and navy distinguish positive sites and chloride. [Coordinates](results/public_samples_abc/) · [Color key and trajectories](docs/validation/SYSTEMS.md).*

[Engine changes](docs/validation/ENGINE.md) · [Systems](docs/validation/SYSTEMS.md) · [Energy and density](docs/validation/DRIFT.md) · [Benchmark audit](docs/validation/AUDIT.md) · [Reproduce the figures](docs/validation/REPRODUCE.md)

[Proposed drift experiments](docs/validation/drift-study/README.md) compare the original bilayer with the production 2×1 system and separate the Martini and rigid-water controls.

## Keeping the next step on the GPU

The neutral path checks that every bead carries zero charge in both topology states, then keeps forces, motion and coupling on one GPU. The charged path uses a separate electrostatics solver.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/engine-narrow.png">
  <img src="docs/validation/figures/engine.png" alt="The host checks the input and writes scheduled output. CUDA graphs replay neighbor, force and update work. C04-D changes the charged solver and failed drift and restart checks.">
</picture>

*Figure 2.* **a** *The GPU replays steps between outer searches, 25 for A and 50 for B, with more frequent pruning.* **b** *Zero charge on every site removes the reaction-field terms.* **c** *C04-D replaces the PME grid with sparse Ewald sums. It failed synthetic drift and restart checks. [What each path computes](docs/validation/ENGINE.md#what-runs-where).*

| Workload | What took time | What changed |
|---|---|---|
| A · Lipid bilayer | Frequent CPU updates for constrained cholesterol | GPU virtual sites and LINCS keep short steps together. |
| B · Neutral micelles | Moving neighbor data and synchronizing pressure updates | Spatial sorting puts nearby beads together. Shorter indices reduce traffic and GPU reductions handle coupling. |
| C · Ionic micelles | A mesh calculation for 1,156 charged sites among 90,483 beads | A separate patch sums Ewald contributions directly over charged sites. This changes the numerical method. |

Skipping reaction-field arithmetic alone made the measured nonbonded kernel **slower** in A and B. The largest changes affected how often the CPU and GPU waited for each other and how much data the GPU moved. [See the profiling evidence, numerical risks and supported inputs](docs/validation/ENGINE.md).

## Throughput depends on the workload

On the four hosts tested, the highest membrane rate was **97.38 µs/day on the RTX 4090**. For the neutral surfactant it was **92.77 µs/day on the RTX 5090**. These are medians of six timed intervals per configuration. For that surfactant, the 5090 host also recorded about 67% more GPU joules per simulated nanosecond than the 4090 host. Inputs and host configurations differ. [Inspect the power measurements](docs/validation/AUDIT.md#time-and-electricity-can-favor-different-hosts).

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/throughput-narrow.png">
  <img src="docs/validation/figures/throughput.png" alt="Across the measured V71.3 hosts the RTX 4090 led on the bilayer and DMSO, while the RTX 5090 led on neutral micelles, water and branched amphiphiles. DMSO was unscheduled on the 3090 and 5090.">
</picture>

*Figure 3. V71.3 ran 108 timed intervals across 18 configurations. Each bar shows a six-trial median and the whisker spans the range. The execution report calls H1 an H100 NVL, while the plan says SXM. The two missing DMSO cells were unscheduled. [Exact rates](docs/validation/data/rates.csv) · [Comparison limits](docs/validation/AUDIT.md#single-gpu-throughput).*

**The 1 µs bilayer check failed for both V71.3 variants.** P4 and P8 both failed the Lennard-Jones energy test against the two stock controls. P4 also failed on two box lengths, and P8 on angle energy and chain order. [VAL-S2-A scores](results/public_val_s2_a_20261219/score_long_A.json) · [Per-observable verdicts](results/public_val_s2_a_20261219/rows_A.tsv).

A separate stress test covered 20 neutral surfactant systems over **12.35 µs**. Four systems exceeded the original neighbor capacity. All four completed after the capacity increased from 144 to 192 entries per bead. [See every system, including the earlier failures](docs/validation/AUDIT.md#twenty-surfactant-systems).

## What the energy files reveal

The ordinary total energy fluctuates around a narrow range in these temperature- and pressure-controlled runs. The conserved quantity includes contributions from the coupling algorithms. Its upward drift is easy to miss if you look only at total energy.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/drift-narrow.png">
  <img src="docs/validation/figures/drift.png" alt="All three conserved quantities rise over time. The fitted per-bead slopes are +1.187500 for A, +0.082060 for B and +0.074774 for C. Total-energy traces are shown on separate scales.">
</picture>

*Figure 4. The conserved quantity rises in all three NPT runs.* **a** *V71.3 P4 and* **b** *V71.3 P10 each span 100 ns.* **c** *C04-D ends at 20 ns in both saved files despite its 21 ns filename. Each plot has its own vertical scale. Signed slopes in kJ mol⁻¹ bead⁻¹ ns⁻¹ use every frame. [Values and fit windows](docs/validation/DRIFT.md).*

The bilayer’s slope per bead is about **14.5 times** that of the neutral surfactant. Their whole-box slopes are much closer. Water makes up 96% of B’s beads and 47% of A’s, so per-bead normalization alone cannot tell us which molecular interaction causes the drift.

## How fast was the fastest bilayer run?

On one RTX 4080 SUPER, the experimental V72D-slim patch reduced the median step time from **117.55 to 10.75 µs** against tuned GROMACS 2026.4. All 30 structural checks passed. Only 54 of 72 thermodynamic checks passed. Changing the stock neighbor-list policy also changed the sign of the drift.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/controls-narrow.png">
  <img src="docs/validation/figures/controls.png" alt="V72D-slim reached a median 10.89×. Compared with dynamic stock, temperature and mean conserved-energy increments exceeded both limits in each pair. Only dynamic stock had negative drift.">
</picture>

*Figure 5.* **a** *The median of three paired throughput ratios is 10.89×.* **b** *Mean increments change sign between dynamic stock and V72D-slim. The single static-list run provides a diagnostic.* **c** *Temperature and drift exceed their limits in every 64 ns pair. [Inspect each comparison](docs/validation/DRIFT.md#the-64-ns-bilayer-comparison).*

## Start with the evidence

- **Evaluating a system?** Check the [input restrictions and patch history](docs/validation/ENGINE.md#which-build-applies). Current evidence covers selected single-GPU coarse-grained systems. All-atom performance, million-particle scaling and multi-GPU acceleration remain open.
- **Checking the results?** [Regenerate the figures](docs/validation/REPRODUCE.md) from the deposited files on a CPU. The original benchmark starts are incomplete, so a fresh production rerun has additional prerequisites.
- **Planning comparisons?** See the [audit and open questions](docs/validation/AUDIT.md). Historical results have their own controls. The four-host experiment has no measured speedup against stock.

> [!CAUTION]
> Use isolated working directories. Older V70 and C03 have a known periodic-boundary defect and restart hazards. C04-D failed its restart comparisons. No build here has established general production equivalence.

---

## Technical index

- **Patches (apply one to unmodified GROMACS `05a553da8ab70cec2657bb669adbc3927ba42d64`; never stack):**
  - [V71.4 O1 (`splitCap=192`, neutral RF)](patches/gromacs-05a553da8a-gmx5x-v71.4-rf.patch) · [V71.3 (neutral RF, 4-GPU benchmarked build)](patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch) · [C04-D (experimental sparse Ewald / PME)](patches/gromacs-05a553da8a-gmx5x-c04d-sparse-ewald.patch) · [V72D-slim (experimental System A `10×` RF)](patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch) · [Frozen V70](patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) · [Frozen C03](patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch)
- **Guides & archived reports:** [RF walkthrough](docs/RF_CHANGES_EXPLAINED.md) · [Build & run RF](docs/RF_SPEEDUP.md) · [RF validation report](FINAL_REPORT.md) · [C03 build](notes/astra_c03_build.md) · [C03 validation report](FINAL_REPORT_SYSC.md) · [Validation plan](docs/validation/GROMACS-validation.md) · [Benchmark matrix](docs/validation/benchmark-matrix.json)
- **Verify figures & public receipts on CPU:**
  ```bash
  OPENBLAS_NUM_THREADS=1 python3 -B docs/validation/tools/render.py --check
  python3 -B docs/validation/tools/test_figures.py
  python3 -B -I -S src/astra_public_check.py
  python3 -I -B -S src/astra_c_public_check.py --through cohort
  python3 -B -I -S src/astra_v72d_slim_receipt.py results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json
  ```
