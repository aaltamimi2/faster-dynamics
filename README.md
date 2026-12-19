# Faster Dynamics for GROMACS

Faster Dynamics is a set of experimental CUDA patches for **Martini 3 molecular dynamics on one NVIDIA GPU**. A small lipid bilayer, neutral micelles and ionic micelles each exposed a different bottleneck in GROMACS.

On an RTX 4070 Ti SUPER, historical builds ran **6.12×, 5.24× and 6.58×** as fast as their respective GROMACS 2026.4 controls. The most useful comparison for a long run comes from the neutral micelles. In a separate 1 µs test, V71.3 simulated **57.27 µs/day** against **11.26** for stock and passed all 15 required checks. That result is preliminary. Both bilayer variants failed the long test, and the ionic solver changed how electrostatics were computed.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/systems-narrow.png">
  <img src="docs/validation/figures/systems.png" alt="Full periodic cells with solvent, all lipids, surfactants and ions. The 5,259-bead bilayer and 67,566-bead neutral system were sampled at 100 ns. The 90,483-bead ionic system was sampled at 20 ns.">
</picture>

*Figure 1. The final saved frame is at 100 ns for* **a** *the bilayer and* **b** *neutral micelles, and at 20 ns for* **c** *ionic micelles. Each projection has its own scale. Pale blue marks water, warm gray marks tails and gold marks cholesterol. Terracotta and navy distinguish positive sites and chloride. [Coordinates](results/public_samples_abc/) · [Color key and trajectories](docs/validation/SYSTEMS.md).*

[Engine changes](docs/validation/ENGINE.md) · [Systems](docs/validation/SYSTEMS.md) · [Energy and density](docs/validation/DRIFT.md) · [Benchmark audit](docs/validation/AUDIT.md) · [Reproduce the figures](docs/validation/REPRODUCE.md)

[Proposed drift experiments](docs/validation/drift-study/README.md) compare the original bilayer with the production 2×1 system and separate the Martini and rigid-water controls.

## Keeping the next step on the GPU

One nanosecond takes 50,000 steps at a 20 fs timestep. Saving just 10 µs of coordination on each step saves half a second per nanosecond. The patches keep coordinates, forces, coupling and neighbor lists on the GPU and replay recurring work as a CUDA graph. The host still validates inputs and writes scheduled output.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/engine-narrow.png">
  <img src="docs/validation/figures/engine.png" alt="The host checks the input and writes scheduled output. CUDA graphs replay neighbor, force and update work. C03 uses explicit Ewald sums and fails direct force agreement with fixed-mesh PME.">
</picture>

*Figure 2.* **a** *The GPU replays steps between outer searches, 25 for A and 50 for B, with more frequent pruning.* **b** *Zero charge on every site removes the reaction-field terms.* **c** *C03 replaces the PME mesh with explicit Ewald sums. Its 6.58× timing includes the change of solver. [What each path computes](docs/validation/ENGINE.md#what-runs-where).*

| Workload | What took time | What changed |
|---|---|---|
| A · Lipid bilayer | Frequent CPU updates for constrained cholesterol | GPU virtual sites and LINCS keep short steps together. |
| B · Neutral micelles | Moving neighbor data and synchronizing pressure updates | Spatial sorting puts nearby beads together. Shorter indices reduce traffic and GPU reductions handle coupling. |
| C · Ionic micelles | A mesh calculation for 1,156 charged sites among 90,483 beads | A separate patch sums Ewald contributions directly over charged sites. This changes the numerical method. |

Skipping zero-charge arithmetic alone actually slowed the measured force kernel on both neutral systems. The [illustrated engine walkthrough](docs/validation/ENGINE.md) starts with stock and patched timings in **µs per step**, then follows the work from neighbor search through output.

### Why the ionic case sped up

Only **1.28% of the beads** in C carry charge. Stock particle mesh Ewald (PME) spreads those charges onto a tuned 128³ grid, transforms the grid, solves for the long-range field and interpolates forces back. C03 gathers just the 578 positive sites and 578 chloride ions. It computes screened interactions between charged sites and sums 1,300 reciprocal modes to recover the long-range forces. All 90,483 beads still participate in the short-range Lennard-Jones calculation.

In a separate profile against stock `main`, the mesh kernels cost **217.06 µs/step**. The two explicit Ewald groups cost **30.11 µs/step**. Those times overlap with other work. Keeping the integration loop on the GPU also reduced transfers and idle time. **C03 failed the direct force comparison to fixed-mesh PME**, even though its charged-site forces were closer to an independent, converged Ewald calculation on the starting configuration. [See both algorithms and both accuracy tests](docs/validation/ENGINE.md#how-c03-computes-electrostatics).

## Throughput against stock GROMACS

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/paired-narrow.png">
  <img src="docs/validation/figures/paired.png" alt="Stock 2026.4 and patched rates in µs/day. The paired RTX 4070 Ti SUPER ratios are 6.12× for A, 5.24× for B and 6.58× for C. A separate RTX 4080 SUPER test gave 10.89×. Single 1 µs runs gave 3.50× and 3.65× on A and 5.08× on B.">
</picture>

*Figure 3. Longer bars mean more simulated time per day.* **a** *Three trials per engine, ratio of median rates.* **b** *Median of three within-pair ratios on another GPU.* **c** *Complete wall time of one 1 µs run per configuration, including both segments where applicable. The two A settings share a tuned stock control. The number after P gives the inner-list refresh interval in steps.* [Timing data](docs/validation/data/paired-timing.csv) · [1 µs runs](results/public_val_s2_a_20261219/throughput.json) · [Stock configurations](docs/validation/AUDIT.md#historical-comparisons-with-stock)

The [four-host survey](docs/validation/AUDIT.md#single-gpu-throughput) answers a separate question. It measured V71.3 on the RTX 3090, 4090, 5090 and H100, with six trials in each of 18 configurations. Its stock runs are still missing. The 4090 host led on A, while the 5090 host led on B and used [about 67% more GPU energy per simulated nanosecond](docs/validation/AUDIT.md#time-and-electricity-can-favor-different-hosts) on that workload.

**The 1 µs bilayer check failed for both V71.3 variants.** P4 and P8 both failed the Lennard-Jones energy test against the two stock controls. P4 also failed on two box lengths, and P8 on angle energy and chain order. [VAL-S2-A scores](results/public_val_s2_a_20261219/score_long_A.json) · [Per-observable verdicts](results/public_val_s2_a_20261219/rows_A.tsv).

The [20-surfactant comparison](docs/validation/AUDIT.md#twenty-surfactant-systems) spans **12.35 µs** of patched simulation. Four systems that exceeded the original neighbor-list capacity completed after the limit increased from 144 to 192 entries per bead. The median of the 20 patched/stock rate ratios was **9.14×**. Different RTX 4090 hosts and timing windows make this a descriptive comparison. The stock audit remains blocked on reproducibility checks.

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

## What a passing micelle comparison looks like

Both micelles show positive drift. The tests ask how far the patch moved a particular observable from its stock reference. Each row below shows that difference against the tolerance used in the original experiment.

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/micelles-narrow.png">
  <img src="docs/validation/figures/micelles.png" alt="The preliminary neutral drift difference uses 60% of its allowance. The three ionic differences use about 20 to 22% of their limits against tuned stock. Changing to the fixed-grid dynamic-list control reverses the ionic verdict.">
</picture>

*Figure 6. Signed candidate minus stock differences in kJ mol⁻¹ bead⁻¹ ns⁻¹. Each green interval spans its own tolerance around zero. The neutral test used a fitted slope. The ionic tests used mean increments.* [All values and thresholds](docs/validation/data/micelle-criteria.csv) · [Full comparison](docs/validation/DRIFT.md#micelle-comparisons)

**B · Neutral micelles.** At 1 µs the fitted drift rose from +0.063181 to +0.082235. The **+0.019053** change was inside ±0.031591, even though the absolute slope increased by 30%. The temperature difference was −0.001 K. All 15 required tests passed, with six additional observables inconclusive. There was one start and no static-list control. [Read the preliminary score](docs/validation/DRIFT.md#neutral-micelles)

**C · Ionic micelles.** C03 passed thermodynamic and structural checks in all three 50 ns pairs against tuned stock `main`. Changing the reference for pair 1 to fixed-grid stock with dynamic pruning increased the drift difference to **10.7 times the limit**. Those repeats shared a starting state and seed. The C04-D trajectory in Figure 4 belongs to a later build whose synthetic drift and restart tests failed. [Compare all five controls](docs/validation/DRIFT.md#ionic-micelles)

## Start with the evidence

- **Evaluating a system?** Check the [input restrictions and patch history](docs/validation/ENGINE.md#which-build-applies). Current evidence covers selected single-GPU coarse-grained systems. All-atom performance, million-particle scaling and multi-GPU acceleration remain open.
- **Checking the results?** [Regenerate the figures](docs/validation/REPRODUCE.md) from the deposited files on a CPU. The original benchmark starts are incomplete, so a fresh production rerun has additional prerequisites.
- **Planning comparisons?** See the [audit and open questions](docs/validation/AUDIT.md). Historical results have their own controls. The four-host experiment has no measured speedup against stock.

> [!CAUTION]
> Use isolated working directories. Older V70 and C03 have a known periodic-boundary defect and restart hazards. C04-D failed its restart comparisons. No build here has established general production equivalence.

---

## Technical index

- **Patches (apply one to unmodified GROMACS `05a553da8ab70cec2657bb669adbc3927ba42d64`; never stack):**
  - [V71.4 O1 (`splitCap=192`, neutral RF)](patches/gromacs-05a553da8a-gmx5x-v71.4-rf.patch) · [V71.3 (neutral RF, four single-GPU hosts)](patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch) · [C04-D (experimental sparse Ewald)](patches/gromacs-05a553da8a-gmx5x-c04d-sparse-ewald.patch) · [V72D-slim (experimental System A `10×` RF)](patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch) · [Frozen V70](patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) · [Frozen C03](patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch)
- **Guides & archived reports:** [RF walkthrough](docs/RF_CHANGES_EXPLAINED.md) · [Build & run RF](docs/RF_SPEEDUP.md) · [RF validation report](FINAL_REPORT.md) · [C03 build](notes/astra_c03_build.md) · [C03 validation report](FINAL_REPORT_SYSC.md) · [Validation plan](docs/validation/GROMACS-validation.md) · [Benchmark matrix](docs/validation/benchmark-matrix.json)
- **Verify figures & public receipts on CPU:**
  ```bash
  OPENBLAS_NUM_THREADS=1 python3 -B docs/validation/tools/render.py --check
  python3 -B docs/validation/tools/test_figures.py
  python3 -B -I -S src/astra_public_check.py
  python3 -I -B -S src/astra_c_public_check.py --through cohort
  python3 -B -I -S src/astra_v72d_slim_receipt.py results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json
  ```
