# Faster Dynamics for GROMACS

Faster Dynamics is a set of experimental CUDA patches for **Martini 3 molecular dynamics on a single NVIDIA GPU**. It keeps the simulation state on the GPU between output steps, so the CPU spends less time coordinating thousands of short calculations.

In a skin lipid bilayer, moving cholesterol updates onto the GPU and replaying steps together cut the time from **104.3 to 17.1 µs per step** in an early [RTX 4070 Ti SUPER experiment](../../results/public_v70/timing_A_v2026.4.json). A later optimization ran **10.89× faster** than tuned GROMACS 2026.4 on an RTX 4080 SUPER, yet **all three pairs failed temperature and energy-drift checks**.

<picture>
  <source media="(max-width: 660px)" srcset="figures/systems-narrow.png">
  <img src="figures/systems.png" alt="Full periodic cells with solvent, all lipids, surfactants and ions. The 5,259-bead bilayer and 67,566-bead neutral system were sampled at 100 ns. The 90,483-bead ionic system was sampled at 20 ns.">
</picture>

*Figure 1. Final frames from the [public simulations](../../results/public_samples_abc/). Each box fills its panel at its own scale. Water is pale blue, hydrocarbon regions purple, cholesterol gold, charged surfactant sites orange and chloride blue. [Explore the trajectories and color key](SYSTEMS.md).*

[Engine changes](ENGINE.md) · [Systems](SYSTEMS.md) · [Energy and density](DRIFT.md) · [Benchmark audit](AUDIT.md) · [Reproduce the figures](REPRODUCE.md)

[Proposed drift experiments](drift-study/README.md) compare the original bilayer with the production 2×1 system and separate the Martini and rigid-water controls.

## Keeping the next step on the GPU

The neutral path checks that every bead carries zero charge in both topology states, then keeps forces, motion and coupling on one GPU. The charged path uses a separate electrostatics solver.

<picture>
  <source media="(max-width: 660px)" srcset="figures/engine-narrow.png">
  <img src="figures/engine.png" alt="The host verifies input and writes output. A CUDA graph prepares neighbors, computes pair and bonded forces, advances the system and reuses device state.">
</picture>

*Figure 2. In the neutral runs, the GPU replays 25 steps between outer neighbor searches for the membrane and 50 for the neutral surfactant. List pruning still occurs within each interval.*

| Workload | What took time | What changed |
|---|---|---|
| A · Lipid bilayer | Frequent CPU updates for constrained cholesterol | GPU virtual sites and LINCS keep short steps together. |
| B · Neutral micelles | Moving neighbor data and synchronizing pressure updates | Spatial sorting puts nearby beads together. Shorter indices reduce traffic and GPU reductions handle coupling. |
| C · Ionic micelles | A mesh calculation for 1,156 charged sites among 90,483 beads | A separate patch sums Ewald contributions directly over charged sites. This changes the numerical method. |

Skipping reaction-field arithmetic alone made the measured nonbonded kernel **slower** in A and B. The largest changes affected how often the CPU and GPU waited for each other and how much data the GPU moved. [See the profiling evidence, numerical risks and supported inputs](ENGINE.md).

## Throughput depends on the workload

On the four hosts tested, the highest membrane rate was **97.38 µs/day on the RTX 4090**. For the neutral surfactant it was **92.77 µs/day on the RTX 5090**. These are medians of six timed intervals per configuration. For that surfactant, the 5090 host also recorded about 67% more GPU joules per simulated nanosecond than the 4090 host. Inputs and host configurations differ. [Inspect the power measurements](AUDIT.md#time-and-electricity-can-favor-different-hosts).

<picture>
  <source media="(max-width: 660px)" srcset="figures/throughput-narrow.png">
  <img src="figures/throughput.png" alt="V71.3 single-GPU medians on RTX 3090, RTX 4090, H100 NVL and RTX 5090 across the membrane, neutral micelles, water, DMSO and a branched amphiphile.">
</picture>

*Figure 3. V71.3 ran 108 timing trials across 18 configurations. The stock GROMACS runs for this campaign are on hold. [Exact rates and ranges](data/rates.csv) · [What can be compared](AUDIT.md#single-gpu-throughput)*

A separate stress test covered 20 neutral surfactant systems over **12.35 µs**. Four systems exceeded the original neighbor capacity. All four completed after the capacity increased from 144 to 192 entries per bead. [See every system, including the earlier failures](AUDIT.md#twenty-surfactant-systems).

## What the energy files reveal

The ordinary total energy fluctuates around a narrow range in these temperature- and pressure-controlled runs. The conserved quantity includes contributions from the coupling algorithms. Its upward drift is easy to miss if you look only at total energy.

<picture>
  <source media="(max-width: 660px)" srcset="figures/drift-narrow.png">
  <img src="figures/drift.png" alt="All three conserved quantities rise over time. The fitted per-bead slopes are +1.187500 for A, +0.082060 for B and +0.074774 for C. Total-energy traces are shown on separate scales.">
</picture>

*Figure 4. Signed slopes in kJ mol⁻¹ bead⁻¹ ns⁻¹, fitted to every recorded energy sample. A and B use V71.3. C uses C04-D and ends at 20 ns in both files despite its 21 ns filename. Each trace represents one run. [Raw values and fit windows](DRIFT.md).*

The bilayer’s slope per bead is about **14.5 times** that of the neutral surfactant. Their whole-box slopes are much closer. Water makes up 96% of B’s beads and 47% of A’s, so per-bead normalization alone cannot tell us which molecular interaction causes the drift.

## How fast was the fastest bilayer run?

On one RTX 4080 SUPER, the experimental V72D-slim patch reduced the median step time from **117.55 to 10.75 µs** against tuned GROMACS 2026.4. All 30 structural checks passed. Only 54 of 72 thermodynamic checks passed. Changing the stock neighbor-list policy also changed the sign of the drift.

<picture>
  <source media="(max-width: 660px)" srcset="figures/controls-narrow.png">
  <img src="figures/controls.png" alt="The paired dynamic stock control has negative drift. The candidate and one shared static stock control have positive drift.">
</picture>

*Figure 5. A separate 64 ns experiment. Bars summarize arithmetic means. The 10.89× timing result is the median of the three paired ratios. The shared static control helps diagnose the discrepancy. The original comparison still fails. [Inspect each pair](DRIFT.md#the-64-ns-bilayer-comparison).*

## Start with the evidence

- **Evaluating a system?** Check the [input restrictions and patch history](ENGINE.md#which-build-applies). Current evidence covers selected single-GPU coarse-grained systems. All-atom performance, million-particle scaling and multi-GPU acceleration remain open.
- **Checking the results?** [Regenerate the figures](REPRODUCE.md) from the deposited files on a CPU. The original benchmark starts are incomplete, so a fresh production rerun has additional prerequisites.
- **Planning comparisons?** See the [audit and open questions](AUDIT.md). Historical results have their own controls. The four-host experiment has no measured speedup against stock.

> [!CAUTION]
> Use isolated working directories. Older V70 and C03 have a known periodic-boundary defect and restart hazards. C04-D failed its restart comparisons. No build here has established general production equivalence.

---

**Validation materials · 19 December 2026**  
This page previews the [landing-page redesign](REDESIGN.md) using evidence through [92c64c7](https://github.com/aaltamimi2/faster-dynamics/commit/92c64c7920d59e57912d2103e538d6e572ea8008). The original [validation plan](GROMACS-validation.md), [PDF](GROMACS-validation.pdf), [matrix](benchmark-matrix.json), [NVIDIA figure companion](NVIDIA-figure-companion.pdf) and [figure kit](figure-kit.zip) remain available as planning documents.
