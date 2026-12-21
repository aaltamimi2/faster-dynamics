[Faster Dynamics](../../README.md) / [Benchmarks](README.md) / Engine

# Why these coarse-grained simulations can run faster

In the bilayer, stock GROMACS waited for the CPU to update constrained cholesterol. In the neutral micelles, the GPU already updated positions and spent much of each step computing pair forces. These profiles show how the earlier V70 and C03 builds worked.

## Sections

1. **[Where each step goes](#where-each-step-goes)** — Elapsed time, GPU kernels, and CPU wait breakdowns.
2. **[What runs where](#what-runs-where)** — Step-by-step comparison of stock GROMACS vs. Faster Dynamics GPU-only loop.
3. **[A · Skin-lipid membrane & virtual sites](#a--why-cholesterol-matters-in-a-small-membrane)** — Moving cholesterol triangle constraints and `VS3OUT` virtual sites to the GPU.
4. **[B · Neutral surfactant neighbor lists](#b--why-a-mostly-water-box-behaves-differently)** — Compact GPU neighbor search, dual-list pruning, pairlist-buffer ablation, and failure modes.
5. **[C · Sparse electrostatics](#c--what-changes-when-128-of-the-sites-carry-charge)** — How sparse Ewald handles low-charge-density Martini systems.
6. **[Unified engine (`V73`), supported inputs & versioned patches](#which-build-applies)** — Single unified CG patch, topology guards, and qualification scope.
7. **[Walkthrough media, validation reports & all-atom branch](#walkthrough-media-and-validation-reports)** — Video download, beat-timed transcript, pairlist ablation, unified `V73` audit, and standalone `aa-gpu-kernel` branch.

## Where each step goes

On an RTX 4070 Ti SUPER, pair forces alone took 38.89 µs per step in the neutral micelles. The bars separate elapsed time, GPU kernels and CPU timers.

<picture>
  <source media="(max-width: 660px)" srcset="figures/stepcost-narrow.png">
  <img src="figures/stepcost.png" alt="A falls from 104.324 to 17.053 microseconds per step while summed GPU kernels barely change. B falls from 156.994 to 29.843. Its nonbonded kernels fall from 38.888 to 16.804. Earlier stock CPU times include waits.">
</picture>

Figure 1. Times in µs per 20 fs step. A compares stock GROMACS 2026.4 with V70 P8. B compares stock `main` (05a553d) with V70 P10. Panel c uses earlier stock CPU timers.

In A, elapsed time fell **87.27 µs** while the sum of GPU durations fell only **0.86 µs**. The GPU took over work from the CPU. In B, nonbonded kernels saved **22.08 µs** alongside reductions in list traffic and host waits. Both results combine several changes.

**The three clocks overlap.** CPU waits include GPU activity. Kernels on separate streams can run together. Adding these times would count some work twice.

[All 64 kernel entries, counts and durations](data/neutral-kernels.csv) · [Original profile](../../results/public_v70/profile_kernels.tsv) · [Timing trials](../../notes/astra_phase4_results.md)

<details>
<summary>Converting times to µs/step</summary>

At 20 fs per step, one simulated nanosecond takes 50,000 steps. Saving 10 µs per step saves half a second per simulated nanosecond.

**How to read the clocks.** The elapsed bars use the median performance rates in three unprofiled trials per engine. At 20 fs, 1 µs of simulation takes 50 million steps, so wall µs/step = 1,728 ÷ simulated µs/day. GPU rows come from separate captures. Each kernel contributes its total nanoseconds divided by 2,001 evaluations and by 1,000, including the steps on which it never ran.

</details>

In ionic micelles the stock particle mesh Ewald (PME) calculation spans the entire box. C03 changed the electrostatics solver and failed its direct force comparison with fixed-mesh PME.

<picture>
  <source media="(max-width: 660px)" srcset="figures/charged-narrow.png">
  <img src="figures/charged.png" alt="The ionic system takes 416.338 microseconds per step on stock main and 65.566 on C03. Stock mesh kernels sum to 217.057. Explicit sparse and reciprocal kernels sum to 30.108. Idle gaps and overlap are accounted for separately.">
</picture>

Figure 2. Times in µs per 20 fs step. Stock `main` (05a553d) includes short-range Coulomb work in the pair kernel. C03 P10 separates that work from Lennard-Jones (LJ) forces. Elapsed rates come from unprofiled trials.

Time without an active kernel fell from **143.629 to 0.809 µs per step**. These gaps can include copies, host work and synchronization. A short trace omits much scheduled output and cannot assign the savings to a single CPU function.

[All groups and overlap terms](data/ionic-profile.csv) · [Stock trace](../../results/astra_sysC/public/stock.json) · [C03 trace](../../results/astra_sysC/public/c03p10j16-gates.json)

<details>
<summary>Ionic trace overlap</summary>

The two captures each cover 1,000 intervals between successive short-range kernel starts. Stock covers steps 14,000–14,999 and C03 covers steps 1,000–1,999. Subtract overlapping work from summed GPU durations to get the time with at least one active kernel. Adding gaps gives the traced interval up to rounding.

</details>

### Which stock version is in each figure?

The [benchmark index](README.md) compares throughput with **GROMACS 2026.4**. The archived kernel traces use 2026.4 for A and development `main` at [05a553d](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64) for B and C.

These are historical measurements. The 1 µs V71.3 runs and the 4080 SUPER V72D-slim timing have their [own controls and verdicts](AUDIT.md#historical-comparisons-with-stock). There is no matched, component-level 2026.4 trace for B or C in these records.

<details>
<summary>Stock builds and input files</summary>

| System | Stock release | Stock µs/step | Patched µs/step | Ratio | Kernel breakdown |
|---|---|---:|---:|---:|---|
| A · V70 P8 | [2026.4](../../results/public_v70/timing_A_v2026.4.json) | 104.324 | 17.053 | 6.118× | Figure 1a |
| B · V70 P10 | [2026.4](../../results/public_v70/timing_B_v2026.4.json) | 155.699 | 29.695 | 5.243× | Timing only |
| B · V70 P10 | [main](../../results/public_v70/timing_B_main.json) | 156.994 | 29.843 | 5.261× | Figure 1b |
| C · C03 P10 | [2026.4](../../results/astra_sysC/public/c03p10j16-v2026.4-paired.json) | 431.359 | 65.545 | 6.581× | Timing only |
| C · C03 P10 | [main](../../results/astra_sysC/public/c03p10j16-main-paired.json) | 416.338 | 65.566 | 6.350× | Figure 2 |

</details>

### What the CPU timers cover

The [stock CPU study](../RF_CHANGES_EXPLAINED.md) recorded elapsed medians of 103.07 µs per step on A and 152.72 on B. It grouped several waits together and lacks matching patched CPU timers. Missing counters cannot establish that an operation was free.

<details>
<summary>CPU timers and V70 work</summary>

The last column shows where the work moved. Figure 1 counts each shared kernel once.

| Operation or wait | A stock CPU µs/step | B stock CPU µs/step | Where it goes in V70 |
|---|---:|---:|---|
| Outer search and sorting | 9.04 | 20.57 | Sort, pack and search on device, 2.27 A / 3.68 B |
| State copy wait | Grouped | 64.53 | Keep positions and velocities on device |
| Pair-force wait | Grouped | 21.36 | Join two GPU work streams before the update |
| GPU launches | Grouped | 21.19 | Submit a captured sequence of steps |
| Coordinate and force buffers | Grouped | 9.31 | Reuse device arrays and clear during update |
| Remaining overhead | Grouped | 7.52 | Host still schedules blocks and handles files |
| **Subtotal of preceding five rows** | **46.72** | **123.91** | Separate patched CPU counters unavailable |
| Spread virtual-site forces | 6.42 | Absent | Part of the 4.509 µs A update |
| Leap-frog and scaling | 6.84 | GPU | Shares A update, B fused update costs 4.351 µs |
| LINCS constraints | 26.35 | Absent | Shares A update |
| Construct virtual sites | 6.66 | Absent | GPU construction, sometimes fused |
| Kinetic energy, virial, coupling and related work | 0.99 | 7.89 | A reduction, B fused update, plus scale and random draws |
| Trajectory writing | 0.06 | 0.34 | Host at output boundaries |

“Grouped” identifies a single combined stock timer in the public summary. The raw wallcycle logs, a matching set of patched CPU timers and separate costs for thermostat, barostat, center-of-mass removal, host EDR writes and checkpoint serialization are unavailable here. The small snapshot and setup kernels in Figure 1 omit disk I/O. For C, the trace’s “Other” category includes unseparated work. A dash or a missing timer never implies that the physical operation was free.

</details>

## What runs where

<picture>
  <source media="(max-width: 660px)" srcset="figures/engine-narrow.png">
  <img src="figures/engine.png" alt="The host validates input and handles output. Neighbor, pair and bonded calculations join before the resident update. Only A and B have zero charge on every bead. C03 uses sparse Ewald.">
</picture>

*Figure 3. Arrows show dependencies. Scheduling, force calculation and the numerical model change at different points. The 6.58× label refers to the separate C03 comparison with 2026.4.*

### A step in stock GROMACS

Stock 2026.4 handled the nonlinear virtual sites and constraint triangles in A on the CPU. B ran the update on the GPU, but pressure coupling every five steps brought velocity data back to the host. The thermostat acted every ten steps.

<details>
<summary>Five stages of a stock step</summary>

1. **Decide what is due.** The host knows the absolute step, current box and output schedule. It decides whether the step needs a new neighbor list, pressure tensor, coupling, energy, trajectory frame or checkpoint. These decisions affect which quantities must be available on each device.
2. **Find and prepare neighbors.** The stock clustered nonbonded implementation (NBNxM) packs coordinates in spatial order and builds a buffered list. On the measured CUDA path, groups of eight beads and split cluster pairs let many GPU lanes share coordinate loads. Masks reject exclusions and distant pairs. A lane can load data and do distance arithmetic even if it eventually contributes zero force.
3. **Evaluate forces.** Pair kernels select force-only or force-and-energy work as scheduled. Bonded terms can run separately. C adds a short-range electrostatic term and the reciprocal PME calculation. Both contributions must arrive before integration. Forces on constructed particles must be redistributed.
4. **Advance and couple.** Leap-frog updates half-step velocities and positions. Constraints, virtual sites, kinetic-energy reductions and box scaling introduce ordering requirements. A’s nonlinear virtual sites and constraint triangles prevented stock 2026.4 GPU update. B already ran GPU update, but its five-step pressure cadence required host velocity data around pressure steps and the virial on them. Its temperature cadence was ten steps.
5. **Preserve the state being reported.** Stock exposes the correct coordinates, box, velocities, energies and checkpoint state at the requested step. Current-step output can precede integration. A faster implementation must capture that state before overwriting it, even if it writes the file later.

The [stock path audit](../../notes/astra_gpu_pipeline.md) links the dispatch and step-loop source for each build. The GROMACS manuals cover [GPU task assignment](https://manual.gromacs.org/documentation/2026.4/user-guide/mdrun-performance.html), [integration and coupling](https://manual.gromacs.org/documentation/2026.4/reference-manual/algorithms/molecular-dynamics.html) and [constraints](https://manual.gromacs.org/documentation/2026.4/reference-manual/algorithms/constraint-algorithms.html).

</details>

### How the patch changes that sequence

<picture>
  <source media="(max-width: 660px)" srcset="figures/layout-narrow.png">
  <img src="figures/layout.png" alt="A spatial ordering groups nearby cells in memory. A wider neighbor list feeds a narrower one. The membrane update handles virtual-site forces and constrained triangles. One graph submission replays several dependent steps.">
</picture>

*Figure 4. The sorting sketch uses two dimensions for clarity. The triangle illustrates dependencies only. The graph sketch contrasts repeated host submissions with submission of a captured block. Stock can also use CUDA graphs where its task assignments and schedule allow them.*

The opt-in loop checks the original GROMACS input (TPR), topology, box, schedule, force forms and device. An archived job can request `-update cpu` for initialization and then update on the GPU. Check the execution log to see which engine ran.

Neighbor search, forces and integration can now share GPU-resident state. Bonded work can overlap LJ. Both branches must finish before integration. Scheduled output still needs the correct pre-update state in original particle order.

<details>
<summary>A 25-step GPU cycle</summary>

| Dependency | What the resident loop does | Why it matters |
|---|---|---|
| Start of a search period | Wrap positions, calculate cell keys, sort, gather coordinates and remap topology | Subsequent kernels can work in local memory order. Output must recover original particle order. |
| Inner refresh | Prune the wider list synchronously at the prescribed offsets | Keep fewer candidate pairs on ordinary steps. A missing outer pair cannot be restored by pruning. |
| Force fork | Evaluate LJ on one stream while another handles bonded terms and, on C03, the staged charge work | The shorter branch can overlap the longer one. |
| Force join | Combine forces and the requested virial and energy terms | No particle may integrate a partially accumulated force. |
| Integrate | On A, spread virtual-site forces and solve constrained triangles. On B, combine leap-frog, force clearing and coupling | Reduce extra memory passes and launches. |
| Couple and reconstruct | Reduce kinetic tensors, apply V-rescale and C-rescale when due, remove linear center-of-mass momentum, reconstruct sites after relevant scaling | Preserve the step’s coupling order and the geometry of the next force evaluation. |
| Record and replay | Stage double-precision energy records, prepare stochastic draws and replay the appropriate CUDA graph | Keep recurring work off the host while retaining distinct energy, pressure and output steps. |

**The 25-step example.** In A P8, the outer list rebuilds at step 0 and again at 25. The inner list refreshes at offsets 0, 8, 16 and 24. The last interval is only one step long. B P10 uses 0, 10, 20, 30 and 40 before the next search at 50. Changing P8 to P4 changes list age and cost while keeping the timestep at 20 fs. The [V70 results](../../FINAL_REPORT.md) report four captured graphs, allowing different step schedules. The first and last evaluations, output boundaries and checkpoints still require special handling.

**The numerical contract.** The device generates stochastic inputs with the GROMACS ThreeFry stream and advances the random state with the schedule. Small differences in reduced kinetic energy can change a scaling factor even with the same random variate. A stores separate bath information and scales the membrane plane and normal separately. B uses isotropic scaling. A compact FP64 energy record in a ring buffer lets the host flush records through GROMACS. Its precision says nothing by itself about pair forces, pressure or restart fidelity.

</details>

## A · Why cholesterol matters in a small membrane

### Optimizing the bilayer

A contains just 5,259 sites, including 96 cholesterol molecules. Their `VSITE3OUT` positions depend on a cross product of two displacement vectors. On a force step the implementation must distribute each constructed site's force to its parents. The integrated parent triangle must satisfy its LINCS distance constraints. Only then can the next virtual position be reconstructed consistently, including any scaling of the box.

The stock host spent **46.27 µs/step** on spreading, update, constraints and construction combined. In V70 the main fused update cost **4.509 µs**, and separate construction and spreading kernels added **0.193 µs** amortized. This removes a recurring dependency from a box small enough that the GPU otherwise runs out of independent work. The different timing boundaries preclude treating 46.27 ÷ 4.70 as an isolated kernel speedup.

#### From the first working loop to V72D-slim

**V72D-slim P9 reached 10.892× on the RTX 4080 SUPER.** Temperature and drift failed in every timed pair. An earlier force variant changed force words at 4,499 of 5,259 sites and stopped before timing.

The [slim verification](../../notes/astra_v72d_slim_formal.md) retained 168 kernel comparisons and a separate compiler-resource failure. The [64 ns study](DRIFT.md#the-64-ns-bilayer-comparison) passed 30/30 structural checks and failed 18/72 thermodynamic checks. The older [improper-dihedral audit](../../notes/neon_a_improper_audit_20261217.md) also found slow cholesterol relaxation. It could not rule out a systematic offset. The [proposed drift experiments](drift-study/README.md) describe controls for size and sampling effects. A larger box alone gives no guarantee of improved conservation.

<details>
<summary>Bilayer trials through V72D</summary>

An [early paired prototype](../../notes/astra_native_status.md) cut a stock `main` step from 107.094 to 19.273 µs. It already showed the hazard of reference choice. In its 25 ns check, drift was −1.20609 with tuned stock, +1.17397 with outer-list-only stock and +1.18425 with the prototype. V70 integrated the constrained update, GPU search, coupling and replay paths measured in Figure 1. The V71.3 boundary correction described below preceded a second series of A-specific optimizations.

The next table follows the [RTX 4080 SUPER experiments](../../notes/astra_s3_a_kernels.md). Read each line within its own comparison. Most variants ran once for 150,000 steps between controls. The fixed-coordinate force test timed a smaller unit of work. Changes of a few thousandths of a microsecond cannot be resolved by these screens.

| Experiment | What changed | Observed cost in µs/step | Decision |
|---|---|---:|---|
| V72A force-path test, P8 | Compact lists, then a faster approximation to the reciprocal of squared distance | 8.314 → 7.168 → 6.275 | Computing and caching image codes raised cost to 7.121. Keep ordinary periodic images. |
| V72A integrated, P8 | Combine the list and LJ work with four-lane cholesterol triangle handling | 17.252 → 13.788 | Carry the combined path into the next comparison. |
| V72B, P8 | Change work scheduling and random-number preparation, then add a stable cell sort | 13.788 → 13.139 → 12.733 | A single-block reduction regressed to 13.092. |
| V72C, P8 | Use 128-thread hybrid reductions, carry temperature groups through the permutation and remap topology earlier | 12.845 → 12.118 → 12.115 → 12.058 | Remap while search runs. Keep the force join. |
| V72C, refresh sweep | Replace P8 with P9 or P10 and recalculate buffer sizes | 11.980 → 11.761 or 11.820 | P9 used a 1.245 nm inner radius. It advanced to a separate scheduling test. |
| V72D, P9 | Prepare triangle velocities early, defer reduction, or combine both | Control 11.850, early 11.417, deferred 12.152, both 11.731 | Early preparation won this screen. |
| V72D-slim, P9 | Remove the unused deferred path and disable refresh-velocity hoisting | Stock 117.545, patch 10.755 | Formal 64 ns trials. Median paired ratio 10.892×. **Thermodynamics failed.** |

In this table “reciprocal” in the LJ kernel means an arithmetic operation on distance. It has no relation to reciprocal-space electrostatics. The LJ test evaluates the cutoff before using the approximation. Another search experiment saved at most a fraction of a microsecond per search in its best median and lost on other inputs. A force variant changed force words on 4,499 of 5,259 sites when the compiler reordered the squared-distance arithmetic. It stopped before timing. These rejected variants matter because fused multiply-add order, box wrapping and constraint reduction order can all move a long trajectory.

</details>

## B · Why a mostly water box behaves differently

Of B’s 67,566 beads, **65,179 are water**. The box has no cholesterol triangles. Stock already performs the coordinate update on the GPU. The challenge is feeding the force kernel useful neighbors and avoiding the repeated trips back to the host for pressure coupling.

### Building the neutral neighbor list

**First isolate the obvious shortcut.** In a reaction-field (RF) input with zero charge at *every* site in both topology states, each Coulomb term contains a zero product of charges. The [minimal RF ablation](../../patches/ablation-neutral-rf-elecnon-only.patch) selected the no-electrostatics kernel with the original input. Its median force-only times **rose from 11.52 to 12.10 µs on A and 36.67 to 41.07 µs on B**. This [2,000-step diagnostic](../../notes/astra_gpu_pipeline.md) measures one kernel. The full approach changes the data layout, list algorithm and scheduling together.

A spatial sort brings many nearby beads together in memory. On the eligible packed path a 16-bit offset replaces a 32-bit neighbor index. The outer search finds candidate pairs, the inner refresh prunes the rows, and the force kernel still checks the 1.1 nm cutoff.

<details>
<summary>Spatial sorting and list lifetime</summary>

1. **Give a bead a local address.** Interleave bits of the three cell indices to form a Morton key. A radix sort places many spatial neighbors close together. Gather positions and remap bonded indices. Nearby addresses let a group of GPU threads reuse coordinate data, though neighboring cells across a periodic boundary can still be far apart in memory.
2. **Wrap by modular subtraction.** On the large packed path a bead has three 32-bit unsigned fractional coordinates. Along a box dimension of length $L$, the nearest-image displacement is the signed interpretation of the wrapped 32-bit difference multiplied by $L/2^{32}$. For example, the displacement from 0.98 to 0.02 of a box is +0.04 of that box. This saves repeated floating-point wrap logic. Rounding at cell faces and consistency after scaling still matter.
3. **Store a shorter neighbor address.** A signed 16-bit offset replaces a 32-bit absolute index on the eligible layout. Duplicated padding handles circular wrap. This halves the bytes per stored index. It does not halve the total memory traffic, which also includes coordinates, force-field parameters and output. Both ends of the list must agree on stride and offset range.
4. **Give each list a lifetime.** Use the stock Verlet-buffer estimator with the actual geometry and a divided pressure-error budget. The outer search finds candidates and applies exclusions. A synchronous prune emits short active rows. A pair must still pass the 1.1 nm force cutoff. The estimator predicts a bound under its model. Contact audits and thermodynamic comparisons test its consequences.
5. **Consume the rows.** The LJ kernel uses bead types to obtain coefficients, evaluates the distance and inverse powers, and accumulates force. Steps requiring potential or virial must also produce those terms. Concurrent bonded work joins before integration. On B, a fused leap-frog kernel clears consumed force storage and performs coupling work in 4.351 µs/step.

</details>

| V70 schedule | Outer radius and period | Inner radius and period | Interaction cutoff |
|---|---|---|---|
| A P8 | 1.411 nm every 25 steps | 1.224 nm every 8 steps within a block | 1.100 nm |
| B P10 | 1.843 nm every 50 steps | 1.257 nm every 10 steps | 1.100 nm |
| C03 P10, LJ only | 1.849 nm every 50 steps | 1.280 nm every 10 steps | 1.100 nm |

The [A/B list settings](../../FINAL_REPORT.md) and [C03 plan](../../notes/astra_sysC_method.md) are specific to these runs. C03 handles long-range charge separately.

#### What the successive trials taught us

A pressure-budget split reversed the sign of the drift. Velocity prediction also failed the drift check. Other trials exposed a vector-load mismatch and a water-specific variant that failed structural tests. A tenfold improvement over 156.994 µs would allow 15.699 µs for the *entire* step. The V70 LJ kernel alone occupied 16.804 µs. Further launch savings alone could not meet that target with the measured force kernel.

<details>
<summary>Neutral trials 22–48</summary>

The [contact and timing record](../../notes/astra_b_contact_audit.md) tracks each measured path. The early pilots lasted 50,000 steps with a reset at 5,000. They guide implementation choices and include changes that did not survive.

| Trial | Hypothesis and observation | Consequence |
|---|---|---|
| 22 | Split the pressure budget evenly. Drift was −0.1073 versus +0.0835 for tuned stock. | Reject the split. |
| 25 → 26 → 28 | Introduce compact offsets, write them directly during pruning, then improve fractional packing after coupling. Rates rose from 44.35 to 48.80 to 50.00 µs/day. | Avoid a temporary 32-bit list conversion that cost 1.82 µs/step. |
| 31 → 33 → 34 | Reusing initial masks cost more in search than it saved in pruning. Shorter padding, oriented subcells and buffer changes reached about 51.8 µs/day. | Count work at both ends of the list. |
| 36 → 37 → 38 | Longer refresh intervals with velocity prediction reached 54.04 µs/day in one pilot. Drift rejected the quarter-lifetime forecast. Other variants disagreed with the static reference. | Test both stock policies. |
| 39 | Keep fractional coordinates resident and allocate 98% of the pressure budget to the outer list, with no forecast. | Drift +0.08245 fell within 10% of both controls. |
| 42 → 43 | A vector load read eight offsets where the producer wrote four. A separate water-specific variant failed structural tests. | Reject both, for distinct reasons. |
| 46 → 47 → 48 | Fine-column search, compact rows, short-prune v2 then v3, updated coupling loads and common dispatch. | Single longer screens cost 30.492, 29.730 and 30.259 µs/step. The final V70 paired median was 29.843. |

</details>

#### Check what the fast list missed

Across 10,001 diagnostic frames on B, the list audit counted 18,612 missed directed contacts among about 32.4 billion, or **0.574 per million**. The mean conceals the dependence on how old the list is.

The list missed 15,520 contacts nine steps after pruning and none in the first six steps.

<details>
<summary>Missed contacts by list age</summary>

| Steps since prune | 0–5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|
| Missed directed contacts | 0 | 12 | 304 | 2,776 | 15,520 |
| Per million at that age | 0 | 0.00370 | 0.09379 | 0.85646 | 4.78827 |

</details>

A brief cutoff crossing late in a list’s lifetime can give a small force error. A wrong-cell assignment at rebuild can remove many pairs at once. Capacity overflow is a third problem, detected by an explicit abort. Those mechanisms require different tests.

#### Separating GPU residency from two-tier list pruning (same-board RTX 4090 ablation)

In the walkthrough video (`~1:00`), the inner pairlist is shown feeding pair forces (`r_c = 1.10 nm` unchanged). A controlled same-board RTX 4090 ablation ([**full Pairlist Buffer Ablation report**](PAIRLIST-ABLATION.md)) disables two-tier pruning completely (`GMX5X_PRUNE=50`) and evaluates forces at stock GROMACS's full `1×1` outer Verlet radius (`1.841–1.843 nm`), proving that **88.7%–93.4% of per-step wall-time saved comes from GPU residency, CUDA graphs, and fused updates — not from shortening the list**:

<img src="figures/pairlist_ablation_fig1.png" alt="Same-board RTX 4090 speedup decomposition showing 3.37x to 4.63x pure architectural speedup with zero list shortening and 4.05x to 6.91x with two-tier P=10 pruning.">

| Configuration (`r_c = 1.10 nm` unchanged) | Surfactant (`68k`) | SC13 Bilayer (`23k`) | Bulk Water (`32k`) | NVT Conserved-Energy Drift (Surfactant) |
|---|---:|---:|---:|---:|
| Stock `v2026.4` (`8×4` dual-list GPU, default) | `1.00×` (`12.2 µs/d`) | `1.00×` (`11.4 µs/d`) | `1.00×` (`21.1 µs/d`) | `−2.102 kJ/mol/ns/atom` *(0.007 nm buf)* |
| **Patched `V71.4` `@ Stock 1×1 r_outer` (`1.84 nm`, single-tier, ZERO shortening)** | **`4.15×`** (`50.8 µs/d`) | **`3.37×`** (`38.5 µs/d`) | **`4.63×`** (`97.8 µs/d`) | `+5.55 × 10⁻³` |
| Patched `V71.4` `@ Stock .tpr rlist` (`1.68–1.69 nm`, single-tier) | `5.03×` (`61.6 µs/d`) | `3.72×` (`42.5 µs/d`) | `5.30×` (`112.1 µs/d`) | — |
| **Patched `V71.4` `P=10` (`r_inner = 1.26–1.27 nm`, `calcVerletBufferSize <= 0.50 bar`)** | **`6.91×`** (`84.6 µs/d`) | **`4.05×`** (`46.2 µs/d`) | **`6.43×`** (`135.9 µs/d`) | **`+1.98 × 10⁻⁴`** (**`10,600×` cleaner**) |

Across `1,000` consecutive steps (`3.06 billion` unordered interactions), the outer list recorded **`0` missed pairs**, `V71.4 P=10` held inner misses to **`0.15–0.59 ppm`** (reaching literal `0.0000 ppm` at `1.35 nm` while retaining `3.94×–6.32×` speedup), and `100 ns` NPT runs matched `r_stock 1×1` within `< 0.3%` on SC13 `APL`, `Box-Z`, `d_HH_CER`, and Bulk Water RDF.

### Two ways neighbor lists can fail

**Wrong periodic cell.** In a 32,768-bead water fixture, a coordinate one representable float below the box edge produced a rounded fraction of 1. The old index wrapped it to cell 0 while the stored position still belonged in cell 16. At step 4,100 the error removed 219 neighbors in both directions and shifted the Lennard-Jones energy by about +52.84 kJ/mol. V71.3 uses the stored position to distinguish in-box coordinates and clamps the in-box index. The [replayed frame](../../notes/astra_v713_seam.md) recovered all 438 directed entries. This is a targeted regression result.

**Too many neighbors in one row.** A dense patch of a micelle can exceed the row capacity even at ordinary mean density. On the affected packed path with at least 32,768 sites and inner radius at most 1.27 nm, the 145th eligible neighbor exceeded the old limit. V71.4 changes `splitCap` from 144 to 192. The physical 1.1 nm cutoff stays fixed. The extra 48 slots cost roughly 192 bytes per allocated row, about 13.1 MB at 68,144 rows. Larger local densities can still exceed the new bound. [Engineering calculation](../../notes/opus_row_overflow_audit.md) · [Observed outcomes](AUDIT.md#twenty-surfactant-systems)

An [offline list-age investigation](../../notes/opus_v72e_rca_and_c04d_profile.md) illustrates a third distinction. Age zero after pruning is compatible with an older outer list. A fresh search must find all required pairs. A fresh prune must select the correct subset of its input. Check those two properties separately before attributing any energy drift to a missed search.

## C · What changes when 1.28% of the sites carry charge

### How C03 computes electrostatics

**C03 used sparse explicit Ewald.** SURF762 has two positive sites per molecule. The 289 surfactants contribute 578 positive sites and the 578 chloride ions balance them. The net charge vanishes, but the individual interactions remain. C03 can concentrate the electrostatic calculation on **1,156 of 90,483** sites while retaining the dense short-range LJ path for the full system.

<picture>
  <source media="(max-width: 660px)" srcset="figures/sparse-narrow.png">
  <img src="figures/sparse.png" alt="The charged subset contains 578 positive beads and 578 chloride ions. Stock PME uses a tuned 128 cubed grid. C03 uses a screened real-space sum with 16 partitions and a reciprocal sum of 1,300 modes with four partitions.">
</picture>

*Figure 5.* **a** *The charged subset is known from the topology.* **b** *Stock spreads charge, performs a mesh solution and gathers forces.* **c,d** *C03 combines a longer screened direct sum with a shorter explicit reciprocal sum. Only stock uses a mesh. Drawings show the calculation schematically.* [Algorithm and independent reference](../../notes/opus_sysC_ewald_design.md)

#### Start from the same periodic interaction

Particle mesh Ewald (PME) spreads charges onto a grid covering the entire periodic cell. C03 evaluates the long-range sum explicitly at charged sites. The two algorithms can approximate the same potential with different numerical errors.

<details>
<summary>PME and explicit Ewald</summary>

Ewald summation splits Coulomb interactions into a rapidly decaying real-space contribution and a smooth, periodic long-range contribution. The splitting parameter α trades the size of one calculation against the other. The direct term is proportional to $q_iq_j\,\mathrm{erfc}(\alpha r_{ij})/r_{ij}$. Smaller α makes it decay more slowly in space and lets the reciprocal sum converge with fewer modes. At finite cutoffs, two implementations can approximate the same periodic potential with different errors.

**Stock PME.** The [production input](../../benchmarks/sp2_surf762_pme/prod.mdp) starts with a 1.1 nm Coulomb cutoff. The fixed-mesh control uses 192³. Automatic balancing in all nine stock timing runs selected **128³ and 1.575 nm**. Stock spreads charge onto the mesh, transforms the grid by FFT, applies the reciprocal operator, transforms back and interpolates forces to particles. The grid spans the full periodic box even if nearly all particles carry zero charge. See the [GROMACS Ewald description](https://manual.gromacs.org/documentation/2026.4/reference-manual/functions/long-range-electrostatics.html).

**The design choice.** The team considered limiting mesh interpolation to charged sites, shrinking the mesh with a different split, and evaluating the reciprocal sum directly. Restricting interpolation alone leaves the grid transforms. C03 chose the last approach. The alternative mesh costs in the [design study](../../notes/opus_sysC_ewald_design.md) were estimates. The measured comparison is stock PME versus the complete C03 path.

</details>

#### Walk through one C03 step

The solver gathers the charged sites, evaluates real and reciprocal contributions, then returns the forces before integration. The [actual plan](../../results/astra_sysC/public/c03p10j16-gates.json) records `m=1156`, `kvalid=1300`, `splitj=16` and `rsplit=4`. The model tolerance of 10⁻⁶ guided parameter selection. Its constants were calibrated on this system. A requested tolerance is distinct from the achieved error in a mixed-precision trajectory.

<details>
<summary>C03 steps and box limits</summary>

1. **Gather once.** The topology supplies charged indices and charges. The device stages their current positions once per step, including fractional coordinates. The ordinary LJ branch can proceed while the other stream handles bonded and electrostatic work.
2. **Evaluate the longer direct contribution.** Use α = 0.339982823579 nm⁻¹ and a 9.899113 nm real-space cutoff, initially 45% of the shortest box edge. Split source sites into 16 partitions to keep many GPU threads busy. Test periodic charged-pair distances and add the screened term within the cutoff. **LJ stays at 1.1 nm.** Even the full set has only 667,590 distinct unordered charged pairs before the distance test.
3. **Accumulate charge phases.** For each reciprocal vector $\mathbf{k}$ form the structure factor $S(\mathbf{k})=\sum_j q_j \exp(i\mathbf{k}\cdot\mathbf{r}_j)$. Real charges imply $S(-\mathbf{k})=S(\mathbf{k})^*$, so only one member of each opposite pair is needed. The plan holds 1,300 valid nonzero modes in 1,309 slots, grouped into 117 columns. `recipStructurePartialKernel` processes 64-site chunks, reuses phase factors along a column and accumulates small residuals with compensation.
4. **Reduce and return forces.** `recipReduceKernel` combines partial structure factors and applies the reciprocal weights for the current box. Energy and virial steps include double-precision reductions. `recipForceKernel` evaluates the field back at each charged site with four column partitions. The two branches join before integration.
5. **Preserve the energy convention.** Account for the self term, applicable exclusions, original potential shift and permittivity. This topology has no excluded charged pair. The real and reciprocal shares change with α. Compare their **sum** across different splittings. Comparing one component in isolation can confuse redistribution with error.
6. **Guard the changing box.** The integer mode set stays fixed. The vectors and weights update with the live box. The plan guards against growth beyond the 3% design margin and against a real cutoff reaching half the shortest edge. A different input needs a freshly validated plan.

</details>

#### How the implementation evolved

C01 missed an isolated force tolerance. C02 improved summation, but both had a fixed-grid drift discrepancy. C03 overlapped charged work with LJ. The [mixture pilot](SOLUBILIZATION.md) used C04-C. The later C04-D build failed synthetic drift and restart checks.

<details>
<summary>Charge tests through C04-D</summary>

| Revision or experiment | What was learned |
|---|---|
| C01 | Direct re-splitting worked in the integrated short tests. Ordinary single-precision summation missed a stricter isolated force tolerance. Oppositely signed charge contributions can nearly cancel. |
| C02 | Compensated accumulation retained the low-order terms in the partial sums. It passed all four isolated reciprocal split counts. C01 and C02 both retained the dynamic fixed-grid drift discrepancy. |
| C03 | Stage charged positions once, retain compensation and overlap the bonded and Ewald branch with LJ. The [partition screen](../../notes/astra_sysC_method.md) found 24.44, 25.78 and 25.90 µs/day for 4, 8 and 16 real partitions. These pilots selected 16 real and four reciprocal partitions. |
| Frozen C03 | Three timing trials per engine per stock release. Against 2026.4, **4.006 → 26.364 µs/day**. Against the primary `main` control, **4.150 → 26.355 µs/day**. The [paired report](../../notes/astra_sysC_results.md) also includes 2025.6 and full-process rates. |
| C04-C and C04-D | A binary ionic pilot used C04-C. C04-D extended G96 angles and exclusion support, adjusted capacity and corrected stale thermostat output. Its synthetic drift and restart tests failed. The C04-D picture on the [systems page](SYSTEMS.md) is a separate sample. |

</details>

#### What explains the 6.58× observation?

The 6.58× comparison used stock **2026.4**. The separate `main` trace shows changes in mesh work, pair forces, transfers and idle time. Dividing the kernel sums cannot recover the observed speedup.

<details>
<summary>Mesh, sum and transfer costs</summary>

On the **`main` profile** in Figure 2, spread/gather cost 107.084, transforms 87.804 and the solve 22.169 µs/step. The sum was **217.057 µs/step**. C03 spent 16.312 on sparse real-space work including preparation and 13.795 on reciprocal work, **30.108 µs/step** before rounding. Stock also performed short-range Coulomb work inside its 165.184 µs particle-pair group. C03’s 26.384 µs LJ group has a different scope.

At the same time, stock copied about 2.02 MB from GPU to host and 1.23 MB back per profiled step. C03 averaged 1.112 **bytes** back to the host and zero to the device in its short trace. The dropped transfers, shorter pair calculation, solver substitution and fewer gaps act together. The 6.58× ratio uses the **2026.4** timing trials. Dividing isolated mesh and sparse kernel sums would neither reproduce that ratio nor measure a PME speedup.

</details>

#### Did the forces agree?

**C03 failed the fixed-mesh PME force criterion.** Its charged-site forces were closer to an independent FP64 Ewald reference on the tested state. All three 50 ns tuned pairs passed, but drift failed against fixed-grid stock with dynamic pruning.

| Test at the initial state | Result | Interpretation |
|---|---|---|
| Direct comparison with fixed-mesh PME | Per-bead RMS 0.009790 versus 0.000500 kJ mol⁻¹ nm⁻¹, 2,207 component violations | **Fail** under the original mesh criterion. |
| Charged-site electrostatic forces against an independently converged FP64 Ewald reference | Relative L2 error 3.883 × 10⁻⁶ C03, 1.527 × 10⁻³ stock | C03 was closer to this reference on this state. Different observable and comparator. |
| Total Coulomb energy against the independent reference | C03 minus reference +0.000824 kJ/mol at step zero, +0.000645 at 20 ns | Two sampled configurations check the energy convention. |
| 50 ns ensemble checks | Three tuned pairs passed, fixed dynamic failed drift | [See increments, fits, temperatures and merger counts](DRIFT.md#ionic-micelles). |

The [dual-reference analysis](../../notes/astra_sysC_method.md) retains both force verdicts. The [later C04-D diagnostics](../../notes/astra_c04d_diagnostics.md) found two synthetic drift failures and 12 failed restart comparisons. A timing comparison across C03 and C04-D is invalid because the thermostat output changed.

**Where this can stop working.** For $M$ charged sites and $K$ valid modes, direct pair tests grow roughly as $M^2$ and phase work as $MK$. Here a structure-factor pass involves about 1.50 million site–mode combinations. Doubling the charged population at fixed $K$ roughly quadruples pair tests and doubles phase work. Increasing the box can also change the required mode set or real-space range. The number of sites alone cannot predict the crossover with PME. No salt, volume or accuracy sweep has established it.

## Which build applies

**Unified coarse-grained engine (`V73`, experimental):** [`patches/gromacs-05a553da8a-gmx5x-v73.patch`](../../patches/gromacs-05a553da8a-gmx5x-v73.patch) (`b89ec619`) consolidates neutral RF (`V71.4-SC13` / `V71.4 O1` / `V71.5` Swarm-CG), charged RF (`|q| = 1..4` gemini & zwitterions), neutral & charged membranes (`SC13`, `POPC`, `POPC:POPG`), and Two-Tier Sparse-Ewald PME (`direct` + `SPME`, `M <= 16,384`, `nTypes <= 32`) into **one GROMACS `05a553da8a` patch**. See **[V73 Unified Engine Build & Audit](V73-UNIFIED.md)** and [`patches/README.md`](../../patches/README.md). Earlier neutral RF production benchmarks and throughput claims remain scoped to their named frozen releases (`V71.4-SC13`, `V71.4 O1`, `V71.3`). General production use remains unverified.

> **Use a fresh working directory.** Apply exactly one patch to unmodified GROMACS [`05a553da8ab70cec2657bb669adbc3927ba42d64`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64). Never stack patches. Older builds can touch existing outputs before rejecting input. V70 and C03 have a periodic-boundary defect and restart hazards. C04-D failed synthetic drift tests and all 12 restart comparisons.

### Before trying a new topology

- **Hardware and box.** Use the opt-in path on one NVIDIA GPU, one rank and an orthorhombic periodic box. `V71.4-SC13` supports up to 131,072 sites and 16 LJ types; unified `V73` extends this to 32 LJ types and up to `M = 16,384` charged sites (`RF`, `direct`, or `SPME`). Check the compile target and list geometry.
- **Forces and integration.** The tested inputs use 20 fs MD, potential-shifted cutoff Lennard-Jones and reaction field or sparse Ewald/PME at 1.1 nm, V-rescale temperature coupling and C-rescale pressure coupling. In `scheduleFor` the isotropic path requires one temperature group. The semi-isotropic path accepts two groups, or three (`ngtc=3`) only with `nstlist=50`. Bonded forms, membrane LINCS settings, coupling intervals and output cadence must also match.
- **Exclusions.** Free-energy perturbation, pulling, general constraints, domain decomposition, triclinic cells and arbitrary schedules fall outside this evidence. A matching bead count alone cannot establish eligibility.

V70 refuses checkpoint input. Keep the execution log, test a short interruption in isolation and compare restarted observables. A readable checkpoint alone cannot establish safe continuation.

### Versioned patches and evidence

**[V73 unified CG patch (`b89ec619`)](../../patches/gromacs-05a553da8a-gmx5x-v73.patch)** · [V71.4-SC13 neutral patch](../../patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch) · [Patch directory index](../../patches/README.md)

| Build | Scope of the evidence | Limit on interpretation |
|---|---|---|
| **V73 (Unified CG)** | **[V73 Unified Audit](V73-UNIFIED.md):** Dual-arch `sm_89` + `sm_86` `G-0` (`120/120`) & `G-1` (`127/127`) PASS; `G-3.6` neutral zero-regression `2/2` PASS (`SC13` exact-FMA `23,210/23,210` & `SwarmCG` bitwise); `G-2.3 v2` family PASS (`p=0.621`); `9/9` charged NVT & `3/3` charged membrane NPT drift PASS; `26/26` `2–4 ns` terminal endpoints `max \|ΔP\| = 0.000891 bar`. | **Experimental / not yet full-trajectory certified:** fixed-gate `G-2` `24/25` (`1-ULP dv→x` on arm 11), `G-3` `13/19` drift (6 isotropic NPT rows & `M16384` neutral counterpart shock), and `42` production + `6` cross-tier + `14` sanity rows remain open. |
| V71.4-SC13 | [Water_v4 and SURF1319](DRIFT.md#22-bilayers) each reached 1 µs in a 2×2 bilayer with P10; [same-board RTX 4090 pairlist ablation](PAIRLIST-ABLATION.md) (`3.37×–4.63×` zero-shortening, `4.05×–6.91×` `P=10`, `0/3.06B` outer misses, `<0.3%` 100 ns NPT match). | Neutral RF only; full-window SURF1319 1 µs drift had opposite signs. |
| V70 | Historical neutral timing and kernel profiles | Periodic-boundary defect, thermostat output issue and restart hazards. Keep historical results labeled. |
| V71.3 | Four-GPU survey, A/B samples, 1 µs validation and the neutral mixture | Eight formal timing results. Dense rows overflowed on four pure systems. Both A settings failed at 1 µs. B passed 15 required checks provisionally. |
| V71.4 O1 | [Capacity rose from 144 to 192 entries per bead](AUDIT.md#what-v714-changed). Sixteen completed [stress runs](SOLUBILIZATION.md) and one timing pair. | Bitwise force equality failed. |
| V72D-slim | Separate bilayer diagnostic | Failed against the timed dynamic-list control. |
| C03 | Historical charged solver comparison | Different solver, boundary and output defects. |
| C04-C | [DTAB / SDS pilot](SOLUBILIZATION.md) | One 350 ns run at 9.15× tuned stock PME on the same board. Stock reached 14/16 stabilization checks. Solver and timing windows differ. |
| C04-D | Charged endpoint, guard tests and restart diagnostics | Two synthetic drift checks and 12 restart comparisons failed. |

<a name="historical-and-experimental-builds"></a>

### Archived patches for reproducing results

The [V70 build guide](../RF_SPEEDUP.md) and [V70 flags](../../notes/astra_v70_build.md) apply only to the archived V70 build.

[V71.4 O1 neutral patch](../../patches/gromacs-05a553da8a-gmx5x-v71.4-rf.patch) · [V71.3 timing patch](../../patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch)

[V70](../../patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) · [V72D-slim](../../patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch) · [C03](../../patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch) · [C04-D](../../patches/gromacs-05a553da8a-gmx5x-c04d-sparse-ewald.patch)

<details>
<summary>Source and build records</summary>

[Original RF walkthrough](../RF_CHANGES_EXPLAINED.md)

To follow the neutral code, search the patch for `optionsFor` and `scheduleFor`, then `DeviceList::init`, `shortPruneKernel` and `ljI16Kernel`. Compare `constrainedUpdateTriKernel` with `fusedLeapFrogZeroFAndCoupleFloat4Kernel`. Finish with `RawEnergySample` and the output path. For the charged implementation, follow [the C03 build record](../../notes/astra_c03_build.md) and the three reciprocal kernels above.

Historical references include the [RF study](../../FINAL_REPORT.md), [charged study](../../FINAL_REPORT_SYSC.md), [RF smoke checks](../../notes/astra_rf_smoke.md) and [C03 build record](../../notes/astra_c03_build.md). The current [verification instructions](REPRODUCE.md) identify which checks can be repeated from the published artifacts.

</details>

## Walkthrough media and validation reports

- **Architecture walkthrough (V7):** [Download MP4 (2:54, silent)](https://github.com/aaltamimi2/faster-dynamics/raw/main/docs/validation/media/gmx5x_architecture_v7.mp4) · [Beat-timed transcript](media/transcript_v7.md) · [26-beat contact sheet](media/contact_sheet_v7.png) · [Virtual-site GPU detail](media/virtual_sites_v6.png) · [Director's brief](ARCHITECTURE-VIDEO-V7.md)
- **Unified engine & pairlist ablation:** [Unified `V73` build & dual-arch audit](V73-UNIFIED.md) · [Pairlist buffer ablation & exactness proof](PAIRLIST-ABLATION.md) · [Patch index](../../patches/README.md)
- **Validation & reproducibility:** [Benchmarks overview](README.md) · [Surfactant pilot](SOLUBILIZATION.md) · [1 µs membrane drift study](DRIFT.md) · [Earlier trajectories](SYSTEMS.md#what-changes-over-a-trajectory) · [Audit](AUDIT.md) · [Reproduce the figures](REPRODUCE.md)
- **Standalone all-atom CUDA solver:** Kept cleanly separate from GROMACS patches on the [`aa-gpu-kernel`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-gpu-kernel) branch (`CHARMM36`/`TIP3P`, `1.445×` W7018 / `1.343×` DDAO on `sm_89`, `M4+M5` empirical roofline analysis).
