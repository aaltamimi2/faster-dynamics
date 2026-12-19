[Faster Dynamics](README.md) / The MD engine

# Why these coarse-grained simulations can run faster

A 20 fs integration step takes 50,000 updates to advance just one nanosecond. At that cadence, an extra 10 µs of waiting per step costs half a second per simulated nanosecond. This is especially noticeable when a small system gives the GPU little force work to do between synchronizations.

The two neutral benchmark systems expose different bottlenecks. The membrane pays for dependencies between force evaluation and constrained updates. The larger surfactant box spends more time loading neighbors and evaluating their interactions. The charged case adds a third question about the cost of the reciprocal-space calculation.

## What runs where

<picture>
  <source media="(max-width: 660px)" srcset="figures/engine-narrow.png">
  <img src="figures/engine.png" alt="The host checks inputs and writes scheduled output. On the GPU, pair and bonded paths join before the update. Only the zero-charge cases omit reaction-field terms. C04-D uses sparse Ewald and failed drift and restart checks.">
</picture>

**a** *Arrows show data dependencies. The GPU rebuilds its outer list every 25 steps for A and 50 for B. Pruning, pressure updates and output follow their own schedules.* **b** *Only zero charge on each bead permits the neutral shortcut.* **c** *C04-D evaluates explicit Ewald sums for the charged case. [C04-D diagnostic results](../../notes/astra_c04d_diagnostics.md).*

1. **Choose an eligible path.** The GROMACS host reads the input and checks the topology, box, integrator, coupling and output intervals. The opt-in code dispatches a specialized update loop. A run counts as native only if its log confirms that dispatch.
2. **Build a broad list, then prune.** In these runs the GPU rebuilds a list of possible partners every 25 steps on A and every 50 on B. A narrower list is refreshed more often. P4, P8 and P10 mean a refresh every 4, 8 and 10 steps. They say nothing about the timestep or the physical interaction cutoff.
3. **Compute forces.** Neighboring work can run alongside bonded terms. The charged states of *every bead* must both be zero before the neutral path can omit reaction-field arithmetic. A neutral box made of positive and negative particles fails that test.
4. **Advance coordinates and velocities.** The device performs leap-frog integration and the applicable constraint and virtual-site operations. It also handles V-rescale temperature coupling, C-rescale pressure coupling and linear center-of-mass motion removal.
5. **Replay and report.** CUDA graphs record recurring work and dependencies, reducing host launches. A ring buffer accumulates compact double-precision energy records until host output is due. The host still writes the files. Buffer precision alone says little about the precision of forces or long-time dynamics.

For source-level details see [the original walkthrough](../RF_CHANGES_EXPLAINED.md), the [V71.3 patch](../../patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch) and [V71.4 patch](../../patches/gromacs-05a553da8a-gmx5x-v71.4-rf.patch). Within the patch, search for `scheduleFor`, `optionsFor`, `DeviceList::init`, `shortPruneKernel` and `RawEnergySample`.

## A · Why cholesterol matters in a small membrane

The 96 cholesterol molecules contain constrained triangles and virtual sites. A virtual site has a position constructed from other particles. Its force must be redistributed to the constructing particles. Those particles then have to satisfy the appropriate geometric constraints as the integrator advances.

In the measured stock configuration this combination sent the coordinate update back to the CPU. The patch performs force redistribution, LINCS constraint work and virtual-site reconstruction on the device. It also handles two temperature groups and lateral versus normal box scaling. That removes a host dependency from essentially every step.

The historical V70 profile is instructive. Summed GPU kernel time changed little while elapsed step time fell from about 104.3 to 17.1 µs on an RTX 4070 Ti SUPER. Less waiting is consistent with those observations. A kernel profile and an end-to-end timing come from separate runs. Overlap and CPU waits prevent adding their component times to reconstruct elapsed time.

**A second experiment targeted the remaining short update.** [V72D-slim](../../patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch) specializes the membrane’s bonded and constraint schedule, keeps the earlier hybrid coupling reduction, processes triangles early and removes an unused deferred route. The tested P9 mode disabled refresh-velocity hoisting. Its measured 10.89× ratio compares a different build and GPU with its own stock control. It cannot be divided by the older 6.12× to isolate the benefit of a single kernel.

**Cost to check.** Shorter lists and reordered reductions can affect force accumulation, pressure and constraints. Monitor the two temperatures, conserved quantity, cholesterol improper energy, membrane thickness, area per lipid and its fluctuations. The [64 ns experiment](DRIFT.md#the-64-ns-bilayer-comparison) is a concrete case where structural checks passed while thermodynamic checks failed.

## B · Why a mostly water box behaves differently

Water accounts for 65,179 of the 67,566 beads. This system lacks the cholesterol constraints. Stock already updated coordinates on the GPU here. The neutral engine reduces work in the pair calculation and avoids recurring host synchronization, including pressure coupling every five steps in the profiled run.

| Design choice | What gets cheaper | What must remain correct |
|---|---|---|
| Sort nearby beads into nearby memory using a Morton key | More local coordinate and neighbor reads | Map forces and output back to the original bead order. |
| Represent box fractions as 32-bit unsigned integers | Periodic differences can exploit modular subtraction | Check coordinates within one rounding unit of each face, including after box scaling. |
| Use signed 16-bit relative offsets on the large-list path | Fewer bytes per neighbor index | Check wrap padding, offset range, exclusions and list capacity. |
| Prune a wider buffered list | Fewer pairs evaluated on most steps | A prune can only select pairs already in the outer list. Track the age of both lists. |
| Overlap bonded and pair work | One stream can hide part of the other’s latency | Join force contributions before integration. Test virial and energy steps separately. |

The [V70 profile](../RF_CHANGES_EXPLAINED.md) reported about 38.9 to 16.8 µs for B’s nonbonded work. A **separate** [minimal patch](../../patches/ablation-neutral-rf-elecnon-only.patch) that only disabled zero-charge reaction-field arithmetic gave the following kernel medians.

| System | Original kernel, µs | Zero-charge shortcut, µs |
|---|---:|---:|
| A | 11.52 | 12.10 |
| B | 36.67 | 41.07 |

That test rules out attributing the observed end-to-end gains to skipping electrostatic arithmetic alone. It does not identify an independent gain for each remaining optimization.

### Two ways neighbor lists can fail

**Wrong periodic cell.** In a 32,768-bead water fixture, a coordinate one representable float below the box edge produced a rounded fraction of 1. The old index wrapped it to cell 0 while the stored position still belonged in cell 16. At step 4,100 the error removed 219 neighbors in both directions and shifted the Lennard-Jones energy by about +52.84 kJ/mol. V71.3 uses the stored position to distinguish in-box coordinates and clamps the in-box index. The [replayed frame](../../notes/astra_v713_seam.md) recovered all 438 directed entries. This is a targeted regression result.

**Too many neighbors in one row.** A dense patch of a micelle can exceed the row capacity even at ordinary mean density. On the affected packed path with at least 32,768 sites and inner radius at most 1.27 nm, the 145th eligible neighbor exceeded the old limit. V71.4 changes `splitCap` from 144 to 192. The physical 1.1 nm cutoff stays fixed. The extra 48 slots cost roughly 192 bytes per allocated row, about 13.1 MB at 68,144 rows. Larger local densities can still exceed the new bound. [Engineering calculation](../../notes/opus_row_overflow_audit.md) · [Observed outcomes](AUDIT.md#twenty-surfactant-systems)

An [offline list-age investigation](../../notes/opus_v72e_rca_and_c04d_profile.md) illustrates a third distinction. Age zero after pruning is compatible with an older outer list. A fresh search must find all required pairs. A fresh prune must select the correct subset of its input. Check those two properties separately before attributing any energy drift to a missed search.

## C · What changes when 1.28% of the sites carry charge

SURF762 carries two positive charges. With 289 surfactants and 578 counterions there are 1,156 charged sites. The system sums to zero charge, yet its electrostatic interactions matter.

Ordinary particle mesh Ewald (PME) spreads charges to a grid, performs a reciprocal-space mesh solve and interpolates forces back. The sparse patch gathers the charged sites and evaluates explicit Ewald sums, including a finite set of reciprocal vectors. It avoids processing a dense mesh on this input. The reciprocal work grows with the number of charged sites times the selected vector count. A higher salt concentration or larger cell can erase the advantage. The crossover has not been measured here.

A PME request in the input describes the reference calculation. The native path uses another numerical solver. Record the solver, grid or vector set, electrostatic tolerances, exclusions and potential shift. Compare forces, virial and energy components against a converged independent reference and against the tuned stock solver. Report both verdicts.

[C04-D](../../patches/gromacs-05a553da8a-gmx5x-c04d-sparse-ewald.patch) adds support for G96 angles and `nrexcl` 1 or 2, adjusts capacity and corrects thermostat-factor output. Its short synthetic drift and restart checks failed. The [diagnostic report](../../notes/astra_c04d_diagnostics.md) explains why its raw timing against C03 is inadmissible as a performance comparison.

## Which build applies

| Build | Scope of the evidence | Limit on interpretation |
|---|---|---|
| V70 | Historical neutral timing and kernel profiles | Periodic-boundary defect, thermostat output issue and restart hazards. Keep historical results labeled. |
| V71.3 | Four-host neutral measurements and A/B energy files | Corrected the boundary case. Dense surfactant rows overflowed. |
| V71.4 O1 | Sixteen completed stress runs and one timing pair | Increased capacity. Bitwise force equality failed. |
| V72D-slim | One optimized bilayer configuration | Failed against the timed dynamic-list control. |
| C03 | Historical charged solver comparison | Different solver, boundary and output defects. |
| C04-C | Binary ionic pilot | One exploratory trajectory. |
| C04-D | Charged endpoint, guard tests and restart diagnostics | Scientific acceptance failed. |

### Before trying a new topology

The neutral path is opt-in, single rank, one GPU, orthorhombic periodic box, 20 fs MD, potential-shifted cutoff Lennard-Jones and reaction field at 1.1 nm. The documented packed layout has a 131,072-site bound and at most 16 Lennard-Jones types. Temperature groups, supported bonded forms, coupling, output cadence, list geometry and compile target matter. A matching bead count is insufficient. Free-energy perturbation, pulling, general constraints, domain decomposition, triclinic cells and arbitrary schedules fall outside this evidence.

Use a new working directory with no previous outputs. V70 refuses checkpoint input and older builds can touch existing output before a guard fires. A successful start or a readable checkpoint does not demonstrate safe continuation. Keep the native log, test a short interruption and compare restarted observables before extending any workflow. See the [historical build notes and warnings](../RF_SPEEDUP.md).

Historical references include the [RF study](../../FINAL_REPORT.md), [charged study](../../FINAL_REPORT_SYSC.md), [RF smoke checks](../../notes/astra_rf_smoke.md) and [C03 build record](../../notes/astra_c03_build.md). The current [verification instructions](REPRODUCE.md) identify which checks can be repeated from the published artifacts.

[Review the systems](SYSTEMS.md) · [Inspect energy drift](DRIFT.md) · [Audit the evidence](AUDIT.md)
