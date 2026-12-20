[Faster Dynamics](../../README.md) / [Benchmarks](README.md) / Surfactant pilot

# Can the engine screen surfactants?

Mean box lengths for all 20 pure surfactants agreed with prior references within **0.0153%**. In the neutral mixture, both box lengths rounded to 22.032 nm, yet aggregates averaged **74 molecules versus 157** in the reference and were still growing.

Each system had just **one completed patched trajectory**. The pure runs cover 350–750 ns. Each mixture comparison uses 26 frames from the final 100 ns of a 350 ns pilot.

[Aggregation](#box-length-and-aggregation) · [Timing](#timing-and-retries) · [Early energies](#early-energy-comparisons) · [Audit](#what-reproduced)

<picture>
  <source media="(max-width: 660px)" srcset="figures/solubilization-structure-narrow.png">
  <img src="figures/solubilization-structure.png" alt="All 20 pure mean box lengths agreed with prior references within 0.0153 percent. Neutral aggregate size grew from 63.95 to 84.35 versus 156.88 in the reference. The charged mean stayed at 123.01 versus 135.05.">
</picture>

The prior reference and the pilot may use different aggregation definitions. Short stock controls address [early energies](#early-energy-comparisons).

## Box length and aggregation

The size-weighted mean in the neutral mixture rose from **63.95 to 84.35** between halves of the 250–350 ns window. The charged mixture retained the same three clusters, with a mean of 123.01 against 135.05 in the reference. One persistent arrangement gives little evidence about rearrangement rates.

The 20 pure systems still lack a full-trajectory comparison of aggregate sizes. Their fitted drift rates were all positive, from +0.061338 to +0.104728 kJ mol⁻¹ bead⁻¹ ns⁻¹.

<details>
<summary>Contacts and cutoff sensitivity</summary>

For each mixture we sampled every 4 ns from **250 through 350 ns**. Tail contacts closer than 0.60 nm across periodic boundaries connect molecules. Components of at least five molecules count as aggregates. The size-weighted mean is Σn² / Σn over those components. The monomer fraction includes every molecule outside them. Each half contains 13 frames. The prior summaries may use different definitions.

| Observable | Neutral pilot | Prior | DTAB / SDS pilot | Prior |
|---|---:|---:|---:|---:|
| Mean box length (nm) | 22.0318 | 22.0317 | 22.0181 | 22.0173 |
| Size-weighted aggregate size | 74.15 | 156.88 | 123.01 | 135.05 |
| Mean largest aggregate | 92.77 | 190.88 | 168.00 | 158.27 |
| Radius of gyration (nm) | 1.865 | 2.457 | 1.985 | 1.949 |
| Component A fraction in aggregates | 0.5209 | 0.5254 | 0.5000 | 0.5000 |
| Monomer fraction | 0.0586 | 0.0613 | 0 | 0 |
| Mean cluster count | 4.27 | 2.12 | 3.00 | 2.65 |

**Neutral aggregates were growing.** The size-weighted mean rose from **63.95 to 84.35** between halves. The five clusters at 250 ns contained 84, 82, 41, 32 and 31 molecules. At 350 ns there were three with 115, 79 and 77. Changing the contact cutoff to 0.55, 0.60 and 0.65 nm gave full-window means of 73.93, 74.15 and 74.19. The difference from 156.88 persisted.

**The charged mixture retained three clusters.** Sizes of 168, 61 and 59 gave the same mean of **123.01** in both halves and at all three cutoffs. One trajectory that remains in a single arrangement provides little information about how often it would rearrange.

</details>

## Timing and retries

<a name="throughput-and-reliability"></a>Stock GROMACS 2026.4 and the patches ran on different RTX 4090 hosts for the 20 pure systems. Each binary mixture used one RTX 4080 SUPER for both engines. All ratios compare unequal durations, with one completed patched run per input.

The pure systems reached a **9.14× median**. This descriptive ratio uses the first 9.8 measured ns of stock after the reset. All TPRs matched byte for byte. Hardware, workloads and windows differ, so the group medians cannot isolate the effect of the capacity change.

**Pure surfactants.** A neighbor-list row can fill up in a dense region. V71.4 O1 raised its capacity from 144 to 192 entries per bead. V71.4 O1 completed all 16 pure systems assigned to it. V71.3 completed the other four. The 20 retained runs had zero row overflows and zero nonfinite observations. Three earlier aborts have matching production inputs (SURF1307, SURF1363 and SURF1553). SURF2138 failed in a short smoke test. Its later 350 ns completion has no public input-identity comparison to that abort. [Attempt history and step-zero checks](AUDIT.md#which-systems-reached-the-end)

The neutral mixture reached 6.89× with V71.3 RF. DTAB / SDS reached 9.15× with **C04-C sparse Ewald against tuned PME**. That result includes a solver change. The first charged stock attempt aborted during PME tuning. Both valid stock controls ran for 20 ns against 350 ns patched pilots. Only the first 10 ns stock segment supplied timing data. The supplied TPR and original MDP also specify different step counts.

<details>
<summary>Rates, builds and timing windows</summary>

<picture>
  <source media="(max-width: 660px)" srcset="figures/solubilization-speed-narrow.png">
  <img src="figures/solubilization-speed.png" alt="Twenty pure systems reached 8.56 to 9.69 times stock throughput on separate RTX 4090 hosts. Four prior overflows cleared. Two single-run mixtures on the same RTX 4080 SUPER as stock reached 6.89 and 9.15 times the stock rate.">
</picture>

Squares show stock rates and circles show patched rates in simulated µs/day. Durations refer to the patch. The pilots cover 12.35 µs for pure systems and another 700 ns for mixtures.

| Production log | Runs | Patched time | Stock time | Patched / stock throughput |
|---|---:|---:|---:|---:|
| Pure · V71.3 RF | 4 | 1.80 µs | 70 ns | 9.42× median |
| Pure · V71.4 O1 RF | 16 | 10.55 µs | 265 ns | 9.10× median |
| SURF1345 / SURF1369 · V71.3 RF | 1 | 350 ns | 20 ns | 6.89× |
| DTAB / SDS · C04-C sparse Ewald | 1 | 350 ns | 20 ns | 9.15× |

**Timing denominator.** The median **9.14×** across the 20 pure systems is a **cross-host RTX 4090 ratio (descriptive)**. Every stock input matched its patched TPR byte for byte, and every row records `same_host=no`. The stock configuration selected on SURF1492 used `-nb gpu -bonded gpu -update gpu -ntmpi 1 -ntomp 8`. The denominator counts 9.8 ns after resetting the timer in the first 10 ns. Longer patched logs supply the numerator. Different systems and different boards prevent attributing the group median difference to the capacity change.

</details>

<details>
<summary>Mixture inputs and PME tuning</summary>

**Binary mixtures.** Each box began with 144 molecules of each surfactant. Stock and patch used the same MDP and TPR hashes on one RTX 4080 SUPER. Both pilots started at step zero. The supplied TPR specified 17.5 million steps at 20 fs, while the original MDP listed 5 million steps. The stock controls used shorter command-line lengths. Their first 10 ns supplied the following rates.

| Mixture | Beads | Stock ns/day | Patched ns/day | Stock steps counted |
|---|---:|---:|---:|---:|
| SURF1345 / SURF1369 | 89,194 | 7,774.478 | 53,549.426 | 490,000 |
| DTAB / SDS | 88,603, including 576 charged | 3,946.104 | 36,113.380 | 250,000 |

The charged stock control kept **PME tuning enabled**. The first attempt reset counters at step 10,000 during tuning and aborted. The two valid 100,000-step screens reset at 50,000. The selected default run used `-tunepme -resethway` and reset at 250,000, after the probes ended. Stock selected a 144³ grid and a 1.402 nm Coulomb cutoff. The **9.15×** comparison includes a change of electrostatics solver. The measured patch was **C04-C**. [Timing and extension details](../../results/public_binary2_stock_20261219/README.md#selection-and-extensions)

</details>

## Early energy comparisons

<a name="early-energies-against-stock"></a>For each of the 22 inputs the comparison covers 2 ns through the stock endpoint, at most 20 ns. Eleven pure controls stabilized. Nine missed the bond or angle criterion. **Neither mixture stabilized.** These short windows do not establish equilibrium.

All 20 pure controls passed temperature, pressure, box, potential and Lennard-Jones checks. The nine misses concern the 0.25% split criterion. The mean temperature difference across the 20 pure systems was **+0.073 K**. The largest absolute box-edge difference was **0.00698%**. SURF1208 had the largest potential-energy difference, **+0.0411052%**. Small percentages can still be measurable relative to the fluctuations in a short trajectory. [Per-term results and uncertainty](AUDIT.md#what-the-new-controls-add)

Both mixtures ended at **14/16 checks** (`stabilized=false`). Bond and angle differences exceeded the split limit in both stock and patched windows. The [step-zero comparison](../../results/public_binary2_stock_20261219/step0.tsv) covers energy-file terms only.

<details>
<summary>Energy plots and matched windows</summary>

<picture>
  <source media="(max-width: 660px)" srcset="figures/solubilization-energies-narrow.png">
  <img src="figures/solubilization-energies.png" alt="Matched patch minus stock means for 22 systems. The largest absolute density difference was 0.02093 percent and the largest potential-energy difference was 0.04111 percent. Eleven pure controls and neither mixture met the within-stock split rule.">
</picture>

Each difference is the patched mean minus the stock mean over matched times. Percentages use the absolute stock mean. The split check compares halves of the same stock run.

The first stock check came at 10 ns. Runs that missed a criterion continued in 5 ns segments up to 20 ns. All 20 eventually passed the bulk checks. The remaining nine misses involved only the **0.25%** split criterion on bond or angle energy.

| Patched minus stock | Pure systems, range | SURF1345 / SURF1369 | DTAB / SDS |
|---|---:|---:|---:|
| Temperature (K) | −0.048 to +0.233 | +0.053 | +0.145 |
| Pressure (bar) | −0.385 to +0.852 | −0.197 | −1.887 |
| Density (%) | −0.02093 to +0.00326 | −0.01165 | +0.00269 |
| Potential energy (%) | −0.02562 to +0.04111 | +0.00997 | −0.00697 |
| LJ energy (%) | −0.02457 to +0.04105 | +0.00978 | −0.00624 |
| Bond energy (%) | −0.237 to +0.288 | −0.493 | −0.830 |
| Angle energy (%) | −0.345 to +0.773 | +1.032 | +2.688 |

**Both mixture controls ended at 14/16 checks, `stabilized=false`.** Bond and Angle (G96Angle for DTAB / SDS) exceeded the split criterion in both stock runs and in the same early windows of the patched runs. The comparisons use 37 common samples over 2–20 ns. Total energy differed by +0.01502% in the neutral mixture and +0.00041% (+7.7 kJ/mol) in DTAB / SDS. For DTAB / SDS, adding short-range and reciprocal Coulomb energy gives a difference of **−18.3 kJ/mol**. Tuning can redistribute energy between those terms. The [step-zero table](../../results/public_binary2_stock_20261219/step0.tsv) covers energy-file terms only.

</details>

### What reproduced

All **846** pure-system acceptance flags and **20** verdicts reproduced. The numerical audit still reports **`BLOCK`**. [Criterion ledger](../../results/public_val_s5_stock_compare_20261219/gate_recompute.tsv) · [Recorded findings](../../results/public_val_s5_stock_compare_20261219/summary.json)

- **R-1.** `-cpi -append` rewrote the checkpoint-step energy frame at 27 of 27 boundaries. Recomputing from the final record changed 75 intermediate criterion values.
- **R-2.** Three half-window averages lay near a rounding boundary in six-significant-digit output. Two final criterion values exceeded the numerical reproduction tolerance.
- **N-1.** Archived raw logs contain a container hostname. The public tables omit the identifier.

The binary controls also rewrote their final frame on append. Re-evaluating the earlier endpoints from the completed records [preserved all binary decisions](../../results/public_binary2_stock_20261219/sensitivity.json). Only the first segment contributes to speed. The negative RF rates printed on later extensions remain in the archive.

## Before expanding to K = 150

- [x] **Technical pilot.** V71.4 O1 completed the 16 pure inputs assigned to it, including four systems with prior overflows. Use the [RF input checks](ENGINE.md#which-build-applies) on every new topology.
- [ ] **Neutral morphology.** Apply the same cluster definition to all 20 pure trajectories and their references. Extend or replicate the growing neutral mixture. Check sensitivity to the starting assembly and analysis window.
- [ ] **Stock controls.** Extend unresolved short controls and retain evaluation-time snapshots at each checkpoint. Compare matched long windows before drawing equilibrium conclusions.
- [ ] **Charged systems.** Resolve the [C04-D synthetic drift and restart failures](AUDIT.md#charged-systems-and-exploratory-mixtures), then repeat the charged comparison on the intended build. The C04-C pilot cannot clear those checks.

## Public records

[Pure runs and box references](../../results/public_val_s5_20261219/) · [Pure stock controls](../../results/public_val_s5_stock_compare_20261219/) · [Mixture pilots and structural references](../../results/astra_s2/public/binary2_pilot_20261219/) · [Mixture stock controls](../../results/public_binary2_stock_20261219/) · [Rebuild all three figures](REPRODUCE.md#generate-the-tables-and-figures)

[Comparison windows](#box-length-and-aggregation) · [Stock checks](#early-energies-against-stock) · [Benchmark audit](AUDIT.md) · [Reproduce the figures](REPRODUCE.md)
