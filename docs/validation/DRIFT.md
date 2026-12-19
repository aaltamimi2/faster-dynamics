[Faster Dynamics](README.md) / Thermodynamics

# How much energy drift is in the deposited runs?

**All three saved trajectories have a positive slope in `Conserved En.`** The bilayer’s fitted slope is +1.187500 kJ mol⁻¹ bead⁻¹ ns⁻¹. B and C show +0.082060 and +0.074774 in the same units. These are observations from three particular trajectories. Estimating a systematic bias introduced by a patch requires matched stock trajectories and independent starts.

<picture>
  <source media="(max-width: 660px)" srcset="figures/drift-narrow.png">
  <img src="figures/drift.png" alt="The conserved quantity rises throughout the two 100 ns neutral runs and the 20 ns ionic run. The signed per-bead slopes are +1.187500, +0.082060 and +0.074774 kJ/mol per ns. Total energy fluctuates on smaller scales.">
</picture>

*Each plot shows change from the first saved value divided by all topology sites. Vertical scales differ. The labels give signed least-squares slopes per nanosecond for* **a** *the bilayer,* **b** *neutral micelles and* **c** *ionic micelles. Dashed lines show the total-energy fits. [All 1,243 energy samples](data/energy-samples.csv).*

## Three ways to report the same trajectory

All energy rates below use **kJ mol⁻¹ bead⁻¹ ns⁻¹**, except where the column explicitly says whole box. Keep the sign. Subtracting a reference can produce a small difference even if both systems drift substantially.

| Run | Window | Conserved slope | Mean increment rate | Total-energy slope | Conserved change per bead over run, kJ mol⁻¹ |
|---|---|---:|---:|---:|---:|
| A · V71.3 P4 | 0–100 ns | +1.187500 | +1.186996 | +0.000837 | +118.6996 |
| B · V71.3 P10 | 0–100 ns | +0.082060 | +0.082090 | +0.000020 | +8.2090 |
| C · C04-D | 0–20 ns | +0.074774 | +0.074892 | −0.000116 | +1.4978 |

| Run | Full N | Whole-box conserved slope, kJ mol⁻¹ ns⁻¹ | First half per bead | Second half per bead | Range of five window slopes per bead |
|---|---:|---:|---:|---:|---:|
| A | 5,259 | +6,245.06 | +1.197066 | +1.183031 | +1.175693 to +1.202589 |
| B | 67,566 | +5,544.48 | +0.081874 | +0.082455 | +0.081433 to +0.082460 |
| C | 90,483 | +6,765.78 | +0.074770 | +0.074572 | +0.074205 to +0.075412 |

The apparent ranking depends on the normalization. C has the lowest per-bead value and the highest whole-box value. The number of solvent beads, constrained degrees of freedom, virtual sites, coupling schedules and solver all differ. Dividing by the number of visible non-water beads would inflate B’s value by about 28 times.

### What is being measured

- **Total energy** is the sum of potential and kinetic energies in the EDR file. In these NPT runs the thermostat and barostat exchange energy with the simulated system. A nearly flat total-energy fit can coexist with substantial cumulative exchange.
- **Conserved quantity** is the GROMACS-reported integral including applicable coupling contributions. Its trend is a useful diagnostic of the integration, interaction lists, constraints, coupling and energy accounting taken together. A positive slope by itself cannot identify the responsible operation or quantify heating of one component.
- **Reference difference** subtracts a specified stock estimate from the candidate estimate using the same estimator and window. A matched difference does not measure absolute conservation. No NVE result follows from the NPT records here.

See the GROMACS [integration and coupling definitions](https://manual.gromacs.org/documentation/2026.4/reference-manual/algorithms/molecular-dynamics.html) and [energy analysis help](https://manual.gromacs.org/documentation/2026.4/onlinehelp/gmx-energy.html).

### Calculation

Let $t_i$ denote saved times in ns, $E_i$ the instantaneous saved value in kJ/mol and $N$ the full topology site count. All saved points are included, even step zero. No smoothing, fitted intercept constraint, discarded warm-up or replacement of endpoints was applied.

The slope from ordinary least squares is

$$
d_{\mathrm{fit}}=\frac{\sum_i(t_i-\bar t)(E_i-\bar E)}{N\sum_i(t_i-\bar t)^2}.
$$

The rate from the endpoints is

$$
d_{\mathrm{inc}}=\frac{E_{\mathrm{last}}-E_{\mathrm{first}}}{N(t_{\mathrm{last}}-t_{\mathrm{first}})}.
$$

For uniformly spaced samples the second expression equals the arithmetic mean of successive interval rates. The two estimators differ because a regression uses interior points. Taking the absolute value of each change before averaging would measure fluctuation amplitude as well as drift.

The window check splits A and B into five 20 ns intervals and C into five 4 ns intervals. Both endpoints are included in each interval. Adjacent intervals share a boundary. Their ranges show time sensitivity and are unsuitable as independent-run confidence intervals. C has only nine saved energies per window. The two half-window fits similarly share the midpoint.

[Per-run calculations](data/drift.csv) · [Fifteen fits](data/drift-windows.csv) · [1,243 saved energy samples](data/energy-samples.csv) · [Reader and checks](tools/evidence.py)

## Temperature, pressure and density

The means below weight each saved instantaneous EDR frame equally, including the initial frame. They can differ from values produced using stored accumulators or a production-only window. Instantaneous pressures fluctuate strongly. A mean with no correlation-aware uncertainty cannot establish pressure bias.

| Sample | Frames | T, K | Target, K | P, bar | Density, kg/m³ | Volume, nm³ |
|---|---:|---:|---:|---:|---:|---:|
| A | 1,001 | 303.2621 | 303.15 | 4.426 | 1,085.90 | 539.39 |
| B | 201 | 300.0662 | 300.00 | 1.903 | 993.80 | 8,069.79 |
| C | 41 | 300.1158 | 300.00 | 1.140 | 1,002.96 | 10,647.84 |

The target pressure was 1 bar. Each density is total box mass divided by instantaneous volume, averaged over saved samples. A includes lipids, B includes surfactant and C includes surfactant plus salt. None is a bulk-water density. W32768’s initial 997.00 kg/m³ was specified when constructing the box. Its speed records contain no density series.

For a bulk-water claim, publish the water model, thermodynamic state, equilibration exclusion, density and volume traces, effective sample size and paired uncertainty. Validate Martini W against its own stock reference. Keep rigid all-atom TIP3P density and NVE drift in a distinct experiment.

**Separate 1 µs check.** In [VAL-S2-A](../../results/public_val_s2_a_20261219/score_long_A.json), the verdict was **FAIL** for both V71.3 P4 and P8. Conserved energy and temperature received the category `STOCK-ALGORITHM-SENSITIVE`. The decisive failures were other observables, including Lennard-Jones energy in both runs. [Observable-level results](../../results/public_val_s2_a_20261219/rows_A.tsv).

## The 64 ns bilayer comparison

**Different data set.** The [V72D-slim receipt](../../results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json) contains three paired 64 ns timing trials on one RTX 4080 SUPER and one reused static-list stock control. The test used the same starting TPR across the timed legs. The stock arm used six OpenMP threads, the candidate eight, on a Ryzen 9 5950X. Both requested `-bonded gpu -update cpu`. The candidate performed the update in its own GPU loop. The command line alone therefore does not establish where integration ran. These are timing repetitions with shared starting conditions. The 100 ns A trace above belongs to V71.3.

<picture>
  <source media="(max-width: 660px)" srcset="figures/controls-narrow.png">
  <img src="figures/controls.png" alt="The paired V72D-slim median is 10.89×. All three pairs fail the temperature and conserved-increment limits. Dynamic stock has negative mean drift. The candidate and shared static diagnostic have positive drift.">
</picture>

**a** *Each line connects one timed pair.* **b** *Bars show the mean conserved-energy increment rates, with the single static-list diagnostic below the divider.* **c** *All three paired differences exceed both registered limits. [Seven trial records](data/bilayer-control.csv).*

| Arm | Timed legs | Mean T, K | Mean fitted drift | Mean increment rate |
|---|---:|---:|---:|---:|
| Stock 2026.4, dynamic pruning | 3 | 302.858445 | −1.704061 | −1.705150 |
| V72D-slim, P9 early triangle | 3 | 303.137758 | +1.184340 | +1.183935 |
| Stock, static control | 1 shared | 303.141872 | +1.167087 | +1.166581 |

**What failed.** The timed candidate differs from dynamic stock by +0.279314 K on average and +2.889085 in the mean increment rate. The latter is the comparison used in the registered check. With the shared static control the mean increment difference shrinks to +0.017354. That change makes neighbor-list policy an important variable to isolate. One reused control cannot establish causation or replace the timed baseline.

| Pair | Candidate / stock | ΔT, K | Allowed magnitude, K | Δ increment rate | Allowed magnitude | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 1 | 10.8332× | +0.277662 | 0.153518 | +2.891838 | 0.170352 | Both fail |
| 2 | 10.8921× | +0.270806 | 0.153632 | +2.880882 | 0.169714 | Both fail |
| 3 | 11.0148× | +0.289472 | 0.158826 | +2.894535 | 0.171152 | Both fail |

The receipt stores the fit under `thermo.conserved_drift_kj_mol_ns_bead` and the formal 640-increment comparison under `thermo.means.conserved_drift_per_bead_ns`. The [historical checker](../../src/verify_equiv.py) uses a bound based on three combined standard errors, a floor scaled by the absolute stock slope and a cap. The later validation plan has its own prospective margins. Applying those retroactively would change the test.

The dynamic comparison passed **54/72 thermodynamic** and **30/30 structural** checks with six checkpoints verified. Both temperature groups failed in every pair. Pair 2 additionally failed angle, box height, improper, Lennard-Jones, potential and total energy comparisons. The static-versus-candidate comparison passed 69/72 thermodynamic checks, with two box-height failures and a lipid-area fluctuation failure. Static versus dynamic stock passed 55/72. These are correlated observables.

[Per-leg values and limits](data/bilayer-control.csv) · [Formal report](../../notes/astra_v72d_slim_formal.md) · [Receipt reader](../../src/astra_v72d_slim_receipt.py)

## Why older numbers look different

| Evidence | Candidate | Comparator | Interpretation |
|---|---:|---:|---|
| [V70 A, 50 ns, P8](../../results/public_v70/paired_physics_A.json) | +1.189662 | +1.174899 static | Mean excess +0.014763. Two of three improper checks failed. |
| [V70 A, 50 ns, P4](../../results/public_v70/paired_physics_A_stride4.json) | +1.180072 | +1.174899 static | Mean excess +0.005173. The smaller difference still accompanies substantial absolute drift. |
| [V70 B, 20 ns](../../results/public_v70/paired_physics_B.json) | +0.082336 | +0.083334 | Mean difference −0.000998. Three repeats used one TPR. A merger affected structure. |
| [C03 C, 50 ns](../../results/astra_sysC/public/c03p10j16-50ns-through-3.json) | +0.075062 to +0.075340 | +0.076294 to +0.076431 tuned | Range of three fits per arm. A fixed-grid dynamic-list stock control gave −1.050126. |
| [C04-D synthetic F1s and F2s](../../notes/astra_c04d_diagnostics.md) | 0.740778 and 0.742762 | Limit 0.225176 | Absolute two-endpoint rates over 0.5 ns. Both fail. These fixtures differ from the full C box. |

The V70 rows use the archived `terms.conserved_drift_per_bead_ns` summaries. A’s stock release and seed vary together across 2026.4, main and 2025.6. The B comparisons use the historical main build. The C03 comparisons report signed fitted slopes with a shared TPR and seed. The final row uses absolute values and a threshold. Pooling these rows would mix controls, estimators, durations and solver families.

## What the next evidence needs to clarify

First inspect matching raw EDRs for dynamic stock, static stock and the candidate. Confirm the energy terms, sampling cadence, thermostat factors, work accounting and timestamps. Then test whether the effect changes with outer-list age, inner refresh or constrained updates while holding the input and output schedule fixed. Retain independent starts and report the signed effect with uncertainty. A future microcanonical test would require the same supported Hamiltonian, a fixed box and no thermostat or barostat. The present opt-in path requires coupling, so that test is still open.

[Full benchmark audit](AUDIT.md) · [Reproduce this analysis](REPRODUCE.md)
