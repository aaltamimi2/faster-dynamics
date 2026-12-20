[Faster Dynamics](../../README.md) / [Benchmarks](README.md) / Energy drift

# How much energy drift is in the deposited runs?

Each larger bilayer ran for 1 µs with V71.4-SC13. Area per lipid differed from stock by +0.002% for Water_v4 (A2W) and +0.020% for SURF1319 (A2S). For SURF1319, the full-window drift slopes have opposite signs.

## 2×2 bilayers

The table gives fitted slopes of the conserved quantity in kJ mol⁻¹ bead⁻¹ ns⁻¹. The [full comparison](../../results/public_val_s6_20261219/m1r_vs_ref.tsv) uses 2–1,000 ns on a 1 ns grid. Δ is patch minus stock, calculated before rounding.

| Bilayer | Stock 2025.4 | SC13 | Δ |
|---|---:|---:|---:|
| A2W | +0.5988 | +0.6224 | +0.0236 |
| A2S | −0.4446 | +0.5206 | +0.9653 |

**Why does the study also report +0.0184?** That figure compares medians of 50 ns slopes. It uses all 20 patched intervals (+0.5211) and 13 positive-slope stock intervals (+0.5027). The [seven excluded stock intervals](../../results/public_val_s6_20261219/segments/ref_parts.tsv) (5, 9, 10, 12, 13, 17 and 20) had a 0.001 nm inner buffer. Both the estimator and the selection changed. This sensitivity analysis uses different numbers of intervals for the two runs.

These are single trajectories. Checks of penetration, chain order and other membrane properties remain open. [Study records and limitations](../../results/public_val_s6_20261219/README.md)

[Bilayer 1 µs](#the-1-µs-bilayer-comparison) · [Bilayer 64 ns](#the-64-ns-bilayer-comparison) · [Neutral](#neutral-micelles) · [Ionic](#ionic-micelles)

## Earlier 1×1 and micelle runs

The conserved quantity rose in all three saved trajectories. A difference from stock can be small even when both engines drift.

<picture>
  <source media="(max-width: 660px)" srcset="figures/drift-narrow.png">
  <img src="figures/drift.png" alt="The conserved quantity rises throughout the two 100 ns neutral runs and the 20 ns ionic run. The signed per-bead slopes are +1.187500, +0.082060 and +0.074774 kJ/mol per ns. Total energy fluctuates on smaller scales.">
</picture>

Signed least-squares slopes in **kJ mol⁻¹ bead⁻¹ ns⁻¹** are +1.187500 for A, +0.082060 for B and +0.074774 for C. Dashed lines fit total energy. Each scale shows change per site since the first frame. [All 1,243 energy samples](data/energy-samples.csv)

A and B cover 100 ns with V71.3 P4 and P10. The C04-D files for C end at 20 ns despite the 21 ns filename. That build failed synthetic drift and restart tests. Three individual traces cannot establish a systematic patch effect.

## Three ways to report the same trajectory

A fitted slope uses every saved point. The mean increment rate uses the endpoints of an evenly sampled series. Multiply a per-bead slope by the full site count to get the whole-box slope.

The bilayer’s drift per bead was **14.5 times** that of the neutral micelles. Their whole-box slopes were much closer. Water accounts for 47% of sites in A and 96% in B. Normalizing by site count cannot identify which interaction caused the drift.

<details>
<summary>Slopes, increments and windows</summary>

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

</details>

### What is being measured

Total energy includes potential and kinetic energy. The conserved quantity also includes applicable thermostat and barostat contributions. In these constant-pressure, constant-temperature runs, a nearly flat total energy can coexist with a steady change in the conserved quantity.

For a reference difference, subtract stock from the candidate over the same window with the same estimator. A positive fitted slope alone cannot identify heating of a component or imply a microcanonical result.

See the GROMACS [integration and coupling definitions](https://manual.gromacs.org/documentation/2026.4/reference-manual/algorithms/molecular-dynamics.html) and [energy analysis help](https://manual.gromacs.org/documentation/2026.4/onlinehelp/gmx-energy.html).

### Calculation

The fits to the three earlier deposited trajectories include step zero and count every topology site, including solvent and virtual sites. The five windows share endpoints. Their ranges show how much the fitted slope changes over time. Each trajectory still represents one start.

<details>
<summary>Fit and endpoint formulas</summary>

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

</details>

[Per-run calculations](data/drift.csv) · [Fifteen fits](data/drift-windows.csv) · [1,243 saved energy samples](data/energy-samples.csv) · [Reader and checks](tools/evidence.py)

## Temperature, pressure and density

These are mixture densities. None measures bulk water. All three pressure targets were 1 bar. The initial water-only fixture used a specified 997 kg/m³ and has no recorded density series.

The means weight each saved instantaneous energy frame equally. Pressure fluctuates strongly, so interpreting a mean requires uncertainty estimates that account for correlations.

<details>
<summary>State averages and water controls</summary>

The means below weight each saved instantaneous EDR frame equally, including the initial frame. They can differ from values produced using stored accumulators or a production-only window. Instantaneous pressures fluctuate strongly. A mean with no correlation-aware uncertainty cannot establish pressure bias.

| Sample | Frames | T, K | Target, K | P, bar | Density, kg/m³ | Volume, nm³ |
|---|---:|---:|---:|---:|---:|---:|
| A | 1,001 | 303.2621 | 303.15 | 4.426 | 1,085.90 | 539.39 |
| B | 201 | 300.0662 | 300.00 | 1.903 | 993.80 | 8,069.79 |
| C | 41 | 300.1158 | 300.00 | 1.140 | 1,002.96 | 10,647.84 |

The target pressure was 1 bar. Each density is total box mass divided by instantaneous volume, averaged over saved samples. A includes lipids, B includes surfactant and C includes surfactant plus salt. None is a bulk-water density. W32768’s initial 997.00 kg/m³ was specified when constructing the box. Its speed records contain no density series.

For a bulk-water claim, publish the water model, thermodynamic state, equilibration exclusion, density and volume traces, effective sample size and paired uncertainty. Validate Martini W against its own stock reference. Keep rigid all-atom TIP3P density and NVE drift in a distinct experiment.

</details>

## The 1 µs bilayer comparison

**Both V71.3 settings failed over 1 µs.** P4 and P8 shared one start and the same tuned GROMACS 2026.4 control. The [VAL-S2-A scorer](../../results/public_val_s2_a_20261219/score_long_A.json) classified conserved energy and temperature as `STOCK-ALGORITHM-SENSITIVE`. Other observables decided the failures, including Lennard-Jones energy in both runs. [Observable-level results](../../results/public_val_s2_a_20261219/rows_A.tsv)

The fitted slopes in kJ mol⁻¹ bead⁻¹ ns⁻¹ were −1.693085 for tuned stock and +1.179188 for static stock. P4 and P8 differed from tuned stock by +2.872913 and +2.872999, both outside ±0.846542. Against static stock the differences were +0.000641 and +0.000726, both inside ±0.589594. The two stock controls failed against each other. The long-run scorer uses unrounded slopes. Compare the [single-start results](../../results/public_val_s2_a_20261219/rows_A.tsv) with [B under the same rule](#neutral-micelles).

<details>
<summary>Four bilayer slopes at 1 µs</summary>

| Run | Conserved slope | Δ vs tuned | ± Limit | Δ vs static | ± Limit |
|---|---:|---:|---:|---:|---:|
| Stock tuned | −1.693085 | — | — | — | — |
| Stock static | +1.179188 | +2.872272 | 0.846542 | — | — |
| V71.3 P4 | +1.179829 | +2.872913 | 0.846542 | +0.000641 | 0.589594 |
| V71.3 P8 | +1.179914 | +2.872999 | 0.846542 | +0.000726 | 0.589594 |

</details>

## The 64 ns bilayer comparison

**V72D-slim reached a median 10.89× in three timing pairs. Every pair failed temperature and drift against dynamic stock.** The RTX 4080 SUPER trials shared a starting input and used one static stock control. This diagnostic is separate from V71.4 and the 100 ns V71.3 trace.

<picture>
  <source media="(max-width: 660px)" srcset="figures/controls-narrow.png">
  <img src="figures/controls.png" alt="In the V72D-slim neighbor-list diagnostic the paired median is 10.89×. All three pairs fail the temperature and conserved-increment limits. Dynamic stock has negative mean drift. The candidate and shared static diagnostic have positive drift.">
</picture>

Median step time fell from 117.55 to 10.75 µs. Each line joins one timed pair. The bars show mean signed conserved-energy increments in kJ mol⁻¹ bead⁻¹ ns⁻¹. [Seven trial records](data/bilayer-control.csv)

**What failed.** The timed candidate differs from dynamic stock by +0.279314 K on average and +2.889085 in the mean increment rate. The latter is the comparison used in the registered check. With the shared static control the mean increment difference shrinks to +0.017354. That change makes neighbor-list policy an important variable to isolate. One reused control cannot establish causation or replace the timed baseline.

The dynamic comparison passed **54/72 thermodynamic** and **30/30 structural** checks with six checkpoints verified. Both temperature groups failed in every pair. Pair 2 additionally failed angle, box height, improper, Lennard-Jones, potential and total energy comparisons. The static-versus-candidate comparison passed 69/72 thermodynamic checks, with two box-height failures and a lipid-area fluctuation failure. Static versus dynamic stock passed 55/72. These are correlated observables.

<details>
<summary>64 ns limits by pair</summary>

**V72D-slim diagnostic, separate from the V71.4 RF line.** The [V72D-slim receipt](../../results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json) contains three paired 64 ns timing trials on one RTX 4080 SUPER and one reused static-list stock control. The test used the same starting TPR across the timed legs. The stock arm used six OpenMP threads, the candidate eight, on a Ryzen 9 5950X. Both requested `-bonded gpu -update cpu`. The candidate performed the update in its own GPU loop. The command line alone therefore does not establish where integration ran. These are timing repetitions with shared starting conditions. The 100 ns A trace above belongs to V71.3.

| Arm | Timed legs | Mean T, K | Mean fitted drift | Mean increment rate |
|---|---:|---:|---:|---:|
| Stock 2026.4, dynamic pruning | 3 | 302.858445 | −1.704061 | −1.705150 |
| V72D-slim, P9 early triangle | 3 | 303.137758 | +1.184340 | +1.183935 |
| Stock, static control | 1 shared | 303.141872 | +1.167087 | +1.166581 |

| Pair | Candidate / stock | ΔT, K | Allowed magnitude, K | Δ increment rate | Allowed magnitude | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 1 | 10.8332× | +0.277662 | 0.153518 | +2.891838 | 0.170352 | Both fail |
| 2 | 10.8921× | +0.270806 | 0.153632 | +2.880882 | 0.169714 | Both fail |
| 3 | 11.0148× | +0.289472 | 0.158826 | +2.894535 | 0.171152 | Both fail |

The receipt stores the fit under `thermo.conserved_drift_kj_mol_ns_bead` and the formal 640-increment comparison under `thermo.means.conserved_drift_per_bead_ns`. The [historical checker](../../src/verify_equiv.py) uses a bound based on three combined standard errors, a floor scaled by the absolute stock slope and a cap. The later validation plan has its own prospective margins. Applying those retroactively would change the test.

</details>

[Per-leg values and limits](data/bilayer-control.csv) · [Formal report](../../notes/astra_v72d_slim_formal.md) · [Receipt reader](../../src/astra_v72d_slim_receipt.py)

## Micelle comparisons

Each green band shows that test’s tolerance for the signed difference between candidate and stock, in kJ mol⁻¹ bead⁻¹ ns⁻¹. A pass applies only to the specified comparison.

<picture>
  <source media="(max-width: 660px)" srcset="figures/micelles-narrow.png">
  <img src="figures/micelles.png" alt="B's preliminary long-run drift difference uses 60% of its tolerance. Three C03 differences use 20 to 22% against tuned stock. The first C03 trajectory passes against fixed static and fails against fixed dynamic stock.">
</picture>

*The upper panel uses a fitted slope. The middle and lower panels use mean increments. The lower panel holds C03 pair 1 fixed. [Machine-readable observations and decisions](data/micelle-criteria.csv).*

### Neutral micelles

**Provisional pass on 15/15 required checks.** V71.3 P10 and tuned GROMACS 2026.4 each ran once for 1 µs from start 200101. There was no static control or independent start. [Preliminary score](../../results/public_val_s2_a_20261219/score_long_B_PRELIMINARY_no_stock_static.json) · [Observable table](../../results/public_val_s2_a_20261219/rows_B_PRELIMINARY.tsv)

The fitted conserved slope rose from +0.063181 to +0.082235 kJ mol⁻¹ bead⁻¹ ns⁻¹. The unrounded difference gives +0.019053, inside ±0.031591. That is a 30.2% increase. Temperature differed by −0.001 K.

Six additional screens were inconclusive, including cluster count, radius of gyration, surfactant diffusion and three radial distribution functions.

<details>
<summary>Neutral checks and uncertainty</summary>

| Observable | Stock | V71.3 | Difference or 90% interval for the difference | Criterion | Result |
|---|---:|---:|---|---|---|
| Conserved slope | +0.063181 | +0.082235 | +0.019053 | ±0.031591 | Pass |
| Temperature, K | 300.004 | 300.003 | −0.001 [−0.00997, +0.00797] | ±0.05 K | Pass |
| Pressure, bar | 1.07586 | 1.10363 | +0.02777 [−0.10532, +0.16086] | ±1 bar | Pass |
| Density, kg/m³ | 993.746 | 993.748 | +0.00020% [−0.00080%, +0.00121%] | ±0.1% | Pass |
| LJ energy per bead, kJ/mol | −24.128408 | −24.128852 | −0.00184% [−0.00484%, +0.00116%] | ±0.05% | Pass |
| Weighted aggregation number | 209.96 | 217.00 | +3.35% [−1.03%, +7.74%] | ±10% | Pass, additional |
| Cluster count | 1.0764 | 1.0021 | −6.90% [−15.84%, +2.03%] | ±10% | Inconclusive |

**Work the calculation.** For one start, the drift limit is the larger of three reported standard errors and half the magnitude of the stock slope. Here 3 SE ≈ 0.0000129 and 0.5 × 0.06318133 = 0.03159067. The difference from the unrounded slopes is +0.01905337. It uses **60.3% of the allowance**, a **30.2% increase** relative to stock. The rule tolerates appreciable differences. It cannot establish negligible energy drift.

The temperature comparison used two one-sided tests. Its full 90% interval lies inside the equivalence margin. Cluster count illustrates why a small point estimate can be insufficient. Its lower confidence bound crosses −10%. The other five inconclusive screens were radius of gyration, surfactant diffusion and the head–head, head–tail and tail–tail radial distribution functions. The other two additional passes were largest aggregate size and monomer fraction. The 15 required observables covered energy, temperature, pressure and its three diagonal components, density, volume, fluctuations and compressibility.

</details>

#### Earlier V70 comparisons on the same system

V70 passed against tuned and static controls at 50 ns. A merger at 12.8 ns drove three structural failures in the first 20 ns pair. Unmodified static stock also merged in a separate run at 9.0 ns. The repeats shared an input and seed.

<details>
<summary>V70 repeats and merger</summary>

The separate [50 ns primary test](../../FINAL_REPORT.md) reported fitted drift of **+0.08264** for V70, **+0.08340** for tuned stock and **+0.08984** for static stock. Structure and thermodynamics passed against both controls. The short repeats below used the same `main` input and seed 723370. The [20 ns summary](../../results/public_v70/paired_physics_B.json) retains individual decisions but omits the underlying numeric limits for these rows. We preserve those decisions without borrowing the 1 µs limits.

| Pair | Stock increment | V70 increment | Δ increment | ΔT, K | Thermodynamics | Structure |
|---|---:|---:|---:|---:|---|---|
| 1 | +0.083317 | +0.082523 | −0.000794 | +0.00177 | Pass | Three failures |
| 2 | +0.083183 | +0.082079 | −0.001104 | −0.05631 | Pass | Pass |
| 3 | +0.083502 | +0.082406 | −0.001096 | −0.03355 | Pass | Pass |

The starting micelles contain 146 and 71 molecules. When they merged in V70 at 12.8 ns, the instantaneous weighted aggregation number jumped from 121.46 to 217. Pair 1 then failed two contact-based aggregation tests and one center-of-mass radial distribution test. A separate unmodified static stock run merged at 9.0 ns. This illustrates how one event can drive several correlated outcomes. [Event and contact analysis](../../notes/neon_b_aggregation_sensitivity_20261217.md)

</details>

### Ionic micelles

**C03 passed all three 50 ns comparisons with tuned stock `main`.**

**With dynamic 192³ stock, the first C03 trajectory failed the drift limit by a factor of 10.7.** It passed drift against static 192³ stock. The [eight runs](../../results/astra_sysC/public/c03p10j16-50ns-through-3.json) shared one TPR and seed 810456. All five structural comparisons passed.

The decision uses the mean increment in kJ mol⁻¹ bead⁻¹ ns⁻¹. In pair 1, C03 minus tuned stock was +0.002371 against ±0.012007. With fixed-grid dynamic stock it was +1.125221 against ±0.105013. The fitted slope can even reverse the sign of the difference.

Fixed-grid dynamic stock also failed drift against both other stock controls. Disabling dynamic pruning changed the list layout from 8×4 to 8×8. These runs cannot separate the two effects.

One tuned stock trajectory merged at 25.8 ns. The rate estimate remains imprecise. An earlier 20 ns C03 trajectory merged at 2.2 ns and failed four structural criteria.

C03’s [starting-force mismatch with fixed PME](ENGINE.md#how-c03-computes-electrostatics) also remains. The 20 ns C04-D trace near the top of this page uses another solver revision. Its [synthetic and restart failures](AUDIT.md#charged-systems-and-exploratory-mixtures) cannot be settled using C03’s 50 ns comparisons.

<details>
<summary>Five ionic comparisons</summary>

**Three 50 ns pairs, C03 and tuned stock `main`.** The [eight-run comparison](../../results/astra_sysC/public/c03p10j16-50ns-through-3.json) contains three tuned controls, three candidates and two fixed-grid controls. All share a TPR and seed 810456. Each supplied 101 energy frames (100 increments) and 251 non-water coordinate frames. The two fixed-grid rows reuse candidate 1. All five structural comparisons passed.

| Stock reference | C03 run | Stock increment | C03 increment | Δ increment | ± Limit | Drift verdict |
|---|---:|---:|---:|---:|---:|---|
| Tuned 1 | 1 | +0.072688 | +0.075059 | +0.002371 | 0.012007 | Pass |
| Tuned 2 | 2 | +0.072830 | +0.075217 | +0.002387 | 0.011652 | Pass |
| Tuned 3 | 3 | +0.072645 | +0.075259 | +0.002614 | 0.011755 | Pass |
| Static 192³ | 1 | +0.076661 | +0.075059 | −0.001603 | 0.007671 | Pass |
| Dynamic 192³ | 1 | −1.050162 | +0.075059 | +1.125221 | 0.105013 | **Fail** |

| Stock reference | Stock fit | C03 fit | Stock T, K | C03 T, K | ΔT, K | ± Limit, K |
|---|---:|---:|---:|---:|---:|---:|
| Tuned 1 | +0.076431 | +0.075062 | 299.978324 | 299.987064 | +0.008740 | 0.150 |
| Tuned 2 | +0.076404 | +0.075209 | 299.986736 | 299.976160 | −0.010576 | 0.150 |
| Tuned 3 | +0.076294 | +0.075340 | 300.011164 | 299.996124 | −0.015040 | 0.150 |
| Static 192³ | +0.076706 | +0.075062 | 299.987076 | 299.987064 | −0.000012 | 0.150 |
| Dynamic 192³ | −1.050126 | +0.075062 | 299.884916 | 299.987064 | +0.102148 | 0.150 |

</details>

<details>
<summary>Thermostat and merger effects</summary>

**Why the sign can change.** In tuned pair 1 the fitted C03 slope is slightly lower than the stock fit. The endpoint increment is slightly higher. Only the latter difference enters the original drift decision. A fit weights the trajectory’s interior differently. The [scoring code](../../src/verify_equiv.py) uses the absolute stock fit, $s$, to set a floor and cap, and combines the two increment standard errors in quadrature.

$$
L = \min\left[\max(0.1,0.25s),\;\max\left(0.005,0.1s,3\sqrt{\mathrm{SE}_{\mathrm{stock}}^2+\mathrm{SE}_{\mathrm{C03}}^2}\right)\right].
$$

Pair 1 gives $s=0.076431$, a floor of 0.007643, a cap of 0.100000 and three combined standard errors of 0.012007. The latter sets the bound. The observed difference of 0.002371 uses **19.7%** of that allowance. The test also requires the individual thermodynamic and structural observables to pass. All three tuned pairs did.

**What changes with the reference.** Dynamic fixed-grid stock also failed drift against tuned stock and static fixed-grid stock. Disabling dynamic pruning changed the pair-list layout from 8×4 to 8×8. The [checkpoint work decomposition](../../notes/astra_sysC_energy_diagnostics.md#splitting-the-endpoint-work) localizes much of the difference. Thermostat rates were −1.113636 for fixed dynamic stock, +0.013229 for static stock and +0.011555 for C03 pair 1. All three barostat rates were close to +0.063. These endpoint integrals isolate the dominant accounting term. They cannot separate pruning from layout or attribute the discrepancy to C03. [Energy terms and list controls](../../notes/astra_sysC_energy_diagnostics.md)

**What the passes leave open.** In pair 2, tuned stock merged clusters of 18 and 22 surfactants at 25.8 ns. C03 retained 14 clusters. The mean cluster counts differed by 0.494 against a limit of one, and weighted aggregation numbers by 1.354 against 2.377. The effective sample size for that stock count was about three. One sustained merger across 150 ns of tuned stock and none in 150 ns of C03 gave a 95% rate-ratio interval from 0 to 39. An earlier 20 ns C03 run merged clusters of 13 and 22 at 2.2 ns and failed four structural criteria. It prompted these repeats and remains separate. [Results and merger analysis](../../notes/astra_sysC_results.md)

</details>

## Why older numbers look different

Two of three V70 bilayer P8 improper-dihedral checks failed. V70 neutral micelles had a short-run merger. The C03 comparison depends on the stock policy. Both 0.5 ns C04-D synthetic tests failed the absolute-rate limit of 0.225176 kJ mol⁻¹ bead⁻¹ ns⁻¹. The runs used different estimators, controls and durations.

<details>
<summary>Earlier tests and references</summary>

| Evidence | Candidate | Comparator | Interpretation |
|---|---:|---:|---|
| [V70 A, 50 ns, P8](../../results/public_v70/paired_physics_A.json) | +1.189662 | +1.174899 static | Mean excess +0.014763. Two of three improper checks failed. |
| [V70 A, 50 ns, P4](../../results/public_v70/paired_physics_A_stride4.json) | +1.180072 | +1.174899 static | Mean excess +0.005173. The smaller difference still accompanies substantial absolute drift. |
| [V70 B, 20 ns](../../results/public_v70/paired_physics_B.json) | +0.082336 | +0.083334 | Mean difference −0.000998. Three repeats used one TPR. A merger affected structure. |
| [C03 C, 50 ns](../../results/astra_sysC/public/c03p10j16-50ns-through-3.json) | +0.075062 to +0.075340 | +0.076294 to +0.076431 tuned | Range of three fits per arm. A fixed-grid dynamic-list stock control gave −1.050126. |
| [C04-D synthetic F1s and F2s](../../notes/astra_c04d_diagnostics.md) | 0.740778 and 0.742762 | Limit 0.225176 | Absolute two-endpoint rates over 0.5 ns. Both fail. These fixtures differ from the full C box. |

The V70 rows use the archived `terms.conserved_drift_per_bead_ns` summaries. A’s stock release and seed vary together across 2026.4, main and 2025.6. The B comparisons use the historical main build. The C03 comparisons report signed fitted slopes with a shared TPR and seed. The final row uses absolute values and a threshold. Pooling these rows would mix controls, estimators, durations and solver families.

</details>

## What the next evidence needs to clarify

The [short A1 comparisons](../../results/public_val_s6_20261219/matched_pairs.tsv) used a descriptive band of ±0.10 kJ mol⁻¹ bead⁻¹ ns⁻¹ for the difference in fitted conserved drift. Across the full comparison windows, **1/17** fell inside the band against dynamic stock S and **15/15** against single-list stock L. The totals pool builds. SC13 alone contributed 1/14 and 12/12, respectively.

In the [selected windows](../../results/public_val_s6_20261219/segments/regime_matched_pairs.tsv), **20/20** fell inside the same band against stock S. This supplement includes 14 SC13 comparisons, three V72D-slim comparisons and three stock L comparisons. The selection and the set of comparisons both changed.

In the 20 fs [M5R stock controls](../../results/public_val_s6_20261219/legs_all_55.tsv), moving from pressure coupling (NPT) to fixed volume (NVT) reduced the fitted slope from +1.2029 to +0.0117 for A1 and from +0.3208 to +0.0062 for A2, in kJ mol⁻¹ bead⁻¹ ns⁻¹. The study’s [C-rescale analysis](../../results/public_val_s6_20261219/opus_drift_decomp.json) attributes much of the NPT slope to how GROMACS records barostat work. The NVE controls and the atomistic TIP3P water test ran in stock GROMACS. They establish no such capability for SC13.

The [archive audit](../../results/public_val_s6_20261219/summary.json) reports `PASS_WITH_NITS` for the records. The study retains the original failures alongside M1R, M5R and M6R replacement runs. Penetration and chain order still need direct tests. Compare matching raw energy files, cadence, thermostat factors and timestamps before attributing differences to list age, inner refresh or constraints. Independent starts are needed to quantify uncertainty.

[Full benchmark audit](AUDIT.md) · [Reproduce this analysis](REPRODUCE.md)
