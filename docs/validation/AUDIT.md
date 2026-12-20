[Faster Dynamics](../../README.md) / [Benchmarks](README.md) / Audit

# What the benchmarks establish

The RTX 4090 runs on the larger bilayer give descriptive rates for V71.4-SC13. Eight earlier comparisons measure V71.3 throughput against tuned GROMACS 2026.4. Separate [1 µs checks](#long-run-throughput) tested physical agreement.

[Pairs](#same-board-and-input) · [Long runs](#long-run-throughput) · [Surfactants](#twenty-surfactant-systems) · [Charged](#charged-systems-and-exploratory-mixtures) · [History](#historical-comparisons-with-stock)

<a name="2×2-bilayer-timings"></a>

## 2×2 bilayer timings

**A2 on RTX 4090.** V71.4-SC13 P4 recorded **51.2–52.5 µs/day** in 20 ns runs. GROMACS 2026.4 recorded **11.8–12.0 µs/day** in 5 ns runs, pooling dynamic stock S and single-list stock L. Each arm had three run IDs. These are descriptive segment ranges without a paired interval.

In the [55-run table](../../results/public_val_s6_20261219/legs_all_55.tsv), select `module=M2` and `system=A2`. Split `ns_day_log` at each semicolon and divide by 1,000. Take the extrema for S and L together and for P4 separately. Segments from the same run share a trajectory and do not count as independent repeats.

The separate [1 µs study](DRIFT.md#22-bilayers) used SC13 P10 for one Water_v4 run (50.16 µs/day) and one SURF1319 run (46.46 µs/day). Those M1R rates stand alone. The M2 controls cannot supply a speedup for M1R.

## Single-GPU throughput

On the RTX 4090 and 5090, each comparison used the **same board** for both engines. Stock used **different hosts** for the RTX 3090 and H100 NVL. Those ratios are descriptive. The H100 bilayer ratio is a lower bound.

<picture>
  <source media="(max-width: 660px)" srcset="figures/throughput-narrow.png">
  <img src="figures/throughput.png" alt="Twenty workloads across four GPUs. The RTX 4090 and 5090 used same-host stock controls. The RTX 3090 and H100 NVL used fallback hosts. The 3.68-fold H100 bilayer ratio is a lower bound because stock used a faster CPU for updates.">
</picture>

The lower bars show the V71.3 median and six-trial range. Two lighter DMSO bars are supplemental runs without scheduled repeats. On phones stock comes first. A used P4 and the other systems used P10.

### Survey sources and timing policy

**19 December 2026** · [Four-GPU ledger](../../release/ledger.csv) · [Stock controls](../../results/public_4arch_stock_20261219/) · [1 µs results](../../results/public_val_s2_a_20261219/) · [Solubilization pilot](SOLUBILIZATION.md)

[Absolute patch rates](data/rates.csv) · [All 20 stock comparisons](../../results/public_4arch_stock_20261219/stock_vs_patched_4arch_comparison.json) · [Trial counts and timing windows](#how-much-sampling-is-public)

### Same board and input

The eight complete cells span **8.207–11.366×**. Each uses six [matched blocks](#how-much-sampling-is-public) with the same board, release, timestep and TPR. All eight carry `TIMING ONLY` and `science = SCREEN`.

| Workload | RTX 4090 · R1 | RTX 5090 · K1 |
|---|---:|---:|
| A · Bilayer | 9.855× [8.930, 10.875] | 9.337× [9.315, 9.360] |
| B · Neutral micelles | 8.255× [7.871, 8.658] | 11.163× [10.971, 11.358] |
| W32768 · Water | 8.207× [7.651, 8.803] | 9.432× [9.362, 9.503] |
| M · DMSO | 10.076× [9.437, 10.759] | Supplemental only |
| Y · Branched amphiphile | Five pairs only | 11.366× [11.273, 11.459] |

The paired estimate is the geometric mean of patch throughput divided by stock throughput within each block. The 95% Student *t* interval uses log ratios. For RTX 4090 neutral micelles, the separate [medians](../../release/tables/table2_performance.csv) were 9.42 and 79.05 µs/day. The [paired estimate](../../release/figures/measured.csv) was **8.255×**, shown as **8.3×**. Dividing those two medians gives a different result.

**The RTX 4090 branched result (Y) is provisional.** Five pairs give 8.324× [7.842, 8.835]. The [official table](../../release/tables/table2_performance.csv) leaves that result incomplete. RTX 5090 DMSO has one supplemental run per engine and no interval.

<details>
<summary>Missing branched and DMSO trials</summary>

**R1 Y** has five paired blocks and six patched trials. Its provisional estimate is **8.324× [7.842, 8.835]**. The sixth stock leg was deferred at the cap. The [official table](../../release/tables/table2_performance.csv) leaves the result incomplete. The rate columns therefore show the median of five stock rates alongside the median of all six patched rates. **K1 M** used one additional 100 ns patched run and one 10 ns same-host stock run. Its **11.985×** ratio is descriptive. It has no paired interval.

The [official plot input](../../release/figures/measured.csv) contains 20 scheduled comparisons. Eight have all 12 valid legs. Twelve remain incomplete, including both R2 replication cells. The chart above instead shows four GPU models across five workloads, with supplemental G1 M and K1 M observations where the original design scheduled no speed trials. C belongs to a separate solver experiment.

</details>

### Different hosts

The [execution report](https://github.com/aaltamimi2/faster-dynamics/commit/13c2a66c2cbf88afc7ef811c71b8cbc93dd601d0) and [stock comparison](../../results/public_4arch_stock_20261219/README.md) identify H100 NVL. The plan and generated table say SXM. The H100 bilayer used a faster stock CPU for its updates. The other H100 controls updated on the GPU.

<details>
<summary>RTX 3090 and H100 host differences</summary>

The original G1 and H1 hosts were unavailable for stock testing. Stock used unshared boards of the same GPU models on other hosts. These **descriptive ratios** divide separate medians, except for the supplemental G1 M comparison of 100 ns patched to 10 ns stock.

| Stock host | A | B | W32768 | M | Y |
|---|---:|---:|---:|---:|---:|
| G1 · RTX 3090 | 7.77× | 5.79× | 5.71× | 6.41× | 6.46× |
| H1 · H100 NVL* | 3.68× | 5.19× | 5.19× | 4.82× | 5.53× |

**H1 A is a lower bound.** The stock bilayer ran CPU updates on a faster Zen 5 host. All four other H1 controls used GPU updates. The [execution report](https://github.com/aaltamimi2/faster-dynamics/commit/13c2a66c2cbf88afc7ef811c71b8cbc93dd601d0) and [stock comparison](../../results/public_4arch_stock_20261219/README.md) identify H100 NVL. The [plan](benchmark-matrix.json) and [generated table](../../release/tables/table2_performance.md) name SXM. The table inherits planned metadata and the ledger records only a device hash. The asterisk identifies that discrepancy.

</details>

### What the short physical screens measured

Stock means cover 2 ns through the stock endpoint at 10–45 ns. Patched means cover 20–100 ns. Only water and G1 DMSO met every stock check. Bond, angle, temperature or potential-energy checks failed elsewhere. This survey used a 0.20% half-window limit on bonded terms. The [20 pure surfactants](#twenty-surfactant-systems) used 0.25%.

<details>
<summary>Density and stabilization checks</summary>

Stock means span **2 ns to the stock endpoint** (10–45 ns). Patched means span **20–100 ns**. These windows differ. The [comparison record](../../results/public_4arch_stock_20261219/stock_vs_patched_4arch_comparison.json) reports one to three patched starts per cell. The percentages below are the largest absolute differences of the means in each group, relative to the magnitude of the stock mean.

| System | Stock stabilized | Density | Potential energy |
|---|---:|---:|---:|
| W32768 | 4/4 | 0.0365% | 0.0306% |
| B | 0/4 | 0.0178% | 0.0327% |
| M | 1/4 | 0.0107% | 0.0203% |
| A | 0/4 | 0.1182% | 0.2587% |
| Y · G1 and H1, equilibrated input | 0/2 | 0.0182% | 0.0631% |
| Y · R1 and K1, dispersed input | 0/2 | 0.0830% | 0.2976% |

Only water and G1 DMSO met all stock checks. Bond and angle terms frequently exceeded the **0.20%** half-window criterion. Temperature also missed on five controls, and potential energy on G1 A and the two dispersed Y controls. The [20 pure surfactants](#twenty-surfactant-systems) used their own **0.25%** criterion. Longer stock ensembles on equivalent starts remain necessary for the scientific comparison.

</details>

### Time and electricity can favor different hosts

For neutral micelles the RTX 5090 host delivered about 17% more simulated time per day than the 4090 while recording about 67% more GPU joules per simulated nanosecond. These provisional estimates exclude CPU and facility costs. The public totals cannot verify the sampling alignment or whole-machine consumption.

<details>
<summary>Provisional GPU energy in J/ns</summary>

The ledger also includes sampled GPU joules. Dividing each row’s GPU joules by its measured simulated nanoseconds, then taking the median, gives the following **provisional GPU J/ns**.

| Host | A | B | W32768 | M | Y |
|---|---:|---:|---:|---:|---:|
| RTX 3090 | 279.0 | 883.3 | 511.6 | — | 649.4 |
| RTX 4090 | 130.5 | 327.4 | 193.9 | 205.3 | 261.9 |
| H100 NVL* | 183.6 | 458.7 | 232.1 | 271.5 | 341.5 |
| RTX 5090 | 172.8 | 546.7 | 284.0 | — | 419.9 |

On B the 5090 host delivered about 17% more simulated time per day than the 4090 host while recording about 67% more GPU joules per measured nanosecond. The [power reader](../../src/nova_remote_runner.py) integrates timestamped samples. The public totals cannot independently verify alignment to the reset interval, sampling gaps or whole-machine draw. The numbers are descriptive, exclude CPU and facility costs, and say nothing about stock efficiency or rental price. GPU electricity and molecular energy drift have different physical meanings.

</details>

### How much sampling is public?

The [ledger](../../release/ledger.csv) contains 179 valid rows out of 510 planned units. These include 108 V71.3 timings across 18 configurations. The six transfer runs recorded 100 ns each, twice the planned duration. The larger campaign totals remain author-reported. Timing repeats share starting conditions.

<details>
<summary>Trial counts and timing windows</summary>

| Track | Valid rows | Recorded duration | What can be checked |
|---|---:|---:|---|
| R1 ensemble | 12 | 1.20 µs | Three starts each of A P4, A P8, B P10 and Y P10. A P4/P8 share starts. |
| H1 transfer | 6 | 0.60 µs | Three starts each of B and W32768. All six record 5,000,000 steps at 20 fs. |
| Patched speed | 108 | 4.5126 µs of measured steps | Six trials in each of 18 cells. |
| Stock speed | 53 | 0.3475 µs of measured steps | Eight complete six-block sets and five R1 Y blocks. |

The [planned transfer](benchmark-matrix.json) length was 50 ns per run. The recorded steps give **100 ns each**. Keep this deviation explicit and define any future analysis window before examining outcomes. The [long-run table](data/long-runs.csv) shows the actual steps converted to ns, planned seeds and TPR hashes. A planned seed is not independent proof of the seed used.

The [ledger](../../release/ledger.csv) has **179 valid rows** out of 510 planned units. The remaining 331 are marked `PLANNED`. Measured steps × timestep in fs × 0.0864 / wall seconds reproduces ns/day within 0.001. Stock legs ran **41.086–100.826 s**. Patched legs ran **39.810–43.080 s**, including all six R1 W32768 P10 legs at 39.810–39.878 s. The matched legs reset counters at or after step 5,000. Timing repeats do not count as independent ensemble trajectories.

The original campaign reported 333 valid runs, 6.6 µs of ensembles and a maximum step-zero relative force error of 1.82 × 10⁻⁶. The initial 126 public patched rows include 1.80 µs of ensemble and transfer time. The later 53 stock rows do not supply the other 207 original executions. The larger totals and full per-host results remain author-reported.

</details>

### Long-run throughput

**One 1 µs execution per configuration.** The RTX 4070 Ti SUPER rates use complete wall times, including both segments for A P8 and B P10. Both bilayer settings share one tuned stock control. [Wall times](../../results/public_val_s2_a_20261219/throughput.json) · [GPU and input checks](../../results/public_val_s2_a_20261219/integrity.json)

**Neutral micelles passed provisionally.** [VAL-S2-B](DRIFT.md#neutral-micelles) passed 15/15 required tests. The drift difference was +0.019053 against a limit of 0.031591. Six additional observables were inconclusive. These runs establish neither timing uncertainty nor multi-start equivalence.

**A separate 1 µs bilayer check failed for both V71.3 variants.** The [VAL-S2-A comparison](../../results/public_val_s2_a_20261219/score_long_A.json) used tuned and static-list GROMACS 2026.4 controls. P4 failed on BoxX, BoxZ and Lennard-Jones energy. P8 failed on angle energy, chain order and Lennard-Jones energy. The [observable table](../../results/public_val_s2_a_20261219/rows_A.tsv) distinguishes failed, inconclusive and stock-algorithm-sensitive quantities. This comparison is separate from the 100 ns trace and the 64 ns V72D-slim timing pairs.

<details>
<summary>Stock and V71.3 rates at 1 µs</summary>

The [1 µs runs](../../results/public_val_s2_a_20261219/throughput.json) on an RTX 4070 Ti SUPER used one start per system and **one execution per configuration**. These values use 86,400 seconds divided by complete wall time, including both segments for A P8 and B P10. The available [integrity checks](../../results/public_val_s2_a_20261219/integrity.json) identify the GPU and input checks for each record. Reusing A’s tuned control does not create a second stock repeat.

| System | V71.3 | Stock 2026.4 tuned, µs/day | V71.3, µs/day | Ratio | Against static stock |
|---|---|---:|---:|---:|---|
| A | P4 | 26.932 | 94.179 | 3.497× | 3.423× at 27.512 µs/day |
| A | P8 | 26.932 | 98.180 | 3.646× | 3.569× at 27.512 µs/day |
| B | P10 | 11.263 | 57.268 | 5.085× | Missing |

</details>

## Twenty surfactant systems

All 20 pure systems finished, including the four that previously overflowed a neighbor row. Each has one completed patched trajectory. The [stock controls](../../results/public_val_s5_stock_compare_20261219/) used separate RTX 4090 hosts.

<picture>
  <source media="(max-width: 660px)" srcset="figures/screen-narrow.png">
  <img src="figures/screen.png" alt="V71.3 finished four systems and had four earlier RowOverflow aborts. V71.4 O1 finished 16 of 16, including the four previously affected systems. The chart pairs absolute rates from different RTX 4090 hosts. All 20 patched conserved-energy slopes are positive.">
</picture>

**a** *Four V71.3 attempts exceeded the 144-entry row capacity. All four systems finished with 192 slots in V71.4 O1.* **b** *Each point is one completed RTX 4090 run, sorted by the signed per-bead slope. Three prior failures have matching production inputs. SURF2138 failed a smoke test. “Matched” refers to that earlier attempt. Stock and patch columns show µs/day on different hosts. Each ratio is patched divided by stock.* [Patched records](data/screen.csv) · [Twenty stock controls](../../results/public_val_s5_stock_compare_20261219/paired_20.tsv)

### What the new controls add

The [solubilization pilot](SOLUBILIZATION.md) compares early energies and later assembly separately. Across the 20 pure systems the median ratio was **9.14×**. Each TPR matched byte for byte. Different boards, system sets and durations prevent attributing the group difference to V71.4.

The denominator measures 9.8 ns of the first 10 ns stock segment after a 10,000-step reset. Patched logs cover 350–750 ns. Appended segments printed negative rates and contribute no timing. [All 20 comparisons](../../results/public_val_s5_stock_compare_20261219/paired_20.tsv)

<details>
<summary>Stock commands and pilot rates</summary>

**P / S is a cross-host RTX 4090 ratio (descriptive).** Each `rep_prod.tpr` matched byte for byte. All 20 rows record `same_host = no`. Stock ran on one RTX 4090. V71.3 and V71.4 O1 each ran on another board. The numerator uses the patched production log over 350–750 ns. The denominator uses the first 10 ns stock segment after a 10,000-step timer reset, leaving 490,000 measured steps or 9.8 ns. Later appended segments printed negative rates and contribute no timings.

The stock denominator is unmodified GROMACS 2026.4 (`6c69f720`). The fastest valid built-in configuration in the SURF1492 screen used `-nb gpu -bonded gpu -update gpu -ntmpi 1 -ntomp 8`. It measured 9,419.964 ns/day against 7,486.080 by default, a 25.8% increase. All stock runs used the selected configuration. [Configuration screen, timing sources and board assignments](../../results/public_val_s5_stock_compare_20261219/summary.json).

| Patch | Systems | P / S range | Median | Geometric mean | Stock rule met |
|---|---:|---:|---:|---:|---:|
| V71.3 P10 | 4 | 9.29×–9.69× | 9.42× | 9.45× | 1/4 |
| V71.4 O1 P10 | 16 | 8.56×–9.59× | 9.10× | 9.04× | 10/16 |

The full range was 8.56×–9.69× with a 9.14× median across these 20 inputs. Different workloads, boards and timing windows prevent attribution of the difference between the two medians to the patch. V71.4 O1 also retained `step0_bitwise = false`. The [per-system table](../../results/public_val_s5_stock_compare_20261219/paired_20.tsv) reports both rates, the stock endpoint and the stock verdict. The figure uses the corresponding full-precision JSON values before rounding.

</details>

**Stock stabilization is a separate question.** Five controls ended at 10 ns, three at 15 ns and twelve at 20 ns. Eleven met the rule. The other nine reached 20 ns with a difference larger than 0.25% between window halves for a small solute energy term. Four missed on angle energy only, two on bond energy only and three on both. All 20 passed the bulk temperature, pressure, box, potential-energy and Lennard-Jones criteria. “Met” and “Miss” describe this stock check alone.

The energy comparison uses 2 ns through the stock endpoint in both arms. Temperature averaged 0.073 K higher with the patch. SURF1208 showed the largest relative potential-energy difference. One trajectory per arm limits interpretation.

<details>
<summary>Uncertainty and audit findings</summary>

For each system the energy comparison used the same interval on both trajectories, from 2 ns through the stock endpoint. The differences below are patched minus stock over that window. The descriptive z scores use standard errors from 0.5 ns blocks. The 20 rows span different inputs, each with one run per arm. The counts indicate which differences merit inspection and do not establish equivalence.

| Observable | Difference across the 20 systems | Systems with absolute z above 2 |
|---|---:|---:|
| Temperature | −0.048 to +0.233 K | 8/20 |
| Pressure | −0.385 to +0.852 bar | 0/20 |
| Box edge | Largest absolute difference 0.00698% | 10/20 |
| Density | Largest absolute difference 0.02093% | 10/20 |
| Potential energy | Largest absolute difference 0.0411052% | 12/20 |

Temperature averaged 0.073 K higher in the patched runs, with a positive difference in 12 of 20 systems. The largest relative potential-energy difference occurred in SURF1208. [All 280 term comparisons](../../results/public_val_s5_stock_compare_20261219/paired_20_terms.tsv).

**Reproduction findings**

- **R-1.** Restarting with `mdrun -cpi -append` rewrote the energy frame at all 27 checkpoint boundaries. Replaying the final EDR therefore changed 75 intermediate criterion values. The original evaluation-time snapshots reproduced 74 of those 75 values and 647 of 648 intermediate half-window averages.
- **R-2.** Three averages fell within roughly 9 × 10⁻⁹ to 4 × 10⁻⁸ relative distance of a six-significant-digit `gmx energy` rounding boundary. Two final criterion values differed beyond the numerical reproduction rule.
- **N-1.** Private container logs retain a hostname. The public comparison files omit that identifier.

</details>

**The reproduction audit returned `BLOCK`.** All 846 acceptance flags and 20 stock verdicts reproduced. No integrity check blocked the result. The three numerical findings under the prespecified 10⁻⁹ value rule remain on record, along with one privacy note. [Criterion-level results](../../results/public_val_s5_stock_compare_20261219/gate_recompute.tsv) · [Findings and recorded verdict](../../results/public_val_s5_stock_compare_20261219/summary.json) · [Four-file manifest](../../results/public_val_s5_stock_compare_20261219/SHA256SUMS.txt).

### Which systems reached the end

The [stress-test summary](../../results/public_val_s5_20261219/summary.json) records `PASS_WITH_NITS` for completion and archive checks. The [run list](../../results/public_val_s5_20261219/runs.tsv) contains the 20 completed trajectories. Earlier failures are retained separately. This is a selected stress sample with one completed run per system, so 20/20 cannot estimate the success probability for arbitrary Martini systems.

SURF1363, SURF1553 and SURF1307 have matching production inputs. SURF2138 failed in a smoke test and lacks the same public identity check. One overflow occurred 356.8 ns into production. A shorter test would have missed it.

All 20 fitted drift rates were positive. SURF1474 and SURF2194 had the largest values. The public bundle has summaries for these runs and omits the 20 source energy files.

<details>
<summary>Overflows and input matches</summary>

| Earlier V71.3 abort | Step reported | Completed with V71.4 | Public identity evidence |
|---|---:|---:|---|
| SURF2138 | 50 | 350 ns | Smoke failure. No production hash comparison in the identity map. |
| SURF1363 | 2,670,400 | 750 ns | Production TPR and both MDP checks match. |
| SURF1553 | 15,652,800 | 750 ns | Production TPR and both MDP checks match. |
| SURF1307 | 17,840,000 | 750 ns | Production TPR and both MDP checks match. |

The last failure came about 356.8 ns into the run. Short smoke tests alone would have missed it. The execution report says four identical inputs. The public `v714_root.input_identity_vs_v713_failed_receipts` mapping has only three. The private raw logs also retain hostnames. Scrub identifying strings before any wider export.

</details>

<details>
<summary>Run lengths and drift by build</summary>

| Build | Completed systems | Total time | Median signed drift | Range |
|---|---:|---:|---:|---:|
| V71.3 P10 | 4 | 1.80 µs | +0.082741 | +0.080738 to +0.083597 |
| V71.4 P10 | 16 | 10.55 µs | +0.082619 | +0.061338 to +0.104728 |

The unit is kJ mol⁻¹ bead⁻¹ ns⁻¹. The [original audit code](../../src/val_s5_final_audit.py) fits the conserved quantity against time across the full trace and divides by all sites. Its reported temperature, pressure and density means exclude the initial frame. The word `atom` in the TSV header refers to a coarse-grained site. We matched each tabulated drift and receipt prefix to the JSON summary. The 20 underlying EDR files are outside the public bundle. The different builds ran different system sets, which precludes attributing their median difference to the patch.

Across 67,325–91,677 sites, run means span 299.957–300.066 K, 0.432–1.751 bar and 990.125–1,003.567 kg/m³. The highest drifts occur in SURF1474 and SURF2194. Check those inputs separately for sensitivity to local density and list policy before interpreting a pooled value. [All 20 rows, including density and receipt identifiers](data/screen.csv).

</details>

### What V71.4 changed

The [V71.4 comparison](../../results/astra_s2/public/v714_o1_20261219/summary.json) reports identical live rows in three snapshots and six exact step-zero energy comparisons. **Zero of six force comparisons were bitwise identical** (`step0_bitwise=false`). Cross-build relative L2 errors of 7.117–7.268 × 10⁻⁹ were below the observed V71.3 self-repeat value of 7.394 × 10⁻⁹. Keep both observations. The single sequential V71.3/V71.4 trial yielded 66,396 versus 65,764 ns/day, a ratio of 0.9905. This is too little timing evidence to establish a performance change or equivalence.

## Historical comparisons with stock

The [benchmark chart](README.md#throughput-against-stock-gromacs) shows current timing results and [1 µs validation runs](#long-run-throughput). The comparisons here use earlier builds. **V70 and C03 have a periodic-boundary defect.** V70 failed bilayer improper-dihedral checks. A short micelle repeat failed structure after a merger. C03 missed fixed-mesh force parity and failed drift against fixed-grid dynamic stock.

V72D-slim reached 10.892× on the bilayer but failed temperature and drift against its timed control. It passed 168 kernel comparisons and failed the separate zero-stack rule.

[Historical rates, estimators and step times](data/paired-timing.csv) · [CPU and GPU profiles](ENGINE.md#where-each-step-goes)

<details>
<summary>Earlier commands and rates</summary>

**Stock configuration.** For the 4070 Ti SUPER neutral tests, stock A used six OpenMP threads, GPU nonbonded and bonded forces, and CPU update because of its virtual sites and triangles. Stock B used 16 threads, GPU forces and GPU update. In the [stock screen](../../notes/neon_phase1_closeout_audit.md) the winning B release configuration used no graph. The [trial audit](../../notes/neon_phase4_timing_audit_20261217.md) records each selected command. For C, the [confirmed defaults](../../notes/astra_sysC_results.md) outperformed the manually tuned alternatives. PME load balancing selected 128³ and 1.575 nm. The [4080 SUPER bilayer protocol](../../notes/astra_v72d_slim_formal.md) used six stock threads and eight patched threads. These are the measured controls for their respective inputs. No global optimum is implied.

| GPU and system | Patch | Stock ns/day | Patched ns/day | Ratio and definition | Scientific qualification |
|---|---|---:|---:|---|---|
| 4070 Ti SUPER · A | [V70 P8](../../results/public_v70/timing_A_v2026.4.json) | 16,563.842 | 101,329.729 | 6.118×, ratio of medians | Improper checks failed. Boundary defect. |
| 4070 Ti SUPER · B | [V70 P10](../../results/public_v70/timing_B_v2026.4.json) | 11,098.306 | 58,190.728 | 5.243×, ratio of medians | Merger in one short repeat. Boundary defect. |
| 4070 Ti SUPER · C | [C03](../../results/astra_sysC/public/c03p10j16-v2026.4-paired.json) | 4,005.942 | 26,363.565 | 6.581×, ratio of medians | Solver change. Historical defects. |
| 4080 SUPER · A | [V72D-slim P9](../../notes/astra_v72d_slim_formal.md) | 14,700.722 | 160,676.614 | 10.892×, median paired ratio | Dynamic-stock temperature and drift failed. |

The last row’s median rates would give 10.930× if divided directly. Its registered quantity uses individual paired ratios. The earlier [full V72D receipt](../../results/astra_s2/public/v72d_a_20261218/v72d-p9-paired.json) gave 11.005× on A. It is a separate candidate. The slim release passed 168 kernel comparisons, while three of 86 entries in a separate compiler audit used eight stack bytes with zero spills. The zero-stack requirement failed. Compiler resource checks, force agreement and ensemble equivalence are separate outcomes.

</details>

## Charged systems and exploratory mixtures

- **C04-D.** The [charged summary](../../results/astra_s2/public/c04d_pme_20261219/summary.json) records 22/26 original checks and 6/6 supplemental setup checks. The supplemental F1s/F2s runs failed the 0.5 ns drift criterion. All 12 registered restart comparisons failed. Of 1,872 term comparisons, 413 violated the original bound and 154 failed against every reference choice. The [diagnostics](../../notes/astra_c04d_diagnostics.md) identify sensitivity to packed-coordinate reconstruction, ordering and box state.
- **Excluded timing.** C03 wrote stale `Lamb-System` entries on 120/123 rows, C04-D on 0/123. The 0.995526 clock ratio from three pairs is invalid for performance claims. The full C trajectory used for visualization comes from this diagnostic series.
- **Binary pilots.** The [two 350 ns fresh starts](../../results/astra_s2/public/binary2_pilot_20261219/summary.json) now have [short GROMACS 2026.4 controls](../../results/public_binary2_stock_20261219/) on the same RTX 4080 SUPER. V71.3 RF reached 53,549.426 versus 7,774.478 ns/day (6.89×). The measured charged solver **C04-C** reached 36,113.380 versus tuned PME at 3,946.104 ns/day (9.15×). Each rate ratio compares one long run and one short control. The 250–350 ns fitted drifts were +0.061860 and +0.067768 kJ mol⁻¹ bead⁻¹ ns⁻¹, respectively. Both 20 ns stock controls stopped at 14/16 checks and failed to stabilize. Neutral aggregate size rose from 63.95 to 84.35 between window halves. The [solubilization pilot](SOLUBILIZATION.md) compares early means separately from the prior structural references.

[Mixture rates and timing windows](../../results/public_binary2_stock_20261219/rates.tsv) · [C03 force comparison](ENGINE.md#did-the-forces-agree) · [Ionic drift controls](DRIFT.md#ionic-micelles)

## Reproducibility findings

1. **The deposited samples pass all 12 manifest checks.** The [sample description](../../results/public_samples_abc/README.md) distinguishes C’s 21 ns run from the saved EDR and XTC endpoints at 20 ns. The [energy audit](DRIFT.md) uses only recorded observations.
2. **All 69 members of 10 pinned manifests verified.** These include the 12 sample files, 27 release files and 30 additional public records. Matching hashes establish consistency with those records. The stock summaries alone cannot reconstruct every raw trajectory.
3. **One preparation test fails on the public inputs.** Ten analysis tests and 69 of 70 tests across nine selected source modules passed. The [preparation script](../../validation/inputs/prepare_ab_starts.sh) verifies source manifests even during its dry run. The public benchmark directories lack the common force-field include, indices and original coordinate files. Endpoint structures cannot replace those inputs. [Exact checks and missing paths](REPRODUCE.md#public-input-gap).
4. **Next publication decision.** Keep the eight timing results separate from scientific equivalence. A full comparison needs matched 100 ns stock ensembles, the registered statistic and uncertainty, and an explicit verdict. Retain both the fastest valid built-in stock configuration and the maximal legal offload record.

No all-atom, million-particle, multi-GPU or independent pure-water accuracy result follows from this evidence.

<details>
<summary>Limits of the evidence</summary>

| Question | Answer supported today | Evidence boundary |
|---|---|---|
| Can the neutral code run on the four GPU families? | Yes, 108 valid timing intervals across 18 configurations. | One measured host per family. No independent host replication. |
| Is it faster than tuned stock on those four hosts? | Eight complete same-host comparisons on the 4090 and 5090 give 8.207–11.366×. | The 3090 and H100 stock runs used other hosts. |
| Did increasing list capacity help? | Four earlier failures completed on the larger-capacity build. | Three production inputs have public identity comparisons. One failure occurred in a smoke test. |
| Is the fastest bilayer configuration equivalent? | It failed all three paired temperature and drift checks. | Structural agreement cannot override those failures. |
| Did neutral micelles pass? | Preliminary V71.3 passed all 15 required tests. | One 1 µs start, six inconclusive screens and no static control. |
| Did ionic micelles pass? | C03 passed three 50 ns comparisons to tuned stock, failed drift against fixed dynamic stock and missed fixed-mesh force parity. | Later C04-D failed two synthetic drift and 12 restart comparisons. |
| Is there an all-atom, million-particle, multi-GPU or independent pure-water accuracy result? | No such conclusion follows from these runs. | The original plan includes these questions. |

</details>

## Changes since the original plan

The [original plan](GROMACS-validation.md) describes the proposed trials. The ledger records which ran. The [19 December 2026 proposal](drift-study/README.md) specified a 2×1 bilayer. The [completed study](../../results/public_val_s6_20261219/README.md) used 2×2 bilayers and retained the original failures alongside the replacement runs.

<details>
<summary>History through 19 December 2026</summary>

| Commit | What changed | How to interpret the evidence |
|---|---|---|
| [efc4688](https://github.com/aaltamimi2/faster-dynamics/commit/efc4688866c531afca5d6e9b9b20ad7d7554db38) | Added preparation, validation and scoring machinery. Repaired the V72D header test. | Separate implemented checks from experiments that actually ran. |
| [4d51739](https://github.com/aaltamimi2/faster-dynamics/commit/4d51739808034c0af338a89c8c7987e17148af26) | Released the V72D-slim bilayer patch and paired evidence. | Keep 10.892× beside the thermodynamic failure. |
| [5c5d18a](https://github.com/aaltamimi2/faster-dynamics/commit/5c5d18ac3e16af16a8b90cfa17476cf8192f364d) | Released V71.4 O1 and C04-D plus diagnostics and two binary pilots. | Split capacity, sparse electrostatics and exploratory mixtures into separate results. |
| [13c2a66](https://github.com/aaltamimi2/faster-dynamics/commit/13c2a66c2cbf88afc7ef811c71b8cbc93dd601d0) | Published the patched V71.3 matrix. | Report throughput, hardware uncertainty and missing stock arms. |
| [2ee62d5](https://github.com/aaltamimi2/faster-dynamics/commit/2ee62d5ad86b4f4112e57ab9994bcdc23170ae37) | Published the stress-test summaries and earlier overflows. | Retain run duration and engine for each system. |
| [92c64c7](https://github.com/aaltamimi2/faster-dynamics/commit/92c64c7920d59e57912d2103e538d6e572ea8008) | Deposited endpoint structures, trajectories and energies for A/B/C. | Use real full-cell images and signed fits. Correct the displayed duration of C. |
| [51cbdb5](https://github.com/aaltamimi2/faster-dynamics/commit/51cbdb5a131fd139296e54d01f6d9b038e3a8994) | Promoted the redesigned page and added 1 µs results. | Retain the two failed A settings and preliminary B verdict. |
| [80c2393](https://github.com/aaltamimi2/faster-dynamics/commit/80c239337eaf8dc6e3218e6551677729bf49dc01) | Added stock results for 20 surfactants. | Distinguish time-matched energy comparisons from rates measured on different hosts. |
| [21cfffa](https://github.com/aaltamimi2/faster-dynamics/commit/21cfffab591a0c3b6508ed69698e610e252921a0) | Added the four-GPU stock comparison and two stock mixture controls. | Keep same-board timings, fallback hosts and exploratory mixture rates separate. |
| [95a7755](https://github.com/aaltamimi2/faster-dynamics/commit/95a7755d571c1d9b3cf5ad76b61c76e55db80027) | Added the SC13 patch and VAL-S6 evidence. | Separate the short timings from the two 1 µs bilayer trajectories. |

</details>

[Numerical data](data/) · [Reproduce the analysis](REPRODUCE.md) · [Energy drift](DRIFT.md) · [Surfactant pilot](SOLUBILIZATION.md)
