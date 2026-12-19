[Faster Dynamics](README.md) / Evidence review

# What the benchmarks establish

**19 December 2026 · [Timing ledger at 92c64c7](https://github.com/aaltamimi2/faster-dynamics/commit/92c64c7920d59e57912d2103e538d6e572ea8008) · [Separate VAL-S2-A evidence](../../results/public_val_s2_a_20261219/score_long_A.json)**

The neutral engine ran on four GPU architectures. Across two builds it completed 20 surfactant systems, including four that had exceeded the earlier neighbor-list capacity. **The current four-host suite has zero complete stock comparisons.** The old paired speedups describe earlier builds. The strongest bilayer timing result failed its thermodynamic comparison. The charged solver remains experimental.

| Question | Answer supported today | Evidence boundary |
|---|---|---|
| Can the neutral code run on the four GPU families? | Yes, 108 valid timing intervals across 18 configurations. | One measured host per family. No independent host replication. |
| Is it faster than tuned stock on those four hosts? | Unknown. All 20 scheduled comparison cells are incomplete. | 18 have patched trials. Two R2 cells have neither arm. |
| Did increasing list capacity help? | Four earlier failures completed on the larger-capacity build. | Three production inputs have public identity comparisons. One failure occurred in a smoke test. |
| Is the fastest bilayer configuration equivalent? | It failed all three paired temperature and drift checks. | Structural agreement cannot override those failures. |
| Does the ionic solver pass? | No. Two short fixture drift tests and 12 restart comparisons failed. | Full-box C is a separate 20 ns sample. |
| Is there an all-atom, million-particle, multi-GPU or independent pure-water accuracy result? | No such conclusion follows from these runs. | The original plan includes these questions. |

## Changes since the original plan

| Commit | What changed | How it affects the landing page |
|---|---|---|
| [efc4688](https://github.com/aaltamimi2/faster-dynamics/commit/efc4688866c531afca5d6e9b9b20ad7d7554db38) | Added preparation, validation and scoring machinery. Repaired the V72D header test. | Separate implemented checks from experiments that actually ran. |
| [4d51739](https://github.com/aaltamimi2/faster-dynamics/commit/4d51739808034c0af338a89c8c7987e17148af26) | Released the V72D-slim bilayer patch and paired evidence. | Keep 10.892× beside the thermodynamic failure. |
| [5c5d18a](https://github.com/aaltamimi2/faster-dynamics/commit/5c5d18ac3e16af16a8b90cfa17476cf8192f364d) | Released V71.4 O1 and C04-D plus diagnostics and two binary pilots. | Split capacity, sparse electrostatics and exploratory mixtures into separate results. |
| [13c2a66](https://github.com/aaltamimi2/faster-dynamics/commit/13c2a66c2cbf88afc7ef811c71b8cbc93dd601d0) | Published the patched V71.3 matrix. | Report throughput, hardware uncertainty and missing stock arms. |
| [2ee62d5](https://github.com/aaltamimi2/faster-dynamics/commit/2ee62d5ad86b4f4112e57ab9994bcdc23170ae37) | Published the stress-test summaries and earlier overflows. | Retain run duration and engine for each system. |
| [92c64c7](https://github.com/aaltamimi2/faster-dynamics/commit/92c64c7920d59e57912d2103e538d6e572ea8008) | Deposited endpoint structures, trajectories and energies for A/B/C. | Use real full-cell images and signed fits. Correct the displayed duration of C. |

## Single-GPU throughput

The [ledger](../../release/ledger.csv) contains 510 planned units. The 126 measured, valid rows consist of 108 timing intervals, 12 R1 ensemble trajectories and six H1 transfer trajectories. The other 384 entries are marked `PLANNED`. Ledger validity describes execution. A formal equivalence verdict needs the paired scientific data.

**Median simulated µs per day** for V71.3, six timing intervals per populated cell. A uses P4. All others use P10. An em dash means that host–system combination was unscheduled. C is absent because the charged solver is a separate experiment.

| Host | A · Bilayer | B · Neutral | W32768 | M · DMSO | Y · Branched |
|---|---:|---:|---:|---:|---:|
| G1 · RTX 3090 | 74.10 | 38.36 | 65.16 | — | 52.09 |
| R1 · RTX 4090 | 97.38 | 79.05 | 134.21 | 126.88 | 99.49 |
| H1 · H100 NVL* | 65.85 | 58.22 | 100.97 | 83.61 | 75.89 |
| K1 · RTX 5090 | 91.58 | 92.77 | 141.36 | — | 117.34 |

*The [execution report](https://github.com/aaltamimi2/faster-dynamics/commit/13c2a66c2cbf88afc7ef811c71b8cbc93dd601d0) identifies H100 NVL. The [planned hardware](benchmark-matrix.json) and [published table](../../release/tables/table2_performance.md) identify SXM. The scorer copies host metadata from the plan. The ledger identifies H1 by a hash without recording the board variant. Use NVL with attribution pending a sanitized device record.*

Recalculation used measured steps × timestep in fs × 0.0864 / measured wall seconds for ns/day, then divided by 1,000 for µs/day. All timing rows agreed to within 0.001 ns/day. Measured intervals ran 39.810–43.080 s. Each cell has a consistent TPR, device identifier, configuration, reset step, timestep and measured length across its six repeats. G1 and R1 share the same TPR hashes for A and B. Most cross-host inputs differ. Claims about architecture alone would require tighter control over inputs, host, clocks and power limits.

**Why the official table shows missing values.** [The scorer](../../analysis/score_speed.py) returns an incomplete result unless it has all 12 valid legs. The six patched legs can support a descriptive median even when the paired result is missing. The [derived data](data/rates.csv) keep these separate. The released table remains intact. The [paired plot input](../../release/figures/measured.csv) has 20 incomplete rows. The four supplemental figure CSVs and the correctness and scaling tables contain headers only. Absence of a plotted mark cannot be read as zero gain or a passing test.

### Time and electricity can favor different hosts

The ledger also includes sampled GPU joules. Dividing each row’s GPU joules by its measured simulated nanoseconds, then taking the median, gives the following **provisional GPU J/ns**.

| Host | A | B | W32768 | M | Y |
|---|---:|---:|---:|---:|---:|
| RTX 3090 | 279.0 | 883.3 | 511.6 | — | 649.4 |
| RTX 4090 | 130.5 | 327.4 | 193.9 | 205.3 | 261.9 |
| H100 NVL* | 183.6 | 458.7 | 232.1 | 271.5 | 341.5 |
| RTX 5090 | 172.8 | 546.7 | 284.0 | — | 419.9 |

On B the 5090 host delivered about 17% more simulated time per day than the 4090 host while recording about 67% more GPU joules per measured nanosecond. The [power reader](../../src/nova_remote_runner.py) integrates timestamped samples. The public totals cannot independently verify alignment to the reset interval, sampling gaps or whole-machine draw. The numbers are descriptive, exclude CPU and facility costs, and say nothing about stock efficiency or rental price. GPU electricity and molecular energy drift have different physical meanings.

### How much sampling is public?

| Track | Valid rows | Recorded duration | What can be checked |
|---|---:|---:|---|
| R1 ensemble | 12 | 1.20 µs | Three starts each of A P4, A P8, B P10 and Y P10. A P4/P8 share starts. |
| H1 transfer | 6 | 0.60 µs | Three starts each of B and W32768. All six record 5,000,000 steps at 20 fs. |
| Speed | 108 | 4.5126 µs of measured steps | Timing repeats. Exclude these from the ensemble total. |

The [planned transfer](benchmark-matrix.json) length was 50 ns per run. The recorded steps give **100 ns each**. Keep this deviation explicit and define any future analysis window before examining outcomes. The [long-run table](data/long-runs.csv) shows the actual steps converted to ns, planned seeds and TPR hashes. A planned seed is not independent proof of the seed used.

The campaign commit reports 333 valid runs overall, 6.6 µs of ensembles and G0–G3 success with a maximum step-zero relative force error of 1.82 × 10⁻⁶. The public matrix accounts for 126 valid rows and 1.80 µs of ensemble and transfer time. The additional 207 executions, full per-host checks and complete ensemble histories cannot be reconstructed from this ledger. Retain the larger totals as author-reported until the supplemental records are linked.

**A separate 1 µs bilayer check failed for both V71.3 variants.** The [VAL-S2-A comparison](../../results/public_val_s2_a_20261219/score_long_A.json) used tuned and static-list GROMACS 2026.4 controls. P4 failed on BoxX, BoxZ and Lennard-Jones energy. P8 failed on angle energy, chain order and Lennard-Jones energy. The [observable table](../../results/public_val_s2_a_20261219/rows_A.tsv) distinguishes failed, inconclusive and stock-algorithm-sensitive quantities. This comparison is separate from the 100 ns trace and the 64 ns V72D-slim timing pairs.

## Twenty surfactant systems

<picture>
  <source media="(max-width: 660px)" srcset="figures/screen-narrow.png">
  <img src="figures/screen.png" alt="V71.3 finished four systems and had four earlier RowOverflow aborts. V71.4 O1 finished 16 of 16, including the four previously affected systems. All 20 signed conserved-energy slopes are positive.">
</picture>

**a** *Four V71.3 attempts exceeded the 144-entry row capacity. All four systems finished with 192 slots in V71.4 O1.* **b** *Each point is one completed RTX 4090 run, sorted by the signed per-bead slope. Three prior failures have matching production inputs. SURF2138 failed a smoke test. [All 20 records](data/screen.csv).*

The [stress-test summary](../../results/public_val_s5_20261219/summary.json) records `PASS_WITH_NITS` for completion and archive checks. The [run list](../../results/public_val_s5_20261219/runs.tsv) contains the 20 completed trajectories. Earlier failures are retained separately. This is a selected stress sample with one completed run per system, so 20/20 cannot estimate the success probability for arbitrary Martini systems.

| Build | Completed systems | Total time | Median signed drift | Range |
|---|---:|---:|---:|---:|
| V71.3 P10 | 4 | 1.80 µs | +0.082741 | +0.080738 to +0.083597 |
| V71.4 P10 | 16 | 10.55 µs | +0.082619 | +0.061338 to +0.104728 |

The unit is kJ mol⁻¹ bead⁻¹ ns⁻¹. The [original audit code](../../src/val_s5_final_audit.py) fits the conserved quantity against time across the full trace and divides by all sites. Its reported temperature, pressure and density means exclude the initial frame. The word `atom` in the TSV header refers to a coarse-grained site. We matched each tabulated drift and receipt prefix to the JSON summary. The 20 underlying EDR files are outside the public bundle. The different builds ran different system sets, which precludes attributing their median difference to the patch.

Across 67,325–91,677 sites, run means span 299.957–300.066 K, 0.432–1.751 bar and 990.125–1,003.567 kg/m³. The highest drifts occur in SURF1474 and SURF2194. Check those inputs separately for sensitivity to local density and list policy before interpreting a pooled value. [All 20 rows, including density and receipt identifiers](data/screen.csv).

| Earlier V71.3 abort | Step reported | Completed with V71.4 | Public identity evidence |
|---|---:|---:|---|
| SURF2138 | 50 | 350 ns | Smoke failure. No production hash comparison in the identity map. |
| SURF1363 | 2,670,400 | 750 ns | Production TPR and both MDP checks match. |
| SURF1553 | 15,652,800 | 750 ns | Production TPR and both MDP checks match. |
| SURF1307 | 17,840,000 | 750 ns | Production TPR and both MDP checks match. |

The last failure came about 356.8 ns into the run. Short smoke tests alone would have missed it. The execution report says four identical inputs. The public `v714_root.input_identity_vs_v713_failed_receipts` mapping has only three. The private raw logs also retain hostnames. Scrub identifying strings before any wider export.

### What V71.4 changed

The [V71.4 comparison](../../results/astra_s2/public/v714_o1_20261219/summary.json) reports identical live rows in three snapshots and six exact step-zero energy comparisons. **Zero of six force comparisons were bitwise identical** (`step0_bitwise=false`). Cross-build relative L2 errors of 7.117–7.268 × 10⁻⁹ were below the observed V71.3 self-repeat value of 7.394 × 10⁻⁹. Keep both observations. The single sequential V71.3/V71.4 trial yielded 66,396 versus 65,764 ns/day, a ratio of 0.9905. This is too little timing evidence to establish a performance change or equivalence.

## Historical comparisons with stock

Use these figures only with their original builds and tests. The [current root page](../../README.md) also has comparisons to locked earlier winners and development builds. Those answer a different question. Here the reference release is **unmodified GROMACS 2026.4** for all rows.

| GPU and system | Patch | Stock ns/day | Patched ns/day | Ratio and definition | Scientific qualification |
|---|---|---:|---:|---|---|
| 4070 Ti SUPER · A | [V70 P8](../../results/public_v70/timing_A_v2026.4.json) | 16,563.842 | 101,329.729 | 6.118×, ratio of medians | Improper checks failed. Boundary defect. |
| 4070 Ti SUPER · B | [V70 P10](../../results/public_v70/timing_B_v2026.4.json) | 11,098.306 | 58,190.728 | 5.243×, ratio of medians | Merger in one short repeat. Boundary defect. |
| 4070 Ti SUPER · C | [C03](../../results/astra_sysC/public/c03p10j16-v2026.4-paired.json) | 4,005.942 | 26,363.565 | 6.581×, ratio of medians | Solver change. Historical defects. |
| 4080 SUPER · A | [V72D-slim P9](../../notes/astra_v72d_slim_formal.md) | 14,700.722 | 160,676.614 | 10.892×, median paired ratio | Dynamic-stock temperature and drift failed. |

The last row’s median rates would give 10.930× if divided directly. Its registered quantity uses individual paired ratios. The earlier [full V72D receipt](../../results/astra_s2/public/v72d_a_20261218/v72d-p9-paired.json) gave 11.005× on A. It is a separate candidate. The slim release passed 168 kernel comparisons, while three of 86 entries in a separate compiler audit used eight stack bytes with zero spills. The zero-stack requirement failed. Compiler resource checks, force agreement and ensemble equivalence are separate outcomes.

## Charged systems and exploratory mixtures

- **C04-D.** The [charged summary](../../results/astra_s2/public/c04d_pme_20261219/summary.json) records 22/26 original checks and 6/6 supplemental setup checks. The supplemental F1s/F2s runs failed the 0.5 ns drift criterion. All 12 registered restart comparisons failed. Of 1,872 term comparisons, 413 violated the original bound and 154 failed against every reference choice. The [diagnostics](../../notes/astra_c04d_diagnostics.md) identify sensitivity to packed-coordinate reconstruction, ordering and box state. Keep these failures visible.
- **Excluded timing.** C03 wrote stale `Lamb-System` entries on 120/123 rows, C04-D on 0/123. The 0.995526 clock ratio from three pairs is invalid for performance claims. The full C trajectory used for visualization comes from this diagnostic series.
- **Binary pilots.** The [mixture report](../../results/astra_s2/public/binary2_pilot_20261219/summary.json) contains one fresh 350 ns run per pair with 144 molecules of each species. DTAB/SDS used **C04-C** with 88,603 sites and 576 charged, 36,113 ns/day and +0.067768 drift. SURF1345/SURF1369 used **V71.3** with 89,194 neutral sites, 53,549 ns/day and +0.061860. The reported thermal window spans 250–350 ns. Neutral mass-weighted aggregate size increased from 63.95 to 84.35 between its halves. These exploratory rates and structures support no equilibrium or cross-solver speedup claim.

## Reproducibility findings

1. **The deposited samples pass all 12 manifest checks.** EDR times, XTC counts and coordinates place C at 20 ns despite the 21 ns name. The [energy audit](DRIFT.md) gives the actual estimators. Correct the upstream sample description and filenames together in a separately reviewed change.
2. **The release bundle passes 21 checksum checks.** Five further checks cover the stress and diagnostic summaries. Integrity checks authenticate consistency with the published manifest. Only A/B/C have raw energies in this review.
3. **One preparation test fails on the public inputs.** Ten analysis tests and 69 of 70 tests across nine selected source modules passed. The [preparation script](../../validation/inputs/prepare_ab_starts.sh) verifies source manifests even during its dry run. The public benchmark directories lack the common force-field include, indices and original coordinate files. Endpoint structures cannot replace those inputs. [Exact checks and missing paths](REPRODUCE.md#public-input-gap).
4. **Next publication decision.** Keep the stock campaign on hold pending the revised plan. Preserve the fastest valid built-in GPU control and the maximal legal offload record for each future comparison. If the required host or input cannot be matched, keep the original patched observation separate. Publish a speedup only with the registered paired statistic, uncertainty and scientific verdict.

[Inspect the numerical data](data/) · [Reproduce the analysis](REPRODUCE.md) · [Landing-page design](REDESIGN.md)
