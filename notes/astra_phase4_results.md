# GROMACS V70 on two Martini 3 systems

17 December 2026 · [Complete patch](../patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) · [Build guide](astra_v70_build.md) · [Interactive results](../results/public_v70/index.html) · [Replay guide](astra_release_replay.md)

**The same executable exceeded 5× on both speed tests. Physical validation was mixed.** Two of three 50 ns membrane runs failed the improper-dihedral energy check against static-list stock. One also failed the angle energy check. All three passed structure, but differences in temperature and energy drift persisted against tuned stock. For the surfactant, the 50 ns run passed against both stock controls. One of three 20 ns runs failed aggregate structure checks. These failures prevent a claim of fully validated physical equivalence on both inputs.

The [public records](../results/public_v70/) include the timing and matched-physics summaries. Use `python3 -B -I -S src/astra_public_check.py` to recompute ratios without a GPU. Footnotes identify files in the private [replay archive](astra_release_replay.md).

## Single-simulation performance

One unshared RTX 4070 Ti SUPER and a Ryzen 9 5950X ran all trials. Each row below represents three complete stock runs alternating with three V70 runs on the same GPU, with identical TPRs, two million steps per run, a 5,000-step performance counter reset and the prescribed trajectory, energy, log and checkpoint writes.

| System and preselected stock | Stock median ns/day | V70 median ns/day | Paired ratio | Against earlier fastest stock | Full process ratio |
|---|---:|---:|---:|---:|---:|
| [A · SC membrane, v2026.4](../results/public_v70/timing_A_v2026.4.json) | 16,563.842 | 101,329.729 | **6.118×** | **6.044×** | 6.061× |
| [B · SURF1268, main](../results/public_v70/timing_B_main.json) | 11,006.774 | 57,902.715 | **5.261×** | **5.117×** | 5.233× |

The paired column divides median GROMACS rates. The extra comparison uses the highest median from the earlier tuned stock sweep across all three versions, 16,765.401 for A and 11,314.791 for B. Against the earlier v2026.4 default-offload runs, 13,466.630 and 9,057.875, V70 reached 7.525× and 6.393×. The full process clock includes program startup, warmup and final output. Each timing covers one simulation and one thread-MPI rank. All aggregate rates are excluded.

| System | Arm | Observed ns/day range | Median µs/step | EDR / XTC / log frames per run | Median active SM MHz by run |
|---|---|---:|---:|---:|---|
| A | Stock | 16,525.424–16,710.856 | 104.324 | 401 / 81 / 81 | 2640, 2640, 2640 |
| A | V70 | 101,236.958–101,538.958 | 17.053 | 401 / 81 / 81 | 2835, 2835, 2835 |
| B | Stock | 11,003.503–11,013.155 | 156.994 | 81 / 201 / 41 | 2820, 2820, 2820 |
| B | V70 | 57,428.062–58,099.396 | 29.843 | 81 / 201 / 41 | 2700, 2715, 2700 |

The slowest V70 run divided by the fastest fresh stock run gives 6.058× for A and 5.214× for B. Automatic GPU boost was left enabled. All arms requested pinning, which GROMACS disabled because of the host CPU quota. B's margin over the faster earlier stock baseline is just 0.701 µs/step. Re-measure on each target host.

Stock used GPU short-range and bonded work on both systems. The primary A reference used six OpenMP threads and CPU update. Its CHOL VSITE3OUT topology prevents stock GPU update. B used sixteen threads and GPU update. V70 used eight threads for both, with ordinary CPU initialization followed by its own device loop.

### All three stock versions

The same V70 library ran all six comparisons. Each stock version produced its own TPR, shared unchanged with V70 within that comparison. Each row contains three stock and three V70 runs in alternating order. The two secondary B blocks used 1.2 million steps to keep every measured interval above 30 seconds. All 36 runs passed the timing audit.

| System and stock | Steps per run | Stock ns/day | V70 ns/day | Paired | Earlier best | Full process | Slowest V70 / fastest paired stock |
|---|---:|---:|---:|---:|---:|---:|---:|
| [A · main](../results/public_v70/timing_A_main.json) | 2,000,000 | 16,123.714 | 101,552.374 | 6.298× | 6.057× | 6.241× | 6.269× |
| [A · v2025.6](../results/public_v70/timing_A_v2025.6.json) | 2,000,000 | 16,105.366 | 101,381.346 | 6.295× | 6.047× | 6.237× | 6.258× |
| [A · v2026.4](../results/public_v70/timing_A_v2026.4.json) | 2,000,000 | 16,563.842 | 101,329.729 | 6.118× | 6.044× | 6.061× | 6.058× |
| [B · main](../results/public_v70/timing_B_main.json) | 2,000,000 | 11,006.774 | 57,902.715 | 5.261× | 5.117× | 5.233× | 5.214× |
| [B · v2025.6](../results/public_v70/timing_B_v2025.6.json) | 1,200,000 | 10,878.571 | 58,186.555 | 5.349× | 5.143× | 5.302× | 5.302× |
| [B · v2026.4](../results/public_v70/timing_B_v2026.4.json) | 1,200,000 | 11,098.306 | 58,190.728 | 5.243× | 5.143× | 5.199× | 5.206× |

Stock used eight threads for the two secondary A versions. On B, all three stock builds used 16 threads and GPU update. The tuned v2025.6 B configuration also requested CUDA Graphs. The 1.2-million-step B trials wrote 121 XTC frames, 49 energy records and 25 log samples each. All comparisons use fresh stock timing legs. The earlier best column uses the same preselected stock rates as the primary table.

## What changed

The [fork](../results/public_v70/commit) starts from GROMACS main `05a553da8ab70cec2657bb669adbc3927ba42d64`. The opt-in loop runs inside `mdrun`. It imports the actual topology and checks both charge states of every particle before omitting zero-valued reaction-field arithmetic. It sorts particles and builds directed Verlet lists on the device. CUDA graphs span search intervals, and bonded work can overlap nonbonded work. A's GPU kernels include virtual-site construction, force spreading and triangle LINCS. B uses 32-bit wrapped fractional coordinates and signed 16-bit neighbor offsets. The device tracks kinetic energy, virial, temperature, pressure, coupling and COM state. The host replays energy samples and writes outputs through GROMACS.

The two input manifests cover 18 files for A and 11 for B. All 29 SHA-256 checks passed. The input MDP, starting structures, topology and ITP files are byte-identical across builds. Both input files keep a 0.020 ps timestep, 1.100 nm LJ and RF cutoffs, V-rescale and C-rescale, and the original search, coupling and output intervals. The A[^raw1] and B[^raw2] receipts contain the complete resolved parameters.

The new pair geometry changes internal Verlet radii. The MDPs leave radii to the buffer estimator. A uses 1.411 / 1.224 nm outer and inner radii, refreshed every 25 / 8 steps. B uses 1.843 / 1.257 nm every 50 / 10 steps. Each outer search also refreshes the inner list. The [buffer calculation](../results/neon_verlet_energy_audit_20261217.md) estimated pressure errors of 0.49955 and 0.49972 bar within the 0.5 bar budget, and energy errors of 0.001585 and 0.002473 kJ/mol/ps per particle within 0.005. A separate [B contact audit](astra_b_contact_audit.md) counted 18,612 missed directed contacts in 32,415,591,194 eligible contacts, all at ages 6–9. The buffered method and FP32 arithmetic do not give identical trajectories.

The list tests covered 128 synthetic fixtures and nine rejection cases[^raw3]. Five additional full-list configurations passed for each membrane[^raw4] and surfactant[^raw5] geometry. These tests exercise multiple layouts. The step-zero and short tests below use the exact timing options.

### Matched kernel profiles

Separate 2,000-step Nsight Systems traces include 2,001 evaluations with step zero. Each profile uses the corresponding timing configuration. The [per-kernel totals](../results/public_v70/profile_kernels.tsv) are divided by the number of evaluations. The cycle-counter runs cover another 5,000 steps. No instrumented run enters the speed comparison.

| GPU kernel group, µs per step | A stock | A V70 | B stock | B V70 |
|---|---:|---:|---:|---:|
| Nonbonded force including energy variants | 11.582 | 5.471 | 38.888 | 16.804 |
| Pruning | 1.635 | 1.642 | 7.221 | 5.520 |
| Bonded | 4.964 | 3.502 | 6.689 | 4.051 |
| Sum of all GPU kernels, including overlap | 20.687 | 19.831 | 63.731 | 35.118 |

On A the sum of recorded kernel times barely changed despite the sixfold improvement. The new loop brings host-side update and coupling work onto the GPU, reduces host/device round trips and overlaps eligible kernels. On B the short-range kernels also got substantially faster. Kernel times overlap, their workloads differ, and profiling adds overhead. These numbers cannot isolate the speedup from any single change. The provider blocked access to Nsight Compute hardware counters with `ERR_NVGPUCTRPERM`. See the [development history](astra_b_contact_audit.md) and [OPUS analysis](opus_prior_art_and_bottleneck_hypotheses.md).

## Numerical checks

| Primary pair | Relative force L₂ | Force RMS per atom, kJ/mol/nm | Absolute potential difference, kJ/mol | Relative virial L₂ | COM speed at step 101, nm/ps |
|---|---:|---:|---:|---:|---:|
| A step zero[^raw6] | 6.102 × 10⁻⁷ | 0.00013364 | 0.03125 | 2.258 × 10⁻⁵ | 2.86 × 10⁻⁹ |
| B step zero[^raw7] | 1.329 × 10⁻⁶ | 0.00026314 | 1.0 | 5.025 × 10⁻⁶ | 1.74 × 10⁻⁹ |

Both passed the final step-zero force, energy and tensor checks, short integrations through step 100, the 25,000-step output and checkpoint checks and separate COM tests. The maximum early divergence ratios were 3.51 for A and 3.23 for B, both consistent with the stock-repeat envelope. No LINCS warning was accepted.

The [acceptance specification](neon_thermo_acceptance_spec.md) records revisions based on stock controls before the final runs. Three B off-diagonal virial components would exceed the earlier component limits. Unmodified stock showed cancellation and an asymmetric tensor. The revised rule also checks all nine components by relative tensor norm, preserves diagonal limits, adds an off-diagonal floor proportional to the stock tensor norm, and tests symmetry. The full JSON keeps the earlier component check. Revisions to the COM RDF, aggregate, temperature fluctuation, improper energy and checkpoint checks are documented in the same specification.

## Paired 50 ns trajectories

Each 50 ns run contains 2,500,000 steps with all output and no timing reset. The static-list stock control changes one environment variable, `GMX_DISABLE_DYNAMICPRUNING=1`. It leaves the TPR untouched. The controls are untimed. All reported drift values are differences of the conserved-energy record per unit time per bead.

| Mean observable | A tuned | A static | A V70 | B tuned | B static | B V70 |
|---|---:|---:|---:|---:|---:|---:|
| Temperature, K | 302.843 | 303.106 | 303.147 | 300.010 | 300.027 | 300.019 |
| Pressure, bar | −0.331 | 0.003 | −0.143 | 1.162 | 0.933 | 1.094 |
| Density, kg/m³ | 1085.393 | 1085.008 | 1085.200 | 993.731 | 993.727 | 993.735 |
| Box X, nm | 6.9090 | 6.9210 | 6.9275 | 20.05844 | 20.05847 | 20.05841 |
| Box Z, nm | 11.3057 | 11.2703 | 11.2470 | 20.05844 | 20.05847 | 20.05841 |
| Potential, kJ/mol | −95,474.36 | −95,451.10 | −95,539.36 | −1,624,829.44 | −1,624,841.44 | −1,624,846.44 |
| Conserved-energy drift, kJ/mol/ns/bead | −1.7063 | +1.1739 | +1.1878 | +0.08340 | +0.08984 | +0.08264 |

**A, v2026.4 TPR.** The stock-only pruning study[^raw8] found the sign reversal of conserved-energy drift on stock CPU and GPU paths. Static-list stock was chosen as the membrane physics control before the final measurements. A thermodynamics[^raw9] failed only the improper-dihedral test against that control. V70 averaged 61.663 and static stock 64.140 kJ/mol, a difference of 2.477 above the 1.967 limit. Tuned stock averaged 62.563 and passed that specific comparison, but the comparisons with tuned stock failed total temperature, kinetic energy, both temperature-group means, conserved-energy drift and area-per-lipid standard deviation. Explicitly retaining both controls is important for interpretation.

A structure[^raw10] passed against both. The EDR mean area per lipid was 0.333333 nm² for V70, 0.332692 for static and 0.331567 for tuned. The corresponding mean tail order parameters were 0.78578, 0.78294 and 0.78260. A matching area and order parameter do not resolve the energy discrepancy.

**B, main TPR.** Thermodynamics[^raw11] and structure[^raw12] passed against both controls. The weighted center-of-mass RDF error was 1.52% against tuned stock and 1.41% against static stock. The surfactant RDF first peak stayed at 0.47 nm. At a 0.60 nm tail cutoff, tuned and V70 each had two cores for all 251 frames. At 0.70 nm V70 showed one single-cluster frame at 13.8 ns. Time series[^raw13]

The separate three 20 ns repetitions[^raw14] reused an identical seed and starting state. All three passed thermo. The first failed the center-of-mass RDF check at 6.43% versus 5% and both tail aggregation checks after a merger at 12.8 ns. The other two passed. An unmodified static-list control also merged at 9.0 ns and failed the same three checks against tuned stock. This is evidence of sensitivity to a rare event. The data cannot establish that coalescence rates are equivalent. [B sensitivity analysis](neon_b_aggregation_sensitivity_20261217.md)

## Membrane repeatability

The three releases resolved the unchanged automatic seed setting differently. All three trajectories started from the same GRO. Within each row the tuned stock, static stock and V70 arms used the same TPR. The first row is the primary 50 ns run above. The remaining rows were planned after the first failure. Release and seed vary together, which limits causal interpretation.

| TPR | Seed | Static improper | V70 improper | Difference | Limit | Failed thermodynamic checks against static stock |
|---|---:|---:|---:|---:|---:|---|
| v2026.4[^raw9] | −211815044 | 64.140 | 61.663 | −2.477 | 1.967 | Improper |
| main[^raw15] | −433132573 | 62.638 | 62.151 | −0.487 | 3.043 | None |
| v2025.6[^raw16] | −273055765 | 63.387 | 60.183 | −3.204 | 2.694 | Improper and Angle |

The energy columns are in kJ/mol. The v2025.6 angle energy difference was −50.173 kJ/mol, outside the 30.848 kJ/mol limit. The [paired records](../results/public_v70/paired_physics_A.json) include the full matrix of tuned and static controls.

| V70 minus static stock, average of three pairs | Mean difference | Between-pair standard error |
|---|---:|---:|
| Improper, kJ/mol | −2.056 | 0.812 |
| Angle, kJ/mol | −21.611 | 14.344 |
| LJ, kJ/mol | −81.259 | 15.851 |
| Potential, kJ/mol | −105.270 | 29.480 |
| Density, kg/m³ | +0.424 | 0.165 |
| Tail order, dimensionless | +0.00672 | 0.00356 |
| Conserved-energy drift, kJ/mol/ns/bead | +0.01476 | 0.00229 |

The standard errors use three independent paired differences as the sampling unit. All three improper, angle and LJ differences had the same sign. Tail order and density shifted upward each time. Structural comparisons passed for all three runs against both controls. A slow change in membrane ordering could connect these observations. The consistent direction of the shifts warrants further investigation, even for observables inside their individual limits. [Independent membrane audit](neon_a_improper_audit_20261217.md)

### Inner-list sensitivity

An extra 50 ns run[^raw17] on the v2026.4 TPR refreshed V70's inner list every step at 1.102 nm. The 1.411 nm outer list, 1.100 nm cutoff and binary were unchanged. The improper mean rose to 62.422 kJ/mol and passed against static stock. The LJ difference narrowed to −13.613 kJ/mol. **Box Z failed** at 11.2228 versus 11.2703 nm, an absolute difference of 0.0475 above 0.0338. Structure passed[^raw18]. The run contributes no timing data.

The [preregistered four-step follow-up](../results/public_v70/paired_physics_A_stride4.json) used the same binary with `GMX5X_PRUNE=4`, a 1.153 nm inner list and the three original TPRs. It compared the new trajectories with the existing controls. These runs also contribute no timing data.

| Mean difference across three 50 ns pairs | Every 8 steps vs static | Every 4 steps vs static | Every 4 minus every 8 steps ± paired SE |
|---|---:|---:|---:|
| Improper, kJ/mol | −2.056 | −0.980 | +1.076 ± 0.798 |
| Angle, kJ/mol | −21.611 | +2.094 | +23.705 ± 6.521 |
| LJ, kJ/mol | −81.259 | +10.151 | +91.410 ± 22.155 |
| Density, kg/m³ | +0.424 | +0.056 | −0.367 ± 0.075 |
| Tail order, dimensionless | +0.00672 | −0.00164 | −0.00836 ± 0.00268 |
| Conserved-energy drift, kJ/mol/ns/bead | +0.01476 | +0.00517 | −0.00959 ± 0.00192 |

All three four-step runs passed the energy and structural comparisons against static stock. The v2025.6 run[^raw19] **failed the area fluctuation check**. The standard deviation was 0.002980 versus 0.002304 nm², a 29.3% difference against a 15% limit. All three failed temperature and drift comparisons against tuned stock. The shorter interval removed the consistent direction of the LJ and angle shifts, but the improper differences remained negative for all three pairs. One trajectory per seed and interval leaves uncertainty about whether list lifetime or slow relaxation caused the shifts. The faster eight-step results cannot inherit the four-step energy passes.

### Evaluating the same coordinates with stock GROMACS

The [CPU re-evaluation](../results/astra_rescore/scored/summary.json) used each TPR's own unmodified stock build with `mdrun -rerun`, CPU nonbonded and bonded forces, one thread and no GPU. The 13 trajectories cover six stock controls and seven V70 runs. Each contributed 101 XTC frames at 0.001 nm precision plus a full-precision final checkpoint. The final time point thus appears in both precisions. All 26 evaluations passed checks of step identity, time and file digests. The [cholesterol analysis](../results/opus_chol/summary.json) independently records bond, angle, improper and tilt distributions.

| Largest absolute saved energy minus stock CPU, kJ/mol | V70 checkpoints | Stock checkpoints | V70 trajectory means | Stock trajectory means |
|---|---:|---:|---:|---:|
| Improper | 0.0000191 | 0.0000153 | 0.0108 | 0.0393 |
| Angle | 0.00171 | 0.00146 | 0.209 | 0.184 |
| LJ | 0.0938 | 0.1875 | 3.179 | 2.787 |
| Potential | 0.0938 | 0.1875 | 4.323 | 4.131 |

The last two columns take the maximum absolute **signed mean residual** across runs. Compression changes the coordinates, so the checkpoint comparison is the cleaner test. On these snapshots a discrepancy in reading or reporting the same energy is far too small to explain the 2.056 kJ/mol paired improper difference. This checks the sampled coordinates only. It does not rule out bias in the dynamics.

The checkpoint dumps also contain the two thermostat integrals and one barostat integral. Averaged over three matched pairs, the eight-step V70 differences from static stock, divided by 50 ns and 5,259 beads, were −0.04560 for lipids, +0.05447 for water and +0.00664 for the barostat, in kJ/mol/ns/bead. Adding the change in total energy (−0.00073 in the same units) gives approximately +0.01478, close to the directly measured +0.01476. The opposing thermostat terms matter. This decomposition alone cannot attribute the discrepancy to one kernel.

## Evidence and limits

- The [machine-readable verdict](../results/public_v70/verdict.json) separates the speed threshold from physical acceptance. The latter remains false. The [build guide](astra_v70_build.md) documents the opt-in CUDA path, supported schedules and topology restrictions. These results cover one GPU and two neutral, orthorhombic systems. General restart, multi-rank, PME and charged-system support remain outside the tested scope.
- The raw replay[^raw20] independently checked all 36 timing runs and re-evaluated the short and thermodynamic checks. The primary decode[^raw21] and supplementary decode[^raw22] reproduced the structural and checkpoint outcomes, including failures. The [replay guide](astra_release_replay.md) explains verification after restoring the artifacts.
- The checks preserve the original settings, topology and output intervals. Reproducing the fastest numbers on a different device, or using the implementation for new production inputs, would need independent timing and physical validation.

[^raw1]: `results/astra_gpu/v2026.4/A/input/input.json`
[^raw2]: `results/astra_gpu/main/B/input/input.json`
[^raw3]: `results/astra_list/verify_v70_synthetic.txt`
[^raw4]: `results/astra_list/verify_v70_A_1.txt`
[^raw5]: `results/astra_list/verify_v70_B_1.txt`
[^raw6]: `results/astra_gpu/v2026.4/A/step0_a48paired.json`
[^raw7]: `results/astra_gpu/main/B/step0_native48.json`
[^raw8]: `results/astra_ablation/A/prune_control_cpu_outer.json`
[^raw9]: `results/astra_gpu/v2026.4/A/thermo_a48paired.json`
[^raw10]: `results/astra_gpu/v2026.4/A/structure_a48paired.json`
[^raw11]: `results/astra_gpu/main/B/thermo_native48x50.json`
[^raw12]: `results/astra_gpu/main/B/structure_native48x50.json`
[^raw13]: `results/astra_gpu/main/B/series50/summary.json`
[^raw14]: `results/astra_gpu/main/B/repeat20/summary.json`
[^raw15]: `results/astra_gpu/main/A/thermo_a48cross.json`
[^raw16]: `results/astra_gpu/v2025.6/A/thermo_a48cross.json`
[^raw17]: `results/astra_gpu/v2026.4/A/thermo_a48fresh.json`
[^raw18]: `results/astra_gpu/v2026.4/A/structure_a48fresh.json`
[^raw19]: `results/astra_gpu/v2025.6/A/thermo_a48p4.json`
[^raw20]: `results/astra_list/all_replay_v70.log`
[^raw21]: `results/astra_list/primary_replay_v70.log`
[^raw22]: `results/astra_list/remaining_decode_v70.log`
