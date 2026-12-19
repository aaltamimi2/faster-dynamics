[Drift study](README.md) / Run design

# Isolate the causes of membrane drift

**Primary test.** On the actual production 2×1 membrane, does V71.3 P4 pass the same-state, restart and ensemble tests against the fastest valid built-in GPU configuration of the latest stable GROMACS? The smaller 1×1 membrane provides a reference for interpreting transfer. The diagnostic branches separate changes in neighbor treatment, pressure coupling, timestep and system geometry.

This is a prospective design. The [matrix](matrix.csv) contains no measurements. Use a separate output directory per row and retain all failed attempts. [Water controls](WATER.md) have separate settings.

## 1. Freeze the inputs and comparators

1. Complete the [production handoff](A2-HANDOFF.md). Preserve source files read-only. Match all A1/A2 topology parameters, molecule ordering, box vectors, charge states, external potentials, coupling groups and ion counts. Resolve any alternative production settings **before** assigning the A2 rows. If they change the model, report a production transfer result separately. Reserve the size-only interpretation for matched chemistry and preparation.
2. Verify the [stable release](https://manual.gromacs.org/current/download.html) at campaign lock. The [repository freeze](../../../validation/plan/freeze_manifest.json) names **GROMACS 2026.4**, tag commit `6c69f720aa7378fddfee67f99d51aff21ccfb0a2`. If superseded, pin the new stable tag, source digest and matching regression tests in a new study manifest. Rebuild and requalify both sides, including cross-version TPR reading. The patch base `05a553da8ab70cec2657bb669adbc3927ba42d64` is an implementation control only. Exclude prereleases from the primary denominator.
3. Use unmodified release `grompp` with `-maxwarn 0`, `-pp` and `-po`. Archive input plus expanded topology, effective MDP, TPR dump, index, force-field version, source hashes, warnings and complete command. Every pair uses a byte-identical TPR wherever the physics is identical. A stale reader, converted force field or unverified TPR blocks a primary comparison. Where versions require different TPRs, validate physical identity independently and register an amendment before running.
4. Build optimized mixed-precision CUDA binaries using the same compilation environment, appropriate SIMD, FFT libraries and native GPU architecture. Archive `gmx --version`, source/patch/binary hashes, build flags and regression results. Record GPU UUID privately, model, clocks, power cap, CPU, pinning, driver, CUDA, memory, host allocation and filesystem. A CPU-double build is reserved for untimed numerical checks.
5. Freeze the study manifest, endpoints, code, randomization key, input ancestry and exclusions before looking at candidate outcomes. Protect the historical plan and ledger. Keep a private run root such as `study/<freeze>/<row-id>/<attempt>/`. No append or signal tests in production directories.

### Choosing S and L

Use the same GPU and CPU allocation for the entire paired block. Select stock settings with pilot states excluded from scoring. Apply [`17 of the campaign](../GROMACS-validation.md) per workload and host, subject to the separate stock cost plan.

| Arm | Definition | Required evidence |
|---|---|---|
| Smax | Most complete legal built-in GPU offload | Automatic placement and explicit `-nb gpu -bonded gpu -update gpu` probes. For PME also test GPU PME and FFT. Record genuine rejections and actual task placement. |
| S | Fastest correct built-in GPU configuration at fixed accuracy and output | Compare Smax, automatic, GPU nonbonded with CPU update, CPU/GPU bonded and supported graph modes. Include legal CPU FFT or PME hybrids for WAT. Stock may choose CPU update for virtual sites. Preserve stock’s legal automatic list tuning. |
| L | Same stock build, opposite effective list policy | Toggle dynamic pruning with placement, rank count, thread count, error budget, outer interval and radius held fixed. Verify from logs and instrumented pair counts. |
| F | Stock diagnostic with a fresh outer list every step | Verify the actual rebuild, fixed radius, cutoff and no stale inner list. Keep GPU forces wherever supported. |
| P4 | V71.3 with inner pruning stride 4 | Primary native comparison on both sizes. Verify graph replay and final counters. |

Start with one rank and 4/8 physical threads, then 1/2/16 where available on finalists. Check eligible dual-rank layouts, graph auto/on and affinity. Measure at least 5 s after initialization per screen, then the fastest two legal layouts in three ≥15 s trials each. If medians differ by ≤2%, run three more each and use all six. Preserve failures and Smax even if another layout wins. Give native the same CPU allowance and opportunity to tune without changing P4. A reduced pilot gives a **provisional stock control** until the approved baseline design establishes S. Do not make a maximum-performance or speedup claim from drift timings.

Determine S’s effective policy from the log. For static stock set `GMX_DISABLE_DYNAMICPRUNING=1`. For dynamic stock remove the variable completely. Setting it to `0` can still disable pruning. Verify that the dynamic variant actually prunes. Record outer and inner radii, cadence, rolling partitions, pair counts, kernel and effective list life. If the toggle changes the outer list, make a separate matched stock pair using the same explicit interval and radius where supported. An A request of `-nstlist 25` alone cannot establish this. If the two stock policies collapse or fail to match, mark the one-factor contrast unavailable. Keep S unchanged in the primary test.

### Verify the native path

For A1 and A2, the initial candidate is the [V71.3 patch](../../../patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch). The example assumes an empty disposable run directory, clean process environment and verified absolute paths. It describes one **future** leg. Do not export these variables into stock runs.

~~~bash
env GMX5X_NATIVE=graph GMX5X_FULL=1 GMX5X_CI=4 GMX5X_CELLS=1 GMX5X_PRUNE=4 \
  "$P713" mdrun -s "$TPR" -deffnm run -ntmpi 1 -ntomp "$NTOMP" -pin on \
  -nb gpu -bonded gpu -update cpu
~~~

Check `GMX5X_NATIVE active` with `mode=graph`, actual `n`, `ci=4 cells=1 full=1 mask=atom geometry=1x1`, `nstlist=25`, `prune=4`, `q_all_zero=1` and finite radii. Check device identity, end step, completion marker and nonzero graph replays. The command’s CPU update switch concerns ordinary GROMACS task assignment. The patch log must prove native integration. Test the patched build with opt-in unset as a separate ordinary-loop control.

For P1, P8 and P9 change only `GMX5X_PRUNE`. Verify the actual inner radius for **each** stride. For D9 use V72D-slim on A1, stride 9, plus `GMX5X_V72A=approx-tri GMX5X_V72B=tri-early GMX5X_V72B_SORT=1`. Require `GMX5X_V72D_SLIM active early=1 hoist=0 inv_dt_checked=1`, the expected sort and triangle indicators, and completion counters. Compare D9 to V71.3 P9 on identical starts as well as S. Treat every unsupported combination as such. [A2 exceeds the slim specialization](A2-HANDOFF.md#native-dispatch-is-a-specific-question).

## 2. Prepare matched starts

| Field | Registered membrane production profile |
|---|---|
| Force field | Verified neutral Martini 3 topology in both charge states. XYZ periodic, orthorhombic. Reaction field εr 15, εRF 0 (infinite), shifted LJ, 1.1 nm cutoffs, no dispersion correction. |
| Integrator and constraints | Leapfrog `md`, 0.020 ps. Explicit CHOL constraints and virtual sites retained. `constraints=none` adds no inferred constraints. LINCS order 8, 2 iterations, warning angle 90°. |
| Neighbor search | Verlet outer request 25 steps. Buffer tolerance 0.005 kJ mol⁻¹ ps⁻¹ per particle and pressure tolerance 0.5 bar. Record actual lists. |
| Temperature | Two groups, SC_LIPID and W, V-rescale at 303.15 K per group, τT = 1 ps and `nsttcouple=10`. |
| Pressure | Semi-isotropic C-rescale, 1 bar lateral and normal, τp = 8 ps, compressibility 3 × 10⁻⁴ bar⁻¹ both, `nstpcouple=10`. |
| COM and output | Linear System COM removal every 100 steps. Energy calculation every 100 steps, EDR every 5,000, full-system XTC and log every 25,000. Keep final CPT and GRO. No extra TRR in the production path. |

Use the [common stock relaxation](../../../validation/inputs/mdp/cg_relax_A_20ns.mdp) and [A production template](../../../validation/inputs/mdp/cg_prod_A.mdp). Replace seed and step placeholders from the matrix. Check `gmx dump -s` against this table after every preprocessing step. Preserve the original time and define a local zero for each new leg.

- Use D01–D03 for diagnosis and C01–C06 for confirmation. Base integers in [plan.py](plan.py) use distinct system and phase namespaces via the repository seed derivation. For each independent parent draw relaxation velocities, run 20 ns common stock relaxation, and branch all arms for that parent from **one** complete equilibrated state. A raw tile needs the extra decorrelation checks in the handoff first. Archive the original production velocities separately.
- Use stock `grompp -t` with a verified matching state, `gen-vel=no` and `continuation=yes` for production. Verify position, half-step velocity, time, box, COM, constraints and initial coupling state after preprocessing. A new TPR can reset stochastic history. Record the reset and initial accumulator values on every arm. Only claim exact restart for the actual CPT continuation tests.
- Share the production stochastic seed within a block. Different execution orders may consume noise differently. Pairing is by common start. Label seeded relaxations from a shared basin as local sampling. Multiple snapshots of a single slow trajectory require an independent ancestry and decorrelation argument before confirmation.
- Within each feasible paired block, sort by `order_key` after prerequisites and randomize block order with a logged seed. Interleave sizes and treatments. Run D01 smoke legs first. Restart scored legs from the original parent. When an optional block follows later, retain the original controls, check for host changes, and measure a repeated stock sentinel if needed. Never count the sentinel as a new parent.

## 3. Pass the numerical checks

Use [``10–12](../GROMACS-validation.md) and [the numerical limits](../../../analysis/thresholds.py) for each system, patch and active optimization. Where checkpoints at 5, 20 and 50 ns are still missing, run only provisional screens after the initial checks and complete the held-out tests before qualification.

| Gate | Evidence required | Stop condition |
|---|---|---|
| G0 · eligibility | Correct topology, full particle and group counts, dispatch and signed settings. In disposable probes try unsupported dt, tilted box, NVE, extra charges, wrong output schedule and forced slim A2. Verify the input is valid in stock first. | Unexpected acceptance, silent fallback or mutation of an existing file. |
| G1 · lists | Compare GPU pairs, shifts, exclusions and multiplicity to an independent FP64 minimum-image enumeration. Check seams, ±box shifts, scaling, cutoff ties and adjacent representable positions. Record before/after rebuild, pruning and box scaling. | Missing eligible pairs on a fresh list, duplicate force contributions, wrong images or incorrect exclusions. Characterize aged-list misses separately against the error budget. |
| G2 · same state | Start plus three held-out, full-precision stock states per size at 5, 20 and 50 ns. Use the same post-virtual-site force convention and verify all indices. Include potential terms, improper, temperature groups, kinetic energy, virial, pressure tensor, constraints and box. | Any strict failure blocks a parity claim. Retain independent CPU-double results separately and trace the earliest differing substep. |
| G3 · continuation | Uninterrupted 200,000 steps versus splits at 100,000 and 51,253. Test append, separate parts, SIGTERM during replay and backup recovery on isolated copies. Inspect first resumed update and all joins. | Wrong step, history, sums, velocities or box, missing or duplicated samples, unsafe recovery or any silent restart. |

For G1, instrument two full outer cycles at minimum plus a longer trace spanning coupling, COM and output events. Capture the last pre-prune step, the first post-prune step and the step immediately before and after C-rescale. Tag pair errors by list age, species, distance to cutoff and original tile. Count active pairs that were lost between rebuilds, their missing force, energy and tensor virial. A current-state rerun with fresh lists cannot recover the original aged-list decision.

For G2, use untimed binary dumps if `-nsteps 0 -pforce 0` lacks precision or sites. Require relative force L2 ≤5 × 10⁻⁵, atom-vector RMS ≤5 × 10⁻⁴ kJ mol⁻¹ nm⁻¹, every component within 0.01 + 0.0002 × |reference| and each energy term within 0.005 + 0.00002 × |reference| kJ/mol. Apply **all** additional `11 limits including maximum force, zero-charge Coulomb, virial asymmetry and individual pressure components. The earlier energy replays cannot certify forces or update order. Include naturally observed tail states spanning the CHOL R6–R4–R3–C2 improper distribution, including circular deviations ≥20° from −70° where available. Save whether any were observed.

For G3, use `gmx check`, `gmx dump` and an independent reader. Check EDR sample counts, sums and second moments, monotone times, exact group names and full XTC order. Compare same-state updates under G2 and check long-run observables statistically. Require bitwise agreement only for configurations that promise it. Preserve rejected records with a reason.

## 4. Run the experiments in stages

### Matched NPT on both sizes

| Stage | Per arm, per parent | Saved records from step zero | Analysis |
|---|---|---|---|
| Smoke | 2 ns, 100,000 steps | 21 EDR, 5 XTC | Integrity only, including checkpoint accounting |
| Diagnostic | 20 ns, 1,000,000 steps | 201 EDR, 41 XTC | Retain [2, 20] ns, 181 energies, 180 increments, 37 XTC |
| Confirmation | 100 ns, 5,000,000 steps | 1,001 EDR, 201 XTC | Retain [20, 100] ns, 801 energies, 800 increments, 161 XTC |

Verify endpoints explicitly. Exclude unexpected off-stride terminal records from the regular grid and document them. Preserve independent records of accumulated work at the start, exclusion boundary and end as described in [Analysis](ANALYSIS.md). No extra wall-clock checkpoints are assumed to land on an analysis boundary.

1. **Core.** Use S, L and P4 from the same parent on both sizes. First compare absolute drift and work by component. Then compare P4−S, L−S and P4−L. Classify any differing stock policies before interpreting the signs.
2. **Stride.** Compare P1/P4/P8/P9 within V71.3. P1 refreshes the inner selection each step while retaining an older outer list. A stride-dependent inner radius makes this a policy comparison. A separate debug probe with common safe radius and full pair audit is required for a pure cadence claim.
3. **Pressure.** Change τp only from 8 to 16 ps for S and P4, reuse the core parent and seed, and verify that `nstpcouple=10` and list settings remain fixed. Check the actual imported GPU τp. Compare changes in work, anisotropy, area fluctuations and order. A different τp can change equilibration time. Poor mixing remains an inconclusive result.
4. **Rotation.** Rotate A2 positions and velocities +90° around z, exchange Lx and Ly, wrap into a right-handed cell, preserve species and transform directional reference quantities consistently. Reconstruct virtual sites, rotate forces and tensors back for G2. Compare the paired 2×1 and 1×2 effects. These are the same parents. A rotation test detects axis dependence. Resolving aspect ratio separately would require another cell shape at matched area.
5. **Confirmation.** Use untouched C01–C06 with the locked P4, S and L. A candidate selected after inspecting the diagnostic arms needs a new frozen comparison and independent parents. Keep these results separate from the screens.

### Fixed-list isolation in stock

From each prepared D state run the following five branches for both sizes with identical interaction definitions. For all five request `nstlist=1`, `verlet-buffer-tolerance=-1` and `rlist=1.4` nm, with no automatic enlargement of the interval. Verify both the processed input and the runtime search actually rebuild every step. Respect minimum-image limits. Disable dynamic pruning and verify pair completeness. If this layout is unavailable, record the exact failure and use an independently verified CPU reference only as a separate mechanism study. Keep S as the GPU comparator.

| Branch | Temperature / pressure | dt | Steps for 5 ns | Energy interval, steps |
|---|---|---:|---:|---:|
| NPT20 | V-rescale / semi-isotropic C-rescale as above | 20 fs | 250,000 | 10 |
| NVT20 | Same thermostat / fixed box | 20 fs | 250,000 | 10 |
| NVE20 | Both off | 20 fs | 250,000 | 10 |
| NVE10 | Both off | 10 fs | 500,000 | 20 |
| NVE5 | Both off | 5 fs | 1,000,000 | 40 |

Remove global COM momentum once from the common initial state. Use `comm-mode=None` throughout this series. Keep the instantaneous volume and shape of the parent for fixed-volume branches. Set `nstcalcenergy=nstenergy` to the listed interval, record total energy every 0.2 ps and full coordinates every 100 ps. Expect 25,001 energies per branch. Retain [0.020, 5] ns. Report the initial 20 ps separately. NPT20 here changes list policy and COM treatment relative to core. Interpret toggles **within** this five-branch series.

**Synchronize leapfrog velocities.** Save full precision positions, box and velocities with the exact kick phase. Recover a common full-step velocity using the force and constraint impulse appropriate to the saved state. If necessary use a separate calibrated stock extractor to capture both bracketing half-steps with coupling disabled at the branch boundary. Center the velocities, project on the constraint tangent space, remove residual COM and reconstruct virtual-site motion. Derive the correctly phased incoming half-step for each dt by the matched constrained half-kick. Verify reconstruction by a forward half-kick and compare the synchronized kinetic energy, temperature, constraint residual and momentum across arms. Store the method, tolerances, branch files and round-trip errors. Never reuse the same leapfrog half-step for different dt. If synchronization cannot be demonstrated, label independent initializations and withhold the paired timestep conclusion.

Use NPT20 versus NVT20 to test the role of coupling to volume. Use NVT20 versus NVE20 to separate thermostat exchange from isolated dynamics. Use NVE20/10/5 to quantify timestep sensitivity, bounded energy oscillation and signed trend. These stock-only branches cannot attribute a defect to the native integrator. [Future native arms](WATER.md#native-development-requirements) must first reproduce the same isolation settings.

## 5. Stop and retain evidence

Stop the affected path for nonfinite data, instability, constraint warnings, corrupt output, altered physics, unsafe continuation, broken dispatch or failed numerical gates. Preserve the log, final valid state and failure signature. Debug work must be separate from the scored branch. Record infrastructure interruptions independently. A replacement repeats the same parent and arm with a new attempt ID. Never select a replacement because its drift is lower.

At the end of each block publish a row ledger, comparison eligibility, input hashes, effective settings, actual time and cost. Flag missing compulsory evidence explicitly. The [analysis contract](ANALYSIS.md) defines what can be inferred from each completed block.
