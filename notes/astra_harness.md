# Reproducing the Martini benchmark and equivalence checks

The harness treats the 5,259-bead membrane (A) and 67,566-bead surfactant solution (B) as separate experiments. No aggregate throughput enters a speedup ratio. A claim requires two successful same-device comparisons, each against the best measured stock configuration and the default baseline. A pilot, trace, or run that only passes force checks cannot establish that claim.

## Locked inputs

| System | Production MDP | SHA-256 | Manifest files |
|---|---|---|---:|
| A | `sc_membrane_1x1_cg/mdp/05_prod_unrestr.mdp` | `835a997d97a6fccdd3e648fa72a738857ef895b7f2cbe373f75982f53ad96ca4` | 18 |
| B | `sp2_surf1268_rf/prod.mdp` | `cd9a4395a3f0c615b18730b4736b9d59f82ed6b39b5a837c8a11d10e28488bda` | 11 |

`src/verify_equiv.py` pins the digest of each SHA256SUMS.txt and the individual MDP. It rejects missing, extra, linked or modified files. `prepare` stages a temporary exact copy for stock grompp, saves the generated mdout.mdp separately, and records the executable and shared library fingerprints, version, expanded input record, seed and TPR digest. All runs in a suite open the same TPR. A fresh grompp on A selects a different seed. Its outputs must start a separate suite. No change to the production MDP, no grompp warning bypass, no override of nstlist, and no command-line physics edits are permitted. The only MD length override is `mdrun -nsteps`.

| Quantity | A | B |
|---|---:|---:|
| Time step in ps | 0.020 | 0.020 |
| Neighbor search | 25 | 50 |
| V-rescale / C-rescale intervals | 10 / 10 | 10 / 5 |
| Stop-CM | 100 | 100 |
| Energy evaluation / EDR output | 100 / 5000 | 1000 / 25000 |
| XTC interval / beads | 25000 / 5259 | 10000 / 2387 |
| Log interval | 25000 | 50000 |
| Temperature groups and degrees of freedom | SC_LIPID 6622.59, W 7423.41 | System 202695 |
| Thermostat τ in ps | 1 | 1 |
| Barostat τ in ps | 8 | 4 |

## Build and run

Run heavy commands only in `/workspace/gmx5x-lab` on the authorized, label-verified lease. The wrapper `python3 -B src/astra_remote.py ssh '…'` verifies the live ID, project label, allocation, IP and price before opening a connection. The benchmark itself never creates or controls a rental. Build and result directories live on the rental. Only source code, small reports and fixed inputs belong in the local workspace.

```bash
src/bench_harness.sh check
python3 -B -m unittest discover -s src/tests
bash src/astra_build.sh v2026.4 18
bash src/astra_build.sh neutral-rf 16
bash src/astra_build.sh v2025.6 18
bash src/astra_build.sh main 18
```

The build script pins upstream commits, checks for stock modifications, checks the exact applied patch on the separate neutral-RF tree, compiles a shared mixed-precision CUDA library for SM 89 and checks dynamic interposition. The 2026 and main builds use CMake CUDA architectures. The 2025 build uses GMX_CUDA_TARGET_SM. The deployed environment uses Ubuntu 24.04, CUDA 12.8.1 devel, GCC 13, CMake 3.28.3, FFTW3, AVX2_256, thread-MPI, Ninja, NumPy and SciPy. Nsight Systems 2025.5.2 was installed separately. Stock and candidate must use the same compiler, build options and GPU.

The following example assumes a new results directory. The existing GPU experiment has its own prepared inputs in `results/astra_gpu/{v2026.4,v2025.6,main}`. Never overwrite those TPRs. Commands refuse existing run directories.

```bash
h=src/bench_harness.sh
suite=results/astra_example/v2026.4
stock=build/v2026.4/bin/gmx
trial=build/neutral-rf/bin/gmx
"$h" prepare --suite "$suite" --gmx "$stock"
for s in A B; do
    flags=(--device gpu --system "$s" --suite "$suite" --pin on --bonded gpu)
    if [[ "$s" == A ]]; then
        flags+=(--ntomp 6 --update cpu)
        count=400000
    else
        flags+=(--ntomp 16 --update gpu)
        count=275000
    fi
    for variant in stock trial; do
        build=(--label "$variant" --gmx "$stock")
        if [[ "$variant" == trial ]]; then
            build=(--label "$variant" --gmx "$trial" --neutral-rf)
        fi
        for gate in step0 step1 step5 step10 short outputs twin cycles nsys; do
            "$h" run "${flags[@]}" "${build[@]}" --mode "$gate"
        done
        "$h" run "${flags[@]}" "${build[@]}" --mode thermo --steps 2500000
        "$h" run "${flags[@]}" "${build[@]}" --mode time --steps "$count" --resetstep 5000 --repeat 3
    done
    "$h" verify all "$suite/$s/stock" "$suite/$s/trial" --json "$suite/$s/audit.json"
done
```

These counts target the stock and neutral-RF runs. A faster candidate may need longer identical paired runs to reach the 30 s minimum. Use fresh labels for longer paired runs. The opt-in `--main-vsites` flag is for a separate A build based on the pinned main commit with `--update gpu`. It enables GPU virtual sites and triangle constraints. `--graph` enables GMX_CUDA_GRAPH by presence. Unset graph variables are removed from the process environment because even a value of 0 activates presence-based options.

## Interpretation and safeguards

1. **Step 0.** Both production inputs set nstfout to zero. `src/astra_capture.c` interposes the existing shared-library trajectory writer only for step 0, after force spreading and before leapfrog. It copies the full host float32 array to `forces.f32` and forwards every argument. This requires Linux x86-64, little endian, a shared mixed-precision build and one rank. The verifier cross-checks every atom's norm against independent `-pforce 0` diagnostics. It compares vectors, relative L2, maximum and RMS atom errors, the virial tensor and every EDR term from stock `gmx energy -dp`. Missing callbacks, empty force arrays or incompatible layouts cause failure. CPU v2025.6 and v2026.4 and CUDA v2026.4 have passed the observer check.
2. **Short integration.** Steps 1, 5, 10 and 100 check integration, box and energy sanity. The 25,000-step outputs test checks EDR, XTC, GRO and log cadence. XTC must contain all nine box entries, the scheduled atom selection and no extra frames. Final unscheduled log and EDR writes are expected. `verify checkpoint` uses Neon's full-precision checkpoint reader, tests coordinates, box, velocity/COM, constraints and virtual sites. Only two A frames or three B frames exist at that point. The short RDF and ensemble comparisons remain visible as diagnostics. Formal RDF tests apply to multi-ns data.
3. **Twin trajectories.** `--mode twin` starts ten independent prefixes from the identical TPR and leaves full-precision checkpoints at `<label>/twin/<step>/md.cpt`. Use `src/opus_divergence.py` with two stock runs and a candidate. An exact zero in the stock denominator at the first float32 step gives no usable relative envelope. Preserve absolute displacements, velocity errors and any skipped steps in the report.
4. **Ensemble.** `verify thermo` reads disjoint EDR sums and central second moments through stock `gmx dump -e`. It rejects missing or inconsistent nstcalcenergy samples. Means use autocorrelation-adjusted standard errors with the bounds in [the acceptance specification](neon_thermo_acceptance_spec.md). It also reports the original 0.3% bonded-term diagnostic. Temperature, pressure, density, box, potential, group temperatures, APL, fluctuations and conserved-energy drift are checked. `verify structure` reads full trajectories via [Neon's metrics](../src/neon_struct_metrics.py). Production minimum lengths are 25 ns A and 20 ns B. A 5 ns smoke run is insufficient for a production verdict. All gates reject LINCS or excessive pressure-scaling warnings.
5. **Timing.** No observer, pforce, profiling, or cycle instrumentation is allowed. `--resetstep` resets performance counters inside a timing run. Trials must share a GPU UUID, TPR, step count and warmup, retain scheduled output, span at least two XTC and EDR periods and last at least 30 s after warmup. `verify timing` checks the reported rate against elapsed wall time and emits a paired median ratio plus the range. `verify all` additionally checks that the configurations and binaries match across the numerical gates. The best stock selection must be documented separately.
6. **Profiles.** `--mode cycles` sets GMX_CYCLE_ALL and writes cycles.tsv. `--mode nsys` records CUDA, NVTX and OS runtime traces with CUDA graph node granularity, saves the SQLite timeline and exports kernel, API and memcpy tables. `--mode ncu` requires permission to access hardware counters. This host returned ERR_NVGPUCTRPERM, so its NCU attempt is unscored. No host permission changes were made.

## Reproducibility receipts

Every completed run has a pre-launch command.json, post-run run.json, version and hardware identity, parsed timing, output hashes and raw files on the compute host. Verification recomputes the hashes, output checks and log metrics. `src/astra_sweep.py` performs the stock screen. `src/astra_confirm.py` alternates the order of variants by repetition and records GPU clocks once per second outside mdrun. `src/astra_verlet_probe.py` calls the existing v2026.4 library to calculate buffer requirements on each TPR without advancing it. `src/astra_archive.py` streams project-owned static files to the labeled fallback with checks of the raw and compressed byte counts and hashes. The [Drive manifest](../results/neon_drive_manifest_20261217.tsv) identifies the verified Phase 0 copies. The current lease's raw GPU outputs need a separate transfer before teardown.

## Native single-rank path on pinned main

The build is opt-in. Stock preprocessing, pressure and temperature settings, constraints, input snapshots and the output schedule remain in the shared production TPR. The native executable starts with `-nb gpu -bonded gpu -update cpu` for host initialization. It then runs its own single-GPU loop after the stock initial constraints, COM fix and initial kinetic energy calculation. `GMX5X_NATIVE` selects direct launches or whole-epoch graphs. The harness requires both the activation record and the completion record from that loop. The reference run never has these variables.

The list kernel uses atom masks. It calls the stock Verlet buffer estimator with the corresponding 1×1 geometry, unchanged tolerance and outer interval. The derived radius can be larger than stock's 8×8 cluster radius. The pressure error attributed to the outer list is deducted before calculating the inner radius. In particular, the TPR is never modified to pass in an optimized radius. See [A](../results/astra_verlet_A.tsv) and [B](../results/astra_verlet_B.tsv) for the radius probes. The independent verifier checks every resolved radius and the number of searches, prunes, graph launches, samples and compressed frames, including the final step.

A diagnostic build and validation sequence on the assigned host is

```bash
export OPENBLAS_NUM_THREADS=1 PATH=/usr/local/cuda/bin:$PATH
src/astra_build.sh native 18
src/astra_list_variants.sh test 3 2
python3 -B src/astra_native_runs.py B trial01 gate cycles nsys twin
python3 -B src/astra_native_runs.py B screen01 pilot --prune 8
```

Choose a new label whenever flags or code change. `src/astra_rebuild.sh <build-label> --list-version 4` preserves the exact patch and binary hashes of each incremental build. `src/astra_native_runs.py` expects an existing main suite and a verified `stock-port` reference or an explicit `--stock` label. Its pilot timings cannot satisfy the three-run confirmation check. The optional `--fuse-prune` build only fuses directed 1×1 rows. `--ci 4` and `--ci 8` retain split inner rows with separate pruning.

## Virial validation and stock controls

The previous off-diagonal bound of `0.1 + 5e-5 |ref_ij|` rejected four of five independent stock B controls[^raw1] against the original stock main run. All used one CUDA device, the same TPR and the same stock executable, varying only OpenMP thread count. The XZ and ZX entries in the reference differ by 0.470 kJ/mol. Their two old acceptance intervals are disjoint. The single-precision CPU calculation in `mdlib/calcvir.cpp` uses per-thread partial sums of absolute positions times forces and separate shift terms. Pairwise GPU reduction constructs a symmetric tensor.

Following the independent review[^raw2], the harness checks all nine entries with relative Frobenius norm ≤1e-4, reduced from 5e-4. Diagonal limits stay fixed. Off-diagonal limits are the larger of their original bound and 2e-5 times the stock Frobenius norm. The candidate's maximum antisymmetric component must also be below that floor. Every original component bound and its pass/fail status remain in each JSON. All five stock controls pass those checks. The revision is applied uniformly to all comparisons.

The [independent CPU implementation](../src/astra_virial_ref.cpp) reconstructs the linked cells from the TPR fixture, visits each unordered neighbor once and evaluates LJ, exclusions, bonds and angles in double precision. It also offers a second calculation with rounded periodic images. On B it found 1,621,028 active LJ pairs. The largest off-diagonal difference from the full double reference was 0.00646 kJ/mol in native02 and 0.262–1.019 kJ/mol across the stock runs. Reference values[^raw3] and force and tensor comparison[^raw4] are retained locally. The initial B structural comparison still failed the separate COM RDF criterion. No throughput claim follows from the virial result.

## Paired trials and the stock ensemble controls

A and B use the [revised acceptance criteria](neon_thermo_acceptance_spec.md). The reason for each revision and its numerical effect should accompany the original diagnostics. In particular, the first tests on stock exposed false rejections from asymmetric virial roundoff, short time series, and sparsely sampled shells of B's molecular center-of-mass RDF. The original raw virial and RDF measures remain in the audit. The two COM comparisons use volume weighting and a separate check above 0.30 nm. For A, GROMACS's V-rescale restarts the random generator on the same step for both groups, which correlates their temperature fluctuations. The independent-groups prediction for total temperature variance is diagnostic.

A's ensemble comparison uses two stock references. The tuned stock's rolling pruning changes conserved-energy drift between otherwise identical stock runs. See the CPU and GPU controls[^raw5]. For the primary physics reference the unmodified stock binary for each compared release runs with the same TPR, command and environment as the tuned stock except for `GMX_DISABLE_DYNAMICPRUNING=1`. This disables rolling pruning in stock. The outer list still refreshes every 25 steps. The native list uses its own atom-mask buffer estimate with the TPR's Verlet tolerance. The change to the control is explicit. A candidate passing this comparison can still differ from tuned stock in drift. Interpret both results.

* Pass `--stock-outer-control` to the harness only for an untimed stock thermo run. Use a separate `stock-outer` directory. The verifier compares both logged stock radii and rejects differences in command, build, environment beyond the one switch, TPR, nsteps, device and other input identities.
* Use `--stock-outer` with `src/astra_native_runs.py A LABEL thermo structure` and `all`. The report keeps the tuned comparison in `tuned_stock_diagnostics`. Stock throughput, step 0, the short tests, and checkpoint checks still use the tuned stock. For B omit the switch.
* Check `src/astra_stopcm.py LABEL` on the same executable and list options. Checkpoints are pre-update. Step 100 records velocities just before COM removal and step 101 records the result. A step divisible by 100 is therefore an unsuitable sample for a strict post-removal limit. The step-101 check also accounts for pressure scaling after that step's LINCS solve.
* Start timing with identical `--steps`, `--reset 5000` and `--repeat 3` on both sides. Use `all` before rebuilding. Each accepted repeat must cover at least 30 s and must use the same binary, options and TPR as its other validation runs. A different GROMACS release can have an incompatible TPR format. Record its own input digest and baseline separately from the paired ratio.
* `python3 -B src/astra_receipts.py A n09a8 --build native09` retrieves the small records and exact source patch from the approved active host, verifying its hash. It deliberately excludes the raw execution artifacts. Retain the full suite, including the TPR and the raw EDR, XTC, CPT, logs and profiles, in the off-host archive for full verification.

## Unified V70 replay

The [V70 build guide](astra_v70_build.md) supplies the pinned fork, complete patch, CLI flags and supported input restrictions. For the formal comparison the primary pairs are A against stock v2026.4 and B against stock main. Each primary uses 2,000,000 steps with the same counter reset after 5,000. The three alternating comparisons use identical settings within each arm, including all output. The other releases have fresh pairs in separate suites. Their 1,200,000-step B runs and 2,000,000-step A runs also require at least 30 seconds of measured time. All throughput checks and validation ledgers remain separate.

The long B trajectories use the names `stock-port50`, `stock-outer50` and `native48x50`. The paired timing is under `stock-port` and `native48`, which also hold the first 20 ns comparison. On A the v2026.4 pair uses `stock-port`, `stock-outer` and `a48paired`. The main and v2025.6 comparisons use `stock-f4` and `a48cross` with `stock-outer50` as the physical control. B's secondary timings use `stock-f4` and `b48cross`. See the [archive replay instructions](astra_release_replay.md) for the input, raw-result and lightweight verification commands. In particular, a successful file replay can reproduce a failed thermodynamic or structural check.

## Private records

These paths refer to the original lab workspace. The [RF replay guide](astra_release_replay.md) describes the retained data and public checks.

[^raw1]: `results/astra_gpu/main/B/virial_controls.json`
[^raw2]: `inbox/astra/20261217_1326_from_neon_virial_gate_locked.md`
[^raw3]: `results/astra_gpu/main/B/virial_reference.tsv`
[^raw4]: `results/astra_gpu/main/B/virial_reference_compare.json`
[^raw5]: `results/astra_ablation/A/prune_control_cpu_outer.json`
