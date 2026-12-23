# AA-V2 inputs and restart contract

## Check a run

From the AA tree, set `GMX5X_AA_BIN` to the compiled executable if it is outside the wrapper directory. This example uses the paired DDAO input layout. Preflight reads the topology and start state on the CPU and prints JSON.

```sh
case_dir="$PWD/.work/vera/aa_v2/parity/inputs/ddao"
container/gmx5x_aa_hpc_run.sh mdrun --dir "$case_dir" \
    --top run.top --gro conf.gro --mdp npt.s4.mdp \
    --trr "$case_dir/start4/start.trr" --out-dir "$PWD/output" --check-inputs
```

Remove `--check-inputs` to run on an allocated GPU. The container entry point accepts the same arguments. `--top`, `--gro` and `--mdp` resolve relative to `--dir` first. Pass the full path for `--trr` or `--frame-prefix`. A TRR start uses the first full-precision frame in input atom order. Use matching 2 fs or 4 fs starts for stock comparisons. Generating new velocities locally does not reproduce the stock random sequence.

## Inputs

- An explicit topology can contain multiple solute molecule types, copies, ions and rigid three-site TIP3P waters. The loader tracks the permutation between the input order and the internal solute-first order. Use orthorhombic periodic boxes.
- Each `#include` searches the directory of the file containing the directive, then the MDP’s `-I` directories in order, then the colon-separated `GMXLIB` paths. Relative search paths are evaluated at each nesting level. Use an absolute `-I` path to share one directory across levels. Supply the required force-field files with the run.
- The reader applies object-like `-D` and `#define` substitutions once each in declaration order, as in `grompp`. Empty definitions only control conditionals. Redefining a name keeps its position. Removing it with `#undef` and defining it again moves it to the end. Function-like macros and arithmetic expressions are unsupported.
- The supported CHARMM-style subset includes harmonic bonds and angles, Urey–Bradley terms, proper functions 1 and 9, periodic improper function 4, harmonic improper function 2, explicit exclusions and 1–4 pairs. CMAP and water H-site Lennard-Jones interactions are rejected. Water H-site LJ is present in some CHARMM distributions. Inspect the topology before using it.
- Dihedrals with inline parameters use those values directly. For table lookups, the first most-specific matching pattern wins in either direction. Proper functions 1 and 9 share one table. Contiguous type-9 terms for the same ordered pattern are additive. Ambiguous redefinitions and duplicates that would double a potential are rejected. In two-type notation, periodic improper function 4 uses the middle types, and harmonic improper function 2 uses the outer types.
- `constraints = h-bonds` follows the GROMACS atom name rule. `H` must come first or immediately after one leading digit. Chemical hydrogen identification for mass repartitioning is independent. Each connected set of solute constraints must have a single central atom with one to four distinct partners. Chains of three or more constrained bonds and constrained rings are unsupported. A flexible harmonic period shorter than five steps stops preflight. AA also checks the 1–3 springs used to represent Urey–Bradley terms. Stock grompp issues a warning for short bond periods and refuses them at the default warning allowance.
- Supply `coulombtype = PME` and a supported timestep in the file or via `--dt`. The stock defaults of cutoff electrostatics and 1 fs are unsupported. Use equal `rcoulomb` and `rvdw` (both default to 1 nm). For force switching set `rvdw-switch` explicitly. Single-group V-rescale and isotropic C-rescale are supported. `--mode md` is implicit with an MDP. Explicit CLI values override MDP settings. The diagnostic modes select their own ensemble. `--help` lists the legacy `--water-only`, `--full-ddao`, G0 and benchmark options.
- When an MDP selects `V-rescale`, specify `tc-grps = System`, `tau-t` and `ref-t`. For isotropic `C-rescale`, also specify `ref-p` and `compressibility`. The default `tau-p` is 5 ps.
- MDP defaults use `nstlist = 10` and `nstcalcenergy = 100`, capped at a smaller positive `nstenergy`. Automatic coupling uses the effective timestep, temperature and pressure time constants, and the MDP slow-force stride. For `tau-t = 1` ps and `tau-p = 5` ps, the temperature and pressure intervals are both 100 steps at 2 fs and 50 at 4 fs. Set explicit intervals for exact reproducibility. Legacy presets without an MDP still use 100.
- Explicit `mts = yes` requires even `nstcalcenergy`, `nstenergy`, `nstlog`, `nstfout` and, with pressure coupling active, `nstpcouple`. Automatic intervals are resolved before validation. Reciprocal-only MTS permits odd `nstlist` and `nsttcouple`. Choosing `--npme 2` alone keeps the preset scheduling rules.
- `--npme 1|2` is the reciprocal-force stride. The MDP setting `mts = yes` with `mts-level2-forces = longrange-nonbonded` and `mts-level2-factor = 2` selects stride 2 unless overridden. The impulse phase uses the absolute step. Requested force outputs retain the full unscaled forces. `--pme-grid` accepts `stock`, `smooth` or three comma-separated dimensions.

## Matching a stochastic reference

For a paired NVT or NPT run, read the resolved `ld-seed` from `gmx dump -s reference.tpr` and pass the signed integer with `--ld-seed`. Keep it unchanged on resume. Stock `grompp` resolves `-1` to a new seed. AA-V2 uses 12345 when the field is absent and takes a supplied value, including `-1`, literally. An identical MDP alone therefore does not guarantee matched noise. The input matrix checks the schedule and topology fields listed by the tool. It does not compare seeds.

## Masses and timestep

`--dt` accepts 0.002 or 0.004 ps and the shorthands 2 or 4 fs. On original inputs `--hmr` or `mass-repartition-factor = 3` uses three times the lightest mass, transferring mass from the bonded parent. This includes SETTLE water. In the paired fixtures the resulting water H and O masses are 3.02400017 and 11.9679985 u. For pre-repartitioned topologies use the supplied masses and omit the MDP factor. Avoid double repartitioning.

If supplied, the numeric argument to `--hmr` adds a mass check. Both `--hmr 3` and `--hmr 3.0` assert factor three. For raw inputs the target follows the lightest original atom. For pre-repartitioned inputs without the original masses this check uses the fixture reference of 1.008 u, giving 3.024 u. A number above 3 and at most 4 checks the final mass in u on every solute and water H, with an absolute tolerance below 0.0001 u. For example, `--hmr 4` requires 4 u H atoms in the resolved topology. Bare `--hmr` preserves pre-repartitioned masses.

The 4 fs mode requires HMR on water as well as solute, one constraint per solute H and at least LINCS order 6 with two iterations for constrained solutes. With a repartitioned solute and original 1.008 u water, use 2 fs or supply a fully repartitioned topology and matching velocities. The no-MDP 4 fs preset selects 6/2. With an MDP use those settings in the file or pass `--lincs-order 6 --lincs-iter 2`. Weaker settings fail preflight.

## Preemption and continuation

1. Use a distinct output directory per simulation. The wrapper uses `--auto-resume` for dynamics. G0 and bench skip checkpointing. `--checkpoint` (`--cpo`) defaults to `OUT/state.cpt`. `--resume` (`--cpi`) requires the named checkpoint to exist. `--checkpoint-every N` controls periodic checkpoints in steps, default 50,000. Zero disables periodic saves.
2. TERM, INT or USR1 during dynamics requests a safe boundary. Provide sufficient grace time to flush output and sync the checkpoint. Exit 99 indicates a saved interruption. The wrapper executes the engine in place and leaves resubmission to the scheduler.
3. Repeat the invocation with the same engine, inputs, output directory and GPU SM. `--nsteps` is an absolute target and may increase. The checkpoint is AA-V2 binary state, incompatible with GROMACS XDR checkpoints. It saves coordinates, half-step velocities, coupling state and output prefix hashes. A new list is built on restart. Floating-point trajectories can diverge.
4. Before appending, the engine verifies committed prefixes for energies and enabled TRR and XTC files. It trims uncommitted tails only after validation. When the checkpoint is complete and the requested target is unchanged, the engine verifies exact output lengths and checks the completed run summary, then exits without integrating. Keep every file in the run directory together.

For an in-place resume, use `--resume FILE` on its own or repeat the same output path. To preserve the input checkpoint, use `--resume A --checkpoint B` with a new destination B. The writer checks the destination under its lock before trimming any outputs. It refuses an existing distinct B, including another hard link to A or a dangling symlink. Resuming a completed target at the same step only verifies the existing outputs. It does not make a second checkpoint.

### Checkpoint compatibility

- Periodic and interrupted checkpoints use AA-V2 format version 1. Each file ends with the SHA-256 digest of all preceding bytes.
- Newly completed checkpoints use format version 2. Their common 336-byte header and output records retain their original layout. A 32-byte SHA-256 digest of the exact `run_summary.json` contents follows the velocities, immediately before the final checkpoint digest. Same-target verification rejects missing, empty, replaced or edited summaries. Use a version-2-capable engine when resuming these files.
- The reader also accepts completed version-1 files. For these it checks the original writer’s success status, mode, step, SM, checkpoint flag and zero overflow and constraint warning counts. The legacy file cannot prove exact summary contents.
- A longer continuation verifies the checkpoint and committed output prefixes independently of the old summary. This permits recovery if an interrupted extension already replaced the summary but stopped before publishing its new checkpoint.

A readable checkpoint still requires the same resolved settings. Use the original executable and arguments for a continuation. In the early pre-SHD restart tests both 4 fs runs used 100-step coupling defaults. The current reader resolves the same MDPs at 4 fs to 50 steps and correctly refuses the mismatch. In an offline check, `--nsttcouple 100 --nstpcouple 100` reconstructed both original signatures. The 2 fs test matched without overrides. Use these overrides only if the previous run actually used those intervals.

## Writer locks

Every run that writes output holds `OUT/.aa.lock`. Checkpoint runs also hold `FILE.lock` for the requested checkpoint. The engine takes a nonblocking exclusive `flock`. Contention stops the second job before it writes output. Interrupted lock calls retry. Permission, I/O and lock resource errors fail with a diagnostic.

When the filesystem returns `ENOSYS` or `EOPNOTSUPP` for `flock`, the engine reports the fallback and claims a regular `.exclusive` file using atomic exclusive creation. A native writer reserves the same name as a directory. A file and directory cannot coexist at that path, so the two methods exclude each other. The filesystem must provide coherent atomic namespace operations and locks shared across nodes whenever it reports success. A mount with only node-local advisory locks is unsuitable for cross-node writers. Use a separate run directory for every independent job.

Normal completion and a handled interruption with exit 99 retire the markers. The underlying `.lock` files can remain. After SIGKILL, node failure or abrupt termination, a native writer can reuse a remaining marker directory under its acquired lock. A leftover fallback file blocks new jobs. Confirm that every writer on every node has stopped before removing **only** the reported stale marker, such as `OUT/.aa.lock.exclusive` or `OUT/state.cpt.lock.exclusive`. Leave the ordinary `.lock` files and checkpoint in place. Retry the same command to validate output prefixes and continue. Never automate stale marker removal based on age or a local process ID.

## Scheduling and bounds

The default is a single-stream graph. `--single-stream` forces that choice. `GMX5X_AA_OVERLAP=1` requests overlap subject to the driver guard. The graph key includes list phase, length, a forced first rebuild, plain-step bits, reciprocal impulse bits and virial bits. Capture stops at checkpoints, host output, list boundaries and the endpoint.

With general PME on a single stream the engine can gather mesh forces and update coordinates in one launch on eligible plain steps. Host output and energy evaluation retain the separate force path. Set `GMX5X_AA_FINISH=0` for a comparison using separate launches.

The cache retains the first 64 graph variants, each up to 64 steps. Once full, a known variant still replays. A new variant runs the same step sequence directly on the existing streams. The summary reports these steps in `graph_capacity_fallback_steps` when nonzero. The count excludes host output and `--no-graph` steps. Unusual coupling and output intervals can make direct dispatch frequent. Capture or launch errors still fail the run.

With `GMX5X_AA_WATER_MODE=shd_half`, each list epoch begins with a full rebuild. Immediately before each scheduled rebuild the engine checks the preceding interval against the old reference positions. The first step after startup or resume has no preceding interval and skips this check. The engine checks displacement and conditionally rebuilds and prunes every intermediate step unless the list implementation advertises tested look-ahead margins. With `GMX5X_AA_SHD_SKIN_CADENCE_5_10` enabled, probes and conditional prunes occur every five steps and conditional rebuilds every ten. Read `prune_stride` and `shd_conditional_rebuild_stride` from the run summary. The `--prune` interval controls legacy lists.

On fresh G1 and G2 runs up to 100,000 atoms without additional spots, `audit_passes` includes one final energy evaluation beyond the count from `aa_dyn_score.boundary_count`. At list intervals of 40, 60 or 100 and a prune stride of 5, a 50,000-step run records 10,001 audits. Above 100,000 atoms the exhaustive audit is limited to the endpoint. Audit counters describe the current process. A resumed segment alone cannot establish full-run audit coverage.

Atom and list identifiers are 32-bit. Byte offsets use `size_t`. Exclusion masks are dense through 8,192 solute atoms and CSR above that. Solute-pair computation remains quadratic. G0 and spot pair dumps are limited to 100,000 total and 8,192 solute atoms. The AA-V2 runtime validation scope covers DDAO and W7018 only.

## Reproduce checks

```sh
g++ -std=c++17 -O1 -Wall -Wextra -Werror -Isrc src/tests/test_aa_v2_frontend.cpp -o /tmp/test_aa_v2_frontend
/tmp/test_aa_v2_frontend
python3 -B src/tests/aa_v2_restart.py
python3 -B src/tests/aa_v2_input_matrix.py --gmx "$GMX" --engine "$GMX5X_AA_BIN" --out "$PWD/inputs.json"
```

The matrix needs the paired TPR fixtures and a compatible CPU `gmx dump`. For the extended NVE fixture set add `--extended-nve-s2`. This checks both original `nve.s2_100ps.tpr` inputs at 50,000 steps without overrides and both `nve.s2.tpr` inputs with explicit `--nsteps 250000`. Every other compared field must agree. The default comparison treats a mismatched step count as a failure. Use a new output filename. `src/tests/aa_v2_restart.py` accepts `--engine`, `--docker-bin` or `--sif` and a fresh `--out` directory. By default it performs CPU checks. With an authorized exclusive GPU slot `--live` tests signal handling, rollback, continuation and a repeated invocation. The contained WSL2 GPU command binds `/dev/dxg` and mounts `/usr/lib/wsl` read-only. Use `--verify-receipt DIR` for an offline recheck.

The restart test saves the checkpoint from the interrupted process as `interrupted.bin` before appending a test suffix to the outputs. Keep this file with the receipt. To verify the saved run without a GPU, use `python3 -B src/tests/aa_v2_restart.py --verify-receipt "$run_dir"`. The verifier checks that the resumed files preserve the committed bytes and that the checkpoint offsets land on the expected CSV, TRR and XTC record boundaries. This checks the fixed DDAO and W7018 output schedules. A legacy receipt without the interrupted checkpoint supports only the original final-state and log checks.

The early RTX 4080 restart runs used the pre-SHD build. They support the restart protocol. Qualification of a release image uses its own site receipts.
