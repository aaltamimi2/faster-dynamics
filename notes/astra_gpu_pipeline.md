# Where a 5× single-simulation gain would have to come from

This design review predates the implementation. See the [measured V70 results](astra_phase4_results.md) for matched timings, kernel profiles and physical comparisons.

This is the implementation-side companion to [Opus's timing breakdown](opus_prior_art_and_bottleneck_hypotheses.md) and [Neon's acceptance specification](neon_thermo_acceptance_spec.md). The two timing denominators must come from clean repeats on the same GPU as the candidate. A trace is for attribution only.

## Pinned sources and workloads

The three read-only stock trees are [v2025.6](https://github.com/gromacs/gromacs/tree/d8cca27fcb47c0932bcada3e3df9a25fda22654d), [v2026.4](https://github.com/gromacs/gromacs/tree/6c69f720aa7378fddfee67f99d51aff21ccfb0a2) and [main at 05a553d](https://github.com/gromacs/gromacs/tree/05a553da8ab70cec2657bb669adbc3927ba42d64). The 2026 release is the primary stock comparison. Main supplies the initial experimental GPU vsite and triangle support for extension. The source pins are verified by `src/astra_build.sh`.

The inputs have no charge on any individual bead. Conducting reaction-field electrostatics still have nonzero constants, with k_rf = 1/(2 r_c³) and c_rf = 3/(2 r_c) at ε_rf = ∞. It is the individual zero charges that cancel the pair, self and exclusion terms. The LJ coefficient table has 13 types on A and 5 on B. Both use a potential shift at 1.1 nm and an explicit cross-type matrix. A has 288 CHOL constraints and 480 nonlinear VS3OUT sites. B has neither. Both use leapfrog, V-rescale and C-rescale with a 20 fs step.

## The stock force path

1. [CUDA dispatch and force kernels](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/nbnxm/cuda/nbnxm_cuda.cu) select force-only or force-and-energy entry points and a pruning or nonpruning variant. In [the stock dispatcher](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/nbnxm/nbnxm_gpu_data_mgmt.cpp), reaction field selects the RF kernel even with every charge zero. The `ElecNone` specializations are normally gated by the FMM build option.
2. The stock CUDA pair list has eight i clusters in each 2×2×2 supercluster, eight beads per cluster, packed groups of j clusters and split 8×4 cluster-pair work. [The inner kernel](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/nbnxm/cuda/nbnxm_cuda_kernel.cuh) uses interaction and exclusion masks, tests distances, retrieves scaled 6 C6 and 12 C12 values, computes shifted LJ energies on energy steps and reduces forces with warp shuffles and atomics. A large fraction of lanes never contribute a force on the dilute CG systems. The device still converts positions to NBNXM layout, prunes, and returns forces to update order.
3. `src/astra_neutral_rf.patch` is the first independent ablation. It uses an opt-in runtime guard. Both charge-square sums must be zero, free energy off, direct RF active, cutoffs equal, LJ cut with potential shift selected and no lambda state. The unmodified RF TPR and all nonbonded settings stay fixed. This is also an inexpensive check of how much time a more elaborate neutral-bead specialization might recover.
4. **Measured on RTX 4070 Ti SUPER.** A stock[^raw1] and A ElecNone[^raw2] show median force-only NB kernel durations of 11.520 and 12.096 µs. B stock[^raw3] and B ElecNone[^raw4] show 36.6725 and 41.0725 µs. These are node-level Nsight Systems diagnostics over 2,000 steps with GPU bonded offload, six threads A and sixteen B. Removing the electrostatic terms this way made this kernel slower on both. There is no evidence to enable this patch by default. The B force-only stock kernel by itself already exceeds the approximate total per-step budget for 5×.

## Update, coupling and CUDA graph limits

The [2025.6 GPU selection code](https://github.com/gromacs/gromacs/blob/d8cca27fcb47c0932bcada3e3df9a25fda22654d/src/gromacs/taskassignment/decidegpuusage.cpp#L722) and [2026.4 selection code](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/taskassignment/decidegpuusage.cpp#L826) reject virtual sites and triangular constraints. On A, mdrun explicitly reported both blockers. Semi-isotropic C-rescale is supported for this run. [Main](https://github.com/gromacs/gromacs/blob/05a553da8ab70cec2657bb669adbc3927ba42d64/src/gromacs/taskassignment/decidegpuusage.cpp#L855) has experimental GPU vsite and triangle switches. The supported linear types do not cover VS3OUT. Its cross product needs position-dependent force spreading, correct nonlinear virial and reconstruction after anisotropic coordinate scaling. Opus owns that patch.

On B, GPU update is active. [The 2026.4 MD loop](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/mdrun/md.cpp#L1092) computes global communication, pressure and half-step kinetic-energy flags. With nstpcouple = 5 and nsttcouple = 10, the step before a pressure step and the pressure step itself require velocities at the host. The pressure step also needs the virial. Host-side coupling and scaling break long uninterrupted GPU sequences. Graph eligibility additionally excludes neighbor searches, off-cadence output and checkpoints. [Graph state management](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/mdlib/mdgraph_gpu_impl.cu) keeps even/odd state and the MD loop resets captures on search and virial events. A ten-step ordinary window leaves at most a handful of replay opportunities. Setting GMX_CUDA_GRAPH alone cannot move these global operations onto the device.

The [main MD loop](https://github.com/gromacs/gromacs/blob/05a553da8ab70cec2657bb669adbc3927ba42d64/src/gromacs/mdrun/md.cpp#L1368) writes the current coordinates before leapfrog. The final iteration also evaluates forces and energies. This distinction matters for native checkpoint/trajectory output, the step-0 observer, and performance accounting. A fast path needs the same output and restart state, the same current-step box and the same kinetic-energy half steps. The worker's integration target is an in-process specialization inside mdrun, with no replacement input parser.

## Pair lists and drift

The relevant [buffer calculation](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/mdlib/calc_verletbuf.cpp#L1340) depends on how many i and j beads are retained together. A mask that removes every out-of-range lane is an atom list for drift estimation even if its force kernel works on eight i atoms at once. The stock [pruning code](https://github.com/gromacs/gromacs/blob/6c69f720aa7378fddfee67f99d51aff21ccfb0a2/src/gromacs/nbnxm/pairlist_tuning.cpp#L435) distinguishes rolling lifetime from synchronous lifetime. It subtracts the outer pressure contribution from the available budget. Stock A 8×8 gives 0.50095 bar on this calculation, slightly above the 0.5 bar input tolerance. A negative residual disables the pressure test for the inner solve. The lab should continue measuring the resulting thermodynamics.

| Geometry | A outer / rolling inner, nm | B outer / rolling inner, nm |
|---|---:|---:|
| Stock 8×8 or 4×4 | 1.317 / 1.101 | 1.669 / 1.150 |
| 8×1 or 4×1, whole i group retained | 1.366 / 1.145 | 1.758 / 1.148 |
| 1×1, individual distance masks | 1.411 / 1.153 | 1.841 / 1.170 |

The [A probe](../results/astra_verlet_A.tsv) and [B probe](../results/astra_verlet_B.tsv) call the unmodified library on the prepared TPRs and include more prune intervals. The table uses four steps. Frequencies 25 and 50 and tolerance 0.005 are unchanged. A geometry-dependent radius must come from the same stock solver. No CLI or MDP radius change is used.

## What to use from the other engines

[ACEMD's engine notes](https://github.com/Acellera/acemd-engine/blob/1cafc640151bc7c39c6eb3926129d659abad3c7f/docs/ENGINE.md) describe graphs spanning multiple whole steps, multiple streams, bonded work assigned to small contiguous topology tiles, and practical limits on graph queue depth. Its negative results for simple water grouping and skin tuning are useful warnings. The transferable design is to own output forces locally, cache a few graph variants, and bound the number of submitted epochs. Their mesh, integration and force choices cannot be carried into the locked benchmarks.

[The cuPotential C API](https://docs.nvidia.com/cuda/cupotential/c-api/getting-started) accepts device arrays and caller-managed streams. Its [nonbonded evaluator](https://docs.nvidia.com/cuda/cupotential/nonbonded-force) supports custom radial expressions. A valid experiment must preserve the exact Martini cross coefficients, potential shift, exclusion graph and virial, and leave off unrequested switching or tail corrections. It still requires the full update, pressure, constraints, energy and I/O path. [NVIDIA's application examples](https://developer.nvidia.com/blog/accelerate-molecular-dynamics-simulations-with-accurate-flexible-primitives-using-nvidia-cupotential/) give no direct throughput prediction for these two systems.

## Next integrated test

The shared [pair-list ABI](../src/astra_pairlist.cuh) keeps positions, velocities and forces in sorted slots, while exclusions and bonded indices stay in original order. A neighbor-search epoch can sort and refresh both index maps, build outer lists, prune to the correct inner radius and replay device-resident coupling flags. [Neon's proposed schedule and output contract](neon_l2_l8_integration_contract.md) supply the coupling primitives and native energy replay. The engine needs a final-step override for output, explicit half-step kinetic energies, overflow handling, and checks of the initial forces, checkpoint state, thermodynamics and structures before any performance result is accepted.

## Private records

These paths refer to the original lab workspace. The [RF replay guide](astra_release_replay.md) describes the retained data and public checks.

[^raw1]: `results/astra_gpu/v2026.4/A/stock-quiet/nsys/nsys-stats.csv`
[^raw2]: `results/astra_gpu/v2026.4/A/neutral-quiet/nsys/nsys-stats.csv`
[^raw3]: `results/astra_gpu/v2026.4/B/stock-quiet/nsys/nsys-stats.csv`
[^raw4]: `results/astra_gpu/v2026.4/B/neutral-quiet/nsys/nsys-stats.csv`
