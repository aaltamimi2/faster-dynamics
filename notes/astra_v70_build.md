# Reproducing the V70 GROMACS experiment

The [complete patch](../patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) applies to GROMACS main commit `05a553da8ab70cec2657bb669adbc3927ba42d64`. The patch SHA-256 is `5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7`. The measured A and B builds share one [executable and shared library](../results/public_v70/sha256). Most of the changes live in libgromacs. Comparing only the executable digest would miss them.

## Build

Use a clean checkout at that commit on a CUDA 12.8 machine. The tested environment used CUDA 12.8.1, an RTX 4070 Ti SUPER (Ada, SM 89), GCC 13, Ninja, CMake, ccache, FFTW3 and a shared-library, thread-MPI, mixed-precision GROMACS build. The custom CUDA translation units explicitly target SM 89. The patch has no runtime dependency on ACEMD or cuPotential.

Verify the reported timing ratios offline with `python3 -B -I -S src/astra_public_check.py`. See the [replay guide](astra_release_replay.md) for the underlying checks.

Run from the lab root with an empty destination. These commands show the fresh build on the assigned development host. For the experiment's exact paths and build options, see [configure.sh](../results/public_v70/configure.sh).

```bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
base=05a553da8ab70cec2657bb669adbc3927ba42d64
patch="$PWD/patches/gromacs-05a553da8a-gmx5x-v70-rf.patch"
echo "5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7  $patch" | sha256sum -c -
mkdir gmx5x-release
git -C gmx5x-release init
git -C gmx5x-release fetch --depth=1 https://github.com/gromacs/gromacs.git "$base"
git -C gmx5x-release checkout --detach "$base"
git -C gmx5x-release apply --check "$patch"
git -C gmx5x-release apply "$patch"
cmake -S gmx5x-release -B gmx5x-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DBUILD_SHARED_LIBS=ON -DGMX_FFT_LIBRARY=fftw3 -DGMX_GPU=CUDA \
    -DCMAKE_CUDA_ARCHITECTURES=89-real -DGMX_MPI=OFF -DGMX_THREAD_MPI=ON \
    -DGMX_SIMD=AVX2_256 -DGMX_USE_TNG=OFF -DGMX_HWLOC=OFF -DGMXAPI=OFF \
    -DBUILD_TESTING=OFF -DGMX_BUILD_UNITTESTS=OFF -DGMX_INSTALL_NBLIB_API=OFF \
    -DGMX_USE_PLUMED=OFF -DGMX_USE_COLVARS=NONE -DGMX_USE_RDTSCP=ON
cmake --build gmx5x-build --target gmx --parallel 16
gmx5x-build/bin/gmx --version
ldd gmx5x-build/bin/gmx | grep libgromacs
```

Use the frozen patch for RF reproduction. The development files in `src/` have since changed for System C. The original source-generating route was `src/astra_build.sh native 16` with the archived V70 sources. The source generator prepends a V70 definition to the shared row layout header in the fork, so all the host and CUDA translation units use the same layout. It preserves GROMACS source files in the stock worktrees.

## Run one simulation at a time

**Use a fresh, empty directory for each launch and never run `-cpi` against existing output files.** Frozen `V70` has no checkpoint restart support (rejected at the native guard inside `do_md`) and shares the post-`mdoutf_init` startup path where frozen `C03` truncated a scratch `md.edr` and modified `md.log` on a rejected default `-append` attempt ([`astra_sysC_energy_diagnostics.md`](astra_sysC_energy_diagnostics.md#operational-checks)). Frozen `V70` also shares the `Lamb-*` EDR reporting defect (stale cached thermostat multiplier written to output on non-coupling frames; check explicitly before production use).

First run the [portable RF smoke test](astra_rf_smoke.md). The commands below assume the original TPRs have been restored from the private input archive. A clean Git checkout omits them. Each command uses its own new working directory. Set `engine` to the absolute path of the new executable before changing directories. The script uses `-update cpu` to select the ordinary host initialization. The opt-in step loop runs on the GPU. The switch `-resetstep 5000` resets performance counters and does not restart state or omit scheduled output.

```bash
set -euo pipefail
engine="$PWD/gmx5x-build/bin/gmx"
tpr_a="$PWD/results/astra_gpu/v2026.4/A/input/prod.tpr"
tpr_b="$PWD/results/astra_gpu/main/B/input/prod.tpr"
echo "6b62795f4f4fcc5c989c2b717f80f056d8f3217a834199f5a55e8c87a4adc7ec  $tpr_a" | sha256sum -c -
echo "025a9ae7afe12c72318f524e1f68152f039250638cb9da25049ee66cb99580ba  $tpr_b" | sha256sum -c -
mkdir run-a run-b
(
    cd run-a
    GMX5X_NATIVE=graph GMX5X_FULL=1 GMX5X_CI=4 GMX5X_CELLS=1 GMX5X_PRUNE=8 \
        "$engine" mdrun -s "$tpr_a" -deffnm md -ntmpi 1 -ntomp 8 -pin on \
        -nb gpu -bonded gpu -update cpu -nsteps 2000000 -resetstep 5000
    grep GMX5X_NATIVE md.log
)
(
    cd run-b
    GMX5X_NATIVE=graph GMX5X_FULL=1 GMX5X_CI=4 GMX5X_CELLS=2 GMX5X_PRUNE=10 \
        "$engine" mdrun -s "$tpr_b" -deffnm md -ntmpi 1 -ntomp 8 -pin on \
        -nb gpu -bonded gpu -update cpu -nsteps 2000000 -resetstep 5000
    grep GMX5X_NATIVE md.log
)
```

The primary stock references are v2026.4 with six OpenMP threads and CPU update on A, and main with sixteen threads and GPU update on B. Both select GPU short-range and bonded work, one rank, the same TPR as the candidate, and the same length and reset. Unset every `GMX5X_*` variable for stock. On the measurement host all releases logged that the OS CPU quota disabled thread pinning despite `-pin on`.

Use the [harness](astra_harness.md) for claims. Its prepared-input manifest checks all 29 snapshot files. It verifies the expanded parameters, seed, TPR, exact force coverage, energy output, frame cadence, checkpoint and library identity. Do not regenerate a TPR between arms. A fresh preprocessing of A draws a new seed, while B supplies a fixed one. Profile, cycle-counter and contact-audit runs have separate paths and cannot enter the timing comparison.

## Tested scope

This is an experimental engine for the two audited input families. It requires single-rank new runs, an orthorhombic periodic box, neutral particles individually checked in both states, cutoff LJ with a potential shift, reaction field, 0.020 ps leapfrog, 1.1 nm matching cutoffs, V-rescale and C-rescale. It accepts only the two audited output and coupling schedules. The two-group semiisotropic path uses LINCS 8/2/90, the supported small constraint graphs and VSITE3OUT. The one-group isotropic path uses unconstrained particles. No general restart, domain decomposition, PME, nonzero-charge or arbitrary force-field support is claimed.

The code selects paths from coupling parameters, constraints, virtual sites, cell geometry and storage capacity. A four-thread row uses a large-system threshold of 32,768 particles. There are finite row capacities and 17-bit atom indices. List overflow, ghost-offset overflow, invalid geometry and reported constraint failures terminate the run. The measured short inner rows on B use signed offsets and wrapped 32-bit fractional coordinates. Conversion to Cartesian coordinates preserves continuous images within each search interval. The thermostat and barostat maintain full state, with a trace reduction only for isotropic non-output pressure samples. The native loop replays GROMACS energy accounting and writes scheduled output through the host.

The original TPR settings remain fixed. Each actual outer search still occurs every 25 steps on A and every 50 steps on B. Dynamic inner masks use GROMACS buffer estimates for atom-level tests. This changes the internal list radii relative to the stock cluster representation. The [independent buffer calculation](../results/neon_verlet_energy_audit_20261217.md) covers both levels. The measured A configuration uses the more conservative rolling lifetime bound and B uses the synchronous lifetime for a freshly pruned list. These choices are coupled to the internal pressure split in this snapshot. Re-evaluate list lifetime if extending the implementation to other configurations.

## Code map for review

| Part of the step | Entry points | Purpose |
|---|---|---|
| Dispatch and state | [astra_md_entry.inc](../src/astra_md_entry.inc), [astra_native.hpp](../src/astra_native.hpp), [astra_gmx_system.hpp](../src/astra_gmx_system.hpp) | Enter the new loop after stock initialization, validate the supported TPR and import interaction lists, exclusions and state. |
| Scheduling | [astra_md_gpu.cu](../src/astra_md_gpu.cu), [neon_epoch_scheduler.hpp](../src/neon_epoch_scheduler.hpp) | Capture CUDA graphs keyed by scheduled work. Verify every step mask before replay. Preserve the counter-reset boundary, checkpoints and final step. |
| Pair search | [astra_device_list.cu](../src/astra_device_list.cu), [astra_uniform.cuh](../src/astra_uniform.cuh), [opus_short_prune.cuh](../src/opus_short_prune.cuh) | Sort slots, scan periodic cells, test individual atom distances inside four-atom queries and compact directed rows. The inner rows require one central particle per query. |
| Nonbonded | [astra_compact_nb.cuh](../src/astra_compact_nb.cuh), [neon_i16_nb.cuh](../src/neon_i16_nb.cuh) | Use FP32 shifted LJ for neutral particles. On B signed 16-bit circular neighbor offsets address 32-bit wrapped coordinate components. Each central particle accumulates its own force. |
| Bonded and constraints | [opus_bonded.cuh](../src/opus_bonded.cuh) | Overlap bonded evaluation with nonbonded work on eligible steps. On A evaluate the isolated-triangle LINCS polynomial once for the initial solve and corrections, with the original order and iteration count. Construct virtual sites and spread forces, including the nonlinear virial correction. |
| Pressure and output | [neon_coupling_kernels.cuh](../src/neon_coupling_kernels.cuh), [neon_energy_replay.hpp](../src/neon_energy_replay.hpp) | Reproduce the thermostat and barostat random streams, collect the required kinetic tensors, apply COM removal and return energy records to GROMACS in step order. |

A timing reset at step 5,000 flushes pending device work before the host resets counters. This allows the same measured step interval on both programs. The complete process clock includes startup, that entire warmup and final writes. Neither measure includes preprocessing, profiler collection or the subsequent consistency checks.

The [version string](../results/public_v70/version) reports GROMACS's ordinary CUDA flags including `-use_fast_math`. The private Ninja command record (`results/astra_list/v70_cuda_commands.txt`) confirms this flag on stock NBNXM objects across all three releases. The two V70 CUDA files use separate NVCC commands without that flag. These target SM 89 directly, so changing only the global CMake architecture flag does not retarget those objects. The new pair kernels explicitly use the FP32 approximate reciprocal instruction. Fused operations, reductions, sorting and position representation also change arithmetic order. Force and energy checks quantify these differences. The implementation does not promise bitwise identity.

To extend V70, check both sides of each inner-row layout change. The current short-prune writer and i16 reader use the same four-lane, single-offset layout. Earlier experimental vector layouts were incompatible when only one side changed. Keep the row capacity, padding, distance limits, supported box geometry and list lifetime checks active. A change in numerical representation requires a new parity run and physics comparison.
