# Reproducing the System C sparse Ewald experiment

**Experimental.** This guide covers the frozen C03 engine on the 90,483-bead SP2_SURF762_v21 input. For the two neutral reaction-field systems, use the separate [V70 guide](../docs/RF_SPEEDUP.md). Each patch applies to a clean checkout of the same upstream commit. Applying one on top of the other is unsupported.

**Use a new, empty directory for each launch. Never run this build against previous output files.** In the [restart probe](astra_sysC_energy_diagnostics.md#operational-checks), default append truncated a disposable energy file and changed the log before C03 refused to continue. A checkpoint from a time-limited run can also fall outside the supported restart schedule. Preserve the original inputs, checkpoints and outputs separately. The frozen build also writes stale `Lamb-System` values.

The [C03 patch](../patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch) imports the original TPR, including the 192³ order-4 PME request. When explicitly enabled it replaces the mesh calculation with a sparse Ewald sum for the 1,156 charged beads. The MDP and TPR bytes stay unchanged. The underlying electrostatics algorithm and numerical errors change. This makes the experiment useful for evaluating an alternative solver. It does **not** demonstrate an acceleration of the same PME discretization or identical trajectories.

The numerical [protocol](neon_sysC_phase0_audit_and_roadmap.md) uses two references. It records differences from the stock mesh and tests charged forces against an independently converged FP64 Ewald sum. The [development report](astra_sysC_method.md) includes the failed comparisons. Check that report before interpreting a successful smoke test.

## 1. Build for the measured GPU architecture

Use a Linux x86-64 CUDA build host with a local copy of the upstream GROMACS Git repository. The experiment used an unshared RTX 4070 Ti SUPER, driver 595.112.07, NVCC 12.8.93, GCC 13.3.0, CMake, Ninja and FFTW 3.3.10. The new CUDA objects explicitly target SM 89. Other architectures need a separate build and validation. Use a fresh directory for each build and leave the independent stock build unchanged.

Run the following in the root of this repository, with `UPSTREAM` set to the absolute path of your local GROMACS repository.

```bash
set -euo pipefail
test -d "${UPSTREAM:?Set UPSTREAM to an existing local GROMACS repository}"
base=05a553da8ab70cec2657bb669adbc3927ba42d64
patch_file="$PWD/patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch"
echo "3010ae2f02ffeb8d776232279cb86fcfb1e588b1e2b6c68ab748ade84cdbb763  $patch_file" | sha256sum -c -
git -C "$UPSTREAM" cat-file -e "$base^{commit}"
test ! -e gmx5x-c03-src
test ! -e gmx5x-c03-build
git clone --local --no-hardlinks --no-checkout "$UPSTREAM" gmx5x-c03-src
git -C gmx5x-c03-src checkout --detach "$base"
git -C gmx5x-c03-src apply --check "$patch_file"
git -C gmx5x-c03-src apply "$patch_file"
cmake -S gmx5x-c03-src -B gmx5x-c03-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DBUILD_SHARED_LIBS=ON -DGMX_FFT_LIBRARY=fftw3 -DGMX_GPU=CUDA \
  -DCMAKE_CUDA_ARCHITECTURES=89-real -DGMX_MPI=OFF -DGMX_THREAD_MPI=ON \
  -DGMX_SIMD=AVX2_256 -DGMX_USE_TNG=OFF -DGMX_HWLOC=OFF -DGMXAPI=OFF \
  -DBUILD_TESTING=OFF -DGMX_BUILD_UNITTESTS=OFF -DGMX_INSTALL_NBLIB_API=OFF \
  -DGMX_USE_PLUMED=OFF -DGMX_USE_COLVARS=NONE -DGMX_USE_RDTSCP=ON
cmake --build gmx5x-c03-build --target gmx --parallel 16
gmx5x-c03-build/bin/gmx --version
ldd gmx5x-c03-build/bin/gmx | grep libgromacs
sha256sum gmx5x-c03-build/bin/gmx gmx5x-c03-build/lib/libgromacs.so
```

The experiment used ccache and a custom installation prefix. Both are omitted above. Local rebuild hashes can depend on paths, compilers and linker metadata. Check the source hash, loaded library and runtime behavior. The benchmarked executable hash alone cannot identify the numerical engine. The V70 and C03 dispatchers had the same executable digest and loaded different shared libraries.

| Measured artifact | SHA-256 |
|---|---|
| C03 `libgromacs.so` | `5262dc2ed126f1868370ecbfc9c7c6168055e9d79fce674c47b6548d9b660a14` |
| C03 `gmx` | `26f313b66c277d3a55c720ee07b2744dbeaab4be1178e4a5db175c30af25bcc5` |
| [Production MDP](../benchmarks/sp2_surf762_pme/prod.mdp) | `8f6bc5ac68f90911ac55089fe51c11ae67228e8b89e83ab65e2b745862fce1eb` |
| Main TPR | `be7cff486d915a9bab5b3d3ca8605f1c6257900d7665b8f03616d7f2afe6f435` |
| v2026.4 TPR | `d8fce6914c892cbd639163c6a176e93eb5575d557ee0e2c6d6f661b90ac72a5d` |
| v2025.6 TPR | `5534ad2ac499e04203d58b7cfbff12d60eee245932b6612f34b7830a1591ac11` |

## 2. Check the reference and run the diagnostic

A clean checkout includes the MDP, selected [LJ and bonded force rows](../results/astra_sysC/public/c03-lj-reference.json) and [FP64 electrostatic forces](../results/opus_sysC/coul_forces_exact.tsv). It excludes TPRs, trajectories and executable binaries. The force files are verifier inputs only. The simulation never loads them.

Use Python 3.10 or newer, NumPy, SciPy and a C compiler. The first two commands below can run on a CPU host. The complete private-reference comparison in the tests is skipped when those files are unavailable.

```bash
python3 -B src/astra_c_compact_ref.py
python3 -B -m unittest discover -s src/tests -p test_astra_c_smoke.py
```

Supply one of the three original stock-built TPRs and its matching stock executable. Set `TPR` and `STOCK` to absolute paths. Run on a single assigned GPU. The output directory must be new.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python3 -B src/astra_c_smoke.py \
  --stock "${STOCK:?Set STOCK to the unmodified gmx}" \
  --native "$PWD/gmx5x-c03-build/bin/gmx" \
  --tpr "${TPR:?Set TPR to the verified System C TPR}" \
  --mdp benchmarks/sp2_surf762_pme/prod.mdp --out c03-check
```

The wrapper checks the two different shared libraries, TPR, MDP, resolved inputs and launch settings, then runs stock and C03 at step zero and at 25,000 steps. It pins the stock mesh for this diagnostic. The force observer covers all 90,483 beads, cross-checked with `-pforce 0`. Stock and C03 neutral forces are compared directly. The charged comparison subtracts independent LJ and listed forces on the same atoms and checks the remainder against FP64 electrostatics. The separate all-atom comparison to stock mesh forces remains visible even if it fails. The compact table has one row per ion plus six neutral atoms from three pre-identified cutoff pairs. No neutral-particle errors are masked.

A successful diagnostic records the start checks, 3 trajectory frames, 2 energy frames, final checkpoint and CUDA graph counters in `c03-check/summary.json`. It issues no throughput or long-run ensemble verdict. Keep full run directories private because they include local machine identifiers.

## 3. Reproduce the primary timing commands

The timed comparison uses stock's fastest confirmed defaults, including its automatic PME load balancing. Both arms use the same main TPR, 20 fs step, one rank, all scheduled output and identical timing reset. The native flags `-update cpu -pme cpu` select the host initialization path. The opt-in GPU loop takes over inside `mdrun`.

Use fresh directories, a clean environment and an isolated GPU. The example gives one complete main pair. Repeat in strictly alternating order three times using new directories. The two cross-release suites use their own TPRs and 600,000 steps each. For formal reproduction, collect clocks and wall times for every trial as in [the paired harness](../src/astra_c_timing.py).

```bash
set -euo pipefail
test -x "$STOCK"
test -r "$TPR"
echo "be7cff486d915a9bab5b3d3ca8605f1c6257900d7665b8f03616d7f2afe6f435  $TPR" | sha256sum -c -
engine="$PWD/gmx5x-c03-build/bin/gmx"
mkdir c03-stock-1 c03-candidate-1
(
  cd c03-stock-1
  "$STOCK" mdrun -s "$TPR" -deffnm md -nsteps 1000000 \
    -ntmpi 1 -pin auto -resetstep 20000
)
(
  cd c03-candidate-1
  OMP_NUM_THREADS=8 GMX5X_NATIVE=graph GMX5X_CI=4 GMX5X_FULL=1 \
  GMX5X_CELLS=2 GMX5X_PRUNE=10 GMX5X_EWALD_SPLITJ=16 \
    "$engine" mdrun -s "$TPR" -deffnm md -nsteps 1000000 \
      -ntmpi 1 -ntomp 8 -pin on -nb gpu -bonded gpu -update cpu \
      -pme cpu -notunepme -resetstep 20000 2>&1 | tee console.txt
  grep 'GMX5X_PLAN ' console.txt
  grep -E 'GMX5X_EWALD active|GMX5X_NATIVE complete' md.log
)
```

For the measured main run, the plan reports `m=1156`, `nexcl=0`, `kvalid=1300`, `splitj=16`, `rsplit=4`. The log must show graph replay and the original `nstlist=50`. The 1M-step run includes the initial evaluation, 41 EDR and 101 XTC frames. Use the [method and caveats](astra_sysC_method.md) when interpreting results.
