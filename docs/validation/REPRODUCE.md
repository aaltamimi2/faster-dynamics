# Build it, run it, repeat the checks

For CG-V79.2, the current release: image `gmx5x_v79_2_rc2_558c1a3_sm70-90.sif`, patch `gromacs-05a553da8a-gmx5x-v79_2_rc2_558c1a3.patch`. [Checksums](../../release/README.md) · [User guide](../CG_V79_USER_GUIDE.md)

**On this page:** [Check a copy](#check-a-copy) · [Run with the image](#run-with-the-image) · [Clusters](#clusters) · [Build from source](#build-from-source) · [Test your build or card](#test-your-build-or-card) · [What can't be repeated from here](#what-cant-be-repeated-from-here)

## Check a copy

```bash
git clone https://github.com/aaltamimi2/faster-dynamics.git
cd faster-dynamics
(cd patches && sha256sum -c SHA256SUMS.txt)
(cd results/v79_2_rc2_558c1a3 && sha256sum -c SHA256SUMS.txt)
```

The image isn't in this repository. If you have a copy, its checksum has to be `4bc7d9beea5c5c1dd0367db9c584135d938e6bf50d9b38d8d8a4ebd07dd60586`:

```bash
sha256sum gmx5x_v79_2_rc2_558c1a3_sm70-90.sif
```

## Run with the image

You need an NVIDIA card from Volta to Hopper, driver 535.104.05 or newer, and Singularity or Apptainer.

```bash
singularity run --nv --cleanenv \
    --env CUDA_DISABLE_PTX_JIT=1,GMX5X_REQUIRE_NATIVE=1 \
    gmx5x_v79_2_rc2_558c1a3_sm70-90.sif \
    mdrun -s run.tpr -deffnm md                 # with PLUMED: add -plumed plumed.dat
```

- **`GMX5X_REQUIRE_NATIVE=1`** ends the run if neither V79 nor the all-atom engine takes the input. Without it, GROMACS's own code runs it, which is much slower.
- **`CUDA_DISABLE_PTX_JIT=1`** makes sure that only the tested machine code runs.
- **`--cleanenv`** keeps variables of your shell out, so each switch has to be in `--env`.
- **The launcher sets the rest:** `-ntmpi 1`, `-ntomp`, `-nb gpu`, `-bonded cpu`, `-update cpu`, `-pme cpu`, `-notunepme`, a checkpoint interval, and the switches of the engine. The words `cpu` only tell GROMACS to keep its own GPU code off. The engine does this work on the card.
- **Number of steps:** set it in the run input (`gmx convert-tpr -nsteps`). The launcher refuses `-nsteps` when a run goes on from a checkpoint.

**Did it work?** The log has a line `GMX5X_ROUTE` with the loop and the reason, and a good run ends with `failure_flags=0x0` or `flags=0x0`.

### Exit codes of the launcher

| Code | Meaning |
|---|---|
| 0 | finished |
| 78 | no accessible NVIDIA GPU |
| 79 | a GPU older than Volta (`sm_70`) |
| 80 | an option that would break the restart (`-cpt` that isn't positive, `-cpo`) |
| 81 | the checkpoint comes from another kind of card or another build of the library |
| 82 | `--no-resume`, but there is a checkpoint |
| 83 | `-nsteps` for a run that goes on |
| 84 | the checkpoint comes from an engine of another series |
| 85 | GROMACS's own code would have to run it, but `GMX5X_REQUIRE_NATIVE=1` forbids that. At a first start this case ends with 1 |
| 98 | stopped by a signal, but the checkpoint is missing or empty |
| 99 | stopped by a signal, checkpoint written: start the same command again |

## Clusters

**The job templates still start V76.1b unless you say otherwise.** Set `GMX5X_SIF` to the image of V79.2:

```bash
GMX5X_SIF=$HOME/gmx5x_v79_2_rc2_558c1a3_sm70-90.sif sbatch container/templates/euler_prod.sbatch run.tpr workdir
```

| Template | For | Image of V79.2 |
|---|---|---|
| [`euler_prod.sbatch`](../../container/templates/euler_prod.sbatch) | Slurm, jobs that can be interrupted and queued again | `GMX5X_SIF` |
| [`expanse_prod.sbatch`](../../container/templates/expanse_prod.sbatch) | Slurm, V100 and A100 | `GMX5X_SIF` |
| [`delta_prod.sbatch`](../../container/templates/delta_prod.sbatch) | Slurm, A40 and A100 | `GMX5X_SIF` |
| [`chtc_ospool_prod.sub`](../../container/templates/chtc_ospool_prod.sub) | HTCondor | edit the line `container_image` |
| [`colab_portable_run.sh`](../../container/templates/colab_portable_run.sh) | no container program, for example Google Colab | first argument |

Look at account, partition and paths in a template before the first job. They are those of our clusters.

`colab_portable_run.sh` unpacks only the engines from the image, **not PLUMED**. The launcher also looks for PLUMED in the folders `plumed` and `libtorch` beside the engines, so copy `/opt/plumed` and `/opt/libtorch` of the image there if you need it.

**First job on a new cluster:** [`run_site_smokes.sh`](../../container/run_site_smokes.sh) runs a folder of run inputs and tests a stop with restart. Its check for the engine's lines only knows the classic loop, so use inputs that V78 took, too:

```bash
./container/run_site_smokes.sh mycluster "singularity run --nv" gmx5x_v79_2_rc2_558c1a3_sm70-90.sif smoke_tprs smoke_out
```

## Build from source

The release was built with CUDA 12.2.2, CMake 3.30.9, GCC 11.4 and Ninja in the container `nvidia/cuda:12.2.2-devel-ubuntu22.04`. It also needs FFTW in single precision (`libfftw3-dev`), Python 3 and `patch`.

**There is no container recipe for V79 in this repository.** `build_and_publish_sif.sh` and the two Dockerfiles in `container` build V76 and V77. The image of V79.2 was built on that of its first candidate. The steps below give the same programs, but not a file with the same checksum.

### GROMACS with the engine

```bash
git clone https://gitlab.com/gromacs/gromacs.git
cd gromacs
git checkout 05a553da8ab70cec2657bb669adbc3927ba42d64
rm -f cmake/CheckCompilerFlag.cmake             # clashes with CMake 3.30.9 and CUDA 12.2.2
patch --batch --forward --fuzz=0 -p1 < ../faster-dynamics/patches/gromacs-05a553da8a-gmx5x-v79_2_rc2_558c1a3.patch

cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/opt/gmx5x/v79 \
    -DGMX_GPU=CUDA \
    -DCMAKE_CUDA_ARCHITECTURES="70-real;75-real;80-real;86-real;89-real;90-real;90-virtual" \
    -DGMX_SIMD=AVX2_256 -DGMX_FFT_LIBRARY=fftw3 -DGMX_BUILD_OWN_FFTW=OFF \
    -DGMX_MPI=OFF -DGMX_THREAD_MPI=ON -DGMX_OPENMP=ON -DGMX_DOUBLE=OFF \
    -DGMX_USE_PLUMED=ON \
    -DGMX_BUILD_UNITTESTS=OFF -DREGRESSIONTEST_DOWNLOAD=OFF -DGMX_INSTALL_LEGACY_API=OFF
ninja -C build -j2 gmx
ninja -C build install
```

- **For one kind of card** give only its architecture, for example `-DCMAKE_CUDA_ARCHITECTURES="89-real"`. That saves most of the time.
- **Don't add fast math.** The engine relies on exact rounding.
- **Memory:** the engine's CUDA files need several GB each, so keep `-j` small.

Then put the launcher beside it:

```bash
mkdir -p /opt/gmx5x/bin
cp ../faster-dynamics/container/gmx5x_hpc_run.sh /opt/gmx5x/bin/
CUDA_DISABLE_PTX_JIT=1 GMX5X_REQUIRE_NATIVE=1 /opt/gmx5x/bin/gmx5x_hpc_run.sh mdrun -s run.tpr -deffnm md
```

### PLUMED

Only needed for `-plumed`. The image has PLUMED 2.9.0 with [three patches](../../patches/README.md#plumed-290) and the CPU version of LibTorch 1.13.1, unpacked in `/opt/libtorch`.

```bash
curl -fLO https://github.com/plumed/plumed2/releases/download/v2.9.0/plumed-2.9.0.tgz
tar -xzf plumed-2.9.0.tgz
cd plumed-2.9.0
for p in ../faster-dynamics/patches/plumed/0*.patch; do patch --batch --forward --fuzz=0 -p1 < "$p"; done

./configure --prefix=/opt/plumed --enable-modules=all --enable-asmjit --enable-libtorch --disable-mpi \
    CXXFLAGS=-O3 \
    CPPFLAGS="-I/opt/libtorch/include/torch/csrc/api/include -I/opt/libtorch/include -I/opt/libtorch/include/torch" \
    LDFLAGS="-L/opt/libtorch/lib -Wl,-rpath,/opt/libtorch/lib"
make -j4
make install
```

The launcher finds PLUMED in `/opt/plumed`. Anywhere else, set `PLUMED_KERNEL` to the file `libplumedKernel.so`.

### The all-atom engine

AA-v3 is optional. Its source and build instructions are on the branch [`aa-v3`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v3). The launcher looks for it at `/opt/gmx5x/aa_v3/bin/aa_v3_md`.

## Test your build or card

**PLUMED's patches, on the processor.** Each takes seconds to half a minute after `make install`:

```bash
bash patches/plumed/lists/run.sh /opt/plumed
bash patches/plumed/card/run.sh /opt/plumed
bash patches/plumed/models/run.sh /opt/plumed
```

**The engine against double precision.** The judge and its test systems are at the tag, not on `main`:

```bash
git checkout v79.2-sealed
cd validation/cg_v79_oracles                    # only at the tag; start with README.md there
```

The [README of the judge](https://github.com/aaltamimi2/faster-dynamics/blob/v79.2-sealed/validation/cg_v79_oracles/README.md) has the commands. It makes its own small systems of synthetic beads, runs them on your card and compares every step. You need NumPy, SciPy, g++ and a normal GROMACS that writes the run inputs.

**Energy drift of your own system.** Run it at constant volume and choose `Conserved-En.` in `gmx energy`. Divide the last column, `Tot-Drift`, by the length of the run in ns and by the number of beads in thousands. The release's limit is 15 kJ/mol per ns and 1,000 beads. Models with proper dihedrals can drift more in GROMACS, too: compare them with GROMACS itself. At constant pressure the barostat adds a part of its own, so this limit doesn't fit there.

**Is the card itself all right?** `GMX5X_TWICE=1` does steps twice and compares the bits. It only works with the universal loop and an equilibrated system. The [user guide](../CG_V79_USER_GUIDE.md#is-this-card-all-right) explains it.

**The patch from its parts.** At the tag, `src/v79/make_patch.sh STOCK WORK OUT.patch` makes V79.2's patch from the separate source files. `STOCK` is GROMACS's unmodified source.

**Before long runs of a new model:** `python3 src/screen_dihedrals.py molecule.itp` looks for proper dihedrals whose angles can become straight, which kicks the beads.

## What can't be repeated from here

- **The energy drift, speed and workflow tests of the release.** Their run inputs aren't in this repository, and neither are the scripts of the drift test. The [results](V79_2-UNIFIED.md), the [four drift receipts](../../results/v79_2_rc2_558c1a3/qual_receipts/drift/) and the [checksums of all receipts](../../results/v79_2_rc2_558c1a3/qual_receipts/) are.
- **The gate itself** needs all receipts. Its rules and limits can be read in [`cg_v79_release_qual_gate.py`](https://github.com/aaltamimi2/faster-dynamics/blob/v79.2-sealed/validation/cg_v79_qual/cg_v79_release_qual_gate.py) at the tag.
- **The same bits as ours** can only be expected on the same kind of card with the same build. Another card may choose other methods and round differently.

Older releases: [V78](V78-UNIFIED.md), [V77](V77-UNIFIED.md), [V76.1b](V76_1B-UNIFIED.md) and [V76](V76-UNIFIED.md).
