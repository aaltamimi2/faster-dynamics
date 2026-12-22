# Building, Running, and Reproducing Faster Dynamics `V76`

All instructions below apply to the sole official release, **Faster Dynamics `V76`** (`patches/gromacs-05a553da8a-gmx5x-v76.patch`, SHA-256 `cd6f7d44751330483a44f5548efbe2e2ca83624d6e6b959cf5a2c874ff364224`; container `gmx5x_v76_cd6f7d44_sm70-90.sif`, SHA-256 `0eae177dc6a0d5c95647e35d3fe5e78f478e7a37847c8783af3cd8ebe7e57747`).

## 1. Building from Source

1. Clone upstream GROMACS and check out commit `05a553da8ab70cec2657bb669adbc3927ba42d64`:
   ```bash
   git clone https://gitlab.com/gromacs/gromacs.git gromacs-v76
   cd gromacs-v76
   git checkout 05a553da8ab70cec2657bb669adbc3927ba42d64
   rm -f cmake/CheckCompilerFlag.cmake
   ```
2. Verify and apply the `V76` patch with `--fuzz=0`:
   ```bash
   (cd /path/to/faster-dynamics/patches && sha256sum -c SHA256SUMS.txt)
   patch --batch --forward --fuzz=0 -p1 < /path/to/faster-dynamics/patches/gromacs-05a553da8a-gmx5x-v76.patch
   ```
3. Configure and build (CUDA `12.2.2`, CMake `3.30.9`, GCC `11.4`, Ninja):
   ```bash
   cmake -S . -B build -G Ninja \
       -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_INSTALL_PREFIX=/opt/gmx5x/v76 \
       -DGMX_GPU=CUDA \
       -DCMAKE_CUDA_ARCHITECTURES="70-real;75-real;80-real;86-real;89-real;90-real;90-virtual" \
       -DGMX_SIMD=AVX2_256 \
       -DGMX_FFT_LIBRARY=fftw3 \
       -DGMX_MPI=OFF -DGMX_THREAD_MPI=ON -DGMX_OPENMP=ON \
       -DGMX_DOUBLE=OFF -DGMX_BUILD_OWN_FFTW=OFF \
       -DGMX_BUILD_UNITTESTS=OFF -DREGRESSIONTEST_DOWNLOAD=OFF \
       -DGMX_INSTALL_LEGACY_API=OFF
   ninja -C build -j2 gmx
   ninja -C build install
   ```

## 2. Building the Multi-Arch Container (`.sif`) & Portable Tarball

Use [`container/build_and_publish_sif.sh`](../../container/build_and_publish_sif.sh) with [`container/Dockerfile.v76_multiarch`](../../container/Dockerfile.v76_multiarch):

```bash
./container/build_and_publish_sif.sh v76_cd6f7d44 patches/gromacs-05a553da8a-gmx5x-v76.patch
```

Optional publish flags (`--publish-r`, `--publish-euler`, `--publish-delta`, `--publish-chtc`) stage and SHA-256 verify the `.sif` and `SHA256SUMS.txt` on target HPC clusters.

## 3. Certified Production Runtime Environment

Every production run on `V76` must use:

```bash
export CUDA_DISABLE_PTX_JIT=1
export GMX5X_NATIVE=graph
export GMX5X_FULL=1
export GMX_DD_SINGLE_RANK=0
export OMP_NUM_THREADS=1
```

And invoke `gmx mdrun` (or the container entrypoint `gmx5x_hpc_run.sh mdrun`) with:

- `-ntmpi 1 -ntomp 1 -nb gpu -bonded cpu -update cpu -pme cpu -notunepme`
- Positive `-cpt` (e.g., `--cpt-min 5` or `10`) and default `-confout` (never `-noconfout`)
- Target step count set inside the `.tpr` (`gmx convert-tpr -nsteps N`), **never** `-nsteps` on the CLI when resuming with `--cpt-file` (`gmx5x_hpc_run.sh` fails closed with `exit 83`)
- Same GPU SM architecture pinned across checkpoint resumes (enforced by `state.cpt.meta`, `exit 81` on mismatch)
- For Swarm-CG fits, do **not** resume mid-fit with `-cpi` (restart an interrupted molecule in a fresh working directory)

## 4. HPC Site Templates

Ready-to-use `V76` submission scripts live under [`container/templates/`](../../container/templates/):

- **UW-Madison Euler (Slurm + Singularity, preemption-safe requeue):** [`euler_prod.sbatch`](../../container/templates/euler_prod.sbatch) (`--gres=gpu:rtx4000ada:1`, `--signal=B:USR1@150`, single-SIGTERM flush `exit 99`)
- **SDSC Expanse (ACCESS Slurm + SingularityPro 4.1.2, `V100` `sm_70` / `A100` `sm_80`):** [`expanse_prod.sbatch`](../../container/templates/expanse_prod.sbatch)
- **NCSA Delta (Slurm + Apptainer, `A40` `sm_86` / `A100` `sm_80`):** [`delta_prod.sbatch`](../../container/templates/delta_prod.sbatch)
- **CHTC / OSPool (HTCondor container + OSDF):** [`chtc_ospool_prod.sub`](../../container/templates/chtc_ospool_prod.sub)
- **Google Colab / Rootless Linux (portable extract from `.sif` or `.tar.zst`):** [`colab_portable_run.sh`](../../container/templates/colab_portable_run.sh)

## 5. Pre-Flight Topology Screening & Site Smokes

Before running bulk surfactant campaigns with constraints or proper dihedrals:

```bash
# Check closed 3-bead rigid-ring eligibility
gmx dump -s prod.tpr 2>/dev/null | python3 src/check_rings.py

# Screen proper dihedrals for straight-angle (180 deg) 1/sin(theta) kicks
python3 src/screen_dihedrals.py molecule.itp
```

To run the full multi-workload site smoke and real `SIGTERM` preemption-resume check on a new cluster:

```bash
./container/run_site_smokes.sh <site_tag> "singularity run --nv" /path/to/gmx5x_v76_cd6f7d44_sm70-90.sif /path/to/smoke_tprs /path/to/out_dir
```
