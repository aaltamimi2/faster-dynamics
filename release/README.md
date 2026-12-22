# Faster Dynamics `V76` Official Release Manifest

**Release tag:** `v76_cd6f7d44` (PI-signed `2026-12-22 13:42 CST`)
**Upstream base:** GROMACS [`05a553da8ab70cec2657bb669adbc3927ba42d64`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64)
**CUDA toolchain & fatbin:** CUDA `12.2.2`, `AVX2_256`, native CUBINs for `sm_70, sm_75, sm_80, sm_86, sm_89, sm_90` + `compute_90` PTX JIT (`0` compiler warnings, `0 / 516` production register spills across all 6 architectures).

## Cryptographic Artifact Manifest

| Artifact | Filename | SHA-256 |
|---|---|---|
| Standalone Source Patch | `patches/gromacs-05a553da8a-gmx5x-v76.patch` | `cd6f7d44751330483a44f5548efbe2e2ca83624d6e6b959cf5a2c874ff364224` |
| Multi-Arch Apptainer/Singularity Image (`sm_70..90`) | `gmx5x_v76_cd6f7d44_sm70-90.sif` | `0eae177dc6a0d5c95647e35d3fe5e78f478e7a37847c8783af3cd8ebe7e57747` |
| Portable Tarball (Colab / Rootless Linux) | `gmx5x_v76_cd6f7d44_colab_portable.tar.zst` | `3a6928bf46ab3477d6803d5865726173b64df779fad12be4a996854930557152` |
| Compiled `gmx` Binary (inside `.sif` & portable) | `bin/gmx` | `59ffde091ea5b698b671980f256c196506800a6734b71bc14080297e45b8a6cd` |
| Compiled `libgromacs.so.13.0.0` (inside `.sif` & portable) | `lib/libgromacs.so.13.0.0` | `1544cd3151701b7d25f12f728b65d0eb44529064b444026f8a2ba40a07c115f9` |

See [`SHA256SUMS.txt`](SHA256SUMS.txt) for machine-readable hashes, [`../docs/validation/V76-UNIFIED.md`](../docs/validation/V76-UNIFIED.md) for the complete signed qualification summary and production scope, and [`../docs/validation/REPRODUCE.md`](../docs/validation/REPRODUCE.md) for container build and HPC execution instructions.
