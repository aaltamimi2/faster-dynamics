# Faster Dynamics `V76` Patch for GROMACS `05a553da8a`

This directory contains the sole official coarse-grained patch for **Faster Dynamics `V76`**. It applies cleanly (`patch --batch --forward --fuzz=0 -p1`) to unmodified upstream GROMACS [`05a553da8ab70cec2657bb669adbc3927ba42d64`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64) (after removing upstream's legacy `cmake/CheckCompilerFlag.cmake` shim when building with CUDA `12.2.2` + CMake `3.30.9`).

## Official Unified Release Patch

| Release | Patch File | SHA-256 | Qualification Status |
|---|---|---|---|
| **`V76`** | **[`gromacs-05a553da8a-gmx5x-v76.patch`](gromacs-05a553da8a-gmx5x-v76.patch)** | `cd6f7d44751330483a44f5548efbe2e2ca83624d6e6b959cf5a2c874ff364224` | **PI-Signed Production Release (`2026-12-22`)** — `0` warnings & `0/516` production register spills across `sm_70..sm_90`; `LYRA` `91/91` (`sm_89`) + `87/87` (`sm_70`) + `11/11` binary-`.cpt` `SHD` replay + `3/3` `SHD+PME/SPME` step-0 FP64 forces PASS; `OPUS` `G-3` fluid membranes `7/7` (`sm_70`) + auto-pure bulk `8/9` (`sm_89`) PASS; Euler bare-metal `350 ns` paired energy parity `48/48 <= 1.71σ` PASS. See **[V76-UNIFIED.md](../docs/validation/V76-UNIFIED.md)**. |

Verify integrity before building:

```bash
cd patches && sha256sum -c SHA256SUMS.txt
```

> **All-atom CUDA solver:** The standalone all-atom CHARMM36/TIP3P CUDA MD solver (`gmx5x-aa`, independent of GROMACS patches) lives separately on branch [`aa-gpu-kernel`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-gpu-kernel).
