# Faster Dynamics `V76.1b` Patch for GROMACS `05a553da8a`

This directory contains the sole official coarse-grained patch for **Faster Dynamics `V76.1b`** (`v76_1b_f1f3af34`). It applies cleanly (`patch --batch --forward --fuzz=0 -p1`) to unmodified upstream GROMACS [`05a553da8ab70cec2657bb669adbc3927ba42d64`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64) (after removing upstream's legacy `cmake/CheckCompilerFlag.cmake` shim when building with CUDA `12.2.2` + CMake `3.30.9`).

## Official Unified Release Patch

| Release | Patch File | SHA-256 | Qualification Status |
|---|---|---|---|
| **`V76.1b`** | **[`gromacs-05a553da8a-gmx5x-v76_1b.patch`](gromacs-05a553da8a-gmx5x-v76_1b.patch)** | `f1f3af3432a98cd9c645e9a76b1f696d12767299c9040145728afc9e73811973` | **Option 2 Pure Single-SHA Zero-Waiver Production Release (`2026-12-23`, `.sif` `5feaddc26a74…`)** — `0` warnings & `0/520` production register spills across `sm_70..sm_90`; `LYRA` `91/91` on BOTH `sm_89` (`RTX 4080`) AND `sm_70` (`Expanse V100`) + discriminating `80`-SM `V100` box-wrap `20/20` (`1.31e-6`) + `180,476`-bead `31`-bit PME `19/19` & `44/44` on both cards + `6/6` extra kit (`5 fs`, dihedral limiter, `CBTDIHS`); `OPUS` `G-3` **`37/37`** rows PASS across all 6 sections (`bulk_sm89 9/9`, `fluid_sm70 7/7`, `fluid_sm89 7/7`, `p1_sm89 8/8`, `parity_sm89 5/5` `3–6%` below stock, `extra_31bit_sm89 1/1`); `KIRA` Binary Pairs + `SURF477` box-wrap `17/17` `0x0`; `Euler RTX 4000 Ada` (`580.159.04`) multi-lane `9/9` + `SIGTERM` auto-resume + `GMX5X_SHD_EXTRA_BRICKS=0,1,2` PASS (`0` Xid 31 with auto `GMX5X_ONE_CHAIN`); `AUDITOR` Conditions `2 & 3` `14/14` PASS (incl. `100 ns` `SURF1491 @1`). |

Verify integrity before building:

```bash
cd patches && sha256sum -c SHA256SUMS.txt
```

> **All-atom CUDA solver:** The standalone all-atom CHARMM36/TIP3P CUDA MD solver (`gmx5x-aa`, independent of GROMACS patches) lives separately on branch [`aa-gpu-kernel`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-gpu-kernel).
