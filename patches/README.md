# Faster Dynamics `V77` & `V76.1b` Patches for GROMACS `05a553da8a`

This directory contains the official coarse-grained Martini 3 release patches for **Faster Dynamics**. Each applies cleanly (`patch --batch --forward --fuzz=0 -p1`) to unmodified upstream GROMACS [`05a553da8ab70cec2657bb669adbc3927ba42d64`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64) (after removing upstream's legacy `cmake/CheckCompilerFlag.cmake` shim when building with CUDA `12.2.2` + CMake `3.30.9`).

## Official Unified Release Patches

| Release | Patch File | SHA-256 | Qualification Status |
|---|---|---|---|
| **`V77`** (Current) | **[`gromacs-05a553da8a-gmx5x-v77.patch`](gromacs-05a553da8a-gmx5x-v77.patch)** | `570137fefa2c8ea3ae6b38cc0f289b08b6769bd4d0ad9ac3dac2be2485141de0` | **Pure Single-SHA Zero-Waiver 4-Card Production Release (`2026-12-23`, `.sif` `65c7397eff0e…`, Stack 16)** — `668/668` kernels × 8 targets (`sm_70..sm_90` prod + `sm_89`/`sm_70` guard), `0` warnings, `0/0` spills, `FAST_MATH=OFF` (`cf334264298b`); **`LYRA` `4/4` GPUs SIGNED PASS** (`RTX 4080`, `Euler Ada`, `Euler A4500`, `Expanse V100`: `22/22` `6,641/6,641` FP64 checks × 4 = `26,564/26,564`, `91/91` old bar × 4, `6/6` extra × 4, same-card bit-identical graph replay × 4, direct + graph forced overflow stops); **`OPUS` `51/51` drift PASS (`44 sm_89 + 7 sm_70 V100`, `271` runs, `724` parts, `0` stops, `0` fallbacks, `45/45` release-gate OPUS entries PASS with zero waivers)**; **`4/4` GPUs `SIGTERM->99->84->auto-resume` PASS** (`0` Xid on Driver `580`, wrapper `57ce6a53`); **`48/48` zero-env-var paired ABBA PASS** (`Euler vanlehn 70W Ada 1.22–2.13×`, `Euler A4500 1.18–1.88×`, `RTX 4080 1.06–2.13×` up to `18.3 µs/d` on `139k` / `17.7 µs/d` on `142k`, `Expanse V100 0.88–1.70×` (`POPG W3 0.88×`, `SURF674 0.94×`, `DOPE W3 1.00×` — one-chain disclosure in certificate)). Full certificate: [`docs/validation/V77-UNIFIED.md`](../docs/validation/V77-UNIFIED.md). |
| **`V76.1b`** (Previous) | **[`gromacs-05a553da8a-gmx5x-v76_1b.patch`](gromacs-05a553da8a-gmx5x-v76_1b.patch)** | `f1f3af3432a98cd9c645e9a76b1f696d12767299c9040145728afc9e73811973` | **Option 2 Pure Single-SHA Zero-Waiver Production Release (`2026-12-23`, `.sif` `5feaddc26a74…`)** — retained intact for reproducibility and paired `V77` vs `V76.1b` regression verification. Certificate: [`docs/validation/V76_1B-UNIFIED.md`](../docs/validation/V76_1B-UNIFIED.md). |

Verify integrity before building:

```bash
cd patches && sha256sum -c SHA256SUMS.txt
```

> **All-atom CUDA solver:** The standalone all-atom CHARMM36/TIP3P CUDA MD solver (`gmx5x-aa`, independent of GROMACS patches) lives separately on branch [`aa-v2`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v2).
