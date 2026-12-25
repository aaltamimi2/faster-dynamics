# Faster Dynamics `CG-V78`, `V77` & `V76.1b` Patches for GROMACS `05a553da8a`

This directory contains the official coarse-grained Martini 3 release patches for **Faster Dynamics**. Each applies cleanly (`patch --batch --forward --fuzz=0 -p1`) to unmodified upstream GROMACS [`05a553da8ab70cec2657bb669adbc3927ba42d64`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64) (after removing upstream's legacy `cmake/CheckCompilerFlag.cmake` shim when building with CUDA `12.2.2` + CMake `3.30.9`).

## Official Unified Release Patches

| Release | Patch File | SHA-256 | Qualification Status |
|---|---|---|---|
| **`CG-V78`** (Current) | **[`gromacs-05a553da8a-gmx5x-v78_rc4_55ac5f27.patch`](gromacs-05a553da8a-gmx5x-v78_rc4_55ac5f27.patch)** | `55ac5f270aa95caac9129f1f0413342484efe3ab7b4583acad52ec82d3508bee` | **Pure Single-SHA Zero-Waiver 6-Card Production Release (`2026-12-25`, `.sif` `59f7d948c943…`, PI-signed GO)** — `6,008/6,008` kernels (`751 × 6` prod `sm_70..sm_90` + `2` guard), `0` warnings, `0/0` spills, `FAST_MATH=OFF` (`8cd1d6d73d87`); `RELEASE_QUAL_GATE_PASS (95/95)`; **`LYRA` `6/6` hardware cards SIGNED PASS** (`RTX 4080`, `V100`, `A4500`, `70W SFF Ada`, `A100`, `H100` — `5` CUDA architectures, `36/36` GPU mesh renewal, `270,264`-bead neutral + `110`-bead chains, real `SURF1263` `187,563` beads `254/254` + `AUDITOR` `+0.04 kJ/mol` PASS); **`OPUS` `54/54` single-SHA drift PASS** (`46/46 sm_89 + 7/7 sm_70 V100 + 270,264-bead 20 fs`, `0` remarks); **`KIRA` `72`-row 6-card roofline** `1.065×–1.242×` geomean over `V77` (`69/72` faster, `4.4×–34×` over Stock `2028.0-dev` on `5` native Linux cards). Tiny cubic boxes (`< 8.0 nm` `76–132` SMs / `< 10.0 nm` `48–56` SMs) require `GMX5X_NB=i16`; Swarm-CG stays on `V77`/`V73` until `CG-V79`; `>= ~4,000`-charge single-aggregate `0x80000` limit disclosed. Full certificate: [`docs/validation/V78-UNIFIED.md`](../docs/validation/V78-UNIFIED.md) (`a31086ed…`). |
| **`V77`** (Previous) | **[`gromacs-05a553da8a-gmx5x-v77.patch`](gromacs-05a553da8a-gmx5x-v77.patch)** | `570137fefa2c8ea3ae6b38cc0f289b08b6769bd4d0ad9ac3dac2be2485141de0` | **Pure Single-SHA Zero-Waiver 6-Card Production Release (`2026-12-23`, `.sif` `65c7397eff0e…`, Stack 16)** — retained intact for running waves & Swarm-CG (`kit_v3`). Full certificate: [`docs/validation/V77-UNIFIED.md`](../docs/validation/V77-UNIFIED.md). |
| **`V76.1b`** (Previous) | **[`gromacs-05a553da8a-gmx5x-v76_1b.patch`](gromacs-05a553da8a-gmx5x-v76_1b.patch)** | `f1f3af3432a98cd9c645e9a76b1f696d12767299c9040145728afc9e73811973` | **Option 2 Pure Single-SHA Zero-Waiver Production Release (`2026-12-23`, `.sif` `5feaddc26a74…`)** — retained intact for reproducibility and paired `V77` vs `V76.1b` regression verification. Certificate: [`docs/validation/V76_1B-UNIFIED.md`](../docs/validation/V76_1B-UNIFIED.md). |

Verify integrity before building:

```bash
cd patches && sha256sum -c SHA256SUMS.txt
```

> **All-atom CUDA solver:** The standalone all-atom CHARMM36/TIP3P CUDA MD solver (`gmx5x-aa`, independent of GROMACS patches) lives separately on branch [`aa-v2`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v2).
