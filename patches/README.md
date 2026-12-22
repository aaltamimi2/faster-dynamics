# Patches for GROMACS `05a553da8a`

All patches in this directory apply cleanly (`patch --batch --forward --fuzz=0 -p1`) to unmodified GROMACS [`05a553da8ab70cec2657bb669adbc3927ba42d64`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64). **Apply exactly one patch — never stack patches.**

## Unified Coarse-Grained Patch (Recommended Single Entry Point)

| Patch | SHA-256 | Scope | Qualification Status |
|---|---|---|---|
| **[`gromacs-05a553da8a-gmx5x-v73.patch`](gromacs-05a553da8a-gmx5x-v73.patch)** | `b89ec61902b96da34f045a8a73064662d793f74c4cef29bd1fc8b7356f1f98d5` | Single unified Martini 3 GPU-resident engine merging neutral RF (`V71.4-SC13` / `V71.4 O1` / `V71.5` Swarm-CG), charged RF (`\|q\| = 1..4`, zwitterions), neutral & charged membranes (`SC13`, `POPC`, `POPC:POPG`), and Two-Tier Sparse-Ewald PME (`direct` + `SPME`, `M <= 16,384`, `nTypes <= 32`) | **Experimental:** Dual-arch `sm_89` + `sm_86` `G-0` (`120/120`) & `G-1` (`127/127`) certified; `G-3.6` neutral zero-regression (`2/2`) PASS; full charged trajectory certification (`G-3` production ensemble + calibrated `G-2.2`/`G-3.2`) open. See **[V73-UNIFIED.md](../docs/validation/V73-UNIFIED.md)**. |

## Historical & Benchmark-Specific Patches (Retained for Reproducibility)

These historical patches remain in place so every archived benchmark table and link in [`docs/validation/`](../docs/validation/ENGINE.md#which-build-applies) stays byte-for-byte reproducible:

| Patch | Historical Role |
|---|---|
| `gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch` | Frozen neutral RF bilayer & pairlist-ablation benchmark release (`V71.4-SC13`, 1 µs SC13 + same-board pairlist ablation) |
| `gromacs-05a553da8a-gmx5x-v71.4-rf.patch` | Neutral RF `O1` (`splitCap = 192`) surfactant release (`20` pure + `33` binary surfactants) |
| `gromacs-05a553da8a-gmx5x-v71.3-rf.patch` | Four-GPU survey (`RTX 4070 Ti SUPER`, `4080 SUPER`, `4090`, `5090`) |
| `gromacs-05a553da8a-gmx5x-v70-rf.patch` | Early neutral RF kernel profile baseline (known periodic-boundary/restart defects; archival only) |
| `gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch` | Diagnostic bilayer variant (superseded) |
| `gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch` | Early sparse-Ewald ionic micelle profile (archival only) |
| `gromacs-05a553da8a-gmx5x-c04d-sparse-ewald.patch` | Intermediate sparse-Ewald checkpoint diagnostic (superseded by `V73`) |
| `ablation-neutral-rf-elecnon-only.patch` | Minimal neutral-RF electrostatics ablation diff |

> **All-atom CUDA solver:** The standalone all-atom CHARMM36/TIP3P CUDA MD solver (`gmx5x-aa`, independent of GROMACS patches) lives cleanly on the separate [`aa-gpu-kernel`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-gpu-kernel) branch.
