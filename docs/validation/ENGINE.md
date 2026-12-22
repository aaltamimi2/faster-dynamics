# Faster Dynamics `V76` Architecture

**Faster Dynamics `V76`** (`patches/gromacs-05a553da8a-gmx5x-v76.patch`, SHA-256 `cd6f7d44751330483a44f5548efbe2e2ca83624d6e6b959cf5a2c874ff364224`) is a single GPU-resident CUDA-graph coarse-grained Martini 3 engine integrated directly into GROMACS [`05a553da8a`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64).

## 1. Execution Model: Keeping Multi-Step Blocks on the GPU

In standard Martini 3 simulations (`dt = 20 fs`, `r_c = 1.10 nm`), individual force kernels take tens of microseconds, so CPU step launch latency, host-device synchronization, neighbor-list rebuilds, and barostat/thermostat reductions dominate wall time. `V76` moves the entire inner MD loop onto one NVIDIA GPU:

1. **Epoch CUDA-Graph Scheduler:** Groups consecutive eligible steps (neighbor search, nonbonded forces, bonded forces, reciprocal PME, constraints, virtual sites, integration, and thermostat/barostat updates) into captured CUDA graphs dispatched with minimal host involvement.
2. **Exact Generalized Coupling Schedule:** Supports arbitrary `nstlist`, `nsttcouple`, `nstpcouple`, `V-rescale` (multi-group and single-group), `C-rescale` (isotropic and semi-isotropic), `Berendsen` (Swarm-CG), and exact host-compatible RNG/state import/export at every checkpoint (`-cpi -append`) and energy frame boundary.
3. **Fail-Closed Safety & Exact Parity:** Any unsupported topology feature, non-finite coordinate/force, box collapse, or constraint failure trips an atomic device failure flag (`failure_flags != 0x0`) and aborts cleanly rather than silently drifting.

## 2. Core `V76` GPU Subsystems

### Spatial Hash-Directory (`SHD`) & Device-Side `DeviceBricks` Pair Lists
- For large bulk and membrane boxes (`N >= 25,000`), `V76` uses a Spatial Hash-Directory (`SHD`) bricked nonbonded force engine paired with on-device spatial sorting and brick pair-list pruning (`DeviceBricks`), eliminating CPU pair-list overhead and host-device list transfers.
- Fuses short-range LJ, Reaction-Field / PME real-space Coulomb, and exclusions directly inside register-clean (`0 / 516` production register spills across `sm_70..sm_90`) brick kernels.
- Supports 31-bit wide-box addressing (`N > 131,072` verified up to `361,932` beads) with FP64 host initial kinetic-energy summation for exact frame-0 coupling continuity.

### Slim Bilayer, Constraint, Virtual-Site, and Bonded Kernels
- Dedicated low-latency kernels handle smaller boxes (`N < 25,000`), anisotropic/semi-isotropic membranes (`POPC:DOPE`, `POPC:POPG`, `SC13`), `LINCS` rigid-ring triangles (3-bead closed rings), cholesterol `VSITE3OUT` / `VSITEN` updates, harmonic/G96 bonds, angles, and proper/improper dihedrals (`PDIHS`, `PIDIHS`).
- Runs bonded and reciprocal-space charge passes concurrently beside the nonbonded kernel on separate CUDA streams inside the captured graph.

### Two-Tier Sparse-Ewald PME (`Direct` + `3.4 nm` `SPME`)
- **Direct Sparse-Ewald tier:** For moderate charge counts, computes exact reciprocal-space structure factors and forces directly on the GPU without an FFT grid, using a 3-stream layout (`K1`/`K3` fast paths) and `FloatPair` virial accumulation with wait-free NPT box re-planning.
- **SPME mesh tier (`3.4 nm` cutoff, `M <= 16,384`):** Automatically switches to an optimized GPU Smooth Particle-Mesh Ewald (`cuFFT`) tier for densely charged boxes (`POPC:POPG` 71k membranes, `GEMINI_M16384` 114k bulk), maintaining `relF = 1.31–1.35e-6` vs exact FP64 (`100×` more accurate than Stock CPU PME).

### Swarm-CG Support
- Supports generalized Berendsen / Swarm-CG topology fitting for both neutral and charged Martini 3 molecules (including rings, `VSITEN`, and `PDIHS`) via the bundled Python 3.9 + `MDAnalysis` container environment.

## 3. Multi-Architecture Compilation (`sm_70`..`sm_90`)

`V76` compiles cleanly under CUDA `12.2.2` with `-Werror` (`0` warnings, `0 / 516` production kernel spills) into a single fatbin supporting Volta (`sm_70`), Turing (`sm_75`), Ampere (`sm_80`, `sm_86`), Ada Lovelace (`sm_89`), and Hopper (`sm_90` + `compute_90` PTX). Runtime logs emit `GMX5X_NATIVE`, `GMX5X_NB`, `GMX5X_EWALD_TIER`, and `GMX5X_SUMMARY steps=... failure_flags=0x0` on every run for automated provenance auditing.

See **[V76-UNIFIED.md](V76-UNIFIED.md)** for full qualification evidence and **[REPRODUCE.md](REPRODUCE.md)** for build and runtime recipes.
