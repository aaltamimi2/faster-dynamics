# `AA-v3` Architecture & 12-Hour Blitz Charter (`/home/aaltamimi2/gmx5x-aa`, branch `aa-v3` off `aa-v2` `9afeb2c`)

- **Date:** `2026-12-24 15:37 CST` (PI Signed 12-Hour Opus-5.6-Max Blitz)
- **Mission:** Extend sealed `AA-V2` (`9afeb2c`, `3.3–4.1×` @ `2 fs`, `6.0–7.4×` @ `4 fs` HMR on `21k` single-surfactant TIP3P) into a **full general-purpose biomolecular all-atom GPU engine** supporting `23.6k` DHFR proteins (CHARMM36m / AMBER), `50k–150k` AA lipid membranes & surfactant micelles (semi-isotropic `XY/Z` C-rescale, `150 mM` salt), 3-site (`TIP3P`) & 4-site (`OPC` / `TIP4P-2005`) water models, and architectural scaling to `500k–1M` atoms on Driver-580 single-chain CUDA Graphs.

## Hard Rules & Zero-Collision Ownership
1. **ZERO `ASTRA`:** Do NOT contact `ASTRA (:0.1)`.
2. **NO `git commit`/`push` by specialists:** `NEON (:0.0)` is sole Git writer.
3. **ZERO local GPU runs while `CG-V78 RC4` Plan B owns the RTX 4080.**
4. **NO `nvcc` until `NOVA` finishes `RC4` `.sif` (`~16:35 CST`)**; thereafter `nvcc` syntax/`--ptxas-options=-v` checks only ONE at a time under `flock /tmp/gmx5x_v75_nvcc.lock` and ONLY when `MemAvailable >= 4.5 GiB`.
5. **Memory & Disk Discipline:** Cap CPU compile/test jobs to `<= 2 GB` RAM (`-j 1`), pause if `MemAvailable < 4.5 GiB`, keep local `/` strictly `> 10.5 GiB` free (place any large scratch `> 50 MB` under `/mnt/r/gmx5x-lab/aa_v3_scratch/`).
6. **File Ownership (NEVER edit another lane's files; NEVER mutate sealed `aa-v2` files during Phase 1):**
   - **`ORION (:0.11)` — Interface Contract, Shared Types, Single-Chain Step Engine, FP64 Oracle & `500k–1M` Safety Harness:**
     - `docs/AA_V3_INTERFACE_CONTRACT.md` (Step 0 — lock first with `ATLAS`, `SOLIS`, `KIRA`!)
     - `src/aa_v3_types.hpp`, `src/aa_v3_engine.cuh`, `src/aa_v3_fp64_ref.hpp`, `tests/aa_v3_fp64_oracle.py`, `tests/aa_v3_scale_audit.cpp`, `.work/aa_v3/orion/`
   - **`ATLAS (:0.9)` — Scalable Multi-Chain Solute SHD & 4-Site Water NB:**
     - `src/aa_v3_shd_list.cuh`, `src/aa_v3_solute_shd.cuh`, `src/aa_v3_water4_shd.cuh`, `.work/aa_v3/atlas/`
   - **`SOLIS (:0.8)` — Scalable Multi-Radix PME & Semi-Isotropic AA Barostat:**
     - `src/aa_v3_pme_scalable.cuh`, `src/aa_v3_barostat_semiiso.cuh`, `.work/aa_v3/solis/`
   - **`KIRA (:0.7)` — CHARMM36m/AMBER Bonded, General Protein/Lipid LINCS, 4-Site SETTLE & General Topology/TPR Loader:**
     - `src/aa_v3_bonded_ff.cuh`, `src/aa_v3_lincs_general.cuh`, `src/aa_v3_settle4.cuh`, `src/aa_v3_topology_loader.hpp`, `.work/aa_v3/kira/`
     - *(Note: `KIRA` pauses `~2 min` when `NOVA` delivers `CG-V78 RC4` 6-card ABBA JSONs around `~17:10 CST` to run `score.sh` for `RC4`!)*
7. **Peer-to-Peer Coordination (Minimal Neon Oversight):**
   - Share interface drafts, headers, and review notes directly in `/home/aaltamimi2/gmx5x-aa/.work/aa_v3/shared/` and coordinate directly across panes `:0.7`, `:0.8`, `:0.9`, `:0.11`.
   - Ping `NEON (:0.0)` with concise milestone reports in `/home/aaltamimi2/gmx5x-lab/inbox/neon/` when ready for git commits, cross-lane integration, or `nvcc` lock scheduling!
