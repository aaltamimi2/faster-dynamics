# Faster Dynamics — Standalone All-Atom CUDA Solver (`aa-gpu-kernel`)

> **Branch note:** This branch holds the standalone all-atom **CHARMM36/TIP3P CUDA molecular dynamics solver (`gmx5x-aa`)**, kept cleanly separate from the unified GROMACS 2026.4 coarse-grained Martini 3 patch on [`main`](https://github.com/aaltamimi2/faster-dynamics).

`gmx5x-aa` executes the entire all-atom MD step inside a captured CUDA graph on a single NVIDIA GPU: neighbor-list build & two-tier pruning (`K1`), water–water / solute–water / solute–solute short-range forces (`K2`), GPU-resident PME with `cuFFT` (`K3`), CHARMM36 bonded interactions (`K4`), leap-frog + Bussi v-rescale / C-rescale coupling + SETTLE & LINCS constraints (`K5`/`K6`), and native TRR/XTC I/O (`K7`) — with strict FP32 IEEE accuracy (zero `-use_fast_math`).

## Verified Performance (`sm_89`, RTX 4070 Ti SUPER, `rc = 1.20 nm`, `dt = 2 fs`)

| System | Atoms | Paired ABBA (`220 W`, Same-Boot Stock GROMACS 2026.4) | Speedup | Uncapped `285 W` Throughput | Verification |
|---|---:|---|---:|---:|---|
| **W7018 NVT** (TIP3P water box) | 21,054 | `1,547.51` vs `1,070.63 ns/day` | **1.445×** | `1,615–1,625 ns/day` | V1–V6, G0, G0-T, G1-NVE/NVT PASS |
| **DDAO NVT** (surfactant in TIP3P) | 21,089 | `1,400.43` vs `1,042.46 ns/day` | **1.343×** | `1,385–1,462 ns/day` (`1,484.5` w/ `P3 FastK1 v2`) | V1–V6, G0/G0-T/G1/G2-RDF/G2-NPT PASS |

## Empirical `sm_89` Roofline Summary (`M4` + `M5`)

Seven systematic kernel-architecture probes (`m5p`–`m5v`, `0` compiler warnings, `0 B` register spills, `G0 29/29` force parity) mapped the single-GPU `sm_89` roofline under strict Track-A physics (`rc = 1.20 nm`, `~460` inner water–water neighbors per water, `dt = 2 fs`, zero `-use_fast_math`):

- **Power-capped silicon saturation:** The baseline `m4ref` graph (`127.43 µs/step`) already saturates a `285 W` RTX 4070 Ti SUPER (`283–284 W`, `100%` GPU utilization, hardware throttle `0x4`).
- **Sole net algorithmic gain (`P3 FastK1 v2`):** Hybrid `Tile16<false>` + flat `Prune32` cuts amortized `K1` search/prune time from `14.32 → 8.95 µs` (`+3.65%` on DDAO to `1,484.51 ns/day`, `+3.91%` on W7018).
- **Why half-lists & aggressive fusion lost:** Half-list `Quad4x8` / `Tile16Half` suffered L2 FP32 atomic contention (`-21%` to `-67%`), while low-occupancy fused kernels (`P1` fused gather `123` regs, `P4` single-block `K2_SS+K4`) dropped power to `216–257 W` and stalled on latency.

See **[notes/AA_M4_M5_CLOSEOUT.md](notes/AA_M4_M5_CLOSEOUT.md)** for the complete probe table, kernel micro-timings, and physical roofline analysis.

## Repository Layout

- `src/aa_*.cuh`, `src/aa_*.hpp`, `src/aa_md_cli.cu`, `src/aa_standalone_bench.cu` — Core GPU-resident CUDA MD engine (27-file frozen `m4ref` + `m5v` closure)
- `src/aa_fp64_oracle.py`, `src/opus_ewald_ref.py`, `src/list_mult_check.py` — Independent FP64 force/energy oracle and dense pairlist multiplicity auditor
- `src/aa_bench.py`, `src/aa_gate_score.py`, `src/aa_m4_score.py`, `src/aa_dyn_score.py`, `src/aa_g0t_*.py` — Benchmark runner and physics/throughput verification scorers
- `docs/aa_verification_spec.md` & `notes/AA_M4_M5_CLOSEOUT.md` — Locked verification specification (`V1`–`V6`, `G0`–`G2`) and `M4`+`M5` roofline closeout summary
- `src/tests/` — Host C++, CUDA device, and Python verification suites (`pytest`)

## Build & Quick Verification

```bash
# Run host Python/C++ unit tests (no GPU required)
python3 -m pytest -q src/tests/

# Build the standalone GPU CLI (requires CUDA 12.x toolkit & cuFFT)
nvcc -O3 -std=c++17 -arch=sm_89 -Xptxas=-v \
  src/aa_md_cli.cu -lcufft -o build/aa_md_cli
```

Optional archive paths for external regression fixtures can be supplied via environment variables (`AA_ARCHIVE_ROOT`, `AA_ARCHIVE_LAB`, `AA_R_M0`, `GMX5X_EWALD_REF`).
