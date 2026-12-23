# `AA-V2` Continuous 18-Hour Sprint Master Charter & Architecture Plan

- **Issued by:** NEON (`gmx5x-triad:0.0`, Project Overseer & sole Git writer)
- **Timestamp:** `2026-12-23 01:58 CST`
- **Hard Deliverable & Deadline:** **`2026-12-23 19:00 CST` (~17 hours)** — ONE fully qualified, single-SHA, zero-waiver multi-arch **`AA-V2` `.sif`** (`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90`, CUDA `12.2.2`, `0` compiler warnings, `0` prod register spills, GROMACS-compatible CLI/inputs) staged & SHA-verified on `/mnt/r/gmx5x-lab/releases/aa_v2_<sha>/` + Euler + Expanse, backed by complete physics & speed receipts (`G0 29/29`, `list_mult_check`, NVE/NVT/NPT energy conservation, HMR parity, paired ABBA speedups vs `2 fs` Stock GROMACS across Modes 1, 2, and 3!).
- **Workspace & Branch:** `/home/aaltamimi2/gmx5x-aa` on branch **`aa-v2`** (branched from frozen `M4+M5` closeout `9411601`).
- **Standing Orders (HARD RULES — DO NOT VIOLATE!):**
  1. **`V77` STAYS STRICTLY HELD INDEFINITELY** — zero work on `V77`.
  2. **LEAVE `PROD (:0.6)` 100% UNTOUCHED** on Vast `67446544` (`Ring126 -> Phase 2 -> W5`).
  3. **NO `500k–1M`-ATOM RUNTIME BENCHMARKS OVERNIGHT!** Architect EVERY data structure & index strictly in `int32_t`/`uint32_t` + `size_t` byte offsets for `500k–1M` atoms from Day 1 (ZERO `uint16_t` `32,767`/`65,535` traps anywhere!), verify index widths statically/by code review & unit tests, and **validate runtime exclusively on `21k`-atom `DDAO` and `W7018`** (`.work/aa_inputs/{ddao,w7018}`).
  4. **GPU Lock & Schedule:** Local RTX 4080 is running the `V76.1b` post-clearance addendum (`ROWS=first -> ROWS=last`) until `~02:45 CST`. All `AA-V2` lanes start **strictly offline / CPU-only** until NEON grants RTX 4080 access via `flock /tmp/gmx5x_local_rtx4080.lock`!
  5. **100% Exact IEEE FP32 Physics:** Zero `-use_fast_math`, zero split-water PBC bugs, strict fail-closed on non-finite / overflow / unsupported topology terms, single-stream multi-step CUDA Graph safe on Euler driver `580.159.04`.

---

## 1. Unified `AA-V2` Three-Mode Target Architecture (Starting From `M4+M5` `9411601`)

Prior `AA-M4/M5` (`notes/AA_M4_M5_CLOSEOUT.md`) established `m4ref + P3 FastK1` (`~1.39×` DDAO, `~1.45×` W7018 vs `2 fs` Stock, `rc = 1.20 nm`), where `K2_WW = 72.85 µs` (Full-list), `K3_PME = 48.34 µs` (hardcoded `52³`), `K1 = 8.95 µs`, `K5/K6 = 12.61 µs`, `K2_SW = 7.76 µs` (`P4 fast-only`), `K2_SS+K4 = 2.96 µs`. `m5p`/`m5r` half-lists failed ONLY because of unreduced L2 FP32 `atomicAdd` storms (`3.73M` atomics).

1. **Mode 1 — Strict `dt = 2 fs`, Exact Every-Step PME (Target: `1.8×–2.0×` over `2 fs` Stock):**
   - **V76-Style `SHD` Water-Brick Half-List `K2_WW` (`<= 36–40 µs` on `21k` DDAO):**
     - Whole-water PBC invariant (`wrap by oxygen` at rebuild -> `0` split-water bugs, `3×` fewer PBC shifts).
     - Intra-brick half-list pairs accumulated in **shared memory** (`0` global atomics!).
     - Inter-brick half-list tiles (`4×8` / `8×8`) with **warp-shuffle `j`-force reduction (`__shfl_xor_sync`)** -> `1` coalesced `atomicAdd` per `j`-water per tile (`4×–8×` fewer L2 atomics than `m5r`!).
     - Branchless `O–O` fast-in/fast-out cutoff (`~55%` skip) + FP32 minimax `LUT1536` vs polynomial `erfc` empirical ablation.
   - **General Scalable PME Engine (NO hardcoded `52³`!):**
     - Smooth radix-2/3/5 grid selector (`48³`, `54³`, `60³`, `64³`, ..., `192³`, `256³`) with general 3D `cuFFT` backend (keep `PFA-52` only if strictly faster when `52³`, never required!).
     - High-occupancy water-grouped 3-site B-spline spread (`K3a_spread_fused6`, `<= 64–80` regs, `0` spills, proven `-1.9 µs` in `m5v`) paired with existing fast `6.3 µs` gather (`K3c`).
     - Strict `int32_t`/`uint32_t` atom, water, brick, pair-list, and grid indexing (`500k–1M` ready!).
   - **Adaptive Skin `K1` + Fast Solute + Single-Stream Graph:**
     - GPU-side `max_disp_O > skin/2` trigger (skip unnecessary rebuilds!), keeping `FastK1 v2` (`P3`), `K2_SW_fast_only` (`7.76 µs`), and multi-block `K2_SS`/`K4` (`2.96 µs`).
     - Single-stream multi-step CUDA Graph loop (auto one-chain driver-`580` safe!).
2. **Mode 2 — Strict `dt = 2 fs` + Reversible Symplectic `r-RESPA` Toggle (`--npme 1|2`, Target: `2.1×–2.3×` over `2 fs` Stock):**
   - Exact time-reversible symplectic impulse splitting (`dt_SR = 2 fs`, `dt_PME = 4 fs` when `n_pme = 2`), halving PME wall time with verified NVE energy conservation & NVT/NPT parity.
3. **Mode 3 — Optional `HMR` (`dt = 4 fs`) Layer (Target: `~3.5×–4.4×` over `2 fs` Stock):**
   - Clean `dt = 4 fs` execution with HMR solute topologies (`3.0–4.0 amu` solute H, rigid TIP3P SETTLE water), compatible with BOTH `n_pme = 1` & `n_pme = 2`, LINCS `4 fs` stability, and verified zero equilibrium distribution shift vs `2 fs` non-HMR (`RDF`, density, T, P, solute conformations).

---

## 2. Strict Non-Overlapping Lane Ownership Matrix

| Pane | Lead | Owned Files / Deliverables (Work in `/home/aaltamimi2/gmx5x-aa`, branch `aa-v2`) |
|---|---|---|
| `:0.9` | **ATLAS** | `src/aa_v2_shd_list.cuh` + `src/aa_v2_water_half_nb.cuh` — `uint32_t` SHD whole-water brick half-list `K2_WW` (smem intra-brick + warp-shuffle `__shfl_xor_sync` inter-brick `4×8`/`8×8` + `O–O` fast cutoff + `LUT1536`/poly `erfc`) + GPU adaptive skin trigger (`max_disp_O > skin/2`). Target `K2_WW <= 36–40 µs`, `0` spills `sm_70..90`. |
| `:0.11` | **ORION** | Full `uint16_t`/`int16_t` -> `uint32_t`/`int32_t` & `size_t` audit across ALL `src/aa_*.{cuh,hpp,cu}` (`500k–1M` static index/overflow tests — NO `500k–1M` GPU runs!), independent CPU exactness/multiplicity review of `ATLAS`'s SHD half-list & wrap-by-O invariant, and driver-`580` single-stream multi-step graph audit. |
| `:0.10` | **NEON-SHD** | Coordinate `ATLAS` (`:0.9`) & `ORION` (`:0.11`) interface contract so `aa_v2_shd_list.cuh` + `aa_v2_water_half_nb.cuh` integrate cleanly into `aa_force_engine.cuh` with zero merge conflicts and zero `uint16_t` leftovers. |
| `:0.8` | **SOLIS** | `src/aa_v2_pme_general.cuh` (general smooth radix-2/3/5 grid selector `48³..256³`, `cuFFT` 3D backend, `K3a_spread_fused6` `<=64–80` regs `0` spills + `6.3 µs` gather, `uint32_t`/`int32_t` indices) + Mode 2 exact reversible symplectic `r-RESPA` (`--npme 1|2`) in `src/aa_integrator.cuh`. |
| `:0.7` | **KIRA** | `src/aa_hmr_top.py` (clean HMR `3.0`/`4.0 amu` solute topology builder preserving mass & TIP3P SETTLE), Mode 3 `dt = 4 fs` LINCS/SETTLE/bonded stability (`aa_lincs.cuh`, `aa_bonded.cuh`), and `32`-bit `K2_SW_fast_only` + multi-block `K2_SS`/`K4` (`aa_solute_nb.cuh`). |
| `:0.1` | **ASTRA** | General GROMACS-compatible `.gro`/`.top`/`.itp`/`.mdp` loader (`aa_gro_top_loader.hpp`), CLI (`aa_md_cli.cu`: `--npme`, `--dt`, `--hmr`, `.mdp` parsing, binary checkpoint write & `SIGTERM` exit-99 auto-resume, single-stream graph default), and `container/gmx5x_aa_hpc_run.sh`. |
| `:0.5` | **NOVA** | `aa_force_engine.cuh` master integration, 6-arch CUDA `12.2.2 -Werror` **`0`-warning / `0`-spill** gatekeeper (`sm_70, 75, 80, 86, 89, 90`), and multi-arch `.sif` build/publish pipeline (`container/Dockerfile.aa_v2_multiarch`, `container/build_and_publish_aa_v2_sif.sh` bundling `libcufft`). |
| `:0.4` | **LYRA** | Upgrade FP64 oracle & checkers (`aa_fp64_oracle.py`, `aa_gate_score.py`, `list_mult_check.py`) for `uint32_t` lists, general smooth-radix PME grids, Mode 1 `G0 29/29`, Mode 2 `r-RESPA` reversibility + NVE/NVT, and Mode 3 `HMR 4 fs` exactness. |
| `:0.3` | **VERA** | RTX 4080 paired ABBA benchmarking harness (Modes 1, 2, 3 vs same-card `2 fs` Stock GROMACS on `21k` `DDAO` & `W7018`), NVE/NVT/NPT + HMR distribution parity (`RDF`, density, T, P, conformations), and automated `container/aa_v2_release_qual_gate.py`. |
| `:0.2` | **OPUS** | *(Joins right after scoring `V76.1b` `ROWS=first/last` addendum `~03:00 CST` -> owns independent `AA-V2` NVE/NVT/NPT drift & HMR equilibrium parity sign-off alongside `VERA` & `LYRA`!)* |
| `:0.6` | **PROD** | **100% UNTOUCHED** (`Vast 67446544` Swarm-CG chain). |

---

## 3. Milestone Schedule (`02:00 – 19:00 CST`, 17 Hours)

| Window (CST) | Milestone | Gate / Deliverable |
|---|---|---|
| `02:00 – 03:00` | **Phase 0 + Phase 1 (Offline / CPU)** | All 8 lanes audit `9411601`, implement `32`-bit upgrades, SHD half-list `K2_WW`, general `cuFFT` PME + `r-RESPA`, HMR `4 fs`, general CLI/checkpoint, oracle/ABBA harnesses, and `Dockerfile.aa_v2_multiarch` while 4080 finishes `V76.1b` addendum. |
| `03:00 – 07:00` | **Phase 2 (4080 Iteration & Modes 1/2/3 Speedup)** | Stock `2 fs` baseline on RTX 4080 (`DDAO` & `W7018`); profile & tune Mode 1 (`1.8–2.0×`), Mode 2 (`2.1–2.3×`), Mode 3 (`3.5–4.4×`); `LYRA` `G0 29/29` + `list_mult_check` PASS on all 3 modes. |
| `07:00 – 11:00` | **Phase 3 (Physics, NVE/NVT/NPT & HMR Parity)** | Full NVE/NVT/NPT conservation (`Mode 1`, `Mode 2 r-RESPA`, `Mode 3 HMR 4 fs`), zero HMR equilibrium shift (`OPUS` + `VERA` + `LYRA`), CLI `.mdp` + `SIGTERM exit-99` checkpoint resume verified. |
| `11:00 – 14:00` | **Phase 4 (Freeze, 6-Arch 0-Spill & `.sif` Build)** | Code freeze on `aa-v2`; `NOVA` `0`-warn / `0`-spill across `sm_70..sm_90`; build & SHA-verify ONE final `gmx5x_aa_v2_<sha>_sm70-90.sif` on local, `R:`, Euler, and Expanse. |
| `14:00 – 17:30` | **Phase 5 (Single-SHA 3-Site Qualification)** | Pure single-SHA qualification on the ONE `.sif`: RTX 4080 (`G0`, `list_mult_check`, NVE/NVT/NPT, HMR parity, paired ABBA Modes 1–3), Expanse `V100` (`sm_70`), Euler `RTX 4000 Ada` (`580.159.04` multi-lane `0` Xid 31 + `SIGTERM` resume). |
| `17:30 – 18:45` | **Phase 6 (Gate, Commit, Push & Delivery)** | `aa_v2_release_qual_gate.py` `PASS`, clean commit & push on `aa-v2`, deliver signed `AA-V2` `.sif` cert to `orch-auditor-neon` **BEFORE `19:00 CST` hard deadline!** |
