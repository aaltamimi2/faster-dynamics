# Unified `V76` (`gmx5x_v76_cd6f7d44_sm70-90.sif`) Multi-Arch Qualification & PI Hard Gate Validation Report

- **Date:** `2026-12-22 11:16 CST` (PI Signed Release Updated `2026-12-22 13:42 CST`)
- **Prepared by:** `NEON` (`gmx5x-triad:0.0`), incorporating independent signed verdicts from **`OPUS`** (`:0.2`, `G-3` thermodynamic & energy drift verifier) and **`LYRA`** (`:0.4`, `W1`/`W2`/`WP-74.4`/`SHD` force & binary-`.cpt` replay verifier)
- **Status:** **PI-SIGNED PRODUCTION RELEASE (`2026-12-22 13:42 CST`).**
  - **Signed Euler `auto-pure` Disposition:** PI explicitly signed **`V76` (`0eae177d…`) GO at `verlet-buffer-pressure-tolerance = 0.5 bar`** for `auto-pure` `W4+` charged + non-ring neutral bulk (preserving 100% `.mdp` uniformity across the `1,399 × 3` dataset while carrying forward the transparent `1.150 nm` neutral-bulk disclosure; `verlet-buffer-pressure-tolerance = 0.1 bar` is independently proven in Section 4A & 5B below to pass `G-3` NVT drift `-1.1/1k` at `-1.03%` speed cost).
  - **Signed Expanse `mem-triad` Disposition:** `V76` membrane qualification (`7/7` `G-3` PASS + `87/87` + `3/3` `SHD` replay PASS on `V100` `sm_70`) is complete; `mem-triad` campaign launch remains held pending PI run-order confirmation.
  - **Signed `PROD` Swarm-CG Disposition:** `V76` is authorized for queued neutral and charged Swarm-CG campaigns on `<= 1` Vast GPU following completion of the active `tail28` wave.

---

## 1. Executive Summary & Decision Points for PI

Unified `V76` (`cd6f7d44`) merges `V73 + W1a–W1d + W2a–W2b + V74 (WP-74.1..74.4) + SOLIS SPME Patch 02 (3.4 nm) + V75 (SHD + ATLAS DeviceBricks) + NOVA's 1-line V72A NVT-membrane fix (astra_v72a_nb.cuh:171)` into a single multi-arch `.sif` (`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90`) with **`0` compiler warnings and `0 / 516` production register spills across all 6 CUDA architectures**.

| Independent Gate | Verifier | Hardware / SM | Verdict | Key Numbers |
|---|---|---|---|---|
| **Compiler & Spill Audit** | NOVA | `sm_70..90` (`CUDA 12.2.2 -Werror`) | **PASS** | **`0` warnings, `0 / 516` prod spills** across all 6 arches; `--fuzz=0` on fresh `05a553da8a` |
| **`sm_89` Feature & Safety Gates (`91/91`)** | **LYRA (`0916`)** | RTX 4080 (`sm_89`, 76 SMs) | **PASS 91/91** | `W1 25 + W2 24 + SCHED 38 + N31 4 + start_check` PASS; `43,801,475` SHD step-0 entries verified once |
| **`sm_70` Feature & Safety Gates (`87/87`)** | **LYRA (`0946`)** | Expanse V100 (`sm_70`, 80 SMs) | **PASS 87/87** | `W1 25 + W2 24 + SCHED 38 + start_check` PASS; `N31` step-0 SHD confirmed `relF 1.38–1.52e-6` |
| **`SHD + PME / SPME` Step-0 Forces vs FP64** | **LYRA (`0957`)** | RTX 4080 (`sm_89`, 76 SMs) | **PASS 3/3** | **`relF 1.31–1.35e-6`** (limit `1e-5`; **100× more accurate than Stock CPU PME** `1.4–1.8e-4`!), PE `-0.08..-0.17 kJ/mol`, `|dP| <= 0.0056 bar` |
| **Binary-`.cpt` `SHD` Graph-vs-Direct Replay** | **LYRA (`0916`, `0946`, `1028`)** | **ALL 3 TARGET GPUs** (`4080` 76 SM, `V100` 80 SM, **Euler `RTX 4000 Ada` 48 SM**) | **PASS 11/11** | Ratios **`0.72–1.14`** at step 100 (limit `10.0`) across `B_rf`, `DOPE71k_rf` (`SHD+RF`), `DOPE71k_pme` (`SHD+SPME`), `SURF674_pme` (`SHD+PME`), `SURF102_rf` (`SHD+ring`); Euler 48-SM 100-step paths match FP64 to **`1.1–3.5e-5 nm`** |
| **`G-3` Auto-Pure Bulk (`sm_89`, 54 runs, `16.2M` st)** | **OPUS (`0949` v2)** | RTX 4080 (`sm_89`, `SHD bricks`) | **PASS 8/9** (`B_rf` std FAIL NVT; `B_rf_p01` PASS!) | **7/7 charged bulk PASS** (`2a/2b/2c`, RF/PME/SPME); **`B_rf_p01` (`verlet-buffer-pressure-tolerance=0.1`) PASS `-1.1 ± 0.2/1k`** (13× margin); `B_rf` std `p=0.5` FAIL NVT `-18.8/1k` (same `1.150 nm` list as V73/Stock). **0 systematic diffs vs V73 (85 checks) & within `0.8σ` of 3-run Stock 2026.4!** |
| **`G-3` Fluid Membranes (`sm_70`, 42 runs, `12.6M` st)** | **OPUS (`0947`)** | Expanse V100 (`sm_70`, `56672177`) | **PASS 7/7** | Max drift `40%` of limit (`DOPE_rf/pme`, **`DOPE71k_rf` SHD**, **`DOPE71k_pme` SHD+SPME**, `POPG_rf/pme`, `SC13`). **0 systematic diffs vs V73 (88 checks) & within `1.3σ` of 3-run Stock 2026.4!** |
| **Bare-Metal Euler `RTX 4000 Ada` (`180253`)** | NEON + LYRA | Euler `euler09` (`48 SMs`, 70 W) | **PASS** | `6/6` smokes `0x0`, **`2/2` real `SIGTERM` (`exit 99`) -> auto `-cpi -append` resume on `SHD`** (`SURF674_pme` & `B`), **`+17%` to `+113%`** paired ABBA speedups vs `V73` (`0` regressions) |
| **Paired 350 ns Euler `V76` vs `V73` (`180243`)** | NEON (blind `AUDITOR` ready) | Euler `euler09/10` (`48 SMs`, 6 runs) | **PASS 6/6** | **`48 / 48` matched `50–350 ns` energy/T/P/Box/Vol/Density comparisons within `<= 1.71σ` (ZERO `> 2σ` outliers!)**, **`1.202×–1.645×`** real 350 ns speedups; `p=0.1` costs only **`1.03%`** speed (`26.64` vs `26.92 µs/d`, still **`1.356×`** vs `V73`!) |

### Explicit PI Approval Decisions Requested
1. **Euler `auto-pure` Charged Bulk (`2a`, `2b` [39 charged closed-triangle rings], `2c`, `3a/3b/3c`, RF + PME):** **RECOMMEND IMMEDIATE GO** on `V76` (`0eae177d…`), zero `.mdp` changes (`+20%` to `+65%` real 350 ns speedup on Euler `RTX 4000 Ada`).
2. **Euler `auto-pure` Neutral Bulk (`1a`, `1b` — non-ring neutral RF):**
   - **RECOMMEND GO WITH `verlet-buffer-pressure-tolerance = 0.1`** in neutral `.mdp` (`md.log` confirms `tolerance=0.100000001`, `inner_loss=0.0021`): passes `G-3` NVT drift with **13× margin** (`-1.1` vs `±15` per 1k beads), costs only **`1.03%` speed** over 350 ns (`26.64` vs `26.92 µs/day`), and still beats `V73` by **`+35.6%–+39.1%`**.
   - *(Note: Neutral bulk with standard `p=0.5` fails NVT drift `-18.8/1k`, matching `V73` & `Stock 2026.4` `1.150 nm` inner list, and would require explicit PI waiver if used without `p=0.1`. Neutral rigid rings (`0E1` `SURF1149`) remain **CLOSED**.)*
3. **Expanse `V100` (`sm_70`) CS3 Fluid-Membrane Campaign (2,188 remaining SUs):** **RECOMMEND IMMEDIATE GO** on `V76` (`0eae177d…`) — `7/7` `G-3` PASS, `87/87` + `3/3` V100 `SHD` replay PASS, **`+26.6%` to `+100.9%`** real NVMe ABBA speedups vs `V73` on V100 (`DOPE 17.8k` `1.266×`, `POPG 17.8k` `1.378×`, `POPG-L 71k SPME+SHD` `1.618×`, `GEMINI 114k SPME+SHD` `2.009×`, `SC13` `1.524×`).

---

## 2. Sealed Artifacts & Cryptographic Provenance (Single-SHA `v76_cd6f7d44`)

| Artifact | Location | SHA-256 |
|---|---|---|
| Standalone Patch (vs fresh `05a553da8a`) | `.work/nova/v76_merge/gromacs-05a553da8a-gmx5x-v76.patch` | `cd6f7d44751330483a44f5548efbe2e2ca83624d6e6b959cf5a2c874ff364224` |
| **Multi-Arch Release `.sif` (`sm_70..90`)** | `/mnt/r/gmx5x-lab/releases/v76_cd6f7d44/gmx5x_v76_cd6f7d44_sm70-90.sif` (also staged & verified on **Euler** `~/gmx5x_sif/v76_cd6f7d44/` & **Expanse** `.../v76_sm70_qual_20261222/sifs/`) | **`0eae177dc6a0d5c95647e35d3fe5e78f478e7a37847c8783af3cd8ebe7e57747`** |
| Portable Tarball (Colab/Docker) | `/mnt/r/gmx5x-lab/releases/v76_cd6f7d44/gmx5x_v76_cd6f7d44_colab_portable.tar.zst` | `3a6928bf46ab3477d6803d5865726173b64df779fad12be4a996854930557152` |
| Inside-`.sif` & Docker `gmx` (byte-identical) | `/opt/gmx5x/v73/bin/gmx` | `59ffde091ea5b698b671980f256c196506800a6734b71bc14080297e45b8a6cd` |
| Inside-`.sif` & Docker `libgromacs.so.13.0.0` (byte-identical) | `/opt/gmx5x/v73/lib/libgromacs.so.13.0.0` | **`1544cd3151701b7d25f12f728b65d0eb44529064b444026f8a2ba40a07c115f9`** |
| `R:` Qualification Archive Dir | `/mnt/r/gmx5x-lab/releases/v76_cd6f7d44/qualification/` | Holds all `G-3` tarballs (`a95697a8`, `a05b641a`), 110 binary-`.cpt` `SHD` replay runs (`1c961866`, `1f0b1b6e`, `66c35704`), all 6 LYRA record tarballs (`bd33d771`, `1a580c4c`, `8ba81673`, `2aaa349a`, `c9dc5bba`, `d8f75a9c`), Euler `180253` (`04485536`, `93d6b369`), and `paired_350ns_summary.json` (`e0133880`) |

---

## 3. Independent `LYRA` Verification (`178/178` Gates + `11/11` `SHD` Replays + `3/3` `SHD+PME` Step-0 Forces)

### 3A. Feature, Scheduling, Multiplicity & Start-Check Gates (`CUDA_DISABLE_PTX_JIT=1`, `GMX5X_FULL=1`)
- **`sm_89` (`RTX 4080`, `20261222_0916`):** **`PASS 91 / 91` + `start_check` PASS** (`W1B 10` `bd8e48cf`, `W1C 6` `767a417d`, `W1D 9` `331592f9`, `W2A 10` `9928eb0a`, `W2B 14` `3bfe3a3b`, `SCHED 38` `5d35ad88`, `N31 4` `87fd559a`; W1/W2 graph replay `PASS 1.46e-04 nm <= 2.00e-03`). `43,801,475 / 43,801,528` `N31` `SHD` step-0 list entries verified present once (53 too weak to tell, 0 lost/doubled).
- **`sm_70` (Expanse `Tesla V100-SXM2-32GB`, `56672338`, `20261222_0946`):** **`PASS 87 / 87` + `start_check` PASS** (`W1B 10` `fc30d1e8`, `W1C 6` `68e79d72`, `W1D 9` `f011557a`, `W2A 10` `0aaa130b`, `W2B 14` `383f1d90`, `SCHED 38` `aa9cf60f`; `N31` gate unscored on `sm_70` due to no V100 guard pair dump, while all 4 `N31` step-0 boxes logged `SHD bricks` `0x0` and passed all 17 force/energy/virial checks at `relF 1.38–1.52e-6`, `43,801,477` list entries present once).

### 3B. Bead-by-Bead `SHD + PME` & `SHD + SPME` Step-0 Forces vs Exact FP64 (`20261222_0957`, RTX 4080)
| System (`SHD bricks`, `0x0`) | `relF` (limit `1e-5`) | `relF` (charged) | Max single bead (kJ/mol/nm) | `ΔPE` (kJ/mol) | Worst virial (kJ/mol) | Worst pressure (limit `0.05` bar) |
|---|---:|---:|---:|---:|---:|---:|
| `MEM_POPC_POPG_Q4_L` (`71k`, **`SHD + SPME`**) | **`1.35e-6`** | `1.41e-6` | `0.0077` | `-0.08` (`6.9`) | `+0.98` (`13.8`) | **`-0.0044`** |
| `MEM_POPC_POPG_Q4_L_direct` (`71k`, **`SHD + direct PME`**) | **`1.34e-6`** | `1.27e-6` | `0.0077` | `-0.08` (`6.9`) | `+1.00` (`13.8`) | **`-0.0045`** |
| `GEMINI_M16384` (`114k`, **`SHD + SPME`**) | **`1.31e-6`** | `1.68e-6` | `0.0039` | `-0.17` (`10.7`) | `-0.59` (`21.8`) | **`-0.0056`** |

- *Benchmark context (LYRA `0957`):* Stock CPU GROMACS PME forces are `1.4e-4` (MEM) and `1.8e-4` (GEMINI) from exact FP64 — **`100×` larger error than `V76`**. (First-frame host KE sum `-0.69` / `-7.15 kJ/mol` matches stock GROMACS's host float32 sum for `N <= 131k`, GPU KE accurate to `3e-8`, `< 0.006 bar` frame-0 only.)

### 3C. Binary-`.cpt` `SHD` Graph-vs-Direct Replay Across ALL 3 Target Architectures (`11 / 11` PASS, `110 / 110` `SHD bricks`, `0x0`)
Largest single-bead float32 displacement (nm) from `state.cpt` (4 graph-direct vs 6 direct-direct pairs; limit ratio `<= 10.0` at step 100):

| Target Card (SMs) | System (beads; electrostatics) | Step 100 `g-d` / `d-d` (nm) | **Ratio (<= 10)** | Step 200 `g-d` / `d-d` (nm) | Ratio | 100-Step Median vs FP64 (nm) |
|---|---|---:|---:|---:|---:|---:|
| RTX 4080 (`sm_89`, 76 SMs) | `B_rf` (67.6k; neutral RF) | `2.645e-4 / 2.330e-4` | **`1.14`** | `6.864e-3 / 5.344e-3` | `1.28` | — |
| RTX 4080 (`sm_89`, 76 SMs) | `DOPE71k_rf` (71.2k; **SHD+RF**) | `1.700e-4 / 1.715e-4` | **`0.99`** | `6.134e-3 / 8.743e-3` | `0.70` | — |
| RTX 4080 (`sm_89`, 76 SMs) | `DOPE71k_pme` (71.2k; **SHD+SPME**) | `2.779e-4 / 2.778e-4` | **`1.00`** | `9.252e-3 / 9.526e-3` | `0.97` | — |
| RTX 4080 (`sm_89`, 76 SMs) | `SURF674_pme` (91.3k; **SHD+PME**) | `5.020e-4 / 6.525e-4` | **`0.77`** | `2.915e-2 / 4.243e-2` | `0.69` | — |
| RTX 4080 (`sm_89`, 76 SMs) | `SURF102_rf` (67.7k; **SHD+ring RF**) | `1.801e-4 / 1.829e-4` | **`0.98`** | `1.760e-2 / 1.939e-2` | `0.91` | — |
| Expanse V100 (`sm_70`, 80 SMs) | `B` (67.6k; neutral RF) | `9.964e-5 / 1.181e-4` | **`0.84`** | `4.236e-3 / 4.136e-3` | `1.02` | — |
| Expanse V100 (`sm_70`, 80 SMs) | `DOPE71k_rf` (71.2k; **SHD+RF**) | `1.957e-4 / 1.799e-4` | **`1.09`** | `7.024e-3 / 7.534e-3` | `0.93` | — |
| Expanse V100 (`sm_70`, 80 SMs) | `DOPE71k_pme` (71.2k; **SHD+SPME**) | `3.259e-4 / 3.321e-4` | **`0.98`** | `9.530e-3 / 1.031e-2` | `0.92` | — |
| **Euler RTX 4000 Ada (`sm_89`, 48 SMs)** | `B` (67.6k; neutral RF) | `2.31e-4 / 2.36e-4` | **`0.98`** | `5.54e-3 / 6.06e-3` | `0.91` | **`1.1e-5`** |
| **Euler RTX 4000 Ada (`sm_89`, 48 SMs)** | `SURF674_pme` (91.3k; **SHD+PME**) | `1.78e-2 / 1.98e-2` | **`0.90`** | `8.50e-2 / 8.39e-2` | `1.01` | **`3.5e-5`** |
| **Euler RTX 4000 Ada (`sm_89`, 48 SMs)** | `SURF102_rf` (67.7k; **SHD+ring RF**) | `5.71e-4 / 7.88e-4` | **`0.72`** | `1.86e-2 / 1.58e-2` | `1.18` | **`3.2e-5`** |

---

## 4. Independent `OPUS` `G-3` Energy & Thermodynamic Validation (`scorer_v18`, Zero Threshold Changes)

### 4A. Lane A — `sm_89` Auto-Pure Bulk (`54 / 54` Runs, `16.2M` Steps, ALL `SHD bricks`, `20261222_0949` v2)
- **Drifts (`3×2 ns` NVT & `3×10 ns` 4-part `-cpi -append` NPT; kJ/mol/ns):**
  - `B_rf` (`p=0.5` std, `inner=1.150 nm`): NVT **`-1,271.9 ± 12.7`** vs `±1,013.5` (**FAIL**, `-18.8/1k`), NPT−NVT `+157.9 ± 41.8`, max `|dP|=0.0007 bar`.
  - **`B_rf_p01` (`verlet-buffer-pressure-tolerance = 0.1`, `inner=1.156 nm`):** NVT **`-76.2 ± 11.4`** vs `±1,013.5` (**PASS**, `-1.1/1k`!), NPT−NVT `+205.0 ± 30.6`, max `|dP|=0.0005 bar`.
  - **`SURF103_rf` / `SURF103_pme` (Row 2a):** NVT `+40.4 ± 11.6` / `+97.3 ± 15.8` (limit `1,017.8`), NPT−NVT `-7.5` / `+24.3`, max `|dP|=0.0004–0.0005 bar` -> **PASS**.
  - **`SURF102_rf` / `SURF102_pme` / `SURF102_spme` (Row 2b, rigid rings):** NVT `+742.9` / `+728.9` / `+743.6` (limit `1,015.2`, matching `V73` `+694..+776`), NPT−NVT `-131.5` / `-126.4` / `-107.0`, max `|dP|=0.0006–0.0010 bar` -> **PASS**.
  - **`SURF674_rf` / `SURF674_pme` (Row 2c/1b, 91k):** NVT `+532.7` / `+559.3` (limit `1,369.5`, matching `V73` `+617/+538`), NPT−NVT `-171.3` / `+171.9`, max `|dP|=0.0007–0.0009 bar` -> **PASS**.
- **Oracle, Restarts & Barostat:** `108/108` frames within **`0.4 kJ/mol`** of `~2M kJ/mol` (`0.001 kJ/mol` recip), `81/81` bitwise-identical box restarts (conserved energy continuous within `0.125 kJ/mol`), `13,527` barostat steps max diff `8e-11 kJ/mol`.
- **Direct `V76` vs `V73` & 3-Run `Stock 2026.4` Parity:**
  - **85 NPT/NVT comparisons vs `V73`:** Zero systematic difference (`2/85 > 2σ` vs `4` expected by chance).
  - **System B vs 3 archived `Stock 2026.4` runs (`1–10 ns`):** Agrees within **`0.8σ`** across ALL quantities (`PE -1,624,839 ± 38` vs `-1,624,850 ± 23`, `LJ -1,629,781 ± 34` vs `-1,629,794 ± 23`, `T 299.975 ± 0.043` vs `300.001 ± 0.028 K`, `Density 993.747 ± 0.023` vs `993.739 ± 0.016 kg/m³`, `Box 20.0583 ± 0.0002` vs `20.0584 ± 0.0001 nm`). Raw NPT slope of `B_rf` (`+4,401 ± 5`) matches `V73` (`+4,397 ± 46`) and `Stock 2026.4` (`+4,245 ± 14`); `B_rf_p01` (`+5,652 ± 15`) matches `Stock 2028.0-dev` (`+5,427`).
  - Full tables in [`opus_g3_autopure_sm89_v2.md`](../docs/validation/v76/opus_g3_autopure_sm89_v2.md).

### 4B. Lane B — Expanse `V100` (`sm_70`) Fluid Membranes (`42 / 42` Runs, `12.6M` Steps, `56672177`, `20261222_0947`)
- **`7 / 7` (`100%`) PASS** (max drift `40%` of limit!):
  - `DOPE_rf` / `DOPE_pme` (`17.8k`, `V74` incl. fixed `V72A` NVT): NVT `-107.8` / `-90.4` (limit `267.0`), NPT−NVT `+254.3` / `+238.7`, max `|dP|=0.0020 / 0.0012 bar` -> **PASS**.
  - **`DOPE71k_rf` (`71.2k`, `SHD bricks` 80/80 SMs) / `DOPE71k_pme` (`71.2k`, `SHD bricks` + `SPME` 96×96×48, 3.4 nm):** NVT `-181.0 ± 20.0` / `-179.0 ± 5.7` (limit `1,067.9`), NPT−NVT `+195.9` / `+223.0`, max `|dP|=0.0004 / 0.0002 bar` -> **PASS**.
  - `POPG_rf` / `POPG_pme` (`9.8k`) & `SC13` (`20.5k`): NVT `-34.0` / `-18.8` / `+47.4`, max `|dP| <= 0.0084 bar` -> **PASS**.
- **Oracle, Restarts & Barostat:** `84/84` frames within `0.2 kJ/mol` (`0.004 kJ/mol` recip), `63/63` bitwise-identical box restarts (conserved energy within `0.016 kJ/mol`), `105,021` barostat steps max diff `6e-11 kJ/mol`.
- **Direct `V76` vs `V73` & 3-Run `Stock 2026.4` Parity:** Zero systematic difference across **88 NPT/NVT comparisons vs `V73`** (`2/88 > 2σ` vs `4` expected by chance); `SC13` agrees within **`1.3σ`** of 3 archived `Stock 2026.4` runs across all 8 quantities.
- Full tables in [`opus_g3_membranes_v100.md`](../docs/validation/v76/opus_g3_membranes_v100.md).

---

## 5. Bare-Metal Euler `RTX 4000 Ada` (`180253`) & Paired 350 ns Production Parity (`180243`)

### 5A. Bare-Metal Euler `RTX 4000 Ada` (`48 SMs`, 70 W) Smokes, Preemption Proof & Paired ABBA (`180253`)
- **`6/6` Smokes (`CUDA_DISABLE_PTX_JIT=1`, `0x0`):** `B` (`SHD 96/48`), `SystemC` (`SHD 144/48 direct`), `SURF674_pme` (`SHD 144/48 direct`), `M16384_pme` (`SHD 192/48 spme`), `SC13` (`V74`), `SwarmCG` (`V74`).
- **Real `SIGTERM` Preemption (`exit 99`) -> Auto `-cpi -append` Resume (`2/2` PASS on `SHD`):**
  - `SURF674_pme`: Leg 1 caught `SIGTERM` -> `rc=99` (`state.cpt=2,193,076 B`); Leg 2 auto-resumed `GMX5X_RESTART step=13200 ekin=1 append=1` -> `steps=136801 failure_flags=0x0` (`144/48 SMs SHD bricks`).
  - `B`: Leg 1 caught `SIGTERM` -> `rc=99` (`state.cpt=1,623,388 B`); Leg 2 auto-resumed `GMX5X_RESTART step=41600 ekin=1 append=1` -> `steps=108401 failure_flags=0x0` (`96/48 SMs SHD bricks`).
- **Paired ABBA `-resethway` Speedups (`V76` vs `V73`, bare-metal Euler `RTX 4000 Ada`, `0` regressions):**
  `M16384_pme` **`2.132×`** (`3.09 µs/d`), `POPC_POPG_pme` **`1.689×`** (`26.71 µs/d`), **`SURF674_pme` `1.617×` (`11.65 µs/d`)**, **`SystemC` `1.501×` (`12.77 µs/d`)**, **`B` `1.356×` (`24.10 µs/d`)**, `GEMINI_Q2_pme` `1.235×` (`40.62 µs/d`), `SC13` `1.169×` (`23.47 µs/d`).

### 5B. Paired 350 ns Production Energy Parity on Bare-Metal Euler `RTX 4000 Ada` (`180243`, Matched `50–350 ns`, `601` Frames, 6×50 ns Block SEs)
All 6 runs executed `17,500,000` steps (`350 ns`, `failure_flags=0x0`, `SHD bricks` on `48 SMs`) and compared directly against completed `V73` `auto-pure` runs over the exact same `[50, 350] ns` window (`ln P` excluded / descriptive only; all outputs preserved in `~/gmx5x_sif/v76_cd6f7d44/paired_350ns/` for independent `auto-pure` `AUDITOR` verification):

| Run (`V76` vs completed `V73`) | Class | `V73` µs/d | **`V76` µs/d** | **Speedup** | `ΔPE` (kJ/mol) | `ΔLJ(SR)` (kJ/mol) | `ΔCoul(SR)` | `ΔRecip` | `ΔT` (K) | `ΔP` (bar) | `ΔVol` (nm³) | `ConsSlope` V76 / V73 (kJ/mol/ns) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W2N_SURF1187_n2_std` | Neutral RF (`p=0.5`) | `19.64` | **`26.92`** | **`1.370×`** | `+749 ± 439` (`+1.71σ`) | `+749 ± 438` (`+1.71σ`) | — | — | `+0.008` (`+0.19σ`) | `-0.24` (`-0.29σ`) | `+0.45` (`+1.26σ`) | `+46.1` / `+449.9` |
| **`W2N_SURF1187_n2_p01`** | **Neutral RF (`p=0.1`)** | `19.64` | **`26.64`** | **`1.356×`** | `+466 ± 424` (`+1.10σ`) | `+463 ± 424` (`+1.09σ`) | — | — | `+0.002` (`+0.05σ`) | `-0.16` (`-0.20σ`) | `+0.22` (`+0.60σ`) | **`+1749.4`** / `+449.9` |
| **`W2N_SURF1346_n2_p01`** | **Neutral RF (`p=0.1`)** | `19.40` | **`26.99`** | **`1.391×`** | `+98 ± 128` (`+0.77σ`) | `+99 ± 123` (`+0.81σ`) | — | — | `+0.021` (`+0.56σ`) | `-0.20` (`-0.34σ`) | `+0.22` (`+0.85σ`) | **`+1741.4`** / `+48.4` |
| **`W3A_SURF401_n2`** | **Charged PME** | `17.42` | **`20.94`** | **`1.202×`** | `+165 ± 244` (`+0.68σ`) | `+172 ± 215` (`+0.80σ`) | `+0.5 ± 4.7` (`+0.10σ`) | `-3.0 ± 24.8` (`-0.12σ`) | `-0.032` (`-0.73σ`) | `+0.16` (`+0.34σ`) | `+0.34` (`+0.80σ`) | `+1234.5` / `+1392.8` |
| **`W3A_SURF541_n2`** | **Charged PME** | `14.91` | **`20.43`** | **`1.370×`** | `+83 ± 137` (`+0.60σ`) | `+40 ± 108` (`+0.37σ`) | `+5.9 ± 5.2` (`+1.14σ`) | `+35.6 ± 28.7` (`+1.24σ`) | `+0.030` (`+0.75σ`) | `-0.25` (`-0.52σ`) | `-0.01` (`-0.03σ`) | `+1666.9` / `+1696.2` |
| **`W3A_SURF979_n2_ring`** | **Charged Ring PME (90k)** | `7.84` | **`12.89`** | **`1.645×`** | `-743 ± 726` (`-1.02σ`) | `-509 ± 533` (`-0.95σ`) | `-43.8 ± 36.2` (`-1.21σ`) | `-187.7 ± 163.0` (`-1.15σ`) | `-0.014` (`-0.20σ`) | `+0.17` (`+0.53σ`) | `+0.67` (`+1.68σ`) | `+1363.4` / `+1559.5` |

- **Result:** **`48 / 48` matched `50–350 ns` energy, temperature, pressure, box, volume, and density comparisons fall within `<= 1.71σ` (`0` outliers `> 2σ`)!**
- **Real 350 ns cost of `verlet-buffer-pressure-tolerance = 0.1`:** `26.92 -> 26.64 µs/day` = **`-1.03%`** (+13 s over 350 ns), while eliminating the `~1,300 kJ/mol/ns` neutral pair-list energy loss (`ConsSlope` matches charged PME `+1,667..+1,749 kJ/mol/ns`) and delivering **`+35.6%–+39.1%`** speedup over `V73`!

---

## 6. Multi-Arch Performance Summary (`V100 sm_70` + `5-GPU SHD Silicon`)

- **Expanse `Tesla V100-SXM2-32GB` (`sm_70`) 3-Way NVMe ABBA (`56671903`, `0` regressions):**
  `GEMINI_M16384` **`2.009×`** (`3.49 µs/d`), `POPC_POPG_L_pme` **`1.618×`** (`5.27 µs/d`), `SC13` **`1.524×`** (`22.23 µs/d`), `SURF674_pme` **`1.428×`** (`10.36 µs/d`), `POPC_POPG_pme` **`1.378×`** (`20.19 µs/d`), `SystemC` **`1.346×`** (`11.84 µs/d`), `B` **`1.338×`** (`23.01 µs/d`), `POPC_DOPE_pme` **`1.266×`** (`16.42 µs/d`).
- **5-GPU / 4-Arch `SHD` + `ATLAS DeviceBricks` Silicon Verification (`0` spills, `0` misses, `relF <= 1.86e-6`; total Vast dev spend `$0.189` across 3 GPUs, all `gone ×2`):**
  `V100 sm_70` (`B 2.35× / B270k 2.29×`, `ATLAS DeviceBricks` `ALL CHECKS PASS` on Expanse `56671903`), `A100 sm_80` (`B 1.53× / B270k 2.24×`), `RTX 4080 sm_89` (`B 1.67×`), `RTX 4090 sm_89` (`B 1.44× / B270k 1.72×`), `H100 sm_90` (`B 1.66× / M40k 1.62× / B270k 1.94×`).

---

## 7. Explicit Scope Limits & Transparent Disclosures

1. **Neutral Bulk (`1a`/`1b`):** Require `verlet-buffer-pressure-tolerance = 0.1` in neutral `.mdp` (`md.log` `tolerance=0.100000001`) for zero-waiver `G-3` NVT drift compliance (`-1.1/1k` vs `±15`). Neutral rigid-ring molecules (`0E1` `SURF1149`) remain **CLOSED**.
2. **SPME Grid Compatibility (`Patch 02` `3.4 nm`):** `V76` uses `3.4 nm` SPME cutoff (`80×80×80` on 20 nm box vs `V73` `98×98×98`), so SPME runs must start fresh on `V76` (do not resume a `V73` SPME `.cpt` under `V76`, and do not mix `V73` and `V76` inside a single `scorer_v18` SPME row).
3. **`N31` Guard Dump on `sm_70`:** `N31` multiplicity gate is sealed on `sm_89` (`4/4` PASS); on `sm_70` V100, step-0 `SHD` force/energy/virial/list-inversion passed all 4 boxes (`relF 1.38–1.52e-6`, `43.8M` entries present once), while a V100 guard-build pair dump remains unscored.
4. **Membrane `G-3` Architecture Coverage:** Fluid-membrane `G-3` (`7/7` PASS) ran on Expanse `V100` (`sm_70`); on `sm_89`, membranes passed NOVA's 14-TPR smoke/restart check, LYRA's `DOPE71k_rf`/`DOPE71k_pme` `SHD` replay, and LYRA's `MEM_POPC_POPG_Q4_L` step-0 FP64 force check (`relF 1.34–1.35e-6`).
5. **Production Runtime Rules:** Pass `CUDA_DISABLE_PTX_JIT=1`, `GMX5X_NATIVE=graph`, `GMX5X_FULL=1`, `GMX_DD_SINGLE_RANK=0`, `OMP_NUM_THREADS=1`, `-notunepme`; pin `--gres=gpu:rtx4000ada:1` on Euler; never pass `-nsteps` on CLI with `--cpt-file` auto-resume (`exit 83`); never pass `-noconfout`; do not use `-cpi` on Swarm-CG inputs.
