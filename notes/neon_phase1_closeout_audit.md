# Phase-1 Closeout Audit & Phase-2/3 Budget Authorization (`[NEON]`, 2026-12-17 12:51 CST)

## 1. Locked Baseline Matrix — **36/36 PASS**

Audited all six `results/astra_gpu/{v2026.4,v2025.6,main}/{A,B}/baseline.json` receipts:
- **Hardware:** Single unshared `NVIDIA GeForce RTX 4070 Ti SUPER` (`GPU-REDACTED-RTX4070TIS`, driver `595.112.07`, `AMD Ryzen 9 5950X` 32 vCPU, Vast ID `66462082`, label `gmx5x_dev_g1`).
- **Immutability & flags:** `mdp_sha256` matches locked `benchmarks/` snapshots bit-for-bit on all 6 files (`A: 835a997d...`, `B: cd9a4395...`). One shared `prod.tpr` per `(version, system)`. **0** disallowed flags (`-nstlist`, `-noconfout`, `/dev/null`). `.xtc`/`.edr`/`.log` active on all runs.
- **Length & clocks:** A `400,000` steps (`-resetstep 5000`, `40.7–52.5 s`, `16×` XTC periods); B `275,000` steps (`-resetstep 5000`, `41.2–52.1 s`, `27×` XTC periods) — all `≥ 30 s`. Stable P2 clocks: A median `2640 MHz` (`~58 W`, `32%` util), B median `2820–2835 MHz` (`~135 W`, `66%` util).
- **Dual-list outer headers:** A `nstlist=25, rlist=1.317 nm` (`1×1` eff `1.411`); B `nstlist=50, rlist=1.669 nm` (`1×1` eff `1.841`).

### System A (`sc_membrane_1x1_cg`, 5,259 beads, `dt = 20 fs`)
| Version / Series | Median (`ns/day`) | Range (`ns/day`) | Median (`µs/step`) | `5×` Bar (`ns/day`) | `5×` Bar (`µs/step`) |
|---|---:|---|---:|---:|---:|
| **`v2026.4` `stock-primary` (fastest, `-ntomp 6`, GPU bonded, CPU update)** | **16,765.401** | `16534.1–16783.8` | **103.069** | **`≥ 83,827.005`** | **`≤ 20.614`** |
| `v2026.4` `stock-runnerup` (`-ntomp 16`) | 15,672.589 | `15633.2–15760.9` | 110.256 | `≥ 78,362.945` | `≤ 22.051` |
| `v2026.4` `default-primary` | 13,466.630 | `13001.3–13473.9` | 128.317 | `≥ 67,333.150` | `≤ 25.663` |
| `v2026.4` `neutral-primary` (`GMX5X_NEUTRAL_RF=1`) | 16,321.646 | `16104.6–16533.4` | 105.872 | *(−2.6% vs stock)* | — |
| `main` (`05a553da8a`) `stock-primary` (`-ntomp 8`) | 16,191.337 | `16178.1–16242.7` | 106.724 | `≥ 80,956.685` | `≤ 21.345` |
| `v2025.6` (`d8cca27fcb`) `stock-primary` (`-ntomp 8`) | 16,182.498 | `16166.6–16307.3` | 106.782 | `≥ 80,912.490` | `≤ 21.356` |

### System B (`sp2_surf1268_rf`, 67,566 beads, `dt = 20 fs`)
| Version / Series | Median (`ns/day`) | Range (`ns/day`) | Median (`µs/step`) | `5×` Bar (`ns/day`) | `5×` Bar (`µs/step`) |
|---|---:|---|---:|---:|---:|
| **`main` (`05a553da8a`) `stock-primary` (fastest, `-ntomp 16`, GPU both, no graph)** | **11,314.791** | `11292.3–11337.4` | **152.720** | **`≥ 56,573.955`** | **`≤ 30.544`** |
| `v2026.4` `stock-primary` (`-ntomp 16`, GPU both, no graph) | 11,254.125 | `11237.5–11267.2` | 153.544 | `≥ 56,270.625` | `≤ 30.709` |
| `v2025.6` `stock-primary` (`-ntomp 16`, GPU both, graph) | 11,156.905 | `11156.0–11205.5` | 154.882 | `≥ 55,784.525` | `≤ 30.976` |
| `v2026.4` `stock-runnerup` (`-ntomp 16`, graph) | 11,156.481 | `11137.9–11303.1` | 154.888 | `≥ 55,782.405` | `≤ 30.978` |
| `v2026.4` `default-primary` | 9,057.875 | `8949.7–9171.1` | 190.773 | `≥ 45,289.375` | `≤ 38.155` |
| `v2026.4` `neutral-primary` (`GMX5X_NEUTRAL_RF=1`) | 11,114.573 | `11113.7–11139.6` | 155.472 | *(−1.2% vs stock)* | — |

**Reporting rule:** Final `≥ 5×` claim MUST cite **strict fastest-observed stock** (**A `≥ 83,827.005 ns/day` / `≤ 20.614 µs/step`**, **B `≥ 56,573.955 ns/day` / `≤ 30.544 µs/step`**) alongside same-version `v2026.4` (primary release), unpatched `main` (`05a553da8a`), `v2025.6`, and `v2026.4` default.

## 2. Phase-1 Other Gate Receipts
- **`neutral-rf` ablation:** Step-0–25k + `.cpt` parity PASS; Gate-2b twin-run `CONSISTENT` on A (max ratio `1.51`) & B (`1.30`, `rmsd_floor = 1e-6 nm`); timing slightly slower (`−2.6%` A, `−1.2%` B) inside stock `8×8` NBNXM → **confirmed negative ablation**, kept off by default.
- **`verify_equiv.py` parity with acceptance spec:** Confirmed updated with `|⟨T⟩ − T_ref| ≤ 2.0 K` sanity bound and `2.0%` hard cap (`0.3%` floor) on `Bond`/`Angle`/`Improper Dih.`.
- **L3 & fixtures:** `DeviceList` (`src/astra_device_list.{cuh,cu}`) passed `120` synthetic + `3` rejection + `10` real TPR half-list cases (`Ci=1,4,8`, all masks). Real `.cgl` fixtures verified on VM (`build/list/A.cgl` `5e462fb0...`, `B.cgl` `cca10989...`, `qAllZero` checked).
- **L1 & L5:** Opus delivered `src/opus_l1_vs3out_gpu.patch` (`81f67e94`, 13 files, 20k CHOL host test PASS) and `src/opus_nonbonded.cuh` against `CgStep` (`src/astra_step.cuh`).
- **L2/L8/scheduler:** `src/neon_coupling_kernels.cuh` (`Conserved-En.` ordering fixed, ultra-fused B kernel), `src/neon_epoch_scheduler.hpp` (inclusive `0..nsteps`, `nsteps-1` KE, continuations), `src/neon_energy_replay.hpp`, and `src/neon_gpu_parity_bench.cu` all compile with 0 warnings / 0 test failures.

## 3. Vast.ai Budget & Phase-2/3 Continuation Authorization

Live read-only API check at `12:49 CST` (`vastai show user` & `vastai show instances`):
- **Shared account credit:** **`$9.2756`** (`balance: $0`, `autobill_amount: null`).
- **Active `gmx5x_*` instance (1 only):** `66462082` (`gmx5x_dev_g1`, RTX 4070S Ti, 40 GB disk, started `18:01 UTC` / `12:01 CST`), **`$0.20444/hr`** incl. storage (`$4.91/day ≤ $5.00/day`). Elapsed `0.817 h` → **`~$0.167`** rent spent (`<$0.01` egress).
- **Other 4 hands-off production instances:** `$0.47494/hr` total (`[redacted unrelated account instance IDs]`). **NEVER touch.**
- **Combined account burn:** `$0.67939/hr` → **`9.24 h`** until mandatory `$3.00` floor (`~22:04 CST` tonight, or `~21:38 CST` to `$3.30` warning buffer).

**EXPLICIT GO — Phases 2 & 3 on existing lease `66462082` (NO new lease):**
1. **Stay within existing `$1.20` cap first** (`5.87 h` total → until `~17:53 CST`; **`~5.0 h`** remaining after Phase 1's `$0.17`!).
2. **Pre-authorized Phase-4 extension ceiling:** up to **`$1.65` cumulative** (`~8.0 h` total → `~20:00 CST`) if Gate-3 multi-ns validation needs extra time. Tear down immediately once Phase 4 + batch Drive offload finish.
3. **Mandatory stops:** stop/destroy `66462082` (after verifying `label == "gmx5x_dev_g1"`) and alert PI immediately if live shared credit hits **`≤ $3.30`** (buffer above `$3.00` floor) or before exceeding `$5.00/day`. Re-check credit at Phase-2 and Phase-3 closeouts.
4. **Local storage:** **`41 MB`** (`< 200 MB`), `/` **`21 GB` free** (`≥ 15 GB`). `gmx5x-storage` remains stopped until the single pre-teardown batch Drive offload.
