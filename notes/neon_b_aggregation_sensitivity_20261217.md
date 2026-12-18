# [NEON] System B (`sp2_surf1268_rf`) Micelle-Coalescence Sensitivity & Statistical Analysis

**Date:** 2026-12-17 `16:45 CST` (updated with confirmed `stock-outer` & `native48` 20 ns structure scoring) | **Author:** NEON (`0.0`) | **Source:** Local `results/astra_gpu/main/B/{structure,thermo,struct}_*.json` (**18/18** 20 ns trajectories scored: `3` unmodified stock + `15` native; **zero threshold changes**, **all runs disclosed**, `native48` vs `stock-port` B20 `FAIL` retained on the record).

## 1. Executive Summary

- The initial equilibrated `prod.gro` (`217` `SURF1268` surfactants in `20.06³ nm`) contains exactly **two** micelles of sizes `146` and `71`, giving `N_agg_w = (146² + 71²) / 217 = 121.4608`. A **single irreversible fusion event** (`146 + 71 → 217`) jumps `N_agg_w` by `+95.5392` (`+78.7%`) and lowers `LJ (SR)` by **`~−408 kJ/mol`** (exothermic hydrophobic surface-area reduction; observed `ΔLJ / f_mer` = `−438.1`, `−385.6`, `−399.2 kJ/mol` across the 3 merged runs).
- Because the single `stock-port` 20 ns trajectory happened not to fuse (`tail06_N_agg_w = 121.461`, `stock_se = 0.00`), the unchanged `25%` fixed cap (`0.25 × 121.46 = 30.365`) triggers whenever a single fusion occurs in the first **`68.2%`** of a run (`f_mer > 30.365 / 95.539 = 0.318`, i.e., `t_merge < 13.6 ns` in 20 ns or `< 34.1 ns` in 50 ns).
- **In `V70` (`native48`),** all three failures vs `stock-port` (`tail06_N_agg_w = 156.447`, `tail07_N_agg_w = 156.460`, `rdf_com_r2_rel_l2 = 6.43%`) are **100% collinear consequences of one contiguous irreversible `2 → 1` merger** at **`t = 12.8–20.0 ns`** (`37/101` contiguous one-core frames, `f_mer = 0.366`, `neff = 3.31`, `abs_delta = 34.99 = 1.37 σ` vs `candidate_se = 25.45`). Every short-range/local metric **passes**: `rdf_first_peak_shift_nm = 0.000 nm`, `rdf_tail_rel_rmse = 0.95%`, `rdf_surf_rel_rmse = 1.97%`, `rdf_com_rge030_rel_rmse = 3.45%` (all `≤ 5%`), `T = 300.046 K`, `P = +0.557 bar`, `V = 8070.48 nm³`, conserved drift `+0.08257` (`PASS`).
- **CONFIRMED in unmodified stock GROMACS `stock-outer` (`GMX_DISABLE_DYNAMICPRUNING=1`, 20 ns):** Based on `ΔLJ = −242.9 kJ/mol` and `LJ neff = 11.9` (`SE = 92.9` vs `stock-port` `25.8 / 54.2`, `stock-twin` `40.0 / 42.2`), we predicted `f_mer ≈ 0.62` (`tail06 ≈ 180`) in unmodified stock. Direct scoring of `struct_stock-outer_20ns.json` (`27,469 B`, `16:43:27 CST`) **confirmed** an even earlier, stronger contiguous irreversible merger at **`t = 9.0–20.0 ns`** (`56/101` contiguous one-core frames, `f_mer = 0.554`, `tail06 = tail07 = 174.433`, `ΔLJ / f_mer = −438.1 kJ/mol`). Both merged runs share identical post-merger packing peaks (`g_surf` first peak `48.87 @ 0.47 nm` in `stock-outer` vs `48.89 @ 0.47 nm` in `native48`; `g_tail` `151.13` vs `150.77 @ 0.49 nm`).
- **Exact block-diagonal pairwise matrix (§3):** Under `neon_struct_metrics.py compare --system B` (unchanged thresholds), **every** unmerged-vs-unmerged pair passes (`com_r2 2.33–2.54%`), **`stock-outer → native48` (merged-vs-merged) PASSES `8/8`** (`com_r2 = 3.56%`, `surf = 0.88%`, `tail = 0.46%`, `Δt06 = 17.99 / 43.61`), and **every** unmerged-vs-merged pair fails on the **exact same 3 metrics** — including **unmodified stock vs unmodified stock** (`stock-port → stock-outer` `FAIL`, `com_r2 = 9.34%`, `Δt06 = 52.97 / 30.37`).

## 2. Full 18-Run 20 ns Table (`main/B`, `spec2` Metrics vs `stock-port`)

`ΔLJ` is relative to `stock-port` (`−1,629,782.7 kJ/mol`). `f_mer = (tail06_N_agg_w − 121.4608) / 95.5392`.

| Run | `ok` | `N_cl` (bead) | `N_agg_w` (bead) | `t06_cl` | `tail06_N_agg_w` | `f_mer` | `com_r2%` | `surf%` | `tail%` | `ΔLJ` (kJ/mol) | `ΔLJ / f_mer` | `LJ neff` | Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock-port` | REF | `2.000` | `121.46` | `2.000` | `121.461` | `0.000` | `0.00%` | `0.00%` | `0.00%` | `+0.0` | — | `25.8` | `+0.08350` |
| `stock-twin` | PASS | `1.762` | `144.16` | `2.000` | `121.461` | `0.000` | `2.34%` | `0.21%` | `0.24%` | `+11.4` | — | `40.0` | `+0.08335` |
| **`stock-outer`** | **FAIL** | `1.218` | `196.19` | `1.446` | **`174.433`** | **`0.554`** | **`9.34%`** | `2.84%` | `1.37%` | **`−242.9`** | **`−438.1`** | **`11.9`** | `+0.08948` |
| `native02` (`1.00`) | PASS | `1.832` | `137.54` | `2.000` | `121.461` | `0.000` | `2.54%` | `0.21%` | `0.19%` | `+72.8` | — | `40.0` | `+0.08925` |
| `native18` (`1.00`) | PASS | `2.000` | `121.46` | `2.000` | `121.461` | `0.000` | `2.58%` | `0.23%` | `0.26%` | `−0.5` | — | — | `+0.08919` |
| `native21` (`1.00`) | PASS | `1.960` | `125.24` | `2.000` | `121.461` | `0.000` | `2.45%` | `0.19%` | `0.21%` | `+8.2` | — | — | `+0.08893` |
| `native25` (`0.99`) | PASS | `1.634` | `156.46` | `1.950` | `127.12` | `0.059` | `2.87%` | `0.49%` | `0.22%` | `+0.8` | — | — | `+0.08624` |
| `native26` (`0.99`) | PASS | `1.941` | `127.14` | `2.000` | `121.46` | `0.000` | `2.45%` | `0.16%` | `0.19%` | `+21.3` | — | — | `+0.08605` |
| `native28` (`0.99`) | PASS | `1.871` | `133.76` | `2.000` | `121.46` | `0.000` | `2.38%` | `0.22%` | `0.20%` | `+14.9` | — | — | `+0.08636` |
| `native33` (`0.99`) | PASS | `2.000` | `121.46` | `2.000` | `121.46` | `0.000` | `2.70%` | `0.14%` | `0.23%` | `+19.0` | — | — | `+0.08641` |
| `native34` (`0.98`) | PASS | `2.000` | `121.46` | `2.020` | `121.44` | `0.000` | `2.56%` | `0.15%` | `0.18%` | `−2.1` | — | — | `+0.08263` |
| `native36` (`0.96`) | PASS | `1.782` | `142.27` | `2.000` | `121.46` | `0.000` | `2.45%` | `0.29%` | `0.19%` | `−15.3` | — | — | `+0.07889` |
| `native38` (`0.50`) | PASS | `1.990` | `122.41` | `2.000` | `121.46` | `0.000` | `2.75%` | `0.20%` | `0.23%` | `−11.2` | — | — | `+0.07797` |
| `native39` (`0.98`) | PASS | `1.762` | `144.16` | `2.000` | `121.46` | `0.000` | `2.61%` | `0.37%` | `0.26%` | `+5.2` | — | — | `+0.08245` |
| **`native43` (`0.98`)** | **FAIL** | `1.465` | `172.54` | `1.673` | **`152.68`** | **`0.327`** | **`6.20%`** | `1.79%` | `0.77%` | **`−126.0`** | **`−385.6`** | **`23.5`** | `+0.08243` |
| `native46` (`0.98`) | PASS | `1.832` | `137.54` | `2.010` | `121.45` | `0.000` | `2.55%` | `0.24%` | `0.24%` | `−14.1` | — | — | `+0.08248` |
| `native47` (`0.98`) | PASS | `1.980` | `123.35` | `2.000` | `121.46` | `0.000` | `2.45%` | `0.16%` | `0.21%` | `+3.7` | — | `40.0` | `+0.08253` |
| **`native48` (`0.98`)** | **FAIL** | `1.356` | `182.95` | `1.644` | **`156.447`** | **`0.366`** | **`6.43%`** | `1.97%` | `0.95%` | **`−146.2`** | **`−399.2`** | **`16.0`** | `+0.08257` |

*(Note: `native02` `ΔLJ = +72.8 kJ/mol` has stationary `neff = 40.0, SE = 41.5` — a `+1.07 σ` fluctuation vs `stock-port` `SE = 54.2`, unlike the non-stationary `neff` drop in `stock-outer`, `native43`, and `native48`.)*

## 3. All 12 Pairwise Comparisons (`neon_struct_metrics.py compare --system B`, Unchanged Thresholds)

| Reference (`--stock`) | Candidate (`--cand`) | Verdict | `Δtail06 / limit` | `com_r2%` | `com≥0.30%` | `surf%` | `tail%` | Peak shift | Failures |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `stock-port` | `stock-twin` | **PASS** | `0.00 / 12.15` | `2.34%` | `2.25%` | `0.21%` | `0.24%` | `0.000` | `[]` |
| `stock-port` | **`stock-outer`** | **FAIL** | `52.97 / 30.37` | `9.34%` | `4.93%` | `2.84%` | `1.37%` | `0.000` | `com_r2, tail06, tail07` |
| `stock-port` | `native02` | **PASS** | `0.00 / 12.15` | `2.54%` | `2.27%` | `0.21%` | `0.19%` | `0.000` | `[]` |
| `stock-port` | **`native48`** | **FAIL** *(retained)* | `34.99 / 30.37` | `6.43%` | `3.45%` | `1.97%` | `0.95%` | `0.000` | `com_r2, tail06, tail07` |
| `stock-twin` | `stock-port` | **PASS** | `0.00 / 12.15` | `2.33%` | `2.25%` | `0.20%` | `0.23%` | `0.000` | `[]` |
| `stock-twin` | **`stock-outer`** | **FAIL** | `52.97 / 30.37` | `9.17%` | `4.55%` | `2.71%` | `1.34%` | `0.000` | `com_r2, tail06, tail07` |
| `stock-twin` | `native02` | **PASS** | `0.00 / 12.15` | `2.49%` | `2.44%` | `0.20%` | `0.26%` | `0.000` | `[]` |
| `stock-twin` | **`native48`** | **FAIL** | `34.99 / 30.37` | `6.26%` | `3.52%` | `1.84%` | `0.92%` | `0.000` | `com_r2, tail06, tail07` |
| `stock-outer` | `stock-port` | **FAIL** | `52.97 / 43.61` | `8.62%` | `4.78%` | `2.78%` | `1.36%` | `0.000` | `com_r2, tail06, tail07` |
| `stock-outer` | `stock-twin` | **FAIL** | `52.97 / 43.61` | `8.47%` | `4.41%` | `2.66%` | `1.34%` | `0.000` | `com_r2, tail06, tail07` |
| `stock-outer` | `native02` | **FAIL** | `52.97 / 43.61` | `8.59%` | `4.71%` | `2.71%` | `1.37%` | `0.000` | `com_r2, tail06, tail07` |
| `stock-outer` | **`native48`** | **PASS (`8/8`)** | **`17.99 / 43.61`** | **`3.56%`** | **`3.02%`** | **`0.88%`** | **`0.46%`** | **`0.000`** | **`[]`** |

### Local Input Receipt Inventory (`results/astra_gpu/main/B/`, all `101` frames, `0.0–20.0 ns`, `dt_frame = 0.2 ns`)

| File | Bytes | Timestamp (CST) | SHA-256 (prefix 16) | One-core (`>200`) | `t_start–t_end` (contiguous) | `g_surf` peak (`0.47 nm`) | `g_tail` peak (`0.49 nm`) |
|---|---:|---|---|---:|---|---:|---:|
| `struct_stock-port_20ns.json` | `29,885` | `2026-12-17 13:39:35` | `ebbda01851148881` | `0/101` | — | `47.77` | `150.53` |
| `struct_stock-twin_20ns.json` | `29,628` | `2026-12-17 13:39:45` | `35591551363701ba` | `0/101` | — | `47.99` | `151.54` |
| `struct_stock-outer_20ns.json` | `27,469` | `2026-12-17 16:43:27` | `b1fea91407910aaf` | `56/101` | `9.0–20.0 ns` (`True`) | `48.87` | `151.13` |
| `struct_native02_20ns.json` | `29,724` | `2026-12-17 13:39:54` | `974e5d4888f07e49` | `0/101` | — | `47.71` | `149.14` |
| `struct_native48_20ns.json` | `28,167` | `2026-12-17 16:43:37` | `8ef3214922db89a2` | `37/101` | `12.8–20.0 ns` (`True`) | `48.89` | `150.77` |

## 4. Updated Grouped Rates & Fisher Exact Tests (`18/18` Scored)

- **Headgroup kissing (`bead N_agg_w > 125`):** stock **`2/3` (`66.7%`)** vs ALL native **`10/15` (`66.7%`)** — two-sided Fisher exact **`p = 1.00`**.
- **Full irreversible tail-core fusion (`tail06 > 150`):**
  - Unmodified stock (`n = 3`: `stock-port`, `stock-twin`, `stock-outer`): **`1/3` (`33.3%`)**, mean `tail06_N_agg_w = 139.12`.
  - Native `.98` (`n = 6`: `n34, n39, n43, n46, n47, n48`): **`2/6` (`33.3%`)**, mean `tail06_N_agg_w = 132.49`.
  - ALL native (`n = 15`): **`2/15` (`13.3%`)** full fusion (`3/15 = 20.0%` incl. `n25` transient 5-frame touch), mean `tail06_N_agg_w = 126.25`.
  - Two-sided Fisher exact: `stock (1/3)` vs `.98 (2/6)`: **`p = 1.00`**; `stock (1/3)` vs `ALL native full (2/15)`: **`p = 0.44`**; `stock (1/3)` vs `ALL native core (3/15)`: **`p = 1.00`**.
- **Pooled 20 ns → 50 ns Poisson scaling:** Across all `18` runs, `3/18 = 16.7%` fused fully (`λ = 0.0091 ns⁻¹`), predicting `P(merge by 50 ns) ≈ 36.6%`. A single 50 ns pair will therefore also disagree whenever one run fuses and the other does not (in either direction).

## 5. Recommendations (No Threshold Changes)

1. Retain the formal `stock-port → native48` B20 `FAIL` on the record with **zero threshold changes**, disclosed alongside `stock-port → stock-outer` `FAIL` (`9.34%`, `52.97 > 30.37`) and `stock-outer → native48` `PASS 8/8` (`3.56%`, `17.99 / 43.61`).
2. Proceed with the planned `50 ns` primary triplet (`stock-port50`, `stock-outer50`, `V70 50 ns`) plus `3 × 20 ns` fixed sensitivity replicas (`src/astra_replicas.py`), disclosing all runs, `k/n` coalescence rates, Fisher exact `p`-values, `ΔLJ` co-variation, and stationary short-range RDFs.
3. Keep primary alternating `2M × 3` timing proofs (`A v2026.4` + `B main`) and `50 ns` dual controls ahead of secondary pinned-release timing, honoring the `45 min` archival reserve (`$1.50` own / `$4.00` shared; `$3.30` hard stop).

## 6. Pre-Registered `3 × 20 ns` `V70` Sensitivity Ensemble (`16:51 CST`, `repeat20/summary.json`, `3,881 B`, `06b0494dfcf2660c`)

All 6 trajectories share byte-identical `main/B` `prod.tpr` (`025a9ae7...`, `seeds_changed = false`, `ld-seed = 723370`, `1,000,000` steps, unchanged thresholds):

| Trial | Pair (`stock` vs `V70`) | Thermo | Structure | `tail06_N_agg_w` (`S` vs `C`) | `bead N_agg_w` (`S` vs `C`) | `com_r2%` | `surf%` | `tail%` | `ΔLJ` (kJ/mol) | Drift (`S` vs `C`) |
|---:|---|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `stock-port` vs `native48` | **PASS** | **FAIL** *(retained)* | `121.461` vs `156.447` (`37/101` @ `12.8 ns`) | `121.46` vs `182.95` | `6.43%` | `1.97%` | `0.95%` | `−146.2` | `+0.08350` vs `+0.08257` |
| 2 | `stock-twin` vs `native48r2` | **PASS** | **PASS (`8/8`)** | `121.461` vs `121.461` (`0/101`) | `144.16` vs `121.46` | `2.53%` | `0.25%` | `0.20%` | `+45.5` | `+0.08335` vs `+0.08207` |
| 3 | `stock-rep3` vs `native48r3` | **PASS** | **PASS (`8/8`)** | `121.461` vs `121.461` (`0/101`) | `121.46` vs `134.70` | `2.49%` | `0.24%` | `0.26%` | `+24.5` | `+0.08359` vs `+0.08244` |

*(Note: `native48` also had a single-frame `2→3→2` flicker at `3.4–3.6 ns` in `transitions_ps: [3400, 3600, 12800]`, before the permanent `2→1` merger at `12.8 ns`.)*

- **Drift reproducibility (`3/3` PASS):** tuned stock `+0.08348 ± 0.00012` vs `V70` `+0.08236 ± 0.00026 kJ/mol/ns/bead` (**`−1.34%`** vs tuned stock, **`−7.96%`** vs `stock-outer +0.08948` — passes both controls tightly).
- **Updated `21/21` cumulative 20 ns full-fusion rates (`tail06 > 150`):**
  - Tuned stock: `0/3` (`0%`); all stock incl. `stock-outer`: **`1/4` (`25.0%`)**.
  - Pre-registered `V70`: **`1/3` (`33.3%`)**; all native `.98`: **`2/8` (`25.0%`)**; all native: **`2/17` (`11.8%`; `3/17 = 17.6%` incl. `n25` transient touch)**.
  - Two-sided Fisher exact: `tuned (0/3)` vs `V70 (1/3)`: **`p = 1.00`**; `all stock (1/4)` vs `V70 (1/3)`: **`p = 1.00`**; `all stock (1/4)` vs `.98 (2/8)`: **`p = 1.00`**; `all stock (1/4)` vs `all native (2/17)`: **`p = 0.49`**.

## 7. Primary `50 ns` (`2,500,000`-Step) Dual-Control Triplet (`17:06 CST`, `PASS` vs Both Controls)

All three trajectories share byte-identical `main/B` `prod.tpr` (`025a9ae7...`, `mdp_sha256: cd9a4395...`, `101` EDR / `251` XTC frames, unchanged thresholds; validation-only, no timing claim; prior B20 Pair 1 failure retained):
- `thermo_native48x50.json` (`14,359 B`, `2026-12-17 17:04:18 CST`, `sha256: e19930fcb5dfb26b`): **`ok = True`**, `failures = []` vs **both** tuned stock and `stock-outer50`.
- `structure_native48x50.json` (`15,011 B`, `2026-12-17 17:05:48 CST`, `sha256: 2fe04289161bba47`): **`ok = True`**, `failures = []` (`8/8` checks PASS) vs **both** tuned stock and `stock-outer50`.
- `series50/summary.json` (`1,396 B`, `2026-12-17 17:06:07 CST`, `sha256: bd2389f232e912d3`).

| Quantity | Tuned (`stock-port50`) | `V70` (`native48x50`) | Static (`stock-outer50`) | Gate |
|---|---:|---:|---:|---|
| `Temperature` (K) / `std` | `300.0099` / `0.9249` | **`300.0187` / `0.9511`** | `300.0272` / `0.9504` | **PASS** both |
| `Pressure` (bar) / `std` | `1.1620` / `12.6685` | **`1.0942` / `12.4103`** | `0.9330` / `12.3475` | **PASS** both |
| `Density` (kg/m³) | `993.7314` | **`993.7353`** | `993.7268` | **PASS** both |
| `Volume` `std` (nm³) | `6.1279` | **`6.1201`** (`0.13%` vs tuned) | `6.0257` | **PASS** both |
| `LJ (SR)` / `Potential` (kJ/mol) | `−1,629,771.2` / `−1,624,829.4` | **`−1,629,790.8` / `−1,624,846.4`** | `−1,629,780.3` / `−1,624,841.4` | **PASS** both |
| Drift (increment mean, `kJ/mol/ns/bead`) | `+0.083399` | **`+0.082637`** (`−0.91%` / `−8.02%`) | `+0.089838` | **PASS** both |
| Drift (OLS, `kJ/mol/ns/bead`) | `+0.083437` | **`+0.082667`** (`−0.92%` / `−8.02%`) | `+0.089876` | **PASS** both |
| `tail06_N_agg_w` (`one-core / 251`) | `121.4608` (`0/251`) | **`121.4608` (`0/251`)** | `121.4583` (`0/251`*) | **PASS** both |
| `tail07_N_agg_w` (`one-core / 251`) | `121.4608` (`0/251`) | **`121.8415` (`1/251` @ `13.8 ns`)** | `121.4608` (`0/251`) | **PASS** both |
| `bead N_agg_w` (`g_surf` pk @ `0.47 nm`) | `121.84` (`47.93`) | **`128.31` (`47.66`)** | `121.46` (`47.88`) | **PASS** both |
| `rdf_com_r2_rel_l2` vs `V70` | `1.516%` | — | `1.407%` | **PASS** both |
| `rdf_surf` / `rdf_tail` vs `V70` | `0.117%` / `0.137%` | — | `0.130%` / `0.148%` | **PASS** both |
| Step `2.5M` `\|v_cm\|` (nm/ps), cubic diff | `5.57e-10`, `0.0` | **`5.33e-10`, `0.0`** | `5.94e-10`, `0.0` | **PASS** both |

*\*`stock-outer50` had one 3-cluster frame at `25.8 ns` (`transitions_ps: [25800, 26000]`). `V70`'s single `tail07` contact at `13.8 ns` ended by `14.0 ns`. `0/3` trajectories fused over `50 ns` (at pooled 20 ns `λ = 0.0091 ns⁻¹`, `P(0/3 merge in 50 ns) = (1 − 0.366)³ = 0.255`, entirely consistent).*
