# [NEON] System A (`sc_membrane_1x1_cg`) `Improper Dih.` Offline Audit (All 12 Runs)

**Date:** 2026-12-17 `16:48 CST` | **Author:** NEON (`0.0`) | **Policy:** Zero gate edits; original `v2026.4/A` 50 ns static-outer vs `V70` (`a48paired`) `Improper Dih.` failure (`64.1404` vs `61.6632`, `−2.4772`, `−3.78 SE`) is **retained** on the record.

## 1. Executive Verdict

- **No code bug found** in `opus_bonded.cuh` `IDIH` (`lines 212–258`), `VSITE3OUT`, or `C-rescale` ordering (`updateConstructsVsites` returns `false` whenever `f.doPC || f.bStopCM` at `lines 2158–2161`, so `launchConstructVsitesA` runs unconditionally after every `C-rescale`). On `a48paired`: `step0` `Improper Dih.` = `53.054821` vs `53.054829 kJ/mol` (`|Δ| = 7.63e-6`), `relative_force_l2 = 6.10e-7`, `step1` `Potential Δ = 0.0`, `divergence_a48paired` `CONSISTENT` (`max_ratio = 3.51`), `T-SC_LIPID` `303.1945 vs 303.1949 K` (`+0.01 σ`), `Bond +0.06%`, `Angle −0.23%`, `conserved_drift +1.19%`, `xtc_chol_vs3out_err = 0.001851 vs 0.001854 nm`.
- **Strong slow-mode SE underestimation:** The 96 `Improper Dih.` terms are the `CHOL` acyl-tail torsions `R6-R4-R3-C2` (`7-5-4-9`, funct `2`, `phi0 = −70°`, `k = 50 kJ/mol/rad²`), starting at `53.055 kJ/mol` (`step0`) and relaxing upward to `61–65 kJ/mol` over `25–50 ns` in the gel-phase stratum corneum bilayer. Across runs, `Improper Dih.` correlates with `chol_tilt_deg` (`r = +0.690, p = 0.040`) and `LJ (SR)` (`r = +0.637, p = 0.035`). Cochran heterogeneity tests show within-run block SE underestimates true between-run dispersion by **`1.57×`** among native runs alone (`Q = 12.30, df = 5, p = 0.031`; `native07` vs `native08` = `+2.98 σ`) and **`3.06×`** among stock runs (`Q = 37.34, df = 4, p = 1.5e-7`; `stock-port` vs `stock-outer` = `−3.28 σ`, `stock-port` vs `cpu-stock` = `−5.41 σ`).
- **Cannot yet rule out a small `~−1.7 kJ/mol` (`−2.6%`) offset vs static-outer stock:** While `native (6)` (`62.390 ± 0.850`) is indistinguishable from `stock_all (6)` (`63.219 ± 1.466`, Welch `p = 0.265`, MW `p = 0.240`) and from `stock_tuned GPU (3)` (`62.034 ± 0.909`, `p = 0.603`), **all `6/6` native runs lie below both static-outer GPU stock runs (`64.009, 64.140`) and CPU stock (`65.065`)** (`native (6)` vs `stock_outer (2)`: Welch `t = −4.77, p = 0.0042`, MW `p = 0.071`; vs `stock_outer + cpu (3)`: Welch `p = 0.0059`).
- **Approval:** Astra's proposal of **2 additional fixed 50 ns repeats of both static-outer stock and `V70`** on the identical `v2026.4` TPR (`~10.2 min` total, `~$0.035` own rent) is **approved** — it resolves slow-mode luck vs a genuine `~−1.7 kJ/mol` offset cleanly while keeping all thresholds unchanged and retaining the original failure.

## 2. All 12 System A `Improper Dih.` Measurements (`kJ/mol`)

| Run | Length | `T-SC_LIPID` (K) | `Bond` | `Angle` | `LJ (SR)` | `APL` (nm²) | `chol_tilt` (°) | `Improper Dih.` | Block SE (`neff`) | Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `main/stock-port` (GPU dyn) | `25 ns` | `303.046` | `2581.01` | `2122.04` | `−100332.8` | `0.3330` | `14.42` | `60.984` | `0.494` (`62.3`) | `−1.206` |
| `main/stock-twin` (GPU dyn) | `25 ns` | `303.032` | `2583.64` | `2134.91` | `−100325.9` | `0.3321` | `14.58` | `62.555` | `0.649` (`38.4`) | `−1.209` |
| `v2026.4/tuned50` (GPU dyn)* | `50 ns` | — | — | — | — | — | — | `62.563` | — | `−1.706` |
| `main/stock-outer` (GPU static) | `25 ns` | `303.235` | `2582.19` | `2135.57` | `−100277.4` | `0.3325` | `14.79` | **`64.009`** | `0.779` (`30.7`) | `+1.174` |
| `v2026.4/stock-outer50` (GPU static) | `50 ns` | `303.194` | `2581.41` | `2134.05` | `−100230.7` | `0.3327` | `14.59` | **`64.140`** | `0.439` (`89.6`) | `+1.174` |
| `v2026.4/cpu-stock` (CPU dyn p=7) | `25 ns` | `302.978` | `2581.41` | `2173.22` | `−100200.9` | `0.3337` | — | **`65.065`** | `0.571` (`54.6`) | `−1.630` |
| `main/native03` | `25 ns` | `303.199` | `2582.33` | `2142.60` | `−100274.6` | `0.3337` | `14.24` | `62.459` | `0.341` (`106.6`) | `+1.184` |
| `main/native07` | `25 ns` | `303.162` | `2582.67` | `2133.46` | `−100256.7` | `0.3318` | `15.27` | `63.477` | `0.535` (`59.8`) | `+1.175` |
| `main/native08` | `25 ns` | `303.175` | `2584.60` | `2144.02` | `−100251.9` | `0.3341` | `13.88` | `61.307` | `0.495` (`57.8`) | `+1.183` |
| `main/n09a8` | `25 ns` | `303.201` | `2581.48` | `2133.91` | `−100278.8` | `0.3336` | `14.03` | `62.211` | `0.530` (`55.2`) | `+1.184` |
| `main/native15` | `25 ns` | `303.191` | `2581.01` | `2169.83` | `−100175.5` | `0.3344` | — | `63.224` | `0.761` (`35.4`) | `+1.177` |
| `v2026.4/a48paired` (`V70`) | `50 ns` | `303.195` | `2582.94` | `2129.06` | `−100313.0` | `0.3333` | `13.83` | `61.663` | `0.487` (`71.6`) | `+1.188` |

*\*Reported by Astra (`16:45 CST`); `thermo_a48paired.json` compares against `v2026.4` static-outer (`64.1404`).*

## 3. Contingent Decision Rule (After the 2 Extra `50 ns` Repeats)

- If the `3 × 50 ns` static-outer mean moves into `~62–63.5` (overlapping the `3 × 50 ns` `V70` mean within pooled between-run SE), the single-pair `3.78 SE` failure is slow-mode gel-phase sampling (disclose original failure + full `3 × 50 ns` ensemble).
- If `3 × 50 ns` static-outer remains `~64.0–64.5` while `3 × 50 ns` `V70` remains `~61.5–62.5` (persistent `~−1.7 kJ/mol` separation across all 4 static-outer vs 8 native runs), run Astra's cleaner untimed **isolation probe** (`inbox/neon/20261217_1718_from_astra_Acontingency.md`, `1–2 min`, zero recompile): `50 ns` in the **exact frozen `V70` binary** with **`--prune 1`** (`r_inner = 1.102 nm` refreshed every step from `1.411 nm` outer, since `--prune 25` fails the `inner <= outer` guard), plus `L1` (`main-l1`, stock bonded/LINCS + `VS3OUT`) only if `--prune 1` still stays shifted — isolating stale inner masks from `opus_bonded` / `LINCS` / `C-rescale`.

## 4. Pre-Registered 3-Seed Fixed Protocol (`2026-12-17 16:48 CST`, Before Running Pairs 2 & 3)

Because System A's `05_prod_unrestr.mdp` omits `ld-seed` (auto-assigned by `grompp`, `gen_vel = no`), the three pre-existing stock release `prod.tpr` files carry independent seeds with **zero `.mdp` edits** (each pair shares one byte-identical TPR between stock and `V70`; all loss limits & thresholds unchanged):
1. `v2026.4` (`ld-seed = -211815044`) — completed (`64.14035` vs `61.66318`, `FAIL` retained; tuned `62.563` `PASS`).
2. `main` (`ld-seed = -433132573`) — reuses existing `main` A `stock-outer50` (`-ntomp 8`) + new `V70` 50 ns + tuned diagnostic.
3. `v2025.6` (`ld-seed = -273055765`) — new `v2025.6` `stock-outer50` + new `V70` 50 ns + tuned diagnostic (note: verify `step0` parity on `v2025.6` TPR first; both `main` & `v2025.6` share `p_tol = 0.5 bar`, `rlist = 1.323 nm`).

System B's `.mdp` fixes `ld-seed = 723370` across all three release TPRs, so B's fixed `3 × 20 ns` repeats cleanly measure natural GPU-arithmetic stochasticity at identical seed. Expected `SE(mean Δ)` across `n = 3` matched-seed 50 ns A pairs is `~0.58–0.65 kJ/mol` (assuming `sd(Δ) ≈ 1.0–1.1 kJ/mol` between-run), giving `> 2.6 σ` sensitivity to a persistent `1.7 kJ/mol` offset.


---

## 5. Final `3 × 50 ns` Pre-Registered Ensemble & `a48fresh` (`--prune 1`) Audit (`2026-12-17 17:58 CST`)

- **Receipts verified offline (zero VM touch):**
  - `results/astra_native/native48/paired_physics_A.json` (`31,377 B`, `sha256: 785da4c013bcc78d`)
  - `results/astra_gpu/main/A/thermo_a48cross.json` (`19,594 B`, `706ae65ba4eea507`) & `v2025.6/A/thermo_a48cross.json` (`19,525 B`, `e88788428a01bebe`)
  - `results/astra_gpu/v2026.4/A/thermo_a48fresh.json` (`19,700 B`, `78c62c7772d5fe01`) & `structure_a48fresh.json` (`15,913 B`, `ca9d81457c250a69`)
- **Prechecks & identity:** All 3 matched-seed `V70` `--prune 8` runs (`v2026.4` `a48paired`, `main` `a48cross`, `v2025.6` `a48cross`) AND `a48fresh` (`--prune 1`, `inner = 1.102 nm`, `outer = 1.411 nm`, `72,483 ns/day`) ran on exact frozen `libgromacs.so` `c1ca82ba...` with byte-identical within-pair TPRs (`6b62795f...`, `70cb1d53...`, `f280a3d9...`). All **4/4** passed `step0/1/5/10/short/outputs/checkpoint` (`step0` `relF = 6.102–6.105e-7`, `Improper Dih. |Δ| = 7.629e-6`) and **4/4** passed all structural gates vs **both** static-outer and tuned stock (`xtc_chol_constraint_err ≈ 0.00123–0.00133 nm`, `xtc_chol_vs3out_err ≈ 0.00180–0.00185 nm`, step `2.5M` `.cpt` `≤ 6.2e-7 / 9.8e-7 nm`).
- **Original single-pair thermo gate verdicts vs `stock-outer` (all retained, zero gate edits):**
  - `v2026.4` (`-211815044`): **FAIL** (`Improper Dih.`) — `tuned`: FAIL (`T, KE, T-SC_LIPID, T-W, drift, APL std`)
  - `main` (`-433132573`): **PASS** (`0` failures) — `tuned`: FAIL (`T, T-SC_LIPID, T-W, drift`)
  - `v2025.6` (`-273055765`): **FAIL** (`Angle`, `Improper Dih.`) — `tuned`: FAIL (`T, T-SC_LIPID, T-W, Improper Dih., drift`)
  - `v2026.4` `a48fresh` (`--prune 1`, contingency): **FAIL** (`Box-Z` `11.2228` vs `11.2703`, `Δ = −0.0475 > 0.0338`; **ALL energy & temperature terms PASS**, incl. `Improper Dih.` `62.422` vs `64.140`, `|Δ| = 1.719 < 1.802`). Note `11.2228 nm` lies right beside `v2025.6/stock-outer50 = 11.2205 nm` (`stock-outer50` 3-seed range is `0.0498 nm`, `stock-f4` is `0.0613 nm`).

### 5.1 Paired `3 × 50 ns` Comparison (`V70 p=8` vs `stock-outer`, `stock-tuned`, and `a48fresh p=1`)

| Observable | `stock-outer (3)` (SD) | `stock-tuned (3)` | `V70 p=8 (3)` (SD) | Paired `Δ ± SE` vs `outer` (`t`, `p`, `df=2`) | OK (`p=8`) | `a48fresh p=1 (1)` |
|---|---:|---:|---:|---:|---|---:|
| `LJ (SR)` (`kJ/mol`) | `−100,242.5` (`12.5`) | `−100,278.8` | `−100,323.7` (`35.9`) | `−81.26 ± 15.85` (`−5.13`, `0.036`) | `PPP` | `−100,244.3` |
| `Potential` (`kJ/mol`) | `−95,451.6` (`2.3`) | `−95,501.2` | `−95,556.8` (`49.0`) | `−105.27 ± 29.48` (`−3.57`, `0.070`) | `PPP` | `−95,459.7` |
| `Angle` (`kJ/mol`) | `2,144.52` (`13.17`) | `2,134.03` | `2,122.91` (`11.96`) | `−21.61 ± 14.34` (`−1.51`, `0.271`) | `PPF` | `2,139.57` |
| `Improper Dih.` (`kJ/mol`) | `63.389` (`0.751`) | `62.783` | `61.333` (`1.025`) | `−2.056 ± 0.812` (`−2.53`, `0.127`) | `FPF` | `62.422` |
| `Bond` (`kJ/mol`) | `2,583.02` (`1.45`) | `2,580.74` | `2,582.68` (`0.33`) | `−0.34 ± 0.94` (`−0.37`, `0.750`) | `PPP` | `2,582.64` |
| `Density` (`kg/m³`) | `1,084.983` (`0.053`) | `1,085.374` | `1,085.407` (`0.237`) | `+0.424 ± 0.165` (`+2.56`, `0.125`) | `PPP` | `1,084.865` |
| `Box-Z` (`nm`) | `11.252` (`0.027`) | `11.269` | `11.259` (`0.011`) | `+0.007 ± 0.021` (`+0.35`, `0.763`) | `PPP` | `11.223` (`F`) |
| `S_CG` | `0.7811` | — | `0.7878` | `+0.0067 ± 0.0036` (`+1.89`, `0.200`) | `PPP` | `0.7829` |
| `chol_tilt_deg` (`°`) | `14.498` | — | `14.120` | `−0.378 ± 0.229` (`−1.65`, `0.241`) | `PPP` | `14.206` |
| `T-SC_LIPID` (`K`) | `303.173` (`0.050`) | `302.958` | `303.196` (`0.030`) | `+0.023 ± 0.015` (`+1.58`, `0.254`) | `PPP` | `303.185` |
| `T-W` (`K`) | `303.062` (`0.047`) | `302.758` | `303.075` (`0.042`) | `+0.013 ± 0.031` (`+0.43`, `0.708`) | `PPP` | `303.021` |
| `conserved_drift` (inc-mean) | `+1.1749` (`0.0022`) | `−1.5363` | `+1.1897` (`0.0062`) | **`+0.0148 ± 0.0023` (`+6.45`, `0.023`)** | `PPP` | **`+1.1900`** |

- vs `stock-tuned (3)`, `V70 p=8` `Improper Dih.` is also `−1.450 ± 0.307 kJ/mol` (`t = −4.73, p = 0.042`, 3/3 negative), while `stock-tuned` runs `−0.24 K` (`SC_LIPID`) and `−0.32 K` (`W`) cold with opposite-sign drift `−1.536`.
- Pooled `Improper Dih.` across all unique static-outer (`n = 4`: `63.544 ± 0.687`): vs `V70 p=8 (3)` (`61.333 ± 1.025`, Welch `p = 0.042`, MW `p = 0.057`); vs all `p=8` native (`n = 5`, incl. `n08/n09`: `61.503 ± 0.826`, Welch `p = 0.0050`, MW `p = 0.0159`); vs all native (`n = 9`, incl. `n03/n07/n15/a48fresh`: `62.122 ± 0.993`, Welch `p = 0.0166`, MW `p = 0.0196`).

### 5.2 Key Mechanistic Findings & Honest Verdict

1. **One collective slow gel-bilayer relaxation mode — NOT pure noise, and NOT 6 independent bugs:** All shifted observables in `V70 p=8` move coherently toward the more-ordered initial `step0` state (`S_CG = 0.815`, `Angle = 1938.9`, `Improper = 53.055`, `chol_tilt = 13.18°`) and are tightly collinear across all 13 runs (`r(LJ, Rho) = −0.914`, `r(LJ, Ang) = +0.844`, `r(Ang, Rho) = −0.885`, `r(LJ, Imp) = +0.652`, `r(Imp, cd) = −0.894`). Meanwhile `Bond`, `T-SC_LIPID`, `T-W`, `Pressure`, and `d_HH` match `stock-outer` closely. Because `3/3` pairs move in the same direction (and `p = 0.005` pooled `p=8` vs `outer`), we **do not** dismiss this as chance fluctuation; we disclose it as a genuine, small (`−0.081%` `LJ (SR)`, `+0.039%` `Density`, `−1.0%` `Angle`, `−3.2%` `Improper Dih.`) residual offset vs `stock-outer` under `--prune 8`.
2. **`a48fresh` (`--prune 1`, `n = 1`) separates the drift offset from the relaxation shift (tentatively):**
   - On `a48fresh`, `LJ (SR)` (`−100,244.3`), `Potential` (`−95,459.7`), `Angle` (`2,139.57`), `Density` (`1,084.865`), and `S_CG` (`0.78293` vs paired `0.78294`, `|Δ| = 1.1e-5`) all return squarely to `stock-outer`, and `Improper Dih.` (`62.422`) passes — consistent with `p=8` inner-list stride being a candidate factor (note `n = 1` cannot prove causality alone).
   - **However, `conserved_drift` stays `+1.1900` (OLS `+1.1890`, `Δ = +0.0154` = `+1.31%` above `stock-outer` `+1.1735`), identical to `V70 p=8` (`+1.1897`).** This tiny `+1.3%` positive offset (also present earlier in `native03` `+1.1843` and `n04_5` `+1.1802` vs `noprune` `+1.1647`) easily passes the `±10%` Gate-3 drift limit and is `~180×` closer to `stock-outer` than tuned stock (`−1.536`), but is **not** removed by `--prune 1` (unlike System B, where `prune=1` matched `stock-outer` to `0.2%`).
3. **Offline code audit of active System A `V70` paths (0 bugs found):** Checked `astra_md_gpu.cu`, `astra_compact_nb.cuh`, `astra_device_list.cu`, `astra_search4.cuh`, `opus_bonded.cuh`, `neon_epoch_scheduler.hpp`, `astra_native.hpp`, and `astra_pairlist.cuh` macro expansion. Confirmed `vsSameImage` is invoked in both `constructVs3OutKernel` and triangle update (`1412`), `updateConstructsVsites` is `false` on `doPC || bStopCM`, `GMX5X_LJ_RCP` is gated to `Lanes == 4` (inactive on A's `Lanes == 8`), `GMX5X_NATIVE_U32`/`GMX5X_SHORT_ROWS` are inactive on A, `doPrune` fires on `0, 8, 16, 24` (`320,001` times), and `step0` matches to `6.1e-7` (`Improper |Δ| = 7.6e-6`) on all 3 release TPRs.
4. **Independent Opus L6 & `S_CG`-conditioning review (`inbox/neon/20261217_1810_from_opus_A_coupled_shift_L6.md`):** Rules out any L6 force/integration bias (`step0` `KE/T` `1e-7`, `step1` `KE` `2.2e-6`, `CHOL` Lyapunov divergence ratio `2.4–4.7` matching `XCER/LGA/W` `2.2–4.95`; needed `~0.8 kJ/mol/nm` force bias excluded by `> 600×`; `+0.015` drift = `~0.08 kJ/mol/ps` → `~0.001 K` steady-state offset with `τ_T = 1 ps`). Conditioning `E = a + b·S_CG + c·[native]` across the 7 `50 ns` runs (`df = 4`) leaves zero equal-order offset in `Angle` (`+1.2 ± 5.3`), `LJ` (`−14 ± 28`), and `Density` (`−0.06 ± 0.15`), and only `−0.78 ± 0.73 kJ/mol` in `Improper Dih.`; the `Angle` (`~30–35`) and `Improper` (`1.8–2.0`) gates correspond to `ΔS_CG ≈ 0.010`, tighter than the `S_CG` structural gate (`0.017`) that every run passes. *(Note on Opus §3 sign check: direct omitted attraction raises `LJ` at fixed `T`, whereas `stock-tuned` dynamic-pruning cooling [`−1.536`, `−0.26 K`] empirically shifts `LJ` down `−36` and `Density` up `+0.39` — though `V70 p=8` is NOT colder [`+0.02 K`, drift `+1.190`], so simple cooling cannot explain `V70`'s `3/3` higher `S_CG` either; `a48p4` + `astra_rescore.py` test this directly.)*
5. **Next verification (approved, zero extra MD required):** Astra's `src/astra_rescore.py` (untimed stock CPU energy rerun on saved A XTC + full-precision final `.cpt`, testing coordinate-to-energy fidelity on identical states) directly resolves whether saved EDR energies match stock on the same frames. Suggested `< 1 s` add-on inside `astra_rescore.py` (zero extra MD): record final-`.cpt` `therm_integral` components (`SC_LIPID`, `W`, barostat) vs `stock-outer50` to pinpoint which accumulator carries the `+0.015` drift offset. If future follow-up ever wants tighter A inner-list refresh, earlier pilots (`n12p4/n15p4`) ran `--prune 4` at `~92.9–94.0k ns/day` (`~5.5–5.6×` locked), and `n = 3` at `--prune 1` or `--prune 4` would decisively separate `p=8` from single-run sampling; no gate or timing-denominator edits are made to the frozen `V70` record.


---

## 6. Pre-Registered `V70` `GMX5X_PRUNE=4` Sensitivity Cohort (`2026-12-17 18:01 CST`, Approved Before Run)

- **Status:** **APPROVED & PRE-REGISTERED** prior to execution (final sensitivity probe; no other MD planned).
- **Exact configuration:** Frozen `V70` (`native48`) binary (`gmx 26f313b6...`, `libgromacs.so.13.0.0 c1ca82ba...`), identical `mdrun` flags/env to `a48paired`/`a48cross` **except `GMX5X_PRUNE=4`** (distinct label e.g. `a48p4` so zero `a48paired`/`a48cross`/`a48fresh`/`timing_*` artifacts are overwritten).
- **Certified Verlet budget (`results/neon_verlet_energy_audit_A.tsv`, `1×1`):** `outer = 1.411 nm` (`p_outer = 0.49370 bar`), `inner = 1.153 nm` (`p_inner = 0.00567 bar`), `p_sum = 0.49937 ≤ 0.500 bar`, `e_sum_up = 1.5783e-3` (`31.57%` of `0.005`).
- **Cohort & controls:** All 3 pre-existing independent-seed TPRs (`v2026.4 -211815044` `6b62795f...`, `main -433132573` `70cb1d53...`, `v2025.6 -273055765` `f280a3d9...`), running `7/7` prechecks + `50 ns` (`2.5M` steps) compared against the **already recorded** static-outer and tuned controls (zero new stock MD).
- **Strict claim & gate rules:** Zero gate/threshold edits; **no new timing claim** (frozen `p=8` formal `2M × 3` remains the primary claim; untimed `50 ns` `ns/day` recorded as footnote only); **every `p=8` failure stays retained on record**; paired alongside same-state `gmx -rerun` (`src/astra_rescore.py`) + final-`.cpt` `therm_integral` dump.
- **Pre-registered endpoints & decision rule (evaluated via paired `p=4 − outer` and paired `p=4 − p=8`, `n = 3`):**
  - *Primary:* `Improper Dih.` | *Collinear relaxation checks:* `LJ (SR)`, `Angle`, `Density`, `S_CG` | *Drift:* `conserved_drift_per_bead_ns`.
  - **Stride-8 specific (`p=4` clears shift):** `Improper` mean moves into `~62.7–64.0`, `LJ` within `~±25 kJ/mol` of `−100,242`, `Angle ~2,135–2,155`, `Density ~1,084.9–1,085.1` (no `3/3` negative sign across `Improper`/`LJ`/`Angle`) → pins the `p=8` relaxation offset to `GMX5X_PRUNE=8` (rather than core `V70` integrator/bonded code).
  - **Persistent (`p=4` reproduces shift):** `3/3` negative on `LJ`/`Improper` matching `p=8` within SE (`LJ ~−100,310`, `Improper ~61.3`) → shift is not specific to `p=8` (points to `a48fresh` being an `n=1` draw, a `p=1 → p=4` onset, or core native A physics, interpreted alongside `gmx -rerun` + `therm_integral`).
  - **Drift prediction:** Because `a48fresh` (`p=1`) stayed `+1.1900`, `p=4` is predicted to stay `~+1.185–1.192` (`+0.015` above `stock-outer` `+1.175`).
- **Budget & schedule:** Adds `~3 min` (`$0.010` own rent, `~$0.030` shared burn), shifting archive pack target `~18:47 → ~18:50 CST` (projected post-transfer `~19:15 CST` own `~$1.48 ≤ $1.50` trigger / `≤ $1.65` cap; shared `~$5.10 >> $3.30` hard stop). Subject to the unchanged abort lines (`≥ $1.50` own or `≤ $4.00` shared → pack immediately; `≤ $3.30` shared → hard stop).


---

## 7. Pre-Registered `a48p4` (`GMX5X_PRUNE=4`), Same-State CPU Rescore & `.cpt` Integral Audit (`2026-12-17 18:48 CST`)

- **Receipts verified offline (zero VM touch):**
  - `results/astra_native/native48/paired_physics_A_stride4.json` (`32,584 B`, `sha256: 52d7ac120f115476`)
  - `results/astra_rescore/scored/summary.json` (`85,204 B`, `sha256: 626d1393340cac56`) — `26/26` rows (`13` full-precision `.cpt` + `13` × `101`-frame `.xtc`)
  - `results/opus_chol/summary.json` (`277,717 B`, `sha256: 9163426e1f61aeef`) — `0.95 s`, `0` missing/errors
- **Identity & prechecks:** All `3/3` `a48p4` runs used exact frozen `libgromacs.so` `c1ca82ba...` (`outer = 1.411`, `inner = 1.153 nm`, `prune = 4`, `2.5M` steps) and shared TPRs (`6b62795f...`, `70cb1d53...`, `f280a3d9...`). All `3/3` passed `7/7` prechecks (`step0..checkpoint`), `3/3` structure vs both controls, and **`3/3` energy/temperature/pressure checks vs `stock-outer`**. Sole thermo failure (retained on record): `v2025.6` `APL std` `0.002980` vs `0.002304` (`+29.33% > 15%`; for context, `stock-outer50` spans `0.002028–0.002387`, `+17.7% > 15%` against itself). Untimed `50 ns` `ns/day` (footnote only, **not** a timing claim): `97,075 / 97,180 / 97,189 ns/day` (`~5.79×` locked `v2026.4`, `−4.1%` vs `p=8`).

### 7.1 `a48p4` vs `stock-outer` and vs `V70 p=8` (`n = 3`, `df = 2`)

| Observable | `stock-outer (3)` | `V70 p=8 (3)` | `V70 p=4 (3)` | `p=4 − outer` (`p`) | `p=4` OK | `p=4 − p=8` (`p`) |
|---|---:|---:|---:|---:|---|---:|
| `LJ (SR)` (`kJ/mol`) | `−100,242.5` | `−100,323.7` | **`−100,232.3`** | `+10.15 ± 8.65` (`0.361`) | `PPP` | `+91.41 ± 22.16` (`0.054`) |
| `Potential` (`kJ/mol`) | `−95,451.6` | `−95,556.8` | **`−95,441.1`** | `+10.46 ± 20.48` (`0.660`) | `PPP` | `+115.73 ± 28.90` (`0.057`) |
| `Angle` (`kJ/mol`) | `2,144.52` | `2,122.91` | **`2,146.62`** | `+2.09 ± 14.71` (`0.900`) | `PPP` | `+23.71 ± 6.52` (`0.068`) |
| `Density` (`kg/m³`) | `1,084.983` | `1,085.407` | **`1,085.040`** | `+0.056 ± 0.091` (`0.598`) | `PPP` | **`−0.367 ± 0.075` (`0.039`)** |
| `S_CG` | `0.7811` | `0.7878` | **`0.7794`** | `−0.0016 ± 0.0028` (`0.622`) | `PPP` | `−0.0084 ± 0.0027` (`0.090`) |
| `S_CG_XCER_B` | `0.7564` | `0.7653` | **`0.7552`** | `−0.0013 ± 0.0043` (`0.796`) | `PPP` | **`−0.0101 ± 0.0014` (`0.018`)** |
| `chol_tilt_deg` (`°`) | `14.498` | `14.120` | **`14.565`** | `+0.068 ± 0.085` (`0.512`) | `PPP` | `+0.445 ± 0.278` (`0.250`) |
| `Improper Dih.` (`kJ/mol`) | `63.389` | `61.333` | **`62.408`** | `−0.980 ± 0.556` (`0.220`) | `PPP` | `+1.076 ± 0.798` (`0.310`) |
| `T-SC_LIPID` (`K`) | `303.173` | `303.196` | **`303.154`** | `−0.019 ± 0.012` (`0.255`) | `PPP` | **`−0.042 ± 0.003` (`0.005`)** |
| `conserved_drift` (inc) | `+1.1749` | `+1.1897` | **`+1.1801`** | `+0.0052 ± 0.0017` (`0.089`) | `PPP` | **`−0.0096 ± 0.0019` (`0.038`)** |

- **Verdict against pre-registered §6 rule (split — honest disclosure):**
  1. **Collective gel-bilayer order shift (`LJ`, `Angle`, `Potential`, `Density`, `S_CG`, `chol_tilt`) — CLEARED at `p=4`:** All six pass the §6 criterion cleanly (`p4 − outer` indistinguishable from zero; `p4 − p8` reverses by `+91.4` `LJ`, `+23.7` `Angle`, `−0.367` `Density`, `−0.0084` `S_CG`), pinning the `p=8` ordering shift to `GMX5X_PRUNE=8` rather than core `V70` physics.
  2. **Conserved-energy drift — §6 prediction REFUTED in the favorable direction:** `p=4` drops the excess drift by two-thirds (`+0.0148 → +0.0052 kJ/mol/ns/bead`, `p4 − p8 p = 0.038`), falsifying our `p=1`-based prediction that drift would stay `+1.190`.
  3. **`Improper Dih.` — PARTIAL (halved & `3/3` PASS, but small negative sign persists):** Raw `p=4` values are `62.055, 62.321, 62.850` (deltas `[−2.086, −0.317, −0.538]`, mean `62.408`, `−0.980 ± 0.556` vs `outer`, `p = 0.22`). Across all `10` `50 ns` runs (`outer 3 + p8 3 + p4 3 + p1 1`), all `7/7` `V70` trajectories fall below their paired `stock-outer` (Welch `p = 0.0512`), and conditioning on `S_CG` (`df = 7`) yields `c_nat = −1.16 ± 0.49 kJ/mol` (`t = −2.36, p = 0.0503`), whereas `Angle` (`−1.43 ± 3.58`), `LJ` (`−8.46 ± 15.02`), and `Density` (`+0.08 ± 0.10`) are all zero at equal `S_CG`. In `opus_chol`, `dMean_deg ≈ 0°` (`−0.14°..+0.09°`), `dSD_deg` shrinks from `−0.31°` (`p=8`) to `−0.045°..−0.114°` (`p=4`), `v2026.4`/`v2025.6` `p=4` halves converge toward zero (`−2.40 → −0.51`, `−3.17 → −1.06`), and `stock-outer` itself has tilt-conditioned residuals spanning `−2.15` (`main`) to `+1.32` (`v2026.4`). **This small `~−1.0 kJ/mol` (`−1.5%`) `Improper Dih.` tendency remains explicitly disclosed as unresolved at `n = 3–7`.**

### 7.2 Same-State Stock CPU Rescore (`26/26`) & Final-`.cpt` Integrals

- **Full-precision step `2.5M` checkpoint residuals (`saved − stock CPU`, worst `max_abs`, `kJ/mol`):**
  - `native (n = 7)`: `Improper Dih. = 1.91e-5`, `Angle = 0.00171`, `Bond = 0.00293`, `LJ (SR) = 0.09375`, `Potential = 0.09375`, `Coulomb (SR) = 0.0`.
  - `stock GPU (n = 6)`: `Improper Dih. = 1.53e-5`, `Angle = 0.00146`, `Bond = 0.00317`, `LJ (SR) = 0.1875`, `Potential = 0.1875`, `Coulomb (SR) = 0.0`.
  - `101`-frame `.xtc` residuals are identical between native and stock (`Imp_mean ∈ [−0.039, +0.011]`, `rms = 0.11–0.17`; `LJ_mean ∈ [−3.18, −1.94]`, `rms = 4.0–4.9`). **Eliminates any same-state energy accounting or force-field mismatch.**
- **Final `.cpt` integral means (`kJ/mol`, `50 ns`; `T0 = SC_LIPID`, `T1 = W`, `T0+T1+Baro+ΔEtot == dEcons`):**
  - `stock-outer (3)`: `T0 = +95,441`, `T1 = −84,000`, `T0+T1 = +11,440`, `Baro = +297,245` (`96.3%` of `dEcons = +308,940`).
  - `V70 p=4 (3)`: `T0 = +76,523`, `T1 = −63,940`, `T0+T1 = +12,583` (`+1,143`), `Baro = +297,691` (`+446`, `+0.15%`), `dEcons = +310,300` (`+1,360`).
  - `V70 p=8 (3)`: `T0 = +83,450`, `T1 = −69,677`, `T0+T1 = +13,774` (`+2,334`), `Baro = +298,990` (`+1,745`, `+0.59%`), `dEcons = +312,822` (`+3,882`).
  - `V70 p=1 (1)`: `T0 = +108,321`, `T1 = −92,391`, `T0+T1 = +15,930`, `Baro = +296,575`, `dEcons = +312,918`.
  - `stock-tuned (3)`: `T0 = −177,462`, `T1 = −523,338`, `T0+T1 = −700,800` (`−712k` off `stock-outer`), `Baro = +296,479`, `dEcons = −403,967`.
