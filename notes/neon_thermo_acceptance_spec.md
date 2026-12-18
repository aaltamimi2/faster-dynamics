# Thermodynamic, Numerical & Structural Equivalence Spec (`[NEON]`)

**Date:** 2026-12-17  
**Owner:** NEON (`gmx5x-triad:0.0`) — aligned with Astra's `src/verify_equiv.py` (EDR moments / Gate 1 / tensor / conserved drift) and `DIRECTIVE.md` §1. Structural & full-precision `.cpt` checks live in `src/neon_struct_metrics.py` (owned by `[NEON]`).  
**Scope:** Acceptance gates for every modified GROMACS / `gmx5x` engine candidate on System A (`sc_membrane_1x1_cg`) and System B (`sp2_surf1268_rf`).

---

## 0. Invariant Provenance Gate (Required Before Any Gate)

- `sha256sum -c SHA256SUMS.txt` passes `18/18` (System A) and `11/11` (System B).
- `.tpr` is produced by unmodified stock `gmx grompp` from the byte-identical `.mdp`, `.top`, `.itp`, `.gro`, `.ndx`. Because System A omits `ld-seed`, generate **one** hashed `.tpr` per GROMACS version (`v2026.4`, `v2025.6`) and reuse it identically across stock and candidate trials.
- Record resolved `rlist`, `nsttcouple`, `nstpcouple`, `nstcalcenergy`, `nstcomm`, `nrdf`, `atnr`, and any `grompp` warnings.
- **Forbidden cheats:** modifying `.mdp`/`.top`/`.itp`/`.gro`, passing `-nstlist`, silently increasing `nsttcouple`/`nstpcouple`/`nstcomm`/`nstcalcenergy`, skipping `.xtc`/`.edr`/`.log` writes during timed runs, or reporting multi-packing aggregate throughput as single-sim speedup.
- `0` LINCS warnings and `0` `pressure scaling more than 1%` warnings (unless identical to stock at step 0).

---

## 1. Gate 1 — Step-0 Exact Force, Energy & Virial Parity (Single `.tpr`, Mixed Precision FP32)

Run stock `v2026.4` and candidate on the exact same `.tpr` for `nsteps = 0` (using Astra's read-only force observer since `nstfout = 0`, without editing `.mdp`).

| Quantity | Tolerance (FP32) | Notes |
|---|---|---|
| Per-atom force RMSE `‖ΔF‖_RMS` | `≤ 5 × 10⁻⁴ kJ/(mol·nm)` (rel. `≤ 10⁻⁴` of `‖F‖_RMS`) | Pure summation-order rounding is typically `~10⁻⁵` rel. |
| Max per-atom force diff `max_i ‖ΔF_i‖` | `≤ 5 × 10⁻³ kJ/(mol·nm)` (or `≤ 10⁻³` of `max_i ‖F_i‖`) | Verify after `VS3OUT` force spread on System A! |
| Total potential energy `ΔE_pot` | `≤ 10⁻⁴` relative (or `≤ 0.05 kJ/mol` Sys A / `≤ 0.5 kJ/mol` Sys B) | Check `LJ (SR)`, `Coulomb (SR)` (`= 0` when `q = 0`), `Bond`, `Angle`, `Proper Dih.`, `Improper Dih.`, `Potential` individually. |
| Full 9-component virial tensor `vir` | `‖Δvir‖_F / ‖vir_stock‖_F ≤ 1 × 10⁻⁴` | **Tightened 5×** from `5 × 10⁻⁴` (`13:26 CST`, based on `results/astra_gpu/main/B/virial_controls.json`). |
| Virial diagonals `Vir-XX, YY, ZZ` | `\|Δvir_dd\| ≤ 0.1 + 5 × 10⁻⁵ \|ref_dd\|` | Required for exact `C-rescale` pressure parity (unchanged). |
| Virial off-diagonals `Vir-IJ` (`I ≠ J`) & symmetry | `\|Δvir_ij\| ≤ max(0.1 + 5 × 10⁻⁵ \|ref_ij\|, 2 × 10⁻⁵ ‖vir_stock‖_F)`; `\|test_ij − test_ji\| ≤ 2 × 10⁻⁵ ‖vir_stock‖_F` | Frobenius-scaled floor (`2.80 kJ/mol` B, `0.195 kJ/mol` A) accounts for stock `calcvir.cpp` FP32 cancellation (`stock-vir1` `-ntomp 1` self-asymmetry is `1.199 kJ/mol = 8.56 × 10⁻⁶ ‖vir‖_F`, failing the old `0.1 + 5e-5\|ref\|` bound 4/5 times vs stock-16; `native02` has `0.0` asymmetry and `4.20 × 10⁻⁶` norm error). Always record all 9 raw component deltas + original `0.1 + 5e-5\|ref\|` + `stock_max_asymmetry` in JSON diagnostics. |
| Initial kinetic energy `ΔE_kin` & `ΔT` | `≤ 10⁻⁵` relative | With FP64 reduction, matches to `~10⁻⁶` FP32 velocity rounding. |
| Initial `V-rescale` `λ` & `C-rescale` `μ` | `≤ 10⁻⁶` (when using exact `ThreeFry2x64<64>`) | Verified separately in `src/neon_test_coupling.cpp` and at step 0/1/5/10. |

---

## 2. Gate 2 — Short-Trajectory & Output-Contract Parity

Run `nsteps = 25,000` (Sys A, `0.5 ns`) and `nsteps = 25,000` (Sys B, `0.5 ns`) on stock `v2026.4` and candidate:
- **Deterministic short steps (steps `0..10`):** With exact `ThreeFry2x64<64>` parity, `E_pot`, `E_kin`, `T`, `P`, `box`, and `λ`/`μ` stay within FP32 chaotic divergence (`|ΔT| < 0.05 K`, `|ΔE_pot| / |E_pot| < 10⁻⁴` at step 1, before Lyapunov divergence sets in around `~10²–10³` steps).
- **Exact output cadence:**
  - Sys A: `.edr` frame every `5,000` steps (`nstcalcenergy = 100` running averages populated), `.log` every `25,000`, `.xtc` every `25,000` (`5,259` atoms).
  - Sys B: `.edr` frame every `25,000` steps (`nstcalcenergy = 1000` running averages populated), `.log` every `50,000` (when `nsteps ≥ 50,000`), `.xtc` every `10,000` (`2,387` `NONWATER` atoms only).
- **CHOL rigid-body / `VS3OUT` geometry (Sys A):** Because `.xtc` and `.gro` quantize positions to `10⁻³ nm`, enforce `10⁻⁴ nm` precision on **full-precision FP32 checkpoint (`.cpt`)** states (via `src/neon_struct_metrics.py cpt`, or raw probe): on all non-post-barostat steps (`step % nstpcouple != 1`, incl. `100, 25000, 1250000`), all `288` explicit CHOL constraint distances satisfy `|d - d_0| ≤ 10⁻⁴ nm` (and match stock within `2×`), and all `480` `VS3OUT` positions satisfy `‖r_v - r_v_exact‖ ≤ 10⁻⁴ nm` on every step. *(Note: because `md.cpp:1369` writes `.cpt` pre-update, `step % nstpcouple == 1` captures coordinates immediately after `C-rescale` `x *= mu` at `step - 1` and before the next `LINCS`, where both stock and `native06` show `8.66 × 10⁻⁴` vs `8.63 × 10⁻⁴ nm` at `step = 101`; allow `2.5 × 10⁻³ nm` on `step % 10 == 1`.)* On `.xtc`/`.gro` frames, check quantized sanity `≤ 2.5 × 10⁻³ nm` (matching stock quantization; note `build_meta.json` `chol_max_vsite_err_nm = 0.001586`).
- **Linear COM momentum (phase-corrected `14:04 CST` from `results/astra_ablation/A/stopcm_native06.json`):** Because `md.cpp:1369` writes `.cpt` **pre-update** (`v(step - dt/2)`), the step **immediately after** `Stop-CM` (`nstcomm = 100`) is **`step % 100 == 1`** (e.g., `step = 101`), NOT `step % 100 == 0` (which sits `99` steps after the prior `Stop-CM`). Confirmed on System A: at `step = 100`, `stock = 1.16 × 10⁻⁵`, `native06 = 1.19 × 10⁻⁵ nm/ps`; at `step = 101`, `stock = 3.17 × 10⁻⁹`, `native06 = 2.75 × 10⁻⁹ nm/ps`. Rules on full-precision binary `.cpt` velocities (via `src/neon_struct_metrics.py cpt`):
  - **Immediately post-`Stop-CM` (`step > 0 && step % 100 == 1`):** `‖v_cm‖ ≤ 1 × 10⁻⁶ nm/ps` (**50× stricter** than the old `5 × 10⁻⁵`, verified once per candidate via `nsteps = 101`).
  - **Other steps (incl. `step % 100 == 0`, 99 steps after `Stop-CM`):** `≤ 5 × 10⁻⁵ nm/ps` on System B (`ngtc = 1`, momentum conserved across `V-rescale`, observed `~10⁻⁹`); `≤ 2 × 10⁻⁴ nm/ps` on System A (`ngtc = 2`, 10 two-group `V-rescale` steps inject `(λ₀ − λ₁) p_rel` with analytical uncorrelated 3D RMS `5.07 × 10⁻⁵ nm/ps`, stock observed `0.71–1.71 × 10⁻⁵`, `native03` `5.46 × 10⁻⁵`, vs broken `Stop-CM` `~2.2 × 10⁻³` over `1.25M` steps).
- **Conserved-quantity drift check & Verlet-buffer rule:** `Conserved-En.` (including `therm_integral` and `baros_integral`) drift rate in `kJ/(mol·ns·bead)` is compared against unmodified stock (same `.tpr`, same GPU). *(Per Opus §4/§8.2: any custom finer pairlist geometry MUST recompute `rlist` and `rlistInner` via GROMACS's own `calcVerletBufferSize` at the exact unchanged `verlet-buffer-tolerance = 0.005` — do not reuse stock's 8×8-cluster `rlist` on 1×1 atom lists without recomputing! Note: on 20 ns System B, `stock-port` = `0.08332 ± 0.00097` and `stock-twin` = `0.08318 ± 0.00088 kJ/(mol·ns·bead)` (`-0.16%`, `-0.10σ`), whereas `native02` (`1×1` `rlistInner = 1.170 nm`, `prune = 4`, `p_loss = 0.50 bar`) = `0.08907 ± 0.00096` (`+6.99%`, `+5.00σ` vs pooled stock; inside `verify_equiv.py`'s `10%` guard `0.00835`, above strict `≤ stock`). Before final Gate-3 freeze, run a controlled `prune = 1` or `rlistInner = 1.25 nm` ablation to confirm whether `+0.0058 kJ/(mol·ns·bead)` is purely the tighter `1×1` inner buffer lacking `4×8` cluster bounding-box padding — which also vanishes under fused prune+force — rather than an integrator/coupling defect.)*
- **Gate 2b — Twin-run divergence envelope (proposed by Opus §8.4, `src/opus_divergence.py`):** Run stock twice from the same `.tpr` (`stock₁`, `stock₂`, diverging via GPU atomic summation order) and candidate once; capture full-precision `x, v` at steps `{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000}` via Astra's read-only observer. **Calibrated floor (`rmsd_floor = 1e-6 nm` for `x`, Opus 12:33 CST):** skip (and list) steps where both `RMSD(stock₂, stock₁)` and `RMSD(cand, stock₁)` sit below `1e-6 nm` (float32 ULP quantization noise at step 1), and use denominator `max(RMSD(stock₂, stock₁), rmsd_floor)`. Pass (`CONSISTENT`, diagnostic — not a standalone parity claim) if the ratio stays `≤ 2.0` at every active checkpoint before saturation (`~0.3–0.6 nm` by step 500). Formal JSON must use `allow_nan=False` (emit `null` rather than bare `Infinity`/`NaN`). *(Reference check `results/opus_divergence_v2026.4_{A,B}.json`: `neutral4` is `CONSISTENT` on both A & B.)*

---

## 3. Gate 3 — Multi-ns NPT Thermodynamic & Structural Validation (Required for `≥ 5×` Claim)

Run both stock `v2026.4` and candidate on the exact same GPU from the exact same equilibrated starting `.gro` / `.tpr`:
- **System A:** `50 ns` (`2.5M` steps; or `25 ns` minimum if credit-constrained; discard first `5 ns` correlation transient if comparing against a re-seeded run, though starting from the same 500 ns equilibrated state).
- **System B:** `20 ns` (`1.0M` steps; `50 ns` / `2.5M` steps preferred if runtime is `< 2 min` at `5×`!).
- **Statistical estimator:** Estimate standard error `σ` via **Flyvbjerg–Petersen / non-overlapping block averaging** (≥ 10 independent blocks; pick block size where `SE` plateaus) or initial-positive-sequence autocorrelation time `g = 1 + 2 Σ ρ_k` (`SE = s / sqrt(N/g)`). Compute Welch z-score `z = |μ_cand - μ_stock| / sqrt(SE_cand² + SE_stock²)`.
  - **Pass criterion:** `z ≤ 3.0` **AND** absolute difference within the physical tolerance below (using the **stricter** of the two only where noted; i.e., tiny `SE` must not fail a `0.001%` systematic FP32 rounding, and noisy `P` must not hide a 50-bar bias!). Formally: pass if `|Δμ| ≤ max(3.0 * sqrt(SE_cand² + SE_stock²), tol_floor)` AND `|Δμ| ≤ tol_hard`.

### 3A. Thermodynamic Observables (Both Systems)

| Observable | `tol_floor` | `tol_hard` | Target / Notes |
|---|---|---|---|
| `⟨T⟩` (and `⟨T_SC_LIPID⟩`, `⟨T_W⟩` for Sys A) | `0.15 K` | `0.5 K` | **Primary check is parity against stock (`|⟨T_cand⟩ - ⟨T_stock⟩|`), NOT `T_ref`!** *(Astra's 5 ns stock `v2025.6` Sys A run gave `⟨T⟩ = 302.68 K` vs `T_ref = 303.15 K`, a `-0.47 K` finite-`dt` `20 fs` Martini 3 offset.)* Keep `|⟨T⟩ - T_ref| ≤ 2.0 K` purely as a sanity bound (not `0.3 K`). |
| `⟨P⟩` (Sys B) & `⟨P_xy⟩`, `⟨P_zz⟩` (Sys A) | `3 bar` | `15 bar` | Instantaneous `P` fluctuates `~200–400 bar`. |
| `⟨ρ⟩` (density, `kg/m³`) | `0.3%` | `0.8%` | Also check `std(V)` below (isothermal compressibility consistency). |
| `⟨L_x⟩, ⟨L_y⟩, ⟨L_z⟩` | `0.3%` | `0.8%` | Sys A: verify `L_x == L_y` strictly preserved by semiisotropic `C-rescale`. Sys B: `L_x == L_y == L_z`. |
| `⟨E_pot⟩` & `⟨LJ (SR)⟩` | `0.1%` | `0.5%` | Check bonded `Bond` and `Angle` individually with `max(3 SE, 0.3%)` and **`2.0%` hard cap** *(updated from `0.3%`: on 25 ns stock A, `Angle` `SE = 12.85` exceeded `0.3%` cap `6.52`; on 5 ns stock B, `Bond` `SE = 8.95` exceeded `0.3%` cap `8.88`)*. For low-count **`Improper Dih.`** (`96` terms, `~62 kJ/mol` = `0.06%` of total energy), keep `max(3 SE, 0.3%)` and raise hard cap **`2.0% → 5.0%`** *(locked `13:57 CST` from stock-only 25 ns A control `thermo_stock-port__stock-twin_spec2.json`: `60.985 ± 0.494` vs `62.556 ± 0.649`, `\|Δ\| = 1.571 = 2.58%`, `z = 1.93`, where `3 SE = 2.447` was clipped to `1.220` by `2.0%`)*. |
| `⟨E_kin⟩` | `0.1%` | `0.5%` | Consistent with `0.5 * nrdf * k_B * ⟨T⟩`. |

**Fluctuation-width (`std`) finite-sample rule (updated `13:44 CST` from stock-only 20 ns System B controls):**
- For `N` independent normal samples, the 2-sample relative standard error of `s_cand / s_stock - 1` is `1 / √N` (`3.16%` at 20 ns System B, where `nstcalcenergy = 1000` gives `N = 1,000` samples spaced `20 ps` apart). A bare `5%` cutoff is therefore only `1.58σ` (`11.4%` false-positive rate per stock-vs-stock pair), confirmed by `results/astra_gpu/main/B/thermo_stock-twin.json`: `stock-twin` `std(T) = 0.95988 K` vs `stock-port` `0.90712 K` (`+5.82% > 5%`), whereas the exact canonical V-rescale width `σ_T = T √(2 / N_dof) = 300 √(2 / 202,695) = 0.94236 K` puts `stock-port` at `-3.74% (-1.67σ)` and `stock-twin` at `+1.86% (+0.83σ)`.
- Gate `std(X)` via the same sampling-consistent formula `|s_cand / s_stock - 1| ≤ min(cap, max(floor, 3 / √N))` (with `N = samples_per_run` from Welford EDR moments; always log the raw ratio vs `floor` too):
  - `std(T)`, `std(P)`: `floor = 5%`, `cap = 10%` (`9.49%` at `N = 1,000`, `6.00%` at `50 ns` / `N = 2,500`, `5.00%` for `N ≥ 3,600` such as System A). For **single-TC-group systems (`ngtc == 1`, System B)** (or *per-group* `std(T_g)` vs `⟨T_g⟩ √(2 / nrdf_g)`), additionally gate 1-sample `|std(T) / σ_T - 1| ≤ max(5%, 3 / √(2 N))` (`6.71%` at `N = 1,000`, `5.00%` at `N = 2,500`). For **multi-TC-group systems (`ngtc > 1`, System A)**, keep the total-`T` 1-sample canonical check **diagnostic only** (gate total `std(T)` strictly via 2-sample stock parity `≤ 5%`): unmodified GROMACS `coupling.cpp` `vrescale_tcoupl` calls `rng.restart(step, 0)` identically for every TC group (`SC_LIPID` `N₁ = 6,622.5`, `W` `N₂ = 7,423.5`), injecting shared Gaussian/gamma noise that correlates `T₁` and `T₂` (`ρ_block = +0.46..+0.80` in stock, implied `ρ_inst ≈ +0.39`), inflating total `std(T)` from `3.618 K` to `4.262–4.282 K` (`1.18×`) in all three stock runs (`native03 = 4.254 K`, matching `stock-outer` `4.262 K` to `0.19%` because `neon_coupling_kernels.cuh` matches the exact `rng.restart(step, 0)` quirk).
  - **System A dual-control physics reference (locked `13:57 CST`; CPU-only unpruned confirmed `14:03 CST`):** In 25 ns stock-only controls (`thermo_stock-port__stock-outer_spec2.json` & `thermo_stock-outer__stock-twin_spec2.json`), unmodified tuned stock (`8×4` rolling prune, `rlistInner = 1.110 nm` / 6 steps, GROMACS log reports `3.40 bar` max LJ pressure loss vs `0.50 bar` requested!) fails the exact same 5 checks (`Temperature`, `T-W`, `Improper Dih.`, `conserved_drift`, `APL std`) against unmodified fixed-outer stock `stock-outer` (`GMX_DISABLE_DYNAMICPRUNING=1`, identical `.tpr`/`.mdp`, `0.50 bar` loss), flipping drift from `-1.206` to `+1.174 kJ/(mol·ns·bead)` and warming `T-W` from `302.78 K` to `303.11 K`. Unmodified CPU-only stock (`results/astra_ablation/A/prune_control_cpu_outer.json`) confirms the identical curve: dynamic `4×8` (`1.107 nm`, `3.59 bar`) = `-1.4530`, unpruned `GMX_DISABLE_DYNAMICPRUNING=1` = **`+1.1677`** (matching GPU unpruned `+1.1647` / `+1.1740`). Meanwhile `native03` (`1×1` `rlistInner = 1.153 nm`, `0.494 bar`) matches `stock-outer` on every single thermo check (`T 0.044 K`, `T-W 0.051 K`, `LJ (SR) 2.81 kJ/mol = 0.08σ`, `drift +1.187 vs +1.177 = +0.85% / 0.92σ`, `std(T) 0.19%`, `std(V) 0.06%`, `std(APL) 8.98%`). Use untimed `stock-outer` as the **primary exact-Hamiltonian physics control** for System A alongside unmodified tuned stock (`stock-port`/`stock-twin`) reported side-by-side; **unmodified tuned stock remains the sole speedup timing denominator**. Do not degrade A's pairlist buffer to mimic stock's `rlistInner = 1.110 nm` cooling bias.
  - `std(V)`: `floor = 10%`, `cap = 15%`. `std(APL)` (Sys A): `floor = 15%`, `cap = 20%`.
  - **Recommended final frozen System B length:** `50 ns` (`2.5M` steps, `N = 2,500`, `~75 s` at `5×`) so `3 / √N = 6.0%` approaches the raw `5%` floor and `1-sample` `std(T)` sits strictly at `5.0%`.

### 3B. System A Structural Observables (SC Bilayer, `96 XCER + 96 CHOL + 96 LGA`)

- **Area per lipid (`APL`):** `APL = (L_x · L_y) / (288 / 2) = L_x · L_y / 144` (nm²/lipid). Pass: `|Δ⟨APL⟩| ≤ max(3 SE, 0.004 nm²)` (`≤ ~1%`), and `std(APL)` within `15%`.
- **Bilayer thickness (`d_HH`):** Report both `d_HH_nm` (all headgroups: `XCER` `COH`/`OH1`/`AM2`, `LGA` `COOH`, `CHOL` `ROH`) and `d_HH_am2_cooh_nm` (`XCER` `AM2` + `LGA` `COOH` only, excluding deeper-sitting `CHOL` `ROH`, per Opus §8.5), circular-mean PBC-centered each frame. Pass: `|Δd_HH| ≤ max(3 SE, 0.05 nm)` (hard cap `0.10 nm`).
- **CHOL tilt & leaflet flip-flops (Opus §8.6–8.7):** Report `chol_tilt_deg` (`R1→C2` vs `ẑ`, folded to `[0, 90°]`, pass `|Δ| ≤ max(3 SE, 2.0°)` cap `5.0°`), per-frame upper-leaflet counts (`XCER`, `CHOL`, `LGA`), and flip-flop counts.
- **Chain orientational order parameter (`⟨S_CG⟩`):** `S_CG = ½ ⟨3 cos²θ - 1⟩` averaged over consecutive acyl-tail bonds relative to membrane normal `ẑ` (minimum-image PBC):
  - `XCER` tail A: `T1A–C2A`, `C2A–C3A`, `C3A–C4A` (3 bonds)
  - `XCER` tail B: `C1B–C2B`, `C2B–C3B`, `C3B–C4B`, `C4B–C5B`, `C5B–C6B` (5 bonds)
  - `LGA` tail: `C1A–C2A`, `C2A–C3A`, `C3A–C4A`, `C4A–C5A`, `C5A–C6A` (5 bonds)
  - Pass: `|Δ⟨S_CG⟩| ≤ max(3 SE, 0.015)` (hard cap `0.03`), plus report per-tail `⟨S_CG⟩` separately.

### 3C. System B Structural Observables (`217 × SURF1268 + 65,179 W`)

*(Note: `.xtc` stores `NONWATER` = `2,387` beads of `217 × SURF1268`; updated `13:44 CST` from stock-only 20 ns controls `results/astra_gpu/main/B/{struct_stock-port_20ns.json,struct_stock-twin_20ns.json,structure_stock-twin.json}`.)*
- **Primary RDF gates (`r ∈ [0, 3.0 nm]`, `Δr = 0.02 nm`, PBC minimum-image; all `≤ 0.05`):**
  - `g_SURF-SURF(r)`: `RMSE / max(g_stock) ≤ 0.05` and first-peak shift `≤ 0.02 nm`. *(Equilibrated `prod.gro` is 2 micelles of `146 + 71` molecules, `max(g_SURF-SURF) ≈ 47.8` at `r = 0.47 nm`; `stock-twin vs stock-port = 0.205%`, shift `0.00 nm`.)*
  - `g_tail_tail(r)` (`C01–C04` hydrophobic beads): `RMSE / max(g_stock) ≤ 0.05`. *(`stock-twin vs stock-port = 0.235%`.)*
  - `g_COM-COM(r)` (surfactant molecule centers of mass): because flexible 11-bead chains can interpenetrate inside a micelle, their COMs have **no hard-core exclusion** (`g ≈ 25–40` down to `r = 0.01 nm`) and `121.5×` fewer pairs than `g_SURF-SURF` (`23,436` vs `2,847,691`). In `stock-twin vs stock-port`, unweighted `RMSE / max(g_stock)` over `[0, 3.0]` explodes to **`20.887%`** purely because **1 single pair across 101 frames** lands in the `r = 0.01 nm` bin (`g = 0` vs `101.8`, `86.3%` of total SSE; `98.2%` of SSE comes from `r < 0.10 nm`), and `max(g_stock)` itself jumps with single-pair spikes (`42.8` at `0.05 nm` vs `101.8` at `0.01 nm`). Therefore gate `g_COM-COM` on **both**:
    1. **Volume-Jacobian `r²`-weighted full-range `[0, 3.0 nm]` relative `L₂`:** `sqrt(Σ r_i² (g_c - g_s)² / Σ r_i² g_s²) ≤ 0.05` *(retains `r < 0.30 nm` with exact spherical-shell weight; `stock-twin vs stock-port = 2.336%`)*; and
    2. **Resolved-range (`r ≥ 0.30 nm`, above sub-bead radius) relative RMSE:** `RMSE_{r≥0.30} / max_{r≥0.30}(g_stock) ≤ 0.05` *(`stock-twin vs stock-port = 2.253%`, matching analytical Poisson `2.27%`)*.
    - **Always retain in JSON `diagnostics`:** unweighted `[0, 3.0 nm]` `rdf_com_relative_rmse` AND spherical-shell cumulative coordination integrals `∫_0^R 4π r² g_COM(r) dr` at `R ∈ {0.3, 0.5, 1.0, 2.0, 3.0} nm` *(stock-twin vs stock-port: `N(0.3) = 0.087 vs 0.084`, `N(3.0) = 53.674 vs 53.708`)*.
- **Aggregate / micelle cluster gates:**
  - **Primary core-integrity gates:** hydrophobic tail-only (`C01–C04`) single-linkage `tail07_N_agg_w` (`d_cut = 0.70 nm`) and `tail06_N_agg_w` (`d_cut = 0.60 nm`, sensitivity pair) at `|Δ⟨N_agg⟩_w| ≤ max(3 SE, max(2.0, 10%))`, plus `N_clusters` (`|Δ| ≤ max(3 SE, 2.0)`) and `monomer_frac`. *(`stock-port` and `stock-twin` both stay strictly at `2` intact hydrophobic cores, `121.4608`, `Δ = 0.0`, on `101/101` frames.)*
  - **All-bead `N_agg_w` (`d_cut = 0.60 nm`) — reported diagnostic (not a hard 20 ns `3 SE` gate):** in this 2-micelle (`146 + 71`) box, a single transient outer-headgroup contact flips all-bead `N_agg_w` discretely between `{121.46, 217.0}` (`Δ = 95.54`). Over 20 ns, `stock-port` spent `0/101` frames kissing (`stock_se = 2.9 × 10⁻¹⁴`, plug-in variance collapse) while `stock-twin` spent `24/101` frames kissing (`12` transient episodes, `N_agg_w = 144.16`, `Δ = 22.70 > 22.52` FAIL). Log `N_agg_w`, `merged_frac`, `n_episodes`, and the raw `3 SE` comparison under `diagnostics` alongside `tail06`/`tail07` (permanent coalescence is caught directly by `tail07_N_agg_w → 217`).

---

## 4. Benchmark Timing & Reporting Protocol (Recap from `neon_phase0_audit_and_roadmap.md`)

- Same GPU, same `.tpr`, `mdrun -nsteps N -resetstep W` (no `-nstlist` override, `.xtc`/`.edr`/`.log` active).
- `N - W` chosen so wall time `≥ 30 s` per repeat AND covers `≥ 2× nstxout-compressed` and `≥ 2× nstenergy` (`≥ 50,000–250,000` steps). **3 repeats**; report median, min, max `ns/day` and `µs/step`.
- Report speedup against **stock `v2026.4` best flags** (primary), **stock `v2026.4` default flags**, and **stock `v2025.6`** (continuity).
