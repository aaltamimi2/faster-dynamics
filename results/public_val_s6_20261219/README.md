# `VAL-S6` Bilayer Drift Decomposition & `2×2` SC Membrane (`1.0 µs`) Validation (`2026-12-19`)

Independent audit verdict: **`PASS_WITH_NITS`** (`0` BLOCK, `15` disclosure-grade NITs; `1,328/1,328` archive checksums OK; `55/55` legs delivered across main + approved reruns `M1R`, `M5R`, `M6R` with all original nominal failure records retained verbatim).

## 1. Key Findings

1. **`C-rescale` Itô-calculus bookkeeping bias explains 95–99% of bilayer NPT conserved-energy drift (`opus_drift_decomp.json`, `legs_all_55.tsv`):**
   - GROMACS `mdlib/coupling.cpp` books only the first-order potential rescale term `baros_integral -= 2 sum_d (mu_dd - 1) Xi_dd`, omitting the `O(delta^2)` stochastic Born/kinetic terms.
   - Closed-form prediction `R = -(2 / 3 tau_p) * sum_c beta_c * cov(P_c, Xi_c)` is **whole-box constant (`1/N` per bead)**, proportional to `beta / tau_p`, and independent of `dt`, `nstpcouple`, pairlist, prune stride, or engine.
   - **Experimental verification:**
     - `M5R` (`NPT -> NVT`, stock `2026.4` exact list, `20 fs`): `A1` (`5,259` beads) drops **`103x`** (`+1.2029 -> +0.0117 kJ/mol/bead/ns`); `A2` (`20,540` beads) drops **`52x`** (`+0.3208 -> +0.0062`).
     - `M2` (`A1 -> A2`, `3.91x` atoms): per-bead drift drops **`3.99x`** (`+1.179 -> +0.295` on `P4`), constant whole-box barostat rate (`5,941` vs `5,988 kJ/mol/ns`).
     - `M4` (`tau_p 8 -> 16 ps`): barostat rate halves (`x0.492` on `A1`, `x0.489` on `A2`).
     - `M3` (pruning stride `P1/P4/P8/P9` + `V72D-slim D9`): flat `+1.175..+1.202`, matching static-list stock `L` (`+1.160`).
     - `M1R` (`1.0 us`, `tau_p = 4 ps`): measured/predicted `R = 1.007` (`Water_v4`: `12,124 vs 12,044`) and `0.995` (`SURF1319`: `11,552 vs 11,614`).
     - `M6R` (atomistic rigid TIP3P water, PME + SETTLE, isotropic `C-rescale`): stationary `1-2 ns` `Cons - Tot = 2,575` vs predicted `2,409 kJ/mol/ns` (`94%`), confirming this is a universal stock GROMACS `C-rescale` property.
     - `M5R` NVE (`20/10/5 fs`, exact list): integrator truncation at `20 fs` is `<= 0.007 kJ/mol/bead/ns` (`<= 0.6%` of NPT drift), below the mixed-precision floor.
2. **Stock `A1` negative drift traced to an upstream GROMACS dual-list pressure-budget knife-edge (`segments/`):**
   - In `9/15` `A1` stock `S` segments (and `7/20` `-append` chunks of the stock `2025.4` `1.0 us` `SURF1319` reference), stock dynamic pruning silently dropped its inner-list pressure bound to a `0.001 nm` buffer (`<= 3.6 bar`), creating `-15,000 kJ/mol/ns` energy loss (`-0.2 K` cold bias, `z = -4.8`).
   - On normal-buffer stock-S windows, **`20/20` regime-matched pairs (`17` patched, `3` `L`) sit inside `+/- 0.10 kJ/mol/bead/ns`** (`Delta -0.006 to +0.074`).
   - Our native engine (`V71.4-SC13`) fails closed rather than silently degrading; on `2x2` `A2`, `0/10` stock segments collapsed and all `5/5` `A2 vs S` & `3/3` `A2 vs L` pairs passed every descriptive band.
3. **`1.0 us` `2x2` SC Bilayer Pair (`Water_v4` + `SURF1319`) on `V71.4-SC13` (`m1r_vs_ref.tsv`):**
   - `A2W` (`Water_v4`, `20,540` beads, `ngtc=2`): `50,157 ns/day` (`28.7 min`), `20/20 LIQUID_OK`, `0` errors; vs `1.0 us` stock `2025.4` ref (`[2 ns, 1 us]`): Area `+0.002%` (`z +0.03`), Box-Z `-0.013%`, Density `+0.011%`, Potential `-0.0038 /bead` (`z -1.80`), `T +0.023 K`, Conserved drift `+0.6224` vs `+0.5988` (`Delta +0.024`).
   - `A2S` (`SURF1319`, `23,210` beads, `ngtc=3`): `46,459 ns/day` (`31.0 min`), `20/20 LIQUID_OK`, `0` errors; vs `1.0 us` stock `2025.4` ref: Area `+0.020%` (`z +0.26`), Box-Z `-0.023%`, Density `+0.003%`, Potential `-0.0023 /bead` (`z -1.01`), `T +0.045 K` (`-0.025 K` vs normal-buffer ref parts), Conserved drift `+0.5211` vs `+0.5027` on normal ref parts (`Delta +0.018`).
   - Same-GPU RTX 4090 `M2` descriptive rates on `A2`: `51.2-52.5k ns/day` (`V71.4-SC13 P4`) vs `11.8-12.0k ns/day` (stock `2026.4` `S`/`L`, `~4.4x`).
   - `V71.4-SC13` (`patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch`, SHA-256 `fc12647736f356b1f546f1011f8e1ee080434b30703e3082c3a975d43df773d2`) passed `tc3 Diag3` + `Full6` (`9.004e-9 < 1e-6`) and is `182/182` `sm_89` SASS byte-identical to `V71.4 O1` for `ngtc <= 2`.

## 2. Preserved Disclosures & Caveats

- Three original main-run defects (`M1` 1.0 s `/proc/<pid>/maps` race, `M5` `-maxwarn 0` vs `comm-mode = None`, `M6` `-bonded gpu` on SETTLE water) are preserved verbatim in the archive and repaired cleanly under separate prefixes (`m1r/`, `m5r/`, `m6r/`).
- Three `A1` stock `S` legs (`core.A1.D02`, `core.A1.D03`, `pressure.A1.D01`) finished with `gate_final_pass = False` (`rel_half:Box`) after their single pre-registered extension to `10 ns`.
- Pre-registered whole-window `A1` patched-vs-`S` conserved-rate match is `1/17` (`15/15` vs `L`; `20/20` on normal-buffer stock-`S` windows in `segments/regime_matched_pairs.tsv`).
- All `15` disclosure-grade audit NITs (`1` raw-log hostname, `6` 6-digit boundary ties, `8` one-barostat-event checkpoint bookkeeping lag at `t = 20 ns`) are retained verbatim in `summary.json`.
- Full `v4` SC penetration/order-parameter scoring (`N_ins`, `S_CG`, `h_nm`, `K_A`, `D_lat`) awaits external `v1`/`v2` helper scripts.

## 3. Verification

```bash
(cd results/public_val_s6_20261219 && sha256sum -c SHA256SUMS.txt)
```
