# Four-Architecture Stock GROMACS `2026.4` vs Patched (`V71.3`) Comparison (`2026-12-19`)

This directory publishes the machine-readable four-GPU stock-vs-patched summary (`stock_vs_patched_4arch_comparison.json`) complementing the official same-host paired tables in [release/tables/table2_performance.md](../../release/tables/table2_performance.md) and [release/figures/measured.csv](../../release/figures/measured.csv).

## Summary of Pairing Classes

1. **Official same-host paired (`release/tables/table2_performance.csv`, 8/20 matrix cells):**
   - Exact same GPU (`gpu_uuid_hash`), exact overnight `tpr_hash`, fairly tuned stock GROMACS `2026.4` (`S`), `6` measured speed blocks (`>= 40 s` each, `reset_step >= 5000`), and step-invariant config verification:
     - **RTX 4090 (`R1`, `sm_89`):** `A` `9.855x [8.930, 10.875]`, `B` `8.255x [7.871, 8.658]`, `W32768` `8.207x [7.651, 8.803]`, `M` `10.076x [9.437, 10.759]` (plus `R1 Y` `n = 5` same-host `8.324x [7.842, 8.835]`, block 6 cap-deferred).
     - **RTX 5090 (`K1`, `sm_120`):** `A` `9.337x [9.315, 9.360]`, `B` `11.163x [10.971, 11.358]`, `W32768` `9.432x [9.362, 9.503]`, `Y` `11.366x [11.273, 11.459]` (plus `K1 M` extra `10 ns` `S` vs `100 ns` `P10`: `11.985x`).
   - All 8 official cells remain labeled `TIMING ONLY` (`science = SCREEN`) pending full `100 ns` stock physics ensembles (`G4`).
2. **Fallback-host descriptive baselines (`G1` RTX 3090 `sm_86`, `H1` H100 NVL `sm_90`):**
   - Original `G1` and `H1` hosts were unresumable after overnight stop; stock `2026.4` baselines ran on fresh unshared same-architecture GPUs (`G1`: `5.71x-7.77x`; `H1`: `4.82x-5.53x` on GPU-update systems and `3.68x` lower bound on CPU-update `A` where fallback `H1` ran stock on a faster 5.6 GHz Zen 5 CPU).
   - Fallback-host receipts are intentionally excluded from `release/tables/table2_performance.csv` so `release/` preserves strict same-host / exact-TPR identity.
3. **Short-window (`10-45 ns`) thermodynamic comparison (`S` `[2, T_end]` vs overnight `P` `[20, 100 ns]`):**
   - All 20 host x system stock trajectories were `100%` finite (`all_finite = true`).
   - Unbonded `W32768` passed the `0.20%` half-split stabilization gate on `4/4` architectures (`|d_rho| <= 0.036%`, `|d_Pot| <= 0.031%`). Bonded systems (`A`, `B`, `M`, `Y`) triggered the `0.20%` gate almost exclusively on small solute `Bond`/`Angle` sub-terms (`< 2%` of total `Potential`), while bulk `Potential` and density agreed closely across all 4 CUDA generations (`B`: `|d_rho| <= 0.018%`, `|d_Pot| <= 0.033%`; `M`: `|d_rho| <= 0.011%`, `|d_Pot| <= 0.020%`; equilibrated `G1`/`H1` `Y`: `|d_rho| <= 0.018%`, `|d_Pot| <= 0.063%`; `A`: `|d_rho| <= 0.118%`, `|d_Pot| <= 0.259%`).
   - On `R1 Y` and `K1 Y`, stock started from the dispersed `prod.tpr` (capturing early self-assembly over `[2, 20-45 ns]`); starting stock from the 100-ns-equilibrated checkpoint on `G1 Y` and `H1 Y` converges `S` and `P` directly.

## Verification

```bash
(cd results/public_4arch_stock_20261219 && sha256sum -c SHA256SUMS.txt)
```
