# [NEON] Independent Verlet-Buffer Energy-Drift & Pressure-Error Audit (`sm_89` VM CPU-Only)

- **Date / Time:** 2026-12-17, `16:27:36–16:27:42 CST` (6 s build+run; released early from `16:26:50–16:29:15 CST` CPU-only slot; **0% GPU untouched**; `.work/neon` deleted via `trap EXIT`).
- **Instance:** `66462082` (`gmx5x_dev_g1`), CPU-only execution against stock unmodified GROMACS `origin/main` (`05a553da8ab70cec2657bb669adbc3927ba42d64`) `build/main/lib/libgromacs.so`.
- **Source & Output SHA-256s:**
  - `src/neon_verlet_energy_audit.cpp`: `33d028241c6c9817a0b78bcb872ed6894765b88582f4a2e61c7cb89dc83b5893`
  - `results/neon_verlet_energy_audit_A.tsv`: `de10762ace1b3de4b0423dc0d4df9c01d6ef69e5e520db390e18977914c164ce`
  - `results/neon_verlet_energy_audit_B.tsv`: `4123838b1c9a58a1329afec59623c1b9dc0abef59f0987af80680b69a4f14247`
- **Build & Run:** Compiled with exact `build/main/compile_commands.json` flags for `calc_verletbuf.cpp` (mirroring `src/astra_budget.sh`), `-O2`, linked to `build/main/lib/libgromacs.so`. `RC=0` across all 4 parallel runs (`A`, `B` `1.843/1.257`, `B` `1.842/1.266`, and `B` `p_disable=0` cross-check).

## 1. Upstream Sentinel & Method Verification

Verified directly in `upstream/main/src/gromacs/mdlib/calc_verletbuf.{h,cpp}`:
- `calc_verletbuf.h:144`: `pressureTolerance` is "ignored when negative".
- `calc_verletbuf.cpp:1380`: `const bool limitPressureError = (pressureTolerance > 0);` (so both `-1` and `0` disable pressure limiting).
- `calc_verletbuf.cpp:1383`: `resolution = 0.001;` (nm).
- `calc_verletbuf.cpp:1511,1521`: `if (std::abs(drift) > ir.verletbuf_tol || (limitPressureError && presErr > pressureTolerance)) ib0 = ib;` returning `max(ir.rvdw, ir.rcoulomb) + ib1 * 0.001`.
- **Inversion method:** For any grid radius `r_nm`, 48-step log-space bisection on `ir.verletbuf_tol ∈ [1e-30, 1e2]` (`32 / 2^48 = 1.1e-13` decades, exact to FP32 `real`) with `pressureTolerance = -1` finds the smallest `tol` such that `calcVerletBufferSize(tol, -1) <= r_nm` (`e_up`), and brackets the `0.001 nm` discretization step via `e_lo = invert(r_nm + 0.001)`. Because `calcVerletBufferSize` rounds up on the `0.001 nm` grid, `e_up` equals `std::abs(drift(r_nm))` directly from stock GROMACS's own kinetic model (zero reimplementation drift).
- **Sentinel cross-check:** `GMX5X_PTOL_DISABLE=-1` vs `GMX5X_PTOL_DISABLE=0` produced **byte-identical** output across all 108 rows of System B (`diff -u` returned `IDENTICAL`).
- **Inversion self-check at `e_tol = 0.005 kJ/mol/ps/atom` (`1×1` energy-only outer):**
  - System A: `r = 1.362 nm` → `inv_check = 4.9021e-3` (vs `5.0000e-3`).
  - System B: `r = 1.789 nm` → `inv_check = 4.9990e-3` (vs `5.0000e-3`).

## 2. Headline Deployed Certificates (`ListSetup{1, 1}`, Synchronous Lifetime `stride - 1`)

Both `e_outer_up + e_inner_up <= 0.005 kJ/mol/ps/atom` and `p_outer + p_inner <= 0.500 bar` **PASS** with `> 2×` energy-drift headroom on all deployed configurations (and still pass even if the inner list is conservatively evaluated at rolling lifetime `stride`):

| Config | `nstlist` / `stride` | `outer` / `inner` (nm) | `p_outer` + `p_inner` = `p_sum` (bar) | `e_outer` `[lo, up]` | `e_inner` `[lo, up]` | `e_sum_up` (`kJ/mol/ps/atom`) | `%` of `0.005` | Rolling `e_inner_up` (sum `%`) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A `n09a8`** | `25 / 8` | `1.411 / 1.224` | `0.49370 + 0.00586 = 0.49955` | `[1.538e-3, 1.575e-3]` | `[9.047e-6, 1.001e-5]` | **`1.5852e-3`** | **`31.70%`** | `6.141e-5` (`32.73%`) | **PASS** |
| **B `.98` (`V52`/`V64`)** | `50 / 10` | `1.843 / 1.257` | `0.48625 + 0.01347 = 0.49972` | `[2.419e-3, 2.452e-3]` | `[1.872e-5, 2.035e-5]` | **`2.4725e-3`** | **`49.45%`** | `9.210e-5` (`50.88%`) | **PASS** |
| **B `.99` (`V45`)** | `50 / 10` | `1.842 / 1.266` | `0.49304 + 0.00654 = 0.49957` | `[2.452e-3, 2.486e-3]` | `[8.707e-6, 9.494e-6]` | **`2.4952e-3`** | **`49.91%`** | `4.872e-5` (`50.69%`) | **PASS** |

Reference stock `8×8` outer lists (for context):
- System A (`rho = 10.3860855 nm⁻³`, `input_rlist = 1.323 nm`): `ener_only_8x8 = 1.256`, `full_8x8 = 1.323` (`e_up = 1.3318e-3`); `ener_only_1x1 = 1.362`, `ener_only_4x1 = 1.311`, `full_1x1 = 1.411`.
- System B (`rho = 8.5764389 nm⁻³`, `input_rlist = 1.690 nm`): `ener_only_8x8 = 1.602`, `full_8x8 = 1.690` (`e_up = 1.8077e-3`); `ener_only_1x1 = 1.789`, `ener_only_4x1 = 1.699`, `full_1x1 = 1.841`.

## 3. Full Sweep Summary (`216 / 216` Rows PASS)

Swept `fraction_outer ∈ {1.000, 0.999, 0.998, 0.995, 0.990, 0.980, 0.960, 0.940, 0.900, 0.850, 0.800, 0.500}` × `stride ∈ {4, 5, 6, 8, 10, 12, 13, 16, 20}`:
- **System A:** `108 / 108` PASS (`p_fail = 0`, `e_fail = 0`), `e_ratio ∈ [19.15%, 31.83%]`.
- **System B:** `108 / 108` PASS (`p_fail = 0`, `e_fail = 0`), `e_ratio ∈ [28.96%, 50.39%]`.

Selected System B (`stride = 10` & `13`) rows:

| `frac` | `s` | `outer` | `inner` (`e_only`) | `p_sum` (bar) | `e_outer_up` | `e_inner_up` | `e_sum_up` | `%` of `0.005` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.000` | `10` | `1.841` | `1.316` (`1.177`) | `0.499998` | `2.5195e-3` | `7.9045e-8` | `2.5196e-3` | `50.39%` |
| `0.990` | `10` | `1.842` | `1.266` (`1.177`) | `0.499572` | `2.4857e-3` | `9.4935e-6` | `2.4952e-3` | `49.91%` |
| `0.980` | `10` | `1.843` | `1.257` (`1.177`) | `0.499724` | `2.4521e-3` | `2.0346e-5` | `2.4725e-3` | `49.45%` |
| `0.960` | `10` | `1.844` | `1.252` (`1.177`) | `0.499406` | `2.4193e-3` | `3.0671e-5` | `2.4500e-3` | `49.00%` |
| `0.900` | `10` | `1.849` | `1.239` (`1.177`) | `0.499414` | `2.2607e-3` | `8.5393e-5` | `2.3461e-3` | `46.92%` |
| `0.500` | `10` | `1.891` | `1.216` (`1.177`) | `0.491958` | `1.2635e-3` | `4.4958e-4` | `1.7131e-3` | `34.26%` |
| `0.980` | `13` | `1.843` | `1.306` (`1.213`) | `0.499257` | `2.4521e-3` | `3.8833e-5` | `2.4910e-3` | `49.82%` |
| `0.500` | `13` | `1.891` | `1.254` (`1.213`) | `0.488660` | `1.2635e-3` | `7.1388e-4` | `1.9774e-3` | `39.55%` |

## 4. Physical Note (`V27` `frac=0.50` vs `.98`/`.99`)

On both A and B under `p_tol = 0.5 bar`, the pressure-error constraint is strictly binding over `e_tol = 0.005 kJ/mol/ps/atom` across every tested `(fraction_outer, stride)`. Notably, `frac = 0.50` (`V27`) actually has a *lower* analytical `e_sum_up` (`1.71e-3`, `34.3%`) than `frac = 1.00` (`2.52e-3`, `50.4%`), yet failed the 20 ns empirical conserved-energy gate (`-0.1073` vs `+0.0835 kJ/mol/ns/bead`) because shifting `~0.24 bar` of missing-pair dispersion onto the short-lived `s = 10` inner list amplifies the negative frequent-prune drift bias. Our empirical dual-control 20 ns/50 ns Gate-3 check is therefore strictly more discriminating than the analytical GROMACS bound alone, and the deployed `.98`/`.99` allocations satisfy **both** (`e_sum_up ≤ 50%` of `e_tol`, `p_sum ≤ 0.4997 bar`, and empirical drift within `±10%` of both `stock-port` and `stock-outer`).
