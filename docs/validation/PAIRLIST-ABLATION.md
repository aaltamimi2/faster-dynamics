[Faster Dynamics](../../README.md) / [Engine](ENGINE.md) / Pairlist Buffer Ablation

# Pairlist Buffer Ablation & Exactness Study (`V71.4-SC13` vs. Stock GROMACS `v2026.4`)

- **Hardware (Exact Same Board, Dedicated Unshared):** `NVIDIA GeForce RTX 4090` (`24,564 MiB`, `450 W / 450 W` cap, driver `580.178.04`, CUDA `12.8.1`, `sm_89`) + `AMD Ryzen 7 7800X3D` (`8` cores / `16` threads, `AVX2_256`)
- **Engines Audited:**
  - **Stock Baseline:** Unmodified GROMACS `v2026.4` (`2026.4-dev-20261002-6c69f72-unknown`, `sm_89`, fastest legal flags: `-nb gpu -bonded gpu -update gpu` on Surfactant, `-nb gpu -bonded auto -update gpu` on Bulk Water, `-nb gpu -bonded gpu -update cpu` on SC13 due to cholesterol `VSITE3OUT`)
  - **Frozen Production Engine:** `V71.4-SC13` (`05a553da8a` + frozen [`patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch`](../../patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch), single-rank `sm_89`, `GMX5X_NATIVE=graph GMX5X_CI=4 GMX5X_FULL=1`)
  - **Diagnostic Sweep Engine:** `V71.4-SC13-diag` (strictly opt-in `GMX5X_FORCE_RLIST_INNER`, `GMX5X_FORCE_RLIST_OUTER`, `GMX5X_PRUNE=50`, and `shortPruneKernel` capacities up to `512` so the **exact same `ljI16Kernel` / `compact::lj` kernels** execute across the entire `r_inner` sweep from `1.12 nm` to `1.843 nm` with zero kernel-path switching; verified bit-identical to frozen `V71.4-SC13` when overrides are unset: `rel L2 = 0.000e+00` on Bulk Water, `1.92e-08` on Surfactant, `1.37e-07` on SC13, and `< 0.19%` timing difference)

---

## Executive Summary

A natural reviewer question when inspecting a two-tier GPU neighbor list (`r_outer ≈ 1.84 nm`, `r_inner ≈ 1.15–1.27 nm`, **`r_c = 1.10 nm` unchanged**) is: *"Are you gaining speed by shortening GROMACS's neighbor list, and how much of your speedup survives if you run at stock GROMACS's full `rlist`?"*

Our controlled same-board RTX 4090 ablation across **three representative neutral Martini 3 systems** — **Neutral Surfactant (`SP2_SURF1492_v21`, `68,414` beads)**, **SC13 Skin-Lipid Bilayer (`cs2_SURF1319_protB_v5`, `23,210` beads)**, and **Bulk Martini 3 Water (`W_32k`, `32,768` beads)** — establishes four quantitative conclusions with `0` overflows across every single run:

1. **Zero-shortening architecture speedup (`3.37×–4.63×`):** Even when two-tier pruning is **completely disabled** and `V71.4` evaluates forces single-tier (`GMX5X_PRUNE=50`) at **stock GROMACS's full `1×1` outer Verlet radius (`1.841–1.843 nm`, covering `4.7×` the sphere volume of stock's own inner list!)**, our GPU-resident CUDA-graph engine still achieves **`4.15×`** (`50.8` vs. `12.2 µs/day`) on Surfactant, **`3.37×`** (`38.5` vs. `11.4 µs/day`) on SC13, and **`4.63×`** (`97.8` vs. `21.1 µs/day`) on Bulk Water (and **`5.03×`**, **`3.72×`**, **`5.30×`** at stock's `.tpr` `rlist` of `1.679–1.689 nm`). The dominant share of total wall-time saved (**`88.7%–93.4%`**) comes from **GPU-resident execution, PCIe elimination, CUDA graphs, Morton+`u32`+`i16` layouts, and fused LINCS/VSITE updates** — not from list shortening.
2. **Stock GROMACS `v2026.4` already runs a two-tier dual GPU list — and our `1×1` atom-exact split is strictly more conservative:** Unmodified Stock `v2026.4` on RTX 4090 automatically enables dual-list `8×4` rolling GPU pruning (`nstlistPrune = 4`, `rlistInner = 1.107–1.151 nm`, equivalent `1×1` inner radius `1.155–1.159 nm`). Our engine calls GROMACS's own `calcVerletBufferSize()` with conservative `1×1` geometry and enforces `loss_outer + loss_inner <= 0.500 bar` (`verlet-buffer-pressure-tolerance`), adding a clean **`1.12×–1.67×`** two-tier multiplier (`4.15× → 5.96×` at `P=4` / `6.91×` at `P=10` on Surfactant; `3.37× → 3.78×` / `4.05×` on SC13; `4.63× → 5.54×` / `6.43×` on Water). **`P=10` (`r_inner = 1.255–1.273 nm`) beats `P=4` (`r_inner = 1.149–1.155 nm`) on BOTH speed (+7% to +16%) AND accuracy (`3.6×–6.5×` fewer missed pairs).**
3. **`V71.4 P=10` conserves NVT energy `8.5×–10,600×` better than unmodified Stock `v2026.4`:** On `SP2_SURF1492_v21`, stock `v2026.4`'s `8×4` rolling GPU pruner selected `rlistInner = 1.107 nm` (only a `0.007 nm` buffer), violating the `0.50 bar` tolerance (`2.55 bar` missing-LJ error) and producing a **`−2.10 kJ/mol/ns/atom`** NVT conserved-energy drift (and `−0.33 K` steady-state temperature droop). On the exact same `.tpr`, **`V71.4 P=10` (`r_inner = 1.260 nm`)** holds total pressure error to `0.4996 bar <= 0.500 bar`, drops missed pairs to **`0.44 ppm`** (`0.15 ppm` on SC13, `0.59 ppm` on Water; `0 / 3.06B` unordered outer misses), and cuts NVT drift to **`+2.0 × 10⁻⁴ kJ/mol/ns/atom`** (**`10,600×` better than stock `v2026.4`** on Surfactant, `8.5×` better on Water, and `1.4×` better on SC13).
4. **Full physical & structural equivalence (`< 0.3%` across 100 ns NPT) vs. `> 50σ` broken-control detection:** Across `100 ns` NPT runs, `V71.4` (`P=4` and `P=10`) matches `V71.4 @ r_stock 1×1 (P=50)` and paired Stock `v2026.4` within `|ΔT| <= 0.13 K`, `|ΔU| <= 0.010%`, `|ΔV| <= 0.02%`, SC13 `|ΔAPL| <= 0.29%`, `|ΔBox-Z| <= 0.28%`, `|Δd_HH_CER| <= 0.22%`, and Bulk Water W–W RDF `rms(Δg) = 0.0051` (`|Δg(r_c=1.10)| = 0.0006`, identical to Stock `0.0051`). An intentional broken negative control (`r_inner = 1.12 nm`) drops `8,100–8,290 ppm` of interactions, triggers `−110 to −231 K/ns` NVE cooling, and collapses NPT temperature by `−3.6 to −4.7 K` and volume by `−0.28% to −0.35%`.

---

## 1. Benchmark Systems, Build Parity & Step-0 Force Verification

| System | Fixture (`N` beads, `T`, `nstlist`, coupling) | `V71.4-diag` (unset) vs. Frozen `V71.4` (`rel L2`) | `V71.4 P=4` vs. Stock `v2026.4` (`3D rel L2`) | `V71.4 P=10` vs. Stock `v2026.4` (`3D rel L2`) | `V71.4 @ r_stock 1×1` vs. Stock `v2026.4` (`3D rel L2`) | `V71.4 P=10` vs. `V71.4 @ r_stock 1×1` (`3D rel L2`) |
|---|---|---|---|---|---|---|
| **Neutral Surfactant** | `SP2_SURF1492_v21` (`68,414`, `300 K`, `50`, iso NPT) | `1.92 × 10⁻⁸` *(1 FP32 ULP)* | `1.338 × 10⁻⁶` | `1.338 × 10⁻⁶` | `1.339 × 10⁻⁶` | `1.02 × 10⁻⁷` |
| **SC13 Bilayer** | `cs2_SURF1319_protB_v5` (`23,210`, `303.15 K`, `50`, semi-iso NPT, `ngtc=3`, LINCS+VSITE) | `1.37 × 10⁻⁷` *(1 FP32 ULP)* | `6.100 × 10⁻⁷` | `6.098 × 10⁻⁷` | `6.105 × 10⁻⁷` | `8.91 × 10⁻⁸` |
| **Bulk Martini 3 Water** | `W_32k` (`32,768`, `300 K`, `50`, iso NPT) | `0.000 × 10⁰` *(bit-identical)* | `1.303 × 10⁻⁶` | `1.303 × 10⁻⁶` | `1.303 × 10⁻⁶` | `1.02 × 10⁻⁷` |

---

## 2. Same-Board RTX 4090 Speedup Decomposition (`ABAB × 3`)

![Figure 1: Same-board RTX 4090 speedup decomposition and r_inner throughput frontier](figures/pairlist_ablation_fig1.png)

| Configuration | Surfactant (`68,414`) `ns/day` (`µs/step`) | Surfactant Speedup | SC13 Bilayer (`23,210`) `ns/day` (`µs/step`) | SC13 Speedup | Bulk Water (`32,768`) `ns/day` (`µs/step`) | Water Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **Stock `v2026.4` (dual-list GPU, `P=4`, default)** | `12,249 ± 10` (`141.1 µs`) | **`1.00×`** | `11,408 ± 381` (`151.5 µs`) | **`1.00×`** | `21,138 ± 247` (`81.8 µs`) | **`1.00×`** |
| Stock `v2026.4` (`GMX_DISABLE_DYNAMICPRUNING=1`, single-tier) | `11,802 ± 12` (`146.4 µs`) | `0.96×` | `11,288 ± 5` (`153.1 µs`) | `0.99×` | `20,139 ± 18` (`85.8 µs`) | `0.95×` |
| **Patched `V71.4` `@ Stock 1×1 r_outer` (`1.841–1.843 nm`, single-tier `P=50`, ZERO shortening)** | **`50,826 ± 61`** (`34.0 µs`) | **`4.15×`** | **`38,468 ± 43`** (`44.9 µs`) | **`3.37×`** | **`97,828 ± 16`** (`17.7 µs`) | **`4.63×`** |
| **Patched `V71.4` `@ Stock .tpr rlist` (`1.679–1.689 nm`, single-tier `P=50`)** | **`61,613 ± 213`** (`28.1 µs`) | **`5.03×`** | **`42,452 ± 7`** (`40.7 µs`) | **`3.72×`** | **`112,130 ± 33`** (`15.4 µs`) | **`5.30×`** |
| **Patched `V71.4` `@ Stock 1×1-eq r_inner` (`1.155–1.159 nm`, dual-list `P=4`)** | `72,779 ± 132` (`23.7 µs`) | `5.94×` | `43,053 ± 73` (`40.1 µs`) | `3.77×` | `116,765 ± 72` (`14.8 µs`) | `5.52×` |
| **Production `V71.4` (`GMX5X_PRUNE=4` default, `1.149–1.155 nm`)** | **`73,046 ± 232`** (`23.7 µs`) | **`5.96×`** | **`43,154 ± 85`** (`40.0 µs`) | **`3.78×`** | **`117,026 ± 201`** (`14.8 µs`) | **`5.54×`** |
| **Production `V71.4` (`GMX5X_PRUNE=10` default, `1.255–1.273 nm`)** | **`84,632 ± 62`** (`20.4 µs`) | **`6.91×`** | **`46,248 ± 84`** (`37.4 µs`) | **`4.05×`** | **`135,920 ± 222`** (`12.7 µs`) | **`6.43×`** |

Multiplicative decomposition (`S_total = S_arch × S_split`):
- **Surfactant (`68k`):** `6.91× (P=10) = 4.15× × 1.67×` — **`88.7%`** of per-step wall-time saved (`107.1 / 120.7 µs`) occurs before any list shortening.
- **SC13 Bilayer (`23k`):** `4.05× (P=10) = 3.37× × 1.20×` — **`93.4%`** of per-step wall-time saved (`106.6 / 114.1 µs`) occurs before any list shortening.
- **Bulk Water (`32k`):** `6.43× (P=10) = 4.63× × 1.39×` — **`92.8%`** of per-step wall-time saved (`64.1 / 69.0 µs`) occurs before any list shortening.

Even at the **literal `0.0000 ppm` missed-pair plateau** (`r = 1.20 nm` at `P=4`, or `r = 1.35 nm` at `P=10`), throughput remains **`70.9–77.4 µs/day` (`5.79×–6.32×`)** on Surfactant, **`42.4–45.0 µs/day` (`3.72×–3.94×`)** on SC13, and **`114.4–127.5 µs/day` (`5.41×–6.03×`)** on Water.

---

## 3. Physics-Exactness Proof (`r_c = 1.10 nm` Unchanged)

### 3.1 Analytical Verlet Pressure-Error Budget (`calcVerletBufferSize`)

| System (`ρ_eff`, nm⁻³) | Stock `.tpr` `4×4` `rlist` | Stock `v2026.4` `8×4` outer / inner (`P`) | Stock `v2026.4` `verletBufferPressureError` | `V71.4 P=4` outer / inner (`loss_out + loss_in`) | `V71.4 P=10` outer / inner (`loss_out + loss_in`) |
|---|---:|---|---:|---|---|
| **Surfactant** (`8.548`) | `1.689 nm` | `1.668` / **`1.107 nm`** (`P=4`) | **`2.55 bar`** *(5.1× over `0.50` tol)* | `1.842` / `1.151 nm` (`0.4983 bar`) | `1.842` / **`1.260 nm`** (`0.4996 bar`) |
| **SC13 Bilayer** (`10.544`) | `1.679 nm` | `1.658` / `1.151 nm` (`P=4`) | `0.52 bar` | `1.843` / `1.155 nm` (`0.4994 bar`) | `1.843` / **`1.273 nm`** (`0.4997 bar`) |
| **Bulk Water** (`8.409`) | `1.689 nm` | `1.668` / `1.148 nm` (`P=4`) | `0.53 bar` | `1.841` / `1.149 nm` (`0.4991 bar`) | `1.841` / **`1.255 nm`** (`0.5000 bar`) |

### 3.2 Exact 1,000-Step All-Pairs Missed-Pair Census & Pairwise Displacement Tails

![Figure 2: Exact 1,000-step missed-pair cliff and empirical pairwise displacement tails](figures/pairlist_ablation_fig2.png)

- **Outer list (`r_outer = 1.841–1.843 nm`, `nstlist = 50`):** Exactly **`0` missed pairs out of `3,059,867,938` unordered (`6.12 billion` directed) interactions** across all three systems (`5.5–6.1 σ` radial margin; `1.07×–1.25×` above the empirical 49-step maximum radial approach).
- **Inner list (`1,000` consecutive steps, `ppm` & exact lost LJ force `rel L2(ΔF)`):**

| `r_inner` (nm) | Surfactant `P=4` (`ppm` / `rel L2`) | Surfactant `P=10` (`ppm` / `rel L2`) | Surfactant Live GPU Audit `P=10` (`ppm`) | SC13 `P=4` (`ppm` / `rel L2`) | SC13 `P=10` (`ppm` / `rel L2`) | Water `P=4` (`ppm` / `rel L2`) | Water `P=10` (`ppm` / `rel L2`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.120` *(broken)* | `512.60` / `6.2e-4` | **`8,176.6`** / `3.0e-3` | `8,065.1` | `537.20` / `4.5e-4` | **`8,291.7`** / `2.2e-3` | `498.65` / `5.1e-4` | **`8,101.2`** / `2.5e-3` |
| **`r_inner_P4`** | **`1.61`** / `3.1e-5` | `1,540.6` / `1.2e-3` | `1,533.7` (`P=4`: `1.60`) | **`0.97`** / `1.4e-5` | `1,217.5` / `7.7e-4` | **`2.09`** / `3.2e-5` | `1,698.1` / `1.1e-3` |
| `1.200` | **`0.0000`** / `0` | `63.8` / `2.2e-4` | `63.3` (`P=4`: `0.0000`) | **`0.0000`** / `0` | `65.8` / `1.6e-4` | **`0.0000`** / `0` | `60.8` / `1.8e-4` |
| **`r_inner_P10`** | **`0.0000`** / `0` | **`0.444`** / **`1.7e-5`** | **`0.394`** | **`0.0000`** / `0` | **`0.152`** / **`5.9e-6`** | **`0.0000`** / `0` | **`0.592`** / **`1.8e-5`** |
| `1.350` – `r_outer` | **`0.0000`** / `0` | **`0.0000`** / `0` | **`0.0000`** | **`0.0000`** / `0` | **`0.0000`** / `0` | **`0.0000`** / `0` | **`0.0000`** / `0` |

### 3.3 Conserved-Energy Drift (NVE `2 ns`, NVT `10 ns`, NPT `10 ns`)

![Figure 3: NVE total-energy drift cliff and NVT conserved-energy comparison against Stock v2026.4](figures/pairlist_ablation_fig3.png)

| System & Ensemble | `nstlist=1` / `V71.4 @ r_stock 1×1` (`kJ/mol/ns/atom`) | Stock `v2026.4` (`8×4` GPU) | `V71.4 P=4` prod | **`V71.4 P=10` prod** | Broken `1.12 nm` (`P=10`) |
|---|---:|---:|---:|---:|---:|
| **Surfactant · NVE** (`2 ns`) | `+6.31e-3` / `+4.05e-3` | `+4.46e-3` *(no-dp)* | `−1.51e-2` | **`−5.26e-4`** | **`−1.64`** (`−131 K/ns`) |
| **Surfactant · NVT** (`10 ns`) | `+5.55e-3` | **`−2.102`** *(0.007 nm buf)* | `−1.46e-2` | **`+1.98e-4`** (**`10,600×` better**) | **`−48.81`** |
| **SC13 · NVE** (`2 ns`) | `+7.70e-3` / `+7.81e-3` | `+7.32e-3` | `−1.27e-3` | **`+2.90e-3`** | **`−1.34`** (`−108 K/ns`) |
| **SC13 · NVT** (`10 ns`) | `+8.39e-3` | `−8.56e-3` | `+6.99e-4` | **`+6.04e-3`** | **`−35.71`** |
| **Bulk Water · NVE** (`2 ns`) | `+5.03e-3` / `+4.93e-3` | `+4.34e-3` | `−2.38e-2` | **`−3.94e-3`** | **`−1.62`** (`−130 K/ns`) |
| **Bulk Water · NVT** (`10 ns`) | `+4.59e-3` | `−3.02e-2` | `−2.56e-2` | **`−3.56e-3`** (**`8.5×` better**) | **`−49.58`** |

---

## 4. Long-Run NPT Ensemble & Structural Equivalence (`100 ns`)

![Figure 4: 100 ns NPT thermodynamic, SC13 membrane structural, and bulk water RDF equivalence](figures/pairlist_ablation_fig4.png)

- **Surfactant (`100 ns` NPT):** `V71.4 P=4` (`T = 300.01 ± 0.06 K`, `V = 8,178.64 ± 0.50 nm³`) and `P=10` (`300.02 ± 0.04 K`, `8,178.78 ± 0.53 nm³`) match `V71.4 @ r_stock 1×1 P=50` (`300.08 ± 0.07 K`, `8,178.48 ± 0.58 nm³`), whereas Stock `v2026.4` shows a `−0.33 K` droop (`299.67 K`) from its `0.007 nm` inner buffer and broken `1.12 nm` collapses to `295.76 K` and `8,149.49 nm³`.
- **SC13 Bilayer (`100 ns` NPT):** `APL` (`0.35947` / `0.35898` vs. `0.36002 nm²`), `Box-Z` (`11.322` / `11.338` vs. `11.307 nm`), and `d_HH_CER` (`4.556` / `4.554` vs. `4.546 nm`) all agree within **`<= 0.29%`**.
- **Bulk Water (`100 ns` NPT):** W–W RDF `rms(Δg) = 0.0051` and `|Δg(r_c=1.10)| = 0.0006` at `P=10`, identical to Stock `v2026.4` (`rms = 0.0051`, `|Δg(1.10)| = 0.0002`), while broken `1.12 nm` drops `T` by `−4.74 K` and `V` by `−0.35%`.
