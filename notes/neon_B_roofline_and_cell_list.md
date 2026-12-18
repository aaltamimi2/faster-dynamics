# Independent System B (and A) Hardware Roofline & `≥ 5×` Roadmap (`[NEON]`)

**Date:** 2026-12-17 14:14 CST  
**Inputs:** `results/astra_gpu/main/{A,B}/native07/nsys/nsys-stats.csv`, `s07_4_*/pilot.json`, `benchmarks/sp2_surf1268_rf/prod.gro`, `benchmarks/sc_membrane_1x1_cg/prod_unrestr.gro`, `src/astra_compact_nb.cuh`.  
**Target GPU:** RTX 4070 Ti SUPER (AD103, `66` SMs, `8,448` FP32 cores @ `2.82 GHz` = **`23.82 M` FP32 inst/µs**, **`5.96 M` SFU/µs**, **`672 GB/s` DRAM**, **`48 MB` L2 @ `~4.5 TB/s`**).

---

## 1. `native07` Measured Step Budgets (`2,000`-step `nsys` traces)

### System B (`57.80 µs/step` pilot; target `≤ 30.544 µs/step`, need `-27.26 µs/step`)
| Component | Kernel time | Cadence | `µs/step` | Share |
|---|---:|---:|---:|---:|
| `nbLjRowKernel<4, 0, 0>` (plain, `r_in = 1.263`, `prune = 8`) | `29.76 µs` | `0.80` | `23.81` | `40.2%` |
| `nbLjRowKernel<4, 1, 0>` (virial) | `35.59 µs` | `0.20` | `7.12` | `12.0%` |
| `splitInner<4, 0>` (prune) | `80.61 µs` | `7/50` | `11.33` | `19.1%` |
| `findNeighbors<4>` (broad search) | `371.8 µs` | `1/50` | `7.44` | `12.9%` |
| Sort (`CUB` 4-pass `37.2 µs`) + `gather`/`makeKeys`/`putInBox`/`remap` | `50.8 µs` | `1/50` | `1.02` | `1.7%` |
| **Subtotal `L3 + NB`** | — | — | **`50.72`** | **`85.9%`** |
| `bondedKernel` (serial behind NB, `2,387` atoms = `3.5%`) | `2.91 / 3.20 µs` | `0.8 / 0.2` | `2.97` | `5.0%` |
| L2 v2 + leap-frog + `f=0` (`plain 3.64`, `r4 4.33`, `r5 5.82`, `r10 7.43`, `postScale 2.52`, `prefetchRng 10.86/50`) | — | — | **`5.03`** *(was `7.89`)* | `8.5%` |

*(Note: `r4_KE` dropped `8.66 → 4.33 µs` — only `+0.69 µs` above plain `3.64 µs` — so async sibling-stream `r4_KE` overlap only saves **`0.14 µs/step`**! Skip async `r4_KE`.)*

### System A (`25.77 µs/step` pilot = `4.00×` strict tuned; target `≤ 20.614 µs/step`, need `-5.16 µs/step`)
- `constrainedUpdateSmallKernel`: `9.37 µs/step` (Opus writing dedicated triangle kernel → `~4–5 µs/step`, **`-4.5 to -5.4 µs`**).
- `nbLjRowKernel<8>`: `5.54 µs/step`.
- `bondedKernel` (serial behind NB): `2.57 µs/step` → concurrent into `fBond` saves **`~2.2 µs/step`**.
- `CUB` 4-pass radix sort (`324/81`): `28.5 µs / 25 = 1.14 µs/step` → `~128` cells fits in 8 bits (1 pass) → **`~-0.9 µs/step`**.
- L2 v2 (`r10 8.80`, `r9 5.03`, `postScale 0.95`, `prefetchRng 13.92/25`): **`2.05 µs/step`** *(was `3.49 µs/step`, `-1.44 µs/step` saved!)*.
- `splitInner`: `1.93 µs/step`; `findNeighbors`: `1.49 µs/step`; `constructVs3Out`: `0.19 µs/step`.
- **Projected A with Opus LINCS + `fBond` + 8-bit sort + overlapping `prefetchRng`:** **`~16.5–18.0 µs/step` (`5.7–6.2×` strict tuned!)**.

---

## 2. Why `1×1` Atom-List Hits a Memory Wall on System B (`N = 67,566`, `ρ = 8.372 nm⁻³`)

| List (`1×1` directed) | Cand / Active pairs | `u32` list | `u16` list | Raw `x[j]` 16 B loads | L2 BW floor (`4.5 TB/s`) | Compute floor |
|---|---:|---:|---:|---:|---:|---:|
| `r_in = 1.104` (`prune=1`) | `3.19M / 3.15M` | `12.8 MB` | `6.4 MB` | `51.0 MB` | `11.3 µs` | `3.2 µs` |
| `r_in = 1.170` (`prune=4`) | `3.79M / 3.15M` | `15.2 MB` | `7.6 MB` | `60.7 MB` | `13.5 µs` | `3.6 µs` |
| `r_in = 1.263` (`prune=8`) | `4.77M / 3.15M` | `19.1 MB` | `9.5 MB` | `76.4 MB` | `17.0 µs` | `4.1 µs` |

- **Outer-list L2 spill explains `splitInner = 80.6 µs` to the microsecond:** `r_out = 1.841 nm` contains `~14.8M` directed pairs (`~59 MB` `u32`), spilling the `48 MB` L2 cache → `59 MB / 0.672 MB/µs = 87 µs` DRAM-bound!
- **Uncoalesced `x[j]` traffic:** Even with a `u16` list (`9.5 MB`) and zero PBC, `1×1` fetches `76.4 MB/step` of `x[j]` (`17 µs` L2 BW alone) because `x[j]` is never reused across multiple `i` atoms.
- **Additional `1×1` leaks found in `src/astra_compact_nb.cuh`:**
  1. Line 95 calls `rsqrtf(rr)` then `r1 * r1` — LJ never uses `1/r`; `__frcp_rn(rr)` gives `r2` directly (0-ULP IEEE-754, 1 fewer op).
  2. Virial steps (`r5_PC`, `r10_PC+TC`, `19.9%` of steps) cost **`+5.83 µs`** (`+1.17 µs/step`) to accumulate all 6 tensor components, yet isotropic `C-rescale` on `!bCalcEner` only needs the **scalar virial trace** `r · F = (c12*r6 − c6)*r6` (1 FMA/pair, 1 shared slot → saves **`~1.0 µs/step`**).

---

## 3. Two Architectures That Break `L3 + NB ≤ 16 µs/step` on System B (`total ~20 µs/step` = `7.6×`!)

Both eliminate random `x[j]` gathers (reusing each loaded `j`-atom across `8–16` `i`-atoms via warp shuffles / shared memory) and exploit `96.5%` water (`93%` W–W pairs, `0` exclusions):

| Architecture | Outer list (`50` steps) | Inner list / sort | Half-pair evals | Projected `L3 + NB` |
|---|---|---|---|---:|
| **A. Cluster half-list `4×4` / `8×4` / `8×8` (Astra V10)** | `2.1–6.3 MB` (`8×8` `0.52M` tiles, `~0.5 µs/step`) | `2.3–6.6 MB` (`~2.5 µs/step` prune) | `13.2M` (`4×4`) / `15.7M` (`8×4`) / `18.5M` (`8×8`) | **`~13–17 µs/step`** |
| **B. Direct `17³` half-cell-list (`side = 1.180 nm > 1.170 nm`, rebuilt every `4` steps)** | **`0 MB` (`0 µs`!)** | **2-pass sort (`~3.5 µs/step`)** | **`12.55M` raw / `15.52M` `pad8` (`81%`)** | **`~13–16 µs/step`** |

### Measured `prod.gro` Cell Statistics (`benchmarks/sp2_surf1268_rf/prod.gro`)
- **`17×17×17 = 4,913` cells (`side = 1.1799 nm > 1.170 nm` `1×1` `prune = 4` buffer):** `min = 8`, `mean = 13.75`, `max = 25`, `p99 = 20`, **`>32 = 0`**, `>24 = 4`! **`pure_W cells = 4,652 / 4,913` (`94.7%`)**, **`pure_W half-pairs = 90.1%`**, `12.55M` raw half-pairs (`15.52M` with 8-lane sub-warp = `81%` efficiency).
- **`16×16×16 = 4,096` cells (`side = 1.2537 nm > 1.195 nm` `prune = 5` buffer, aligned to `nstpcouple = 5` & `nstlist = 50`):** `min = 10`, `mean = 16.5`, `max = 30`, `>32 = 0`, `pure_W = 94.6%`, `15.06M` raw (`18.59M` `pad8`, `81%`).
- **System A `6×6×9 = 324` cells (`side = 1.152 × 1.152 × 1.255 nm`):** `mean = 16.2`, `max = 26`, `pure_W = 44.4%`, `1.16M` raw (`1.43M` `pad8`, `81%`).
- **Why direct `17³`/`16³` is so fast & clean (and explicitly allowed by `DIRECTIVE.md:10` "domain/cell-list layout"):**
  - `0 MB` pairlist, `0 µs` `findNeighbors`, `0 µs` `splitInner`, `0` capacity/overflow tuning.
  - Strictly exact `r < 1.10 nm` shifted LJ (`side > rlistInner` from `calcVerletBufferSize` at identical `verlet-buffer-tolerance = 0.005`, `p_loss ≪ 0.50 bar`).
  - **1-warp (`32` lanes) = `8` `i`-atoms × `4` `j`-atoms in parallel:** `8×` `x[j]` reuse via `__shfl_sync`, `4` `j`-force warp reductions in 3 `__shfl_xor_sync` (`4,2,1`), **1** `atomicAdd` per `j`-atom per cell pair (not per pair!), cell-pair shift `(sx, sy, sz)` applied **once** per `j`-cell (exact `c_pbcShiftBackward` sign, **0 `rintf`/`1/box` in the inner loop**!).
  - **`cellIsPureW[ci] && cellIsPureW[cj]` (`90.1%` of pairs):** hardcoded register `c6W, c12W` (zero type load, zero shared-mem lookup, zero exclusion check — 10 FP32 ops + 1 `__frcp_rn`). Mixed cells (`9.9%`): general `molTag` + `uint32_t` exclusion bitmask (1 compare + 1 shift for any `≤ 32`-bead molecule, CSR fallback otherwise).
