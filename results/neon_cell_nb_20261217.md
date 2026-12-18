# `src/neon_cell_nb.cuh` — `sm_89` Parity & Microbenchmark Receipt

- **Date / Slot:** 2026-12-17, `14:38:25–14:41:15 CST` (`20:38:25–20:41:15 UTC`, released ~1.75 min early before `14:43 CST` deadline)
- **Host / GPU:** Vast.ai `66462082` (`gmx5x_dev_g1`), NVIDIA GeForce RTX 4070 Ti SUPER (`SM 8.9`, 66 SMs), CUDA `12.8.93` (`V12.8.93`), `33 GB` free on `/workspace`, `.work/neon` deleted via `trap EXIT`, `0` compute apps / `10 MiB` on release.
- **Verified SHA-256 (local == VM):**
  - `src/neon_cell_nb.cuh`: `ce7b701689e38b658ce49195c285b79a193644d84499e6b0f97e61193ba45a17`
  - `src/neon_cell_nb_bench.cu`: `23db841981e91f0126ab778ca0ebdc5d6621c6535a41a0f5627b8cf33791c162`
- **Build:** `nvcc -std=c++17 -O3 -arch=sm_89 --ptxas-options=-v -Xcompiler -Wall,-Wextra,-Werror -Isrc -DGMX5X_LIST_V13 src/neon_cell_nb_bench.cu -o .work/neon/neon_cell_nb_bench` → **`BUILD_RC=0`, `WARNINGS=0`**.
- **Verdict:** **DO NOT integrate as System B/A nonbonded force kernel.** Parity is exact (**93/93 PASS, 0 failures**), and the 3-kernel zero-memset counting-sort rebuild is very fast (**`20.2 µs`** B / **`5.67 µs`** A), **but** direct `3×3×3` cell-list NB hits **`105.06 µs`** best on B (`17³` `W16x2HalfAabb`; bare `probeMinimal` floor **`87.11 µs`**), which is **`3.7–4.5×` slower** than our `23.3 µs/step` B `L3+NB` budget. Branch closed decisively.

## 1. Parity Summary (`93/93 PASS`, `0 failures`, vs FP64-accumulated CPU ref + `c_pbcShiftBackward`)
| System | Grid | `ref epot` | `ref virTr` | Step-0 (8 vars) | `None+E` / `Trace1+E` | Displaced no-rebuild (4 AABB vars) | `ShrinkGuard` | Worst `relF` / `relVir` / `relTr` / `relE` |
|---|---|---|---|---:|---:|---:|---:|---|
| `SYNTH-600` (dense `>32`, CSR `>32`, out-of-box) | `4³` | `3.595e11` | `-2.157e12` | `8/8` | `2/2` | `4/4` (`±0.1000 nm`) | `PASS (4)` | `5.16e-8` / `9.06e-8` / `6.62e-8` / `3.10e-8` |
| `B.cgl` (`N=67,566`, `5` types, `W=4`) | `15³` | `-1628841.10` | `249889.19` | `8/8` | — | `4/4` (`±0.0593 nm`) | — | `9.71e-7` / `1.05e-7` / `7.41e-8` / `5.88e-8` |
| `B.cgl` (`17³`: `maxNi=25`, `94.7%` pure-`W`) | `16³` | `-1628841.10` | `249889.19` | `8/8` | — | `4/4` (`±0.0384 nm`) | — | `9.71e-7` / `1.06e-7` / `7.05e-8` / `4.27e-8` |
| `B.cgl` | `17³` | `-1628841.10` | `249889.19` | `8/8` | — | `4/4` (`±0.0200 nm`) | — | `9.72e-7` / `1.05e-7` / `7.50e-8` / `4.24e-8` |
| `B.cgl` | `18³` | `-1628841.10` | `249889.19` | `8/8` | — | `4/4` (`±0.0036 nm`) | — | `9.71e-7` / `1.07e-7` / `7.74e-8` / `4.33e-8` |
| `A.cgl` (`N=5,259`, `13` types, `W=12`) | `5×5×9` | `-100175.89` | `27638.81` | `8/8` | `2/2` | `4/4` (`±0.0387 nm`) | `PASS (4)` | `8.94e-7` / `7.21e-8` / `1.37e-8` / `4.86e-8` |
| `A.cgl` | `6×6×9` | `-100175.89` | `27638.81` | `8/8` | `2/2` | `4/4` (`±0.0130 nm`) | `PASS (4)` | `8.93e-7` / `7.16e-8` / `3.07e-8` / `4.29e-8` |

All checks had `fail=0`, `bij=0`, `meta=0` (bit-exact `x.w` type and `v.xyzw` preservation across rebuild scatter).

## 2. CUDA-Graph Timings on `sm_89` (`µs`, `2820 MHz` boost)
### System B (`N = 67,566`, `epoch = 50`, `isoB = 1`, `vir = Trace1` every 5 steps)
| Grid (`prune`, `side`) | Variant | `reb` | `pln` | `vir` | `nb_avg` | `reb/p + nb` | `graph_ep` |
|---|---|---:|---:|---:|---:|---:|---:|
| `15³` (`10`, `1.337`) | `Warp16x2Half` | `21.95` | `177.44` | `177.55` | `177.46` | `179.66` | `169.66` |
| `15³` (`10`, `1.337`) | `W16x2HalfAabb` | `20.64` | `127.35` | `128.66` | `127.61` | `129.68` | `128.89` |
| `15³` (`10`, `1.337`) | `W16x2FullAabb` | `20.68` | `157.74` | `160.83` | `158.36` | `160.43` | `156.92` |
| `16³` (`5`, `1.254`) | `Warp16x2Half` | `20.20` | `140.71` | `141.79` | `140.92` | `144.96` | `145.43` |
| `16³` (`5`, `1.254`) | `Warp16x2Full` | `20.28` | `145.37` | `147.01` | `145.69` | `149.75` | `149.37` |
| `16³` (`5`, `1.254`) | `W16x2HalfAabb` | `20.33` | `111.96` | `114.41` | `112.45` | `116.52` | `117.71` |
| `16³` (`5`, `1.254`) | `W16x2FullAabb` | `20.33` | `135.78` | `138.72` | `136.37` | `140.43` | `139.28` |
| `17³` (`4`, `1.180`) | `Warp16x2Half` | `21.17` | `120.36` | `120.60` | `120.41` | `125.70` | `126.64` |
| `17³` (`4`, `1.180`) | `Warp8x4Half` | `21.26` | `126.83` | `130.50` | `127.56` | `132.88` | `133.90` |
| `17³` (`4`, `1.180`) | `Warp16x2Full` | `21.29` | `124.35` | `124.98` | `124.48` | `129.80` | `129.77` |
| `17³` (`4`, `1.180`) | `Warp8x4Full` | `21.31` | `166.58` | `167.52` | `166.77` | `172.10` | `171.45` |
| **`17³` (`4`, `1.180`)** | **`W16x2HalfAabb`** | **`21.26`** | **`105.06`** | **`106.70`** | **`105.39`** | **`110.70`** | **`111.92`** |
| `17³` (`4`, `1.180`) | `W8x4HalfAabb` | `21.32` | `114.46` | `115.67` | `114.70` | `120.03` | `120.92` |
| `17³` (`4`, `1.180`) | `W16x2FullAabb` | `21.32` | `121.00` | `123.63` | `121.52` | `126.85` | `126.35` |
| `17³` (`4`, `1.180`) | `W8x4FullAabb` | `21.29` | `163.73` | `166.14` | `164.21` | `169.54` | `169.86` |
| `18³` (`1`, `1.114`) | `Warp16x2Half` | `22.30` | `116.27` | `116.84` | `116.38` | `138.69` | `139.12` |
| `18³` (`1`, `1.114`) | `W16x2HalfAabb` | `22.42` | `106.90` | `108.31` | `107.19` | `129.61` | `129.97` |

### System A (`N = 5,259`, `epoch = 25`, `isoB = 0`, `vir = Full6` every 10 steps)
- `5×5×9` (`prune=6`): `reb = 6.20 µs`, best `W16x2HalfAabb` `pln = 68.09 µs` (`graph_ep = 67.83 µs/step`).
- `6×6×9` (`prune=3`): `reb = 5.67 µs`, best `W16x2HalfAabb` `pln = 48.69 µs` (`graph_ep = 51.33 µs/step`).

## 3. Root-Cause Diagnostic (`probeMinimal` on `B-17³`)
- Confirmed `B 17³`: `nCells = 4,913`, `maxNi = 25`, `pureW = 4,652 (94.7%)`, `empty = 0`, `hasPureWater = 1`.
- `ptxas` (`sm_89`): `Full/Half V0 AABB0` used `54–64` regs (`0 B` stack/spills); `Half I16 V0 AABB1` `64` regs (`0` spills); `Full V0/V1 AABB1` `64` regs (`16 B` stack spill); rebuild kernels `28–32` regs (`0` spills).
- Bare-bones pure-water-only diagnostic kernels (no exclusions, no virial, no mixed branch, no AABB, no `c_pbcShiftBackward`, `39–44` regs, `0` spills, `2,048 B` smem) timed at `300×` after warmup (`2640 MHz`):
  - `probeMinimal` (shared-mem `sh[4][32]`, 27 cells, `16×2`): **`87.11 µs`**
  - `probeNoShmem` (register `__shfl_sync`, 26 cells, `16×2`): **`95.58 µs`**
  - `probeMinHalf` (register `__shfl_sync`, 13 cells, `atomicAdd`): **`104.36 µs`**
  - `probeNoShmem` (half cells `nCells/2 = 2,456`): **`57.17 µs`**
- **Conclusion:** At `34.1M` padded full pairs (`17³`), `probeMinimal` achieves **`2.55 µs / 10⁶ pairs`** (actually `1.75×` more efficient per pair than `compact::lj<4>`'s `21.3 µs / 4.77M = 4.46 µs / 10⁶ pairs`!). The wall is simply **candidate count (`34.1M` vs `4.77M` = `7.1×`)** plus per-neighbor-cell `span`/`X` load + `__syncwarp` MIO/LSU overhead and tail imbalance (`17%` of `17³` cells take `2` `ib`-tiles while `83%` take `1`). Even with `AABB` compaction, `13.4M` pairs + compaction/barrier overhead stays `105 µs`. A compact pairlist (especially `4×4`/`8×4` cluster lists or compacted `V10` outer list so `splitInner` fits in the `48 MB` L2) is strictly required for B.
- **Reusable artifact:** `launchRebuild` (3-kernel zero-memset self-zeroing counting sort) runs in **`20.2 µs`** on B and **`5.67 µs`** on A — kept in `src/neon_cell_nb.cuh` if Astra wants to benchmark replacing `putInBox + makeKeys + CUB radix sort + gather`.
