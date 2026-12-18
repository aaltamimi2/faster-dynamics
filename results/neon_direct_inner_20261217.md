# `src/neon_direct_inner.cuh` — `sm_89` Parity, Ablation & Benchmark Receipt

- **Date / Slot 1 (v1):** 2026-12-17, `14:53:22–14:54:36 CST` (`20:53:22–20:54:36 UTC`, released ~2.4 min early before `14:57 CST` deadline)
- **Host / GPU:** Vast.ai `66462082` (`gmx5x_dev_g1`), NVIDIA GeForce RTX 4070 Ti SUPER (`SM 8.9`, 66 SMs), CUDA `12.8.93`, `33 GB` free on `/workspace`, `.work/neon` deleted via `trap EXIT`, `0` compute apps / `10 MiB` on release.

## 1. v1 Receipt (`0ae34c3c`, `neon_cell_nb.cuh` `1b6a70cc`, bench `7f8147bd`, `-DGMX5X_LIST_V12`)
- **Build:** `BUILD_RC=0`, `NEON_WARNINGS=0` (rebuild kernels `28/28/28` regs, `0 B` stack/spills, `reb = 20.9–22.4 µs`).
- **Parity (`72/72 PASS`, `0` failures):**
  - `SYNTH-605` (`4³` and `3³` `gz==3` wrap guard, dense `>32`, CSR `>32`, non-multiple-of-8 `N`): `16/16` variants PASS (`miss=0 ext=0 dup=0 code=0 desc=0`, `maxRow=68/256`, `mean=29.7`), `RowOverflow = 4` PASS (`2/2`), `BadBoxGuard = 1` PASS (`2/2`).
  - `B.cgl` (`N=67,566`, `6` grid/radius/cap configs × `8` variants = `48/48` PASS, `miss=0 ext=0 dup=0 code=0 desc=0`), plus `4/4` end-to-end `compact::lj<4>` step-0 & displaced unwrapped no-rebuild checks PASS:
    - `15³ r=1.263`: `maxRow=114`, `mean=68.1`, `relF=1.07e-6`, `relV=1.29e-6`, `relE=3.76e-8`; displaced `±0.0407 nm`: `relF=7.16e-7`, `relV=1.39e-7`, `relE=4.14e-8`.
    - `15³ r=1.316`: `maxRow=126`, `mean=77.3`, `relF=1.07e-6`, `relV=1.29e-6`, `relE=3.80e-8`; displaced `±0.0540 nm`: `relF=6.29e-7`, `relV=1.01e-7`, `relE=8.31e-8`.
    - `16³ r=1.195`: `maxRow=97`, `mean=58.9`, `relF=1.07e-6`, `relV=1.29e-6`, `relE=3.82e-8`; displaced `±0.0238 nm`: `relF=8.54e-7`, `relV=5.21e-7`, `relE=3.56e-8`.
    - `17³ r=1.170`: `maxRow=92`, `mean=56.0`, `relF=1.07e-6`, `relV=1.29e-6`, `relE=3.83e-8`; displaced `±0.0175 nm`: `relF=9.38e-7`, `relV=1.52e-6`, `relE=3.61e-8`.
- **v1 Timings (best variant `W4i32jDir`, `56` regs w/ `24 B` spill; `W8i32jDir` was `91` regs):**
  | Config | `reb` | `bld` | `reb+bld` | `list/step` | `ljP` | `ljV` (`Trace1`) | `ep50` (`µs/step`) |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `15³ r=1.263 s=8 cap=144` | `21.0` | `157.4` | `178.1` | `24.93` (`7/50`) | `20.93` | `23.10` | `46.92` |
  | `15³ r=1.263 s=8 cap=192` | `21.3` | `158.8` | `180.4` | `25.26` (`7/50`) | `20.99` | `23.14` | `47.49` |
  | **`15³ r=1.316 s=10 cap=192`** | **`21.3`** | **`164.3`** | **`184.1`** | **`18.41` (`5/50`)** | `24.27` | `26.47` | **`44.08`** |
  | `16³ r=1.195 s=5 cap=144` | `21.0` | `146.6` | `168.2` | `33.63` (`10/50`) | `19.23` | `21.09` | `53.57` |
  | `16³ r=1.220 s=6 cap=144` | `21.1` | `148.1` | `168.8` | `30.39` (`9/50`) | `20.57` | `22.30` | `51.95` |
  | `17³ r=1.170 s=4 cap=144` | `22.4` | `141.2` | `163.0` | `42.38` (`13/50`) | `17.67` | `19.50` | `60.70` |
  *(Compare `native09` `L3+NB = 44.67 µs/step`, of which `list/step = 22.33 µs/step`.)*

## 2. 10-Second Ablation Probe (`di_probe.cu`, `B-15³ r=1.263`, lean interior no-excl loop, `2640 MHz`)
| Mode | `4i` (`µs`, regs) | `8i` (`µs`, regs) |
|---|---|---|
| `M0 loadsOnly` | `27.60` (`36`, 0 spill) | `15.50` (`36`, 0 spill) |
| `M1 distOnly` | `50.15` (`39`, 0 spill) | `36.34` (`55`, 0 spill) |
| `M2 dist+ballot` | `43.36` (`39`, 0 spill) | **`34.46` (`48`, 8 B spill)** |
| `M3 +flatStore` | `72.08` (`40`, 16 B spill) | **`69.88` (`64`, 16 B spill)** |
| `M4 +stripeStore` | `83.87` (`48`, 0 spill) | **`81.52` (`64`, 16 B spill)** |

**Takeaway:** Splitting the lean interior no-exclusion loop out of the monolithic kernel cuts `8i` row build **`187.5 → 81.5 µs`** (`2.3×`!) because `dist+ballot` is only **`34.46 µs`** (`48` regs vs `91` regs in v1), and `4i` stays at `48` regs with `0` spills (`83.87 µs`). The `+47.1 µs` `stripeStore` overhead (`18.43 MB` written as scattered ~4-lane `STG.32`s) is addressed in **v2** via the 3-class disjoint split (`buildFastInterior` + `buildFastBoundary` + `buildFallback`) with optional conflict-free `shBuf[4][I][68]` coalesced `128-B` batch-32 staging.

## 3. v2 Receipt (`9672f3a4`, `neon_cell_nb.cuh` `2081348a`, bench `b0752289`, `-DGMX5X_LIST_V12`)
- **Date / Slot 2 (v2):** 2026-12-17, `15:03:58–15:04:19 CST` (`21:03:58–21:04:19 UTC`, `22 s` total build+run; confirmed `0 %, 10 MiB`, `0` compute apps, `NO_WORK_NEON`, `33 GB` free at `15:04:55 CST`; released `~2.6 min` early before `15:07:30 CST` deadline).
- **Note:** Confirmed zero VM activity during the expired `15:01:30` / Opus slot.
- **Build (`sm_89`, CUDA `12.8.93`):** `BUILD_RC=0`, **`0` warnings**.
  - `ptxas` `sm_89`:
    - `cellWrapCountRankKernel` / `cellPrefixSumKernel` / `cellScatterKernel`: `28 / 28 / 28` regs, `0 B` stack/spills (includes once-per-atom `DeltaOverflow` bit in `cellWrapCountRankKernel`).
    - `buildFastInteriorKernel<4,0>`: `47` regs (`0 B` spill); `<4,1>`: `56` regs (`0 B` spill, `4480 B` smem); `<8,0>`: `68` regs (`0 B` spill); `<8,1>`: `72` regs (`0 B` spill, `8960 B` smem).
    - `buildFastBoundaryKernel<4,0,0>`: `62` regs (`0 B` spill); `<4,1,0>`: `56` regs (`24 B` stack/spill); `<8,0,{0,1}>`: `90` regs (`0 B` spill); `<8,1,{0,1}>`: `80` regs (`24 B` stack, `20 B` spill).
    - `buildFallbackKernel<{4,8},{0,1}>`: `56` regs (`16 B` stack, `12 B` spill).
    - `compact::lj<4>` (`-DGMX5X_LIST_V12`, fast `rsqrtf`): `39–40` regs (`0 B` spill).
- **Parity (`56/56 PASS`, `0` failures):**
  - `SYNTH-605` (`4³` and `3³` `gz==3` wrap guard, dense `>32`, CSR `>32`, non-multiple-of-8 `N`): `12/12` variants PASS (`miss=0 ext=0 dup=0 code=0 desc=0`, `maxRow=68/256`, `mean=29.7`), `RowOverflow = 4` (`2/2`), `BadBoxGuard = 1` (`2/2`).
  - `B.cgl` (`N=67,566`, `6` grid/radius/cap configs × `6` variants = `36/36` PASS, `miss=0 ext=0 dup=0 code=0 desc=0`), plus `4/4` end-to-end `compact::lj<4>` step-0 (`relF=1.07e-6, relV=1.29e-6, relE=3.75–3.85e-8`) & displaced unwrapped no-rebuild checks PASS:
    - `15³ r=1.263` (`dr=±0.0407 nm`): `relF=4.27e-6, relV=3.34e-7, relE=4.42e-8`.
    - `15³ r=1.316` (`dr=±0.0540 nm`): `relF=6.56e-7, relV=9.58e-8, relE=8.22e-8`.
    - `16³ r=1.195` (`dr=±0.0238 nm`): `relF=8.52e-7, relV=5.21e-7, relE=3.54e-8`.
    - `17³ r=1.170` (`dr=±0.0175 nm`): `relF=9.37e-7, relV=1.62e-6, relE=3.64e-8`.
- **v2 Best Timings (graph-timed, `2805 MHz` boost; `15³ r=1.263 cap=144` `8i` breakdown below):**
  | Config | Best Variant | `reb` | `bld` | `reb+bld` | `list/step` | `ljP` | `ljV` (`Trace1`) | `ep50` (`µs/step`) |
  |---|---|---:|---:|---:|---:|---:|---:|---:|
  | `15³ r=1.263 s=8 cap=144` | `Split4iDir` (`Split8iPar`) | `21.0` | `162.8` (`165.4`) | `183.5` (`186.0`) | `25.68` (`7/50`) | `20.88` | `23.07` | `47.15` (`47.11`) |
  | `15³ r=1.263 s=8 cap=192` | `Split4iDir` (`Split8iPar`) | `21.5` | `163.4` (`165.9`) | `183.6` (`186.3`) | `25.70` (`7/50`) | `21.00` | `23.14` | `47.26` |
  | **`15³ r=1.316 s=10 cap=192`** | **`Split4iDir`** | **`21.6`** | **`170.6`** | **`187.9`** | **`18.79` (`5/50`)** | `24.19` | `26.35` | **`44.05`** |
  | `16³ r=1.195 s=5 cap=144` | `Split4iDir` (`Split8iStg`) | `21.1` | `151.0` (`151.6`) | `171.7` (`172.6`) | `34.34` (`10/50`) | `19.25` | `21.12` | `53.83` (`53.58`) |
  | `16³ r=1.220 s=6 cap=144` | `Split4iDir` (`Split8iStg`) | `21.1` | `152.8` (`154.0`) | `173.7` (`173.9`) | `31.27` (`9/50`) | `20.66` | `22.47` | `52.13` (`52.06`) |
  | `17³ r=1.170 s=4 cap=144` | `Split8iStg` | `22.4` | `142.4` | `163.9` | `42.61` (`13/50`) | `17.64` | `19.55` | `60.20` |
- **3-Kernel Breakdown (`15³ r=1.263 cap=144`, `8i`):**
  - `Split8iDir`: `int = 71.1 + bnd = 58.3 + fb = 43.2 = 172.6 µs`
  - `Split8iStg`: `int = 66.0 + bnd = 60.5 + fb = 43.2 = 169.7 µs`
  - Class distribution on real `prod.gro` (`8,446` `8i` warps): `int = 5,088` (`60.2%`), `bnd = 2,743` (`32.5%`), `fb = 615` (`7.3%`).
  - **Root cause:** Although `buildFastInteriorKernel` dropped from `91` to `68–72` regs (`0 B` spill) and ran in `66.0–71.1 µs` (matching the `di_probe` `81.5 µs` full-grid floor!), `3` serial full-grid launches suffered `40% / 67% / 93%` early-exit warp holes (`fb`'s `7.3%` took `43.2 µs` due to serial launch + cell-crossing loop + `16 B` spill + `1`-active-warp-per-block fragmentation; `bnd` ran at `80–90` regs → `58.3–60.5 µs`).
- **Offline `prod.gro` `Pack==2` & `cpr=2` Roofline Check (for record):**
  - Applying Astra's `astra_search4.cuh` `Pack==2` (`__reduce_or_sync`) warp-strip compaction saves `13.8%` warp iterations on `15³`, `22.1%` on `16³`, `24.7%` on `17³`, and `19.7%` on `14³`.
  - Moving to `31³ cpr=2` with `y/z` reach trim (`25` strips `≤ 32`) cuts `r=1.263` warp iterations another `-27.1%` (`I=8`: `162,259 → 118,353`) / `-40.7%` (`I=4`: `304,410 → 180,499`).
  - `max|j - i|_central ≤ 5,024` on `15³` (`≤ 4,675` on `16³`, `≤ 4,402` on `17³`, `≤ 5,392` on `14³`), so 100% of central neighbors fit inside signed `int16_t` deltas.
- **Decision (CLOSED `15³ cpr=1` `V10`-`uint32` branch):** Even at the `di_probe` bare interior-only floor (`81.5 µs` + `21.0 µs` rebuild = `102.5 µs` = `14.35 µs/step` at `s=8`, `7/50`), `15³ cpr=1` `V10`-`uint32` cannot beat Astra `V16` `findNeighbors` (`204.5 / 50 = 4.09 µs/step`) + Opus `prune v2` (`62.8 × 7 / 50 = 8.79 µs/step`) = **`12.88 µs/step`** already validated today (before rolling-prune overlap). Recommended closing `15³ cpr=1` `V10`-`uint32` `direct_inner` and keeping `31³ cpr=2` + `Pack==2` + `int16_t` water-delta output strictly as a backup only if `V16 + Opus` rolling prune stalls.
