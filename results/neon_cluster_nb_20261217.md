# `src/neon_cluster_nb_lab.cu` — `sm_89` Benchmark & Closure Receipt

- **Date / Slot:** 2026-12-17, `15:15:55–15:16:13 CST` (`21:15:55–21:16:13 UTC`, `19 s` total build+run; confirmed `0 %, 10 MiB, 210 MHz`, `0` compute apps, `.work/neon` removed, `32 GB` free at `15:16:57 CST`; released `~1 min` early before `15:18 CST` deadline).
- **Source:** `src/neon_cluster_nb_lab.cu` (`sha256: 37655fde4365877bbeef75cce8485c434417ba08137d04b21e1264cc3ed5a3a2`).
- **Host / GPU:** Vast.ai `66462082` (`gmx5x_dev_g1`), RTX 4070 Ti SUPER (`SM 8.9`, 66 SMs), CUDA `12.8.93`, `0 % / 10 MiB` pre-idle.
- **Fixture:** `build/list/B.cgl` (`n=67,566`, `nTypes=5`, `waterType=4`, `qAllZero=1`, `rvdw=1.100`, `box=20.05846³ nm`).
- **Build:** `BUILD_RC=0`, **`0` warnings**; all force & prune kernels `39–40` regs (`buildClusterAabb4` `32` regs), **`0 B` stack/spills** (`100%` Ada SM occupancy).

## 1. Parity Summary (vs exact FP64 CPU reference)
- **GPU `prune4x4Kernel` (exact `4×4`):** **`8/8` bit-exact PASS** across all `(ncxy, r)` full/half configs (`605762/605762`, `62388/62388`, `302881/302881`, `31194/31194`, `601854/601854`, `62608/62608`, `566220/566220`, `56958/56958`, `646630/646630`, `68098/68098` and matching half counts).
- **Half-list (`H4x4`, `H8x4`):** ALL PASS (`relF = 1.14–1.51e-6`, `relV = 2.80e-7–1.31e-6`, `relE = 3.80–4.19e-8`, `dispF = 7.40e-7–1.28e-6`).
- **Full-list (`F4x4`, `F4x4_16`, `F8x4`, `F4x8`):** step-0 `relF = 1.218–1.221e-5` (slightly above the lab's tight `1.0e-5` print threshold, `41×` below Gate-1 `5e-4` spec) from 1 single PBC boundary pair right at `rr == rc2` (`ax - (b.x + sh.x)` vs asymmetric `nbnxmDispHost`); **`relV = 5.04e-7–1.086e-6`, `relE = 3.80–4.20e-8`, displaced unwrapped `dispF = 1.88–2.24e-6`** (all pass `1e-5`).

## 2. Timings (`µs`, CUDA-graph median of 11 × 80 reps)
| Config | Bucket (`ww0/wwP/mix`) | Pairs (`M`) | List (`MB`) | Best Kernel | Plain (`bare`) | `Trace1` Vir | Ener |
|---|---|---:|---:|---|---:|---:|---:|
| `4×4 ncxy=21 s=8 r=1.218` (exact) | `81.7 / 8.4 / 9.9%` | `11.86` | `2.05` | `F4x4 rcpApp u4` | **`28.79`** | `31.23` | `36.29` |
| `4×4 ncxy=21 s=8 r=1.218` (exact) | `81.7 / 8.4 / 9.9%` | `11.86` | `2.05` | `F4x4 rsqApp u4` | `29.91` | `31.87` | `38.16` |
| `4×4 ncxy=21 s=8 r=1.218` (exact) | `81.7 / 8.4 / 9.9%` | `11.86` | `2.05` | `F4x4 rcpApp u2` | `30.93` | `32.55` | `36.66` |
| `4×4 ncxy=21 s=8 r=1.218` (exact) | `81.7 / 8.4 / 9.9%` | `11.86` | `2.05` | `F4x4 rsqrtf u2` | `33.73` | `36.04` | `40.77` |
| `4×4 ncxy=21 s=8 r=1.218` (exact) | `81.7 / 8.4 / 9.9%` | `11.86` | `2.05` | `F4x4_16 rcp u4` | `29.28` | `30.49` | `35.61` |
| `4×4 ncxy=21 s=8 r=1.218` (exact, half) | `79.9 / 8.2 / 11.9%` | `6.07` | `1.09` | `H4x4 rcpApp u4` | `56.10` (`54.87`) | `56.42` | `57.13` |
| `4×4 ncxy=24 s=8 r=1.218` (exact) | `81.7 / 8.5 / 9.8%` | `11.79` | `2.03` | `F4x4 rcpApp u4` | **`28.74`** | `31.94` | `37.25` |
| `4×4 ncxy=21 s=8 r=1.218` (aabb) | `81.1 / 9.8 / 9.0%` | `17.80` | `3.05` | `F4x4 rcpApp u4` | `39.77` | `42.74` | `50.03` |
| `4×4 ncxy=21 s=5 r=1.169` (exact) | `81.8 / 8.2 / 9.9%` | `11.07` | `1.91` | `F4x4 rcpApp u4` | **`27.14`** | `30.36` | `35.25` |
| `4×4 ncxy=21 s=10 r=1.259` (exact) | `81.6 / 8.6 / 9.8%` | `12.68` | `2.19` | `F4x4 rcpApp u4` | `30.72` | `33.47` | `39.27` |
| `8×4 ncxy=21 s=8 r=1.218` (exact) | — | `15.03` | — | `F8x4 rcpApp u4` | `30.59` | `33.91` | `40.97` |
| `4×8 ncxy=21 s=8 r=1.218` (exact) | — | `15.03` | — | `F4x8 rcpApp u4` | `30.40` | `33.98` | `40.90` |
| `8×4 ncxy=21 s=8 r=1.218` (exact, half) | — | `7.78` | — | `H8x4 rcpApp u4` | `45.86` (`44.48`) | `46.81` | `48.10` |

**GPU `prune4x4Kernel` (`outer r=1.669`, `2.317M` full / `1.167M` half):**
- `s=8 r=1.218`: Full `aabb = 22.20 µs`, `exact = 69.61 µs`; Half `aabb = 15.70 µs`, `exact = 38.37 µs`.
- `s=5 r=1.169`: Full `aabb = 21.95 µs`, `exact = 62.12 µs`; Half `aabb = 15.81 µs`, `exact = 36.65 µs`.
- `s=10 r=1.259`: Full `aabb = 22.39 µs`, `exact = 74.48 µs`; Half `aabb = 16.01 µs`, `exact = 41.32 µs`.

## 3. Takeaways & Decision (CLOSED `4×4`/`8×4`/`4×8` Cluster Branch)
1. **Why cluster NB loses to `1×1` `compact::lj`:** `F4x4` does cut cost per pair `2.2×` (`1.86 µs/M` incremental slope + `~6.7 µs` `mix`/`wwP` tail intercept, vs `~4.1–4.5 µs/M` for `1×1`), **but** `4×4` evaluates `11.86M` pairs (`2.58×` of `1×1`'s `4.60M`) → `28.74 µs` vs `compact::lj` `18.1–20.9 µs`. Even `22.0 µs` (`mix`-tail-free) loses.
2. **Half-list (`H4x4`, `H8x4`) rejected:** Global FP32 `atomicAdd` on `f[j]` adds `+15–26 µs` on Ada even with `4×/8×` warp-reduced `f_j` (`44.5–54.9 µs` bare).
3. **Cluster prune:** Exact `4×4` prune (`69.6 µs`) is slower than Opus's `1×1` `launchRollingPrune` (`57.9 µs`); AABB `4×4` prune is fast (`22.2 µs`) but inflates NB to `39.8 µs`.
4. **Actionable finding carried back to `1×1` `compact::lj`:** Inline PTX **`rcp.approx.ftz.f32`** (single `MUFU.RCP`) beat `rsqrtf` by **`-4.9 µs` (`-14.6%`, `33.73 → 28.79 µs` with `u4`)** and `rsqrt.approx.ftz.f32` by `-1.1 µs` — unlike `V15`'s slow Newton-Raphson `__frcp_rn` (`+4 µs`) — while keeping `relV = 1.08e-6`, `relE = 4.13e-8`, `dispF = 1.88e-6`.
