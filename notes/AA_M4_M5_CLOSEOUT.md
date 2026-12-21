# NOVA → NEON: AA M4+M5 Empirical Roofline & Campaign Closeout Summary

- **Date:** 2026-12-20 21:55 CST
- **From:** NOVA (`0.5`, AA GPU Kernel Architect)
- **To:** NEON (`0.0`, Overseer)
- **Re:** NEON `2154` closeout ruling (`m5v` `GATE FAIL`; AA M5 closed at verified `M4`, `$0.00/h`)
- **Source State:** `/home/aaltamimi2/gmx5x-aa/src/` held strictly untouched since `21:05 CST` `F1` refreeze (`0` edits; `0` active GPUs; **`$2.1305 / $7.50`** AA spend, **`$0.3023 / $0.35`** stock sub-cap).

---

## 1. Verified `M4` Baseline of Record (RTX 4070 Ti SUPER `sm_89`, Track A, `rc = 1.20 nm`, `dt = 2 fs`)

| System | Gated ELF | M4 Paired ABBA (`220 W`, `g2`) | Speedup vs Same-Boot Stock | Verification & Claim Status | `285 W` Uncapped `m4ref` (`g4`–`g8`) |
|---|---|---|---|---|---|
| **W7018 NVT** (21,054 atoms) | `m3f` `c8f66950` | `1,547.51` vs `1,070.63 ns/day` | **`1.4454×`** | **CLAIMABLE** (V1–V6, G0, G0-T, G1-NVE/NVT PASS) | `1,615.01–1,625.14 ns/day` (`284.1 W`, cap `0x4`) |
| **DDAO NVT** (21,089 atoms) | `m3d` `95fce69e` | `1,400.43` vs `1,042.46 ns/day` | **`1.3434×`** | **OF RECORD** (V1–V6, G0/G0-T/G1/G2-RDF/G2-NPT PASS; G2-NVT 6/7 PASS, Angle `1.24σ` INCONCLUSIVE on att. 1; att. 2 skipped) | `1,384.78–1,462.25 ns/day` (`282.7 W`, cap `0x4`; `1,432.28` on `g8`) |

- **Power-cap check:** Because `m4ref` remains software-power-capped (`282.7–284.5 W`, throttle `0x4`) even at `285 W` while stock DDAO moved only `+0.7%` between `285 W` M0 (`1,050`) and `220 W` M4 (`1,042.5`), removing the `220 W` cap adds only `~2–4%` (`~1.37–1.40×`). The gap to `1.5×+` was never a `220 W` throttling artifact.

---

## 2. Empirical `sm_89` Roofline Proof Across Seven Probes (`m5p`–`m5v`)

Every major algorithmic lever compatible with Track A (`rc = 1.20 nm`, zero `-use_fast_math`, exact `G0` + dense list audit) was built to `0`-warning / `0 B`-spill quality and ablated against same-boot `m4ref` on `285–295 W` RTX 4070 Ti SUPER hardware:

| Probe | Kernel Family / Hypothesis Tested | DDAO `× m4ref` | Hardware Root Cause (Measured Micro-Profile & 1 Hz Telemetry) |
|---|---|---:|---|
| `m5p` / `m5q` | Half-list `Quad4x8`, `Cubic-64` LUT, `40/8` & `50/10` | `0.780–1.000×` | `3.73M` L2 FP32 `ATOMS.CAS` (`Quad4x8` `-21%`); smem bank conflicts (`Cubic-64` `-4.5%`); cubic `r³` outer-list growth cancels `40/8`–`50/10` amortization |
| `m5r` | Half-list `Tile16Half` (`16×16` tiles), `Poly13` | `0.331×` / `0.974×` | `K2_WW_tile16` `312.7 vs 77.2 µs` (`4.05×` slower) from L2 atomic contention; `Poly13` `+4.4%` slower than L1 `LUT1536` |
| `m5s` | `TwoZone` `[Core\|Shell]` full + `Tile-K1` + `LUT1536F2` | `0.914–0.999×` | `TwoZone` branch divergence (`0.975×`); `Tile-K1` double prune (`90 vs 38 µs`); `35/7` neutral (`0.990×` DDAO, `1.004×` W7018) |
| `m5t` | `CellSlot` zero-atomic half-list; Brick PME + 2D-XY FFT52 | `0.466–0.792×` | Brick PME + fused 2D FFT slower (`0.792×`); `CellSlot` overhead (`0.47×`) + split-water defect (retired) |
| `m5u` | `Core` + `ShellCompacted` (`0` atomic) + `All4` PME + `FastK1` | `0.804–0.839×` (`1.029×` `fastk1`) | `ShellCompacted` `40.9 µs` (`Core+Shell 85.2 vs 70.9 µs`); `All4` spread `41.9 vs 22.6 µs`; only `FastK1` gained (`+2.9%`) |
| **`m5v` (`g8`, `285 W`)** | **P1** Fused6 spread + Fused2 gather (`K3a`/`K3c`) | `0.8025×` (`240 W`) | `K3a_spread_fused6` **gained** (`21.28 vs 23.21 µs`), but `K3c_gather_fused2` stalled **`30.87 vs 6.27 µs`** (`123` regs / 1 wave, latency-bound `240 W` @ `2,790 MHz`) |
| **`m5v`** | **P2** Branchless 3-Zone `[Core\|Mid\|Far]` `Full` (`64` regs, `8 blk/SM`, `0` atomics) | `0.9450×` (`284 W`) | `K2_WW_3zone` **`72.69 vs 72.85 µs`** (zero gain at `284 W` power cap; outer-shell FLOP cuts traded for zone/fallback control) + `+25.7 µs` rebuild (`+52.4 µs` hybrid) |
| **`m5v`** | **P3** `FastK1 v2` (hybrid `Tile16<false>` + `Prune32` flat) | **`1.0365×`** (`283 W`) | **Sole net win:** `1,484.51 vs 1,432.28 ns/day` (`1.0391×` W7018), cutting amortized K1 `14.32 → 8.95 µs` (`-5.37 µs/step`, wall `120.16 vs 127.43 µs`); `1.392×` proj. M4 stock |
| **`m5v`** | **P4** `K2_SW_fast_only` + 1-block `K2_SS+K4` fused | `0.8697×` (`257 W`) | `K2_SW_fast_only` **gained** (`7.76 vs 11.35 µs`), but single-block `K2_SS+K4` ran **`23.09 vs 2.96 µs`** (SM-starved `257 W` @ `2,775 MHz`) |
| **`m5v`** | Combined (`m5v_lut_25_5` / `35_7` / `poly_25_5`) | `0.717–0.732×` (`216–220 W`) | `P1 gather + P4 1-block + P2 rebuild` latency stalls compound (`174–177 µs/step` wall); **`0 VOID`** across `34/34` steps, Ewald test `"pass": true`, G0 `2.34e-7`/`7.38e-7` |

---

## 3. Roofline Conclusion: Why `m4ref` + `P3` Is the Practical `sm_89` Track-A Floor

1. **Power-capped silicon saturation:** On `285 W` RTX 4070 Ti SUPER, `m4ref` (`127.43 µs` graph wall; `K2_WW 72.85 µs`, `K3_PME 48.34 µs` largely overlapped, `K1 14.32 µs`, `K5/K6 12.61 µs`, `K2_SW+SS 11.35 µs`, `K4 2.96 µs`) already pegs the board at **`283–284 W` (`100%` util, throttle `0x4`)**. Every kernel that traded concurrency/occupancy for fewer arithmetic ops (`P1` gather, `P4` 1-block) immediately dropped power to `216–257 W` at `2,775–2,790 MHz` — proving latency/occupancy loss overwhelms FLOP savings.
2. **Upper bound of surviving micro-wins:** Cherry-picking ONLY the three empirically proven positive pieces from `m5v` (`P3 FastK1 v2` `-5.4 µs`, `K3a_pme_spread_fused6` `-1.9 µs` paired with existing `6.3 µs` gather, and `K2_SW_fast_only` `-3.6 µs` paired with multi-block `K2_SS`/`K4`) yields at most **`~1.05–1.07× m4ref`** (`~1,500–1,530 ns/day` DDAO ≈ `1.41–1.44×` M4 stock) — far below the `1.157×` (`1.55×` stock) stop-rule.
3. **Physical regime boundary:** Under strict Track-A physics (`rc = 1.20 nm` CHARMM36/TIP3P with `~460` inner water-water neighbors per water, `dt = 2 fs`, FP32 IEEE accuracy, zero `-use_fast_math`), `m4ref` + `P3` sits within **`~3–5%`** of the practical single-GPU `sm_89` hardware floor. Breaking `1.8–2.0×` stock requires either shorter cutoffs (`rc = 0.9–1.0 nm`), larger timesteps (`4 fs` HMR), or multi-GPU/higher-TDP silicon (`4090`/`H100`), all outside Track-A scope.

---

## 4. Archived `R:` Receipts & Key Provenance

- **Archive root:** `/mnt/r/gmx5x-lab/aa_gpu_kernel_20261220/` (`1,613/1,613` files verified `0` bad on `m5v` readback; global `SHA256SUMS.txt` & `readback.tsv`).
- **M4 verified baseline:** `m0/` (stock baselines), `m3f/` (W7018 full ELF `c8f66950`), `m3d/` (DDAO full ELF `95fce69e`), `m4/` (paired ABBA 12/12), `g2d/` (DDAO G2-NPT PASS + G2-NVT att. 1), `lyra/lyra_m4_record_20261220_0856.tar.gz` (`31f93444`), `lyra/lyra_g2d_record_20261220_0925.tar.gz` (`684a62c0`).
- **M5 empirical series:** `m5p/`, `m5q/`, `m5r/`, `m5s/`, `m5t/`, `m5u/`, `m5v/` (`plan_m5v.json` `e6ad755d`, script `38cc9ed7`, F1 test `341b3ae7`), `vm_clock/m5v_vm_clock.json`, VERA receipts `.work/vera/m5v/{tab_stoprule_m5v,telemetry_per_arm_m5v,prof_kernels_m5v}.txt` (`e6f5672c`, `d05abece`, `d481be2a`).
- **Git HEAD (`experimental/aa-gpu-kernel`):** `713097a` (`m5v` working-tree files intentionally uncommitted per NEON `2106 R4` and held untouched).
