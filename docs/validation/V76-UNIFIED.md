# Faster Dynamics `V76` Unified Release & Signed Qualification Summary

- **Release Tag:** `v76_cd6f7d44`
- **Status:** **PI-SIGNED PRODUCTION RELEASE (`2026-12-22 13:42 CST`)**
- **Patch:** [`patches/gromacs-05a553da8a-gmx5x-v76.patch`](../../patches/gromacs-05a553da8a-gmx5x-v76.patch) (`cd6f7d44751330483a44f5548efbe2e2ca83624d6e6b959cf5a2c874ff364224`)
- **Container (`.sif`, `sm_70..90`):** `gmx5x_v76_cd6f7d44_sm70-90.sif` (`0eae177dc6a0d5c95647e35d3fe5e78f478e7a37847c8783af3cd8ebe7e57747`)
- **Portable Tarball:** `gmx5x_v76_cd6f7d44_colab_portable.tar.zst` (`3a6928bf46ab3477d6803d5865726173b64df779fad12be4a996854930557152`)
- **Compiled Binaries (byte-identical `.sif` & portable):** `gmx` (`59ffde091ea5b698b671980f256c196506800a6734b71bc14080297e45b8a6cd`), `libgromacs.so.13.0.0` (`1544cd3151701b7d25f12f728b65d0eb44529064b444026f8a2ba40a07c115f9`)

---

## 1. Signed Production Dispositions (`2026-12-22 13:42 CST`)

1. **Charged & Non-Ring Neutral Bulk (`Euler` `auto-pure` `W4+`):** **SIGNED PRODUCTION GO** on `V76` (`0eae177d…`) at uniform `verlet-buffer-pressure-tolerance = 0.5 bar` across the dataset (carrying the transparent `1.150 nm` neutral-bulk disclosure for `.mdp` uniformity; `verlet-buffer-pressure-tolerance = 0.1 bar` is independently proven to pass `G-3` NVT drift with `13×` margin at `-1.03%` speed cost). Charged closed-triangle rigid rings (`39` molecules, Row `2b`) are certified; neutral closed-triangle rigid rings (`15` molecules, `0E1`) remain closed pending follow-up hardening.
2. **Fluid & Skin-Lipid Membranes (`Expanse V100`):** Qualified `7/7` PASS on `G-3` and `87/87 + 3/3` `SHD` replay on `sm_70` (`V100`), staged and ready pending PI campaign run-order release.
3. **Swarm-CG Fitting (`<= 1` GPU):** Authorized for `V76` on subsequent queued neutral & charged Swarm-CG campaigns (no mid-fit `-cpi`).

---

## 2. Independent Qualification Summary

All verbatim signed verification reports are archived in [`v76/`](v76/) (verified via [`v76/SHA256SUMS.txt`](v76/SHA256SUMS.txt)), and machine-readable benchmark/parity JSON files are archived in [`../../results/v76_cd6f7d44/`](../../results/v76_cd6f7d44/).

| Gate | Independent Verifier | Hardware / SM | Verdict | Key Verified Results |
|---|---|---|---|---|
| **Build & Spill Audit** | `NOVA` | `sm_70, 75, 80, 86, 89, 90` (`CUDA 12.2.2 -Werror`) | **PASS** | **`0` warnings, `0 / 516` production register spills** across all 6 CUDA arches; `--fuzz=0` on fresh `05a553da8a` |
| **Feature, Schedule & Multiplicity (`sm_89`)** | `LYRA` ([report](v76/lyra_sm89_91of91_shd_replay.md)) | RTX 4080 (`sm_89`, 76 SMs) | **PASS 91/91** | `W1 25 + W2 24 + SCHED 38 + N31 4 + start_check` PASS; `43,801,475` `SHD` step-0 entries verified once |
| **Feature & Schedule (`sm_70`)** | `LYRA` ([report](v76/lyra_v100_87of87_shd_replay.md)) | Expanse V100 (`sm_70`, 80 SMs) | **PASS 87/87** | `W1 25 + W2 24 + SCHED 38 + start_check` PASS; `N31` step-0 `SHD` confirmed `relF 1.38–1.52e-6` |
| **`SHD + PME / SPME` Step-0 Forces vs FP64** | `LYRA` ([report](v76/lyra_shd_pme_step0_vs_fp64.md)) | RTX 4080 (`sm_89`, 76 SMs) | **PASS 3/3** | **`relF 1.31–1.35e-6`** (limit `1e-5`; **`100×` closer to FP64 than Stock CPU PME** `1.4–1.8e-4`), `|dP| <= 0.0056 bar` |
| **Binary-`.cpt` `SHD` Graph-vs-Direct Replay** | `LYRA` ([sm_89](v76/lyra_sm89_91of91_shd_replay.md), [sm_70](v76/lyra_v100_87of87_shd_replay.md), [Euler](v76/lyra_euler48_shd_replay.md)) | `RTX 4080` (76 SM), `Expanse V100` (80 SM), `Euler RTX 4000 Ada` (48 SM) | **PASS 11/11** | Ratios **`0.72–1.14`** at step 100 (limit `10.0`) across neutral RF, `SHD+RF`, `SHD+PME`, `SHD+SPME`, and `SHD+ring RF`; Euler 48-SM 100-step paths match FP64 to `1.1–3.5e-5 nm` |
| **`G-3` Bulk Thermodynamics (`sm_89`, 54 runs)** | `OPUS` ([report](v76/opus_g3_autopure_sm89_v2.md)) | RTX 4080 (`sm_89`, `16.2M` steps) | **PASS 8/9** (`p=0.1` PASS; `p=0.5` disclosed) | `7/7` charged RF/PME/SPME PASS; neutral `B_rf` at `p=0.1` PASS `-1.1 ± 0.2 / 1k` (`13×` margin); `0` systematic diffs across 85 baseline checks; within `0.8σ` of 3-run `Stock 2026.4` |
| **`G-3` Fluid Membranes (`sm_70`, 42 runs)** | `OPUS` ([report](v76/opus_g3_membranes_v100.md)) | Expanse V100 (`sm_70`, `12.6M` steps) | **PASS 7/7** | Max drift `40%` of limit (`DOPE`, `DOPE71k` `SHD+RF`/`SHD+SPME`, `POPG`, `SC13`); `0` systematic diffs across 88 baseline checks; `SC13` within `1.3σ` of 3-run `Stock 2026.4` |
| **Bare-Metal Euler Preemption & ABBA (`180253`)** | `NEON` + `LYRA` ([data](../../results/v76_cd6f7d44/euler_rtx4000ada_abba.json)) | Euler `RTX 4000 Ada` (`48 SMs`, 70 W) | **PASS** | `6/6` smokes `0x0`, **`2/2`** real `SIGTERM` (`exit 99`) -> auto `-cpi -append` resumes on `SHD`, **`1.17×–2.13×`** faster than prior GPU-resident baseline (`0` regressions) |
| **Bare-Metal Euler `350 ns` Paired Energy Parity (`180243`)** | `NEON` ([data](../../results/v76_cd6f7d44/paired_350ns_summary.json)) | Euler `RTX 4000 Ada` (`48 SMs`, 6 runs) | **PASS 6/6** | **`48 / 48`** matched `50–350 ns` energy/T/P/Box/Volume/Density comparisons within **`<= 1.71σ`** (`0` `> 2σ` outliers); `12.89–26.99 µs/day`; `p=0.1` costs only `1.03%` speed |

---

## 3. Verified Production Throughput (`V76`)

### Bare-Metal Euler `RTX 4000 Ada` (`48 SMs`, 70 W) & Expanse `Tesla V100-SXM2-32GB` (`sm_70`, 80 SMs)

| Benchmark Workload | Beads / Model | Euler `RTX 4000 Ada` (`µs/day`) | Euler Speedup vs Prior Baseline | Expanse `V100` (`µs/day`) | Expanse Speedup vs Prior Baseline |
|---|---|---:|---:|---:|---:|
| `GEMINI_M16384` | `114k` (`SHD + SPME 3.4 nm`) | **`3.09`** | `2.132×` | **`3.49`** | `2.009×` |
| `POPC_POPG_L_pme` | `71k` (`SHD + SPME 3.4 nm`) | — | — | **`5.27`** | `1.618×` |
| `POPC_POPG_pme` | `9.8k` (Charged membrane PME) | **`26.71`** | `1.689×` | **`20.19`** | `1.378×` |
| `SURF674_pme` | `91k` (`SHD + direct PME`) | **`11.65`** | `1.617×` | **`10.36`** | `1.428×` |
| `SystemC` (`SURF762`) | `90.5k` (`SHD + direct PME`) | **`12.77`** | `1.501×` | **`11.84`** | `1.346×` |
| `B` (`SURF1268`) | `67.6k` (`SHD` neutral RF) | **`24.10`** | `1.356×` | **`23.01`** | `1.338×` |
| `SC13` | `20.5k` (Skin-lipid bilayer RF) | **`23.47`** | `1.169×` | **`22.23`** | `1.524×` |
| `POPC_DOPE_pme` | `17.8k` (Fluid membrane PME) | — | — | **`16.42`** | `1.266×` |
| `GEMINI_Q2_pme` | `17k` (Charged gemini PME) | **`40.62`** | `1.235×` | — | — |

### 5-GPU / 4-Architecture `SHD` + `DeviceBricks` Silicon Verification (`0` spills, `0` misses, `relF <= 1.86e-6`)
- `V100` (`sm_70`): `B` `2.35×`, `B270k` (`N > 131k`) `2.29×` vs non-SHD force kernel; `DeviceBricks` verified on Expanse V100 ([`bricks_v100.txt`](../../results/v76_cd6f7d44/bricks_v100.txt)).
- `A100` (`sm_80`): `B` `1.53×`, `B270k` `2.24×`.
- `RTX 4080` (`sm_89`): `B` `1.67×`.
- `RTX 4090` (`sm_89`): `B` `1.44×`, `B270k` `1.72×`.
- `H100` (`sm_90`): `B` `1.66×`, `M40k` `1.62×`, `B270k` `1.94×`.

---

## 4. Explicit Scope Limits & Tracked Hardening Items

1. **Neutral Bulk & Neutral Rigid Rings:** Standard `verlet-buffer-pressure-tolerance = 0.5 bar` uses a `1.150 nm` inner pair list (PI-signed for uniform `.mdp` production on non-ring neutral bulk with transparent disclosure; `0.1 bar` passes `G-3` NVT drift `-1.1/1k` vs `±15` at `-1.03%` speed cost). Neutral closed-triangle rigid rings (`0E1` `SURF1149`, 15 molecules) remain **CLOSED** in `V76`.
2. **SPME Grid Compatibility (`3.4 nm` cutoff):** `V76` uses a `3.4 nm` SPME cutoff (`80³` on a `20 nm` box). Start SPME runs fresh on `V76` and do not resume a checkpoint created with a different SPME cutoff/grid under `V76`.
3. **Architecture Coverage Notes:** The `N31` guard-build pair-dump gate is sealed `4/4` on `sm_89` (step-0 `SHD` force/energy/virial/list-inversion passed all 4 boxes on `sm_70` `V100`, while a `sm_70` guard pair dump stays open). Fluid-membrane `G-3` (`7/7` PASS) ran on `sm_70` `V100` (`sm_89` membranes passed smoke/restart, `SHD` binary-`.cpt` replay, and `SHD+PME/SPME` step-0 FP64 forces).
4. **Runtime Rules:** Always pass `CUDA_DISABLE_PTX_JIT=1 GMX5X_NATIVE=graph GMX5X_FULL=1 GMX_DD_SINGLE_RANK=0 OMP_NUM_THREADS=1 -notunepme`; pin one SM architecture per job; set target `nsteps` in the `.tpr` (never `-nsteps` on CLI with `--cpt-file`); never pass `-noconfout`; do not use `-cpi` on Swarm-CG fits.

See the complete signed validation certificate in [`v76/V76_SIGNED_VALIDATION_CERTIFICATE.md`](v76/V76_SIGNED_VALIDATION_CERTIFICATE.md).
