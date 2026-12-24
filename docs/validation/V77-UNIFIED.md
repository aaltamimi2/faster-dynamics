# Faster Dynamics `V77` (`v77_rc2_570137fe`) — Unified Single-SHA 4-Card Production Qualification Certificate

- **Release Tag:** `v77_rc2_570137fe` (Frozen **Stack 16**, `KIRA P11` excluded)
- **Qualification Date:** `2026-12-23`
- **Qualification Scope:** Pure Single-SHA Zero-Waiver 4-Card Production Certification (`sm_70..sm_90 + compute_90` PTX, `FAST_MATH=OFF`), cryptographically verified (`sha256sum -c OK`) across all 4 storage sites (`Local`, `R:`, `UW Euler`, `SDSC Expanse`) and independently qualified across **4 physical GPU architectures/cards** (`RTX 4080 sm_89 76 SM`, `Euler vanlehn 70W RTX 4000 SFF Ada sm_89 48 SM`, `Euler research RTX A4500 sm_86 56 SM`, `SDSC Expanse Tesla V100 sm_70 80 SM`).
- **Zero Per-System Env Workarounds:** All `48` paired ABBA benchmark rows and all `51` `OPUS` drift parity rows (`44 sm_89 + 7 sm_70`) ran with **zero `GMX5X_SHD_EXTRA_BRICKS`** and default `V77` auto-dispatch.

---

## 1. Cryptographic Provenance (Single Build Verified Across All 4 Storage Sites)

| Artifact | Path / Site | SHA-256 |
|---|---|---|
| **Unified `V77` Release Patch (`95` files, `--fuzz=0` on `05a553da8a`)** | `patches/gromacs-05a553da8a-gmx5x-v77.patch` (also on `R:`) | `570137fefa2c8ea3ae6b38cc0f289b08b6769bd4d0ad9ac3dac2be2485141de0` |
| **Multi-Arch Singularity/Apptainer `.sif` (`517 MB`, `sm_70..sm_90`)** | Local: `.work/sif_build/releases/v77_rc2_570137fe/gmx5x_v77_rc2_570137fe_sm70-90.sif` | `65c7397eff0e66ff41db72d0df850382aed2b3187b6f0424e987202d94afc01c` |
| **`R:` Persistent Archive Copy (`sha256sum -c OK`)** | `/mnt/r/gmx5x-lab/releases/v77_rc2_570137fe/gmx5x_v77_rc2_570137fe_sm70-90.sif` | `65c7397eff0e66ff41db72d0df850382aed2b3187b6f0424e987202d94afc01c` |
| **UW Euler Copy (`sha256sum -c OK`)** | `~/gmx5x_sif/v77_rc2_570137fe/gmx5x_v77_rc2_570137fe_sm70-90.sif` | `65c7397eff0e66ff41db72d0df850382aed2b3187b6f0424e987202d94afc01c` |
| **SDSC Expanse Copy (`sha256sum -c OK`)** | `/expanse/lustre/scratch/aaltamimi/temp_project/gmx5x_sif/v77_rc2_570137fe/gmx5x_v77_rc2_570137fe_sm70-90.sif` | `65c7397eff0e66ff41db72d0df850382aed2b3187b6f0424e987202d94afc01c` |
| **Container `/opt/gmx5x/v77/bin/gmx`** | Inside `.sif` (verified on all 4 cards) | `59ffde091ea5b698b671980f256c196506800a6734b71bc14080297e45b8a6cd` |
| **Container `/opt/gmx5x/v77/lib/libgromacs.so.13.0.0`** | Inside `.sif` (`57×6` cubins + `57 compute_90` PTX) | `8f3780e589e5dbd4be82c0c69ac835d4fb54c71a2eb4aa4fe8e3afd072fd330b` |
| **Container `/opt/gmx5x/bin/gmx5x_hpc_run.sh`** | `container/gmx5x_hpc_run.sh` (refuses raw `-cpo rc=80`, V76 `3.4` meta `rc=84`) | `57ce6a5333e5e2b1a0d7f40edf4be7910efea7a3cf4cdc93b9d5219b00de5397` |
| **Bundled `/opt/gmx5x/bin/gmx_swarmcg_wrapper_prod.py`** | Inside `.sif` (legacy Berendsen RF path — see Section 6 for `C-rescale` overlay) | `3839795d7468380cea61db5e223b723e24a31f3f34b6828f56fe22e1bbb8ede3` |
| **6-Arch `0`-Spill Compiler Gate Report (`NOVA` + `ASTRA`)** | `results/v77_rc2_570137fe/gate_6arch_report.json` | `cf334264298bbf5f12b0554844f82e5d59374c1e00654134d59a9b9eb7e62a4f` |
| **`sm_89` `GMX5X_GUARD_TEST` Bundle (`28 MB`)** | `/mnt/r/gmx5x-lab/releases/v77_rc2_570137fe/v77_rc2_570137fe_sm89_guard.tar.zst` | `448f8609fae1dd51f6c8a9ed875e5b75ba41908491fd7a6f24260fa840cbf261` |
| **`LYRA` 4-Card Sealed Receipt Index (`195` files)** | `/mnt/r/gmx5x-lab/releases/v77_rc2_570137fe/lyra_receipts/RECEIPTS_RC2.sha256` | `891dc9210c972cc0d67a700e3dd41ca6fbad70e4e54abd6656537495d651269e` (kit `SHA256SUMS`: `fafbd0efd17c1593…`) |
| **`ASTRA` Stack 16 Seals (`37` + `364` + `46` + `263` files)** | `/mnt/r/gmx5x-lab/releases/v77_rc2_570137fe/astra_receipts/` | `430fea4bee68` / `d7c69af6ef42` / `3eb5bd3eee4d` / `3a8fd506a443` |
| **`OPUS` `44/44` `sm_89` Drift Summary** | `results/v77_rc2_570137fe/opus_drift_sm89_summary.json` | `32a554fafdd8b64357571e837bec4180309cce5af06eab4260f8324211e46b51` (`all.txt`: `dc7377ffd515dec2…`) |
| **`OPUS` `7/7` `sm_70` (`V100`) Fluid Drift Summary & Archive** | `results/v77_rc2_570137fe/opus_drift_sm70_summary.json` (`R:` `v77_fluid_v100_65c7397e.tar.gz`) | `8a9f79264bc1234ff004062fba9279120973e5f9fb2340ce9d4105de2e276a22` (tarball: `404cc3857fe309cb…`) |
| **`OPUS` Combined 2-Card Release-Gate Rows (`45/45` PASS, `0` waivers)** | `results/v77_rc2_570137fe/opus_drift_both_cards_gate_rows.json` | `a0b81ea7468ed80e0c5c2640661b71a0114c015095863d09c023caad0476f187` |

### Unified `V77` Engineering Stack (`Stack 16`, Strict IEEE `FAST_MATH=OFF`, `100%` Stock Physics)

- **Universal One-Chain CUDA-Graph Execution (`ORION`):** Topological `requireOneChain()` verification enforces single-chain execution across all GPU architectures (`0` Xid 31 on Driver `580` across multi-lane Euler Ada and A4500), proved live on RTX 4080 (`5/5` planted-branch tests: all `3/3` planted concurrent forks stopped with `0` replays before capture; both clean graphs ran `1,001` steps with `19` replays, `0x0`).
- **Auto-Stride List Renewal & SPME Charge-Brick Pipeline (`ATLAS` `01–08`, `10–12` + `ASTRA` Dispatch):** Automatic `stride=10` pair-list cadence (`0.5 bar` pressure-loss bound), dedicated SPME `charge_bricks` (`kNear=2048`), equal-weights 2-wave Ada LJ load balancing, longest-first LJ (`08`), **`0.70 nm` charge-brick renewal buffer (`10`)**, cheaper charge-brick renewal (`11`), and box-fitted space-filling curve (`12`) — cutting `W4_DOPE142k` charge renewals from `8.0 -> 2.0` per 50 steps (`254 -> 78 µs` per renewal, `141 -> 106 µs/step`, `-25%` kernel time on RTX 4080 in a 400-step `KIRA` CUPTI trace) with zero `GMX5X_SHD_EXTRA_BRICKS`.
- **Custom 3-Kernel SPME FFT & Fused Mesh Path (`SOLIS` Drops `1–7`):** Custom 3-kernel FFT+solve replacing cuFFT overhead, fused `spread+FFT1` and `FFT3+gather`, 3-card-tuned direct-vs-SPME cutoffs, FP32-pair reciprocal energies, `36 B` `locate`, Drop `6` larger butterflies, and Drop `7` `solveLines` full-tensor virial (`64` registers vs `79–80`).
- **Bonded, Coupling, Update & Constraint Acceleration (`KIRA` `P1–P10`; `P11` excluded):** Fast double-float `E_kin`, whole-molecule joined bonded kernels (`joined_molecules`), `pack_in_update`, parallel RNG, constraint virials, neutral-bulk fused update, and `joinPlanes` fused into update & constraints (`P10`). (`KIRA P11` regressed `2×2` membranes by `+1.6 µs/step` on RTX 4080 and was cleanly excluded prior to freeze.)

---

## 2. Compiler Gate, Register Spills & Independent CPU/Host Verification

### A. 6-Architecture `0`-Spill Compiler Gate (`NOVA` + Independent `ASTRA` Audit)
- **Report:** `results/v77_rc2_570137fe/gate_6arch_report.json` (`cf334264298b…`), CUDA `12.2.2 -Werror all-warnings`, `FAST_MATH=OFF` verified.
- **Targets (`8/8` PASS):** Production `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90` + `GMX5X_GUARD_TEST` `sm_89`, `sm_70`.
- **Kernels & Spills:** **`668 / 668` kernels per target** (`619 astra_md_gpu` + `49 astra_device_list`), **`5,344` kernel entries and `7,856` function-property records** audited independently by `ASTRA` (`16` compiler logs): **`0` warnings, `0 / 0` register spills**.

### B. Independent Host, CPU & Wrapper Audits (`ASTRA` + `ORION`)
- **`ASTRA` Stack 16 Seals (`364/364`, `d7c69af6ef42`; Secondary `46/46`, `3eb5bd3eee4d`):**
  - `8,386,533` host routing assertions, `61/61` TPR controls, `22/22` final `LYRA` kit routes (max computed list-renewal pressure loss `0.499390076846 bar` vs `0.5 bar` limit), `25` legacy plan reads + `136` negative controls, `15,120/15,120` label sweeps.
  - Exact `3.9 nm` `142k` origin sweep: **`96/96` PASS**, `164,600,388` directed pairs, max `3,433` records/part (down from `4,094` in RC1), all single-part, `0` lost/doubled/wrong flags/stops; plus `30` synthetic motion frames (`56,601,696` directed pairs, `0` failures).
  - Additional `192/192` charge-list preflight & `192/192` FFT planner / `Line::begin` sanitizer checks across `16` TPRs × `12` SM/shared-memory profiles (`48/56/76/80/108/132` SMs).
  - Wrapper `57ce6a53` CLI verification: **`14/14` PASS** (`--cpt-file` supported; all `4/4` raw `-cpo` variants refused `rc=80` before creating files; legacy V76 `spme_max_radius=3.4` metadata refused `rc=84` even with `--allow-arch-mismatch`).
- **`ORION` Exact Stack 16 CPU Verification (`570137fefa2c`):** Byte-exact match across all `85` engine files in `src/gromacs/gmx5x`; step-10/20 restart (`POPG` NPT) and `3`-epoch graph replay bitwise equal (`0x0`); release + guard front ends `0` errors / `0` warnings.

---

## 3. Four-Card FP64 Oracle, Old Bar & Guard Verification (`LYRA`, SIGNED PASS)

**`LYRA` Verdict:** **SIGNED PASS** across all four physical cards on identical single-SHA image `65c7397eff0e` (`libgromacs 8f3780e589e5`, `gmx 59ffde091ea5`, spot kit `d1faa1d57a41`).

| Check | Local RTX 4080 | Euler `vanlehn` 4000 SFF Ada | Euler `research` RTX A4500 | SDSC Expanse Tesla V100 |
|---|---|---|---|---|
| **Architecture, SMs** | `sm_89`, `76 SMs` | `sm_89`, `48 SMs` | `sm_86`, `56 SMs` | `sm_70`, `80 SMs` |
| **Host Driver** | `617.24` (WSL2) | `580.159.04` (`euler10`) | `580.159.04` (`euler06`) | `580.178.04` (`exp-7-59/60`) |
| **Checks B, C, D: boxes vs FP64** | **22 / 22** | **22 / 22** | **22 / 22** | **22 / 22** |
| **Checks B, C, D: single checks** | **6,641 / 6,641** | **6,641 / 6,641** | **6,641 / 6,641** | **6,641 / 6,641** |
| **Worst whole-box `relF` (limit `1e-5`)** | `2.6e-6` | `2.7e-6` | `2.6e-6` | `2.95e-6` |
| **Check A: Old Bar (`W1 25, W2 24, SCHED 38, N31 4`)** | **91 / 91** | **91 / 91** | **91 / 91** | **91 / 91** |
| **Check A: Extra kit (`A2` rule, `5 fs`/limiter/`CBTDIHS`)** | **6 / 6** | **6 / 6** | **6 / 6** | **6 / 6** |
| **Check A: Graph replay vs `4` direct runs (`6` boxes, `200` steps)** | **bit-identical** | **bit-identical** | **bit-identical** | **bit-identical** |
| **Live `SIGTERM` (`99`) -> V76 `3.4` (`84`) -> Auto-Resume (`0x0`)** | **PASS (`0x0`)** | **PASS (`0x0`, `0` Xid)** | **PASS (`0x0`, `0` Xid)** | **PASS (`0x0`, `0` ECC)** |
| **Forced Overflow Stops (`sm_89` Guard Build `448f8609`)** | **PASS (direct + graph `4/4`)** | *(1 card sufficient)* | *(1 card sufficient)* | *(1 card sufficient)* |

- **Total FP64 Checks:** **`26,564 / 26,564` PASS** across the 4 cards (`relF <= 3.0e-6`, pressure component `<= 0.024 bar` vs `0.05 bar` limit, auto-stride pair-entry pressure `<= 0.0006 bar` vs `0.5 bar` limit, all `6` motion-caused `0.70 nm` charge-brick renewals + step `110` on both `142k` membranes verified).
- **Direct & Graph-Mode Forced Overflow Stops (RTX 4080 `sm_89` Guard Build):**
  - Direct mode: LJ brick overflow (`mem18_dope`, limit `1,531` -> stopped in motion at step `30`, `flags=0x100000`, `361/361` pre-stop checks exact; `1,700` finished `674/674`); Charge brick overflow (`spme_gemini`, limit `1,575` -> stopped in motion at step `48`, `flags=0x80000`, `240/240` pre-stop checks exact; `1,631` finished `338/338`).
  - Graph mode (`run_forced_graph.sh`): **`4 / 4` PASS** (both stops halted cleanly in graph mode with no final files written).
- **Mandatory `LYRA` Scope & Wording Disclosures:**
  1. **Flags (`0x40000`):** `failure_flags=0x0` holds for all `22/22` spot boxes and `77/79` GPU runs of Check A on every card. The two zwitterion boxes of `W1` (`zwit27_c1`, `zwit27_p12`) report `0x40000` (warning: excluded charged pair farther apart than the cutoff) on all four cards, identically to `V76.1b`; both finish and pass.
  2. **Same-Card Bit-Identical Replay:** `"Bit-identical"` holds for repeated runs on the same card (shown for six boxes over 200 steps, scored via `replay_v77.py` `a5eceb723b13`). Between two different cards, at most `6` of `475` dumps agree; the others differ by floating-point rounding.
  3. **Swarm-CG `V74` Path in Old Bar:** `21` of the `63` GPU runs behind the old bar are small Swarm-CG boxes running on the approved `V74` kernels inside the `V77` binary.
  4. **Step Horizon:** `LYRA`'s oracle checks cover at most the first `110` steps of a run (`200` steps in the replays); longer runs are verified by `OPUS`'s multi-nanosecond conserved-energy drift suite (Section 4).
  5. **Graph-Mode Forced Stops:** Both graph-mode forced stops occurred at the end of the first `50`-step block before a graph was recorded (`captures=0`). Replayed graph blocks read failure flags in the same `drain` function, verified by code inspection rather than a live replayed-graph overflow run.
  6. **Untested Silicon:** `LYRA` checks did not run on physical `sm_75`, `sm_80`, or `sm_90` cards (those architectures are verified by the `668/668` `0`-warning / `0`-spill fatbin gate and `compute_90` PTX).

---

## 4. Long-Run Thermodynamic & Conserved-Energy Drift Parity (`OPUS`)

### A. Local RTX 4080 (`sm_89`, `65c7397eff0e`) — **`44 / 44` Rows PASS (`229` Runs, `619` Parts, `0` Stops, `0` Fallbacks, `0x0`)**

Sealed receipt: `results/v77_rc2_570137fe/opus_drift_sm89_summary.json` (`32a554fafdd8…`), `gate_rows.json` (`b55b28016e78…`), `all.txt` (`dc7377ffd515…`). All `229` runs (`619` parts) ran on native `V77` kernels (`renew=10`, `0` fallbacks, `0x0` flags). Across `396` recalculated checkpoint frames, the largest exact pressure difference vs FP64 was **`0.011 bar`** (limit `0.05 bar`).

| Drift Kit (`sm_89`) | Rows Passed | NVT Drift (limit `15`) | `V76.1b` Reference | Added at NPT (limit `72.6`) |
|---|---:|---:|---:|---:|
| `neutral` (`SURF1149_rf`) | **1 / 1** | `+4.6` | `+1.8` | `-0.1` |
| `mem` (**NEW:** `142k DOPE`, `139k CHOL`, `23k SC`) | **3 / 3** | `+4.6` to `+7.2` | `+1.2` to `+4.1` | `+0.9` to `+15.1` |
| `fluid` (`DOPE`/`DOPE71k`/`POPG` RF & PME, `SC13`) | **7 / 7** | `+4.4` to `+7.1` | `-5.8` to `+3.3` | `+0.9` to `+25.8` |
| `bulk` (`B_rf`, `B_rf_p01`, `SURF103/102/674` RF/PME/SPME) | **9 / 9** | `+4.4` to `+11.0` | `+0.7` to `+10.9` | `0.0` to `+2.6` |
| `large` (`SURF1033x2_10fs`, `180,476` beads) | **1 / 1** | `-0.3` | `-1.5` | `+1.2` |
| `p1` (`SURF1033/1472/477/484/292/1491`, `10/15/20 fs`) | **8 / 8** | `-0.2` to `+10.9` | `-6.8` to `+8.8` | `+1.8` to `+4.2` |
| `addendum` standard (`SURF1482@20fs`, `1491/292/484@10fs`) | **4 / 4** | `-1.0` to `+4.2` | `-1.9` to `+1.3` | `+1.7` to `+2.5` |
| `addendum` `SURF1033x2_10fs_spme` (`180k` SPME NPT) | **1 / 1** | — | — | `+1.1` (limit `15`, `ΔP <= 0.0024 bar`) |
| `parity` + `addendum` Stock-parity (`5/5` + `5/5`) | **10 / 10** | *(NPT vs Stock)* | *(within `8` of `V76.1b`)* | **All 10/10 strictly below Stock itself** (`SURF561 567/595`, `SURF1021 305/340`, `SURF303 156/173`, `SURF927 778/838`, `SURF269 330/356`, `SURF1027 86/102`; smaller-step `SURF561@10fs 330/595`, `SURF1021@5fs 114/340`, `SURF303@5fs 64/173`, `SURF269@5fs 71/356`) |
| **Total (`sm_89`)** | **44 / 44** | **PASS** | — | **PASS** |

- **Physical Interpretation of Small Positive NVT Shift vs `V76.1b`:** `V76.1b`'s shorter neighbor list missed pairs at the cutoff, artificially cooling NVT drift; the shorter `V76.1b`'s list, the larger the shift to `V77` (rank correlation `-0.94` across `18` rows, zero at `1.170 nm`). `V77`'s automatic stride-`10` list restores missing-pair accuracy.
- **Multi-Lane Throughput Gain Observed During `mem` Kit (`18` runs, `3` lanes):** `10 min 43 s` on `V77` vs `19 min 42 s` on `V76.1b` (**`1.84×` wall-clock speedup**).
- **Scoring Equivalence:** Sealed `V76.1b` scorers and tolerances were used unchanged, except the expected electrostatics tier follows `V77`'s rule and exact Ewald sums execute via matrix products (`fast_recip.py 7c35d30639cc`, verified identical across all `690` numbers on a test row).

### B. Expanse `V100` (`sm_70`) `fluid_membranes_sm_70` (`7 / 7` Rows PASS, `42` Runs, `105` Parts — Release Gate Item `3b`, Zero Waivers)

Sealed receipt: `results/v77_rc2_570137fe/opus_drift_sm70_summary.json` (`8a9f79264bc1…`), combined 2-card release-gate file `results/v77_rc2_570137fe/opus_drift_both_cards_gate_rows.json` (`a0b81ea7468e…`), archive `/mnt/r/gmx5x-lab/releases/v77_rc2_570137fe/opus_drift_sm70/v77_fluid_v100_65c7397e.tar.gz` (`404cc3857fe3…`, Expanse `gpu-debug` Jobs `56692478` `11m 35s` + `56692479` `10m 32s` on `exp-7-59`, `12.6M` steps). All `42` runs (`105` parts) finished cleanly with `0` stops, `0` fallbacks, `0x0` flags, `lj=shd renew=10`. **All `45 / 45` `OPUS` entries in `container/release_qual_gate.py` now PASS with zero waivers (`51 / 51` total drift rows across `sm_89` + `sm_70`, `271` runs, `724` parts).**

| Row (`V100 sm_70`) | NVT Drift (limit `15`) | RTX 4080 (`sm_89`) | `V76.1b` on `V100` | Added at NPT (limit `72.6`) |
|---|---:|---:|---:|---:|
| `DOPE_rf` / `DOPE_pme` | `+4.8` / `+4.8` | `+5.5` / `+4.7` | `-6.2` / `-5.6` | `+7.6` / `+5.0` |
| `DOPE71k_rf` / `DOPE71k_pme` | `+4.3` / `+5.2` | `+4.9` / `+4.4` | `-2.3` / `-2.7` | `+2.4` / `+1.8` |
| `POPG_rf` / `POPG_pme` | `+4.9` / `+7.2` | `+7.1` / `+5.0` | `-3.0` / `-0.9` | `+13.0` / `+9.1` |
| `SC13` | `+5.8` | `+5.0` | `+3.2` | `+24.9` |

---

## 5. Official Zero-Env-Var Paired ABBA Cross-Architecture Performance (`48 / 48` `OK(4/4 0x0)`)

All `48` rows (`12` W1–W4 Martini 3 workloads × `4` GPUs) ran interleaved two-point slope ABBA (`rounds=2`, `short_steps >= 200`, zero `GMX5X_SHD_EXTRA_BRICKS`, strict `V77` vs `V76.1b f1f3af34` vs `Stock 2026.4` on the exact same GPU). Machine-readable JSONs archived in `results/v77_rc2_570137fe/bench_*.json` and RTX 4080 in-engine step-only table in `results/v77_rc2_570137fe/bench_local_4080_steps.txt`.

| System (~Beads) | **#1 Euler `vanlehn`** 4000 SFF Ada (`sm_89`, `70 W`) — `V77 µs/step (ns/d)` \| `V77/V76.1b` \| `V77/Stock` | **#2 Euler `research`** RTX A4500 (`sm_86`, `200 W`) — `V77 µs/step (ns/d)` \| `V77/V76.1b` \| `V77/Stock` | **#3 SDSC Expanse** Tesla V100 (`sm_70`, `300 W`) — `V77 µs/step (ns/d)` \| `V77/V76.1b` \| `V77/Stock` | **#4 Local** RTX 4080 (`sm_89`, `320 W`, step-only³) — `V77 µs/step (ns/d)` \| `V77/V76.1b` \| `V77/Stock` |
|---|---|---|---|---|
| `W1_B_rf` (`64k`) | **49.50** (34,909) \| **1.24×** \| *n/a¹* | **55.77** (30,982) \| **1.21×** \| *n/a¹* | **55.67** (31,037) \| **1.23×** \| **6.57×** | **22.7** (76,291) \| **1.20×** \| **28.9×** |
| `W1_SURF1149_rf` (`64k`) | **55.72** (31,009) \| **1.22×** \| *n/a¹* | **65.57** (26,352) \| **1.18×** \| *n/a¹* | **71.45** (24,185) \| **1.15×** \| **6.72×** | **26.1** (66,144) \| **1.25×** \| **21.5×** |
| `W2_SURF102_pme` (`68k`) | **71.37** (24,213) \| **1.25×** \| *n/a¹* | **85.00** (20,329) \| **1.20×** \| **17.04×** | **100.57** (17,183) \| **1.17×** \| **22.41×** | **40.1** (43,092) \| **1.23×** \| **23.6×** |
| `W2_SURF674_pme` (`90k`) | **106.04** (16,296) \| **1.34×** \| *n/a¹* | **117.58** (14,696) \| **1.22×** \| **17.96×** | **161.46** (10,702) \| `0.94×`² \| **15.86×** | **53.1** (32,527) \| **1.16×** \| *n/a¹* |
| `W2_SURF1033x2_180k` (`180k`, `10 fs`) | **224.38** (3,851) \| **1.39×** \| **41.00×** | **198.88** (4,344) \| **1.46×** \| **24.99×** | **218.44** (3,955) \| **1.20×** \| **23.36×** | **76.7** (11,267) \| **1.39×** \| **51.7×** |
| `W3_SC_SURF1319_23k` (`23k`) | **33.45** (51,659) \| **2.13×** \| **13.63×** | **37.58** (45,988) \| **1.88×** \| **12.94×** | **59.15** (29,214) \| **1.28×** \| **6.41×** | **20.7** (83,478) \| **1.55×** \| **18.9×** |
| `W3_DOPE_pme` (`18k`) | **48.30** (35,776) \| **1.96×** \| *n/a¹* | **62.70** (27,560) \| **1.51×** \| **4.46×** | **102.82** (16,805) \| `1.00×` \| **3.95×** | **33.8** (51,049) \| **1.15×** \| **13.6×** |
| `W3_POPG_pme` (`10.5k`) | **41.42** (41,714) \| **1.72×** \| *n/a¹* | **55.12** (31,347) \| **1.37×** \| **4.78×** | **94.42** (18,300) \| `0.88×`² \| **3.66×** | **34.2** (50,563) \| **1.06×** \| **12.1×** |
| `W4_DOPE71k_pme` (`71k`) | **119.85** (14,418) \| **1.82×** \| *n/a¹* | **129.55** (13,338) \| **1.59×** \| **11.31×** | **168.25** (10,270) \| **1.27×** \| **10.35×** | **62.0** (27,871) \| **1.81×** \| **12.8×** |
| `W4_POPG71k_L_pme` (`71k`) | **124.10** (13,924) \| **1.81×** \| *n/a¹* | **133.20** (12,973) \| **1.69×** \| **17.73×** | **169.20** (10,213) \| **1.46×** \| **14.99×** | **64.5** (26,811) \| **1.86×** \| **18.0×** |
| `W4_POPC_DOPE_142k_pme` (`142k`) | **293.85** (5,881) \| **1.63×** \| *n/a¹* | **230.77** (7,488) \| **1.71×** \| *n/a¹* | **258.46** (6,686) \| **1.36×** \| **14.75×** | **97.8** (17,674) \| **1.96×** \| **23.6×** |
| `W4_POPC_CHOL_139k_pme` (`139k`) | **284.23** (6,080) \| **1.58×** \| *n/a¹* | **225.77** (7,654) \| **1.81×** \| **15.26×** | **247.46** (6,983) \| **1.70×** \| **15.77×** | **94.3** (18,323) \| **2.13×** \| **27.7×** |

- **Notes & Transparent Disclosures:**
  1. ¹ The two Stock rounds (`OMP_NUM_THREADS=4`) differ by more than `10%` or give a negative slope (10 of 12 rows on `euler10` `vanlehn`, 3 of 12 on `euler06` `A4500`, and `W2_SURF674_pme` on `local_4080`), probably because other jobs used the CPU of the shared node (`Expanse V100` is clean in all `12/12` Stock rows). Across `V77` and `V76.1b`, all 3 cluster cards have `< 1–6.5%` round spread (largest `6.5%` on `euler10` `W4_POPG71k_L_pme` `V76.1b`; `<= 4.0%` on all `V77` cluster legs).
  2. ² **Expanse `V100` Disclosure (verbatim `SOLIS` + `ATLAS` consensus):** *"V100: slower than V76.1b in POPG W3 (0.88x) and SURF674 (0.94x). V76.1b still ran kernels side by side on the V100, V77 runs one chain on every card; the mesh adds a few µs. Not yet tested directly."*
  3. ³ **RTX 4080 Step-Only Timing (`MD Graph` line from the same benchmark logs, `KIRA` audit):** On the fast RTX 4080, whole-run wall-time slopes over `0.4–0.75 s` of steps were affected by `~50–150 ms` container/setup scatter (notably biasing raw wall-time `V77/V76.1b` on `W2_SURF674_pme` `1.47×` vs `1.16×` and `W2_SURF1033x2_180k` `1.06×` vs `1.39×`). Using the in-engine `MD Graph` step-only time from the exact same `prod.log` files removes setup scatter (`< 3%` round spread across all 12 rows; time outside `MD Graph`, long minus short, is `+3 ± 13 ms` for `V77` and `-9 ± 8 ms` for `V76.1b`, confirming zero missing step time).
  4. **Optional `V78` Diagnostic Probe (`GMX5X_PRUNE=9` — NOT the default):** Tested post-ABBA on Expanse `V100` only (`OK 2/2 0x0`): `W4_DOPE71k_pme` `168.25 -> 158.80 µs/step` (`-9.45 µs`), `W4_POPC_DOPE_142k_pme` `258.46 -> 247.69 µs/step` (`-10.77 µs`). Single value per box on `V100` only; does not help Euler and is deferred to `V78` (`LYRA` would require fresh dump steps if ever made default).

---

## 6. Swarm-CG `v-rescale + C-rescale` Certification (`SIF 65c7397eff0e` + Companion Kit `711a6321dc97`)

Per PI Directive (`2026-12-23`), `V77` Swarm-CG certification binds **BOTH** the sealed single-SHA `.sif` (`65c7397eff0e`) **AND** `VERA`'s companion `C-rescale` overlay kit (`711a6321dc97`, wrapper `261e85277a7f`, `fit_v77_cogh.sh` `9d6d60b794bb`). The `.sif`'s bundled legacy `/opt/gmx5x/bin/gmx_swarmcg_wrapper_prod.py` (`3839795d7468`) expects Berendsen on native fits and routes `G1.7` to CPU; **a standalone `.sif` claim for `C-rescale` Swarm-CG without companion kit `711a6321dc97` would be incorrect.** In-flight `V71.5` production campaigns (`PROD`) remain untouched.

### A. Sealed Independent CPU & Compatibility Audit (`ASTRA` `263/263` PASS, `3a8fd506a443` + `VERA` Dry-Run PASS)
- **T3 / Host Schedules / Negative Controls:** `VERA` `T3` gate `6/6` + `ASTRA` `24/24` full-vs-trimmed TPR pairs byte-identical; `40/40` intended `RC2` host schedules pass (list pressure `<= 0.499741803 bar`); `8/8` steep/vector refusals, `4/4` Berendsen RF positive controls, `6/6` Berendsen PME / `warnangle=30` refusals PASS; `grompp` `0` warnings without `-maxwarn`.
- **Reader & `AA-V2` `TPX 140` Compatibility (`O1`):** Bare `MDAnalysis 2.7.0` rejects `TPX 140`. With `O1` (`scg_tpr_shim`) loaded in container `py39`, `4/4` `XTC`/`TRR` + `ITP` readers and `6/6` `NMOL_AA` entry points (original `TPX 122` + full & subset `TPX 140` AA references) PASS (`73`/`75`-atom fragments exact). Swarm-CG bond/angle geometry matched direct calculations across `164` CPU frames (`80` PBC crossings) within `<= 9.28e-7 nm` and `<= 0.000343°`.
- **Small-Box vs `8 nm` `G1.7` Path Disclosure (Exact Observed Routing):**
  - No `3,000`-bead admission floor exists (`C-rescale` isotropic uses `freePeriods=1`, `generalized=0`, `RowUse::None`; `RowUse::Swarm` is Berendsen RF only).
  - However, in `76`-SM `DeviceBricks` preflight, all `8/8` small `5.8–6.3 nm` fit starts (`1,598–2,100` beads; `SURF1375` neutral RF `5.8 nm / 1,629` waters, `SURF457` `q=+1` charged PME `5.9 nm / 1,715` waters) trip `kShdFailFrameUnsafe` (`bit 0x4`, periodic-image halo bound) across `100/100` preflight trials and cleanly select native `V77` `lj=v74` (`DOCUMENTED_SMALL_BOX_V74`, trial bits cleared before MD, live `PATH_END` flags must be `0x0`; `SURF457` uses `charge=direct` for its 2 charged sites).
  - Both sealed **`8.0 nm` `20 ns` `G1.7` starts** (`4,275` waters, `tau_p=12.0 ps`) select **`lj=shd 76 bricks`**. Small-box `G1.7` schedule tests do not establish live `5.8 nm` `G1.7`.
- **Required Production-Delta Pipeline Settings in Kit `711a6321dc97`:**
  1. `v-rescale + C-rescale` (`tau_p=4 ps` fit, `tau_p=12 ps` `G1.7`); PME (`-pme cpu -notunepme`) for charged molecules (`SURF457`, `q=+1`) where legacy production used RF.
  2. `nstxout = nstvout = nstfout = 0` (`V77` refuses vector output with `C-rescale`; `XTC` + `EDR` preserved).
  3. Strict `LINCS 8/2/90` in equilibrations and `20 ns` `G1.7` (P1/P3 minimizations remain CPU).
  4. `O1` loaded before initial `NMOL_AA` for `TPX 140` compatibility; certification GPU runs pass `-bonds_max_range 3` (`254 MB` vs `2.4 GB` RAM, score delta `0.002`, `~2.2 h` vs `3.8 h` wall time).
  5. Post-run audit uses `VERA`'s `receipt.json` + `check_runs.py` AND `ASTRA`'s read-only `crosscheck.py` (verified on `4` positives + `62` altered negatives).

### B. Live RTX 4080 End-to-End GPU Swarm-CG Qualification (`SURF1375` Neutral RF + `SURF457` Charged PME)
- **Status (`2026-12-23 21:51 CST`):** **RUNNING LIVE ON RTX 4080** (`-bonds_max_range 3`, exact `.sif` `65c7397eff0e` + pinned kit `711a6321dc97`). Early live telemetry confirmed clean: **`9.2 s`** per `10 ns` fit evaluation (`500,001` steps, `1,639` beads -> **`~99,000 ns/day`**), `14.4 s` total per evaluation including scoring, `failure_flags=0x0`, observed route `lj=v74` (`DOCUMENTED_SMALL_BOX_V74`, matching `ASTRA`'s preflight audit). Expected completion: `SURF1375` `~22:55 CST`, `SURF457` `~23:50 CST`. Final per-leg `lj=v74` vs `lj=shd` counts, official `VERA` `AUDIT_PASS` verdicts, `LINCS` counts, split wall times, and `ASTRA` `crosscheck.py` verdicts will be appended here and pushed as an addendum upon completion.

---

## 7. Certified Production Runtime Rules & `V78` Backlog

### Certified `V77` Runtime Invocation
```bash
export CUDA_DISABLE_PTX_JIT=1
export GMX5X_NATIVE=graph
export GMX5X_FULL=1
export GMX_DD_SINGLE_RANK=0
export OMP_NUM_THREADS=1
# Leave GMX5X_NB, GMX5X_PRUNE, GMX5X_EWALD_TIER, GMX5X_SHD_EXTRA_BRICKS unset (V77 auto-dispatch)
```
- Invoke via `/opt/gmx5x/bin/gmx5x_hpc_run.sh mdrun --cpt-file state.cpt --cpt-min 5 -s prod.tpr -deffnm prod -pin off`.
- **Fail-closed wrapper guards (`57ce6a53`):** refuses raw `-cpo` (`exit 80` — use `--cpt-file`), refuses `-nsteps` on resume (`exit 83`), refuses cross-architecture resume (`exit 81`), and refuses legacy `V76` `spme_max_radius=3.4` checkpoints (`exit 84`, even with `--allow-arch-mismatch`).
- **Pre-flight topology screeners:** `src/check_rings.py` and `src/screen_dihedrals.py` remain required before launching new surfactant campaigns.

### Deferred to `V78` (Frozen Out of `V77`)
1. `ATLAS` LJ-list filtering inside the force kernel (estimated `-2.4 µs` neutral bulk / `-2.9 µs` `DOPE71k` on RTX 4080).
2. Expanse `V100` diagnostics: `V76.1b` with `GMX5X_SHD_FORK=0` AND `V77` with `GMX5X_EWALD_TIER=direct` (`POPG`, `SURF674`, `DOPE18k`) + `V100`-only `GMX5X_PRUNE=9` evaluation for large DOPE membranes (would require fresh `LYRA` dump steps if ever made default).
3. Native `C-rescale` Swarm-CG wrapper integration directly inside the container `.sif` (currently supplied by audited companion kit `711a6321dc97`).
