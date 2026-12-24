# Faster Dynamics `V77` (`v77_rc2_570137fe`) — Unified Single-SHA 4-Card Production Qualification Certificate

- **Release Tag:** `v77_rc2_570137fe` (Frozen **Stack 16**, `KIRA P11` excluded)
- **Qualification Date:** `2026-12-23`
- **Qualification Scope:** Pure Single-SHA Zero-Waiver 4-Card Production Certification (`sm_70..sm_90 + compute_90` PTX, `FAST_MATH=OFF`), cryptographically verified (`sha256sum -c OK`) across all 4 storage sites (`Local`, `R:`, `UW Euler`, `SDSC Expanse`) and independently qualified across **4 physical GPU architectures/cards** (`RTX 4080 sm_89 76 SM`, `Euler vanlehn 70W RTX 4000 SFF Ada sm_89 48 SM`, `Euler research RTX A4500 sm_86 56 SM`, `SDSC Expanse Tesla V100 sm_70 80 SM`).
- **Zero-Env-Var Qualification Scope & Operational Exceptions:** All `48` paired ABBA benchmark rows and all `51` `OPUS` drift parity rows (`44 sm_89 + 7 sm_70`) ran with `GMX5X_SHD_EXTRA_BRICKS` unset and default `V77` auto-dispatch. For production campaigns, two operational env switches apply: dense pure-surfactant boxes in `auto-pure` still require `GMX5X_SHD_EXTRA_BRICKS=0..3` from `AUDITOR`'s `V77` table (Section 4C / Section 7), and cubic boxes below `9.5 nm` (`7.5–8.0 nm` tested on `76`-SM RTX 4080) require `GMX5X_NB=i16` (Section 6B / Section 7).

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
| **`OPUS` Machine-Readable Feature × `dt` Coverage Table** | `results/v77_rc2_570137fe/coverage_65c7397e.json` | `f05b08c0a153c804e3a9fabfdc8e2d19e2b9f4859d4d1cdb2aecc1c19d192100` |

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
  7. **Steps Without a Dump (`2026-12-24`, `RECEIPTS_V77_UNDUMPED_CLUSTER.sha256`):** `LYRA`'s checks B to D originally judged only steps with a dump. On other steps `V77`'s update kernel also computes forces in `7` of the `22` boxes: the bonded forces in `neutral_B`, the last part of the mesh forces in six boxes with a mesh. On `2026-12-24` such steps were checked against FP64 on all four cards. RTX 4080: `64` steps of every kind in all seven boxes (`3,759 / 3,759` checks, `<= 73%` limit), PASS. RTX 4000 SFF Ada, V100 and A4500: six steps per card in three mesh boxes (`<= 40–41%` limit), PASS. Not checked on these three cards: steps with thermostat or pressure, and the bonded forces in `neutral_B`.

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

### C. Coverage by Feature and Time Step (`V77`, `.sif` `65c7397eff0e…`, Confirmed by `OPUS`)

**V77 covers the same features at the same time steps as V76.1b's certificate and its addendum. All 40 test rows were repeated on V77 and passed.**

RTX 4080, the same run inputs as for `V76.1b`, all flags `0x0`, no fallback. The sentence covers this table, the coupling intervals, and the membranes. Items carried from `V76.1b` tests not repeated on `V77` are listed explicitly below.

Isotropic bulk. A number is the SURF molecule of the test row: `1033` under "PME 10 fs" is row `SURF1033_10fs`. `d` = direct Ewald sum; all other PME rows ran with SPME. Machine-readable JSON: `results/v77_rc2_570137fe/coverage_65c7397e.json`.

| Feature | PME 5 fs | PME 10 fs | PME 15 fs | PME 20 fs | neutral 10 fs | neutral 15 fs | neutral 20 fs |
|---|---|---|---|---|---|---|---|
| Bonds, angles, Lennard-Jones | 1021, 303 d, 269 | 1033, 1021, 303 d, 927, 1033x2, 561, 292 d, 484 d | 1033, 561, 269, 1027 | 477 d, 484 d, 292 d, 674, 103 d, 102 d, 102 | 1472, 1491 | 1472 | 1491, B, 1149, 1482 |
| Proper dihedrals (function 1) | 1021, 303 d, 269 | 1033, 1021, 303 d, 927, 1033x2, 561 | 1033, 561, 269, 1027 | 674 | 1472 | 1472 | - |
| Impropers (function 2) | 269 | 292 d, 484 d | 269 | 477 d, 484 d, 292 d | 1472 | 1472 | 1482 |
| Dihedrals of function 11 | - | - | - | 477 d | - | - | - |
| Closed 3-bead constraint rings | 269 | 1033, 927, 1033x2, 292 d | 1033, 269, 1027 | 477 d, 292 d, 674, 102 d, 102 | 1472 | 1472 | 1149, 1482 |
| Any other constraint group | 303 d | 303 d, 484 d | 1027 | 477 d, 484 d | 1491 | - | 1491 |
| `virtual_sitesn` | 269 | 292 d | 269 | 292 d | 1472 | 1472 | 1482 |
| `virtual_sites2` | - | 484 d | - | 484 d | - | - | - |
| Extra exclusions | 269 | 292 d, 484 d | 269 | 477 d, 484 d, 292 d | 1472 | 1472 | 1482 |

- `-` = not certified. Neutral molecules with proper dihedrals must not run at `20 fs`.
- **PME:** `V77` chooses the direct sum or SPME automatically (`tier=` in log). `14` of the `26` PME rows ran with the direct sum on `V76.1b` and with SPME on `V77`. No `V77` row at `15 fs` used the direct sum; direct was tested at `5`, `10`, and `20 fs`.
- Passed by the Stock rule (at most `15` above the last value in the Stock log): `SURF561_15fs`, `SURF1021_10fs`, `SURF303_10fs`, `SURF927_10fs`, `SURF269_15fs`, `SURF1027_15fs`, `SURF1021_5fs`, `SURF303_5fs`, `SURF269_5fs`, `SURF561_10fs`. All other rows passed the standard `15` and `72.6 kJ/mol/ns` per `1,000` beads limits.
- Constraint groups in passed rows (`beads/constraints`): `2b/1e`, `3b/3e`, `4b/4e`, `4b/5e`, `5b/5e`.
- Settings of all rows: `-nstlist 50`, LINCS `8/2/90` where constraints exist, pressure tolerance `0.5 bar`, `GMX5X_SHD_EXTRA_BRICKS` unset.
- Membranes (`20 fs`, semi-isotropic pressure, adding `virtual_sites3`): `DOPE_rf`, `DOPE_pme`, `DOPE71k_rf`, `DOPE71k_pme`, `POPG_rf`, `POPG_pme`, `SC13` passed on BOTH `RTX 4080` and `Expanse V100` (plus `DOPE142k_pme`, `CHOL139k_pme`, `SC23k` on `RTX 4080`).
- Energy drift was tested on the `RTX 4080` (all rows) and `Expanse V100` (membranes only), not on the Euler cards (covered by `LYRA` Checks `A–D`).

**Coupling intervals** (at `5 fs`, temperature and pressure couple every `40` steps = `0.2 ps`):

| Time step | Temperature/pressure every | Tested with |
|---|---|---|
| `5 fs` | `40/40` steps (`0.2/0.2 ps`) | PME, `tau_p=12` |
| `10 fs` | `10/10` steps (`0.1/0.1 ps`) | PME, `tau_p=4` and `12`; neutral, `tau_p=4` |
| `10 fs` | `20/25` steps (`0.2/0.25 ps`) | PME, `tau_p=12` |
| `15 fs` | `10/10` steps (`0.15/0.15 ps`) | PME, `tau_p=4`; neutral, `tau_p=4` |
| `20 fs` | `10/5` steps (`0.2/0.1 ps`) | PME, `tau_p=4` and `12`; charged RF, `tau_p=4` and `12`; neutral, `tau_p=4` and `12` |

**Scope & Operational Sentences (`V77`):**
1. *"Charged bulk without constraints and without proper dihedrals, 20 fs, PME, coupled every 10/5 steps"* (row `SURF103_pme`).
2. *"With proper dihedrals, the energy drift is no higher than in stock GROMACS at the same settings (tested at 10 and 15 fs on SURF561, SURF1021, SURF303, SURF927 and SURF269; applies only where the last stock value is positive)."* On `V77` these five rows lie `1–6%` below stock (`V76.1b`: `3–6%`).
3. **`SURF269` (`5 fs`):** `5 fs`, `tau_p=12 ps`, `40/40` coupling; in mixed boxes at most `3.5` `SURF269` per `1,000` beads; pure boxes covered by `SURF269_5fs`.
4. **Library rows `172`, `340`, `743`, `755`, `1053` (`10 fs`):** Covered by feature combinations in `SURF1491_10fs`, `SURF292_10fs`, `SURF484_10fs`.
5. **Untested neutral PDIHS + non-ring constraint group (`9` molecules):** `SURF1505`, `2176`, `2182`, `2184`, `2185`, `2191`, `2205`, `2209`, `2212` have no test row.
6. **`GMX5X_SHD_EXTRA_BRICKS` (Updated for `V77`):** Dense pure-surfactant boxes STILL require `GMX5X_SHD_EXTRA_BRICKS=0..3` from `AUDITOR`'s `V77` table (confirmed by `ATLAS` on released `V77`: `SURF422` row `863` on `48` SMs with `96` bricks and `V77` weight `37/16` has fullest brick `3,121 ± 71` of `3,728` effective slots accounting for the `3,072`-entry halo-list limit at `atlas_rows.cuh:557`, `~7.1` expected full lists in `500 ns` vs `0.01` limit under `AUDITOR`'s rule; `GMX5X_SHD_EXTRA_BRICKS=1` passes at `2e-04`). If a brick list overflows, `V77` stops cleanly with a flag and does not add bricks mid-run. Launchers must pass an integer `0..3` (never empty string `""`). Note: none of the `51` drift rows or `LYRA`'s `22` runs per card set `extra > 0` (`1..9` bricks/SM passed `LYRA` on `4` cards; `20/20` list parity and `14/14` dense stress runs with `extra > 0` ran on `V76.1b`; FP64 check with `GMX5X_SHD_EXTRA_BRICKS=1` and `=2` on the RTX 4080 [direct mode, `60` steps]: **`5` of `5` runs, `1,161` of `1,161` checks, `relF` at most `2.4e-6` (`LYRA`, `RECEIPTS_EXTRA.sha256` `afe71d36eb1a`)**).
7. **Boxes above `131,072` beads:** *"PME with SPME, tested up to 180,476 beads at 10 fs, coupled every 10/10 steps: energy drift on the RTX 4080, forces and 60 steps against a double-precision reference on four cards (LYRA)."* Two membranes (`139k` and `142k` beads) passed at `20 fs` with SPME. Direct Ewald has `LYRA`'s `60` steps at `180k`, but no drift row.
8. **Small cubic boxes (`< 9.5 nm`):** `V77` failed closed (`SHD brick list flags 4`) in cubic boxes of `7.5` and `8.0 nm` and ran clean for `20 ns` at `9.5 nm` (`VERA`, `RTX 4080`). Cubic boxes below `9.5 nm` require `GMX5X_NB=i16`. Non-cubic membranes such as `POPG` (`12.5 × 8.3 × 10.4 nm`) ran clean on `SHD` on both `RTX 4080` and `V100`.
9. **Tested on `V76.1b`, not repeated on `V77`:** `KIRA`'s mixed binary boxes (`SURF269 + SURF2023 @ 5 fs`, `+5.0 ± 0.6`; siloxane pair `SURF1319 + SURF2116 @ 20 fs`, `+1.6 ± 0.2`; no `V77` test box contains siloxane `DMS` beads) and `ATLAS`'s 1-step constraint comparison for `3b/2e` (`SURF1189`, row `172`). The two mixed boxes matter before binary pairs start on `V77`. The other two points also concern pure boxes: the `3b/2e` chain is in row `172` (`SURF1189`, `10 fs`), and there are pure siloxane molecules such as `SURF2115`. No problem is expected: the constraint kernel passed with five other group shapes, and `DMS` beads differ only in Lennard-Jones values from the run input.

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
  2. ² **Expanse `V100` Disclosure (`SOLIS` + `ATLAS` joint update, `2026-12-24`):** *"V100: slower than V76.1b in POPG W3 (0.88x) and SURF674 (0.94x), mainly because V77 uses the mesh there. On the V100 the mesh costs 10 to 18 µs per step more than the direct sum (measured 2026-12-24, job 56697452). V78 uses the direct sum in these boxes."*
  3. ³ **RTX 4080 Step-Only Timing (`MD Graph` line from the same benchmark logs, `KIRA` audit) & WSL2 Stock Disclosure:** On the fast RTX 4080, whole-run wall-time slopes over `0.4–0.75 s` of steps were affected by `~50–150 ms` container/setup scatter (notably biasing raw wall-time `V77/V76.1b` on `W2_SURF674_pme` `1.47×` vs `1.16×` and `W2_SURF1033x2_180k` `1.06×` vs `1.39×`). Using the in-engine `MD Graph` step-only time from the exact same `prod.log` files removes setup scatter (`< 3%` round spread across all 12 rows; time outside `MD Graph`, long minus short, is `+3 ± 13 ms` for `V77` and `-9 ± 8 ms` for `V76.1b`, confirming zero missing step time). **WSL2 `Stock` reference disclosure:** Local RTX 4080 runs execute under Windows/WSL2 (`OMP_NUM_THREADS=4`), where Stock GROMACS spends `24–70%` of wall time waiting on host–GPU transfers (e.g., `W1_B_rf` Stock achieves `2,635 ns/d` under WSL2 vs `11,240 ns/d` on native Linux RTX 4080 SUPER). Consequently, all `local_4080` `V77/Stock` ratios reflect WSL2 Stock and overstate native-Linux speedup over Stock (up to `~4×` on `W1_B_rf`), while `V77/V76.1b` and absolute `V77` `ns/day` are unaffected.
  4. **Optional `V78` Diagnostic Probe (`GMX5X_PRUNE=9` — NOT the default):** Tested post-ABBA on Expanse `V100` only (`OK 2/2 0x0`): `W4_DOPE71k_pme` `168.25 -> 158.80 µs/step` (`-9.45 µs`), `W4_POPC_DOPE_142k_pme` `258.46 -> 247.69 µs/step` (`-10.77 µs`). Single value per box on `V100` only; does not help Euler and is deferred to `V78` (`LYRA` would require fresh dump steps if ever made default).

---

## 6. Swarm-CG `v-rescale + C-rescale` Certification (`SIF 65c7397eff0e` + Companion `kit_v2` `5637d63d1be6`)

Per PI Directive (`2026-12-23`), `V77` Swarm-CG certification binds **BOTH** the sealed single-SHA `.sif` (`65c7397eff0e`) **AND** `VERA`'s companion `C-rescale` overlay **`kit_v2`** (`SHA256SUMS 5637d63d1be6`, `check_runs_v2.py 0cbe7650`; initial `kit_v1` `711a6321dc97` stopped in the `8 nm` `20 ns` stage due to `SHD` `flag 4`). The `.sif`'s bundled legacy `/opt/gmx5x/bin/gmx_swarmcg_wrapper_prod.py` (`3839795d7468`) expects Berendsen on native fits and routes `G1.7` to CPU; **a standalone `.sif` claim for `C-rescale` Swarm-CG without companion `kit_v2` (`5637d63d1be6`) would be incorrect.** In-flight `V71.5` production campaigns (`PROD`) remain untouched.

### A. Sealed Independent CPU & Compatibility Audit (`ASTRA` `263/263` PASS `3a8fd506a443` + `kit_v2` `573/573` Fault Refusals `6231befc`)
- **T3 / Host Schedules / Negative Controls:** `VERA` `T3` gate `6/6` + `ASTRA` `24/24` full-vs-trimmed TPR pairs byte-identical (trimmed force field genuinely active, unlike legacy production receipts where `t3_active=False`); `40/40` intended `RC2` host schedules pass (list pressure `<= 0.499741803 bar`); `8/8` steep/vector refusals, `4/4` Berendsen RF positive controls, `6/6` Berendsen PME / `warnangle=30` refusals PASS; `grompp` `0` warnings without `-maxwarn`.
- **Reader & `AA-V2` `TPX 140` Compatibility (`O1`):** Bare `MDAnalysis 2.7.0` rejects `TPX 140`. With `O1` (`scg_tpr_shim`) loaded in container `py39`, `4/4` `XTC`/`TRR` + `ITP` readers and `6/6` `NMOL_AA` entry points (original `TPX 122` + full & subset `TPX 140` AA references) PASS (`73`/`75`-atom fragments exact). Swarm-CG bond/angle geometry matched direct calculations across `164` CPU frames (`80` PBC crossings) within `<= 9.28e-7 nm` and `<= 0.000343°`.
- **Small-Box vs `8 nm` `G1.7` Path Disclosure (Exact Observed Routing):**
  - No `3,000`-bead admission floor exists (`C-rescale` isotropic uses `freePeriods=1`, `generalized=0`, `RowUse::None`; `RowUse::Swarm` is Berendsen RF only).
  - In `76`-SM `DeviceBricks` preflight, all `8/8` small `5.8–6.3 nm` fit starts (`1,598–2,100` beads; `SURF1375` neutral RF `5.8 nm / 1,629` waters, `SURF457` `q=+1` charged PME `5.9 nm / 1,715` waters) trip `kShdFailFrameUnsafe` (`bit 0x4`, periodic-image halo bound) across `100/100` preflight trials and cleanly select native `V77` `lj=v74` (`DOCUMENTED_SMALL_BOX_V74`, trial bits cleared before MD, live `PATH_END` flags `0x0`; `SURF457` uses `charge=direct` for its 2 charged sites).
  - **All `988` certified `V77` Swarm-CG GPU runs used `lj=v74` (`charge=none` / `direct`); `SHD` bricks are NOT certified for Swarm-CG boxes in `V77`.**
- **Required Production-Delta Pipeline Settings in Companion `kit_v2` (`5637d63d1be6`):**
  1. `v-rescale + C-rescale` (`tau_p=4 ps` fit, `tau_p=12 ps` `G1.7`); PME (`-pme cpu -notunepme`) for charged molecules (`SURF457`, `q=+1`) where legacy production used RF.
  2. Equilibrations and the `20 ns` `G1.7` stage execute on `V77` GPU (instead of stock CPU), with `T3` trimmed force field genuinely active.
  3. `nstxout = nstvout = nstfout = 0` (`V77` refuses vector output with `C-rescale`; `XTC` + `EDR` preserved); strict `LINCS 8/2/90` in equilibrations and `20 ns` `G1.7` (`P1`/`P3` minimizations remain stock CPU).
  4. `O1` loaded before initial `NMOL_AA` for `TPX 140` compatibility; certification GPU runs passed `-bonds_max_range 3` (`254 MB` vs `2.4 GB` RAM, score delta `0.002`, `3.0 h` total measured across both molecules).
  5. `GMX5X_NB=i16` set in the `8 nm` `20 ns` `G1.7` stage in `kit_v2`; for full `126`-molecule migration (`59` molecules have fit boxes `6.5–8.1 nm`), a 1-line migration overlay must also pass `GMX5X_NB=i16` for cubic fit boxes `< 9.5 nm`.
  6. Post-run audit binds `VERA`'s `receipt.json` + `check_runs_v2.py` (`0cbe7650`) AND `ASTRA`'s read-only `crosscheck.py` (`6231befc`, `573/573` altered negatives refused).

### B. Live RTX 4080 End-to-End GPU Swarm-CG Qualification — **BOTH `SURF1375` & `SURF457` `AUDIT_PASS`**

- **Critical Real-Hardware Catch & Cubic Box-Size Rule (`VERA` + `ORION` + `ASTRA`):**
  - Under initial `kit_v1` (`711a6321dc97`), `SURF1375`'s `264`-eval fit passed cleanly (`0` fail, `0` LINCS), then `V77`'s automatic `76`-brick `SHD` layout failed closed loudly (`flags=0x400000`, `SHD brick list flags 4` = `kShdFailFrameUnsafe`) at step `1,599` of `8.0 nm` `G1.7` `eq` and step `3,049` of `20 ns` from equilibrated `8.03 nm` (`SURF457` `eq` step `49`).
  - **Root cause (`ORION` + `ASTRA` CPU proof):** On a `76`-SM card in an `8.0 nm` cubic box, cutting columns every `16` beads yields bricks up to `4.7 nm` long vs the `4.16 nm` (`L/2`) frame-safety limit (`14/1,001` `G1.7` frames in `ASTRA`'s control, `~9%` in `ORION`'s random frames, so `13` step-0 trials can miss it). Zero bad forces were produced (`V77` failed closed cleanly).
  - **`VERA` Cubic Box-Size Sweep (`RTX 4080`, `65c7397eff0e`):** `6.5 nm` auto-selects `lj=v74` (clean `eq + 10 ns`); `7.5 nm` & `8.0 nm` fail closed (`7/7` automatic `SHD` runs stop with `flag 4`); **`9.5 nm` runs clean `eq + 20 ns` on `SHD` for both molecules**. With `GMX5X_NB=i16`, all `7.5` and `8.0 nm` runs pass cleanly (`0x0`, `86,767 ns/d` on `SURF1375` `8.0 nm` `20 ns`). **Rule for `V77`:** set `GMX5X_NB=i16` for cubic boxes below `9.5 nm` (exact limit between `8.0` and `9.5 nm` on `76`-SM RTX 4080; other cards untested).

| Metric (`RTX 4080`, `.sif 65c7397eff0e` + `kit_v2 5637d63d1be6`) | **`SURF1375` (Neutral, RF)** | **`SURF457` (`q=+1`, PME)** |
|---|---|---|
| **Official Verdict & `ASTRA` Independent Crosscheck** | **`AUDIT_PASS`** (`0` failed gates; `ASTRA` `097b26b5` PASS) | **`AUDIT_PASS`** (`0` failed gates; `ASTRA` `91d92edd` / `a16c0cdf` PASS) |
| **Fit Quality (`score` / `Rg` vs mapped COG+H / `SASA` vs AA)** | `29.455` / `1.037` (`1.0366`) / `-1.29%` | `15.801` / `0.952` (`0.9518`) / `-4.28%` |
| **Native `V77` MD Runs (`rc=0`, LINCS in `.log` + `.out`)** | **`530 / 530`**, **`0` LINCS** (`528` auto `lj=v74` + `2` `i16`) | **`458 / 458`**, **`0` LINCS** (`456` auto `lj=v74 direct` + `2` `i16`) |
| **Stock-CPU Steepest-Descent EM (`P1`+`P3`, diagnostic `.out`)** | `265 / 265` converged (`Fmax < 100`), `1,225` rotation warnings | `229 / 229` converged (`Fmax < 100`), `2` rotation warnings |
| **Fit Stage (`5.8` / `5.9 nm`, split wall time)** | `264` evals, **`4,271 s`** (`EM 80 + eq 272 + MD 2,604 + score/oh 1,314`; true med `95,942 ns/d`) | `228` evals, **`6,454 s`** (`EM 204 + eq 348 + MD 4,603 + score/oh 1,193 + 107 s` card wait; true med `45,299 ns/d`) |
| **`20 ns` `G1.7` + Scoring (`8.0 nm`, `GMX5X_NB=i16`)** | **`38 s`** (`MD 20.8 s`, **`86,767 ns/d`**) | **`52 s`** (`MD 32.2 s`, **`55,928 ns/d`**) |

- **Mandatory Swarm-CG Disclosures (`VERA` + `ASTRA`):**
  1. **Run Continuity:** `SURF1375`'s `20 ns` `G1.7` stage was repeated under `kit_v2` from its finished `264`-eval fit (model byte-identical; original `kit_v1` `SHD` failure retained `aa76352dd1e3`). `SURF457`'s aborted `4-min` `kit_v1` start was halted and replaced by the complete unbroken end-to-end `kit_v2` run reported above.
  2. **No Cross-Series Engine Speedup Claim vs `V73`:** Historical `V73` Swarm-CG timings are not directly comparable (`SURF1375`'s `V73` fit shared a smaller `RTX 4070 Ti` with `>= 2` other fits, `SURF457`'s `V73` fit shared its card with `1` other fit (`SURF1116`), `V73` ran `20 ns` `G1.7` on stock CPU, and used RF instead of PME for `SURF457`). On `SURF457`, `V77` PME takes `27.8 s/eval` (excluding card wait) vs `23.8 s/eval` on shared-card `V73` RF (directly motivating `CG-V78` `CG-P4` `5 -> 1` Direct Ewald launch fusion). Multi-fit GPU packing on `V77` has not been measured, so no campaign throughput projection follows from single-molecule timings.
  3. **Limits & Migration Overlay:** One run per molecule on one card (`RTX 4080`), `-bonds_max_range 3`, `lj=v74` throughout (`SHD` bricks not certified for Swarm-CG boxes in `V77`). For migrating the `126`-molecule ring campaign (`59` molecules with `6.5–8.1 nm` fit boxes), `VERA` pinned CPU-verified migration overlay **`kit_v3`** (`e7a0ad8a6e76`, `GMX5X_NB=i16` in fit + `20 ns`, production failed-trial reporting with `10`-consecutive/`30`-total cap, archived at `R:/gmx5x-lab/releases/v77_rc2_570137fe/vera_swarmcg/kit_v3/`; untested on GPU, validate one `+2` molecule alone before opening queue).

---

## 7. Certified Production Runtime Rules & `V78` Backlog

### Certified `V77` Runtime Invocation
```bash
export CUDA_DISABLE_PTX_JIT=1
export GMX5X_NATIVE=graph
export GMX5X_FULL=1
export GMX_DD_SINGLE_RANK=0
export OMP_NUM_THREADS=1
# Leave GMX5X_EWALD_TIER unset.
# Leave GMX5X_PRUNE unset for all normal runs; GMX5X_PRUNE=8 is certified ONLY for (a) the 13 main-campaign molecules on AUDITOR's locked 8-step list (rows 148, 150, 154, 159, 160, 359, 590, 601, 728, 787, 830, 863, 939, Addendum 7A) and (b) the 142 Ring126 molecules on AUDITOR's locked unified ring table (d17e4b71a3c1c84482fa02160102e63b782fd79fa57997a5d97a1f192fb68ce9, Addendum 7C), via dedicated audited launchers.
# GMX5X_SHD_EXTRA_BRICKS: integer 0..3 from card-specific table — 48-SM Ada Brick Table 2 (v77_extra_bricks_locked_v2.tsv, SHA-256 cf94737820a7b1c23284af7aed2082faa582a2c0c155a4cfe68fdfdf3f15a522, Addendum 7B), locked 142-model ring table (d17e4b71..., Addendum 7C), AUDITOR's 56-SM A4500 table, or ORION+ATLAS 108-SM A100 / 132-SM H100 Launch Table v4 (29977acd7ba4..., Addendum 7E; NEVER reuse 48-SM Table 2 on A100/H100); never empty string "".
# GMX5X_NB=i16: required only for cubic boxes below 9.5 nm (e.g., Swarm-CG fit/G1.7 boxes; non-cubic membranes like POPG run SHD cleanly).
```
- Invoke via `/opt/gmx5x/bin/gmx5x_hpc_run.sh mdrun --cpt-file state.cpt --cpt-min 5 -s prod.tpr -deffnm prod -pin off`.
- **Fail-closed wrapper guards (`57ce6a53`):** refuses raw `-cpo` (`exit 80` — use `--cpt-file`), refuses `-nsteps` on resume (`exit 83`), refuses cross-architecture resume (`exit 81`), and refuses legacy `V76` `spme_max_radius=3.4` checkpoints (`exit 84`, even with `--allow-arch-mismatch`).
- **Pre-flight topology screeners:** `src/check_rings.py` and `src/screen_dihedrals.py` remain required before launching new surfactant campaigns.

### 7A. Addendum (`rev4`, `2026-12-24 06:53 CST`, supersedes `rev3`): Final `13`-Molecule `GMX5X_PRUNE=8` List (`4080` + `48`-SM Ada, Charged + Neutral)

- **Cause (`ORION` + `ATLAS` `25`-Box `seen77` RTX 4080 Counts + `AUDITOR` `768`-Box Scan):** Released `V77` enforces a hard `24`-row cap per `16`-bead group (`atlas_rows.cuh:409`, loud fail-closed stop `flag 0x2 / 0x200000`, never wrong forces; unaffected by `GMX5X_SHD_EXTRA_BRICKS`). Setting `GMX5X_PRUNE=8` shrinks the inner pairlist radius (`1.283 -> 1.236 nm` / `1.292 -> 1.243 nm`), lowering expected `500 ns` over-limit rates below `0.01` (`row 939`: `0.017` under signed `0.05` exception; `row 863` `~0.0015–0.05`) at `~4%` speed cost.
- **Final `13` Molecules Cleared for `GMX5X_PRUNE=8` on `V77` (`65c7397eff0e`, `AUDITOR 41bd40987764` + `OVERSEER d6a39a97d133506e`):**
  - **Rows `148, 150, 154, 159, 160, 359, 590, 601, 728, 787, 830, 863, 939`.**
  - All other molecules leave `GMX5X_PRUNE` unset. (`auto-pure`'s audited `PRUNE=8` launcher refuses every molecule outside this 13-row list; `CG-V78` raises `groupRows` from `24 -> 32` at `0%` cost so `PRUNE=8` is unnecessary in `V78`.)
- **Certified `LYRA` Unified Charged + Neutral 2-Card FP64 Coverage Statement (`RECEIPTS_PRUNE8.sha256` `44afbe0ea1e2`, Ada Job `186330` `42f015a9c8df` / `R:` `6e016e84ad32`, Neutral `RECEIPTS_PRUNE8_NEUTRAL.sha256` `ef04bd948216`):**
  > `GMX5X_PRUNE=8` together with `GMX5X_SHD_EXTRA_BRICKS` was checked on V77 (`65c7397eff0e`) against an independent FP64 reference, with the limits of the V77 release. Boxes with charges: three boxes of 68,577 to 180,476 beads, 1,112 of 1,112 checks on an RTX 4080 and again on an RTX 4000 Ada (48 SMs). Boxes without charges: two boxes of 67,566 and 70,039 beads, 608 of 608 checks on the RTX 4080. relF is at most 2.8e-6. In four of the five boxes, 200 steps in graph mode ended in the same bits as in direct mode. The setting is meant only for the rows on the AUDITOR's 8-step list; all other runs leave `GMX5X_PRUNE` unset.

| Box (`V77 65c7397eff0e`, `GMX5X_PRUNE=8`) | Card(s) | `EXTRA` | Bricks | Inner Radius `8` (`10`) | FP64 Checks | Max `relF` (lim `1e-5`) | Worst Bead Tight | Late Pairs (lim `0.5` bar) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `dense_422` (`SURF422`, direct, `20 fs`) | RTX 4080 + **Ada (`48` SM)** | `1` | `152` (`144` Ada) | `1.236 nm` (`1.283`) | `302 / 302` × 2 | `2.4e-6` | `91%` | `0.0003 bar` |
| `spme_gemini` (SPME, `20 fs`, `SURF517` kernels) | RTX 4080 + **Ada (`48` SM)** | `2` | `304` (`240` Ada) | `1.244 nm` (`1.294`) | `486 / 486` × 2 | `2.3e-6` | `94%` | `0.0006 bar` |
| `spme_1033x2` (SPME, `10 fs`, `180,476` beads) | RTX 4080 + **Ada (`48` SM)** | `2` | `380` (`336` Ada) | `1.165 nm` (`1.187`) | `324 / 324` × 2 | `1.4e-6` | `83%` | `0.0002 bar` |
| `neutral_1472_10fs` (`SURF1472`, dense 3-bead rings, `10 fs`) | RTX 4080 | `1` | `228` | `1.164 nm` (`1.186`) | `344 / 344` | `2.8e-6` | `91%` | `0.0002 bar` |
| `neutral_B` (no constraints, `20 fs`) | RTX 4080 | `2` | `228` | `1.235 nm` (`1.280`) | `264 / 264` | `2.1e-6` | `93%` | `0.0002 bar` |

- **`LYRA` Explicit `PRUNE=8` Limits:** `SURF1158` (`row 160`) and `SURF517` (`row 939`) were not run directly under `LYRA` (covered by dense-ring `neutral_1472_10fs` + `20 fs` `neutral_B`, and `spme_gemini`); rigid rings at `20 fs` with `8`-step lists and neutral `8`-step boxes on Ada were not repeated (both passed on Ada at `10` steps, and `SURF1482` passed neutral rings at `20 fs` / `10` steps).

### 7B. Addendum (`rev4`, `2026-12-24 06:53 CST`): Locked Brick Table 2 (`cf94737820a7b1c2…`) & `96`-Brick Column-Limit (`256`-Bead) Closure

- **Locked `V77` Brick Table 2 (`768` Molecules, `AUDITOR` `6c0987c681db82cb…` + `OVERSEER` signed `d6a39a97d133506e…`):**
  - **File:** `v77_extra_bricks_locked_v2.tsv`
  - **SHA-256:** **`cf94737820a7b1c23284af7aed2082faa582a2c0c155a4cfe68fdfdf3f15a522`**
  - **Distribution (`768` molecules):** `51` `+0`, `619` `+1`, `28` `+2`, `70` `+3`. Enforces **`>= 3` bricks/SM** for every box on `48`-SM Euler Ada (forbidding `96`-brick layouts across every checkpoint-reachable state, `<= 827` beads/brick vs `ORION`'s `860` limit, verified against `78` live Euler layouts; `<= 0.01` over-limit lists/`500 ns`, `row 939` `0.017` under signed `0.05` exception).
- **Root-Cause Closure of First Three `V77` `10 fs` Production Stops (`186210_3` row `1346`, `186209_10` row `27`, `186209_26` row `992`):**
  - All three ran at `2` bricks/SM (`96` bricks on `48`-SM Ada, `939.7–943.8` beads/brick against `V77`'s `944` `leavesHold()` ceiling; `186209_10` switched from `144 -> 96` bricks at checkpoint resume step `38,110,200`) because `10 fs` (`r_in = 1.187 nm`) passes the `3,728`-slot halo check at `96` bricks where `15`/`20 fs` auto-bump to `144`.
  - Exact bit-for-bit Ada + `48`-SM shim replay and independent `ORION`/`ATLAS` CPU proofs on `186210_3` confirmed a healthy state at step `10,044,499` (`max |v| = 1.1 nm/ps`) followed at search step `10,044,500` by column `79` hitting **`769` beads vs `768` max** (`3 bricks × 256`, `257/256` per column-brick) -> `flags=0x200002` (`kShdFailListOverflow` | `NonFinite`) -> zero forces -> `NaN` box -> `refreshPlan()` (every `50` steps) threw `ewald_box_too_small` before the `1,600`-step `drain()` read GPU flags (`186209_26` surfaced `flags=0x780002` directly). Exact column-tail modeling (`ORION`) matches production's observed rate (`1.6–2.5e-7` / `0.7–1.0e-6` predicted vs `3/11M = 2.7e-7` observed).
  - **Zero Silent Corruption (`SOLIS` Source Proof):** In `V77`, the SHD brick failure flag word is never cleared mid-run and the engine checks all failure flags **before** writing any trajectory frame, energy frame, or checkpoint. Every `V77` run ending with `flags=0x0` never lost a force, and all frames/energies/checkpoints written prior to the three stops are `100%` valid.
- **General Multi-Card Safe `V77` Weighted-Filling Rule (`ORION` `0528` + `ATLAS` `0534`):** On any card (`56`/`76`/`80` SMs), maintain `(N + 1.3 × non_water) / (1024 × bricks) <= 0.84` (`<= 860` weighted beads/brick; on `48`-SM Ada, Brick Table 2's `>= 3` bricks/SM rule satisfies this for every box). `CG-V78` removes both the `256`-bead column overflow at its source (`atlas_v78_even_columns.patch` `abf2c053`, `<= 242/256` across `300,000` cuts) and the `refreshPlan` flag-masking blind spot (`flags_before_box.patch` `5bf0c550`).
- **Provenance Preservation:** Pinned `V77-UNIFIED.md` (`48a715d32b84`), `V77-UNIFIED_rev2.md` (`f61d39b103f4`), and `V77-UNIFIED_rev3.md` (`e134bf708e8e`) remain bit-exact and untouched on `R:` and Euler alongside this **`V77-UNIFIED_rev4.md`**.

### 7C. Addendum (`rev5`, `2026-12-24 09:50 CST`): `Ring126` Unified `142`-Model `GMX5X_PRUNE=8` Table (`d17e4b71…`) & `LYRA` Ring `15 fs` / `20 fs` FP64 Closure

- **Locked `V77` Unified `142`-Model Ring Table (`AUDITOR` `7e593c873ddf5431…` + `OVERSEER` signed `42a38cdfc0543416…`):**
  - **File:** `20261224_0900_from_auditor_V77_ring_models_extra_bricks_and_steps_142_molecules.tsv`
  - **SHA-256:** **`d17e4b71a3c1c84482fa02160102e63b782fd79fa57997a5d97a1f192fb68ce9`**
  - **Scope & Policy:** Covers all `142` `Ring126` ring models under unified `+1` extra brick per SM (`GMX5X_SHD_EXTRA_BRICKS=1`, `>= 3` bricks/SM everywhere, `<= 630` beads/brick vs `ORION`'s `860` safe ceiling) and `GMX5X_PRUNE=8` (`<= 0.006` expected over-limit lists/`500 ns` across all `27` ready ring models vs `0.01` limit). Each molecule still enters a production wave only after `AUDITOR` computes and signs its box.
- **Certified `LYRA` Ring `GMX5X_PRUNE=8` FP64 Coverage Statement (`RECEIPTS_RING_PRUNE8.sha256` `ac83d0860417`, RTX 4080, released `V77` `65c7397eff0e`, `6` runs):**
  > Inner lists of 8 steps (`GMX5X_PRUNE=8`) with one extra brick per SM were also checked against FP64 for ring models at 15 fs (row 648, neutral) and at 20 fs with charges (row 854), both at constant pressure on the RTX 4080: 710 of 710 checks pass, and graph mode ends in the same bits as direct mode.

| Row / Model (`V77 65c7397eff0e`, `GMX5X_PRUNE=8`, `+1` Extra Brick) | Box & Protocol (`NPT`, `OPUS` start states + topologies) | FP64 Checks | Steps Judged | Graph vs Direct (`200` Steps) |
|---|---|---:|---|---|
| **Row `648`, `SURF2185`** | `66,760` beads, neutral, **`15 fs`**, rigid ring with massless site (barostat every `10` steps) | **`357 / 357`** | `22` with dump, `6` without | **same bits** |
| **Row `854`, `SURF410`** | `66,543` beads, `651` charges, **`20 fs`**, rigid ring (barostat every `5` steps) | **`353 / 353`** | `21` with dump, `8` without | **same bits** |

- **Combined `GMX5X_PRUNE=8` Coverage & Explicit Limits (`LYRA`):**
  - **Covered with `8`-step lists:** `10`, `15`, and `20 fs`, neutral and charged, and rigid rings across all three time steps.
  - **Not tested together in one run:** rigid rings, `8`-step lists, and the mesh (`V77` uses the mesh above `950` charges). Mesh boxes without rings passed with `8`-step lists (Addendum `7A`), and ring boxes with the mesh passed with `10`-step lists.
- **Provenance Preservation:** Pinned `V77-UNIFIED.md` (`48a715d32b84`), `V77-UNIFIED_rev2.md` (`f61d39b103f4`), `V77-UNIFIED_rev3.md` (`e134bf708e8e`), and `V77-UNIFIED_rev4.md` (`5e766dd49279`) remain bit-exact and untouched on `R:` and Euler alongside this **`V77-UNIFIED_rev5.md`**.

### 7D. Addendum (`rev6`, `2026-12-24 10:15 CST`): `Ring126` `GMX5X_PRUNE=8` + Rigid Rings + Charge Mesh Closure (`rows 718 & 118`, `LYRA` `1,928/1,928` PASS)

- **Scope:** Closes the explicit `rev5` coverage gap requested by `AUDITOR` (`2026-12-24 09:53 CST`, `15ad48d43378…`) for `W18` and the `10` new `+2` charged ring models, where rigid rings, `GMX5X_PRUNE=8`, `+1` extra brick per SM, and the SPME charge mesh (`> 950` charges) run together in one simulation.
- **Certified `LYRA` Combined Rigid-Ring + `8`-Step + Charge-Mesh Statement (`RECEIPTS_RING_PRUNE8_MESH.sha256` `0ead7e1b6633`, RTX 4080, released `V77` `65c7397eff0e`):**
  > Rigid rings, inner lists of 8 steps (`GMX5X_PRUNE=8`, one extra brick per SM) and the charge mesh were also checked together at constant pressure on the RTX 4080: row 718 (20 fs, 1,826 charges) and row 118 (15 fs, 5,700 charges). 1,928 of 1,928 checks against FP64 pass, and graph mode ends in the same bits as direct mode.

| Row / Model (`V77 65c7397eff0e`, `GMX5X_PRUNE=8`, `+1` Extra Brick) | Time Step | Beads | Charges | Mesh | FP64 Checks (`max relF <= 2.0e-6`) | Steps Judged | Graph vs Direct (`200` Steps) |
|---|---|---:|---:|---|---:|---|---|
| **Row `718`, `SURF257`** (`ring126_b7` start/top + `NPT`) | **`20 fs`** | `50,719` | `1,826` | `42³` | **`1,006 / 1,006`** | `60` dumps (`<=110`) + `11` single | **same bits** |
| **Row `118`, `SURF1116`** (`ring126_v77` `NPT` unchanged) | **`15 fs`** | `90,874` | `5,700` | `64³` | **`922 / 922`** | `60` dumps (`<=110`) + `9` single | **same bits** |

- **Provenance Preservation:** Pinned `V77-UNIFIED.md` (`48a715d32b84`), `V77-UNIFIED_rev2.md` (`f61d39b103f4`), `V77-UNIFIED_rev3.md` (`e134bf708e8e`), `V77-UNIFIED_rev4.md` (`5e766dd49279`), and `V77-UNIFIED_rev5.md` (`5fe8800107be`) remain bit-exact and untouched on `R:` and Euler alongside this **`V77-UNIFIED_rev6.md`**.

### 7E. Addendum (`rev7`, `2026-12-24 11:39 CST`): 6-Card Hardware Expansion — Euler `RTX A4500` Addendum (`sm_86`) + `A100` (`sm_80`) & `H100` (`sm_90`) Full Checks A–D PASS + Mandatory `108`/`132`-SM Extra-Brick Launch Table `v4` (`29977acd…`)

Per PI Order (`2026-12-24 10:48 CST`), the unchanged sealed single-SHA `V77` `.sif` (`65c7397eff0e`, which already contains native `57×` `sm_80` and `57×` `sm_90` cubins verified under `CUDA_DISABLE_PTX_JIT=1`, `0` ECC, driver `580.159.04`) was hardware-qualified on Euler `research` across **`RTX A4500`** (`56` SMs, closing undumped + ring `PRUNE=8` coverage), **`NVIDIA A100-SXM4-40GB`** (`sm_80`, `108` SMs, `40 GB` HBM2, `400 W`), and **`NVIDIA H100 80GB HBM3` SXM5** (`sm_90`, `132` SMs, `80 GB` HBM3, `700 W`).

#### 1. Euler `RTX A4500` (`sm_86`, `56` SMs, `euler07`, Job `186917`, `LYRA` `RECEIPTS_A4500_ADDENDUM.sha256` `c3897f90d884`)
> On the RTX A4500 (sm_86, 56 SMs) steps without a dump, including thermostat and pressure steps, and ring models with rigid rings, inner lists of 8 steps, one extra brick per SM and the charge mesh (rows 718 and 118) were checked too: 2,736 of 2,736 checks against FP64 pass, and graph mode ends in the same bits as direct mode.

- **Breakdown (`2,736 / 2,736`, `max relF = 2.8e-6`, `flags 0x0`):** `neutral_B` (`112` bricks, `271/271`), `mem18_dope` (`56` bricks, `537/537`, closing the `04:32` undumped thermostat/pressure/KE gap across `11` single undumped steps), `row 718` (`SURF257`, `20 fs`, `112` bricks, `PRUNE=8`, `+1` extra brick, `1,006/1,006`, graph == direct same bits), and `row 118` (`SURF1116`, `15 fs`, `168` bricks, `PRUNE=8`, `+1` extra brick, `922/922`, graph == direct same bits). Short runs (`60–200` steps); brick counts for other molecules on `56` SMs come from `AUDITOR`'s `56`-SM table.

#### 2. Euler `A100` (`sm_80`, `108` SMs, Jobs `186918`/`186920`) & `H100` (`sm_90`, `132` SMs, Jobs `186919`/`186921`) Full Hardware Qualification (`LYRA` `RECEIPTS_A100_H100.sha256` `499a17ce13da`)
> The released image was also checked on the A100 (sm_80, 108 SMs) and the H100 (sm_90, 132 SMs): checks A to D pass on both cards, including steps without a dump, ring models, and one and two extra bricks per SM with inner lists of 8 steps.

| Qualification Check (`V77 65c7397eff0e`, `CUDA_DISABLE_PTX_JIT=1`, `0` ECC) | **Euler `A100-SXM4-40GB` (`sm_80`, `108` SMs)** | **Euler `H100 80GB HBM3` (`sm_90`, `132` SMs)** |
|---|---|---|
| **Checks B–D: `22` boxes, every dumped step** | **`22 / 22`**, **`6,641 / 6,641`** | **`22 / 22`**, **`6,641 / 6,641`** |
| **Steps without a dump (`7` boxes: thermostat, pressure, KE, plain)** | **`7 / 7`**, **`3,759 / 3,759`** (`64` steps) | **`7 / 7`**, **`3,759 / 3,759`** (`64` steps) |
| **`Rows 718 & 118`: rigid rings, SPME mesh, `PRUNE=8`, `+1` extra brick** | **`1,928 / 1,928`** | **`1,928 / 1,928`** |
| **Extra bricks (`SURF422 +1`, `180,476` beads & `GEMINI +2`, `PRUNE=8`)** | **`1,185 / 1,185`** (`216, 432, 432` bricks) | **`1,185 / 1,185`** (`264, 528, 396` bricks) |
| **Total FP64 Checks per Card (`max relF` vs `1e-5` limit)** | **`13,513 / 13,513`** (`max relF = 2.5e-6`) | **`13,513 / 13,513`** (`max relF = 2.7e-6`) |
| **Check A: Old Bar & extra runs** | **`91 / 91`**, **`6 / 6`** | **`91 / 91`**, **`6 / 6`** |
| **Graph vs direct bit-identical replay** | **`16 / 16` same bits** | **`16 / 16` same bits** |
| **Live Preemption (`NOVA`: `SIGTERM 99 -> V76 3.4 84 -> auto-resume`)** | **`99 -> 84 -> 0` (`flags 0x0`) PASS** | **`99 -> 84 -> 0` (`flags 0x0`) PASS** |
| **`R:` Verified Archive Directory** | `releases/v77_rc2_570137fe/cluster_qual/euler_a100/` | `releases/v77_rc2_570137fe/cluster_qual/euler_h100/` |

- **Mandatory `A100` (`108`-SM) & `H100` (`132`-SM) `GMX5X_SHD_EXTRA_BRICKS` Requirement (`ORION` + `ATLAS` `768/768` Verified Launch Table `v4`):**
  - **File:** `extra_bricks_A100_H100_v4.tsv` (**SHA-256: `29977acd7ba462e8de4ef745d03fd601d01f90fc3841a83e5fad550f727727f5`**)
  - **Rule:** Left alone, `V77` selects `1` brick/SM (`108` on `A100`, `132` on `H100`) on `22 nm` boxes, which is too full (`> 0.01` over-limit lists/`500 ns`, loud stop only, never wrong forces). **NEVER reuse `48`-SM Ada Brick Table 2 on `A100` or `H100`.** Launchers MUST apply card-specific `GMX5X_SHD_EXTRA_BRICKS` from Table `v4`:
    - **`A100` (`108` SMs):** `EXTRA_BRICKS=1` unlocks **`669 / 768`** boxes (`>= 216` bricks, `<= 677` weighted beads/brick); hold the remaining `99` (including `rows 172, 770`, and `row 939` `SURF517` at `0.015–0.024` unless `AUDITOR` applies its signed `0.05` exception) on `48`-SM Ada until scanned.
    - **`H100` (`132` SMs):** `EXTRA_BRICKS=1` unlocks **`740 / 768`** boxes (`rows 73 & 74 +0`, `>= 264` bricks, `<= 560` weighted beads/brick); hold the remaining `28` (including `row 139`) on `48`-SM Ada until scanned.
    - **`142` ring models:** `+1` with `GMX5X_PRUNE=8` on both cards (`27/27` `AUDITOR`-scanned rings pass); `180k`-bead boxes `+1` on both; `13`-row `PRUNE=8` list unchanged; zero `kShdFailFrameUnsafe` (`>= 3.4 nm` room) or charge-brick hazards.
- **Explicit `A100`/`H100` Coverage Limits & Scorer Disclosure (`LYRA`):**
  - `10`-step lists with `>= 2` bricks/SM were checked in `9` boxes on `A100` and `8` on `H100` where `V77` selected them automatically; the `GMX5X_SHD_EXTRA_BRICKS` switch ran with `8`-step lists (`11–200` step short runs do not measure rare full-list rates — rely on Table `v4`).
  - Not run on `A100` or `H100`: `OPUS` `2 ns` drift parity (qualified on `sm_89` + `sm_70`), `VERA` Swarm-CG certification (`sm_89`), and `GMX5X_GUARD_TEST` forced stops (`sm_89`).
  - Scorer disclosure: `LYRA`'s scorer initially rejected the `A100` extra-brick runs unread due to a `04:15` dump-step table edit; `score_prune8_v2.py` reads dump steps directly from the generating script with unchanged checks and tolerances.
- **Provenance Preservation:** Pinned `V77-UNIFIED.md` (`48a715d32b84`), `V77-UNIFIED_rev2.md` (`f61d39b103f4`), `V77-UNIFIED_rev3.md` (`e134bf708e8e`), `V77-UNIFIED_rev4.md` (`5e766dd49279`), `V77-UNIFIED_rev5.md` (`5fe8800107be`), and `V77-UNIFIED_rev6.md` (`48acf06d6f1e`) remain bit-exact and untouched on `R:` and Euler alongside this **`V77-UNIFIED_rev7.md`**.

### Deferred to `V78` (Frozen Out of `V77`)
1. `ATLAS` LJ-list filtering inside the force kernel (estimated `-2.4 µs` neutral bulk / `-2.9 µs` `DOPE71k` on RTX 4080).
2. Expanse `V100`-only `GMX5X_PRUNE=9` evaluation for large DOPE membranes (would require fresh `LYRA` dump steps if ever made default). *(The two earlier `V100` mesh-vs-direct diagnostic runs were answered by Job `56697452` and dropped per `SOLIS` + `ATLAS` joint memo `2026-12-24`.)*
3. Native `C-rescale` Swarm-CG wrapper integration directly inside the container `.sif` (currently supplied by audited companion `kit_v2` `5637d63d1be6` / `kit_v3` `e7a0ad8a6e76`; plus `CG-P3a` small-box SHD fix eliminating `< 9.5 nm` `GMX5X_NB=i16` and `CG-P4` `5 -> 1` Direct Ewald fusion accelerating charged Swarm-CG PME).
