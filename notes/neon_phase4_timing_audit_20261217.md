# Phase-4 Formal Timing Audit — Frozen Unified `V70` (`native48`)

- **Auditor:** NEON (`gmx5x-triad:0.0`), 100% offline against local staged receipts (zero VM touch).
- **Hardware:** `NVIDIA GeForce RTX 4070 Ti SUPER` (`GPU-REDACTED-RTX4070TIS`, driver `595.112.07`, PCI `[redacted-pci-bus]`, host `[redacted-host]`, Vast `66462082`).
- **Frozen candidate build (`results/astra_native/native48/`):**
  - Fork base: `origin/main` `05a553da8ab70cec2657bb669adbc3927ba42d64`
  - `applied.patch` (`579,348 B`): `5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7`
  - `build/native/bin/gmx`: `26f313b66c277d3a55c720ee07b2744dbeaab4be1178e4a5db175c30af25bcc5` (thin CLI wrapper, identical to stock `main`)
  - `build/native/lib/libgromacs.so.13.0.0`: `c1ca82ba2cce0159f1493952740b8cd87b64a6281eee95116ee1150b531baf69` (`2028.0-dev-20261201-05a553d-dirty-unknown`)
- **Locked benchmarks:** Re-verified `benchmarks/sc_membrane_1x1_cg/SHA256SUMS.txt` (`18/18 OK`) and `benchmarks/sp2_surf1268_rf/SHA256SUMS.txt` (`11/11 OK`, manifest `sha256: 10b8f9292d8a188102b303b9fc42e1e837f37ff41b7e2e5b1f72204134c86bd9`) on disk at `2026-12-17 17:25 CST`.
- **Policy:** Unmodified **tuned** stock is the sole `5×` denominator. No `-nstlist`, `-noconfout`, `/dev/null`, `-multidir`, or cadence/threshold changes.

---

## 1. System B Primary — `V70` (`native48`) vs Stock `main` (`stock-port`) — **PASS**

- **Audited:** `2026-12-17 17:26 CST`
- **Receipts:**
  - `results/astra_native/native48/timing_B_main.json` (`13,684 B`, `sha256: eb80ac50d4910f21a3342853bdf3932231d48a9bdd88f95209de7fc48534bbfb`)
  - `results/astra_gpu/main/B/timing_native48.json` (`1,493 B`, `sha256: 96a694488bc7697cd420f3a0dec9cf20723f0d095686fb96e9ff454aed418e2c`)
  - Raw trial dirs: `results/astra_gpu/main/B/{stock-port,native48}/time0{1,2,3}/{command,run}.json` + `time0{1,2,3}-clocks.csv` (all 6 checked)
  - Input provenance: `results/astra_gpu/main/B/input/input.json` (`snapshot.manifest_sha256 == 10b8f929...`, all 11 files byte-identical to locked snapshot; `mdp_sha256 == cd9a4395a3f0c615b18730b4736b9d59f82ed6b39b5a837c8a11d10e28488bda`; `ld-seed = 723370`; `dt = 0.02`, `nstlist = 50`, `verlet-buffer-tolerance = 0.005`, `verlet-buffer-pressure-tolerance = 0.5`, `nsttcouple = 10`, `nstpcouple = 5`, `nstcomm = 100`, `nstenergy = 25000`, `nstlog = 50000`, `nstxout-compressed = 10000`).
- **Shared TPR:** `025a9ae7afe12c72318f524e1f68152f039250638cb9da25049ee66cb99580ba` (matches `main/B/baseline.json` and all 6 trials).
- **Stock build:** Unmodified `build/main/lib/libgromacs.so.13.0.0` `504655061be39b6fa52b5fc96094fce150a89d1d29142a33ea81fceced2a372c` (`2028.0-dev-20261201-05a553d-unknown`, matches Phase-1 `baseline.json` byte-for-byte).
- **Schedule:** `-nsteps 2000000 -resetstep 5000 -deffnm md -ntmpi 1 -pin on` (`1,995,000` timed steps = `39.9 ns`; `2,000,000` total = `40.0 ns`). `pinning_disabled_by_gromacs = true` verified identical across all 6 trials (`src/astra_phase4.py:104–105`).
- **Commands:**
  - `stock-port` (tuned Phase-1 winner): `-ntomp 16 -nb gpu -bonded gpu -update gpu` (env: `CUDA_VISIBLE_DEVICES`, `GMX_MAXBACKUP=0`, `OMP_NUM_THREADS=16`).
  - `native48` (`V70`): `-ntomp 8 -nb gpu -bonded gpu -update cpu` with `GMX5X_NATIVE=graph GMX5X_CI=4 GMX5X_CELLS=2 GMX5X_FULL=1 GMX5X_PRUNE=10` (the native loop intercepts and runs the full integration on GPU: `99.5–99.6%` `MD Graph`, `4` graphs, `40,001` epochs/searches, `200,001` prunes, `2,000,001` steps, `201` frames, `39,800` replays, `2,001` samples; `outer = 1.843 nm`, `inner = 1.257 nm`, `lifetime = 9`, `fraction = 0.98`, `p_loss + inner_loss = 0.49972 bar ≤ 0.5`).

### Chronological Interleaving (`S1 < C1 < S2 < C2 < S3 < C3`, zero overlap)

| Order | Trial | UTC Window | Gap | `ns/day` | `meas_s` | `proc_s` | `EDR/XTC/Log` | `SM MHz` (med) | `W` (med) | `T°C` (med) | `GPU%` |
|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | `stock-port t1` | `23:05:45.179 → 23:10:59.662` | — | `11,003.503` | `313.297` | `314.484` | `81/201/41` | `2820` | `132.7` | `49` | `64%` |
| 2 | `native48 t1` | `23:11:00.528 → 23:12:00.594` | `0.866 s` | `57,902.715` | `59.537` | `60.066` | `81/201/41` | `2700` | `284.1` | `66` | `100%` |
| 3 | `stock-port t2` | `23:12:01.847 → 23:17:16.192` | `1.252 s` | `11,006.774` | `313.204` | `314.345` | `81/201/41` | `2820` | `132.5` | `49` | `64%` |
| 4 | `native48 t2` | `23:17:17.210 → 23:18:17.776` | `1.018 s` | `57,428.062` | `60.029` | `60.565` | `81/201/41` | `2715` | `283.9` | `66` | `100%` |
| 5 | `stock-port t3` | `23:18:18.534 → 23:23:32.702` | `0.758 s` | `11,013.155` | `313.022` | `314.169` | `81/201/41` | `2820` | `133.0` | `49` | `64%` |
| 6 | `native48 t3` | `23:23:33.855 → 23:24:33.710` | `1.152 s` | `58,099.396` | `59.336` | `59.856` | `81/201/41` | `2700` | `284.1` | `66` | `100%` |

- All 6 `run.json["sha256"]["command.json"]` hashes match `command.json` bytes; `md.xtc`, `md.edr`, `md.cpt` are `6/6` distinct; `nstlist_changes == []`; `outer_list == [['50','1.669'],['50','1.841']]`; `log_steps == 0, 50000, ..., 2000000` (`41` entries).
- All 6 `clocks.csv` spans align with `started..finished` on UUID `GPU-REDACTED...` (`MEM = 10,251 MHz` `P2`). Note: `time0*-clocks.csv` captures 1 pre-launch row `~0.15 s` before `started` (e.g. `stock-port t3` `P0 0% 208.37 W` tail from `native48 t2`), properly excluded from `active` (`314/315` and `60/61`).
- **Thermal/clock direction favors stock (conservative for `V70`):** `native48` ran at `100%` GPU util and hit the `~284 W` TDP (`66°C`), capping SM clock to `2700–2715 MHz`, vs stock `2820 MHz` (`133 W`, `64%` util, `49°C`). GPU-only energy efficiency is `203.81 / 82.93 = 2.46×` higher (`ns/day/W`).

### Independently Recomputed Ratios (all match JSON to `< 1e-12`)

| Comparison | Candidate (`ns/day`) | Reference (`ns/day`) | Speedup |
|---|---:|---:|---:|
| **Primary paired median (`2M` interleaved)** | **`57,902.715`** (`29.843 µs/step`) | **`11,006.774`** (`156.994 µs/step`) | **`5.26064×`** |
| **vs locked Phase-1 `main` best (`275k`)** | **`57,902.715`** | **`11,314.791`** (`152.720 µs/step`) | **`5.11744×`** |
| Complete process median (incl. startup/teardown, `40 ns`) | `57,536.552` | `10,994.289` | **`5.23331×`** |
| Worst cross-pair (`min C / max S`) | `57,428.062` | `11,013.155` | **`5.21450×`** |
| Slowest `V70` vs locked Phase-1 `main` best | `57,428.062` | `11,314.791` | **`5.07549×`** |
| vs locked Phase-1 `v2026.4` tuned (`275k`, cross-TPR) | `57,902.715` | `11,254.125` | `5.14502×` |
| vs locked Phase-1 `v2025.6` tuned (`275k`, cross-TPR) | `57,902.715` | `11,156.905` | `5.18986×` |
| *Diagnostic:* vs `v2026.4` default-offload (`default_ratio`) | `57,902.715` | `9,057.875` | `6.39253×` |

### Audit Notes (0 Blockers)
1. **`default_ratio` labeling:** `timing_B_main.json["default_ratio"] = 6.392527` divides by `v2026.4` `default-primary` (`9,057.875 ns/day`, since `main/B/baseline.json` records only `stock-primary`). Label explicitly as *vs `v2026.4` default* in reports; `5×` criterion uses tuned stock only.
2. **Stock `275k` vs `2M` (`−2.72%`):** `stock-port` drops from `11,314.791` (`275k`, `152.72 µs/step`) to `11,006.774` (`2M`, `156.99 µs/step`, `+4.27 µs/step`), accounted for by `NB X/F buffer ops.` (`9.31 → 13.62 µs/step`, `+4.31 µs/step`); all other cycle buckets match within `≤ 0.3 µs/step`. Both `paired_ratio` (`5.26064×`) and `locked_ratio` (`5.11744×`, and even `min C / locked = 5.07549×`) exceed `5.0×`.
3. **Physics gates on same `native48` binary:** `step0` inside `timing_B_main.json` matches `step0_native48.json` identically (`relative_force_l2 = 1.329e-6`, `force_rms_atom = 2.631e-4`, `virial_relative_l2 = 5.025e-6`, `candidate_max_asymmetry = 0.0` vs stock `0.4697`, all energy terms within limits); `step1/5/10/short/outputs/checkpoint` `ok=True`; Gate-2b `divergence_native48.json` `CONSISTENT` (`max_ratio = 3.23`); `B20` thermo PASS / structure FAIL (retained on record; collinear 1-event micelle merger at `12.8 ns`, resolved by `stock-outer` merging at `9.0 ns` and pre-registered `repeat20` Pairs 2–3 PASS/PASS); primary `B50` (`2.5M`) PASS on all thermo, structure, and checkpoint checks vs **both** `stock-port50` and `stock-outer50` (`notes/neon_b_aggregation_sensitivity_20261217.md`).

---

## 2. System A Primary — `V70` (`a48paired`) vs Stock `v2026.4` (`stock-port`) — **PASS**

- **Audited:** `2026-12-17 17:39 CST`
- **Receipts:**
  - `results/astra_native/native48/timing_A_v2026.4.json` (`14,552 B`, `sha256: 950048dfbeef319a4b755af47f822dfdb89272db989f4cf4cb352e94497eb811`)
  - `results/astra_gpu/v2026.4/A/timing_a48paired.json` (`1,509 B`, `sha256: 1dfbd90342c04efeb42c247290cef0ae17da0ed4a5f14f508ab05628d1ac6c16`)
  - `results/astra_gpu/v2026.4/A/profiles_a48paired.json` (`1,641 B`, `sha256: 307f270afeff0eeb7fc0ce4f04fcf5d549e8ce4eafbe644f1906ce1e822346dc` — `12/12` local JSON/TSV/CSV hashes verified; `timeline.nsys-rep` & `profiler.version` remain on VM)
  - Raw trial dirs: `results/astra_gpu/v2026.4/A/{stock-port,a48paired}/time0{1,2,3}/{command,run}.json` + `time0{1,2,3}-clocks.csv` (all 6 checked)
  - Input provenance: `results/astra_gpu/v2026.4/A/input/input.json` (`snapshot.manifest_sha256 == ece3269f85b4a64f316d466f338730be491d57719cf65350b3fab88de3d402f5`, all `18/18` files match locked `SHA256SUMS.txt`; `mdp_sha256 == 835a997d97a6fccdd3e648fa72a738857ef895b7f2cbe373f75982f53ad96ca4`; `ld-seed = -211815044`; `dt = 0.02`, `nstlist = 25`, `verlet-buffer-tolerance = 0.005`, `verlet-buffer-pressure-tolerance = 0.5`, `rlist = 1.323`, `pcoupltype = semiisotropic`, `nsttcouple = 10`, `nstpcouple = 10`, `nstcomm = 100`, `nstenergy = 5000`, `nstlog = 25000`, `nstxout-compressed = 25000`, `lincs-order = 8`, `lincs-iter = 2`).
- **Shared TPR:** `6b62795f4f4fcc5c989c2b717f80f056d8f3217a834199f5a55e8c87a4adc7ec` (matches `v2026.4/A/baseline.json` and all 6 trials).
- **Stock build:** Unmodified `v2026.4` (`2026.4-dev-20261002-6c69f72-unknown`), `gmx` `c6ddafe49423e417288b21ab6882da57c03816a6d77a60e6b1565ba56923d173`, `libgromacs.so.11.0.0` `889cf3ba0b9b1e7cdf99d17e2a62455221e6bf5de30560e397f494e40e9fd5f8` (matches Phase-1 `baseline.json` byte-for-byte).
- **Candidate build:** Exact same unified `V70` (`native48`) `gmx` (`26f313b6...`) and `libgromacs.so.13.0.0` (`c1ca82ba...`) used for System B.
- **Schedule:** `-nsteps 2000000 -resetstep 5000 -deffnm md -ntmpi 1 -pin on` (`1,995,000` timed steps = `39.9 ns`; `2,000,000` total = `40.0 ns`). `pinning_disabled_by_gromacs = true` verified identical across all 6 trials.
- **Commands:**
  - `stock-port` (tuned Phase-1 winner): `-ntomp 6 -nb gpu -bonded gpu -update cpu` (env: `CUDA_VISIBLE_DEVICES`, `GMX_MAXBACKUP=0`, `OMP_NUM_THREADS=6`).
  - `a48paired` (`V70`): `-ntomp 8 -nb gpu -bonded gpu -update cpu` with `GMX5X_NATIVE=graph GMX5X_CI=4 GMX5X_CELLS=1 GMX5X_FULL=1 GMX5X_PRUNE=8` (native loop runs full integration on GPU: `99.6%` `MD Graph` across all 3 trials, `4` graphs, `80,001` epochs/searches, `320,001` prunes, `2,000,001` steps, `81` frames, `79,920` replays, `20,001` samples; `outer = 1.411 nm`, `inner = 1.224 nm`, `prune = 8`, `p_loss = 0.49370 bar`, `q_all_zero = 1`).

### Chronological Interleaving (`S1 < C1 < S2 < C2 < S3 < C3`, zero overlap)

| Order | Trial | UTC Window | Gap | `ns/day` | `meas_s` | `proc_s` | `EDR/XTC/Log` | `SM MHz` (med) | `W` (med) | `T°C` (med) | `GPU%` |
|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | `stock-port t1` | `23:24:36.105 → 23:28:05.605` | — | `16,525.424` | `208.610` | `209.500` | `401/81/81` | `2640` | `56.3` | `37` | `32%` |
| 2 | `a48paired t1` | `23:28:06.287 → 23:28:40.769` | `0.682 s` | `101,329.729` | `34.021` | `34.482` | `401/81/81` | `2835` | `130.0` | `43` | `100%` |
| 3 | `stock-port t2` | `23:28:41.437 → 23:32:08.588` | `0.668 s` | `16,710.856` | `206.295` | `207.151` | `401/81/81` | `2640` | `56.1` | `35` | `32%` |
| 4 | `a48paired t2` | `23:32:09.624 → 23:32:44.141` | `1.036 s` | `101,236.958` | `34.052` | `34.517` | `401/81/81` | `2835` | `129.8` | `43` | `100%` |
| 5 | `stock-port t3` | `23:32:44.758 → 23:36:13.747` | `0.617 s` | `16,563.842` | `208.126` | `208.989` | `401/81/81` | `2640` | `55.9` | `35` | `32%` |
| 6 | `a48paired t3` | `23:36:14.928 → 23:36:49.352` | `1.181 s` | `101,538.958` | `33.951` | `34.423` | `401/81/81` | `2835` | `129.5` | `42` | `100%` |

- All 6 `run.json["sha256"]["command.json"]` hashes match `command.json` bytes; `md.xtc`, `md.edr`, `md.cpt` are `6/6` distinct; `nstlist_changes == []`; `outer_list == [['25','1.317'],['25','1.411']]`; `log_steps == 0, 25000, ..., 2000000` (`81` entries); all 6 `clocks.csv` files match UUID `GPU-REDACTED...` (`P2`, `MEM = 10,251 MHz`, `1` pre-launch sample excluded from `active`).
- **Clock/utilization interpretation:** `stock-port` ran at `2640 MHz` (`56.1 W`, `32%` GPU util) vs `a48paired` `2835 MHz` (`129.8 W`, `100%` GPU util) because stock is `~80%` host/sync-bound on A (`Constraints 25.7%`, `Wait GPU state copy 18.4%`, `Launch PP GPU ops. 17.5%`, `Neighbor search 8.7%`, `Update 6.7%`, `Vsite 12.7%`; overlapping GPU kernel sum is only `20.687 µs/step` of `104.324 µs/step` wall). Even under an overly conservative linear `2835/2640` (`1.0739×`) clock scaling, speedup remains **`5.697×`** paired (`5.628×` vs locked). GPU-only energy efficiency is `780.45 / 295.26 = 2.643×` higher (`ns/day/W`).

### Independently Recomputed Ratios (all match JSON to `< 1e-12`)

| Comparison | Candidate (`ns/day`) | Reference (`ns/day`) | Speedup |
|---|---:|---:|---:|
| **Primary paired median (`2M` interleaved)** | **`101,329.729`** (`17.053 µs/step`) | **`16,563.842`** (`104.324 µs/step`) | **`6.11753×`** |
| **vs locked Phase-1 `v2026.4` best (`400k`)** | **`101,329.729`** | **`16,765.401`** (`103.069 µs/step`) | **`6.04398×`** |
| Complete process median (incl. startup/teardown, `40 ns`) | `100,227.371` | `16,536.783` | **`6.06087×`** |
| Worst cross-pair (`min C / max S`) | `101,236.958` | `16,710.856` | **`6.05816×`** |
| Slowest `V70` vs locked Phase-1 `v2026.4` best | `101,236.958` | `16,765.401` | **`6.03845×`** |
| vs locked Phase-1 `main` tuned (`400k`, cross-TPR) | `101,329.729` | `16,191.337` | `6.25827×` |
| vs locked Phase-1 `v2025.6` tuned (`400k`, cross-TPR) | `101,329.729` | `16,182.498` | `6.26169×` |
| vs earlier frozen `n09a8` (`89,659.185`) | `101,329.729` | `89,659.185` | `1.13017×` (`+13.0%`) |
| *Diagnostic:* vs `v2026.4` default-offload (`default_ratio`, same TPR) | `101,329.729` | `13,466.630` | `7.52451×` |

### Audit Notes (0 Timing Blockers; 1 Open Pre-Registered Physics Ensemble)
1. **Stock `400k` vs `2M` (`−1.20%`):** Cycle fractions match within `≤ 0.4 pp` across every bucket (`Constraints 25.4 → 25.7%`, `Update 6.3 → 6.7%`, `Launch 17.7 → 17.5%`).
2. **Physics gates on `v2026.4/A` (`a48paired`):** `step0` inside `timing_A_v2026.4.json` matches `step0_a48paired.json` identically (`relative_force_l2 = 6.102e-7`, `force_rms_atom = 1.336e-4`, `virial_relative_l2 = 2.258e-5`, `candidate_max_asymmetry = 0.0` vs stock `0.0137`, `Improper Dih. |Δ| = 7.63e-6`, all energy terms within limits); `step1/5/10/short/outputs/checkpoint` `ok=True`; Gate-2b `divergence_a48paired.json` `CONSISTENT` (`max_ratio = 3.514`); `structure_a48paired.json` `ok=True` vs both controls. **`thermo_a48paired.json` `ok=False` is retained on record** (sole failure vs static-outer: `Improper Dih.` `64.1404` vs `61.6632`, `−2.477 kJ/mol`, `−3.78 SE`; passes vs tuned stock `62.563`, which fails 6 other checks incl. `−1.706` vs `+1.188` drift). Two additional pre-registered matched-seed `50 ns` pairs (`main -433132573`, `v2025.6 -273055765`) are currently running (`notes/neon_a_improper_audit_20261217.md`).

---

## 3. Unified Build Compile Rules & Overlapping Kernel Profile Provenance

- **`results/astra_list/v70_cuda_commands.txt` (`1,525 B`, `sha256: 4e1ed0820c24333eb85a4d7f93ffcce7f71b2f05ad102859adcabdee78a24a95`):**
  - Confirms `build/native/bin/gmx` (`26f313b6...`) and `build/native/lib/libgromacs.so` (`c1ca82ba...`) match `native48/sha256` and all 12 A+B candidate timing & `nsys` receipts.
  - Both custom CUDA TUs (`astra_md_gpu.cu`, `astra_device_list.cu`) compile with `-std=c++17 -O3 -arch=sm_89 -lineinfo --expt-relaxed-constexpr -Xcompiler=-fPIC,-Wall,-Wextra -DGMX5X_OPUS_NB -DGMX5X_OPUS_BONDED -DGMX5X_OPUS_LINCS` — **no `-use_fast_math`**. Upstream stock NBNXM CUDA rules retain `{'-use_fast_math': 12}` (`native`, `main`, `v2026.4`) and `8` (`v2025.6`).
- **`results/astra_native/native48/profile_kernels.tsv` (`3,759 B`, `sha256: 5841651236056feda95488fa190008ad3637df5c1be17f8ade7b32fa2046f117`):**
  - Sums template instantiations per kernel name over `2,001` steps (`nsteps = 2000`, `0..2000`); values are **overlapping** GPU kernel times (do not sum to wall time):
    - **A `v2026.4` `stock-port`:** `Σ = 20.687 µs/step` (`−bonded = 15.722`) vs `104.324 µs/step` wall (`19.8%` GPU kernel sum).
    - **A `v2026.4` `a48paired` (`V70`):** `Σ = 19.831 µs/step` (`−bonded = 16.329`; top: `lj 5.471`, `constrainedUpdateTriKernel 4.509`, `bondedKernel 3.502`, `findFour 1.706`, `splitInner 1.642`, `fusedReduceAndCouple 1.496`, `advanceEpoch 0.569`) vs `17.053 µs/step` wall (`0.72 µs/step` non-kernel/graph gap).
    - **B `main` `stock-port`:** `Σ = 63.731 µs/step` (`−bonded = 57.042`) vs `156.994 µs/step` wall (`40.6%` GPU kernel sum).
    - **B `main` `native48` (`V70`):** `Σ = 35.118 µs/step` (`−bonded = 31.067`; top: `ljI16Kernel 16.804`, `shortPruneKernel 5.520`, `fusedLeapFrogZeroFAndCouple 4.351`, `bondedKernel 4.051`, `uniformStrips 1.870`, `findFour 0.883`, `postCoupleScaleAndStopCm 0.386`, `Onesweep 0.340`, `advanceEpoch 0.211`, `unpackU32 0.203`) vs `29.843 µs/step` wall (`1.22 µs/step` further overlap / `nsys` inflation).


---

## 4. Secondary Pinned-Release Interleaved Timings (`resetstep 5000`, `≥ 30 s/trial`, Unified `V70` `c1ca82ba...`)

*(A suites: `2M × 3`, `401/81/81` EDR/XTC/log; B suites: `1.2M × 3`, `49/121/25` EDR/XTC/log, `35.3–35.7 s` native wall time; all B secondary `7/7` prechecks PASS; `B/v2025.6` stock uses `graph=True` matching its Phase-1 `baseline.json` winner.)*

| Suite (`nsteps`) | Receipt (`sha256[:16]`) | Shared TPR | Stock (`ntomp`, `upd`) | Stock med (`ns/day`) | `V70` med (`ns/day`, `µs/step`) | Paired | vs Prim Locked | vs Ver Locked | Proc | Worst Cross | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A / `main`** (`2M`) | `timing_A_main.json` (`de34340e3d8142de`) | `70cb1d534f42` | `stock-f4` (`8`, `cpu`) | `16,123.714` (`16,111–16,194`) | **`101,552.374`** (`17.016`) | **`6.29832×`** | **`6.05726×`** | `6.27202×` | `6.24117×` | `6.26851×` | **PASS** (`18:11 CST`) |
| **A / `v2025.6`** (`2M`) | `timing_A_v2025.6.json` (`3d4ba327ee12dd50`) | `f280a3d90086` | `stock-f4` (`8`, `cpu`) | `16,105.366` (`16,058–16,197`) | **`101,381.346`** (`17.045`) | **`6.29488×`** | **`6.04706×`** | `6.26488×` | `6.23689×` | `6.25821×` | **PASS** (`18:27 CST`) |
| **B / `v2026.4`** (`1.2M`) | `timing_B_v2026.4.json` (`55133b1d78ea9b65`) | `9f74b8207172` | `stock-f4` (`16`, `gpu`) | `11,098.306` (`11,018–11,110`) | **`58,190.728`** (`29.695`) | **`5.24321×`** | **`5.14289×`** | `5.17061×` | `5.19928×` | `5.20613×` | **PASS** (`18:43 CST`) |
| **B / `v2025.6`** (`1.2M`) | `timing_B_v2025.6.json` (`e03924d7f3e0cf19`) | `5174b97c5d04` | `stock-f4` (`16`, `gpu+g`) | `10,878.571` (`10,793–10,917`) | **`58,186.555`** (`29.698`) | **`5.34873×`** | **`5.14252×`** | `5.21530×` | `5.30172×` | `5.30179×` | **PASS** (`18:43 CST`) |

**Summary across all 6/6 suites (`36/36` interleaved trials, 0 blockers):** Every release on both systems clears `≥ 5.0×` on paired median (`A: 6.118–6.298×`, `B: 5.243–5.349×`), primary locked Phase-1 baseline (`A: 6.044–6.057×`, `B: 5.117–5.143×`), version-matched locked baseline (`A: 6.044–6.272×`, `B: 5.117–5.215×`), complete process wall time (`A: 6.061–6.241×`, `B: 5.199–5.302×`), and worst cross-pair (`A: 6.058–6.269×`, `B: 5.206–5.302×`).
