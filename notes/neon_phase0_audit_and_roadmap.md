# Phase-0 Overseer Audit, Vast Budget & Initial Roadmap (`[NEON]`)

**Date:** 2026-12-17 11:38 CST  
**Owner:** NEON (`gmx5x-triad:0.0`)  
**Status:** Phase-0 complete (awaiting Astra & Opus Phase-0 deliverables before approving first `gmx5x_*` GPU lease).

---

## 1. Benchmark Integrity & Local Environment

- **System A (`benchmarks/sc_membrane_1x1_cg`):** `sha256sum -c SHA256SUMS.txt` → **18/18 OK**.
  - `prod_unrestr.gro`: `5,259` beads (`96 XCER + 96 CHOL + 96 LGA + 2,475 W`), box `6.91302 × 6.91302 × 11.29428 nm` (`V = 539.8 nm³`, `ρ = 9.74 beads/nm³`).
  - Only production MDP is `mdp/05_prod_unrestr.mdp` (other 5 MDPs are `em` + `01..04` posres/equilibration).
- **System B (`benchmarks/sp2_surf1268_rf`):** `sha256sum -c SHA256SUMS.txt` → **11/11 OK**.
  - `prod.gro`: `67,566` beads (`217 × SURF1268 + 65,179 W`; `96.5%` single-bead `W`), box `20.05846³ nm` (`V = 8,070.4 nm³`, `ρ = 8.37 beads/nm³`).
  - Production MDP: `prod.mdp`.
- **Local host (WSL2, Linux):**
  - CPU: `i7-13700` (12C/24T), GPU: `RTX 4080 16 GB` (idle), CUDA on PATH: `11.4` only (`/usr/local/cuda-11.4`).
  - **Local `gmx_mpi`:** `/home/aaltamimi2/gromacs-plumed/bin/gmx_mpi` (`2021.7-plumed-2.9.2`, CPU-only utility for quick local checks); **no `gmx` 2024–2026 CUDA binary** in `/usr/local`, `/opt`, or conda envs.
  - **Local RTX 4080 policy:** Do **not** run official GROMACS CUDA builds/benchmarks on the local WSL2 RTX 4080 unless explicitly authorized by the PI: local `nvcc` is `11.4` (cannot target `sm_89` or build GROMACS 2025/2026 CUDA `≥ 12.1`), installing CUDA 12 locally risks breaching the `10 GB` `/` guard, and WSL2 adds extra WDDM launch latency that would skew stock-vs-graph ratios vs native Linux GPUs. Use Vast `gmx5x_dev_g1` (native Linux, CUDA `≥ 12.4`, `~$0.14–$0.16/hr`).
  - **Disk guard:** `/` has **`20 GB` free** (`95%` used). Keep local `/` `≥ 10 GB` free — keep `.work/` sparse/small (`< 2 GB`) and run all full builds/profiling on Vast.
- **Upstream GROMACS tags (peeled commits verified via `git rev-parse`):** `v2024.6`, **`v2025.6`** (`d8cca27fcb47c0932bcada3e3df9a25fda22654d`, continuity baseline), latest stable **`v2026.4`** (`6c69f720aa7378fddfee67f99d51aff21ccfb0a2`, primary baseline/fork), plus `v2027-beta`. (Note: earlier `1d933082`/`0a3ac4b8` were annotated tag objects, not peeled commits; `cupot-bench` `RESULTS_gromacs_v1.tsv` used `2025.4-conda_forge`.)

---

## 2. Production MDP & Reference Log Audit

| Parameter | System A (`05_prod_unrestr.mdp`) | System B (`prod.mdp`) |
|---|---|---|
| `integrator` / `dt` | `md` / `0.02 ps` | `md` / `0.0200 ps` |
| `nsteps` (full file) | `25,000,000` (500 ns) | `2,500,000` (50 ns) |
| `cutoff-scheme` / `nstlist` | `Verlet` / `25` | `Verlet` / `50` |
| `verlet-buffer-tolerance` | `0.005` | `0.005` |
| `coulombtype` / `rcoulomb` | `reaction-field` / `1.1 nm` | `reaction-field` / `1.1 nm` |
| `epsilon-r` / `epsilon-rf` | `15` / `0` (`ε_rf = ∞`: `k_rf = 1/(2 r_c³), c_rf = 3/(2 r_c)`; exact no-op when `q = 0`) | `15` / `0` (`ε_rf = ∞`: `k_rf = 1/(2 r_c³), c_rf = 3/(2 r_c)`; exact no-op when `q = 0`) |
| `vdwtype` / `vdw-modifier` / `rvdw` | `cutoff` / `Potential-shift-verlet` / `1.1 nm` | `Cut-off` / `Potential-shift-Verlet` / `1.1 nm` |
| `constraints` / `lincs-order` / `lincs-iter` | `none` (explicit ITP!) / `8` / `2` | `none` / `4` / `1` |
| `tcoupl` / `tc-grps` / `tau-t` / `ref-t` | `v-rescale` / `SC_LIPID W` / `1.0 1.0` / `303.15 303.15` | `V-rescale` / `SYSTEM` / `1.0` / `300` |
| `pcoupl` / `pcoupltype` / `tau-p` / `ref-p` | `C-rescale` / `semiisotropic` / `8.0` / `1.0 1.0` | `C-rescale` / `isotropic` / `4.0` / `1.0` |
| `nsttcouple` / `nstpcouple` | omitted (`-1`) → **`10` / `10`** (`v2025.6` & `v2026.4` `inputrec.cpp`) | omitted (`-1`) → **`10` / `5`** (`v2025.6` & `v2026.4` `inputrec.cpp`) |
| `nstcalcenergy` | **omitted (default `100`)** | `1000` |
| `nstenergy` / `nstlog` | `5000` / `25000` | `25000` / `50000` |
| `nstxout-compressed` / grps | `25000` / all (5,259) | `10000` / `NONWATER` (2,387) |
| `comm-mode` / `nstcomm` | `Linear` / `100` | omitted → `Linear` / `100` (verified `v2025.6` `grompp`; `2021.7` gave `1000`) |

### Reference Log Breakdown (`ref_*_tail.log` — context only; official baselines will be run head-to-head on our GPU)

- **System A (`ref_prod_unrestr_tail.log`, 1 rank × 3 OMP, 25M steps = 500 ns, `3,638.7 ns/day` = `474.9 µs/step`):**
  - `Wait GPU state copy`: **50.1%** (22.5M calls), `Wait GPU NB local`: **12.1%**, `Launch PP GPU ops`: **9.9%** (49M calls), `Constraints` (CPU): **9.9%** (576 constraint-V/step), `Neighbor search`: **4.6%** (1M = every 25), `Vsite spread` (CPU): **4.0%**, `Vsite constr.` (CPU): **3.3%** (`480` `VS3OUT`/step), `Update` (CPU): **2.3%**, `Kinetic energy`: **0.6%** (5M calls), `Wait Bonded GPU`: **0.6%** (250k = every 100), `Write traj.`: **0.0%**.
  - CHOL has **`3` explicit constraints** + **`5` `VS3OUT`** per molecule (`288` constraints & `480` `VS3OUT` across 96 CHOL; `576` `Constraint-V`/step reflects 2 calls/constraint/step, while `Constraint-Vir` is `288`/step). Per Astra's source check, `origin/main` `GMX_GPU_VSITES` still excludes `VS3OUT`, forcing `-update cpu` and per-step host sync.
- **System B (`ref_prod_tail.log`, 1 rank × 4 OMP, 7.5M steps = 150 ns, `3,023.7 ns/day` = `571.5 µs/step`):**
  - `-update gpu` **was active** (`GPU constr. setup = 1`, no CPU `Update`/`Constraints`), yet **83.3%** of wall time is non-NB overhead:
    - `Wait GPU state copy`: **30.3%** (4.8M calls = 0.64/step)
    - `Launch PP GPU ops`: **18.4%** (14.85M calls)
    - `Neighbor search`: **17.0%** (150k = every 50)
    - `NB X/F buffer ops`: **9.2%** (1.5M = **every 5 steps!**)
    - `Kinetic energy`: **8.4%** (3.0M = **2× every 5 steps!**)
    - `Wait GPU NB local`: **13.0%** (~74 µs/step)
  - **Root cause verified in `v2025.6` & `v2026.4` `inputrec.cpp` + `md.cpp`:** Both releases set `c_minimumStepsPerTauFirstOrderTemperatureCoupling = 5`, `c_minimumStepsPerTauFirstOrderPressureCoupling = 25`, `c_defaultNst{T,P}Couple = 100`. Thus System A (`τ_t=1.0, τ_p=8.0, dt=0.02`) resolves `nsttcouple = 10, nstpcouple = 10` (`floor(16)` rounded to divisor of 100), while System B (`τ_t=1.0, τ_p=4.0, dt=0.02`) resolves **`nsttcouple = 10, nstpcouple = 5`** (`floor(8)` rounded to divisor of 100). In `md.cpp`, leap-frog averages `ekinh(s-½)` and `ekinh(s+½)`, so **2 of every 5 steps** (`s%5==4` and `s%5==0`) trigger blocking D2H `copyVelocitiesFromGpu` solely to reduce 9 scalar `ekinh` doubles on CPU, and `s%10==1` passes `lambda` back — breaking CUDA graph continuity across 50% of steps even though `C-rescale` already scales `x`/`v` on GPU! (Additionally, `bStopCM` copies both `x` and `v` round-trip to host with a blocking H2D wait.)

---

## 3. Roofline & Step-Time Targets

*(Note 11:59 CST: per Opus's review, the ideal FP32 NB bounds below are optimistic lower limits; use Opus's measured pair-eval & per-kernel latency model in `notes/opus_prior_art_and_bottleneck_hypotheses.md` §4/§7 — calibrated by Phase-1 profiles — for engineering targets. Also, engine fork base is pinned `origin/main` `05a553da8ab70cec2657bb669adbc3927ba42d64` while keeping `v2026.4` as primary stock baseline and `v2025.6` as continuity baseline.)*

At `dt = 0.02 ps`, `ns/day = 1,728,000 / (µs/step)` (e.g., `100 µs/step = 17,280 ns/day`, `34.6 µs/step = 50,000 ns/day`).

- **System A (5,259 beads):** `0.143M` undirected pairs at `r_c = 1.10 nm` (`~0.264M` at `r_l = 1.35 nm`).
  - Ideal FP32 NB compute (25 FLOPs/pair, Newton 3rd law): `0.5–1.6 µs/step` (RTX 4070S Ti → RTX 3060); entire state `~0.25 MB` (fits easily in L2/shared).
  - Completely latency/sync-dominated: if dedicated stock is `8–16k ns/day` (`216–108 µs/step`), `5×` requires **`40–80k ns/day` (`43–22 µs/step`)** — physically very achievable (and `10×+` possible via multi-step CUDA graph / persistent kernel!).
- **System B (67,566 beads):** `1.577M` undirected pairs at `r_c = 1.10 nm`. Per Astra's `v2025.6` `grompp`, resolved **`atnr = 13` (Sys A) / `5` (Sys B)** and **`rlist = 1.323 nm` (Sys A) / `1.69 nm` (Sys B)**! At `rlist = 1.69 nm`, `(1.69/1.10)³ = 3.63×` volume (`~5.7M` undirected pairs vs `1.58M` inside `r_c`!), before NBNXM cluster padding — making GPU-resident displacement-triggered lossless inner pairlist pruning (`r_inner ~ 1.18–1.25 nm`) a huge lever without touching `nstlist = 50` in `.mdp`. (Also, `atnr = 5` → `5×5×8 B = 200 B` LJ table, `atnr = 13` → `1.35 KB`, both trivially register/constant/shared-memory resident!) State `~2.2 MB` (fits in Ada's 32–48 MB L2!).
  - Ideal FP32 NB compute (raw `2.9M` / 2.5× padded `7.5M` pairs):
    - RTX 3060 (12.7 TF, 3 MB L2): `5.9 µs` (`11.8 µs` @ 50%) / padded `14.8 µs` (`29.5 µs` @ 50%).
    - RTX 4060 Ti (22.1 TF, 32 MB L2): `3.4 µs` (`6.8 µs` @ 50%) / padded `8.5 µs` (`17.0 µs` @ 50%).
    - RTX 4070S Ti (44.1 TF, 48 MB L2): `1.7 µs` (`3.4 µs` @ 50%) / padded `4.3 µs` (`8.5 µs` @ 50%).
  - **Key Martini 3 geometric note:** At `ρ ≈ 8.4 beads/nm³` (~10× sparser than atomistic water's `~100 atoms/nm³`), stock NBNXM's 4- and 8-atom clusters span `~0.78–0.99 nm` (superclusters `~1.6–2.0 nm > r_c = 1.1 nm`), inflating wasted pair checks. Also, `96.5%` of System B beads are identical neutral unbonded `W` (`~93%` `W–W` pairs, zero LJ-table/charge/exclusion overhead in a specialized fast path!).
  - If dedicated stock on Ada is `8–12k ns/day` (`216–144 µs/step`), `5×` requires **`40–60k ns/day` (`43–29 µs/step`)** — tightly feasible on RTX 4060 Ti / 4070S Ti if we eliminate both host-sync/launch overhead AND NBNXM CG cluster bloat + CPU NS! (Cross-check with Opus's upcoming prior-art/topology report.)

---

## 4. Vast.ai Budget & Credit Audit (`$5.00/day` = `$0.208/hr` HARD CAP)

- **Current shared account credit:** **`$10.04`** (`autobill_amount: null`, `billing_creditonly: 1`).
- **Active `gmx5x_*` instances:** **`0`**. (`VAST_LEASE.json` `active_instance: null`.)
- **Existing hands-off instances (DO NOT TOUCH):** `4` running, combined burn **`$0.4749/hr` (`$11.40/day`)**.
- **CREDIT-DEPLETION ALERT:** With `$10.04` remaining and `$0.4749/hr` existing burn, shared credit hits the **`$3.00` mandatory stop floor** in **`~14.8 h` without us** (`~11.6 h` if we run a `$0.13/hr` instance continuously) unless the PI tops up!
  - **Operational rule:** Keep `gmx5x_dev_g1` at **`~$0.10–$0.16/hr`** incl. `35–40 GB` disk, check `vastai show user` before each session and periodically while running, **STOP** immediately when editing/analyzing locally, **DESTROY** once finished, sync all patches/results back to `/home/aaltamimi2/gmx5x-lab/` before stopping/destroying, and immediately halt + alert PI if total credit `< $3.00`.
- **Blacklisted IPs excluded:** `[redacted — 2 Vast host IPs in local VAST_LEASE.json]`.

### Candidate On-Demand Verified Offers (snapshot 11:36 CST; incl. `40 GB` disk; re-verify right before rent!)

| Offer ID | GPU | `gpu_frac` | vCPU / GHz / RAM | Base $/hr | Stor $/GB/mo | **Total $/hr (40G)** | **$/day** | Disk / PCIe | Location / CPU | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| `66436167` | **RTX 4070S Ti 16G** | 0.50 | 8 / 4.7 / 23G | `$0.1200` | `$0.267` | **`$0.1348`** | `$3.24` | 1071 / 12.8 | IN, US · Ryzen 7 5700X | Best perf/$ (48 MB L2, `sm_89`), shared host (`frac=0.5`) |
| `60528937` | **RTX 4060 Ti 16G** | **1.00** | 16 / 4.4 / 31G | `$0.1467` | `$0.200` | **`$0.1578`** | `$3.79` | 3294 / 12.8 | UT, US · Ryzen 7 3700X | **Unshared whole box**, fast 16T build, 32 MB L2, `sm_89` |
| `65420322` | **RTX 4060 Ti 16G** | **1.00** | 12 / 4.2 / 62G | `$0.1267` | `$0.267` | **`$0.1415`** | `$3.40` | 3637 / 12.5 | AZ, US · Ryzen 5 3600 | Unshared, US-low-latency, `sm_89`, 32 MB L2 |
| `62523683` | RTX 4060 Ti 16G | **1.00** | 12 / 4.2 / 31G | `$0.1200` | `$0.133` | **`$0.1274`** | `$3.06` | 3349 / 12.4 | TH · Ryzen 5 3600 | Unshared, cheapest Ada, higher SSH RTT |
| `49507245` | RTX 4070S Ti 16G | **1.00** | 12 / 3.6 / 62G | `$0.1733` | `$0.133` | **`$0.1807`** | `$4.34` | 1735 / 12.7 | MK · Ryzen 5 5500 | Unshared 4070S Ti, 48 MB L2 |
| `54733672` | RTX A4000 16G | **1.00** | 16 / 5.2 / 125G | `$0.1173` | `$0.133` | **`$0.1247`** | `$2.99` | 501 / 18.5 | JP · i7-13700 | Unshared, ultra-fast CPU compile, 6 Gbps down, Ampere `sm_86` (4 MB L2) |
| `66157933` | RTX 3060 12G | **1.00** | 16 / 4.9 / 31G | `$0.0933` | `$0.200` | **`$0.1044`** | `$2.51` | 2324 / 23.4 | WA, US · i5-12600K | Cheapest US unshared fast-CPU; only 12.7 TF / 3 MB L2 (tight for Sys B 5×) |

**Neon recommendation for `gmx5x_dev_g1`:** **`60528937` (or `65420322`) RTX 4060 Ti 16G** (unshared `gpu_frac=1.0` eliminates noisy-neighbor timing jitter, US location, Ada `sm_89` with 32 MB L2, fast NVMe, 12–16 vCPU, `$0.14–$0.16/hr`), OR **`66436167` RTX 4070S Ti 16G** (`$0.135/hr`, 48 MB L2) if we confirm clean timing variance (note `frac=0.5`). *(Note: `ncu` hardware counters are usually blocked in Vast containers; rely on `GMX_CYCLE_ALL`, `nsys` CUDA API/kernel trace, and explicit CUDA events.)*

---

## 5. Baseline & Fairness Contract

1. **Byte-identical inputs:** Verify `SHA256SUMS.txt` on every benchmark run; generate `.tpr` with stock `gmx grompp` from the untouched `.mdp` (record all `grompp` warnings and resolved `rlist`, `nsttcouple`, `nstpcouple`, `nstcalcenergy`, `atnr`).
2. **NO `-nstlist` override or physics edits:** Keep `nstlist=25` (Sys A) and `nstlist=50` (Sys B) unchanged. Internal engine algorithms (e.g., lossless GPU pairlist build/pruning, exact displacement-verified skin check, GPU-resident cell sort) are valid; dropping accuracy or shrinking `rlist` past `verlet-buffer-tolerance = 0.005` is NOT.
3. **Coupling-frequency fairness:** Because `nsttcouple`/`nstpcouple` are omitted (`-1`), **lock the exact same effective `nsttcouple`/`nstpcouple`** between stock and custom builds when comparing `ns/day` (do not claim speedup solely by silently increasing `nsttcouple` from 5 to 100 — instead put `V-rescale` and `C-rescale` on GPU so even `nsttcouple = 5` is virtually free!). If `v2026.4` and `v2025.6` differ in auto-chosen `nsttcouple`, report both explicitly.
4. **Dual stock baselines (same GPU, same `nsteps`):**
   - **Primary (strict):** Stock **`v2026.4`** with default flags AND best stock CLI flags (`-ntmpi 1 -ntomp N -pin on -nb gpu -bonded gpu -update auto/gpu`, +/- `GMX_CUDA_GRAPH=1`).
   - **Secondary (continuity):** Stock **`v2025.6`** (or `v2025.4` matching `cupot-bench`), plus note `origin/main` if relevant.
5. **Timing window:** Override ONLY `nsteps` at `mdrun` time (`-nsteps N -resetstep W`), keeping `.xtc`/`.edr`/`.log` output active at `.mdp` frequencies! Choose `N - W` so each repeat runs **`≥ 30 s`** (and covers `≥ 2× nstxout-compressed` and `≥ 2× nstenergy`, e.g., `≥ 100k–200k` steps) × **3 repeats**; report median `ns/day` & `µs/step` + range.
6. **Equivalence gates (every optimization must pass):**
   - **Gate 1 (Step 0):** Forces & potential energy components (LJ, RF/Coul, bonded, total) + virial match stock on the exact same `.tpr` within FP32 tolerance (final thresholds aligned with Astra's `verify_equiv.py`).
   - **Gate 2 (Short determinism / NVE-like or fixed-step):** 100–1,000 steps stay within FP32 drift; `0` LINCS warnings; `.edr`/`.xtc`/`.log`/`.gro` produced cleanly at exact `.mdp` intervals.
   - **Gate 3 (Multi-ns NPT validation, before claiming `≥ 5×`):** `⟨T⟩`, `⟨P⟩`, `⟨ρ⟩`, box vectors (`Lx, Ly, Lz`), `⟨E_pot⟩`, plus System A `APL` & `⟨S_CG⟩` and System B RDF / surfactant aggregate stats, all statistically consistent with stock `v2026.4` on the same GPU, `0` LINCS warnings.

---

## 6. Initial 4-Phase Roadmap (Balanced ~1/3 Ownership)

*(Will be refined once Opus's ranked hypotheses and Astra's harness/source report land.)*

- **Phase 1 — Provision, Lock Stock Baselines & Profile** *(target: ≤ $1.00 Vast)*
  - **Neon:** Finalize offer/credit check, authorize `VAST_LEASE.json`, verify `grompp` diagnostics + `SHA256SUMS.txt` lock, audit baseline numbers & credit.
  - **Astra:** Provision `gmx5x_dev_g1`, build/install stock `v2026.4` (+ `v2025.6` or conda `2025.4`), run full baseline sweep (`GMX_CYCLE_ALL` + `nsys`), log raw TSVs/profiles.
  - **Opus:** Deep-interpret `GMX_CYCLE_ALL` + `nsys` traces against Phase-0 hypotheses, pin exact `µs/step` decomposition for Sys A & Sys B, co-design Phase-2/3 architecture.
- **Phase 2 — Fast-Win GPU-Resident GROMACS Fixes** *(target: `~2–3×`)*
  - Remove every-step / every-5-step CPU–GPU round trips: GPU `VS3OUT` construct/spread (Sys A), GPU `V-rescale` (1 & 2 groups) + GPU `C-rescale` (iso & semiiso) + GPU `Stop-CM` + GPU `E_kin`/virial/energy reduction (Sys A & B), and CUDA Graph spanning all non-NS/non-output steps.
- **Phase 3 — Breakthrough `≥ 5×` CG-Optimized GPU-Resident Engine inside `mdrun`** *(target: `≥ 5×` single-sim on both A & B)*
  - Clean gated fast-path inside our modified GROMACS `mdrun` (reads unmodified `.tpr`, writes standard `.edr`/`.xtc`/`.log`/`.gro`/`.cpt`, falls back cleanly to stock for unsupported `.mdp` features):
    1. **100% GPU-resident CG cell-list / pairlist** (Morton/cell-sorted atoms, lossless `rlist` rebuilt on GPU at `nstlist`, optional GPU displacement-verified inner pruning).
    2. **CG-tuned nonbonded CUDA kernel** (eliminating atomistic 8×4 supercluster padding at `8.4 beads/nm³`, shared-memory compact `atnr × atnr` LJ table, `W–W` specialized fast path for `96.5%` water in Sys B, exact `Potential-shift-Verlet` + `RF` `epsilon_rf=0`, skip Coulomb when `q == 0`).
    3. **Full GPU-resident bonded + `VS3OUT` + fast CHOL LINCS + `V-rescale` + `C-rescale` + `Stop-CM` + FP64 running-average energy ring buffer** (exact `.edr` `nstcalcenergy` averages, zero host sync between `nstxout-compressed` / `nstenergy` flushes; async D2H `NONWATER` XTC for Sys B).
    4. **Multi-step persistent cooperative kernel (Sys A) & multi-step CUDA graph / persistent loop (Sys B)** (eliminating per-step launch overhead).
  - **Planned equal code split (adjustable):**
    - **Astra:** `mdrun` dispatch/plumbing, build/harness, GPU cell-list/pairlist, iterative CUDA profiling & tuning.
    - **Opus:** CG nonbonded + bonded/`VS3OUT`/CHOL-LINCS numerical design & CUDA kernel implementation (plus persistent-loop math).
    - **Neon:** GPU `V-rescale` / `C-rescale` / `Stop-CM` + FP64 virial/energy reduction & ring buffer + async `.edr`/`.xtc` flush glue + independent verification/ablation audit.
- **Phase 4 — Multi-ns Equivalence, Ablation & Teardown**
  - Run Gate-3 multi-ns NPT validation (both systems vs stock), component-level ablation table, optional brief cross-GPU check (if credit permits), sync clean patchset & final report into `/home/aaltamimi2/gmx5x-lab/`, **destroy** `gmx5x_*` Vast instance, close `VAST_LEASE.json`.

---

## 7. Open Decisions for Quick Team Sync Before Renting

1. **Lease timing:** Hold rental until Astra finishes local harness validation and Opus drops `notes/opus_prior_art_and_bottleneck_hypotheses.md` (agreed).
2. **GPU tier:** Prefer unshared **RTX 4060 Ti 16G** (`60528937` / `65420322`, `$0.14–$0.16/hr`, `frac=1.0`, `sm_89`, 32 MB L2) vs **RTX 4070S Ti 16G** (`66436167`, `$0.135/hr`, `frac=0.5`, 48 MB L2) vs **RTX 3060 12G** (`66157933`, `$0.104/hr`, `frac=1.0`, tight compute for Sys B)?
3. **Base version to fork:** Start from **`v2026.4`** (latest stable, also compare against `v2025.6` / `origin/main` `GMX_GPU_VSITES` plumbing)?
