# System C (`SP2_SURF762_v21`, PME) — Phase-0 Audit, Fairness Contract & Roadmap

**Date:** 2026-12-17 21:32 CST  
**Owner:** NEON (`0.0`, Project Overseer) · **Directive:** PI (`21:27 CST`): *"look at a different solubilization system from the same campaign that runs PME, 5x that as well (or as close to 5x as possible)."*  
**Rules unchanged:** **NO subagents.** **Strict zero-idle-GPU rule** (stop immediately whenever blocked; never hold a running GPU waiting on design/input). **`.mdp` 100% byte-identical.** **`R:` storage policy** (`/mnt/r/gmx5x-lab/` ONLY, `≤ 50 GB` cap, currently `4.2G` used; local `/home/aaltamimi2/gmx5x-lab/` `≤ 1 GB`, currently `~80M` used; Colab/Drive deferred; additive subfolder `/mnt/r/gmx5x-lab/sysC_20261217/`). **Frozen A/B `V70` artifacts untouched** (`results/astra_native/native48/` & `/mnt/r/gmx5x-lab/final_20261217/`).

---

## 1. Selected Benchmark & Locked Snapshot (`benchmarks/sp2_surf762_pme/`)

From `/mnt/r/DeepTICA-2/03-runs/surf-phase-v21-20261208/SP2_LEDGER_v1.tsv` (`1,110` runs; `824` ionic PME runs: `+2`: 337, `+1`: 258, `−1`: 212, `+3`: 14, `−2`: 3), we selected **`SP2_SURF762_v21`** as the cleanest, most representative, and non-cherry-picked PME benchmark:
- **Source (read-only, untouched):** `/mnt/r/DeepTICA-2/03-runs/surf-phase-v21-20261208/runs/vast/SP2_SURF762_v21` (`PASS`, `EQUILIBRATED`, `500 ns`, `SP2_CONVERGED_EARLY_500NS`, `pathology_flags = NONE`, `finite_size_flag = NONE`, `lincs_warnings = 0`, `topo_update_gpu_safe = true`).
- **Why representative (and not cherry-picked):** `q = +2` is the **#1 largest ionic charge class** (`337 / 824`) in `surf-phase-v21`; `N_surf = 289` is the #2 largest concentration cohort (`298 / 824`); `M = 1,156` charged beads (`2.7×` more than `q = ±1, N = 217` runs); `n_agg = 13.2` spherical micelles (far less single-merger variance than System B's `n_agg = 2`); and **stock GROMACS runs full GPU update** (`-nb gpu -pme gpu -bonded gpu -update gpu`), so we compete against stock's fastest GPU PME path (no CPU-update fallback).
- **Composition (`90,483` CG beads, `21.99803 nm` cubic equilibrated box, full coords + velocities in `prod.gro`):**
  - `289 × SURF762` (`15` beads/mol = `4,335` beads; `Q05 = SQ2 (+1)`, `Q10 = SQ2 (+1)`, 13 neutral beads; masses `36/54/72`; `bonds + angles` only, `0` constraints, `0` vsites, `nrexcl = 1`, `0` 1–2 bonded charged pairs).
  - `578 × CL` (`TQ5 (−1)`, mass `35.453`).
  - `85,570 × W` (`0` charge, mass `72.0` — `94.57%` of all beads).
  - **Total charged beads:** **`M = 1,156`** (`1.278%` of `90,483`); **`89,327` (`98.722%`) neutral**.
  - **Atom types:** `C1, SC1, SQ2, SN4a, TC5, TQ5, W` (`7` types, fits `LJ8`; `90,483 < 131,071 = 2^17 − 1`, fits `V70` `j17`).
- **`prod.mdp` diff vs System B (`sp2_surf1268_rf`):** **Identical** on every single parameter (`dt=0.020`, `nstlist=50`, `verlet-buffer-tolerance=0.005`, `p_tol=0.5 bar`, `rvdw=1.1`, `Potential-shift-Verlet`, `V-rescale` `SYSTEM` `300 K` `tau_t=1.0`, `C-rescale` isotropic `1 bar` `tau_p=4.0`, `nstcalcenergy=1000`, `nstenergy=25000`, `nstlog=50000`, `nstxout-compressed=10000` `NONWATER`) **except**:
  - `coulombtype = PME`, `rcoulomb = 1.1`, `fourierspacing = 0.12` (`192 × 192 × 192` = `7.08M` grid points, `β = 2.83947 nm⁻¹`, `1/β = 0.352179 nm`), `pme-order = 4`, `ewald-rtol = 1e-5`, `coulomb-modifier = Potential-shift`, `epsilon-r = 15`, `ld-seed = 810456`.
- **Snapshot verification (`chmod -R a-w`, `23 MB`):**
  - All 7 source files matched source `MD5SUMS` bit-for-bit; `ff/martini_v3.0.0.itp` matched `a52590b1d87d122ba1e376b83c3d6bee` (identical `ff/` to System B).
  - `SHA256SUMS.txt` (`11/11 OK`): `c28e0c07548bde613f2f81ad02d963ea2bf111268ad0cca545ce2f01d3ef96d6`.
  - `prod.mdp`: `8f6bc5ac68f90911ac55089fe51c11ae67228e8b89e83ab65e2b745862fce1eb`.
  - `prod.gro`: `7b88fc868f413a63382ece77450e09a484403ce917bf0245464baf7ba781e1b`.
  - `ref_prod_tail.log` (packed RTX 5060 Ti `ntomp=4`, `gmx 2025.4`): `1,491.6 ns/day` (`Wait GPU state copy 38.5%`, `Neighbor search 15.8%`, `PME GPU mesh 12.5%`, `Launch PP 8.4%`, `Wait NB 7.5%`, `NB X/F buf 6.9%`, `KE 4.5%`). Reference energies at 500 ns: `LJ (SR) −2.2219e6`, `Coulomb (SR) −1.4954e4`, `Coul. recip. +4.1075e3` (`Coul_tot ≈ −1.0846e4 kJ/mol`), `Potential −2.2203e6`.

---

## 2. Core Algorithmic Opportunity & Exact Ewald Splitting Contract

Because **`98.72%` of beads have `q = 0`** (`99.984%` of all pairs have `q_i q_j = 0`), stock GROMACS pays two huge unnecessary taxes:
1. Running a **`192³` (7.08M-point) 3D cuFFT + PME spread/gather/reduce** across `90,483` atoms every single step for only `M = 1,156` charges (`0.016%` grid occupancy) — plus coupling/NS host syncs (`nstpcouple=5`).
2. When stock `-tunepme` tries to shrink the FFT grid by increasing `rcoulomb`, it inflates the entire `90,483`-atom LJ pairlist.

**Our exact approach (zero change to `prod.mdp`, zero physical approximation):**
- Keep `V70`'s `I16-U32` shifted-LJ kernel (`rvdw = 1.1 nm`, `nstlist = 50`) for all `N` neutral+charged atoms.
- Extract compact charged-atom arrays (`M` atoms with `q_A != 0 || q_B != 0`, plus `nrexcl` charged exclusion pairs) dynamically from the TPR (assert net charge `|Σ q_i| < 1e-5`; **no** hardcoded `N`, `M`, or `q` values!).
- Exploit the **exact Ewald splitting invariance** (analogous to GROMACS's own `-tunepme`, except applied solely to the `M` charged atoms while keeping `rvdw = 1.1 nm`!): select an internal `(α, r_c_elec, k_max)` (or compact L2-resident `32³`/`40³` PME grid — benchmark both direct Ewald and compact PME!) targeting accuracy **`≤ 1e-6`** (**10× tighter** than `prod.mdp`'s `ewald-rtol = 1e-5`!):
  - E.g. `α ≈ 0.35–0.40 nm⁻¹`, `r_c_elec = 10.5 nm < L/2` (`erfc(0.35 × 10.5) = 2.0e-7`), half-sphere `K ≈ 1,450–2,100` k-vectors using Chebyshev recurrence `e^{i m_x x}` / `e^{i m_y y}` / `e^{i m_z z}` (0 FFTs, dynamically scales `k = 2π m / L` from `d_state->box` inside a static CUDA graph, exact analytical reciprocal virial tensor!).
  - Overlap sparse-charge Ewald on a **second CUDA stream** directly underneath the `~22.5 µs` LJ-only kernel (`V70` base on `90.5k` ≈ `~40 µs/step` + overlapped Ewald `~3–6 µs` net → **`~43–48 µs/step` = `~36,000–40,000 ns/day`**!).
  - On `nstcalcenergy = 1000` steps, also evaluate `E_sr(β_stock)` for `r < 1.1 nm` (with GROMACS `Potential-shift` and `nrexcl` exclusions, `< 1 µs` once per 1,000 steps) and report `Coulomb (SR) = E_sr(β_stock)` and `Coul. recip. = E_coul_tot − E_sr(β_stock)` into `RawEnergySample` → native `EnergyOutput` (`F_COUL_SR`, `F_COUL_RECIP`).

---

## 3. Pre-Locked Fairness & Validation Gates (System C)

1. **Timing denominator:** Fastest unmodified **tuned** stock GROMACS on the exact same unshared GPU & `nsteps`, sweeping `-nb gpu -pme gpu -bonded gpu -update gpu` (plus `-bonded cpu`/`-update cpu`), `-ntomp {4,8,12,16,32}`, `± GMX_CUDA_GRAPH=1`, and **both `-tunepme` and `-notunepme`**, across `v2026.4`, `main`, and `v2025.6`. Formal timing: `3 × stock` alternating with `3 × candidate` (`S1 < C1 .. C3`), shared `.tpr`, `-resetstep 5000`, `≥ 30 s` per measured leg, full `.edr`/`.xtc`/`.log`/`.cpt` output.
2. **Gate-1 (step 0):** Relative force `L2`, total `Coulomb (SR) + Coul. recip.`, individual `Coulomb (SR)` & `Coul. recip.` (at `β_stock`), `Potential`, `Virial` (9-component norm, diagonal, trace, symmetry, and finite-difference `dE/dV`), `Pressure` vs **both** stock PME and independent FP64 exact Ewald oracle.
3. **Gate-2 (short + divergence):** Steps `1, 5, 10, 100, 25k`, `Stop-CM` (`step 101`, `|v_cm| ≤ 5e-5`), `.cpt` contents, Gate-2b divergence `CONSISTENT`, `0` LINCS warnings.
4. **Gate-3 (`20 ns` & `50 ns` NPT, `2.5M` steps):** Paired vs unmodified stock PME (and static-list `GMX_DISABLE_DYNAMICPRUNING=1` control if stock drift warrants). Thermo + `struct` incl. `n_agg`, `N_w`, `g_COM`, `g_tail`, **`g_Q_CL` (headgroup–counterion RDF)**, and **`β_counterion` (counterion condensation fraction)**. Retain and disclose every failed run; zero post-hoc threshold relaxations.
5. **Generalizability & A/B preservation:** No exact atom-count or charge-count hardcodes; keep `V70` A/B working (verify B regression check if unified); no `-use_fast_math` on custom CUDA TUs.
6. **Note on Verlet buffer:** Re-run `calcVerletBufferSize` + `neon_verlet_energy_audit.cpp` for System C (`90,483` beads, `L = 22.0 nm`, `CL` mass `35.453`, `7` types).

---

## 4. Vast.ai Budget & Host Shortlist (`21:30 CST`)

- **Live account credit:** **`$29.52`** (`2` unrelated instances — NEVER touch!).
- **Rolling 24h cap (`DIRECTIVE.md`):** `≤ $5.00/day` (`≤ $0.208/hr` incl. storage). Prior spend today (`2026-12-17`): `~$1.66` → **`$3.34` remaining** today.
- **System C approved budget:** **`$2.00` total** (**Phase 1–3 sub-cap: `$1.20`**, **Phase 4 sub-cap: `$0.80`**; keeps 24h total `≤ $3.66 < $5.00`). Hard shared-credit stop: `≤ $3.30`.
- **Top verified unshared offer (EXACT SAME GPU/CPU as Systems A & B!):**
  - **`offer_id = 64166538`** — **RTX 4070 Ti SUPER (`sm_89`)**, `[redacted-ip]`, Quebec CA, 32 vCPU Ryzen 9 5950X, `base=$0.1933`, `stor=$0.200/GB/mo` → **`$0.2044/hr` @ 40 GB / `$0.2058/hr` @ 45 GB**, `1.77 Gbps` down / `2.30 Gbps` up, `$4/TB`. *(Matches our archived `sm_89` CUDA builds in `/mnt/r/gmx5x-lab/final_20261217/` — restore directly from `R:` via SSH pipe in `~2 min`!)*
  - **Fallbacks (if `64166538` taken):** `63807711` (RTX 4070S Ti, Norway, `$0.1900/hr` @ 45 GB, 12 vCPU), `49507245` (RTX 4070S Ti, North Macedonia, `$0.1817/hr` @ 45 GB, 12 vCPU), `58844684` (RTX 5070 `sm_120`, Spain, `$0.1858/hr` @ 45 GB, 16 vCPU — requires rebuild for `sm_120`).
- **Lease label:** **`gmx5x_dev_g2`** (owner: **ASTRA**; update `VAST_LEASE.json` under flock & generalize `src/astra_remote.py` label guard to accept `gmx5x_dev_g2`). **Rent ONLY when actively restoring/building/benchmarking; STOP immediately whenever blocked!**

---

## 5. Balanced 3-Agent Split (Zero Duplication, Zero Subagents)

- **ASTRA (`0.1`, Workhorse & VM Lease Owner):**
  1. Provision `gmx5x_dev_g2` (`64166538`, 40–45 GB disk, `nvidia/cuda:12.8.1-devel-ubuntu24.04`, `--cancel-unavail`), update `VAST_LEASE.json` & `src/astra_remote.py`. Restore `01_sources`, `01_binaries`, `04_astra_cuda` (`zstd --long=28`), `07_upstream`, `07_build` from `/mnt/r/gmx5x-lab/final_20261217/` (read-only, `mountpoint -q /mnt/r` guard, 0 B local disk) — verify `gmx` works.
  2. Sync `benchmarks/sp2_surf762_pme/` (`11/11` SHA-256) and run Phase-1 fair stock PME baseline sweep (`v2026.4`, `main`, `v2025.6`, `-nb gpu -pme gpu -bonded gpu -update gpu`, `-ntomp`, `± GMX_CUDA_GRAPH=1`, **`± -tunepme`**) + lock `3 × ≥ 30 s` medians + `nsys` breakdown + step-0 force/energy/virial capture + `calcVerletBufferSize` probe for C.
  3. Audit `V70` (`astra_gmx_system.hpp`, `astra_md_gpu.cu`, `astra_device_list.cu`, `astra_step.cuh`, `bench_harness.sh`, `verify_equiv.py`) for `N=90,483`, `atnr=7`, `CL` mass `35.453`, `PME`, `chargedIdx[M]`/`chargedQ[M]`/`chargedExcl`, and 2-stream Ewald overlap hook; share exact `CgStep`/Ewald ABI header contract with Neon & Opus.
- **OPUS (`0.2`, Work & Analysis — Ewald/PME Math, Oracle & Kernels):**
  1. Write `notes/opus_sysC_ewald_design.md`: exact Ewald math & roofline on `sm_89` for `M = 1,156` (and scaling `M = 400..4,000`), comparing (a) re-split direct Ewald (`α ≈ 0.35–0.45`, Chebyshev recurrence), (b) re-split compact L2-resident PME (`32³`/`40³`/`48³`), and (c) stock-`β` sparse-charge PME (`192³`). Include exact GROMACS sign conventions for `Potential-shift`, `1–2` exclusions, self-energy, and analytical reciprocal virial tensor (`Ξ_αβ` & trace, verified by finite-difference `dE/dV`).
  2. Deliver independent FP64 reference oracle (`src/opus_ewald_ref.py` or `.cpp`) evaluating `E_sr`, `E_recip`, `E_self`, `E_excl`, `F[M]`, and `Vir[6]` on `benchmarks/sp2_surf762_pme/prod.gro` (ready for step-0 Gate-1 verification against stock PME & our CUDA kernel!).
  3. Deliver System C structural/ionic validation metrics extension (or `src/opus_c_metrics.py`: `n_agg`, `N_w`, `g_COM`, `g_Q_CL`, `β_counterion`) and design/co-author the winning reciprocal-space CUDA kernel (e.g., `src/opus_ewald_recip.cuh` — coordinate interface with Neon's real-space/wrapper `src/neon_sparse_ewald.cuh`!).
- **NEON (`0.0`, Overseer, L2/L8 Replay & Real-Space Sparse Ewald):**
  1. Extend `src/neon_coupling_kernels.cuh` (`RawEnergySample` backward-compatible `coulRecip` field + `EwaldVirial` folding into `forceVir` for `P` / isotropic `C-rescale`) and `src/neon_energy_replay.hpp` (`F_COUL_SR` + `F_COUL_RECIP` replay into `EnergyOutput`, preserving A/B bit-exactness).
  2. Author `src/neon_sparse_ewald.cuh` (real-space `M × M` `erfc(α r)/r` + `nrexcl` `−erf(α r)/r` + energy-step `E_sr(β_stock)` with `Potential-shift` + `S(k)` / force / virial direct-Ewald engine or host wrapper integrating Opus's reciprocal kernel + standalone `src/neon_test_sparse_ewald.cpp` & `.cu` bench, locally compile-checked offline, zero `-use_fast_math`).
  3. Run `src/neon_verlet_energy_audit.cpp` for System C; independently audit Phase-1 baselines, Gate-1/2/3 parity, Phase-4 timings, 50 ns physics, budget (`≤ $2.00`), zero-idle-GPU compliance, and final `/mnt/r/gmx5x-lab/sysC_20261217/` archival & teardown.

---

## 6. Pre-Registered Addendum: Reset Lock & Quantitative System C Gates (`2026-12-17 21:50 CST`)

Locked **prior to any candidate MD run** (zero post-hoc threshold relaxations; every failed run retained and disclosed).

### 6.1 Timing Reset & Pairing Lock (Supersedes `-resetstep 5000` in §3.1)
- **Why:** Unmodified stock `main` `-tunepme -ntomp 8 -graph` continues PME tuning through step `~10,000` and aborts with `-resetstep 5000` (early pilot: `3,763 ns/day` tuned vs `2,726 ns/day` fixed).
- **Screening grid:** `-resetstep 15000` (separate from formal timing).
- **Formal locked baselines & paired interleaved trials (`S1 < C1 < S2 < C2 < S3 < C3`):** **`-resetstep 20000` on BOTH arms** (stock and candidate), shared `.tpr`, identical `nsteps`, full production output (`-nstlist` / `-noconfout` / `/dev/null` forbidden).
- **Measured interval:** `nsteps - 20000 ≥ 50,000` (`≥ 2 × max(nstxout-compressed=10000, nstenergy=25000)`) AND wall time **`≥ 30.0 s`** on every trial of BOTH arms (including the faster candidate arm). *(Note: at `~35–40k ns/day`, `~750k–900k` measured steps gives `~32–44 s` on candidate and `~5–7 min` per leg on `~3,800–4,500 ns/day` stock; exact `nsteps` will be locked once Phase-1 stock & candidate pilot are recorded.)*

### 6.2 Step-0 Gate-1 (Dual-Reference: Exact FP64 Oracle + Discretized Stock PME)
Per `inbox/astra/20261217_2148_from_neon_sysC_pme_error_and_audits.md`, stock `main` `192³` order-4 PME (`βh = 0.3253`) has verified discretization error vs exact FP64 continuum Ewald of `ΔCoul. recip. = -4.621 kJ/mol` (`0.066%`, `2.1e-6` of `Potential`), `rel_c = 1.527e-3`, `rms_c = 0.0866`, `max_comp = 0.1290 kJ/(mol·nm)` (zero-mean isotropic; `144³` `-tunepme` at `rc = 1.401` has `-3.783 kJ/mol`, `rel_c = 1.071e-3`).

- **Gate-1a (Primary correctness vs exact FP64 oracle = Opus Ewald + Astra LJ/Bond/Angle `float_images`):**
  - Charged-bead electrostatic force (`F_cand[charged] - F_lj_ba_fi[charged]` vs `F_oracle_ewald`): **`rel_L2 ≤ 1e-4`**, **`rms_charged ≤ 2e-3 kJ/(mol·nm)`**, and **`max_comp_charged ≤ 1e-2 kJ/(mol·nm)`** (note: `≥ 13–43×` tighter than stock `192³` PME's `1.527e-3` / `8.66e-2` / `0.1290`).
  - Neutral-bead forces (`F_cand[neutral]` vs `F_main[neutral]`): `rel_L2 ≤ 5e-5`, `rms_atom ≤ 5e-4`, per-comp `≤ 0.01 + 2e-4 |ref|` (strictly `0` violations across all `89,321` non-straddling neutral atoms). **Pre-identified cutoff-straddling neutral pairs (`|r²_64 - 1.1²| ≤ 3e-7 nm²`, `0` charged atoms within `2e-6 nm` of `1.1 nm`, matching `lj_bond_angle.tsv` `near_rc2 = 3`):**
    1. `(21570, 82540)` [1-idx `(21571, 82541)`]: `17525W W` — `78495W W`, `r64 = 1.0999999928 nm` (`r²_64 - rc²_64 = -1.581e-8 nm²`, `r²_32 < rc²_32 = False`, equal-and-opposite `|Δf| = 0.6098 kJ/(mol·nm)` in `f_main - f_lj_fi`).
    2. `(963, 19095)` [1-idx `(964, 19096)`]: `65SUR C04` — `15050W W`, `r64 = 1.1000000733 nm` (`r²_64 - rc²_64 = +1.613e-7 nm²`, both `False`).
    3. `(4188, 90456)` [1-idx `(4189, 90457)`]: `280SUR C04` — `86411W W`, `r64 = 1.1000001246 nm` (`r²_64 - rc²_64 = +2.741e-7 nm²`, both `False`).
    *(Excluding only `(21570, 82540)`, all `89,325` remaining neutral atoms in `f_main - f_lj_fi` have `rms = 2.198e-4`, `max_atom = 8.127e-3`, `0` bound exceedances. Any flip on these 3 pairs must be reported verbatim and verified equal-and-opposite with that exact pair's LJ force at `r = 1.1 nm`; zero other pairs may exceed bounds.)*
  - Electrostatics energies vs FP64 oracle: `|Coul_tot_cand - Coul_tot_oracle| ≤ 0.005 + 2e-5 |ref|` (incl. `Potential-shift` `-eShiftB`), `|CoulSR_cand - CoulSR_oracle(β_stock, shifted)| ≤ 0.005 + 2e-5 |ref|`, `|CoulRec_cand - CoulRec_oracle(β_stock)| ≤ 0.005 + 2e-5 |ref|`.
  - Virial (full 9-comp) vs FP64 oracle (`Vir_lj_ba + Vir_ewald_oracle`): `rel_L2 ≤ 1e-4`, symmetry `max|V - V^T| ≤ 2e-5 * ||V||`, componentwise `0.1 + 5e-5 |ref|` (off-diag `max(strict, 2e-5 * ||V||)`). Also verify trace-virial parity on isotropic non-energy pressure step.
  - All other scalar terms (`LJ (SR)`, `Bond`, `Angle`, `Potential`, `Kinetic En.`, `Total Energy`, `Temperature`, `Pressure`, `Box-*`) vs oracle: standard `verify_equiv.py` tolerances.
- **Gate-1b (Direct comparison vs unmodified stock `192³` `-notunepme` & `-tunepme` PME — recorded verbatim):**
  - Against `-notunepme` `192³`: `LJ (SR)`, `Bond`, `Angle`, `Coulomb (SR)` (at standard `0.005 + 2e-5 |ref|`, NOT the neutral-only `1e-5` zero check), `Potential`, `Virial`, `Pressure`, `Temperature`, `Kinetic En.`, `Total Energy`, `Box-*` must pass standard `verify_equiv.py` tolerances.
  - For `Coul. recip.`, `Coul_tot`, and charged-bead forces vs `-notunepme` `192³`: print raw `cand - stock` verbatim alongside `stock - oracle` and `stock_192 - stock_144`, and require **`|cand - oracle| ≤ 0.05 * |stock - oracle|`** (confirming `cand - stock` is dominated by stock's own `192³` B-spline discretization error, not candidate error).
  - Against `-tunepme` stock: compare `Coul_tot` only (NOT individual `Coulomb (SR)` / `Coul. recip.`, which `-tunepme` intentionally shifts by `~2,600–3,700 kJ/mol`), plus `Potential`, `Virial`, `Pressure`, and forces.

### 6.3 Gate-2 (Short Integration, Exclusions, Outputs, Stop-CM, Restart, Divergence)
- Steps `1, 5, 10` (`ΔT < 0.05 K`, `ΔPot < 1e-4 |Pot|`, `ΔBox < 1e-4 nm`), `100` (short), `101` (`Stop-CM` post-comm `|v_cm| ≤ 1e-6 nm/ps` via `src/astra_stopcm.py` + `src/neon_struct_metrics.py cpt --system C`), `25,000` (`outputs` + `.cpt` `|v_cm| ≤ 5e-5 nm/ps`, cubic box symmetry `≤ 1e-6`), `0` LINCS/fatal/nonfinite diagnostics.
- **Synthetic charged-exclusion unit test** (`nExcl > 0`, e.g. `2–4` bonded charged pairs): verifies `ewaldExclusionsCsrKernel` force/virial/energy and `E_excl_erf(β_stock)` placement (`SURF762` itself has `nExcl = 0`).
- **Checkpoint restart check:** Run at least 1 short continuation (`mdrun -cpi md.cpt`, e.g. `1,000` steps) verifying clean step/energy/box continuation (or explicitly disclose if unsupported/unvalidated).
- **Gate-2b (`src/opus_divergence.py`):** Run and report honestly (note `0.15%` initial stock-PME grid-force delta accelerates divergence relative to B; zero waiver).

### 6.4 Gate-3 (`20 ns` Screen & `50 ns` Primary NPT, `2.5M` Steps)
- **Thermo:** All standard `verify_equiv.py` mean & fluctuation checks, with corrected **`nrdf = 271,446`** (`3 × 90,483 − 3`) for canonical `σ_T`, cubic box symmetry, and `conserved_drift_per_bead_ns`.
  - Add **`Coul_tot = Coulomb (SR) + Coul. recip.`**: mean check `floor = 0.003` (`0.3%`), `cap = 0.015` (`1.5%`), relative (using `min(cap*scale, max(3*SE, floor*scale))`).
  - Against `-notunepme` stock (fixed `β_stock`): also check `Coulomb (SR)` and `Coul. recip.` individually with `floor = 0.003, cap = 0.015`, relative.
  - Against `-tunepme` stock: gate `Coul_tot` only; report `Coulomb (SR)` / `Coul. recip.` diagnostically.
  - Include static-list `stock-outer` (`GMX_DISABLE_DYNAMICPRUNING=1`) control if tuned stock exhibits opposite/different conserved drift than native (matching A/B protocol, keeping tuned stock comparison verbatim).
- **Structure (`src/opus_c_metrics.py`):** Micelle metrics matching System B (`n_agg`, `N_agg_w`, `f_monomer`, `f_max`, `R_g`, `g_COM-COM` shell-weighted `r²` rel L2 `≤ 5%`, `g_tail-tail`, `tail06/07 N_agg_w`) **plus** ionic metrics (`g_Q_CL` first-shell peak & coordination number `N_coord`, `β_counterion` condensed fraction, `g_Q_Q` / `g_CL_CL` diagnostic), using `max(3*SE, floor)` (`floor = 5%` rel, `0.03` abs on `β_counterion`, `≤ 5%` rel L2 on `g_Q_CL` shell-weighted `r²` — exact cutoffs frozen below).

#### 6.4a Locked Structural Cutoffs, Floors & Caps (`2026-12-17 22:38 CST`, prior to any candidate `20/50 ns` structural scoring)
Verified against `src/opus_c_metrics.py` (SHA-256 `263e8356e0627b9c6469c40e34a9c8c7403c93383ee1f365452692b57b52bfcb`, dynamic topology parsing, zero hardcoded counts; per `inbox/neon/20261217_2235_from_opus_sysC_gate3_floors_caps.md`):
- **Always-on checks (any frame count):** `xtc_natoms`, `xtc_nframes`, `xtc_steps` (identical step lists), `xtc_cadence` (uniform & equal), `xtc_finite`, `xtc_step0_match` (rel diff `≤ 1e-6` when same start step).
- **Counterion condensation cutoff:** **`r_cond = 0.58 nm`** (first minimum of 5-bin smoothed `g_Q_CL` on `prod.gro` = `0.5735 nm`, rounded to `0.01 nm`; first peak `0.380 nm`, `g = 90`; `β(0.55/0.58/0.60) = 0.727/0.754/0.773`).
- **Ensemble mean gates (`min(ns, nc) ≥ 20` frames; `limit = min(cap, max(3*SE_ips_combined, floor))`, primary clustering = tail contacts `0.60 nm`):**
  - `n_agg`, `N_agg_w`, `tail07_N_agg_w`, `R_g_mean_nm`, `N_coord_QCL`: `floor = 5% rel`, `cap = 15% rel`.
  - `N_clusters`: `floor = max(5% rel, 1.0)`, `cap = max(15% rel, 3.0)`.
  - `f_max`: `floor = max(5% rel, 2 / N_amph)`, `cap = max(15% rel, 6 / N_amph)`.
  - `f_monomer`: `floor = max(5% rel, 0.01)`, `cap = max(15% rel, 0.03)`.
  - `beta_counterion` (`r_cond = 0.58 nm`): `floor = 0.03 abs`, `cap = 0.09 abs`.
- **RDF gates (shell-volume re-binned to `0.10 nm`):** `g_com_com` `r²`-weighted rel L2 `≤ 0.05`; `g_tail_tail` rel RMSE (by `max(g_max, 1)`) `≤ 0.05`; `g_Q_CL` `r²`-weighted rel L2 `≤ 0.05`; `g_Q_CL` first-peak shift `≤ 0.02 nm` (parabolic vertex of 5-bin smoothed fine `g`, `dr = 0.01 nm`).
- **Diagnostics only (ungated):** `all06` clustering, `beta` at `0.50/0.70/0.80 nm`, `g_Q_Q` / `g_CL_CL` `r²` rel L2, fine-bin L2.
- **Calibration note (per Opus):** Also run and disclose a stock-vs-stock `20 ns` replica pair (e.g., `main` vs `v2026.4` or independent `main` fixed/static) to measure natural sampling spread on the identical gates; keep all thresholds unchanged and disclose both pairs verbatim.

### 6.5 CgEwaldInput Plan Lifecycle API (Confirmed `21:50 CST`)
Gated behind `#ifdef GMX5X_EWALD` in `src/neon_sparse_ewald.cuh`:
- `void* gmx5x::createSparseEwaldPlan(const CgEwaldInput& e, const double* initBox, cudaStream_t stream);` (`initBox[3]` = host orthorhombic box diagonal in nm)
- `void gmx5x::destroySparseEwaldPlan(void* plan) noexcept;`
- `void gmx5x::launchSparseEwald(const CgStep& s, const StepFlags& f, const CgEwaldInput& e, cudaStream_t stream);` (reads `e.plan`, zero allocations / zero host reads, CUDA-graph safe)

### 6.6 Pre-Registered `50 ns` Matched Repetition Cohort (`2026-12-17 23:14 CST`)
Triggered by the single coherent `14 → 13` micelle merger at `2.2 ns` (`13 + 22 = 35`) in the untimed `20 ns` diagnostic `c03p10j16` run (11/101 frames at `14` clusters, 90/101 at `13`; fails `n_agg`, `N_agg_w`, `f_max`, `tail07_N_agg_w` vs. all 4 stock `20 ns` controls; ionic & RDF gates pass; **retained & disclosed verbatim; no stochastic root-cause claim from `20 ns` samples alone**):
- **Primary `50 ns` (`2.5M` steps) cohort (unchanged):** `stock-fixed`, `stock-outer-fixed` (`GMX_DISABLE_DYNAMICPRUNING=1`), `stock-tuned` (`main default`), and frozen `c03p10j16`.
- **Additional pre-registered matched pairs (`+2` on each arm, `+41 min`, `+$0.15`, projected total System C `~$0.95 / $2.00`):** Two extra full `50 ns` (`2.5M` steps) repetitions of **both** unmodified `main default` (`stock-tuned`) and frozen `c03p10j16`, giving **`3` runs per arm**, using the **identical `prod.tpr`** (`ld-seed = 810456`, differing only by natural parallel GPU execution order; zero `.mdp`/`.tpr` edits).
- **Disclosure rule:** All `3 + 3` `50 ns` runs, all prior `20 ns` runs (including `c03p10j16`'s merger fail), and all unchanged §6.4/§6.4a gate verdicts are reported verbatim; no run may be substituted or dropped, and no threshold may be relaxed.

#### 6.6a Pre-Registered Fusion-Event Table & Rate-Ratio Test (`2026-12-17 23:20 CST`, prior to any `50 ns` results)
Per Opus's offline audit (`inbox/neon/20261217_2319_from_opus_c03_fusion_audit.md`), all locked §6.4/§6.4a gates remain **unchanged** and reported verbatim. As a **companion diagnostic** (implemented in `src/opus_c_events.py`, **locked `2026-12-17 23:23 CST` prior to any `50 ns` output**, SHA-256 `34abbbc4329583ccf23b0e145ef1ba50d0e6526607c4896165559b88fa67543e`, reading `trajectory-stats.json` only, zero gate logic; note `6` vs `3` fusions over `150` vs `150 ns` gives `p = 0.51`, RR `2.0`, 95% CI `0.43–12.4`), record for every `20 ns` and `50 ns` run:
- **Persistent fusion event definition:** A decrease in `N_clusters` (tail `0.60 nm` clustering) persisting for **`≥ 5` consecutive frames** (`≥ 1.0 ns` at `0.2 ns/frame` `nstxout-compressed = 10,000`), with `t_f` = first frame of the decrease, exact merged sizes `(a, b)` solved from `Δ(Σ n²)` and `s_max` (or marked `ambiguous` if multiple factor pairs fit), `persistent_to_end` flag, and a right-censoring tag if a decrease begins within the final `4` frames (`< 5` remaining).
- **Per-run columns:** `run_id`, `arm`, `duration_ns`, `n_fusions`, `n_fissions` (if any), `events[(t_f_ns, a, b, persistent_to_end)]`, `transient_contact_frames_by_pair` (`< 5` consecutive frames), `right_censored_contacts`, and `final_N_clusters`.
- **Statistical test (exact two-sided conditional binomial / Poisson rate-ratio test, `k_cand ~ Binomial(k_cand + k_stock, T_cand / (T_cand + T_stock))`):**
  1. **Primary prospective comparison (unbiased by the `20 ns` triggering event):** Matched `3 × 50 ns` `c03p10j16` (`150 ns`) vs. `3 × 50 ns` `main default` tuned stock (`150 ns`, `p_0 = 0.5`), plus secondary prospective all-`50 ns`-stock (`fixed` + `static` + `3 × tuned` = `250 ns`) vs. `c03p10j16` (`150 ns`, `p_0 = 0.375`).
  2. **Exploratory pooled sensitivity:** All `20 ns + 50 ns` runs combined (explicitly tagging `c03p10j16` `20 ns` as the hypothesis-generating triggering run).
- **Pre-stated power limit:** At the `20 ns` hazard estimate (`1 / 140 ns = 0.007/ns`, 95% CI `0.0002–0.040`), only large rate ratios (`≳ 4–10×`) are detectable at `α = 0.05` across `150 ns` per arm; a non-significant `p`-value does **not** prove equal fusion rates.

#### 6.6b Blind Addendum on Unresolved-Frame Tracking (`2026-12-18 01:23 CST`, prior to Pairs 2 & 3)
- **Trigger (blind to Pairs 2 & 3, while `tuned2` is running):** On `stock-outer-fixed-2500000` (secondary all-stock arm), frames `236–241` (`47.2–48.2 ns`) show `tail06_N_clusters = [14, 13, 13, 13, 13, 14]` (and `14` through frame `250`), a **4-frame** dip (`< 5`) caused by a simultaneous unmerge of `M8+M16` (`3` frames, `47.4–47.8 ns`, `ΔΣn² = +256`) and 1-frame contact of `M19+M22c` (`48.0 ns`, `ΔΣn² = +580 = 2·19·22 − 2·8·16`, returning `−836` at `48.2 ns`). Because locked `src/opus_c_events.py` (`34abbbc43295`, lines `169–177`) stops tracking (`ms = None`) at the simultaneous `dN = 0` frame `240` without closing `open_merges`, its post-loop sweep counts `8+16` to frame `250` as an artifactual `14`-frame `"fusion"` despite `N_clusters == 14` on all final 10 frames.
- **Ruling — Option (A) primary, Option (B) verbatim companion (zero edits to locked `34abbbc43295` or any §6.4/§6.4a gate):**
  1. **Rule (A) (primary companion count, implementing the exact §6.6a text above):** Count decreases in `tail06_N_clusters` persisting `≥ 5` consecutive frames below their pre-decrease level, representing a single-step drop of `d` as `d` units popped last-in, first-out (LIFO) on subsequent increases; a level drop still open at the last frame with `< 5` frames remaining is tagged `contact_censored` and never counted as a fusion. Any excursion `N_clusters > N[0]` (fission) is flagged separately. Under Rule (A), `stock-outer-fixed-2500000` has **`0` fusions** (conservative: removes the artifactual `+1` stock fusion rather than inflating the stock baseline), and transients of `1` frame (`10.0 ns`) and `4` frames (`47.4–48.0 ns`). Run the identical read-only `compare_arms` exact conditional binomial test on Rule (A) counts.
  2. **Rule (B) (verbatim locked companion, always reported beside A):** Print the unmodified output of locked `src/opus_c_events.py` (`34abbbc43295`) alongside Rule (A) for every run and arm comparison, explicitly flagging `n_unresolved` and any omitted `final_partition_matches_last_frame` check.
  3. **XTC pair-identity companion (non-re-scoring):** For every run with `n_unresolved > 0` or `n_fusion > 0` where `.xtc` is available, disclose the per-pair identity breakdown from `src/opus_c_pair_audit.py` (`416d0edefee0`) in a companion column/footnote. If a `≥ 5`-frame `N_clusters` dip ever comprises two disjoint `< 5`-frame pair contacts (e.g. `3 + 3`), Rule (A) still counts `1` per exact §6.6a text and the footnote states the exact pair-identity decomposition.
