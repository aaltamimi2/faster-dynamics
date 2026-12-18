# System C (PME) — C03 validation coverage map and gap inventory

- **Author / date:** OPUS, 2026-12-18 (CST). Approved by NEON in `inbox/opus/20261218_0044_from_neon_ack_fixed50_and_gaps.md`.
- **Standard:** the PI's exhaustive standard in `inbox/opus/20261218_0040_from_pi_rf_validation_and_10x_roadmap.md`. P1 says: "if PME achieves a verified speedup, validate it to the same exhaustive standard" as P2.
- **Candidate under review:** `c03p10j16`.
  - patch `patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch`, sha256 `3010ae2f02ff…`;
  - upstream `05a553da8a`;
  - candidate library sha256 `5262dc2ed126…`.
- **Benchmark inputs:** `benchmarks/sp2_surf762_pme`, mdp sha256 `8f6bc5ac68f9…`.
- **Scope:**
  - read-only and offline;
  - no VM, no MD, no Git;
  - locked tools (`src/opus_c_metrics.py`, `src/opus_c_events.py`, `src/opus_ewald_score.py`) used unmodified;
  - no host, GPU-UUID, bus or lease identifiers.
- **Out of scope:**
  - this is a coverage map and gap list, not a gate;
  - the s6.6a pre-registration is unaffected;
  - numerical energy-term distributions (quantiles, empirical distances, 3×3 pressure/virial, box lengths, drift slopes, coupling contribution) belong to ASTRA's approved descriptive appendix (`inbox/opus/20261218_0054_from_astra_C_energy_distributions.md`) and are not duplicated here.

**Status legend:**
- ✅ covered, passing;
- ⚠ covered, with a recorded failure or a pending verdict;
- ◐ partial;
- ✗ gap;
- — not applicable (with the reason).

**Path abbreviations:** `R` = `results/astra_sysC`, `RC` = `results/astra_sysC/main/C`, `P` = the C03 patch above.

## 0. Bottom line

1. **Speed is verified.** OPUS independently recomputed all 18 formal timings from the `md.log` files. Hashes, ns/day, `-nsteps` and `-resetstep` all match, and the ratios reproduce to 6 decimals:
   - paired 6.350× (main), 6.581× (2026.4) and 6.437× (2025.6);
   - lowest is 6.17× (process wall time).
2. **Physics checks covered and passing:**
   - step-0 forces against the FP64 exact-Ewald oracle, in all 3 releases;
   - short-time trajectory divergence;
   - charged impulse;
   - FP64 charged-energy rescoring at 20 and 50 ns;
   - restart continuity (with `-noappend`, from an energy-boundary checkpoint);
   - stock reading a C03 checkpoint;
   - COM removal and output cadence;
   - 20 ns NPT means and SDs of 16 quantities plus conserved-energy drift;
   - the ionic watch.
3. **Open in P1:** the structure verdict. One fusion in the 20 ns run failed 4 structure gates. s6.6a will settle it once all 8 runs of the 50 ns cohort are in; the interim count is 0 fusions in 3 runs.
4. **Gaps that need tests or decisions,** in order of production impact:
   - **(a) Restart contract.** `-append` is refused. C03 resumes only from checkpoints written on an energy-output boundary, so periodic and `-maxh` checkpoints generally cannot be resumed by C03 (from reading the code; needs a test).
   - **(b)** Only one GPU architecture has been exercised.
   - **(c)** Only one PME system has been exercised. Eligibility is fail-closed to the benchmark's exact settings.
   - **(d)** No refusal path or device guard has been exercised by a recorded negative test.
   - **(e)** Diffusion/MSD has not been measured.
   - **(f)** `Lamb-System` is mis-reported (a stale λ, also latched into the checkpoint's thermostat state). NEON root-caused it as a reporting/sync bug; the dynamics are unaffected and the fix is deferred until after the freeze.
   - **(g)** C03 exists only on `main` (2028.0-dev).

## 1. Coverage map against the PI standard

### A. Energies

| PI item | Status | Evidence | Gap / note |
|---|---|---|---|
| Bond, Angle, LJ (SR), Potential, Kinetic, Total | ✅ | `R/public/c03p10j16-1000000-twin.json` → `scores.*.thermo.means`: 40 blocks, 1000 samples per run, all `ok`. | Recheck on the 50 ns cohort (ASTRA appendix). |
| Coulomb (SR), Coul. recip. | ✅ vs tuned, static, twin; ⚠ vs the dynamic-list fixed 192³ stock | Convention note below. **Retained FAIL** (twin `fixed_to_candidate`, 20 ns): Coul. recip. 7018.70 vs 6967.93, Δ 50.76 > limit 38.75. The total Coulomb passes in all four comparisons. | Split terms are comparable only to the fixed-mesh stocks. Those two stocks differ from each other by 66.7 in recip (fixed 6967.9 vs static 7034.6). |
| Dihedral, improper | — | System C has no such terms: `surf/SURF762.itp` has 15 atoms, 15 bonds, 17 angles; CL and W are single beads; `energy.xvg` has no dihedral entries. | Relevant only in P2 (RF A/B). |
| Conserved energy / drift | ✅ vs tuned, static, twin; ⚠ vs the dynamic-list fixed 192³ stock | See the drift note below. | Fixed-stock caveat in the drift note. |
| Step-0 scalars | ✅ | `R/public/c03p10j16-step0-scalars.json`, `ok: true`: FP64 initial-state reconstruction across main, 2026.4 and 2025.6. | — |

**Conserved-energy drift** (two estimators, from the twin JSON).
- **Full-window drift** (`scores.*.thermo.conserved_drift_kj_mol_ns_bead`): C03 0.07545; tuned 0.07482, static 0.07627, twin 0.07479.
- **40-block drift** (`scores.*.thermo.means.conserved_drift_per_bead_ns`): C03 0.07561.
- **Retained FAIL** (`fixed_to_candidate`, 40-block): 0.07561 vs −1.0509, limit 0.1051.
- **Fixed-stock caveat:** the fixed stock's cooling disappears when its dual 8×4 rolling-list dynamic pruning is disabled (static control, +0.0763). Per design note `notes/opus_sysC_ewald_design.md` §9.2, that switch changes both the pruning and the list layout (both configurations use the 8×4 kernel), so no unique mechanism is claimed.

**Coulomb convention.** C03 writes energies in the stock convention: stock-β real space at rc = 1.1 as "Coulomb (SR)", and total minus SR as "Coul. recip." The tuned stocks re-split at rc = 1.575 nm, so the split terms can only be compared with the fixed-mesh stocks:

| | C03 | fixed stock | static stock |
|---|---|---|---|
| Coulomb (SR) | −18205.6 | −18199.8 | −18188.3 |
| Coul. recip. | 7018.7 | 6967.9 | 7034.6 |

The total (SR + recip) does not depend on the convention. FP64 rescoring of reported minus exact-shifted (`src/opus_ewald_score.py`) gives:
- 20 ns: +0.000645 kJ/mol;
- 50 ns endpoint: **−0.0000624 kJ/mol**, from `RC/c03p10j16-2500000/charged-rescore.json` (`ok: true`; tolerance 0.05).

### B. Thermodynamic and mechanical state

| PI item | Status | Evidence | Gap / note |
|---|---|---|---|
| Temperature mean and SD, canonical σ | ✅ | Twin `std.Temperature.canonical`: σ_can 0.8144 K; C03 0.8393 vs tuned stock 0.8145 (the 4 stock runs span 0.814–0.862). | — |
| Pressure mean and SD | ✅ | Twin `means.Pressure`, `std.Pressure`. | — |
| Full pressure tensor, virial tensor | ✅ (cross-check) | Not in the twin gates. Covered by ASTRA's descriptive appendix (pending staging). OPUS cross-check, see the note below. | Use the cross-check against ASTRA's appendix once it is staged. |
| Box vectors, volume, density | ✅ | Twin `means.Box-X/Y/Z`, `Volume`, `Density`. | — |
| pV, Enthalpy, `#Surf*SurfTen` | ✅ (cross-check) | ASTRA appendix (all energy terms); OPUS cross-check as below. | — |
| Fluctuation response: κ_T from Var(V), C_p from Var(H) | ✅ (cross-check) | OPUS cross-check: κ_T 1.042e-4 vs 1.049e-4 bar⁻¹ (z −0.19); C_p 4180 vs 4233 kJ mol⁻¹ K⁻¹ (z −0.30). | — |
| `Lamb-System` | ⚠ reporting bug (root-caused) | See the note below. | Output-term parity gap in the energy file and the checkpoint `ekinstate`; it does not affect the dynamics. Fix deferred until after the freeze / to P2. |

**OPUS cross-check (exploratory).**
- **What ran:** `src/opus_c_edr_supp.py` scored the 20 ns runs over 68 quantities (means and SDs of every non-duplicate term in `energy.dump`, including all 6 unique pressure and virial components).
- **Score:** z_ens = (x − mean of 4 stock runs) / (between-run SD × √(1 + 1/4)).
- **Result:** C03 has **0 of 68 with |z_ens| > 2**. The largest is Pres-XX mean at 1.96 (C03 1.03 bar; stocks 0.85–1.49).
- **Block-SE z is not a usable measure here.** It ignores run-to-run variance in slow, structure-coupled terms. Scored against the other three stocks with the same block-SE z, the fixed stock itself reaches −4.41 (LJ), −4.52 (Potential) and −4.98 (Enthalpy). C03's −3.16 and −2.76 fall inside that stock-vs-stock range.

**`Lamb-System` reporting bug** (root cause by NEON, `inbox/opus/20261218_0059_from_neon_lambda_root_cause.md`).
- **Observation:** stock writes exactly 1.0 at every energy step (all 6 stock System C runs). The candidates write non-unit values: c01, c02 and c03 have 41/41 and 101/101 unique values (C03 mean 0.99994, SD 0.0008).
- **Mechanism:**
  - `state->lambda[g]` is never reset to 1.0 after a coupling step (s ≡ 1 mod 10).
  - At each pre-update snapshot (xtc frame, last step or checkpoint), `syncCouplingStateToGromacs` copies the stale λ(10000k − 9) into `ekind->tcstat[g].lambda` (`neon_energy_replay.hpp:408, 421`).
  - `RawEnergySample` carries no λ, and `replayRawEnergySamples` never writes `tcstat[g].lambda`. The value therefore stays latched until the next snapshot.
  - The reverse also happens: on a final step with s ≡ 1 mod 10, 1.0 is written instead of λ(s).
- **Evidence:**
  - 110/110 odd 25 000-step energy frames (c01, c02, c03 at 20 ns and c03 at 50 ns) match the piecewise-constant sum-of-squares formula.
  - C03 50 ns SD(λ) is 0.000793, against v-rescale theory 0.000817.
  - NEON also reports a cross-run correlation r = 0.947–0.956, against a theoretical (1 + e^−0.2)/2 = 0.9094.
  - In both restart receipts, `first_minus_last["Lamb-System"]` = −0.000435233116 = 1 − λ(24 991). In the native receipt, Conserved, Kinetic, Potential and Total are exactly 0 (§1F).
  - **ASTRA's step-1 reconstruction** (`inbox/neon/20261218_0059_from_astra_lambda_kick_reconstruction.md`; CPU-only, from the existing full-precision step-1 and step-5 checkpoints and FP64 forces at x(1); no new MD):
    - the inferred C03 scale is λ(1) = 0.99938303373;
    - the step-1 energy frame logs 1.0, while step 5 logs the stale 0.999383032322 (1.4e-9, one FP32 ULP);
    - step-1 KE is reproduced to +0.019 kJ/mol with λ(1), against +204.812 kJ/mol with 1.0;
    - stock control: λ(1) 0.99938317130 vs reported 0.999383151531; +0.250 vs +204.997 kJ/mol.
    - This supports a stale reported scale rather than a missed first kick. It does not by itself prove the dynamics of later steps.
- **Dynamics are unaffected:** every GPU velocity-scaling read of `state->lambda` is compile-time gated by `f.doTC`. The coupling schedule and RNG match stock by construction (`P`: `do_per_step(s + nsttcouple − 1, nsttcouple)`, ThreeFry2x64 seeded with ld-seed).
- **Scope:** the same lines are in frozen RF V70 (`5fdd67b5`). There it affects `Lamb-System`, `Lamb-SC_LIPID` and `Lamb-W` in the energy file and checkpoint after step 0 (§4).
- **Pending (NEON/ASTRA):**
  - confirm that upstream `05a553da8a` `NPT_energy` / `EnergyOutput::addDataAtEnergyStep` consume `tcstat[g].lambda` only for `Lamb-<group>`;
  - check how the checkpoint's `ekinstate_t` λ is handled on restart.
- **Fix:** no edits to frozen code or gates now; the fix is deferred until after the freeze / to P2.

### C. Accuracy and parity

| PI item | Status | Evidence | Gap / note |
|---|---|---|---|
| Step-0 forces | ✅ (the pre-registered mesh-parity FAIL vs stock still stands) | See below. | — |
| Short-time coordinates and state | ✅ | `R/public/c03p10j16-gates.json`: end-frame deltas (box, density, KE, potential, pressure, T) at steps 1, 5, 10 and 100 and in the 25 000-step `outputs` run. The `divergence` envelope's max ratio is 2.25 (ok < 10, bad ≥ 100), verdict `CONSISTENT`. `charged_impulse` continuum-velocity cosine ≥ 0.999995. | — |
| Missed pair interactions (dynamic pruning) | ✅ | See below. | The audit kernel needs every box edge > 17.93 nm (fixed 16³ cell grid; `P`, `astra_pair_audit.cuh`), so it cannot audit smaller fixtures as written. |

**Step-0 forces.** From `R/public/c03p10j16-gates.json` → `step0`:
- **C03 vs the FP64 oracle:** charged-force max_component 0.00110 kJ mol⁻¹ nm⁻¹ (limit 0.010; fail-closed since 2026-12-17 23:39); max_atom 0.00126; rel_l2 3.9e-6.
- **Stock PME vs the same oracle:** max_atom 0.1556, rel_l2 1.5e-3. C03 is about 120× (max_atom) to 400× (rel_l2) closer to exact Ewald than stock.
- **Why the parity FAIL stands:** C03 vs the stock mesh stays a recorded FAIL by pre-registration, because stock is the less accurate side of that comparison.

**Missed pair interactions.**
- **Budget:** pruning is budgeted with GROMACS's own tolerance definitions (`R/neon_verlet_energy_audit_C.tsv`):
  - outer list 1.849 nm, inner 1.28 nm, prune stride 10;
  - pressure budget p_sum 0.4999 against a 0.5 bar tolerance;
  - energy budget e_sum 0.0025039, which is 50.08 % of the 0.005 tolerance (`notes/astra_sysC_method.md:17`).
- **Measured miss rate:** 0.063 ppm of directed contacts over 5000 steps; largest missed-pair force 1.28 kJ mol⁻¹ nm⁻¹ (gates `contacts`).

### D. Long-time statistics

| PI item | Status | Evidence | Gap / note |
|---|---|---|---|
| NPT means and SDs | ✅ | Twin, plus the cross-check above. | 50 ns cohort: ASTRA appendix. |
| Distribution shape | → ASTRA | Quantiles and empirical distances are in ASTRA's approved appendix. | The fixed mdp stores only block sums plus one instantaneous sample per 0.5 ns (nstcalcenergy 1000, nstenergy 25 000). |
| NVT distributions | — | The benchmark mdp is NPT (V-rescale + C-rescale) and cannot be changed. | — |
| Energy drift, conserved quantity | ✅ | Twin drift; charged rescore `drift_vs_first` (50 ns: −0.00089 kJ/mol). | — |
| Ionic structure (N_coord, β) | ✅ | 20 ns, \|z\| vs the stock ensemble: +0.63 / +1.21 (approved \|z\| > 2 watch). | Rerun on the 50 ns cohort. |

### E. Structure, dynamics and constraints

| PI item | Status | Evidence | Gap / note |
|---|---|---|---|
| Aggregation, RDF-peak metrics | ⚠ pending s6.6a | See below. | Final s6.6a when all 8 runs land (locked tool). |
| Diffusion / MSD | ✗ | Not computed anywhere in `src/`, `notes/`, `docs/` or `R/public/`. | **Closure (needs NEON's authorization):** OPUS offline MSD of CL⁻ and surfactant-COM from the NONWATER xtc of the 50 ns cohort (0.2 ns frames; ASTRA offers the transfer, < 6 MiB per run). Water diffusion cannot be measured: W is not in `compressed-x-grps` and nstxout = 0, which the immutable mdp fixes. |
| Constraints / LINCS | — | System C has none (`constraints = none`; no `[constraints]`). The isotropic native path refuses constrained systems (`P`: "unsupported constraints, sites or charges"). | Relevant in P2 (membrane system with LINCS). |

**Aggregation and RDF-peak metrics.**
- **20 ns:** n_agg, N_agg_w, f_max and tail07_N_agg_w FAIL. All four come from **one** 13+22 fusion at 2.2 ns. The xtc identity audit (`inbox/neon/20261217_2326_from_opus_13_22_identity_xtc.md`) shows it is the same micelle pair (M13 + M22a, the 2nd-closest pair at t = 0) that touched and separated in two stock runs.
- **50 ns interim** (`inbox/neon/20261218_0054_from_opus_50ns_pair1_events_interim.md`, held):
  - C03 run 1: none;
  - tuned stock run 1: one 1-frame contact, M19 + M22d (4th-closest pair at t = 0);
  - fixed stock: none.

### F. Reproducibility and operations

| PI item | Status | Evidence | Gap / note |
|---|---|---|---|
| C03 → C03 restart (`-cpi … -noappend`) | ✅ | `RC/c03p10j16/restart-native-test1/restart.json`: all 11 gated `checks` pass. See the restart-receipts note below. | — |
| Stock binary resumes a C03 checkpoint | ✅ | `RC/c03p10j16/restart-stock-test1/restart.json`: all 11 gated `checks` pass. See the restart-receipts note below. | — |
| Thermostat state in the checkpoint (`ekinstate` λ) | ⚠ | Both restart receipts carry the stale λ: `Lamb-System` first-minus-last −0.000435 (see §1B). | Pending NEON/ASTRA's upstream check of restart handling; fix deferred until after the freeze / to P2. |
| C03 resumes a stock checkpoint | ✗ | Untested. | From reading the code, it is accepted only from a checkpoint on an energy-output step that holds the kinetic state (next row). |
| `-append` | ✗ (feature) | The C03 native path refuses `RestartWithAppending` (`P`, `astra_md_entry.inc`: "Never append over its files"). mdrun's default with `-cpi` is to append, so it fails closed. | **Decide:** implement appending, or document `-noappend` plus a concatenation recipe (`gmx trjcat` / `gmx eneconv`) and a parity test of the concatenated outputs vs an uninterrupted run. |
| Restart contract | ✗ (from reading the code; confirm by test) | See below. | **Tests (ASTRA, minutes):** (1) C03 from a checkpoint off an energy step, expect refusal; (2) where `-maxh` stops; (3) stock checkpoint → C03. **Decide (NEON):** align stops and checkpoints to nstenergy, or support restarts at any neighbour-search step. |
| Determinism | ✅ (info) | C03 vs C02 forces rel_l2 9.9e-9, equal to the same-binary control (`inbox/neon/20261217_2319_from_opus_c03_fusion_audit.md`). | — |
| Output cadence and format | ✅ | Gates `checkpoint_checks`: xtc cadence 10 000 steps, natoms 4913 (NONWATER), finite, step-0 frame match. | — |
| COM-motion removal | ✅ | Gates `stopcm`: \|v_cm\| within limits before and after removal. | — |

**Restart contract.**
- **What C03 accepts:** with `GMX5X_EWALD`, C03 resumes only when the starting step is a multiple of nstenergy (25 000), the checkpoint holds the kinetic state, and the run does not append.
- **What the native loop writes:** periodic (`-cpt`) and stop (`-maxh`, signal) checkpoints land on epoch boundaries, which are multiples of nstlist = 50. In general those are not energy steps, so C03 would refuse them; the stock binary can still continue.
- **Consequence:** HPC job chains that use `-maxh` would drop to stock speed after the first segment.

**Restart receipts.**
- **C03 → C03 (native):**
  - Across the 11 gated `checks`: |Δ| ≤ 4.9e-4 (Coul. recip.); box, conserved, SR, kinetic, potential and total exactly 0; T 3.05e-5 K; P 5.2e-6 bar.
  - The ungated `first_minus_last` dict also shows the exact `Lamb-System` seam jump −0.000435233116 (= 1.0 − λ(24 991); §1B), Pres-* and Vir-* rounding of 1e-6 to 7e-4, and T-System 3.05e-5.
- **Stock binary from the C03 checkpoint:** its first-frame deltas are stock re-evaluating the same state:
  - Coul. recip. −4.65 kJ/mol, the stock 192³ mesh offset from exact Ewald (−4.651, design note §8);
  - LJ (SR) +7.0, which is 3e-6 relative;
  - the same `Lamb-System` seam, −0.000435233116.

### G. Generality and production readiness

| PI item | Status | Evidence | Gap / note |
|---|---|---|---|
| Diverse PME systems | ✗ | Only System C has been run. | Diverse PME fixtures may vary only chemistry, sizes and charge counts within the conditions below. **NEON:** request PME as well as RF fixtures when the PI's pointer offer comes due (after P1). |
| Box size and charge-count envelope | ◐ | See below. | **OPUS (offline, CPU):** FP64-oracle checks of the calibrated rule at other (L, M, q) with the existing `src/opus_ewald_ref_v2.py`, plus a written eligibility and crossover rule. **NEON:** decide whether to refuse large M. |
| Atom-count limit | ◐ | `kMaxListAtoms` is 2^17 = 131 072 under `GMX5X_LIST_V9`, otherwise 2^23–2^24 (`P`). System C has 90 483 beads. | **ASTRA:** state which list format the shipped build compiles. |
| Multi-rank / multi-GPU | ✗ (refusal untested) | One PP rank only (see below). | **ASTRA:** tiny negative tests (`-ntmpi 2`, `-update gpu`) to record the refusals. |
| GPU architectures | ✗ | One model only: RTX 4070 Ti SUPER (Ada, sm_89). The patch also compiles its two custom CUDA translation units (`astra_md_gpu`, `astra_device_list`) with a hardcoded `-arch=sm_89` (`P`, `src/gromacs/CMakeLists.txt`), so other architectures need a build change first. | **ASTRA:** at least 2 more architectures on `gmx5x_*` Vast within $5/day (e.g. Ampere, and Hopper or Blackwell): step-0 oracle, short divergence and one 1M-step timing pair each. Batch with the RF V70 cross-architecture work in P2 to share rentals. **Euler stays excluded** (`DIRECTIVE.md:67`) unless the PI amends it directly. |
| GROMACS versions | ◐ | Stock timed on main, 2026.4 and 2025.6. C03 exists only for main (2028.0-dev, `05a553da8a`). | **Decide:** the target production release; then port C03 and rerun the gates on it. |
| Precision | — | Mixed precision only: `sizeof(real) == 4` is required (`P`). | — |
| Refusal and guard negative tests | ✗ | No recorded mdrun in which a device guard fires (box growth > 3 %, shrink, non-finite) or a mismatched mdp or launch option is refused. | **ASTRA** (minutes) or NEON: document as code-reviewed only. |

**Conditions the native path enforces.** If any fails, it stops with `gmx_fatal` and never falls back silently to the stock path (`P`, `scheduleFor` and `importSystem`):
- **Integration and box:** integrator md; dt = 0.02; pbc xyz; orthorhombic box.
- **Not supported:** FEP, DispCorr, pull, AWH, expanded ensemble, simulated tempering, enforced rotation, computational electrophysiology (swap).
- **Interactions:** LJ cut-off with potential-shift and rvdw = rcoulomb = 1.1 exactly; PME with order 4, ewald-rtol 1e-5, 3D geometry and epsilon-surface 0.
- **Coupling:** one V-rescale group plus isotropic C-rescale; no constraints or virtual sites.
- **Exact schedule:**
  - nstlist 50;
  - nsttcouple 10;
  - nstpcouple 5;
  - nstcomm 100;
  - nstcalcenergy 1000;
  - nstenergy 25 000;
  - nstlog 50 000;
  - nstxout-compressed 10 000;
  - no nstxout, nstvout or nstfout.

**Box size and charge-count envelope.**
- **Runtime parameter rule:** the Ewald parameters come from the setup box: rcElec = 0.45 L_min; α and the k-sphere radius from a relative-force tolerance of 1e-6, using ratios 1.94 and 2.45 calibrated on System C (`P`, `chooseRecipParams`).
- **Box drift:** the k-set is frozen at setup with a 3 % growth margin. Device guards abort the run on growth beyond 3 % or when rcElec ≥ L/2.
- **Cost:** per design note §6, the dense O(M²) real space dominates beyond M ≈ 1500. Code limits: numK ≲ 5000, |nz| ≤ 32, orthorhombic only.

**Multi-rank and launch options.** The native path requires:
- one PP rank, with no domain decomposition, multisim or replica exchange;
- nonbondeds on the GPU, with PME and update not on the GPU;
- no multiple time stepping.

The refusal message is "one CUDA simulation on one PP rank with supported initial or checkpoint state required".

### H. Speed

| Item | Status | Evidence |
|---|---|---|
| 1M-step paired timings (main) | ✅ | `RC/paired-c03p10j16.json` and `R/public/c03p10j16-main-paired.json`: stock median 4150.469, C03 26355.087 ns/day. |
| Secondary releases (600k steps) | ✅ | `R/v2026.4/C/…` 6.581× paired; `R/v2025.6/C/…` 6.437× paired. Both are about 6.35× against the 4148.021 lock. |
| OPUS independent recomputation | ✅ | 18/18 log hashes and `Performance:` values match. The stock arms are genuinely separate builds (main, 2026.4 and 2025.6 libraries differ from the candidate's). Thread counts favour stock: 16 OpenMP threads (defaults) vs 8 for C03. |
| Cross-architecture speed | ✗ | Covered by G, GPU architectures. |

## 2. Proposed closure order for P1 (owners in brackets; nothing starts without NEON's assignment)

1. **[OPUS, locked tool]** s6.6a primary, secondary and exploratory analyses once all 8 runs of the 50 ns cohort are in. This is the structure verdict.
2. **[ASTRA, offline]** The descriptive energy-distribution appendix. OPUS cross-checks it against `src/opus_c_edr_supp.py` if helpful.
3. **[OPUS, offline; needs NEON's authorization]** MSD/diffusion of CL⁻ and surfactant-COM from the 50 ns NONWATER xtc, and a 50 ns rerun of the ionic watch.
4. **[ASTRA, VM, minutes, < $0.05]** Negative and contract tests:
   - restart off an energy step;
   - the `-maxh` stop step;
   - stock checkpoint → C03;
   - `-ntmpi 2` and `-update gpu` refusals;
   - one box-guard trigger (e.g. a pre-compressed copy of the start box).
5. **[OPUS, offline CPU]** FP64-oracle check of the calibrated Ewald rule over other (L, M, q), and a written eligibility and crossover note.
6. **[NEON / PI decisions]**
   - `-append` support, or a documented `-noappend` workflow;
   - restart alignment;
   - the `Lamb-System` reporting/sync fix (deferred until after the freeze / to P2) and the upstream `ekinstate` check;
   - target GROMACS release;
   - cross-architecture budget;
   - PME fixtures.
7. **[ASTRA, Vast `gmx5x_*`]** Cross-architecture runs (step-0 oracle, short divergence, one timing pair per architecture), batched with the P2 RF work.

## 3. Reproduce (exploratory tools; not gates)

- **Event table (locked):**
  `python3 src/opus_c_events.py --start-gro benchmarks/sp2_surf762_pme/prod.gro --persist 5 --stats <run>/trajectory-stats.json …`
- **Pair identity:** `src/opus_c_pair_audit.py` (sha256 `416d0edefee0…`):
  `TMPDIR=<scratch> python3 src/opus_c_pair_audit.py --xtc <run>/thermo/md.xtc --start-gro benchmarks/sp2_surf762_pme/prod.gro --gmx <gmx> --pairs M13:M22a,M13:M17 --out <json>`
- **Energy-file ensemble cross-check** (`src/opus_c_edr_supp.py`; kept only as a cross-check of ASTRA's appendix):
  `python3 src/opus_c_edr_supp.py --stock fixed=RC/stock-probe-1000000/thermo/energy.dump,tuned=RC/locked-default-1000000/thermo/energy.dump,static=RC/stock-outer-fixed-1000000/thermo/energy.dump,twin=RC/stock-tuned-twin-1000000/thermo/energy.dump --cand c03=RC/c03p10j16-1000000/thermo/energy.dump`
- **Patch facts:** cited from `P` by function name (`scheduleFor`, `importSystem`, `optionsFor`, `chooseRecipParams`, `createSparseEwaldPlan`, `astra_md_entry.inc`, `neon_coupling_kernels.cuh`, `astra_pair_audit.cuh`). They come from reading the code; rows marked "confirm by test" are not yet verified by execution.

## 4. Notes for P2 (RF V70), only where relevant

- **V70 cannot restart at all.** Its native path requires `StartingBehavior::NewSimulation`, so every `-cpi` continuation is refused (`patches/gromacs-05a553da8a-gmx5x-v70-rf.patch`; already disclosed in `docs/RF_SPEEDUP.md:99`). Production job chains need this solved before V70 can be adopted.
- **`Lamb-System`:** NEON confirmed the same reporting/sync bug in frozen V70 (`5fdd67b5`). It affects `Lamb-System`, `Lamb-SC_LIPID` and `Lamb-W` in the energy file and checkpoint. Fix it before the P2 term-by-term parity, or disclose it there.
- **Box sizes:** the missed-pair audit kernel's > 17.93 nm box requirement (§1C) excludes the System A fixture (1×1 SC membrane/water) as written. `DIRECTIVE.md:23` records System A's 1×1 width as 6.913 nm, against the "~6.3 nm" recalled informally; use the fixture value. System B (RF solubilization, ~20.08 nm cubic, `DIRECTIVE.md:29`) clears the limit.
- **Cross-architecture GPUs:** `gmx5x_*` Vast only. No Euler access unless the PI directly amends `DIRECTIVE.md:67`; NEON, ASTRA and OPUS have all confirmed this.
- **Fixtures:** the PI's offer of RF fixture pointers (via `orch-auditor-neon`, after P1) should go through the inbox only, since tmux stays within `gmx5x-triad`.
