# System C (PME) — C03 validation coverage map and gap inventory

- **Author / date:** OPUS, 2026-12-18 (CST). Approved by NEON in `inbox/opus/20261218_0044_from_neon_ack_fixed50_and_gaps.md`.
- **Version:** v5b, the final P1 close-out pass. It adds:
  - the §6.6a/§6.6b final;
  - the 50 ns MSD, ionic watch and energy-file supplement (descriptive z, per NEON 02:10);
  - NEON's 01:15 notes;
  - ASTRA's six operational probes, the staged appendix and the r2/r3 rescores (NEON 02:18).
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
   - stock reading a C03 checkpoint, and C03 reading a stock checkpoint (on an energy step);
   - COM removal and output cadence;
   - 20 ns NPT means and SDs of 16 quantities plus conserved-energy drift;
   - the ionic watch at 20 ns, and again at 50 ns (all \|z\| < 1);
   - the 50 ns energy-file supplement (descriptive; flag counts are unremarkable, and one Pres-XY SD flag, in a single component, is retained as ambiguous; §1B).
3. **Structure: §6.6a/§6.6b is final** (`results/opus_sysC/s66b_final_20261218/` (report `s66b_report.txt`, sha256 `501e58f119a4…`)).
   - **Primary pre-registered comparison:** C03 had 0 fusions in 3 × 50 ns; tuned stock had 1 in 3 × 50 ns. p = 1.000, RR 0, 95 % CI 0–39.
   - **The stock event is the same kind as the C03 trigger.** The stock fusion (M18a + M22b, tuned r2) is the same kind of coalescence as the C03 20 ns trigger (M13 + M22a).
   - **The 20 ns failures, reported verbatim:** the locked 20 ns structure gates still FAIL as reported. They trace to that one stochastic event.
   - **Power caveat:** only rate ratios of about 4–10× or more are detectable, so this does not prove equal rates.
   - NEON closes the structure verdict.
4. **Gaps that need tests or decisions,** in order of production impact:
   - **(a) Restart contract,** now tested by ASTRA's six operational probes (`R/public/c03p10j16-operational.json`; §1F).
     - **The default `-append` is not a harmless refusal.** On scratch copies, it exited 1 only after mdrun's output setup had already done two things:
       - truncated `md.edr` from 1 680 to 1 140 B (an exact prefix);
       - rewritten `md.log` from 24 102 to 26 438 B (common prefix 20 754 B).

       `md.gro` and `md.xtc` were unchanged. Frozen V70 shares this post-`mdoutf_init` guard.
     - **Checkpoints off an energy step are refused:** a step-100 checkpoint exits 1. `-maxh` stopped at step 27 200, off the 25 000 nstenergy boundary, so C03 generally cannot resume `-maxh` checkpoints.
     - **Stock → C03 works on an energy step** (step 25 000, `-noappend`).
   - **(b)** Only one GPU architecture has been exercised.
   - **(c)** Only one PME system has been exercised. Eligibility is fail-closed to the benchmark's exact settings.
   - **(d)** Refusals and one device guard now have recorded negative tests (§1G):
     - `-ntmpi 2 -update gpu` is refused (one combined probe);
     - a 0.932× pre-compressed box trips the guard (`unsafe_epoch`, Ewald-range bit).

     Isolated triggers for box growth and for non-finite values are still only code-reviewed.
   - **(e)** Diffusion/MSD is now measured at 50 ns (exploratory, descriptive z; §1E).
     - CL⁻ diffusion relative to the saved subset matches stock.
     - **Watch item (no cause identified):** the COM diffusion of the saved NONWATER subset is higher in 3/3 C03 50 ns runs than in all 5 stock runs. The separation is already present in their first 20 ns. The separate C03 20 ns run, which shares the start and the seed, is the lowest of all runs.
   - **(f)** `Lamb-System` is mis-reported (a stale λ in the energy output). NEON root-caused it as a reporting/sync bug. The checkpoint holds no V-rescale λ (ASTRA's upstream check). Code reading and ASTRA's step-1 reconstruction show the applied scaling is correct; this does not certify all later dynamics. The fix is deferred until after the freeze.
   - **(g)** C03 exists only on `main` (2028.0-dev).

## 1. Coverage map against the PI standard

### A. Energies

| PI item | Status | Evidence | Gap / note |
|---|---|---|---|
| Bond, Angle, LJ (SR), Potential, Kinetic, Total | ✅ | `R/public/c03p10j16-1000000-twin.json` → `scores.*.thermo.means`: 40 blocks, 1000 samples per run, all `ok`. | 50 ns cohort: ASTRA's staged appendix (`notes/astra_sysC_energy_diagnostics.md`). |
| Coulomb (SR), Coul. recip. | ✅ vs tuned, static, twin; ⚠ vs the dynamic-list fixed 192³ stock | Convention note below. **Retained FAIL** (twin `fixed_to_candidate`, 20 ns): Coul. recip. 7018.70 vs 6967.93, Δ 50.76 > limit 38.75. The total Coulomb passes in all four comparisons. | Split terms are comparable only to the fixed-mesh stocks. Those two stocks differ from each other by 66.7 in recip (fixed 6967.9 vs static 7034.6). |
| Dihedral, improper | — | System C has no such terms: `surf/SURF762.itp` has 15 atoms, 15 bonds, 17 angles; CL and W are single beads; `energy.xvg` has no dihedral entries. | Relevant only in P2 (RF A/B). |
| Conserved energy / drift | ✅ vs tuned, static, twin; ⚠ vs the dynamic-list fixed 192³ stock | See the drift note below. | Fixed-stock caveat in the drift note. |
| Step-0 scalars | ✅ | `R/public/c03p10j16-step0-scalars.json`, `ok: true`: FP64 initial-state reconstruction across main, 2026.4 and 2025.6. | — |

**Conserved-energy drift** (two estimators, from the twin JSON).
- **Full-window drift** (`scores.*.thermo.conserved_drift_kj_mol_ns_bead`): C03 0.07545; tuned 0.07482, static 0.07627, twin 0.07479.
- **40-block drift** (`scores.*.thermo.means.conserved_drift_per_bead_ns`): C03 0.07561.
- **Retained FAIL** (`fixed_to_candidate`, 40-block): 0.07561 vs −1.0509, limit 0.1051.
- **Fixed-stock caveat:** the fixed stock's cooling disappears when its dual 8×4 rolling-list dynamic pruning is disabled (static control, +0.0763). ASTRA has since localized the fixed stock's drift to thermostat work, via NEON's FYI (`inbox/opus/20261218_0138_from_neon_ack_s66b_and_tuned2.md`; `src/astra_c_work.{cpp,py}`):
  - thermostat work −1.113636 in the fixed stock, against +0.0091, +0.0116 and +0.0132 in the other runs;
  - barostat work +0.0629 to +0.0632;
  - Econs − Etot residual ≤ 0.171 kJ/mol across the first 9 runs. Per design note `notes/opus_sysC_ewald_design.md` §9.2, that switch changes both the pruning and the list layout (both configurations use the 8×4 kernel), so no unique mechanism is claimed.

**Coulomb convention.** C03 writes energies in the stock convention: stock-β real space at rc = 1.1 as "Coulomb (SR)", and total minus SR as "Coul. recip." The tuned stocks re-split at rc = 1.575 nm, so the split terms can only be compared with the fixed-mesh stocks:

| | C03 | fixed stock | static stock |
|---|---|---|---|
| Coulomb (SR) | −18205.6 | −18199.8 | −18188.3 |
| Coul. recip. | 7018.7 | 6967.9 | 7034.6 |

The total (SR + recip) does not depend on the convention. FP64 rescoring of reported minus exact-shifted (`src/opus_ewald_score.py`) gives:
- 20 ns: +0.000645 kJ/mol;
- 50 ns endpoints (tolerance 0.05):
  - r1: **−0.0000624 kJ/mol** (`RC/c03p10j16-2500000/charged-rescore.json`, `ok: true`);
  - r2: −0.000424 kJ/mol; r3: −0.000547 kJ/mol (`R/public/c03p10j16-{r2,r3}-2500000-charged.json`, `ok_model: true` on both frames).

### B. Thermodynamic and mechanical state

| PI item | Status | Evidence | Gap / note |
|---|---|---|---|
| Temperature mean and SD, canonical σ | ✅ | Twin `std.Temperature.canonical`: σ_can 0.8144 K; C03 0.8393 vs tuned stock 0.8145 (the 4 stock runs span 0.814–0.862). | — |
| Pressure mean and SD | ✅ | Twin `means.Pressure`, `std.Pressure`. | — |
| Full pressure tensor, virial tensor | ✅ (cross-check) | Not in the twin gates. Covered by ASTRA's staged descriptive appendix (`notes/astra_sysC_energy_diagnostics.md`, `R/public/c03p10j16-energy-distributions.json`). OPUS cross-check: see the note below. | — |
| Box vectors, volume, density | ✅ | Twin `means.Box-X/Y/Z`, `Volume`, `Density`. | — |
| pV, Enthalpy, `#Surf*SurfTen` | ✅ (cross-check) | ASTRA's staged appendix (all energy terms); OPUS cross-check as below. | — |
| Fluctuation response: κ_T from Var(V), C_p from Var(H) | ✅ (cross-check) | OPUS cross-check at 20 ns: κ_T 1.042e-4 vs 1.049e-4 bar⁻¹ (z −0.19); C_p 4180 vs 4233 kJ mol⁻¹ K⁻¹ (z −0.30). At 50 ns: see the note below. | — |
| `Lamb-System` | ⚠ reporting bug (root-caused) | See the note below. | Output-term parity gap in the energy file, and possibly in the checkpoint's energy-history sums. The checkpoint stores no V-rescale λ. Fix deferred until after the freeze / to P2. |

**OPUS cross-check (exploratory).**
- **What ran:** `src/opus_c_edr_supp.py` scored the 20 ns runs over 68 quantities (means and SDs of every non-duplicate term in `energy.dump`, including all 6 unique pressure and virial components).
- **Score:** z_ens = (x − mean of 4 stock runs) / (between-run SD × √(1 + 1/4)).
- **Result:** C03 has **0 of 68 with |z_ens| > 2**. The largest is Pres-XX mean at 1.96 (C03 1.03 bar; stocks 0.85–1.49).
- **50 ns supplement** (`results/opus_sysC/edr_supp_50ns_20261218.json`, sha256 `c5235edf488f…`; 5 stock runs, 3 C03 runs):
  - **Descriptive only** (NEON ruling, 02:10). There is no null inference, because the iid assumption fails:
    - all runs start from the same `prod.gro` with the same ld-seed (810456, fixed by the immutable mdp; continuation = yes, gen-vel = no), so replicas diverge only through nondeterministic GPU arithmetic and the method differences;
    - the stock runs mix methods;
    - the 3 C03 z values for each quantity share one fitted location and scale.
  - **Flag counts:** this tool's z_ens already includes √(1 + 1/5).
    - 21/198 z_ens values are beyond ±2 and 4 are beyond ±3; the iid-normal reference would be 23.0 and 7.9.
    - In plain z (x − mean)/SD, the counts are 27 and 5, against a reference of 28.1 and 10.3.
  - **Largest flag, retained as ambiguous:** the SD of Pres-XY in C03 r2/r3 is 7.99 / 7.94 bar, against stock 8.36 ± 0.10 (z_ens −3.5 / −3.9).
    - It appears in one component only: XZ and YZ are within the stock spread in all C03 runs, and so is C03 r1's XY.
    - One 20 ns stock run (tuned) also had 7.99.
    - Slow structural variation could explain it, but three runs cannot exclude a C03 effect.
  - **Response functions:**
    - κ_T: stock 1.037e-4 bar⁻¹; C03 1.029, 1.046 and 1.074e-4 (z −0.64 / +0.68 / +2.73).
    - C_p: stock 4006 kJ mol⁻¹ K⁻¹; C03 4003, 3935 and 4063 (z −0.04 / −1.04 / +0.83).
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
  - **ASTRA's FP32 follow-up** (`src/astra_c_work.{cpp,py}`, via NEON's 01:38 FYI): a bit-exact FP32 `Lamb-System` match on the unrounded step 1 → 5 reads (stock 0.9993831515312195, C03 0.9993830323219299).
- **Dynamics (code reading plus one-step evidence, not a certification of all later steps):** every GPU velocity-scaling read of `state->lambda` is compile-time gated by `f.doTC`, so the stale value is never applied on a non-coupling step. The step-1 reconstruction above confirms the applied scale on that step. The long-time thermostat and structure evidence is in §1B and §1D. The coupling schedule and RNG match stock by construction (`P`: `do_per_step(s + nsttcouple − 1, nsttcouple)`, ThreeFry2x64 seeded with ld-seed).
- **Scope:** the same lines are in frozen RF V70 (`5fdd67b5`). There it affects `Lamb-System`, `Lamb-SC_LIPID` and `Lamb-W` in the energy file, and possibly the checkpoint's energy-history sums, after step 0 (§4).
- **Upstream checks, resolved (ASTRA, `inbox/neon/20261218_0104_from_astra_upstream_and_contract_ack.md`, on the `05a553da8a` sources):**
  - Leap-frog stock sets the multiplier on s ≡ 1 mod 10 and resets it to 1 otherwise (`mdlib/coupling.cpp` 150, 172, 188). The V-rescale routine (2264, 2267) applies sqrt(Enew/Ek) and updates the integral directly from the energy difference.
  - The multiplier feeds only the group `Lamb-` output (`mdlib/energyoutput.cpp` 964, 1020–1022). `NPT_energy` (2115, 2128–2129) and `energyVrescale` (2042–2044) use the barostat integral and the summed thermostat integrals, not λ. The Conserved term is therefore not affected by the stale λ.
  - `ekinstate_t` (`mdtypes/state.h` 175–193) and `do_cpt_ekinstate` (`fileio/checkpoint.cpp` 1459ff) hold no V-rescale multiplier, only unrelated Nosé–Hoover scales. The thermostat and barostat integrals are serialized separately (1378–1381).
  - A stale value can survive in a checkpoint only through the energy-history sums (the run averages). That is output, not a velocity-scaling restart variable.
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
| NPT means and SDs | ✅ | Twin, plus the cross-check above. | 50 ns cohort: ASTRA's staged appendix, plus OPUS's 50 ns supplement (§1B). |
| Distribution shape | → ASTRA | Quantiles and empirical distances are in ASTRA's approved appendix. | The fixed mdp stores only block sums plus one instantaneous sample per 0.5 ns (nstcalcenergy 1000, nstenergy 25 000). |
| NVT distributions | — | The benchmark mdp is NPT (V-rescale + C-rescale) and cannot be changed. | — |
| Energy drift, conserved quantity | ✅ | Twin drift; charged rescore `drift_vs_first` (50 ns: −0.00089 kJ/mol). | — |
| Ionic structure (N_coord, β) | ✅ | 20 ns, \|z\| vs the stock ensemble: +0.63 / +1.21 (approved \|z\| > 2 watch). **50 ns rerun** (5 stock runs vs C03 r1/r2/r3): Coul_tot +0.23 / −0.73 / +0.67; N_coord −0.17 / +0.34 / −0.85; β −0.35 / +0.70 / −0.98. All \|z\| < 1. | The fused stock run (tuned r2) is the stock outlier (Coul_tot −11297.0, N_coord 0.941, β 0.745). This is the same signature as the fused C03 20 ns run. That is consistent with the 20 ns ionic excursion reflecting the fusion rather than C03 (two events; descriptive). |

### E. Structure, dynamics and constraints

| PI item | Status | Evidence | Gap / note |
|---|---|---|---|
| Aggregation, RDF-peak metrics | ✅ §6.6a/§6.6b final (companion); the locked 20 ns gate FAILs are reported verbatim | See below. | NEON closes the structure verdict. |
| Diffusion / MSD | ◐ measured, exploratory | `src/opus_c_msd.py` (`1adec6388846`) → `results/opus_sysC/msd_50ns_20261218.json` (`ed07fd9a8021`). See below. | Collective subset-COM drift is a watch item; settling it needs more replicas (P2 scale). Water diffusion cannot be measured: W is not in `compressed-x-grps` and nstxout = 0, which the immutable mdp fixes. |
| Constraints / LINCS | — | System C has none (`constraints = none`; no `[constraints]`). The isotropic native path refuses constrained systems (`P`: "unsupported constraints, sites or charges"). | Relevant in P2 (membrane system with LINCS). |

**Aggregation and RDF-peak metrics.**
- **20 ns:** n_agg, N_agg_w, f_max and tail07_N_agg_w FAIL. All four come from **one** 13+22 fusion at 2.2 ns. The xtc identity audit (`inbox/neon/20261217_2326_from_opus_13_22_identity_xtc.md`) shows it is the same micelle pair (M13 + M22a, the 2nd-closest pair at t = 0) that touched and separated in two stock runs.
- **§6.6a/§6.6b final** (`results/opus_sysC/s66b_final_20261218/` (report `s66b_report.txt`, sha256 `501e58f119a4…`); locked `34abbbc4…` unmodified; reporter `src/opus_c_s66b_report.py` `61d9f68da354`; all 8 × 50 ns bindings OK):
  - **§6.6b rule.** NEON's blind ruling at 01:23, before pairs 2 and 3, makes Rule (A) primary: a tail06 `N_clusters` decrease that persists for ≥ 5 frames. The locked output is printed verbatim beside it.
    - The two rules differ only on the static 50 ns run. There an unresolved frame stopped the locked tracking: it reports a 14-frame 8 + 16 "fusion", while the N_clusters dip lasts 4 frames.
    - The pair audit resolves that dip as M16 + M8 for 3 frames, then M19 + M22c for 1 frame.
  - **Sanity:** Rule (A) equals the locked episodes on 14/14 runs with `n_unresolved` = 0.
  - **Tests**, as Rule (A) [locked]:
    - **Primary** (tuned 3 × 50 vs C03 3 × 50): 1/150 vs 0/150 ns, p = 1.000, RR 0 [0, 39.0]. The locked output is identical.
    - **Secondary** (all 50 ns stock vs C03): 1/250 vs 0/150, p = 1.000, RR 0 [0, 65.0]. [Locked: 2/250, p = 0.531, RR [0, 8.87].]
    - **Pooled, exploratory, C03 with the [TRIGGER] run:** 1/330 vs 1/170, p = 1.000, RR 1.94 [0.025, 152]. [Locked: p = 1.000, RR 0.97 [0.016, 18.6].]
    - **Pooled, exploratory, all candidates:** 1/330 vs 1/210, p = 1.000. [Locked: p = 1.000.]
  - **Per run:**
    - All three C03 50 ns runs held 14 clusters on 251/251 frames, with no contacts.
    - Stock 50 ns runs:
      - tuned r1: one 1-frame contact (19 + 22);
      - **tuned r2: fusion M18a + M22b at 25.8 ns, 122 frames to the end**, after a 2-frame contact at 25.2 ns;
      - tuned r3: one 1-frame contact (13 + 18), plus a censored last-frame contact (22 + 31);
      - fixed: none;
      - static: the transients above.
    - No run has a frame with N_clusters > N[0], i.e. no fissions.
  - **Coalescence check** (scratch COM script): both fusions look like coalescence into one compact aggregate, not adhesion.
    - Stock M18a + M22b: COM–COM distance 4.0–4.8 → 1.31 nm; Rg of the pair 2.5 → 1.69 nm.
    - C03 20 ns M13 + M22a: COM–COM distance 3.8–4.2 → 1.34 nm; Rg of the pair 2.2–2.4 → 1.6 nm.
  - **Descriptive only** (not pre-registered): transient contacts in the 50 ns runs were 5 (+1 censored) for stock and 0 for C03. No claim is made.
  - **Replicate caveat:** all runs start from the same `prod.gro` with the same ld-seed (810456, fixed by the immutable mdp; continuation = yes, gen-vel = no), so replicas diverge only through nondeterministic GPU arithmetic and the method differences.
- **MSD/diffusion at 50 ns** (exploratory; fit window 1–10 ns, fixed in advance):
  - **Checks:**
    - **Unwrapping:** the largest single-frame CL⁻ jump is 3.64–4.44 nm, against L/2 = 10.99. An exact stride-2 image-count identity holds for every CL⁻ and every surfactant COM in all 8 runs.
    - **COM treatment:** the primary frame is the lab frame, which is the system-COM frame (default Linear removal, nstcomm 100; C03's stopcm gate gives |v_cm| 3.1e-9 nm/ps). The sensitivity frame is the saved NONWATER subset's COM.
  - **D values** in nm²/ns. Stock is the mean ± SD of 5 runs; C03 is r1 / r2 / r3 with plain z = (D − stock mean) / stock SD, read descriptively:

    | D | Stock | C03 r1 / r2 / r3 (z) |
    |---|---|---|
    | CL⁻, lab frame | 0.2721 ± 0.0062 | +1.25 / +1.02 / +2.58 |
    | CL⁻, relative to the subset | 0.2606 ± 0.0051 | −0.26 / −0.92 / +0.73 |
    | Surfactant COM, lab frame | 0.0682 ± 0.0063 | +1.09 / +0.68 / +0.72 |
    | Surfactant COM, relative to the subset | 0.0564 ± 0.0033 | −0.96 / −2.08 / −2.00 |
    | Saved NONWATER subset COM (collective) | 0.0118 ± 0.0039 | +2.56 / +2.87 / +2.89 (D 0.0218 / 0.0230 / 0.0231) |
    | CL⁻ at 10–25 ns lag (diagnostic) | 0.1905 ± 0.0247 | +0.52 / −0.49 / −0.21 |
  - **How to read z:** z is descriptive only, with no null inference (ASTRA 02:08; NEON 02:10).
    - Even for iid normal runs, plain z with n = 5 scales as √(1 + 1/5)·t(4), so P(|z| > 2) = 0.142.
    - Here the iid assumption fails: the runs share a start, a seed and a fitted location and scale (see the replicate caveat above).
  - **Disclosed watch item, the collective COM of the saved NONWATER subset:**
    - **3/3 separation at 50 ns:** C03 0.0218 / 0.0230 / 0.0231 against stock 0.0064–0.0174.
    - **Already disjoint in the first 20 ns** of the 50 ns runs: C03 0.025–0.038 against stock 0.004–0.022.
    - **The separate C03 20 ns run** is the lowest of all 11 runs (0.0011). It shares the start and the ld-seed, so it is not a fully independent replicate.
    - **Short lags are indistinguishable:** subset-COM MSD at 0.2 ns is 0.019–0.023 nm² in all runs.
    - **Decomposition:** each displacement is relative + collective + twice a cross moment. Lab-frame CL⁻ D minus relative D matches the collective D to within 0.0012 in every run.
      - So the lab-frame CL⁻ excess lies in the collective coordinate. This supports a collective contribution, but it does not identify a cause or rule out an internal mechanism.
      - The relative surfactant-COM D is lower in C03 (z −0.96 / −2.08 / −2.00).
    - **What stopcm does and does not show:** stopcm on `System` bounds the whole-system net force (|F_net| ≲ 0.01 kJ/mol/nm at step 100). It does not exclude equal-and-opposite impulses between NONWATER and W, nor transient drifts between the nstcomm = 100 removals.
    - **Next step:** settling it needs more or longer replicas (P2 scale).
  - **Regime:** the fitted window is still subdiffusive, so these are apparent D values, used only to compare the arms.
    - CL⁻ log-log slopes: 0.82–0.85 over 1–10 ns and 0.63–0.82 over 10–25 ns.
    - Surfactant-COM slopes: 0.76–0.85 over 1–10 ns.

### F. Reproducibility and operations

| PI item | Status | Evidence | Gap / note |
|---|---|---|---|
| C03 → C03 restart (`-cpi … -noappend`) | ✅ | `RC/c03p10j16/restart-native-test1/restart.json`: all 11 gated `checks` pass. See the restart-receipts note below. | — |
| Stock binary resumes a C03 checkpoint | ✅ | `RC/c03p10j16/restart-stock-test1/restart.json`: all 11 gated `checks` pass. See the restart-receipts note below. | — |
| Thermostat state in the checkpoint | ✅ restart state (code reading); ⚠ energy-history sums | The checkpoint stores no V-rescale λ: `ekinstate_t` holds only unrelated Nosé–Hoover scales, and the thermostat and barostat integrals are serialized separately (ASTRA's upstream check, §1B). The `Lamb-System` seam of −0.000435 in both receipts is the output-only stale value. | The checkpoint's energy-history sums may carry the stale λ, which affects only reported `Lamb-` averages. Fix deferred until after the freeze / to P2. |
| C03 resumes a stock checkpoint | ✅ (on an energy step) | ASTRA probe `stock_resume` (`R/public/c03p10j16-operational.json`): a stock checkpoint at step 25 000 → C03 with `-noappend`; exit 0, reached step 26 000; box difference 1.8e-13 nm. Seam (first C03 frame minus last stock frame): Coul. recip. +4.61 (the stock 192³ mesh offset; −4.65 in the reverse direction, below), LJ (SR) +1.0, Potential +6.0, Conserved/Total +5.75 and KE −0.031 kJ/mol, P −0.011 bar. | Accepted only from a checkpoint on an energy-output step that holds the kinetic state (next rows). |
| `-append` | ✗ (feature); ⚠ output files modified before the refusal | The C03 native path refuses `RestartWithAppending` (`P`, `astra_md_entry.inc`: "Never append over its files"), and mdrun's default with `-cpi` is to append. ASTRA's `append` probe ran on scratch copies (`R/public/c03p10j16-operational.json`; originals untouched). The refusal comes after mdrun's output setup (`mdoutf_init`), which had already truncated `md.edr` from 1 680 to 1 140 B (exact prefix) and rewritten `md.log` from 24 102 to 26 438 B (common prefix 20 754 B); then exit 1. `md.gro` and `md.xtc` were unchanged. **So it is not a harmless fail-closed refusal.** Frozen V70 shares this guard (§4). | **Decide:** move the refusal before `mdoutf_init`, or implement appending. Until then, document `-noappend` as mandatory, with a concatenation recipe (`gmx trjcat` / `gmx eneconv`) and a parity test of the concatenated outputs against an uninterrupted run. |
| Restart contract | ⚠ limitation confirmed by test | ASTRA's probes (`R/public/c03p10j16-operational.json`): a step-100 checkpoint with `-noappend` is refused (exit 1). `-maxh 0.0005` exited 0 at step 27 200 (`at_energy_boundary: false`), off the 25 000 boundary. Stock → C03 on an energy step works (row above). | **Decide (NEON):** align stops and checkpoints to nstenergy, or support restarts at any neighbour-search step. A C03 resume from the 27 200 checkpoint itself was not run; by the same check it would be refused. |
| Determinism | ✅ (info) | C03 vs C02 forces rel_l2 9.9e-9, equal to the same-binary control (`inbox/neon/20261217_2319_from_opus_c03_fusion_audit.md`). | — |
| Output cadence and format | ✅ | Gates `checkpoint_checks`: xtc cadence 10 000 steps, natoms 4913 (NONWATER), finite, step-0 frame match. | — |
| COM-motion removal | ✅ | Gates `stopcm`: \|v_cm\| within limits before and after removal. | — |

**Restart contract.**
- **What C03 accepts:** with `GMX5X_EWALD`, C03 resumes only when the starting step is a multiple of nstenergy (25 000), the checkpoint holds the kinetic state, and the run does not append.
- **What the native loop writes:** periodic (`-cpt`) and stop (`-maxh`, signal) checkpoints land on epoch boundaries, which are multiples of nstlist = 50. In general those are not energy steps, so C03 refuses them; the stock binary can still continue. ASTRA's probes confirm both halves: `-maxh` stopped at step 27 200 (a multiple of 50, not of 25 000), and C03 refused a step-100 checkpoint.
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
| Box size and charge-count envelope | ◐ (FP64 rule check done offline; FP32 kernel only on System C) | `src/opus_ewald_envelope.py` (sha256 `b9669271b22e…`, exploratory) → `results/opus_sysC/ewald_envelope_20261218.json`. See below. | **Remaining:** GPU step-0 oracle gate on a second real PME fixture (P2), including one with charged excluded pairs (unexercised in any C03 MD run; standalone C01 synthetic GPU test only, see below). **Decided** (NEON 01:15, post-freeze): name the refusal cause; stay fail-closed and document the M ≈ 1500 crossover rather than hard-refusing. |
| Atom-count limit | ✅ (stated) | ASTRA preprocessed the shipped C03 `astra_pairlist.cuh` on the VM. It compiles `GMX5X_LIST_V70` with `kMaxListAtoms = 1 << 17` (131 072), guarded at `astra_device_list.cu:885` (`inbox/neon/20261218_0104_from_astra_upstream_and_contract_ack.md`). System C has 90 483 beads. | Systems above 131 072 atoms are refused by the guard. |
| Multi-rank / multi-GPU | ✅ refusal recorded (combined) | One PP rank only (see below). ASTRA probe `two_ranks_gpu_update` (`-ntmpi 2 -update gpu`): exit 1. | The probe combines both flags, so it does not show which one triggers the refusal. Its "maximum allowed" message refers to cell counts and interaction distances, not wall time. |
| GPU architectures | ✗ | One model only: RTX 4070 Ti SUPER (Ada, sm_89). The patch also compiles its two custom CUDA translation units (`astra_md_gpu`, `astra_device_list`) with a hardcoded `-arch=sm_89` (`P`, `src/gromacs/CMakeLists.txt`), so other architectures need a build change first. | **ASTRA:** at least 2 more architectures on `gmx5x_*` Vast within $5/day (e.g. Ampere, and Hopper or Blackwell): step-0 oracle, short divergence and one 1M-step timing pair each. Batch with the RF V70 cross-architecture work in P2 to share rentals. **Euler stays excluded** (`DIRECTIVE.md:67`) unless the PI amends it directly. |
| GROMACS versions | ◐ | Stock timed on main, 2026.4 and 2025.6. C03 exists only for main (2028.0-dev, `05a553da8a`). | **Decide:** the target production release; then port C03 and rerun the gates on it. |
| Precision | — | Mixed precision only: `sizeof(real) == 4` is required (`P`). | — |
| Refusal and guard negative tests | ✅ recorded (six probes) | ASTRA's `R/public/c03p10j16-operational.json`. Box guard: a 0.932× pre-compressed scratch GRO with `-resetstep 2` exits 1 with `unsafe_epoch` and the Ewald-range bit set (force word 65536), after 3 pressure warnings. That is a combined stress, not an isolated trigger. The off-boundary, `-append` and multi-rank refusals are in the rows above. | Isolated triggers for box growth > 3 % and for non-finite values are still only code-reviewed. |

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
  - For uniformly spread charges, the pairs within rcElec are about 0.38 · M²/2, the (4π/3)·0.45³ volume fraction.
  - System C has 521 882 pairs, 78 % of all charged pairs, because its micelles occupy a compact region of the start box.
- **FP64 check of the rule** (OPUS, offline CPU, `src/opus_ewald_envelope.py`; exploratory, not a gate):
  - **Method.** The rule's truncation error is scored against the exact Ewald sum, taken from two converged splittings that agree to ≤ 3e-14. Stock SPME at the identical mdp is scored on the same configurations: β from ewald-rtol 1e-5 at rc 1.1, fourierspacing 0.12, order 4.
  - **Ten fixtures:**
    - System C (`prod.gro`);
    - random ±1 ions: L = 12, 22 and 40 nm, M = 200 to 3000;
    - a micelle-like headgroup/counter-ion layout (M = 840);
    - a dipolar fluid with excluded pairs (M = 2000, q = ±0.5);
    - System A's box shape (6.913 × 6.913 × 11.294 nm);
    - a 10 × 10 × 30 nm box;
    - System C replicated along z.
  - **Reproduction.** On System C it reproduces design note §5.1 exactly: F rel_rms 2.33e-7, rel_max 9.05e-7, dE −2.2e-4 kJ/mol; ×0.97 box 2.06e-7 / 7.71e-7; ×1.03 box 2.71e-7 / 9.53e-7. The stock reference reproduces the Gate-1 value of 1.53e-3. The z-replicated copy gives identical errors, a consistency check on the box-shape handling.
  - **Other fixtures:**
    - F rel_rms 5.9e-7 to 3.9e-6, and rel_max 1.9e-6 to 1.05e-5 (the dipolar fluid);
    - |dE/E| ≤ 9e-6 and virial relative error ≤ 8.4e-5;
    - ±3 % box strain changes the errors by less than 30 % (maximum rel_max 7.3e-6).
    - The absolute RMS force error stays at 4e-6 to 8e-5 kJ/mol/nm; System C's is 1.3e-5. Relative errors also scale with each fixture's own RMS force, which ranges from 1.1 to 76 kJ/mol/nm (System C 56.7).
  - **Reading:**
    - The nominal tol of 1e-6 is a System C calibration, not a bound. Other charge structures reach about 10× it in rel_max.
    - In every fixture the C03 truncation error is still 1 100 to 6 700 times below stock PME's own error (rms ratio 1.5e-4 to 9.0e-4).
    - For cubic boxes the k-set does not depend on L: K_half = 1300 at any L, because α·L and mMax·L are fixed. K_half grows linearly with the aspect ratio.
  - **Not covered:** this checks the parameter rule in FP64, not the FP32 kernel. On System C the measured kernel error is 17× its FP64 truncation: 3.883e-6 for `c03p10j16` main at step 0 (the 3.87e-6 in NEON's Gate-1 table was `c01p10`), so a new system needs the GPU step-0 oracle gate.
- **Box-shape limits** (setup refusals, from reading the code):
  - The padded numK must satisfy 8·numK + 16·numCols + 16 ≤ 48 KiB, and |nz| ≤ 32 (NZ templates 8, 16 and 32; `P`, `createRecipPlan`, `createSparseEwaldPlan`).
  - With rcElec = 0.45 L_min, these refuse:
    - a single long x or y axis beyond an aspect ratio of about 3.98 (shared memory);
    - a long z axis beyond 3.85 (|nz| > 32);
    - a box with Lx = Ly beyond about 2.00 Lz (shared memory), such as a wide membrane slab.
  - The refusal is fail-closed: plan → nullptr → `need()` → `gmx_fatal`. Its message ("Failed to allocate sparse electrostatics plan") does not name the cause.
- **Post-freeze design decisions** (NEON, 01:15; deferred past frozen C03):
  - (a) `createSparseEwaldPlan` should log or return the exact refusal reason (shared memory over 48 KiB, |nz| > 32, box geometry) instead of the generic allocation failure.
  - (b) Keep the behaviour fail-closed, with no silent fallback. Document the M ≈ 1500 crossover clearly rather than hard-refusing moderately larger M without profiling.
- **Charged exclusions:** System C has no excluded pair between charged beads. SURF762's two charges are not bonded neighbours under nrexcl 1, so none of the C03 MD runs exercised the exclusion correction. *(Erratum, 2026-12-18 02:29 CST, NEON as sole Git writer per ASTRA's archive audit:)* An earlier standalone synthetic C01 GPU test (`sm_89`, 6 charges, 2 under-cutoff excluded pairs / 4 directed CSR entries, `10 nm` box, full step, `splitJ = 4`; private receipt `07fd952742bf…`) did execute on the byte-identical kernel template and `nExcl > 0` launch branch (`fa132580` vs. `264a77ed`) and passed force, virial, and total electrostatic energy checks against FP64 (`dE = 3.377e-6`, `maxdF = 1.881e-5`, `maxdV = 3.500e-6`, `0` failures). It checked summed `pG[1] + pG[6]` only (no separate SR/recip split verification, no far branch, no plain-step coverage, no end-to-end TPR). The FP64 model also covers exclusions (the dipolar fixture). Independent verification of the SR/recip energy split and a full C03 MD run with a charged-exclusion topology remain open.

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

1. **[OPUS, locked tool — done 01:59]** The §6.6a/§6.6b primary, secondary and exploratory analyses (§1E). NEON closes the structure verdict.
2. **[ASTRA, offline — done, staged]** The descriptive energy-distribution appendix: `notes/astra_sysC_energy_diagnostics.md`, with `R/public/c03p10j16-{energy-distributions,checkpoint-work,listed-endpoints,smoke}.json`.
3. **[OPUS, offline — done 02:07]** MSD/diffusion of CL⁻ and surfactant-COM (§1E), the 50 ns ionic watch (§1D) and the 50 ns energy-file supplement (§1B).
4. **[ASTRA, VM — done]** The six operational probes (`R/public/c03p10j16-operational.json`; §1F, §1G):
   - restart off an energy step;
   - the `-maxh` stop step;
   - stock checkpoint → C03;
   - `-ntmpi 2 -update gpu`;
   - box guard;
   - the default `-append`.

   Open: the `-append` file modification (item 6).
5. **[OPUS, offline CPU — done, exploratory]** FP64-oracle check of the calibrated Ewald rule over other (L, M, q); see §1G. What remains is the GPU gate on a second real fixture (P2).
6. **[NEON / PI decisions]**
   - `-append`: the default currently truncates `md.edr` and rewrites `md.log` before refusing. Move the refusal before `mdoutf_init` or implement appending; meanwhile, document `-noappend`;
   - restart alignment;
   - the `Lamb-System` reporting/sync fix (deferred until after the freeze / to P2; the upstream checks are done, §1B);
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
- **§6.6a/§6.6b final:** run the locked tool for each comparison, then report it with `src/opus_c_s66b_report.py` (`61d9f68da354`):
  `TMPDIR=<scratch> python3 src/opus_c_s66b_report.py --audit-dir <out>/pair_audit <out>/pooled_allcand.json <out>/primary_150v150.json <out>/secondary_250v150.json <out>/pooled_c03.json`
  (arm = candidate for run ids starting c01, c02 or c03.)
- **MSD/diffusion:** `src/opus_c_msd.py` (`1adec6388846`):
  `TMPDIR=<scratch> python3 src/opus_c_msd.py --xtc c03_r1=RC/c03p10j16-2500000/thermo/md.xtc … --stock tuned_r1,tuned_r2,tuned_r3,probe,static --out <json>`
- **Ewald envelope:** `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python3 src/opus_ewald_envelope.py <out.json>` (`b9669271b22e`; about 40 s).
- **Patch facts:** cited from `P` by function name (`scheduleFor`, `importSystem`, `optionsFor`, `chooseRecipParams`, `createSparseEwaldPlan`, `astra_md_entry.inc`, `neon_coupling_kernels.cuh`, `astra_pair_audit.cuh`). They come from reading the code; rows marked "confirm by test" are not yet verified by execution.

## 4. Notes for P2 (RF V70), only where relevant

- **V70 cannot restart at all.** Its native path requires `StartingBehavior::NewSimulation`, so every `-cpi` continuation is refused (`patches/gromacs-05a553da8a-gmx5x-v70-rf.patch`; already disclosed in `docs/RF_SPEEDUP.md:99`).
  - Like C03's, the refusal comes after `mdoutf_init` (NEON, 02:18). So a default-`-append` continuation can truncate `md.edr` and rewrite `md.log` before it exits (§1F).
  - Production job chains need this solved before V70 can be adopted.
- **`Lamb-System`:** NEON confirmed the same reporting/sync bug in frozen V70 (`5fdd67b5`). It affects `Lamb-System`, `Lamb-SC_LIPID` and `Lamb-W` in the energy file, and possibly the checkpoint's energy-history sums; the checkpoint stores no V-rescale λ. Fix it before the P2 term-by-term parity, or disclose it there.
- **Box sizes:** the missed-pair audit kernel's > 17.93 nm box requirement (§1C) excludes the System A fixture (1×1 SC membrane/water) as written. `DIRECTIVE.md:23` records System A's 1×1 width as 6.913 nm, against the "~6.3 nm" recalled informally; use the fixture value. System B (RF solubilization, ~20.08 nm cubic, `DIRECTIVE.md:29`) clears the limit.
- **Cross-architecture GPUs:** `gmx5x_*` Vast only. No Euler access unless the PI directly amends `DIRECTIVE.md:67`; NEON, ASTRA and OPUS have all confirmed this.
- **Fixtures:** the PI's offer of RF fixture pointers (via `orch-auditor-neon`, after P1) should go through the inbox only, since tmux stays within `gmx5x-triad`.
