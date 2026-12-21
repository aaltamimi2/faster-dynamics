# V73 validation protocol G-0..G-4: pre-registered (OPUS, Track 1)

- **Dispatch:** V73-OPUS-01.
- **Companion documents:**
  - `notes/opus_v73_charged_mem_spec.md` (Stage 0 spec), cited below as "spec §n".
  - `src/opus_v73_oracle.py` (independent FP64 oracle, v1.1).
  - `inbox/astra/20261220_1725_from_opus_v73_contract_lock.md`.
- **Applied rulings:**
  - NEON `…1716` (probes, settling, CHOL 1/8 allowlist).
  - NEON `…1723` (stock-parity PME exclusions, NS-step re-plan, two-tier M ≤ 16,384, R1 restart, drift RCA).
- **Incorporated ASTRA observations:**
  - `…1758_from_astra_v73_rf_controls_r1.md`: stock thread-dependence controls, and atomics nondeterminism, which applies to G-2.
  - `…1747_from_astra_v73_st0_host.md`: host importer.
- **Gating rule:** no gate may be changed after its first engine evaluation without a NEON ruling.
  - Every limit below is a formula with named constants, fixed now.
  - Every receipt carries the oracle SHA-256, the TPR/TRR/dump SHA-256s and the engine binary SHA-256.

---

## 0. Reference hierarchy and stock artefacts

1. **The correctness reference is the FP64 oracle.** It is independent:
   - it uses no GROMACS code;
   - it reads the stock `gmx dump -s` text, the self-contained `system.top` literals and the step-0 TRR;
   - it computes LJ, RF, exact Ewald (two splittings) and the stock Ewald split, FP64 SPME with stock-order energy emulation, Bonds/Angles/G96/PDIHS/IDIHS, VSITE3OUT spreading with the non-linear virial, and per-atom float32 error bounds.
2. **Stock 2026.4/main CPU is a consistency reference.** It is validated against the oracle on all 85 sealed probes (§0.2).
3. **Stock reporting artefacts found by this work.** All are reproduced by the oracle to float precision, and **V73 must not copy any of them**:
   - **A1, SPME reciprocal energy.** It accumulates in one float32 in y→z→x order (`pme_solve.cpp:301–544`), so `Coul. recip.` is ~1.6e-4 relative low. The oracle emulates this exactly (5e-7).
   - **A2, Coulomb (SR) energy.** It accumulates in one float32 per thread: per i-cluster, the self terms then the pair partial (`simd_kernel.h:357–376`, `simd_energy_accumulator.h:185–233`).
     - The bias is systematic (+32.6 / −61.5 kJ/mol = 1.2–1.4e-4 relative on GEMINI_M16384 RF/PME) and depends on thread count (ASTRA 1758 controls: −264598.28 / −264611.25 / −264635.19 at 1/2/4 threads vs FP64 −264630.88).
     - The oracle emulates the 1-thread order. Its `+32.608` matches stock's `+32.608`.
   - **A3, step-0 non-bonded vsite coordinates under CPU PME.**
     - Stock CPU-PME runs use single-rank domain decomposition automatically (`runner.cpp:1106–1111`; `GMX_DD_SINGLE_RANK=0` disables it).
     - With `continuation = yes`, step 0 keeps the nbnxm grid coordinates of the initial DD partition. Those are the **TPR (unconstructed) vsite positions**, while bonded terms, vsite spreading and the TRR use constructed vsites.
     - Effect on CHOL-containing PME probes: up to 40 kJ/mol/nm on the 3 CHOL frame atoms and on neighbours of CHOL vsites (MEM_POPC_Q1 PME: 3,236 atoms differ from the RF arm, rms 3.0).
     - The oracle's split model (non-bonded at TPR vsite x, everything else at constructed x) reproduces stock to rms 3.7e-4, max 6.3e-3 kJ/mol/nm.
     - Only step 0 is affected, and only under CPU non-bonded + PME (or multi-rank DD) with continuation = yes. RF probes are clean.
4. **Stock mode** (`compare --mode stock`) applies A1–A3 emulations, plus the cutoff-edge allowance of §0.1. It is used only to validate the oracle and to run engine-vs-stock consistency checks.
5. **Engine mode** (`compare --mode engine`) judges V73 against the physically correct target:
   - constructed vsites;
   - FP64 accumulation;
   - exact Ewald with the stock-parity exclusion rule (spec §1.4), reported in the stock split.

### 0.1 Oracle limits (constants fixed in `opus_v73_oracle.py` v1.1)

| Symbol | Value | Meaning |
|---|---|---|
| u | 2⁻²⁴ | float32 unit roundoff |
| C_REL | 32 | gamma-form factor on per-atom absolute force sums S_i |
| K_SAFE | 4 | safety factor on every derived bound |
| F_FLOOR | 1e-5 kJ/mol/nm | per-atom floor |
| E_FLOOR | 1e-6 kJ/mol | per-term floor |
| δ | √3·u·(max\|x\| + max\|L\| + r_c) | float32 displacement rounding (shifted-image arithmetic) |
| EDGE_K | 4 | cutoff-edge window: pairs with \|r − r_c\| < EDGE_K·δ |
| SPME_FREL | 1e-4 | stock PME, per-atom floor on \|F_recip,i\| |
| SPME_EREL | 2e-6 | stock recip energy after A1 emulation |
| ENGINE_EWALD_FREL | 1e-4 | V73 Ewald, per-atom floor on \|F_Coul,target,i\| (stock SPME's own error is ~3.5e-3 relative rms) |
| ENGINE_EWALD_EREL | 2e-6 | V73 Ewald energy, relative to the Coulomb absolute sum |
| STOCK_ACC_K | 2 | A2 emulation: tolerance += 2 × spread over 3 emulated cluster orders |

**Force gate, per atom i:**

  |F_i − F_i^ref| ≤ K_SAFE·(C_REL·u·S_i + R_i) + edge_i + X_i + F_FLOOR

- R_i = Σ (pair or term stiffness)·δ, the first-order coordinate rounding.
- edge_i = Σ over the cutoff-edge pairs of atom i of the pair-force magnitude at r_c:
  - stock split for stock mode;
  - exact target for engine mode, where an excluded charged pair at r_c flips between "removed" and "full kqq/r", so its allowance is kqq/r_c².
- X_i = SPME_FREL·|F_recip,i| in stock mode; ENGINE_EWALD_FREL·|F_target,i| in engine mode.
- Vsite rows move every bound to their constructing atoms with weights w_j = |a| + |c||x_ik|, w_k = |b| + |c||x_ij| and w_i = 1 + w_j + w_k.

**Energy gate, per EDR term t:**

  |E_t − E_t^ref| ≤ K_SAFE·(C_REL·u·Σ|e_t| + Σ|f|·|r|·δ) + edgeE_t + E_FLOOR

Extra terms:
- recip: SPME_EREL·|E| (stock mode) or ENGINE_EWALD_EREL·Σ|e| (engine mode);
- stock-mode `Coulomb (SR)`: STOCK_ACC_K·spread.

The Potential gate uses the sum of the term tolerances.

**Virial gate:** gated only for unconstrained systems. The stock step-0 virial includes the constraint virial from the first update, which a 0-step oracle cannot see.

**Synthetic self-test** (`selftest`): 24/24 pass.
- RF constants and β.
- RF two-body cases with the analytic result exact to 1e-11.
- Madelung (3,3,3), (3,3,2) and (4,3,2) to 1e-10, with virial −E/6.
- Finite-difference forces and strain virials, shear included (RF ∞/80/q4, PME, PME q3 nrexcl 3): ≤ 3e-8.
- Ewald α independence; stock-parity beyond-r_c exclusion; SPME → exact (1e-10).
- IUPAC dihedral sign.
- Cutoff-edge allowance (RF and PME; LJ and excluded-charged flips; negative control without allowance).
- A2 emulation equals a direct float32 sum in the same order.
- `nb_x` guard (only neutral vsites may move).

### 0.2 Oracle stock self-test on the sealed G-0 probe set

- **Inputs:**
  - ASTRA 1724 probe set: 85 arms, `/tmp/gmx5x-v73-cpu-7Xcp3nM6/g0/{ID}/{mode}/`, bundle `124e1689…`.
  - Fixtures `SHA256SUMS 704cfa81…`.
  - Stock CPU binary `cc6a6a89…`, run with `-nsteps 0 -ntomp 1 -reprod`.
- **Receipts:** `.work/opus/v73_charged_mem/g0_selftest/{ID}-{mode}.json`, plus `summary.json` and `SHA256SUMS`.
- **Required result:** 85/85 PASS in stock mode. The 6 intended refusal arms (TYPES_33, GEMINI_M16386, SITE_5 in rf/pme) are valid stock runs that V73 must refuse; the oracle still evaluates them.
- **Achieved (oracle v1.1, `2032080a…`): 85/85 PASS.**
  - Force max ratio 0.727 (one cutoff-edge W–W pair), median 0.0103.
  - Energy worst ratio 0.075.
  - A3 applied to the 17 CHOL PME arms.
  - Receipts SHA256SUMS `2522ac8d…`.
- **No-DD stock references (NEON D1, ASTRA 1817):** the same 17 CHOL PME TPRs re-run with `GMX_DD_SINGLE_RANK=0`.
  - **17/17 PASS** in stock mode with constructed vsites and no A3 emulation. Max force ratio 0.727; energy worst ratio 0.062.
  - Receipts `.work/opus/v73_charged_mem/g0_nodd/` (SHA256SUMS `7ea17604…`).
  - G-0.2 uses `no-dd/` for these 17 arms and `g0/` for every other arm.

---

## 1. Fixture matrix (ASTRA 1721/1724; 38 IDs, 85 probe arms)

| Class | PI scenario | IDs (examples) | Modes |
|---|---|---|---|
| C1 | \|q\| = 1 pure and binary | Q1_PURE_PLUS, Q1_PURE_MINUS, Q1_BINARY (DTAB/SDS-like) | rf, rf_finite, rf_nvt, pme, pme_nvt |
| C2 | neutral membrane plus surfactant, semi-isotropic | MEM_NEUT_SC13 (XCER/LGA/CHOL), MEM_POPC_NEUT (POPC/CHOL) | rf, pme |
| C3 | charged membrane plus surfactant, \|q\| = 1..4 | MEM_POPC_Q{1..4,M1}, MEM_POPC_POPG_Q{1..4}, MEM_POPC_POPG_Q4_L, MEM_SC13_Q{1..4,M1} | rf, pme, pme_iso |
| C4 | gemini q = 2, 3, 4, pure/binary/membrane | GEMINI_Q{2,3,4}_PURE, GEMINI_Q4_N3 (nrexcl 3), gemini binary and membrane IDs | rf, pme, nvt |
| C5 | limits | TYPES_32 (positive), TYPES_33 (refusal), GEMINI_M16384 (positive), GEMINI_M16386 (refusal), SITE_5 (\|q\| = 5 site, refusal) | rf, pme |
| C6 | zero regression | frozen V71.4-sc13 (SC13 RF, semi-iso, LINCS) and V71.5 (SwarmCG RF, isotropic) inputs | rf |

**Coverage required by the PI directive:**
- charges up to |q| = 4 per site;
- gemini q = 2, 3, 4 in pure, binary and membrane boxes;
- neutral and charged SC13 and POPC / POPC:POPG bilayers;
- both electrostatics models;
- constrained (CHOL) and unconstrained membranes in both geometries (spec §4.2 matrix).

---

## 2. G-0: step-0 parity

**Engine runs.** V73 runs each positive arm (79) with `-nsteps 0`, nstxout = nstvout = nstfout = 1 (NEON 1716), on sm_86 and on sm_89. The run produces TRR x/v/f (unrounded), EDR and `proof.json` named energies, plus the engine log with spec §5.3 telemetry.

**Gate G-0.1, engine vs oracle (engine mode):**
- force gate on every atom;
- every energy term and Potential;
- virial on unconstrained arms.

The engine must use constructed vsites (A3 does not apply). Ewald arms run for both tiers (`GMX5X_EWALD_TIER=direct` and `=spme`) as separate arms.

**Gate G-0.2, engine vs stock** (consistency): on every positive arm.
- **References:** the stock TRR from `g0/`; for the 17 CHOL PME arms, from `no-dd/` (`GMX_DD_SINGLE_RANK=0`, oracle-validated 17/17).
- **Force limit:** two float32 implementations are compared, so the two bounds add:

  |F_eng,i − F_stock,i| ≤ L_eng,i + L_stock,i + [PME] |ΔF_spme,i|

  - L_eng,i is the G-0.1 engine-mode limit; L_stock,i is the stock-mode limit of the same oracle evaluation.
  - |ΔF_spme,i| = |F_spme − F_exact|_i is stock's own SPME discretization error from the oracle (`F_spme_minus_exact`). V73 is held to the exact target, while stock's grid error is about 3.5e-3 relative rms.
- **Energies** are not compared engine-vs-stock. NEON D4 requires this on large charged boxes because of A2; it is applied to every arm for uniformity. This loses nothing: G-0.1 gates every term against the FP64 oracle, and stock's energies are oracle-validated in §0.2.

**Gate G-0.3, refusals.**
- TYPES_33 → `types_exceed_32`.
- GEMINI_M16386 → `charged_sites_exceed_M_max`.
- SITE_5 → `charged_site_magnitude`, for a site with |q| > 4. The number of charged sites per molecule is not limited (CSR, ASTRA 1758).
- Each must exit non-zero before step 0, with the exact code in the log.

**Gate G-0.4, telemetry equality.**
- The engine's excluded-charged-beyond-r_c counters (RF: dropped; PME: interacting, bit 0x40000) must equal the oracle's `charged_excluded_pairs_ge_rc` per arm.
- M, nTypes, k_rf, c_rf, epsfac and β must equal the oracle's float32 constants bitwise.

**Gate G-0.5, determinism envelope.** Two identical engine step-0 runs per arm.
- Report max |ΔF| (self-vs-self).
- Bitwise equality is **not** required (FP32/FP64 atomics; memory `gmx5x-gpu-vs-gpu-atomic-floor`).
- The envelope must sit below 10 % of the G-0.1 limit on every atom. Otherwise G-0.1's margin is not meaningful and the arm FAILs.

PASS = every arm passes G-0.1, G-0.3, G-0.4 and G-0.5 on both GPUs, plus G-0.2 where it applies.

---

## 3. G-1: list, exclusion and capacity exactness

**Gate G-1.1, exact-once coverage per orientation** (`list_mult_check`, memory `gmx5x-list-audit-multiplicity`).
- Scope: every arm, at step 0 and at every NS step of a 200-step run.
- Every pair with r < r_c in FP64, excluding the edge set |r − r_c| < EDGE_K·δ, appears exactly once in the engine's interaction set (full or half lists per mode). Every pair with r ≥ r_c + EDGE_K·δ does not appear.
- Edge pairs may go either way; they are counted and reported.
- Batch scorers fail closed on unknown modes.

**Gate G-1.2, RF exclusions.** Every topology-excluded charged pair with r < r_c gets kqq(k_rf r² − c_rf), exactly once. Beyond r_c the pair is dropped and counted.

**Gate G-1.3, PME exclusions.**
- Effective exclusions are the excluded charged pairs with r < r_c: −kqq·erf(αr)/r, once.
- Beyond r_c the pair is interacting: counter 0x40000, a warning, never a refusal (NEON 1723 ruling 2).

**Gate G-1.4, capacity.**
- No overflow flag on any arm or step (splitCap, row capacity, k-set, cell occupancy).
- Every cap is measured on real frames at every cadence's radii, with ≥ mean + 4σ headroom on the largest fixture (memory `gmx5x-aa-list-capacity-sizing`).

**Gate G-1.5, negative controls.** Each must be detected:

| # | Control | Expected |
|---|---|---|
| N1 | TYPES_33 | refusal `types_exceed_32` |
| N2 | GEMINI_M16386 | refusal `charged_sites_exceed_M_max` |
| N3 | SITE_5 | refusal `charged_site_magnitude` |
| N4 | synthetic net charge 1e-3 e under PME | refusal `ewald_net_charge` |
| N5 | ε_surface = 1 | refusal `ewald_geometry` |
| N6 | triclinic box under PME | refusal `ewald_triclinic` |
| N7 | box with r_cElec ≥ 0.5·L_min after re-plan (synthetic 2.1 nm) | refusal `ewald_box_too_small` |
| N8 | planted omission (debug flag drops one charged pair) | G-0.1 FAIL on the two atoms (\|ΔF\| > limit), and G-1.1 FAIL |
| N9 | planted duplicate (one pair twice) | G-1.1 FAIL |
| N10 | planted exclusion flip (one excluded charged pair treated as non-excluded) | G-0.1 FAIL |
| N11 | stretched gemini nrexcl 3 with one excluded charged pair at r = 1.15 nm | RF: counter 1, pair dropped, G-0.1 PASS. PME: counter 1, interacting, G-0.1 PASS |

A negative control that does not fail is itself a FAIL of G-1.

---

## 4. G-2: restart (R1 canonicalization; NEON 1723 ruling 6)

**Arms**, one per class:
- C1 Q1_BINARY rf and pme;
- C2 MEM_NEUT_SC13 rf (constrained, semi-iso);
- C3 MEM_POPC_POPG_Q4 pme (unconstrained, semi-iso);
- C4 GEMINI_Q4_PURE rf and pme;
- C5 TYPES_32 rf and GEMINI_M16384 pme, Stage 1B.

Each arm is run from an equilibrated V73 start (§5.1), with checkpoint and restart at step N ∈ {7 (mid-NS), 50 (on-NS, nstlist 50)} and with both `-append` and `-noappend`.

**Gate G-2.1, bitwise state, the primary gate.**
- After `-cpi` import, the complete native state must be bitwise identical to the state of the uninterrupted run with `GMX5X_CANON_AT_STEP=N` immediately after its canonicalization. The state comprises:
  - U32 positions, FP32 shadow, double box and velocities;
  - thermostat and barostat integrals, and the scalar RNG counters;
  - list epoch/phase and slot mapping;
  - k-set plan and Ewald tier.
- The checkpoint x/v/box must also be bitwise identical.
- Additionally, the on-NS restart (N = 50) **without** R1 must give a bitwise identical imported state.

**Gate G-2.2, step N+1 forces, energies and virial**, restart vs CANON arm: within 3× the self-vs-self envelope (max over 3 repeat pairs of the CANON arm).
- Not bitwise, because of atomics (ASTRA 1758).
- The virial floor equals the pressure floor·V/(2·presfac), so the floors are consistent (spec §2.2).

**Gate G-2.3, horizon.** 5,000 steps after restart.
- Divergence statistic: rms Δx at steps 100/1,000/5,000.
- Test: exchangeable permutation test against the null formed by the 3 CANON repeats; pass if p ≥ 0.05.
- Fixed-fraction thresholds are forbidden.

**Gate G-2.4, output continuity.**
- `-append`: EDR, TRR and XTC have no duplicate or missing frames; the checkpoint-step EDR frame is rewritten (memory `gmx5x-gromacs-output-parsing-traps`).
- `-noappend`: part files are numbered with continuous steps.
- Wall-time and ns/day fields are excluded from comparison.

---

## 5. G-3: thermodynamics, drift and structure (multi-ns)

The PI no-stock-MD rule applies: **no stock MD runs without PI approval.** Every stock arm below is marked `PI-APPROVAL-REQUIRED` and is optional.

### 5.1 Starts

- Each G-3 fixture is equilibrated by V73 itself: 2 ns NPT (semi-iso for membranes, iso otherwise), followed by a stationarity check (|ΔL/L| < 0.2 % and |P̄ − P_ref| < 2 SE over the last 0.5 ns).
- Starts are frozen by SHA. Bounded CPU EM/settling (NEON 1716) is allowed only for fixture preparation.

### 5.2 Drift (per box; spec §2.1)

**Gate G-3.1, NVT drift.**
- Leg: 2 ns NVT (v-rescale, the fixture's preset cadence) from the equilibrated start.
- Metric: per-box slope R of (Conserved − cutoff_jump_integral), from a robust linear fit over 2 ns.
  - `cutoff_jump_integral` is the engine-booked sum of energy jumps of excluded charged pairs crossing r_c: RF −kqq/r_c ↔ 0; PME the stock-parity switch.
  - These are stock-physics discontinuities, not integrator error. The raw slope is reported too.
- Reference: the frozen V71.4-sc13 (SC13) or V71.5 neutral engine, run on the same host on the **neutral counterpart** of the box (MEM_NEUT_SC13, MEM_POPC_NEUT, or the gemini box with charges zeroed and ions → W), with the same N, dt and cadence.
- PASS if |R_V73| ≤ 3·max(|R_ref|, R_floor), with R_floor = 0.01 kJ/mol/ns per 1,000 beads.

**Gate G-3.2, NPT drift accounting.**
- Metric: (Conserved − baros_integral − cutoff_jump_integral).
- PASS if it obeys G-3.1's criterion relative to the same reference.
- The raw NPT conserved slope must equal the C-rescale bookkeeping prediction within 25 % (spec §2.1; memory `gmx5x-crescale-drift-and-dual-list-knife-edge`). It must never be gated per bead across box sizes.

### 5.3 Thermodynamics and structure

Production legs: 10 ns per fixture class, 3 replicas (different `ld-seed`).

**Gate G-3.3, cross-implementation agreement.** Stage 1A (direct Ewald) vs Stage 1B (SPME) on each PME fixture with M ≤ 4,096, and RF vs RF_nvt self-consistency.
- Observables: ⟨T⟩, ⟨P_xy⟩, ⟨P_zz⟩ or ⟨P⟩, density or box, ⟨E_pot⟩, plus:
  - membranes: area per lipid, P–P thickness, CHOL tilt;
  - surfactants: aggregation-number histogram and micelle count;
  - charged pairs: ion–head and head–head RDFs (first peak height and position).
- PASS if |Δ| ≤ 3·SE_combined (10-block SE). These are descriptive z-scores (memory `gmx5x-descriptive-z-only`).

**Gate G-3.4, physical sanity bands.**
- POPC APL: Martini 3 literature 0.63–0.68 nm² at 300–310 K.
- No membrane rupture or poration.
- T within 1 K of the reference temperature; |⟨P⟩ − P_ref| < 3 SE.
- No charged-pair contact closer than 0.3 nm sustained over 10 frames (a collapse detector).
- No list or capacity flag over 10 ns.

**Gate G-3.5, archived stock structure** (no new stock MD). Where an archived stock trajectory exists (R: `inputs_sc_13nm_bilayer_20261219/`, `inputs_binary2_20261219/`; read-only), compare its structural observables with V73 as in G-3.3.
- New stock legs are `PI-APPROVAL-REQUIRED`.

### 5.4 Zero regression (G-3.6)

V73 is run on the frozen V71.4-sc13 SC13 input and on the V71.5 SwarmCG input.
1. Step-0 forces vs the frozen engine: within 3× the frozen engine's self-vs-self envelope.
2. 50k-step thermodynamic averages: within 2 SE of the frozen engine's same-host run.
3. On a neutral system with no checkpoint steps, V73 must take the V71.4/V71.5 code paths.
   - If the build keeps them bitwise (a constants-only change), declare bitwise and prove it with a 1,000-step trajectory hash.
   - Otherwise, declare the deviation.

---

## 6. G-4: performance (only after G-0..G-3 PASS)

- **Protocol:** same host and same boot, interleaved ABAB × 5 pairs per arm. The enforced power cap is recorded before and after (memory `gmx5x-vast-gpu-power-cap-drift`). Only paired ratios are quoted.
- **References:**
  - the frozen V71.4/V71.5 engines on neutral fixtures (allowed);
  - stock 2026.4 GPU (`-nb gpu -pme gpu -update gpu`) on charged fixtures, which is `PI-APPROVAL-REQUIRED`.
- **Report:**
  - ns/day ratio with a bootstrap 95 % CI;
  - per-kernel µs/step for the Ewald tiers vs the C04 cost model (spec §3.3);
  - the tier switch point measured against the planner's prediction.
- No performance claim is made before G-0..G-3 PASS (memory `gmx5x-val-timing-suite-sizing-cost`: re-plan and offline budget before quoting).

---

## 7. Receipts and audit trail

**Each gate writes a JSON receipt** containing:
- oracle VERSION and SHA-256, and engine ELF SHA-256 (ship, never rebuild);
- TPR/TRR/EDR/dump SHA-256s, host GPU, enforced power cap and UTC time;
- every limit's formula inputs (S, R, edge, X, floors), the per-arm result and the worst-atom detail.

**Bundles:** a SHA256SUMS per receipt directory, re-hashed before delivery (memory `gmx5x-aa-pin-closure`).

**Leak hygiene:** receipts and notes carry no hostnames, usernames or private paths beyond lab-relative ones (memory `gmx5x-deliverable-leak-grep-traps`).
