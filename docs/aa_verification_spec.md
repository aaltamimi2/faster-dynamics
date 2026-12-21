# AA GPU kernel: verification spec (G0 / G1 / G2, Track A / Track B)

- **Status:** LOCKED, pre-registered. Version **1.0**, locked 2026-12-20 by LYRA (0.4), the independent physics oracle and auditor.
- **Scope:** branch `experimental/aa-gpu-kernel`, worktree `gmx5x-aa/`. It covers milestones AA-M0 … AA-M4 of `BOARD_AA.md`.
- **Locking point:** this file was written before any patched-engine GPU result existed. Its SHA-256 is recorded in `LOG_AA.md` and in LYRA's milestone report to NEON.

---

## 0. Lock rules and change control

1. **Thresholds are fixed now.** Limits are either constants or closed-form formulas of stock-calibration numbers measured at AA-M0. Nobody chooses them after seeing engine numbers.
2. **Nothing is relaxed after results.** A later addendum (`aa_verification_spec_addendum_N.md`) may only:
   - add checks;
   - tighten limits;
   - fix a demonstrable defect in this text.

   An addendum written after any engine result names the results already seen. It must not loosen any gate those results touched.
3. **Every nominal failure is kept verbatim.** That covers the raw metric, the limit, the inputs' SHA-256s and the receipt path. Re-runs never overwrite: every attempt is reported, and the verdict follows the rules in §7.1 (G2 extension rule) and §9.6.
4. **Verdict vocabulary:**
   - `PASS`, `FAIL`, `NOT-RUN`;
   - `BLOCKED`: a prerequisite is missing or a calibration is invalid;
   - `INCONCLUSIVE`: statistical gates only, when the confidence interval is too wide to decide.

   `INCONCLUSIVE` and `NOT-RUN` are never reported as PASS.
5. **Gate verdicts come from LYRA's scorer and audit.** NOVA and VERA may run every tool for diagnostics, but a milestone claim cites a LYRA receipt.
6. **Track A and Track B are never mixed** in one table, plot, speedup number or sentence without the track label (§8).

---

## 1. Pinned objects

| Object | Pin |
|---|---|
| Physics oracle | `src/aa_fp64_oracle.py`, version `aa_fp64_oracle/1.0`, SHA-256 `d2795321be524175a061ca1133436044e26e998616a23cc77933706c4ed82ab1` |
| Oracle self-test receipt | 20/20 PASS (T1–T14; §12). `selftest.json` SHA-256 `ea36e47abf276a02e05196efa815782cc976a64a2f20c92f7e5bbf163465f52c`, which records the oracle SHA-256 above |
| Topology | `SURF74__q0__pH4p8-AA.top` `7efeb12b3da14732f2b3d952d451c0609b08f87ea70b3a85e88aa7a026a9610c`; `SURF74__q0__pH4p8-AA.itp` `7724b2fae072f0bb3b6e60fd68edf51bb925257d4b7c683a82f1b95428084a9a` (both from the AA input tarball, whose bundle `SHA256SUMS.txt` verified) |
| Starting coordinates | `pre_em.gro` `42df4dc9c1f2e9c2c156100ef32d853d06ad4584e46e73f483780396e00a30c6` |
| MDPs | `md.mdp` `de5e6a93a566c655bfda58501c867d9dcf2126295226494c794df64223f11bec`; `npt.mdp` `db33cff852d0fabef51f7c1f7c4e4f2fa78730648d13d46ce31c603e280d6110` |
| CHTC reference log (GROMACS 2021.5, CPU mixed precision, 10 ns NVT) | `md.log` `19c6426cfda6226a9cddd1655027fff21380e02fbaeb8991da9c94a550a07f79` |
| CHTC reference solute trajectory | `aa_mol.xtc` (inside the Swarm-CG input tarball; tarball SHA-256 verified against the bundle) `3140a2ccaa0cbb8ed0d76ddba5279247fe8db479630bb8e607a3e6d4489bf990`: 5001 frames, 35 atoms, 2 ps spacing, cubic box **5.990379810333252 nm**, constant in every frame |
| Stock binary, TPRs and step-0/NVE references | AA-M0 receipt (VERA). The TPR SHA-256s listed there are the gating TPRs. Every G0/G1 run cites them |
| Offline diagnostic G0 bundle (pre_em; not gating) | `.work/lyra/g0_ref_20261220/`, `SHA256SUMS.txt` `4a8aadbe6b747989030e7557ab433a28de2c82f001f130dc04ed0c03b37061d9` |
| Engine | Every gated run records: the git commit (from NEON), the SHA-256 of every `src/aa_*` source and of the built binary, nvcc flags (no `-use_fast_math`, `--fmad` as built), and `GMX5X_AA_TRACK` |

**Systems:**

| System | Atoms | Composition | Degrees of freedom |
|---|---|---|---|
| DDAO | 21,089 | 35-atom GAFF2 solute (resname SUR) + 7,018 TIP3P waters | N_dof = 3N − 22 − 3·7018 − 3 = **42,188** |
| W7018 | 21,054 | DDAO's waters only, the same mdp physics | N_dof = **42,105** |

Both systems have net charge 0.

---

## 2. The Track A Hamiltonian (exact stock 2026.4 mixed-precision physics)

Track A is the stock Hamiltonian. Implementations may differ only in floating-point evaluation order and precision (≥ FP32 per operation) and in data layout, list algorithms, kernel fusion and CUDA graphs. The constants below are the ones stock uses.

| Item | Track A definition |
|---|---|
| Ewald β | Upstream `calc_ewaldcoeff_q(rc = 1.2, rtol = 1e-5)` evaluated in **float** (`real`), the stock mixed-precision path. This gives β = **2.60284423828125 nm⁻¹** (1/β = 0.384195 nm). `float(FP64 β)` = 2.6028444767 is one float ULP higher; it shows up as 0.14 kJ/mol in the self term and is not Track A. The oracle's `beta_mode=gmx_float` (T2) is the reference |
| Real-space Coulomb | f·qᵢqⱼ·(erfc(βr)/r − sh_ewald) for every non-excluded atom pair with r < rc = 1.2 nm, **tested per atom pair**. sh_ewald = erfc(β·rc)/rc in float = 8.3333436e-06 nm⁻¹. f = 138.935457644382 (CODATA 2018, upstream `units.h`) |
| Exclusion correction | −f·qᵢqⱼ·erf(βr)/r for every excluded pair with r < rc, unshifted. Excluded pairs: DDAO 21,241 = 187 solute + 3 × 7,018 water; W7018 21,054. All of them lie inside rc, and the oracle checks `excl_beyond_rc == 0` on every scored frame |
| Self | −f·β/√π·Σqᵢ² |
| Net-charge background | E_bg = −f·π·Q²/(2Vβ²) (0 here). **Stock virial convention:** upstream `ewald.cpp:ewald_charge_correction()` adds vc = −E_bg/V to each virial diagonal (`force.cpp` adds it unscaled). Track A mirrors stock. The strain-derivative value −½·E_bg is reported by the oracle as `bg_virial_phys`. Relevant only to a charged system (DHFR) |
| PME reciprocal | Smooth PME, B-spline order 4, grid = TPR `fourier-nx/ny/nz`, ε_r = 1, 3D geometry, no surface term. Upstream `calcFftGrid`: smallest size ≥ int(L/0.12 + 0.999); above 44 only multiples of 4 (90 allowed, 140 not). So **52³ for 5.76012 ≤ L < 6.24012 nm**, which covers every DDAO and W7018 box; 50³ is never chosen (oracle T14). Stock moduli come from `make_dft_mod`, with the Nyquist mode set to the average of its neighbours (oracle T4) |
| LJ | Combination rule 2 (C6 = 4εσ⁶, C12 = 4εσ¹²). Force switch 1.0 → 1.2 nm on both r⁻⁶ and r⁻¹² with potential shift. Constants: A6 = −174.42603, B6 = 662.81891, C6 = 0.53490649; A12 = −144.86901, B12 = 584.14924, C12 = 0.26481432 (oracle T3; these equal minus the md.log shifts). Tested per atom pair, r < 1.2 nm |
| Bonded (solute) | Harmonic bonds: 12 (the other 22 are h-bond constraints). Harmonic angles: 64. Proper type-9 dihedrals: 96 terms. Periodic improper type 4: 1 (atoms 10-12-11-13, 180°, 4.60240, n = 2). 1-4 pairs: 89, generated with fudgeLJ 0.5 and fudgeQQ 0.833333; plain Coulomb and LJ with no cutoff, shift or switch |
| Constraints | SETTLE on 7,018 waters (d_OH 0.09572 nm, d_HH 0.15139 nm, m_O 16.0, m_H 1.008). LINCS on the 22 solute h-bonds, order 4, 1 iteration |
| Integrator | Leap-frog `md`, dt = 0.002 ps. V-rescale (one group, τ_T 1 ps, 300 K). C-rescale isotropic (τ_p 5 ps, κ 4.5e-5 bar⁻¹, P_ref 1 bar) for NPT. Linear COM removal. `nsttcouple`, `nstpcouple`, `nstcomm` and `nstcalcenergy` take the values in the TPR dump |
| Special functions | The error is measured against the bare Coulomb interaction, because a relative erfc error is meaningless near rc, where erfc(β·rc) ≈ 1e-5 and stock's own float `1 − erf` path loses relative accuracy. Requirements: max over 0 ≤ u ≤ β·rc of \|erfc_approx(u) − erfc(u)\| ≤ **1e-6**; the same bound for erf in the exclusion correction; exp approximations ≤ 2 ULP relative. This is the error of the pair energy (×qq/r) and force (×qq/r²) relative to the unscreened interaction, the same accuracy class as stock's float analytical Ewald correction. Each approximation needs a documented FP64 unit test. LYRA measured NOVA's `aaErfcxApprox` (FP64 evaluation): max \|Δerfc\| = 2.9e-7 (at u ≈ 0.27), within the bound; its erfcx-relative error is 2.7e-6 at u = β·rc (informational) |

Anything else is **Track B**: a different splitting function, spreading kernel, interpolation order, grid, cutoff or switching function, approximations coarser than above, or a skipped exclusion correction.

---

## 3. Energy-term map, virial and output conventions

| GROMACS term (stock 2026.4 EDR / log) | Engine slots (`aa_types.cuh` `EnergySlot`) | Oracle key |
|---|---|---|
| LJ (SR) | 0 | `LJ_SR` |
| Coulomb (SR) | 1 + 2 + 10 | `Coul_SR` + `Coul_Excl` + `Coul_Self` |
| Coul. recip. | 3 + 11 | `PME_Recip` + `Coul_Bg` |
| LJ-14 | 4 | `LJ_14` |
| Coulomb-14 | 5 | `Coul_14` |
| Bond | 6 | `Bond` |
| Angle | 7 | `Angle` |
| Proper Dih. | 8 | `Dih_Prop` |
| Per. Imp. Dih. (type 4; GROMACS 2021.5, e.g. the CHTC log, printed this as "Improper Dih.") | 9 | `Dih_Imp` |
| Potential | sum of the above | sum |

- **Virial:** Ξ = −½ Σ rᵢ ⊗ Fᵢ (GROMACS convention), in kJ/mol. Six components in the order xx, yy, zz, xy, xz, yz (`aa_types.cuh`).
  - Non-constraint virial = force (NB + bonded + 14) + PME + background.
  - The constraint virial follows stock: `0.5/dt²` × the accumulated −Σ m·Δr ⊗ r (SETTLE) and +½Σ bllen·mλ·r̂⊗r̂/dt² (LINCS).
- **Pressure:** P = 2/(3V)·(E_kin − Ξ_total) × 16.605390666 bar/(kJ mol⁻¹ nm⁻³). E_kin is the half-step-average kinetic tensor (leap-frog).
- **Step 0:** stock reports KE = ½(KE(−dt/2) + KE(+dt/2)), with no T-coupling at step 0. trr velocities are v(t − dt/2).
- **Units:** nm, ps, kJ/mol, amu, e, bar, K.

---

## 4. Gate overview

| Gate | What | Kind | Milestones |
|---|---|---|---|
| **G0-CAL** | Oracle vs stock GPU (×2) and CPU (×2) at step 0 on the gating TPRs. Validates the oracle and the term map, and sets the G0 limits | deterministic | M0 → before any engine G0 |
| **G0** | Engine vs oracle at step 0: forces, per-term energies, virial, pressure/KE (G0-F/E/V/P), first-step update and constraints (G0-U), pair-list completeness (G0-L) | deterministic | M1 (W7018), M2 (DDAO), M3 (each kernel change), M4 |
| **G0-T** | G0 limits on ≥ 3 frames inside engine trajectories, at maximal list age | deterministic | M1, M2, M4 |
| **G1** | 100 ps NVE drift vs the stock envelope; ≥ 500 ps NVT and NPT (T, σ_T, N_dof, P, conserved-energy drift including C-rescale bookkeeping, constraint accuracy, no flags) | short dynamics | M1 (NVE + NVT, W7018), M2 (all, DDAO), M4 |
| **G2** | Multi-ns parity vs the pinned stock/CHTC references: U, T, P, Bond, Angle (NVT at the CHTC box), density (NPT), O–O RDF, solute Rg and C–C–C–C torsions | statistical (equivalence; §7.1) | M2, M4 |
| **B0–B2** | Track B accuracy vs exact Ewald, drift, and parity (§8) | mixed | M3 (Track B only) |

**Claim rule:** a Track A speedup claim for system S requires G0, G0-T and G1 PASS on S with the **same engine binary** that is timed. For DDAO it also requires G2 PASS (or INCONCLUSIVE with the extension rule exhausted, reported as such).

---

## 5. G0: step-0 parity (deterministic)

### 5.1 Frames
- **Gating frames:** step 0 of the AA-M0 output-only NVT TPRs for DDAO and W7018 (cited by SHA-256).
  - Coordinates are the float32 x of stock trr frame 0, i.e. the TPR coordinates, with the TPR box.
  - The engine reads either the TPR directly or the exact-float32 `.gro` written by `aa_fp64_oracle.py to-gro`. Its SHA-256 is recorded, and round-trip failures must be 0.
  - The oracle evaluates in FP64 on exactly those float32 values.
- **Diagnostic frames (not gating):** the offline pre_em bundle (§1).
  - `*_proj` has waters on the exact SETTLE geometry; `*_raw` has the shipped SPC-like waters.
  - Pre-EM geometry has non-physical forces (max |F| ≈ 1.3e5 kJ mol⁻¹ nm⁻¹), so it is for debugging only.

### 5.2 Metrics
F_t is the test force (engine or stock), F_o is the oracle force, and i runs over all atoms (and separately over solute atoms and water atoms).

| ID | Metric |
|---|---|
| F1 | rel_L2 = ‖F_t − F_o‖₂ / ‖F_o‖₂, over all atoms, solute atoms and water atoms |
| F2 | max_rel = maxᵢ‖F_t,i − F_o,i‖ / RMSᵢ‖F_o,i‖ |
| E_T | \|E_t,T − E_o,T\| for each GROMACS term T of §3 and for Potential. For W7018, the bonded/14 terms must be exactly 0 |
| V1 | maxₐᵦ \|Ξ_t,ab − Ξ_o,ab\| for the non-constraint virial (engine only; stock does not expose it) |
| V2 | maxₐᵦ \|Ξ_t,ab − Ξ_o,ab\| for the **total** step-0 virial, including the constraint virial. The oracle side is `aa_fp64_oracle.py step0` (stock-algorithm replay: SETTLE + LINCS 4/1 from x(0), v(−dt/2), f(0)) |
| P1 | maxₐᵦ \|P_t,ab − P_o,ab\| (bar) and \|P_t − P_o\| (scalar), at step 0 |
| K1 | \|T_t − T_o\| (K), step-0 half-step-average temperature |
| U1 | maxᵢ‖x_t,i(dt) − x_o,i(dt)‖, the position after the step-0 update and constraints (needs `-nsteps 1` frames) |
| U2 | RMSᵢ‖x_t,i(dt) − x_o,i(dt)‖ |
| U3 | maxᵢ‖v_t,i(dt/2) − v_o,i(dt/2)‖ |
| C1 | \|Constr. rmsd_t − Constr. rmsd_o\| at step 0 (LINCS constraints, relative-deviation RMS) |

Slot-level energies (12 slots) are diagnostic, with two hard checks:
- slot 10 (self) must match the oracle within 1e-6 relative;
- slot 11 must be exactly 0 for Q = 0.

### 5.3 G0-CAL and the limit formula
For each metric m, e_s(m) is the stock-vs-oracle value for each of the four stock runs s ∈ {GPU-a, GPU-b, CPU-a, CPU-b}. The repeat floors (GPU-a vs GPU-b, CPU-a vs CPU-b) are recorded as descriptive.

**Limit:** L(m) = min( CAP(m), max( FLOOR(m), 3 · max_s e_s(m) ) )

| m | FLOOR | CAP |
|---|---|---|
| F1 (all / solute / water) | 5e-6 | 2e-5 |
| F2 | 2e-4 | 1e-3 |
| E_T (each term and Potential) | max(3e-6·\|E_o,T\|, 2e-3 kJ/mol) | max(3e-5·\|E_o,T\|, 2e-2 kJ/mol) |
| V1, V2 | max(3e-6·‖Ξ_o‖_F, 0.05 kJ/mol) | max(3e-5·‖Ξ_o‖_F, 0.5 kJ/mol) |
| P1 | 0.05 bar | 0.5 bar |
| K1 | 2e-4 K | 2e-3 K |
| U1 | 2e-6 nm | 1e-5 nm |
| U2 | 5e-7 nm | 3e-6 nm |
| U3 | 1e-3 nm/ps | 5e-3 nm/ps |
| C1 | 2e-7 | 2e-6 |

(V1 has no stock counterpart, so it uses the max over s of e_s(V2) inside the formula.)

**Calibration validity.** Every stock run must satisfy e_s(m) ≤ CAP(m) for every m. If one fails, the oracle, the term map or the input decoding is wrong:
- G0 is **BLOCKED**, and no engine G0 is scored;
- LYRA fixes the oracle as a new version with a full self-test and a new SHA-256 (recorded by addendum);
- the formula above is then re-applied unchanged.

The repeat floors are reported next to L(m). This follows the lab's rule that numeric-noise limits are set against measured repeat controls or an FP64 reference, never by intuition.

**Sensitivity rationale (why the caps can catch real defects).** These are oracle measurements on DDAO:
- dropping the force switch moves forces by ~1e-4 relative;
- a wrong PME grid moves total forces by ≳5e-5 relative (stock-style 52³ SPME vs exact Ewald alone is 3.9e-5 on pre_em; T13);
- exclusion-handling errors are ≥1e-3.

All exceed CAP(F1) = 2e-5. Single missed pairs near rc are too small for F1, which is why G0-L exists.

### 5.4 Engine verdict
G0 is PASS on a system iff, at the gating frame:
- every metric of §5.2 satisfies e_engine(m) ≤ L(m);
- the two slot hard checks hold;
- G0-L passes;
- the engine's overflow flags are 0 and `missed_pairs` is 0.

### 5.5 G0-L: pair-list completeness (hard zero)
The entity format is atom → entity id (int32, canonical GROMACS atom order). Solute atoms or solute clusters and whole waters are entities; canonical water w maps to entity `n_solute_entities + w`.

**List dumps** are int32 `[count, e₁, e₁', e₂, e₂', …]`, and **only entries k < count are valid**. Capacity padding beyond `count` is ignored, never compared.
- An entry (e, e) covers the intra-entity non-excluded pairs.
- Waters need no (e, e) entry, because all their intra-molecular pairs are excluded.

The criterion is atom-pair distance:

| ID | When | Requirement |
|---|---|---|
| L0 | step 0 | Every non-excluded atom pair with r < rc is covered by the active (inner) list |
| L1 | every outer build | Every atom pair with r < rc + b_outer is covered by the outer list, where b_outer is the declared buffer (`AaListConfig`) |
| L2 | every prune | Every atom pair with r < rc + b_inner is covered by the inner list |
| L3 | G0-T frames | Every pair with r < rc at the frame's step is covered by the inner list active at that step |

- **Required:** missing = 0 for every check. The tool is `aa_fp64_oracle.py check-list`; LYRA's scorer adds the (e, e) rule.
- `kFlagListStale` must be 0 at every gated step. If the engine implements rollback-and-replay, every replayed epoch is logged and counted.

### 5.6 G0-T: trajectory spot checks
- **Which frames:** in each gated engine run type (NVE, NVT, NPT; M1 and M2), dump x, v, f (float32 trr), the 12 slots and the virials at ≥ 3 energy-calculation steps:
  - one at **maximal outer-list age** (the step before an outer rebuild);
  - one at **maximal inner-list age** (the step before a prune);
  - one at any other step.
- **How they are scored:** the oracle recomputes each frame. F1, F2, E_T, V1 and L3 must satisfy the G0-CAL limits L(m).
- **Why:** this is what catches list staleness and drifting accumulators, which step 0 cannot see (lists are fresh at step 0).

---

## 6. G1: short dynamics (deterministic thresholds on run statistics)

### 6.1 Common rules
- **Start state:** the NPT-equilibrated checkpoint state (x, v, box) that the M0 NVT TPRs start from; identical for stock and engine.
- **Stock envelope legs** (NVE, and any NVT/NPT leg used for D_stock) must have run at the TPR's rc and grid (§9.2).
- **Energy series:** written every 100 steps (`nstcalcenergy = nstenergy = 100`) for G1 runs.
- **Hard conditions on every G1 run:**
  - no NaN or Inf;
  - no constraint warnings or failures;
  - all overflow flags 0, `kFlagListStale` 0, `missed_pairs` 0;
  - the engine-reported N_dof equals **42,188** (DDAO) or **42,105** (W7018).
- **Drift:** D = the ordinary-least-squares slope of the named energy vs time over the whole run, divided by N_atoms. Units are kJ mol⁻¹ ps⁻¹ atom⁻¹; it is also reported per ns.

### 6.2 G1-NVE (stock envelope = the AA-M0 NVE legs)
- **Protocol:** `md.mdp` with `tcoupl = no`, 50,000 steps (100 ps), dt 0.002, `comm-mode = Linear`, LINCS 4/1. Observable: "Total Energy" (a stock NVE EDR has no "Conserved En.").
- **N1:** \|D_engine\| ≤ max(2·\|D_stock\|, 5e-5) **and** \|D_engine\| ≤ 5e-4.
  - If the stock NVE leg is missing, D_stock := 1.37e-4. That is the CHTC "Conserved energy drift" (2021.5 CPU, V-rescale, 10 ns), and the verdict is labelled *fallback*.
- **N2:** σ_E,engine ≤ 1.5·σ_E,stock + 0.5 kJ/mol, where σ_E is the RMS residual of Total Energy about its OLS line.
- **N3:** \|⟨T⟩_engine − ⟨T⟩_stock\| ≤ 1.0 K over the 100 ps.
- **Known stock note:** grompp's "lincs_iter should be 2 or larger" note for NVE applies equally to stock and engine. Both use 4/1; the envelope is stock's own.

### 6.3 G1-NVT (≥ 500 ps after a 20 ps discard)
| ID | Requirement |
|---|---|
| T1 | \|⟨T⟩ − 300 K\| ≤ 0.5 K |
| T2 | σ_T / (300 K·√(2/N_dof)) ∈ [0.85, 1.15]. The CHTC snapshot ratio is 0.92 |
| T3 | \|D_cons\| ≤ max(2·\|D_stock,NVT\|, 5e-5) and ≤ 5e-4, on "Conserved En." (V-rescale). D_stock,NVT comes from the pooled AA-M0 stock NVT legs; fallback 1.37e-4 (CHTC), labelled |
| T4 | LINCS: ⟨Constr. rmsd⟩_engine ≤ max(2·⟨Constr. rmsd⟩_stock, 1e-5) and max ≤ 3e-5. The stock value comes from the AA-M0 legs; fallback is the CHTC snapshot mean 2.92e-6 |
| T5 | SETTLE: on ≥ 3 engine trr frames, the oracle-measured max relative deviation of every O–H and H–H distance is ≤ max(3·stock, 2e-6), with stock measured on the AA-M0 step-1 frames. Cap 1e-5 |

### 6.4 G1-NPT (C-rescale; ≥ 500 ps after a 20 ps discard)
| ID | Requirement |
|---|---|
| P1 | \|⟨P⟩ − 1 bar\| ≤ 15 bar |
| P2 | \|D_cons\| ≤ max(2·\|D_stock,NPT\|, 1e-4) and ≤ 1e-3, on "Conserved En." including the C-rescale bookkeeping (`baros_integral`). D_stock,NPT comes from the pooled AA-M0 stock NPT legs (no fallback: missing means INCONCLUSIVE). Lab note: stock's own NPT conserved drift is dominated by the C-rescale bookkeeping bias, so only the stock envelope is meaningful |
| P3 | No volume runaway: \|⟨V⟩_2nd half − ⟨V⟩_1st half\| / ⟨V⟩ ≤ 0.5% |
| P4 | T1, T4 and T5 also apply |
| — | Volume-fluctuation ratio vs √(kTκ/V) is descriptive only |

---

## 7. G2: multi-ns parity (statistical equivalence)

### 7.1 Decision rule (two one-sided tests, at 95%)
- **Quantities:**
  - Δ = ⟨X⟩_engine − X_ref.
  - SE_comb = √(SE_engine² + SE_ref²).
  - SE_engine comes from block averaging with ≥ 10 blocks of length ≥ 5·g (g = statistical inefficiency, reported).
- **Verdict:**
  - **PASS** iff \|Δ\| + 2·SE_comb ≤ δ_X;
  - **FAIL** iff \|Δ\| − 2·SE_comb > δ_X;
  - otherwise **INCONCLUSIVE**.
- **Extension rule:** an INCONCLUSIVE observable may be extended **once**, to at most 2× the run length, and every attempt is reported.

### 7.2 G2-NVT at the CHTC box (DDAO)
- **Start:** the M0 NVT start state with every molecule rigidly translated so that its centre of mass is scaled by L_CHTC/L_M0, where L_CHTC = 5.990379810333252 nm. Velocities are unchanged, and the oracle tooling writes the scaled frame as exact float32.
- **Run:** 200 ps engine NVT, discarded, then production of **≥ 2 ns** for the thermodynamic rows and **≥ 10 ns** for the solute rows.
- **Engine energy series:** every ≤ 1000 steps.
- **Solute XTC:** the K7 `DT2_SOLUTE` group, every 1000 steps, the same as CHTC.

| X | X_ref (pinned, CHTC) | SE_ref | δ_X |
|---|---|---|---|
| Potential | −278668 kJ/mol (10 ns average, 5001 frames) | σ_snap·√(g/5001), σ_snap = 499.18 | 0.03 %·\|X_ref\| = 83.6 kJ/mol |
| Temperature | 299.946 K | σ_snap = 1.9064 | 0.25 K |
| Pressure | 29.6828 bar | σ_snap = 141.4 | 15 bar |
| Bond | 16.6013 kJ/mol | σ_snap = 7.879 | 0.6 kJ/mol |
| Angle | 69.0290 kJ/mol | σ_snap = 13.18 | 1.5 kJ/mol |
| Solute Rg (all 35 atoms, mass-weighted, molecule made whole along bonds) | 0.388651 nm | 0.003225 (10-block, 10 ns) | 0.015 nm |
| Pooled trans fraction of the 8 backbone C–C–C–C dihedrals (\|φ\| ≥ 120°) | 0.580634 | 0.020302 (10-block, 10 ns) | 0.08 |

How SE_ref is computed:
- **Log-derived rows:** σ_snap is the SD of the 101 instantaneous md.log snapshots (every 100 ps). g is the engine's statistical inefficiency for X with the series sub-sampled at 2 ps (minimum 1). The print rounding of the 6-significant-digit average (half its last digit, divided by √3) is added in quadrature.
- **XTC-derived rows:** block averaging of the CHTC frames.

Descriptive only (reported, not gated):
- LJ (SR), Coulomb (SR), Coul. recip., Proper Dih., Per. Imp. Dih., LJ-14, Coulomb-14 vs the CHTC averages;
- per-dihedral trans fractions;
- heavy-atom Rg (CHTC 0.384615 nm);
- σ_T.

### 7.3 G2-NPT density
- **Engine:** NPT, ≥ 2 ns production after a 200 ps discard.
- **Reference:** exactly **one** AA-M0 stock formal DDAO NPT leg: the first in execution order that ran at the TPR's rc and PME grid (`-notunepme`, or no tuning move in its md.log).
  - Its EDR `Volume` samples (one every 10 ps) are used after its first 20 ps, with block-averaged SE_ref from that leg alone.
  - The other formal NPT legs share the start state, gen-vel velocities and ld-seed, so they are not independent. They are reported descriptively and never pooled into SE_ref.
  - W7018 has no G2-NPT gate.
- **Statistic:** X = ⟨ρ⟩, where ρ = Σm/V uses the topology's masses.
- **Limit:** δ_ρ = 0.4 %·ρ_ref.
- **Descriptive context:** the CHTC NVT box (L = 5.990380 nm) is a single end-of-NPT snapshot.

### 7.4 G2-RDF (water O–O)
- **Frames:** engine G1-NVE frames vs stock AA-M0 NVE frames, both full-system, every 1 ps, using only 10–100 ps (90 frames each).
- **Histogram:** minimum-image, bins of 0.002 nm over 0.20–1.00 nm, normalised per frame by that frame's volume.

| ID | Requirement |
|---|---|
| R1 | max over r ∈ [0.24, 1.00] nm of \|g_e(r) − g_s(r)\| ≤ 0.05 |
| R2 | First peak (parabola through the max bin ± 3 bins): \|Δr_max\| ≤ 0.003 nm and \|Δg_max\| ≤ 0.05 |
| R3 | Running coordination number at 0.335 nm: \|Δn\| ≤ 0.05 |

If the stock frames do not exist, G2-RDF is **NOT-RUN**. Literature curves are never used.

---

## 8. Track A / Track B firewall

1. **Build-time label.** Every binary is built with exactly one of `GMX5X_AA_TRACK=A` or `B` and prints it in its log header. Receipts copy it. Scorers refuse a Track A verdict on a `B` binary and vice versa.
2. **Track B definition.** Track B is anything outside §2: modified splitting (e.g. C² or other non-erfc splits), non-B-spline or other-order spreading (Kaiser–Bessel, prolate-spheroidal), coarser grids, or a different β/rc/switch. Its full Hamiltonian is documented in the Track B receipt.
3. **Track B gates.** They are computed by the same oracle with the exact-Ewald reference `ewald_recip_exact`, cut at m ≤ 6β/π (truncation ≈ e^−36).
   - **B0 accuracy, matched or better.** On the G0 gating frames, rel_L2(F_B − F_exactEwald) ≤ rel_L2(F_stockPME − F_exactEwald), measured by the oracle with the stock grid and order (on pre_em DDAO 52³ order 4 this is 3.9e-5; T13). In addition:
     - \|E_recip,B − E_exact\| ≤ \|E_SPME − E_exact\|;
     - max\|ΔΞ_B\| ≤ max\|ΔΞ_SPME\| (both vs exact).
   - **B1.** G1 with the same thresholds as Track A.
   - **B2.** G2 with the same rules as Track A.
4. **Reporting.**
   - Track B speedups appear only in separate Track B tables, labelled "Track B (modified Hamiltonian)". They are always measured against the fastest stock baseline at stock's own accuracy.
   - A Track B result never supports a Track A claim, and the two are never averaged, ranked or plotted on one axis without labels.
   - A Track B speedup needs B0, B1 and B2 PASS to be called valid; otherwise it is reported as "unvalidated".

---

## 9. Benchmark integrity (applies to every reported speedup)

1. **Same host.** Engine and stock run on the same VM and GPU in the same session, on the same pinned TPR (SHA-256), with identical output cadence: `nstcalcenergy`, `nstenergy`, `nstlog` and the solute XTC group and interval.
2. **Fastest stock comparator.** Run `-nb gpu -pme gpu -pmefft gpu -bonded gpu -update gpu` with `GMX_CUDA_GRAPH=1` **and** with it unset (and `-ntomp` as probed). The comparator is the fastest stock configuration by median, and all stock configurations are reported.
   - Stock's default PME tuning is allowed in timing legs, because it is stock's fastest configuration. Every tuning line (final rc and grid) is reported with the leg.
   - **Physics references never use a tuned Hamiltonian.** G0-CAL, the G1 envelopes and the G2 density reference use only runs at the TPR's rc and grid (`-notunepme`, or no tuning move).
3. **Repeats.** ≥ 3 repeats per arm, interleaved (ABAB…, or a balanced Latin order). Each leg has ≥ 30 s of measured wall time after a reset (`-resetstep` or the engine's equivalent). ns/day is computed from the measured window's wall time and simulated time, never from a printed number that can be distorted (lab lesson: `-cpi -append` with `-resetstep` prints a negative ns/day).
4. **Reporting.** Every leg is reported (no dropping), with median, min and max. The headline is speedup = median_engine / median_fastest_stock. The conservative bound min_engine / max_fastest_stock is also given. Speedups are descriptive; no significance tests are run on ns/day.
5. **Gate linkage.** A timed engine binary must be the exact binary (SHA-256) that passed G0 and G1 on that system and track. NVML-reported clocks and temperatures are recorded before and after each leg (counts and values only, no device identifiers).
6. **Failure retention.** Crashed or failed legs keep their receipts and enter the table as failures. Any re-run is an additional leg, never a replacement.

---

## 10. Data products the engine must emit (for scoring)

| Product | Format |
|---|---|
| Step-0 / spot-check energies | JSON with **17 significant digits** (`std::setprecision(17)` or `%.17g`; the C++ stream default of 6 is not acceptable). Contents: the 12 slots, the GROMACS-term replay, `virial_force[6]`, `virial_pme[6]`, `virial_constraint[6]` (when an update ran), KE half-step terms, N_dof, `missed_pairs`, `overflow_flags`, β, sh_ewald, the grid, and the box |
| Forces | little-endian `<f8`, shape (N, 3), canonical GROMACS atom order, **total force** (all terms, including bonded and 14). Optional split dumps `_nb`, `_pme`, `_bonded` with the same layout. A dump that omits a term must say so in its JSON |
| Trajectory frames | trr (float32, x/v/f, box) at the requested steps |
| Pair lists | entity map + lists (§5.5), int32, with `count` first |
| Energy series | CSV or JSON lines with step, time, the 12 slots, the GROMACS terms, Kinetic En., Total Energy, Conserved En., T, P, the pressure and virial tensors, box/volume, Constr. rmsd, the thermostat integral and `baros_integral` |
| Coordinates for G2 | solute XTC (K7); full-system XTC for the G1-NVE run (RDF) |

---

## 11. Stock reference legs (AA-M0, within the ≤ $0.35 stock sub-cap)
The AA-M0 baseline capture, as VERA's harness builds it, provides:
- the formal NVT/NPT timing legs (with and without `GMX_CUDA_GRAPH`, `-resetstep`, plus `nsys`);
- the NVT output-only `-nsteps 1` step-0 references, GPU-a/b and CPU-a/b (`-ntomp` varied), for DDAO and W7018 (W7018 GPU runs use `-bonded cpu`, because `-bonded gpu` is fatal on bond-free systems);
- the 100 ps NVE legs for both systems (requested: full-system XTC every 1 ps for G2-RDF).

No multi-hour stock MD is run. G2 thermodynamic references come from the pinned CHTC 10 ns run (§1, §7.2).

---

## 12. Oracle self-test summary (receipt pinned in §1)

| Test | Result |
|---|---|
| T1 | Constants equal upstream `units.h` (f = 138.93545764438196, k_B = 0.00831446261815324, PRESFAC = 16.605390666) |
| T2 | β: FP64 root 2.6028443952840625; stock float bisection 2.60284423828125; they are not the same float |
| T3 | Force-switch constants; continuity at rc at 1e-14 |
| T4 | B-spline partition of unity, first moment, and moduli vs closed form (4.4e-16) |
| T5 | NaCl Madelung constant 1.7475645946331824 vs 1.7475645946331821, β-invariant |
| T6 | Finite-difference forces: bonded, 1-4, LJ-SR, Coulomb SR + exclusions, PME 32³ (rel ≤ 2e-9) |
| T7 | Finite-difference strain virial, all 9 components: NB, bonded/14, PME (rel ≤ 3e-8) |
| T8 | Charged-system background: β-invariance of the total energy, and the virial sign by finite differences (Ξ_bg = −½E_bg·I physical; stock vc reported) |
| T9 | SPME order 12 at 96³ vs exact Ewald (force rel 6.5e-15) |
| T10 | Constraints: Newton-exact SHAKE vs analytic SETTLE (8.9e-16 nm); GROMACS-style LINCS 12/12 vs exact (6.7e-16 nm); momentum; virial symmetry |
| T11 | Cross-check against the frozen read-only lab Ewald oracle (SHA-256 prefix 57e58c622a35d9c2): ΔE 2.7e-12, ΔF 2.6e-12 |
| T12 | Full DDAO (projected pre_em): 7,446,492 Coulomb pairs < rc, 831,302 LJ pairs, 21,241 exclusions all < rc, ~10 s per evaluation |
| T13 | Full DDAO stock-style SPME 52³ order 4 vs exact Ewald (55,517 k-vectors): recip force rel_L2 2.41e-3, total force rel_L2 **3.91e-5**, ΔE_recip −2.40 kJ/mol, max\|ΔΞ\| 2.76 kJ/mol. The 50³ sensitivity grid (never a stock grid) gives 4.30e-5 |
| T14 | Upstream `calcFftGrid` mirror: 5.76→48, 5.7602→52, 6.0→52, 6.24→52, 6.2402→56 |

**Independent $0 cross-check (diagnostic, NOVA, 00:14).** NOVA's host emulation of the CUDA math vs this oracle on raw pre_em DDAO (52³, float32 coordinates):
- force rel_L2 3.08e-6;
- Potential Δ 0.49 kJ/mol (2.4e-6);
- Coulomb (SR) Δ 0.57 kJ/mol (1.7e-6).

This is consistent with float32 evaluation. It is not a gate (pre-EM frame, no stock calibration).

---

## 13. Stock facts and lab lessons this spec relies on
1. **PME grid:** 52³ for any DDAO/W7018 box; take `fourier-n*` from the TPR (§2).
2. **β is computed in float by stock**; the FP64 root differs by one float ULP (§2).
3. **Net-charge virial:** stock adds the energy density vc = −E_bg/V to each diagonal (§2).
4. **Term name:** type-4 impropers are "Per. Imp. Dih." in 2026.4 and "Improper Dih." in 2021.5.
5. **NVE EDR** has no "Conserved En.", so use Total Energy. `comm-mode = None` triggers a grompp WARNING, which `-maxwarn 0` refuses.
6. **`-bonded gpu`** is fatal on bond-free systems (W7018).
7. **2026 `readir`** derives `nsttcouple`/`nstpcouple` from tau alone and only NOTEs `nstcomm`. 2021 reset `nstcomm` to `nstcalcenergy`; the CHTC log shows nstcomm 1000.
8. **CHTC used** nsttcouple 10 and a dual pair list (outer 1.322 nm every 80 steps, inner 1.201 nm every 12 steps with a 0.001 nm buffer). Stock buffers are statistical (tolerance-based), while Track A's list must meet the hard-zero G0-L/L3 criterion.
9. **Text dumps** (`gmx dump -e/-f`) carry about 6 significant digits. Scoring parses the binary EDR/trr, and the text must agree with it to its printed precision.
10. **md.log `Constr. rmsd`** in the AVERAGES block prints 0 (it is not averaged). Use the per-step values.

---

## Addendum 1 (2026-12-20 04:40 CST): G0-CAL ruling `AA-SPEC-ADDENDUM-1` (A + B1 + C1 + §5)

- **Status and placement:** ruled by NEON (0.0) at 04:40 CST and transcribed by LYRA (0.4). It is appended in place by NEON's ruling and is the "addendum 1" of §0.2.
  - The v1.0 text above is unchanged; this addendum prevails where it applies.
  - The oracle `src/aa_fp64_oracle.py` stays v1.0 (`d2795321…`), because no oracle defect was found.
- **Category (§0.2):** fixes of demonstrable defects (A1.1, A1.3, A1.4). A1.2 sets aside a validity trigger whose premise the stock legs falsify, while keeping the §5.3 limit formula unchanged.

### Engine results seen before this text was written (§0.2)
| Who | Seen | Timing |
|---|---|---|
| NEON | No engine G0 number | Ruled before any |
| LYRA | One row of the M1 W7018 G1-NVT `energies.csv`: step 0, the G0 gating frame. Columns: LJ (SR), Coulomb (SR), Coul. recip., Potential, kinetic/total/conserved energy, temperature, scalar pressure | About 04:39, after LYRA's 04:38 recommendation and before this text. Disclosed at 04:39 in `LOG_AA.md`. |

LYRA saw no virial, no DDAO and no `g0_*` output.

### Trigger
The first formal G0-CAL on the M0-S0 legs returned `G0 BLOCKED` for W7018 and DDAO. The receipts are kept verbatim and read-only:

| Receipt | SHA-256 |
|---|---|
| `.work/lyra/runs/s0_intake_v1/g0cal/w7018.json` | `9af35e90…` |
| `.work/lyra/runs/s0_intake_v1/g0cal/ddao.json` | `93ac0ca0…` |
| `.work/lyra/runs/g0cal_rootcause_v2/rootcause_summary.json` | `507ce7d0…` |
| `.work/lyra/runs/g0cal_rootcause_v2/vir_decomp_w7018.json` | `c96e8fbf…` |
| `.work/lyra/runs/g0cal_rootcause_v2/vir_decomp_ddao.json` | `2b00a32b…` |

Root causes:
- **(a) Imaging.** The W7018 CPU legs use DD update groups, which put each water's centre of geometry in the box. The GPU legs wrap per atom. 364 atoms in 316 split waters are shifted by ±L.
- **(b) CPU accumulation bias.** Coulomb (SR) on the CPU legs carries a float32 accumulation bias that depends on the thread count, about 190/T² kJ/mol.
  - cpu_a and cpu_b differ only in `-ntomp`, yet disagree by 9.09 kJ/mol (W7018) and 8.63 (DDAO).
  - The GPU legs agree with the oracle to 0.023 (W7018) and 1.30–1.40 (DDAO).
- **(c) V2.** Two sources:
  - float virial arithmetic in stock: a float replica of the stock SETTLE virial differs from FP64 by 0.80–0.96 kJ/mol per component;
  - a §5.3 basis defect: V2 used ‖Ξ_o‖_F of the total virial, which is a 6.9–7.8× cancellation of parts computed in float. That is inconsistent with V1's basis.

### A1.1 Gating-frame identity (§5.3; no limit changes)
- **Rule:** the stock runs share one gating frame when both of these hold:
  - their frame-0 boxes are bitwise equal;
  - their float32 coordinates are equal modulo lattice translations. For every atom and component, the residual after removing the nearest lattice vector must be at most one float32 ULP of max(|x_a|, |x_b|, L).
- **Gating frame:** the first stock run's frame, in the order gpu_a, gpu_b, cpu_a, cpu_b.
- **Per-run comparison:** each run is still compared with the oracle evaluated on its own frame.
- **Receipt:** per-run lattice shifts and residuals are recorded.

### A1.2 Validity for E:Coulomb (SR) and E:Potential (§5.3 formula unchanged)
- **The limit is unchanged:** L(m) = min(CAP, max(FLOOR, 3·max_s e_s)).
- **What is set aside:** the trigger "e_s > CAP blocks G0", for these two rows only. Scorer guards that only add checks keep it to:
  - the CPU legs (cpu_a, cpu_b), which is what the stock-vs-stock evidence covers;
  - exceedances with e_s ≤ 3·CAP.

  Each such exceedance is recorded as waived.
- **What still blocks:**
  - an exceedance on a GPU leg;
  - a CPU exceedance above 3·CAP;
  - an exceedance in any other row.
- **Descriptive records:** the GPU-only maximum and the formula evaluated on it are recorded for every row.

### A1.3 V2 FLOOR/CAP basis (§5.3 table; an AA-P0 design defect)
- **New basis:** V2 uses V1's basis:
  - FLOOR = max(3e-6·‖Ξ_o,nc‖_F, 0.05 kJ/mol);
  - CAP = max(3e-5·‖Ξ_o,nc‖_F, 0.5 kJ/mol);
  - Ξ_o,nc is the oracle's non-constraint virial.
- **Metric unchanged:** V2 is still the total step-0 virial.
- V1 is unchanged.

### A1.4 Fixed-width .gro writing (§5 intake)
- Every scorer call of the oracle's `write_gro` checks the round-trip failure count it returns.
- If the default 10 decimals fail, the call retries with 12, 13, 14 and 15 decimals and records the precision used. If all fail, it records that no `.gro` was written.
- Exact `.trr`/`.f32` outputs are unaffected.

### A1.5 Pins
- The scorers pin this file's new SHA-256 and keep the oracle pin.
- Every G0-CAL receipt written under this addendum records it in `addendum`.

---

## Addendum 2 (2026-12-20 06:00 CST): G1 hard-condition evidence `AA-SPEC-ADDENDUM-2` (A2.1 audit coverage, A2.2 literal fields)

- **Status and placement:** proposed by LYRA (0.4) at 05:46 and 05:47 CST, approved by NEON (0.0) the same morning, and appended in place as the "addendum 2" of §0.2.
  - The v1.0 text and Addendum 1 above are unchanged.
  - The oracle `src/aa_fp64_oracle.py` stays v1.0 (`d2795321…`).
- **Category (§0.2):** both items add checks. No limit, metric, reference, calibration or G0/G0-T rule changes.

### Engine results seen before this text was written (§0.2)
| Who | Seen |
|---|---|
| LYRA | Every AA-M1 W7018 receipt, including G1-NVE `9962bb85…` and G1-NVT `c202c070…` (both PASS under aa_dyn_score v1.2) |
| LYRA | Every AA-m1b receipt, including G1-NVE `11a45f49…` and G1-NVT `1b5aa026…` (both FAIL on H3/H4) |
| LYRA | Every AA-m1c receipt, including G1-NVE `918a4a49…` and G1-NVT `9cf61d45…` (both PASS) |
| LYRA | VERA's 0540 note: m2 DDAO g1_nve hard-condition values (missed 0, flags 0, 10,001 audit passes, d_max_outer 0.1513 nm) and m2 timings. No m2 physics value |
| LYRA | NOVA's 0548 note: the M3 run-summary fields. No M3 result |
| NEON | LYRA's 0546 and 0547 notes |

This addendum changes the M1 G1 verdicts from PASS to INCOMPLETE (A2.3). That is a tightening; it loosens nothing.

### Trigger
- **Thinning proposal:** VERA's 0540 note proposed auditing m2b's long G1 legs every 100 steps, because the DDAO solute audit cost about 16 ms per pass.
- **What the engine audit is:** in this engine, `kFlagListStale` and `missed_pairs` come only from the device list audit (`aa_list_audit.cuh`). A step that is not audited cannot raise the flag or count a miss.
- **The M1 finding:** LYRA found that the M1 engine binary (`aa_md_cli.gz` `41d81826…`) has no list audit (0 audit symbols, against 110 in m1b and m1c). Its JSON writer contains `"missed_pairs": 0` and `"constraint_warnings": 0` as string constants.
- **Consequence:** the §6.1 hard conditions of the M1 G1 legs were not measurements.

### A2.1 H6: audit coverage (§6.1; adds a check)
- **Scope:** on every G1 run, H4 (`missed_pairs` 0) and the `kFlagListStale` part of H3 count only if H6 passes.
- **H6 passes iff all of these hold:**
  - the run summary has `audit_enabled: true` and an integer `audit_passes`;
  - the list schedule is declared, either in the run summary (`nstlist`, `prune_stride`) or, for runs that predate those fields, in the engine log's header line;
  - `audit_passes` ≥ B, the number of list boundaries in the run.
- **The boundary count B:**
  - With P = the prune stride (P = nstlist when there is no prune) and n = the run's step span (D16):
    B = ⌊n / nstlist⌋·(⌊(nstlist − 1)/P⌋ + 1) + ⌊(n mod nstlist)/P⌋.
  - B counts every pre-prune step and every epoch tail. The step-0 audit, spot audits and a final-step audit only add passes.
  - Examples: n = 50,000 with nstlist 25 and P 5 gives B = 10,000; with nstlist 100 and P 10 it gives B = 5,000.
- **Engine log cross-checks.** When an engine log is given or used, it must have exactly one header line and one `RUN COMPLETE` line. Any disagreement below is BLOCKED (wrong or mixed inputs):
  - its mode must be `g1-<ensemble>`;
  - its `nsteps` must equal n;
  - every count it shares with the summary (`missed`, `cwarn`, `ovf`/`overflow_flags`, `audits`) must be equal;
  - a schedule declared in both places must agree.
- **Summary span check:** a run summary's `nsteps`, when present, must equal n. Otherwise the run is BLOCKED.
- **When H6 does not pass:** H6 is NOT-RUN, and H3 and H4 rows that would pass become NOT-RUN, so the run is INCOMPLETE.
  - A measured failure (`missed_pairs` > 0, or any flag bit) stays FAIL whatever H6 says.
- **Why a count:** it detects a missing or thinned audit, not a misplaced one. The audit placement is the engine's documented design. The oracle's G0-L and L3 frames remain the independent evidence.

### A2.2 H7: literal hard-condition fields (§6.1; adds a check)
- **What is scanned:** before a G1 run is scored, the scorer scans the engine binary that produced it (the suite's `bin/aa_md_cli[.gz]`) for string constants that hard-code a value.
  - The keys are `missed_pairs`, `constraint_warnings`, `overflow_flags` and `audit_passes`, each followed by a number.
  - `audit_enabled` is scanned when followed by `true` or `false`.
- **What the receipt records:** the file's SHA-256, the decompressed binary's SHA-256, and the list of literal fields.
- **Effect of a literal field:** the row it feeds becomes NOT-RUN if it would pass.
  - `constraint_warnings` feeds H2, `overflow_flags` feeds H3 and `missed_pairs` feeds H4.
  - `audit_passes` and `audit_enabled` feed H6.
- **H7's own status:**
  - H7 is PASS when the scan ran and found no literal.
  - It is NOT-RUN when literals were found or no binary was given, so the run is INCOMPLETE.
- **Limits of the scan:** it is necessary, not sufficient, because a constant can also be computed at runtime. A2.1 and the oracle's frames remain the evidence.

### A2.3 Effect on results already seen (G1 only; G0 and G0-T unchanged)
| Run | aa_dyn_score v1.2 | Under this addendum (expected) | Why |
|---|---|---|---|
| AA-M1 W7018 G1-NVE, G1-NVT | PASS | **INCOMPLETE** | No audit fields, so H6 is NOT-RUN; `missed_pairs` and `constraint_warnings` are literals (H7), so H2, H3 and H4 are NOT-RUN |
| AA-m1b G1-NVE, G1-NVT | FAIL | FAIL | Full coverage (5,003 ≥ 5,000; 26,003 ≥ 26,000); measured misses and stale flags |
| AA-m1c G1-NVE, G1-NVT | PASS | PASS | Full coverage (10,001 ≥ 10,000; 52,001 ≥ 52,000); no literal fields |

M1 G0 and G0-T stay PASS. There the oracle measured list completeness itself (G0-L at step 0; L3 at all six frames), so the engine's literal was redundant. The W7018 G1 record is m1c.

### A2.4 Pins
- `aa_gate_score` v1.2 pins this file's new SHA-256 and the v1.0 + Addendum 1 prefix (38,245 bytes, `cd4df3ef…`). It changes no rule.
- `aa_dyn_score` v1.3 (H6, H7, conventions D17 and D18) and `aa_g0t_score` v1.1 (pin only) pin `aa_gate_score` v1.2.

---

## Addendum 3 (2026-12-20 07:20 CST): T4/P4 LINCS evidence and M4 paired-timing validity `AA-SPEC-ADDENDUM-3` (A3.1, A3.2)

- **Status and placement:** proposed by LYRA (0.4) at 06:57 CST.
  - NEON (0.0) approved it by pane message between 06:59 and 07:01 CST. The message came after LYRA's 06:59 log line and before VERA's 07:01 note.
  - The same message ruled that the optional GRAPH-unset sentinel is skipped.
  - The config-blocked order of A3.2 V1 was approved by pane message between 07:02 and 07:06 CST, after VERA's 07:01 note.
  - Four tightenings were added after that approval, and NEON approved them by pane message between 07:26 and 07:30 CST, after LYRA's 07:26 note:
    - V6 adds `pme_mode` and `plain_step`;
    - the gated ELF is per config;
    - the claim status links every receipt to the timed ELF and the timed configuration;
    - the AA-m3w results then seen are disclosed below.
    - The same pass fixed one cross-reference: the claim rule is §4, not §3.
  - The text is appended in place as the "addendum 3" of §0.2. The v1.0 text and Addenda 1 and 2 above are unchanged.
  - The oracle `src/aa_fp64_oracle.py` stays v1.0 (`d2795321…`).
- **Category (§0.2):** both items add checks.
  - A3.1 adds evidence requirements to T4 (and so P4) and a frame-count requirement to T5.
  - A3.2 adds validity conditions, required fields and a claim-status rule to §9.
  - The T4 and T5 limits and the §9.4 headline formula are unchanged.

### Engine results seen before this text was written (§0.2)
| Who | Seen |
|---|---|
| LYRA | Every receipt that Addendum 2 lists |
| LYRA | Every AA-m2 receipt of record, all PASS: G0 full and c4x8 (`a5f0f22a…`, `bd87939a…`), G0-T (`dcf1b00c…`), G1-NVE (`37a6691b…`) |
| LYRA | The AA-m2 partial G1-NVT (164,600 steps) and G1-NPT (334,700 steps) series, spot frames and trr frames, described only (LYRA's 0546 declaration). Values: ⟨T⟩ 300.144 and 299.858 K; ⟨P⟩ 3.07 bar; C-rescale closure residual −0.00096 bar; `Constr. rmsd` exactly 0 in every row; oracle LINCS per-frame RMS 2.8–3.1e-6 (max 4.33e-6); SETTLE max 6.96e-6 |
| LYRA | The AA-M0 stock EDR `Constr. rmsd` columns: NVT and NVE all 0; NPT a constant 2.644e-6 in all 71 frames. Also the AA-M0 stock step-1 frame: LINCS RMS 1.99e-6 |
| LYRA | Timing only: the AA-M0 stock table; the m1c and m2 engine bench ns/day; VERA's m2 220 W telemetry; NOVA's 220 W FP32 finding |
| NEON | LYRA's 0657 and 0702 notes; VERA's 0640 and 0701 notes |
| LYRA | Seen after the approval and before the four tightenings (07:18–07:26 CST), from VERA's 0718 and 0721 notes, NOVA's 0721 note and NEON's messages. AA-m3w (W7018, M3 binary `10af2d3e…`) bench ns/day at 220 W: full fft52 lut1536 p1 1,552.9–1,555.8; half lut1536 p1 602.2–605.4; half poly13 p1 605.0–608.4; half lut1536 p0 598.3. AA-m3w half-mode G1-NVE and G1-NVT summary flags: 0 missed, 0 overflow, 0 constraint warnings; 10,001 and 52,001 audits. The m3w Ewald device test rc=1: `rsqrtf` measured 2 ULP against a test bound of 1 ULP, and NOVA reports every other sub-check PASS. LYRA had scored none of the m3w receipts |
| NEON | LYRA's 0726 note (the four tightenings) |

No AA-m3w result existed when the A3.1 and A3.2 text was approved. The four tightenings were written after the AA-m3w results in the last LYRA row had been seen. Each one adds a check, and none loosens one.

### Trigger
- **The m2 finding:** the engine never fills its `Constr. rmsd` series.
  - `aa_energy_terms.hpp` declares the value 0, and no AA source assigns it. The `aa_lincs.cuh` header nonetheless promises a cconerr.
  - Only the host-side step-0 value is real (G0 C1).
  - DDAO has 22 LINCS h-bonds (§2), so T4 and P4 would pass with no evidence.
  - H7 cannot see this, because the zero is a value, not a string constant.
- **Stock gives no reference:** under `-update gpu` its EDR reports 0 (NVT, NVE) or a stale constant (NPT).
- **M4:** VERA's 0640 harness note proposed the median of paired ratios as the headline, and pair conditions that would leave legs out. §9.4 and §9.6 already fix the headline and forbid dropping legs, so the validity conditions are pre-registered here instead.

### A3.1 T4/P4 LINCS evidence (§6.3 T4, §6.4 P4; adds checks)
- **(a) Series guard.** With LINCS constraints, the engine `Constr. rmsd` sub-check counts only if the series is not one value over the T4 window (for example, identically 0). Otherwise the sub-check is NOT-RUN ("structural").
- **(b) Oracle sub-check T4o.** It is always required when there are LINCS constraints.
  - **Frames:** the engine's full-precision trr frames with time ≥ t0 + 20 ps, where t0 is the series start (the T4 window). At least 3 are required; otherwise T4o is NOT-RUN.
  - **Measure:** d_c = |r_c / b_c − 1| for every LINCS constraint (stock cconerr), in FP64 with the minimum image and the topology lengths, and its per-frame RMS.
  - **Stock value:** the same RMS on the AA-M0 step-1 frames (frame 1 of the S1 trr; the T5 convention). The fallback is the §6.3 CHTC value, 2.92e-6.
  - **Limits:** the spec's T4 numbers. The mean of the per-frame RMS ≤ max(2·stock, 1e-5), and its maximum ≤ 3e-5.
  - The largest single-constraint deviation is reported with its float32 floor, descriptively.
- **(c) T4 verdict.** PASS iff T4o is PASS and the series sub-check is PASS or structural. Any FAIL makes T4 FAIL; otherwise it is NOT-RUN. P4 inherits this through "T1, T4 and T5 also apply".
- **(d) T5 frames.** T5's "≥ 3 engine trr frames" counts only frames with step > 0, because the step-0 frame is the input. Every frame, step 0 included, stays in the engine maximum.
- **m3d cadence, as pinned (NEON ruled to run as pinned):** G1-NVT writes trr every 50,000 steps and G1-NPT every 200,000, so each window holds 5 frames.
- **Implementation:** `aa_dyn_score` v1.4, conventions D19 (a–c) and D20 (d).

### A3.2 M4 paired timing (§9; adds validity conditions and fields)
- **Headline (§9.4, unchanged):** per config, speedup = median_engine / median_stock, with the conservative bound min_engine / max_stock.
  - It is labelled "Track A" and with the power-cap value.
  - It is descriptive, with no significance tests.
- **Paired ratios:** the per-rep ratios engine_r / stock_r (median, min, max) are a descriptive, secondary statistic only.
- **Comparator:** the AA-M0 §9.2 fastest stock configuration (`nt`), replayed in the same boot.
  - Only `-nsteps 250000 -resetstep 40000` change, giving 210,000 measured steps.
  - The GRAPH-unset configuration is not re-run (budget ruling (b)), so the report states that the comparator ranking rests on AA-M0.
- **Validity:** a config's headline is of record iff V1–V6 all hold.
  - Otherwise it is reported as "descriptive, conditions not met", with the failing conditions listed.
  - It is never recomputed on a subset. Failed, short, skipped and NOT_RUN legs stay in the table (§9.4, §9.6).
  - **V1:** ≥ 3 OK legs per arm, with the arms interleaved within the config in the pre-planned order, all in one boot.
    - The approved order is config-blocked ABBA: all W7018 repeats (S E E S S E), then all DDAO repeats.
    - Speedups are only formed within a config, so blocking by config keeps §9.3's interleaving.
    - A leg the stock budget skips is `NOT_RUN_BUDGET`.
  - **V2:** every OK leg has ≥ 30.0 s of measured wall time (§9.3). For stock this is the md.log "Wall t" after the reset step; for the engine, the `wall_s` of its measured window.
  - **V3:** one enforced power limit, within 0.5 W, across every telemetry sample of every leg window of the config, and in the before and after samples. The limit is `enforced.power.limit`, or `power.limit` when the driver lacks it.
  - **V4:** every leg window has ≥ 0.73 telemetry samples per second (22 per 30 s) and no gap over 5 s, plus NVML samples just before and just after the leg (§9.5).
  - **V5 (stock identity):** the TPR SHA-256 equals the AA-M0 manifest's; argv and env equal those of the config's AA-M0 `nt` leg, apart from the `-nsteps` and `-resetstep` values and the `-s` path.
  - **V6 (engine identity, §9.5):** all three of these hold:
    - **The shipped ELF:** every engine leg's shipped ELF has the SHA-256 of the config's gated ELF, which is the binary of the run whose receipts gate that system.
      - The gated ELF is per config. Each build embeds an nvcc temp-file name, so a rebuild never has the gated SHA-256. M4 therefore ships each config's gated ELF and never rebuilds (VERA 0721 §3).
      - Normalized-ELF equality across builds is descriptive only.
    - **The physics fields:** the run-summary fields `water_mode`, `pme_mode`, `ewald_mode`, `plain_step`, `nstlist`, `prune_stride`, `rlist_outer`, `rlist_inner`, `rlist_outer_sw`, natoms, ndof and dt equal those of the gated G1 run. A field absent from either run summary fails V6.
    - every leg of the config records the same output cadence (§9.1): nstcalcenergy, nstenergy, nstlog, nsttcouple, nstcomm, and the XTC group and interval.
- **ns/day:** recomputed for every leg as measured steps × dt ÷ measured wall time. A printed value that differs by more than 0.5% is flagged.
- **Claim status (§4 claim rule):** a config is "claimable" iff its headline is of record and the timed binary has G0, G0-T and G1 PASS of record on that system. DDAO also needs G2 PASS, or INCONCLUSIVE with the extension rule exhausted.
  - **Linkage:** each required G0, G0-T and G1 receipt must be linked to the config's timed ELF and timed configuration through the files it cites.
    - Those files must be in the gating run's directory, next to its `bin/aa_md_cli.gz`.
    - That ELF's SHA-256 must equal the timed ELF's.
  - **G0:** the engine JSON it cites (`engine_json_sha256`) has `water_mode`, `pme_mode`, `ewald_mode`, `rlist_outer` and `rlist_inner` equal to the gated run summary's.
  - **G0-T:** each per-spot receipt cites an engine spot JSON (`engine_json_sha256`), and those same five fields match.
  - **G1:** the run summary it cites (`engine_summary.sha256`) has every V6 field equal, and `addendum2.engine_bin.sha256_binary` equals the timed ELF.
  - **Consequence:** a half-mode G0, or a G0 from another build, never counts for a full-mode timing (§4 "on S"; §9.5 "exact binary").
- **Descriptive only:**
  - per-leg busy SM and memory clock medians, power draw, temperature and throttle-reason fractions;
  - the engine/stock clock ratio;
  - the stock arm against AA-M0's 1082.7 and 1049.6 ns/day, which were measured at a different cap.
  - The SM clock is not a condition, because under a power cap it is part of each workload's response.
- **Required `m4_results.json` fields:** those in LYRA's 0657 note §6. Engine legs name their shipped ELF file as `engine_bin`. The scorer BLOCKs on any field that is missing.
- **Implementation:** `aa_m4_score.py` v1.0 (new).

### A3.3 Effect on results already seen
| Run | aa_dyn_score v1.3 | v1.4 | Why |
|---|---|---|---|
| AA-M1 W7018 G1-NVE, G1-NVT | INCOMPLETE | INCOMPLETE | Unchanged: T4 N/A (no LINCS); T5 has 5 frames with step > 0 |
| AA-m1b G1-NVE, G1-NVT | FAIL | FAIL | Unchanged |
| AA-m1c G1-NVE, G1-NVT | PASS | PASS | Unchanged: T5 has 5 frames with step > 0, max 6.43e-6 ≤ 1e-5 |
| AA-m2 DDAO G1-NVE | PASS | PASS | Unchanged: NVE has no T4 or T5 row |

All seven were re-scored with v1.4, and every row status is identical. The AA-m2 partial legs are not of record.

### A3.4 Pins
- `aa_gate_score` v1.3 pins this file's new SHA-256 and the v1.0 + Addenda 1–2 prefix (44,364 bytes, `ab56f3c6…`). It changes no rule.
- `aa_dyn_score` v1.4 (D19, D20), `aa_g0t_score` v1.2 (pin only) and `aa_m4_score` v1.0 pin `aa_gate_score` v1.3.
