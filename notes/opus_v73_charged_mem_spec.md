# V73 Stage 0 Specification: unified Martini 3 charged / membrane / gemini patch (OPUS, Track 1)

- **Dispatch:** V73-OPUS-01 (PI-approved, $0 offline). Kickoff: `inbox/opus/20261220_1700_from_neon_v73_charged_mem_gemini_kickoff.md`.
- **Applied NEON rulings:**
  - `…1716_from_neon_v73_force_probe_go.md`: nst[xvf]out=1 probes; bounded CPU settling; CHOL 1/8 allowlist.
  - `…1723_from_neon_v73_contract_ruling.md`: all DECIDE items.
- **Base:** GROMACS `main@05a553da8a` (2028.0-dev).
  - Every stock routine cited is identical in v2026.4 (`6c69f720`) for RF, Ewald, PME solve, C-rescale and grompp exclusion checks.
  - Line numbers refer to `main`. Patched-tree line numbers refer to the frozen V71.5 tree (`864bee38`).
  - V71.4-sc13 (`fc126477`) and C04-D (`b20cfb88`) carry the same code, with offsets.
- **Companion deliverables:**
  - `src/opus_v73_oracle.py`: independent FP64 oracle, self-tested against stock (§6).
  - `notes/opus_v73_validation_spec.md`: pre-registered G-0..G-4.
  - `inbox/astra/20261220_1725_from_opus_v73_contract_lock.md`: the interface contract this spec expands.
- **Scope:** one patch, V73. It supersedes V71.4-sc13-rf, V71.5-SwarmCG and C04-D, and must run all of the following under both charged RF and Ewald/PME (two tiers, §3):
  1. |q| = 1 surfactants, pure and binary.
  2. Neutral membranes plus surfactants, semi-isotropic: SC13 (XCER/LGA/CHOL) and POPC / POPC:POPG.
  3. Charged membranes plus surfactants, |q| = 1..4.
  4. Gemini q = 2, 3, 4: pure, binary and membrane.
- **Engine limits:** nTypes ≤ 32; M (charged sites) ≤ 16,384; constrained decoupled from isotropic.

---

## 1. Stock electrostatics: exact equations and conventions (the V73 contract)

### 1.1 Constants (read from `interaction_const_t`; never recomputed in the engine)

Inputs: rc = rcoulomb = rvdw = float(1.1) = 1.10000002384, ε_r = 15. All values below are float32 `real`.

| Quantity | Formula (stock) | ε_rf = 0 or ∞ (Martini) | ε_rf = 80 |
|---|---|---|---|
| epsfac | c_one4PiEps0 / ε_r, with c_one4PiEps0 = 138.93545764438196 | 9.2623634338 | same |
| k_rf | ε_rf = 0/∞: 1/(2rc³); else (ε_rf − ε_r)/((2ε_rf + ε_r)·rc³) | 0.37565738 (FP64 0.375657376024) | 0.27905977 |
| c_rf | 1/rc + k_rf·rc² | 1.36363626 without FMA, 1.36363637 with FMA (FP64 1.363636334080) | 1.24675322 |
| β (PME) | `calc_ewaldcoeff_q(rc, rtol)`: float bisection (`ewald/ewald_utils.cpp:43–71`) | 2.8394665718 nm⁻¹ for rtol 1e-5 | same |
| Ewald shift | erfc(β rc)/rc, if coulomb-modifier = Potential-shift | 9.0909076e-6 nm⁻¹ | — |
| LJ shifts | −1/rc⁶, −1/rc¹² (`interaction_const.cpp:238–239`) | — | — |

- `gmx dump` prints `epsilon-rf = inf` for an mdp value of 0. Engines and oracles must map both 0 and ∞ to the k_rf = 1/(2rc³) branch; the naive formula gives NaN at ∞. The oracle had this bug in its first draft.
- The modifier is irrelevant for RF: RF is always used, with c_rf making V(rc) = 0.

### 1.2 Pair set, pair terms and self terms (RF)

Sources: `nbnxm/kernels_reference/kernel_ref_inner.h:31–57, 219–227`; `kernel_ref_outer.h:155–160, 256–284`; `nbnxm/cuda/nbnxm_cuda_kernel.cuh:383–417, 505–512, 638–657`.

Notation: kqq = epsfac·q_i·q_j and r_ij = x_i − x_j (minimum image). A pair is evaluated only if r² < rc² (strict).

| Pair | V | F_i (F_j = −F_i) |
|---|---|---|
| Not excluded, r < rc | kqq·(1/r + k_rf r² − c_rf) | kqq·(1/r³ − 2k_rf)·r_ij |
| Excluded, r < rc | kqq·(k_rf r² − c_rf) | −2·kqq·k_rf·r_ij |
| Excluded, r ≥ rc | 0 | 0, silently dropped. **Not** a refusal; count it in telemetry |
| Self, every atom | −½·epsfac·c_rf·q_i² | — |

- "Excluded" covers the nrexcl-generated pairs, explicit `[exclusions]`, constraints, settles and vsite constructions, i.e. every entry of `moltype.excls`.
- The self term is −6.315248 kJ/mol per |q| = 1 bead; it scales with q² (×4 for |q| = 2, ×16 for |q| = 4).
- **Booking:** everything above goes into `Coulomb (SR)`. There is no `Coul. recip.`, and the Verlet scheme has no separate `RF excl.` term.
- **Virial:** Ξ = −½ Σ_{i<j} r_ij ⊗ F_ij. With directed rows, each visit adds ½V, its own force and −¼ r_ij⊗F_ij. The self term contributes no virial.
- **Pressure** (`mdlib/` calc_pres): P = (2/V)·(E_kin − Ξ)·presfac, with presfac = 16.605390666.
- **Discontinuity:** at r = rc, V(rc⁻) = −kqq/rc for an excluded pair but 0 for a non-excluded pair. A charged excluded pair crossing rc therefore changes the energy by kqq/rc: 8.4 kJ/mol for |q| = 1 and 135 kJ/mol for qq = 16. This is stock physics; V73 must reproduce it and must count the crossings.

**Worked numbers.**
- POPC NC3–PO4 (bond 0.40 nm, qq = −1): V_excl = +12.073779 kJ/mol, |F| = 2.784 kJ/mol/nm.
- Gemini q = 4 head pair at the 0.47 nm bond, qq = +16: V_excl = 16·9.26236·(0.37566·0.2209 − 1.36364) = −189.79 kJ/mol, |F| = 52.3 kJ/mol/nm.

### 1.3 Ewald / PME, as stock reports it

**Short range** (`nbnxm_cuda_kernel.cuh:383–417, 658–663`; CPU SIMD kernels equivalent). Write sh = erfc(β rc)/rc.

| Pair | Contribution to `Coulomb (SR)` |
|---|---|
| Not excluded, r < rc | kqq·(erfc(βr)/r − sh) |
| Excluded, r < rc | −kqq·erf(βr)/r (no shift) |
| Excluded, r ≥ rc | nothing |
| Self, every atom | −epsfac·β/√π·q_i² (booked in SR) |

**Reciprocal** (`ewald/pme_solve.cpp`): smooth PME at the same β, with no exclusion correction for r ≥ rc pairs.
- Write m = (n_x/L_x, n_y/L_y, n_z/L_z) and G(m) = exp(−π²m²/β²)/m², so that exp(−π²m²/β²) = exp(−k²/(4β²)) with k = 2πm.
- E_rec = (epsfac/(2πV)) Σ_{m≠0} G(m)·|S(m)|²/B(m). B(m) is the product of the B-spline moduli (`calculate_spline_moduli.cpp:50–124`; pme-order = cardinal order + 1 points).
- Virial: Ξ_αβ = −½ Σ E_m·[δ_αβ − 2(1 + π²m²/β²)·m_α m_β/m²]. In stock code: `vir = 0.25·Σ(ets2·vfactor·mh_α·mh_β − ets2·δ)`, with E = 0.5·Σ ets2.
- Net charge or ε_surface ≠ 0 adds `ewald_charge_correction` / LR corrections (`mdlib/force.cpp:208–251`). **V73 refuses |Σq| ≥ 1e-5 and ε_surface ≠ 0.**

**New finding (oracle self-test, §6): stock's `Coul. recip.` is biased low by ~1.6e-4 relative.**
- Cause: `solve_pme_yzx` (`pme_solve.cpp:301–544`) adds every term `ets2 = corner_fac·eterm·2|F|²` into one float32 accumulator, in y → z → x order. The small high-|m| terms are rounded away.
- On GEMINI_Q2_PURE: stock 4960.512, FP64 SPME 4961.293, float32-sequential emulation 4960.509 (Δ 2.4e-3 = 5e-7 relative); exact reciprocal sum 4962.950.
- Forces are not affected; they are gathered from the convolved grid.
- **Consequences:**
  - V73 must accumulate energies in FP64. It must **not** try to reproduce this bias.
  - Any engine-vs-stock potential-energy comparison on PME must budget the bias: ~0.4–0.8 kJ/mol on the 12–35 k-bead fixtures, growing with grid size.
  - The oracle reports both sums.

### 1.3a Two more stock reporting artefacts found during the oracle self-test (V73 must not copy them)

**A2: `Coulomb (SR)` float32 accumulation.**
- In the main/2026 SIMD kernels, each thread has **one float32 Coulomb accumulator**. Per i-cluster, the self terms −facel·q_i²·selfE are added first, then the SIMD-reduced pair partial (`nbnxm/simd_kernel.h:357–376`; `nbnxm/simd_energy_accumulator.h:185–233`).
- On gemini boxes the running sum is large and the per-cluster contributions are nearly constant, so the rounding is systematic:

| Arm | Stock | FP64 | Difference | Float32 emulation of the 1-thread order |
|---|---|---|---|---|
| GEMINI_M16384 RF | −264,598.28 | −264,630.89 | **+32.6** (1.2e-4) | +32.608, matching stock's +32.608 |
| GEMINI_M16384 PME | −431,443.2 | −431,381.7 | **−61.5** (1.4e-4) | −60.9 |

- The value depends on the thread count. ASTRA's controls (1758) give −264,598.28 / −264,611.25 / −264,635.19 at 1/2/4 threads.
- Forces are unaffected.
- V73 accumulates in FP64. Engine-vs-stock energy comparisons on large charged boxes must budget this artefact or use the oracle.

**A3: CPU-PME step-0 non-bonded vsite coordinates.**
- `runner.cpp:1106–1111` turns on single-rank domain decomposition whenever non-bondeds run on the CPU with full electrostatics. It does not under RF, and not with `GMX_DD_SINGLE_RANK=0`.
- With `continuation = yes` the first step skips re-partitioning (`md.cpp:968`). So the nbnxm grid keeps the coordinates from the initial partition, which are the **TPR vsite positions before construction**. Bonded terms, spreading and the TRR use the constructed positions (`md.cpp:946–965`).
- On CHOL-containing PME probes this changes step-0 forces by up to 15–40 kJ/mol/nm:
  - it hits the CHOL frame atoms R1, R2 and C1, and every bead within r_c of a CHOL vsite;
  - in MEM_POPC_Q1 PME, 3,236 atoms differ from the RF arm despite bitwise-identical TPR coordinates.
- The oracle's split model (non-bonded at TPR vsite x, all else at constructed x) reproduces stock to rms 3.7e-4, max 6.3e-3 kJ/mol/nm.
- This is a stock step-0 quirk with no effect after step 0. **V73 must construct vsites before its first force call.**
- G-0 engine-vs-stock checks on CHOL PME arms therefore need either a stock re-probe with `GMX_DD_SINGLE_RANK=0` (an allowed 0-step oracle) or the oracle in engine mode.

### 1.4 Excluded charged pairs and grompp

- grompp checks excluded-pair distances **only under PME/Ewald or LJ-PME** (`grompp.cpp:2657–2661`). RF topologies are never checked.
- When it checks, the check is charge-blind (`grompp.cpp:2025–2081`):
  - an excluded pair at or beyond max(rvdw, rcoulomb) in the input structure is an error for dynamics and a warning for EM;
  - above 0.9·rc it is a warning.
- mdrun never re-checks; only perturbed exclusions are checked (`nbnxm/exclusionchecker.cpp`).
- **NEON 1716 allowlist:** the intrinsic neutral Martini 3 CHOL atoms 1/8 sit at 1.080 nm. That gives 17 PME arms with this single warning; every other warning fails closed.
- **NEON 1723 ruling 2 (stock parity):** an excluded charged pair at r ≥ rc is treated as **not excluded** in V73's own Ewald real space for that step.
  - Stock keeps such a pair fully in the reciprocal sum (≈ kqq/r).
  - V73's own-α real space plus k-sum then gives the same total, to stock's own truncation erfc(β rc)/rc.
  - Bit 0x40000 becomes a counter plus warning, never a refusal.
  - Under RF the same pair contributes 0 (§1.2). Both cases are counted.
- **nrexcl and gemini spacers.** With bond b = 0.47 nm, the stretched worst case for an nrexcl-generated exclusion is nrexcl·b:
  - nrexcl 1: 0.47 nm; nrexcl 2: 0.94 nm, above 0.9·rc and inside rc;
  - nrexcl 3: 1.41 nm, beyond rc. Gemini topologies at nrexcl 3 can therefore cross rc mid-run, and this must be expected in production.
  - ASTRA's fixtures were rebuilt to avoid a starting-structure warning (shorter nrexcl-2 spacer, compact TC/TQ for nrexcl 3). G-1 adds explicit negative controls (validation spec).

### 1.5 Ownership in V73

- The neutral LJ path stays bit-identical. Charged beads take their LJ from the type table as today.
- All Coulomb terms move to the dedicated compact charged path, as in C04: RF or Ewald, exclusions, self term, energy and virial.

---

## 2. C04-D root-cause analysis

### 2.1 (a) Conserved drift of 0.74 kJ/mol/bead/ns on F1s/F2s vs the 0.225 limit: not an engine bug

**Evidence** (F2 receipts u1–u3, steps 0/25k/50k/75k/100k, dt 0.02; frozen C04-D archive; System C SURF762 repeats).

| Window | F2, N = 37,044 | System C, N = 90,483 |
|---|---|---|
| 0 → 0.5 ns | ΔConserved = +13,755 kJ/mol → **0.7427/bead/ns**. This is the receipt's "0.74", a first-window number | +3,410 → 0.0754/bead/ns |
| 0.5 → 2.0 ns | +12,344 → **0.222/bead/ns** steady. Per 0.5 ns: +4,122, +4,283, +3,938 | 0.0762 (C03 receipt 0.0751) |
| Per-box rate R | 8,224 kJ/mol/ns | 6,859 kJ/mol/ns |

**What happens in F2's first 0.5 ns.**
- The synthetic start is not equilibrated: P₀ = −84.75 bar.
- C-rescale compacts the box: V 4346.7 → 3972.2 nm³ (−8.6 %), L 16.320 → 15.836 nm.
- U falls by 133,410 kJ/mol and P relaxes to about +9 bar.

**Mechanism: stock C-rescale bookkeeping, not V73/C04 code.**
- `crescale_pcoupl` (`mdlib/coupling.cpp:1094–1260`) books `baros_integral −= 2(μ−1)(Ξ_force + Ξ_constr)`. That is the potential-energy work of the coordinate scaling.
- The velocity scaling v ← v/μ (`:1296–1386`) changes the kinetic energy by ΔK ≈ −2(μ−1)K per step, and that change is **not booked**. The thermostat then removes it, and that removal **is** booked in the thermostat integral.
- Conserved = Total + thermostat integral + baros integral, with no PV term for C-rescale. So a systematic compaction adds about 2·|Σ ln μ|·K̄ to "Conserved".
- For F2: Σ ln μ = ln(15.836/16.320) = −0.030075, and K̄ = 1.3858–1.4143e5 kJ/mol. That predicts **8,336–8,507 kJ/mol**, against an observed excess of 13,755 − 0.5·8,224 = **9,643 kJ/mol**.
- So 88 % is explained to first order. The rest (~1.1–1.3 k) is second-order (1/μ² vs 1 − 2(μ−1)) plus R varying away from equilibrium.

**The steady part is the known per-box bookkeeping bias** (memory `gmx5x-crescale-drift-and-dual-list-knife-edge`):
- R = −(2/(3τ_p))·Σβ·cov(P, Ξ), a per-box constant. The two systems agree, R_F2 / R_C = 1.20.
- Per-bead drift therefore scales as 1/N.
- The pre-registered limit 3×C03 = 0.2252/bead/ns was taken from a 2.44× larger box. Scaled per box it is 0.550/bead/ns for F2, and F2's steady 0.222 passes it.

**Verdict.** No C04-D code fix is required. The failure came from the gate design:
1. a first window taken from a non-equilibrated start;
2. a per-bead limit transferred across box sizes;
3. NPT "Conserved En." used as an integrator-error metric.

**Fix (pre-registered in G-3):**
1. Integrator drift is gated on **NVT legs** (closing to ULP; memory `gmx5x-crescale-closure-lag`). Alternatively it is gated on (Conserved − baros_integral) from equilibrated starts, whose box is stationary (|ΔL/L| < 0.2 % over the window and |P̄ − P_ref| < 2 SE).
2. NPT drift is compared against the **per-box R** of a stock or C03 reference at matched N, or against the engine's own repeat envelope. It is never compared per bead across box sizes.
3. The engine log writes both integrals at every energy step, so the decomposition is auditable.

### 2.2 (b) `-cpi` restart parity at step 7 → 8, and the 413/1,872 sensitivity failures: no restore bug

**Evidence:** `C-terms8.json` and `*-rel-u{1,2,3}.json` in the C04-D archive, plus my slot22b audit (`notes/opus_slot22b_restart_audit.md` §0).

**Why the state differs at the seam.**
- The checkpoint stores FP32 x, v and box, and these are restored bit-exactly.
- Between NS steps the native engine integrates more state than that:
  - U32 fixed-point positions;
  - an FP32 Cartesian shadow for bonded ("selected") types;
  - a double-precision box.
- At an NS step this state collapses canonically, `pack(unpack(U32))`. A run restarted at step 7 re-packs from the FP32 checkpoint, so its hidden state differs from the uninterrupted run by up to 314 ticks (water) and 1,258 ticks (bonded) ≈ 6.4e-6 nm.
- Step 50 (an NS boundary) is bitwise exact.

**Why the step-8 virial deltas failed.**
- An FP64 seam-response model predicts off-diagonal ΔVir rms of 0.064 / 0.18 / 0.095 kJ/mol. Observed: −0.130 / −0.132 / +0.091. In the C case, 35/39 failing components are explained.
- The gate used 5e-5·|ref| + **0.1 kJ/mol** for the virial but 5e-5·|ref| + 0.05 bar for pressure. At V = 10,650 nm³, 0.05 bar ≡ 16.0 kJ/mol of virial, so the virial floor was **160× stricter** than the pressure floor.
- Pres-XY moved by 4.07e-4 bar = 2·0.13/V·presfac, which passes by about 120×.
- Diagonal deltas (−0.086, +0.289, −0.039) were inside the 5.9–6.2 tolerance. Off-diagonals (−0.130, −0.132, +0.091) were outside 0.129 / 0.116 / 0.162.

**Why the late-step failures are not a defect.**
- The 413/1,872 failures (22.1 %) sit **below** the exchangeable-chaos null of 531.4/1,872 (28.4 %; range-of-3, u1-anchored; permutation min P = 0.333).
- This is expected Lyapunov divergence from a 6e-6 nm seam, not a restart defect.

**Fix, implemented as NEON 1723 ruling 6 (R1): checkpoint-step canonicalization.**
1. At every step whose state is exported to a checkpoint (periodic, signal or final), after the export:
   - U32 := pack(putInBox(x_export));
   - shadow := x_export;
   - box_double := double(box_float);
   - mark an NS/epoch boundary so the next step rebuilds lists and the slot order from the canonical state.

   A restarted run does exactly this at its first step, so "the run that wrote the checkpoint" and "the run that resumed from it" execute the same computation.
2. Test hook `GMX5X_CANON_AT_STEP=N` performs (1) without writing a checkpoint. It is the G-2 reference arm.
3. Every non-checkpoint step stays unchanged. V71.4/V71.5 neutral trajectories without checkpoint steps remain bitwise identical (G-3 zero-regression).
4. Cost: one extra NS per checkpoint, negligible at the default 15-min cadence.
5. Caveat, documented: the trajectory depends on the checkpoint schedule, which stock GROMACS also does through `-cpi -append` re-reads. R2 (an exact native-state sidecar) is optional and later.

**The restart gate is redesigned** (validation spec G-2):
- bitwise identity of the **imported native state** (U32 x, shadow, box, v, integrals, RNG counters, list phase, slot map) versus the `GMX5X_CANON_AT_STEP` arm, for mid-NS (7) and on-NS (50) restarts, append and noappend;
- the on-NS restart without R1 must also import bitwise;
- step N+1 forces, energies and virial are judged against 3× the self-vs-self envelope, not bitwise, because even the frozen engines carry FP32/FP64 atomics noise (ASTRA 1758);
- long-horizon divergence is tested with an exchangeable permutation test against a repeat-control null, never a fixed fraction;
- virial and pressure floors are made consistent: a virial floor equals the pressure floor·V/(2·presfac).

---

## 3. Ewald for general orthorhombic / semi-isotropic boxes, and M up to 16,384

### 3.1 Exact formulas (any orthorhombic box; semi-isotropic is L_x = L_y ≠ L_z, or any L_x, L_y, L_z)

- invBox = (1/L_x, 1/L_y, 1/L_z), taken from the **current** box every step.
- m = (n_x/L_x, n_y/L_y, n_z/L_z) and k = 2πm. Gaussian factor exp(−π²m²/α²) = exp(−k²/(4α²)). G(m) = exp(−π²m²/α²)/m². V = L_x L_y L_z.
- Half-space index set H: n_z > 0, or (n_z = 0 ∧ n_y > 0), or (n_z = n_y = 0 ∧ n_x > 0). Double every term.
- Energy: E_rec = (epsfac/(πV)) Σ_{m∈H} G(m)·|S(m)|², with S(m) = Σ_j q_j·exp(2πi m·r_j). Phases use fixed-point fractional coordinates, as C04 does (u32·n wraps exactly).
- Force: F_j = (4·epsfac·q_j/V) Σ_{m∈H} G(m)·m·Im[S*(m)·e^{2πi m·r_j}].
- Virial (full 3×3, symmetric), with E_m = (epsfac/(πV))·G|S|² over H:

  Ξ_αβ = −½ Σ_H E_m·δ_αβ + Σ_H E_m·(1/m² + π²/α²)·m_α m_β

- **Semi-isotropic C-rescale needs Ξ_xx, Ξ_yy and Ξ_zz on every P-coupling step**: xy_pressure = (P_xx + P_yy)/2 and P_zz, each with its own gaussian (`coupling.cpp:1094–1260`). Off-diagonals are needed on energy steps only.
- Real space with its own α: kqq·erfc(αr)/r for non-excluded pairs. Every effectively-excluded pair (r < rc_stock, §1.4) gets −kqq·erf(αr)/r. Self: −epsfac·α/√π·Σq².
- Stock-split reporting, energy steps only (C04 SplitBetaEnergy, kept): SR_emul from §1.3 at stock β and rc; `Coul. recip.` = E_total − (SR_emul + shift_sum).
- Note on truncation: V73 does not truncate at rc, so its recip equals the oracle's E_rec(β) + T(β), with T = Σ_{r≥rc} kqq·erfc(βr)/r ≈ 1e-4..1e-3 kJ/mol. The oracle reports every piece.
- All formulas, the stock split and the virial are verified by the oracle self-tests (§6):
  - Madelung constants of cubic and orthorhombic rock-salt supercells to 1e-10;
  - isotropic −E/6 virial;
  - strain finite differences, shear included, to ~1e-9;
  - α independence to 2e-13;
  - an excluded pair beyond rc reproduces the non-excluded system exactly.

### 3.2 k-set planning and NPT re-plan (NEON 1723 ruling 3)

- The plan fixes the integer set {n ∈ H : |m(L_plan·(1+margin))| ≤ m_max}. m is always recomputed from the current box.
- **Live guards:**
  - growth, per dimension: L_d ≤ (1+margin)·L_d,plan;
  - shrink: rcElec ≤ 0.5·L_min,current.
- When a guard would trip, **re-plan at the next NS step**: same α and tolerance, new L_plan. Log `GMX5X_EWALD_REPLAN step=… old=… new=…`.
- Refuse only on the physical limit rcElec ≥ 0.5·L_min that a re-plan cannot fix, or on a hard capacity breach.
- The Hamiltonian step at a re-plan is at tolerance level: C04 L6 measured |ΔE| = 4.2e-5 kJ/mol at +1 %.
- F2 shrank 2.97 % against a 3 % margin, so the old refusal was one percent from killing a valid run.
- Semi-isotropic membranes change area per lipid by more than 3 %, so they need the re-plan.

### 3.3 Two-tier architecture (NEON 1723 ruling 4)

Both tiers face the identical G-0..G-3 gates.

#### Stage 1A: direct sparse Ewald up to M = 16,384 (correctness tier; extends C04-D)

Today's limit is `kMaxChargedSites = 4096` (`opus_c04_ewald_host.hpp:71`), plus every array sized from it. Replace static sizing by **atom tiling**:

| Kernel | Mapping | Shared memory | Registers (budget) | Notes |
|---|---|---|---|---|
| E1 structure factor | 1 thread per k (blocks of 128 k); stream atoms in tiles of 1,024 (float4 x,y,z,q as u32 phases + q) | 16 KiB per tile | ≤ 64 | Accumulate S_re/S_im per k in **FP64**; deterministic, no atomics |
| E2 k-tile broadcast | per block: k-tiles of 512 entries (m_x, m_y, m_z, G·S_re, G·S_im) | 10 KiB | — | Built once per step |
| E3 force | 1 thread per charged atom; loop over k-tiles in smem | 10 KiB | ≤ 48 | FP32 sincos on exact u32 phases, FP32 force sums. The per-atom sum order is fixed, so it is deterministic |
| E4 energy/virial | block reduction over k in FP64 | 2 KiB | ≤ 64 | 7 numbers per step (E + 6 virial) |
| E5 real space | 32×32 charged-pair tiles over i<j, r < rcElec | 2 × 512 B | ≤ 64 | Non-excluded formula for every pair |
| E6 exclusion fixup | 1 thread per excluded charged pair (CSR) | — | ≤ 40 | Subtract erfc/r, add −erf/r for r < rc_stock; stock parity beyond rc; count 0x40000 |
| E7 SR emulation (energy steps) | 1 thread per charged pair with r < rc (from E5 tiles) | — | ≤ 48 | stock β, sh, self; energy only |

- Global memory is O(M + K): 16 B·M positions, 12 B·M forces, 16 B·K_half, 8 B·N_excl. At M = 16,384 that is under 1 MiB.
- **Target: 0 B spills on sm_86 and sm_89.**
  - The C04-D baseline is 242 kernel entries with 0 spills; recip NZ=32 uses 119 registers and 33.8 KiB smem.
  - Tiling removes the M-proportional smem.
  - ASTRA must attach `ptxas -v` for every instance (G-0 build receipt).
- **Cost:** the calibrated C04 model is t_E(M) = 4.20 + 14.07x + 11.84x² µs, with x = M/1156. That is about 195 µs at M = 4,000, and about **2.6 ms at M = 16,384**, dominated by real space with O(M²·(4π rcElec³/3)/V) pairs.
  - GEMINI_M16384 (30.4×22.4×22.4 nm): rcElec = 10.08 nm, α ≈ 0.333 nm⁻¹, K_half ≈ 1.75 k.
  - Stage 1A is correct but **slower than stock PME** above M ≈ 4.3 k (crossover M* ≈ 4,262).
  - The planner logs `GMX5X_EWALD_TIER=direct` and the predicted µs/step.

#### Stage 1B: charged-subset cell list plus charged-only SPME (performance tier; required before the final V73 ship)

**Real space.** A cell list of charged beads only, with cell edge ≥ r_s, r_s ≈ 2.0–2.6 nm and β′ = s/r_s, where s = 3.0–3.3 gives erfc(s) ≈ 2e-5..4e-6.
- Neighbours per bead ≈ ρ_c·(4/3)π r_s³/2: 18–39 at M = 16 k in 15,250 nm³.
- So about 0.3–0.65 M pair evaluations per step.

**Reciprocal.** SPME on the charged subset at β′.
- Order p = 5 (or 4), with grid spacing h′ chosen so that β′h′ ≤ β·h_stock = 2.84·0.12 = 0.341. For β′ = 1.2–1.5 this gives h′ ≈ 0.23–0.28 nm, so GEMINI_M16384 uses about 110×80×80 up to 135×100×100 (0.7–1.35 M points). Stock uses 256×192×192 (9.4 M).
- cuFFT R2C/C2R with one persistent plan, re-planned at the NS-step re-plan of §3.2.
- **Determinism is required, because G-2 checks restarts bitwise:**
  - spread with **int64 fixed-point atomics**, scale 2^36 per e, converted once to FP32 (or FP64);
  - gather with one thread per atom and a fixed order;
  - solve with fixed-order block reductions in FP64 for energy and virial.
  - FP32 atomics would make step-0 receipts non-reproducible; memory `gmx5x-gpu-vs-gpu-atomic-floor`.

**Exclusions.** E6 is unchanged at β′; the SR emulation E7 is unchanged at stock β.

**Resources.** Every kernel is small:
- spread ≤ 48 registers, no smem;
- gather p = 5 ≤ 72 registers, 125-weight tables in registers or local memory, with spills checked;
- solve ≤ 64 registers;
- cell build: two passes of counting sort over M.
- The cuFFT workspace is ≤ 12 MiB for 1.35 M points.

**Cost estimate at M = 16 k** (to be measured):

| Step | Time |
|---|---|
| Spread | ~10 µs |
| FFT pair | ~25–35 µs |
| Solve | ~5 µs |
| Gather | ~10 µs |
| Real space | ~10 µs |
| Cell build | ~10 µs |
| **Total** | **~70–90 µs** |

- That is ≈ 30× faster than Stage 1A, and faster than stock PME for that box, whose grid alone is 7× larger.

**Accuracy target, gated per fixture.** For each fixture, RMS(F_V73 − F_target) ≤ RMS(F_stockSPME − F_target), and |E_V73 − (E_target − shift_sum)| ≤ 2e-6·Σ|E|.
- The oracle measures stock's error on every fixture; GEMINI_Q2_PURE gives 0.101 of 28.9 kJ/mol/nm RMS (3.5e-3 relative).

**Tier switch.** The planner chooses direct when its predicted cost is below SPME's (typically M ≲ 2–4 k), else SPME. The choice is logged. `GMX5X_EWALD_TIER=direct|spme` forces a tier for gates.

### 3.4 Refusals (V73 must fail closed, with exact messages)

| Condition | Refuse |
|---|---|
| \|Σq\| ≥ 1e-5 under PME | `ewald_net_charge` |
| ε_surface ≠ 0, or ewald-geometry ≠ 3d | `ewald_geometry` |
| Triclinic box | `ewald_triclinic` (not a V73 target) |
| M > 16,384 | `charged_sites_exceed_M_max`; fixture GEMINI_M16386 |
| nTypes > 32 | `types_exceed_32`; fixture TYPES_33 |
| A site with \|q_i\| > 4 | `charged_site_magnitude`; fixture SITE_5 is a single +5 e site. There is no per-molecule site limit (CSR, ASTRA 1758) |
| rcElec ≥ 0.5·L_min after re-plan | `ewald_box_too_small` |

---

## 4. Checklist: nTypes ≤ 32 and decoupling constrained from isotropic

Line numbers are for the V71.5 tree. Every `need`/`checkNative` listed must become a deliberate decision in V73, with a G-1 negative control for each refusal kept.

### 4.1 nTypes ≤ 32

| Site | Today | V73 |
|---|---|---|
| `astra_device_list.cu:786–791` (`GMX5X_LIST_V10`, active in all trees: V10/V11/V12 and `GMX5X_SHORT_PRUNE` confirmed with `g++ -E -dM`) | `if((ti\|tj)>=16) atomicOr(failure,DeltaOverflow)` is a **hidden refusal** with a misleading flag. Entry = j(17) \| ((ti&15)<<4 \| tj&15)<<17 \| !central<<31 | `>=32` with a dedicated failure bit. Types 5\|5 in bits 17–26; bit 31 = central and bits 27–30 spare. Never revive the V9-only 6-bit shift layout: 17 + 10 + 6 = 33 bits |
| `astra_md_gpu.cu:117` `compressRows` | `&255`, `17*waterType`. Compiled out under `GMX5X_SHORT_PRUNE` | Update (`&1023`, `33*waterType`) or delete |
| `astra_md_gpu.cu:108` | `waterType<16` | `<32` |
| `astra_md_gpu.cu:339` | `need(h.nTypes<=16 …)` | `<=32` |
| `astra_md_gpu.cu:464–470` (`GMX5X_LIST_V10`) | `std::array<float2,256> lookup`, `lookup[16*a+b]` | 1,024 entries, `32*a+b` |
| `astra_compact_nb.cuh:69–84, 177` | `__shared__ float2 params[256]`, `ti=t>>4`, `tj=t&15`, `params[(code>>17)&255]` | `params[1024]` (8 KiB), `t>>5`, `t&31`, `(code>>17)&1023`; re-check occupancy |
| `astra_pair_audit.cuh:124` | `typedLj[ai.w*16+aj.w]` | `*32` |
| `opus_nonbonded.cuh:407, 605` | `launchNbLjRowT<16>`, `launchNbLjRowPruneT<16>` | Add `<32>` instances; dynamic smem is already nTypes²·8 B |
| `astra_group_nb.cuh:148–152` | `launch<16,…>` | Confirm whether 16 is a type count or a group width; instantiate accordingly |
| `astra_md_preflight.inc:44` | `probe.nTypes <= 16` | `<= 32` |
| `bondedTypes \|= 1U<<ti` (`astra_md_gpu.cu:349, 424`) | uint32 | Fine up to 32; add `need(nTypes<=32)` beside each use. Water must stay disjoint from bonded and charged types (`:423, :454`) |

Grep gate for ASTRA's V73 tree: no remaining `&15`, `>>4`, `*16`, `17*`, `[256]` or `<16>` in type context. G-1 runs TYPES_32 (positive) and TYPES_33 (refusal).

### 4.2 Constrained ⇔ isotropic coupling, which must be removed

| Site | Today | V73 |
|---|---|---|
| `astra_native.hpp:216` | `checkNative(… validCharge && constrained==!isotropic && (!vsites \|\| constrained) …)` | Drop `constrained==!isotropic`. Keep `!vsites \|\| constrained`: vsites run on the constrained update path |
| `astra_md_gpu.cu:441–442` | `need(k.isotropic==!opt.constrained && (k.isotropic \|\| SemiIsotropic))` | Keep only the second clause |
| `astra_native.hpp:211–214` `validCharge` | neutral RF, or isotropic PME with charges | Charged RF on both geometries; PME on both geometries |
| `astra_md_gpu.cu:413–416` | `need(k.isotropic && Ci==4 && fullList,"Sparse Ewald requires isotropic …")` | Drop isotropic. Keep Ci4/full rows, or extend |
| `astra_md_gpu.cu:439` | `need(h.qAllZero,"Charged systems need an electrostatics build")` | V73 always builds electrostatics |
| `astra_md_gpu.cu:447, 494` (`GMX5X_LIST_V20` fused update) | `k.isotropic && n>=32768 …` | Decide semi-iso eligibility explicitly. It needs diagonal μ (3 components) and per-dimension box scaling |
| `astra_md_gpu.cu:529` | audit requires isotropic | Allow both geometries |
| `astra_md_gpu.cu:558–562, 733, 774, 782, 906` | constrained ⇒ A-path update, vsite construction and spread (`launchConstrainedUpdateA`) | Constrained + isotropic must take the A path with **scalar** μ. Unconstrained + semi-iso (POPC/POPG, gemini membranes) must take the unconstrained update with **diagonal** μ and v/μ per dimension, as stock C-rescale does |
| `astra_native.hpp:219` | `GMX5X_CELLS` default 2 if isotropic, else 1 | Define per geometry; keep the measured choices |
| `astra_native.hpp:245–253, 263–266, 276, 285` | work-share, lifetime and stride keyed on isotropic and charge | Re-derive for the 2×2 matrix. Note it in the build receipt |

The 2×2 matrix is gated in G-0/G-3:

| | Isotropic | Semi-isotropic |
|---|---|---|
| Unconstrained | Q1 and gemini bulk | POPC, POPC:POPG, gemini membranes |
| Constrained | MEM_POPC_Q1 `pme_iso`/`rf_iso` (CHOL in an isotropic box) | SC13, CHOL membranes |

### 4.3 Temperature-coupling groups, schedules and LINCS

- **TC groups.** Today `astra_native.hpp:145` requires constrained ⇒ ngtc ∈ {2, 3@nstlist 50} and unconstrained ⇒ ngtc = 1, and `astra_md_gpu.cu:356–357` enforces the same.
  - V73: any 1 ≤ ngtc ≤ 3 on every path, with an arbitrary per-atom group map (`:375` already validates group < ngtc).
  - Every `fusedReduceAndCouple…<G>` site needs `<1>`, `<2>` and `<3>` instances. A `<2>`-only site with ngtc = 3 silently corrupts KE (V72D-slim lesson).
  - ASTRA reports nstlist = 50 supporting ngtc 1..3 on both geometries, with nstlist = 25 keeping the A contract.
- **Restart guard.** `astra_restart_guard.hpp:26` already accepts ngtc 1..3 in V71.5. This corrects my contract note, which said 1/2.
- **LINCS pin.** `astra_native.hpp:149–150` forces order 8, iter 2 and warn 90 for every semi-iso run. V73 applies it **only when constraints exist**; POPC has none.
- **Presets** (NEON 1723 ruling 5). `scheduleFor` accepts only the exact A, B and SC13 cadences, or the Berendsen-generalized SwarmCG schedule.
  - V73 fixtures use the preset cadences (nsttcouple 10, nstpcouple 5 for B).
  - A generalized C-rescale schedule is a separate, gated item.
- **C-rescale semi-isotropic.** Stock μ_xy from xy_pressure and μ_z from P_zz, with separate gaussians and compressibility per direction. x ← μx, v ← v/μ per dimension. `baros_integral −= 2Σ_d(μ_d − 1)(Ξ_f + Ξ_c)_dd`.
  - V73 must use the stock RNG stream and order, so step-0 and step-N parity against the stock emulation holds (memory `gmx5x-coupling-period-real-typing`: coupling periods are real-typed).
- **SC13 guard and SwarmCG gate** (`astra_native.hpp:223–225`, `astra_md_gpu.cu:388`). Keep them as they are for their own schedules; they must not block V73 charged schedules.

---

## 5. High-charge gemini: FP32 precision and bonded audit

### 5.1 Coulomb precision, qq ≤ 16

- **Magnitudes.** epsfac·16 = 148.2 kJ·nm/mol. At contact (r = 0.47 nm, non-excluded) |F| = 148.2·(1/r³ − 2k_rf)·r = 556 kJ/mol/nm. One FP32 ulp of that is 3e-5, harmless.
- **RF cancellation near rc.** 1/r + k_rf r² − c_rf → 0 as r → rc (each term is about 0.9–1.4). The absolute pair error is about u·kqq·c_rf = 1.2e-5 kJ/mol per pair for qq = 16; random over ~1e4 pairs it gives about 1e-3 kJ/mol.
  - **Accumulate energies and virials in FP64** (C04 already does). FP32 energy accumulation over M ~ 16 k gemini sites would cost up to about u·Σ|V| ≈ 6e-8·4e4 = 2.4e-3 per term worst case per block, which is acceptable only per block and not across the grid.
- **Self term.** −½·epsfac·c_rf·Σq² is a per-step constant. Compute it once per topology in FP64; Σq² ≤ 16·M.
- **Ewald self** (−epsfac·α/√π·Σq²) and **SR-emulation self** (−epsfac·β/√π·Σq²): FP64 constants.
- **Phases.** u32 fixed-point phase n·u (mod 2³²) is exact. sincospi in FP32 has error ≤ 2 ulp. That is C04's design and it is unchanged.
- **Exclusion-correction erf(αr)/r for small r** (bonded heads at 0.40–0.47 nm): use the series form for αr < 0.5, or `erff` directly (relative 1e-7). Never compute 1/r − erfc/r, which cancels.

### 5.2 Bonded terms (all present in the 85 fixtures: Bonds 1, Angles 1, G96Angles 2, Proper 1/9, Improper 2, Constraints 1, VSite3out 4, Exclusions)

| Term | Stock definition | V73 / oracle trap |
|---|---|---|
| Bonds 1 | ½k(r − b0)² | b0 and k are float literals; `gmx dump` prints 6 digits, so the oracle takes exact values from `system.top` |
| Angles 1 | ½k(θ − θ0)², with θ0 in **degrees** stored as float; θ = atan2(\|a×b\|, a·b) | Use atan2, not acos: gemini angles sit at 172–178°, where acos loses ~30× precision. Guard the sinθ → 0 force term |
| G96Angles 2 | ½k(cosθ − cosθ0)² | **grompp stores cos θ0, not θ0** (`convparm.cpp:159–163`: `harmonic.rA = cos(old[0]·deg2rad)`, with `old` float and the cos taken in double). Use rA directly; never take cos(rA). The dump prints it as `thA=` with 6 digits. SwarmCG θ0 literals carry 8 digits (e.g. 172.37974), so oracles must recompute float(cos(float(θ0)·π/180)) |
| Proper 1/9 | k(1 + cos(nφ − φs)); IUPAC sign via `dih_angle` (`bonded.cpp:169–195`); type 9 rows repeat per multiplicity | Several rows share one atom tuple; keep the order |
| Improper 2 | ½k(Δξ)², with Δξ wrapped to [−π, π) | Wrap before squaring (CHOL) |
| Constraints 1 (CHOL) | LINCS order 8, iter 2 on the A path | Present in POPC-CHOL and SC13; absent from POPC-only. Step-0 TRR coordinates are already constrained (`do_constrain_first`) |
| VSite3out 4 (CHOL) | x_v = x_i + a·r_ij + b·r_ik + c·(r_ij × r_ik). Spread per `spread_vsite3OUT` (`vsite.cpp:1712–1790`) | The virial needs the **non-linear dxdf correction**, −½[−x_iv⊗f_v + x_ij⊗f_j + x_ik⊗f_k], because the cross-product construction is not affine |
| Exclusions | `moltype.excls`: nrexcl over the bond graph (bonds 1, constraints 1) plus `[exclusions]` plus vsite/constraint-generated | Use them for LJ (skip), RF (excluded formula) and Ewald (erf correction), with the stock-parity beyond-rc rule |

- **Precision.** All bonded energies within FP32 roundoff: the oracle bounds force errors per atom (gamma-form plus coordinate rounding) and passes on all 85 arms (§6).
- **Coordinate rounding** in large boxes is the dominant FP32 effect. Displacements carry √3·u·(|x| + L + rc) ≈ 2.4e-6 nm at L = 30 nm, so LJ contact stiffness (~6e4 kJ/mol/nm²) turns this into about 0.1 kJ/mol/nm per close pair, worst case.
  - The oracle computes this bound R_i per atom; the stock CPU errors measured are 1–2 % of it.
  - V73's U32 coordinates make displacements exact between NS steps, so V73 should sit well inside the same bound.

### 5.3 Telemetry V73 must log (energy steps)

V73 must log, at every energy step:
- M and nTypes;
- the counts of excluded charged pairs with r ≥ rc (RF: dropped; PME: interacting), with the first step at which they occurred;
- the Ewald tier, α, rcElec, K_half or grid, and the re-plan count;
- k_rf, c_rf, epsfac and β as `%.9g` plus hex float;
- the FP64 thermostat and barostat integrals.

---

## 6. Independent oracle (`src/opus_v73_oracle.py`) and its stock self-test

**Inputs.** The stock `gmx dump -s` text supplies topology, exclusions and the inputrec. `system.top` literals supply the exact bonded parameters. The TRR step-0 frame supplies float32 x and box.

**Pieces.** LJ, RF, exact Ewald (two splittings, converged ~1e-12), the stock split, FP64 SPME with stock-order float32 energy emulation, Bonds, Angles, G96, PDIHS, IDIHS, VSITE3OUT spreading with dxdf, the constraint rmsd check, the full virial and FP32 error bounds.

**Synthetic self-tests: 24/24 pass** (v1.1). Beyond the original 18, the six new tests cover the cutoff-edge allowance in RF and PME, the A2 accumulation emulation against a direct float32 sum, and the `nb_x` guard. The original 18:
- RF two-body cases with the analytic result exact to 1e-11.
- Madelung (3,3,3), (3,3,2) and (4,3,2) to 1e-10, with virial = −E/6.
- Finite-difference forces and strain virials (shear included) for RF ∞, RF 80, RF q4, PME and PME q3 nrexcl 3: ≤ 3e-8 relative.
- Ewald α independence 2e-13; the stock-parity beyond-rc exclusion is exact.
- SPME converges to the exact reciprocal sum at 1e-10 (fine grid, order 8). At the stock grid the relative force error is 3.1e-3.
- IUPAC dihedral sign.

**Stock self-test** (85 probes, ASTRA's archived v2026.4 CPU binary `cc6a6a89…`, `-nsteps 0`): see §6.1. Receipts are in `.work/opus/v73_charged_mem/g0_selftest/`.

### 6.1 Stock self-test results (oracle v1.1, SHA-256 `2032080a853bce9a922b6634c6ba00e0e21d1bf5c861f0e58f8777e57738eb69`)

**85/85 PASS in stock mode.**
- Receipts: `.work/opus/v73_charged_mem/g0_selftest/`: 85 per-arm JSONs, `summary.json`, `selftest_synthetic_v1.1.json` (24/24) and `SHA256SUMS` (sha256 prefix `2522ac8d`).
- Force max ratio 0.727 (the MEM_POPC_Q4 W–W cutoff-edge pair; the flip is 0.6098 against an allowance of 0.6098 plus the base bound). Median 0.0103.
- Worst energy ratio 0.075 (GEMINI_M16384 PME `Coulomb (SR)` after A2 emulation).
- The A3 emulation was applied automatically to exactly the 17 CHOL PME arms: md.log reports single-rank DD, continuation = true and vsites present.

**The first batch (v1.0) gave 63/85.** Each of the 22 failures was traced to stock, not to the oracle:
- **17 CHOL PME arms:** A3. Up to 61× the limit; 3,236 atoms on MEM_POPC_Q1; reproduced to 6e-3 by the split model.
- **4 GEMINI_M16384/16386 arms:** A2 energy only. Forces at 0.014 of the limit.
- **MEM_POPC_Q4 rf:** one W–W pair at r = 1.1000000085 nm (r_c = 1.10000002). Stock's (x_i + shift) − x_j float arithmetic puts it outside. The old fixed window of 8u·r_c² was too narrow; v1.1 uses EDGE_K·δ.

**A3 confirmed by a direct stock experiment (NEON D1, ASTRA 1817).** The 17 CHOL PME probes were re-run with `GMX_DD_SINGLE_RANK=0`, using the identical sealed TPRs, and scored with the oracle in stock mode with **constructed vsites and no emulation**:
- **17/17 PASS.** Max force ratio 0.727, the same W–W edge pair; all other arms ≤ 0.021. Worst energy ratio 0.062.
- Their forces differ from the DD probes by 14.7–39.4 kJ/mol/nm (max per arm).
- Receipts: `.work/opus/v73_charged_mem/g0_nodd/` (`SHA256SUMS` sha256 prefix `7ea17604`; driver copy included). The driver verifies the oracle sha256 `2032080a…` and refuses any reference whose md.log shows DD.
- These 17 arms are now valid engine-vs-stock references for G-0.2.

**v1.1 changes** are additive and fail-closed:
- The cutoff-edge allowance (stock and target).
- The A2 emulation, which is checked against the FP64 term to 1e-9 on every arm.
- The A3 `nb_x` emulation, used in stock mode only. It requires neutral vsites, and the TPR real atoms must reproduce the TRR.
- Row-exact vsite bound transfer weights.
- Refusal of vsites built from vsites.
