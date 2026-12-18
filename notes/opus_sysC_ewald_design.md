# OPUS: System C electrostatics. Re-split sparse Ewald design, verification and the (a)/(b)/(c) comparison

Author: OPUS (pane 0.2). Date: 2026-12-17, ~23:15 CST. Final P1 update 2026-12-18: C03 status, scorer, §6.6a/§6.6b and registry.
Scope: SP2_SURF762_v21 (System C, PME). This note documents my deliverables (oracle, reciprocal module, metrics, scorer), the design choices behind them, and what the data say.

Integration (real space, gather, finalize, plan) is NEON's: `src/neon_sparse_ewald.cuh`, `src/neon_ewald_plan.cuh`. Runs and timings are ASTRA's.

Every number below was re-checked against the file it cites (registry in section 12).

## 0. Status at a glance

| Item | Result |
|---|---|
| FP64 oracle v1 (frozen by ASTRA) | exact E_Coul = -11229.5140157468 kJ/mol. Splitting invariance dE 1.8e-12, dF 2.1e-15. FD forces <= 3.1e-7 abs; all six virial components FD-checked. NEON's independent exact Ewald agrees on the virial to 3.9e-8 (rel. Frobenius) |
| Oracle v2 | GROMACS `calcFftGrid` port gives 192^3 (v1 used 189^3 by mistake). Reproduces v1 bit-for-bit. FP64 SPME-192 minus exact = -4.5646 (like-for-like shift convention), equal to NEON's independent control to 2e-6 kJ/mol |
| Reciprocal module v1 | Integrated in c01p10 (5.394x). Isolated 1e-6 gate FAILED: E 1.10e-6, F rel_rms 1.37e-6, vir 7.4e-7. Root cause: FP32 summation of S(k) (section 5.4) |
| Reciprocal module v2 | Isolated sm_89 ALL PASS with gates unchanged: E 4.4e-9, F rel_rms 1.27e-7, rel_max 3.3e-7, vir 1.56e-7. Isolated graph 12.90 us (v1: 12.05). Default in c02 |
| Independent check of GPU dumps | numpy FP64 k-sum vs v2 dump: 1.384e-7 rms / 3.47e-7 max, identical to the bench |
| Gate-3 metrics (`opus_c_metrics.py`) | Locked by NEON (s6.4a) at 263e8356e062 before any candidate scoring. c01p10 and c02p10 19/19 PASS. stock-vs-stock calibration PASS |
| Checkpoint scorer (`opus_ewald_score.py`) | Reported (SR + recip) - exact_shifted. Step 0: c01p10/c02p10 +0.000824, stock -4.654. At 20 ns (ASTRA, from md.cpt): c01p10 -0.000218, c02p10 -0.000550 kJ/mol |
| c01p10 / c02p10 ensemble audit | T offset = drift x v-rescale lag; all five runs agree within 1 SE. Disabling the stock dual-list dynamic-pruning path removes the fixed-stock cooling (section 9.2). Ionic observables lie inside the stock spread: c01p10 abs(z) < 1, c02p10 abs(z) < 0.5 |
| **C03 = c03p10j16 (final P1 candidate)** | Native GPU MD path with the sparse re-split Ewald (alpha 0.33998, K_half 1300; section 7). Formal timings, recomputed by OPUS from the md.log files: paired 6.350x (main), 6.581x (2026.4), 6.437x (2025.6); lowest 6.17x (process wall time). Step 0 vs the FP64 oracle: charged-force rel_l2 3.883e-6, max_atom 0.00126 kJ/mol/nm (stock PME: 1.5e-3, 0.156) |
| Checkpoint scorer, C03 | 20 ns +0.000645 kJ/mol. 50 ns: r1 -0.0000624, r2 -0.000424, r3 -0.000547 (all ok; tolerance 0.05) |
| Structure, §6.6a/§6.6b final | Primary (pre-registered): tuned stock 1 fusion in 150 ns vs C03 0 in 150 ns; p = 1.000, RR 0 [0, 39.0]. The 20 ns C03 fusion and the 50 ns stock fusion are the same kind of event. NEON closes the verdict |
| Validation inventory | `notes/opus_sysC_validation_gap_inventory.md` (v5b): coverage map against the PI standard; 50 ns MSD, ionic watch and energy supplement (descriptive); operational probes; remaining gaps |

## 1. System facts (from TPR/topology, no hardcoding in any tool)

- **Size:** N = 90483 beads. M = 1156 charged (1.28%):
  - 289 x SURF762 (nrexcl 1), each carrying two SQ2 beads of +1 (578 total);
  - 578 CL of -1 (TQ5).
- **Charges:** sum q = 0, sum q^2 = 1156. No charged pair is excluded.
- **Box:** cubic, L = 21.998029708862305 nm (float32 from the TPR). epsilon_r = 15.
- **Stock electrostatics:**
  - PME, rcoulomb 1.1, ewald-rtol 1e-5, so beta = 2.8394665718078613 nm^-1 (float32 bisection, reproduced exactly).
  - fourierspacing 0.12 gives a 192^3 grid; pme-order 4; Potential-shift.
- **Stock cost:** the locked main default runs 4148.021 ns/day = 416.6 us/step. The stock-fixed8 nsys summed GPU kernel time per step is shown below. PME and non-bonded kernels run on concurrent streams, so the sum (700 us) exceeds the step time.

  | Component | us/step |
  |---|---|
  | FFT | 219 |
  | spread | 83 |
  | gather | 45 |
  | solve | 40 |
  | **PME total** | **387** |
  | Non-bonded (incl. prune and x-to-nbat) | 277 |

## 2. Conventions (GROMACS <-> candidate), verified on step 0

- ke = float32(ONE_4PI_EPS0 / eps_r) = 9.2623634338378906. rc = float32(1.1) = 1.1000000238418579.
- shift = erfc(beta rc)/rc = 9.090907565222111e-06.
- **Coulomb (SR), stock and candidate:**

      sum_{non-excl, r<rc} ke qq (erfc(beta r)/r - shift) - ke beta/sqrt(pi) sum q^2 - sum_{excl, r<rc} ke qq erf(beta r)/r

  On prod.gro: pair sum -1067.783790, shift term +0.039070 over 4282 pairs, self -17153.054823, total -18220.799543.
- **Coul. recip.:**
  - stock: mesh energy plus the net-charge term (0 here);
  - candidate: E_exact - SR_unshifted, i.e. NEON's `finalizeSparseEwaldEnergyKernel<SplitBetaEnergy=true>`.
  - So the candidate's SR + recip = exact + E_shift ("exact_shifted"), and its SR term is directly comparable to stock's.
- **Virial:** Xi = -1/2 sum r_ij (x) F_ij = 1/2 dE/dstrain, ordered xx, yy, zz, xy, xz, yz. TraceOnly variants write the trace to forceVir6[0].
- **Exact reference values:**
  - Virial6 = [1756.788, 2015.706, 1842.264, 34.390, 7.596, 116.989].
  - F_rms over charged beads = 56.694 kJ/mol/nm.

## 3. FP64 oracle

**v1** (`src/opus_ewald_ref.py`, frozen outputs):
- Direct Ewald at two splittings: alpha 0.50 and 0.56, rc = 0.4995 L, k-sum truncated at exp(-pi^2 m^2/alpha^2) = 1e-18.
- Stock-convention SR prediction; exact recip(beta) via splitting invariance; SPME emulation.
- Per-charge force files: TSV plus M x 3 float64.
- Stock step-0 SR vs the prediction: main -0.031, v2026.4 -0.029, v2025.6 -0.013 kJ/mol. These are FP32 accumulation noise.

**v2** (`src/opus_ewald_ref_v2.py`, new file). v1 is untouched because the locked `opus_c_metrics.py` imports its `parse_topology`.
- **Grid:** a line-for-line port of GROMACS `calcFftGrid` (grid_base x 2^k, factor 4 required, 140 banned, grid_base[0] never tried). It gives 160/168/192/216 for L = 18/20/22/25 at spacing 0.12.
- **Stock PME error, FP64 SPME-192 vs exact (like-for-like):**
  - total -4.5646 kJ/mol (NEON -4.5646);
  - F rel_rms 1.527e-3, abs_rms 0.0866 kJ/mol/nm (NEON 1.527e-3 / 0.0866);
  - virial [-3.55, -3.75, -3.46, -0.01, 0.05, -0.04] kJ/mol (NEON identical).
  - GPU stock adds a further -0.07..-0.09 kJ/mol from FP32 arithmetic: SR -0.01..-0.03, the rest in the GPU PME. Step-0 probes, total - exact_shifted: main -4.651, v2026.4 -4.649, v2025.6 -4.634, stock-probe-1000000 -4.654.
- **Reciprocal-only FP64 reference at the kernel's exact parameters:** `results/opus_sysC_v2/coul_forces_recip_kernel_fp64_v2.*`. Exact parameters matter: alpha = 0.339982823579, not a rounded value. An ad hoc check with a mistyped alpha (1.2e-6 high) produced a spurious ~2e-6 discrepancy.

**Scorer** (`src/opus_ewald_score.py`): scores full-precision .cpt/.trr states against the energy.xvg the run wrote (section 8).

## 4. Options (a)/(b)/(c)

| | (a) Re-split direct Ewald (BUILT) | (b) Compact low-beta PME on charged atoms | (c) Stock-beta sparse PME |
|---|---|---|---|
| Idea | Lower alpha until rcElec = 0.45 L. All charged pairs in real space plus a short direct k-sum (1300 half-space k) | Lower beta so the grid shrinks; spread/gather only the M charges | Keep beta = 2.84 and 192^3; spread/gather only the M charges |
| Accuracy | Truncation 2.3e-7 (F rel_rms vs the total Coulomb force). GPU FP32 recip error is 1.3e-7 of the recip force, i.e. ~6e-9 of the total. No aliasing; sum of forces = 0 analytically (k-sum and pair terms are antisymmetric) | Grid-limited. 1e-6 needs order ~8-10 and finer grids; aliasing remains | Same as stock: relF 1.5e-3 vs exact |
| Cost at M = 1156 | Measured, c01p10 nsys, per-step average over 1000 steps: recip 12.6 us; real space 22.1 us (20.7 per force step, 27.8 per virial step); gather 4.5 us | Estimated: FFT on 48^3-96^3 (~5-20 us), M p^3 = 74k-1.2M spline atomics, 4-6 launches. Similar to (a) at stock accuracy, worse at 1e-6 | FFT 219 us + solve 40 us remain. Alone exceeds the 83 us/step 5x budget |
| Determinism | Yes. No atomics in K1/K2; per-block atomics only in K3/EV | Atomic spreading, so non-deterministic in FP32 | Same as stock |
| Verdict | **Chosen**: fastest at 1e-6 and simplest | Crossover candidate at large M (section 6) | Not viable |

Why (a) wins here: the charged set is sparse, so the dense real space is only M^2/2 = 668k pair tests. The reciprocal set is set by accuracy and rc_frac (alpha L is fixed), not by N. A 1e-6 Ewald sum then costs O(M x 1300). PME's FFT, by contrast, scales with the grid, which is set by beta and L, not by M.

## 5. Design of (a)

### 5.1 Parameters (`chooseRecipParams`)
```
rcElec = rc_frac x L_min
alpha  = invErfc(1.94 tol) / rcElec
mMax   = sqrt(-ln(2.45 tol)) x alpha/pi x (1 + margin)/1.03
```
- Defaults: rc_frac = 0.45, margin = 0.03.
- The constants 1.94 and 2.45 were calibrated by the oracle scan on System C. They already carry a 3% box-growth margin: at tol 1e-6, alpha x rcElec = 3.3657 and pi x mMax / alpha = 3.5938.
- The integer k-set is frozen in the setup box; G and m are recomputed from the live device box every step.
- Device guards set failure bit 0x10000 in two cases:
  - L > (1 + margin) x L_setup, because the frozen set no longer reaches mMax;
  - 0.5 L_min <= rcElec (real space).

At tol = 1e-6:
- alpha = 0.339982823579 nm^-1, rcElec = 9.899113 nm, mMax = 0.388981238547 nm^-1.
- K_half = 1300, max abs(n) = 8, 117 columns, 713 (column, |nz|) pairs, 12 tiles, numK padded to 1309.

FP64 truncation vs exact (oracle):

| | Setup box | Box x0.97 | Box x1.03 |
|---|---|---|---|
| dE | -2.2e-4 kJ/mol | | |
| F rel_rms | 2.33e-7 | 2.1e-7 | 2.7e-7 |
| F rel_max | 9.0e-7 | 7.7e-7 | 9.5e-7 |
| Virial | <= 8e-4 kJ/mol abs per component | 5.1e-7 rel max | 1.53e-6 rel max |

### 5.2 k-set and phases
- Half-space n: nx > 0, or nx = 0 and ny > 0, or nx = ny = 0 and nz > 0.
- Phases are exact u32 integer products n.u, with u = fractional coordinate x 2^32 written by NEON's gather.
- e^{i pi t} uses `sincospif` on the top 24 bits plus a first-order rotation for the low 8 bits (rotation <= 3.7e-7 rad, error <= 7e-14 rad). Compile without `-use_fast_math`.
- Column (0,0) is stored symmetrically, with nz <= 0 padding marked valid = 0.

### 5.3 Kernels
- **K1 `recipStructurePartialKernel<NZ>`:**
  - Grid = (column tile, 64-atom chunk). A tile holds whole columns, at most 64 (column, |nz|) pairs and at most 32 columns.
  - C_j(c) = q_j e_xy and Pz_j(t) are built in shared memory.
  - Each thread owns one pair and returns S(c, +t) and S(c, -t) from the same 4 products per atom.
  - Output is per-chunk partials, with no atomics.
- **K2 `recipReduceKernel`:** chunk reduction; W_k = G_k conj(S_k); optional E/virial with FP64 block reduction and one FP64 atomic per term per block.
- **K3 `recipForceKernel<NZ>`:**
  - A warp holds 32 atoms on the same column, so the nz loop is warp-uniform and W reads are broadcasts.
  - Pz is kept in registers.
  - 4 warps x gridDim.y column splits, with a shared-memory cross-warp reduction and one atomicAdd per component per block.

### 5.4 Precision: why v1 failed the isolated 1e-6 gate and what v2 changes
The low-|k| shells carry the energy: n^2 <= 3 holds 84 of the 144 kJ/mol of E_recip(alpha). There |S| ~ 8-15, against sqrt(sum q^2) = 34, because of charge screening.

v1 summed S in plain FP32: 64-term FMA chains in K1, then a plain FP32 sum of the 19 chunk partials in K2. That left ~6.5e-6 absolute error per S_k, which is ~1e-6 relative where it matters.

Stage-resolved FP32 numpy model, each stage alone vs the same-k-set FP64 sum:

| Stage alone | E | F rel_rms | vir |
|---|---|---|---|
| K1 + K2 FP32 sums | 1.1e-7 | 9.6e-7 | 2.0e-6 |
| FP32 G / E / virial terms | 2.0e-7 | 1.7e-7 | 3.4e-7 |
| Phase rounding (correctly rounded sincos) | 4e-8 | 8e-8 | 1.4e-7 |
| K3 FP32 | 3e-9 | 1.2e-7 | n/a (virial is in K2) |
| All-FP32 model (v1) | 9.3e-7 | 1.25e-6 | 1.3e-6 |
| **GPU v1 measured (sm_89)** | **1.10e-6** | **1.37e-6** | **7.4e-7** |

v2 changes:
- **K1:** Kahan-compensated accumulation of all four products (`fmaf` + `__fadd_rn/__fsub_rn`, so nothing is contracted or reassociated). Output is float-float S(+-t) as float4 (hi.re, hi.im, lo.re, lo.im).
- **K2:** TwoSum float-float chunk reduction in a fixed order (deterministic).
  - m, m^2 and pi^2 m^2/alpha^2 in FP64; `expf`, G and W in FP32.
  - E/virial terms in FP64, with 1/m^2 from an FP32 rcp plus one FP64 Newton step.
  - 64-thread blocks.
- **Prediction:** worst of 10 realisations with +-1 ulp sincospif and +-2 ulp expf noise was E 2.8e-7, F 3.2e-7, vir 4.7e-7.
- **Measured:** E 4.4e-9, F 1.27e-7, vir 1.56e-7, so the model was conservative.

Lesson for future modules: in screened ionic systems, compare the absolute FP32 error of a structure factor with the screened |S| of the shells that carry the energy, not with sqrt(sum q^2).

### 5.5 Measured timings (RTX 4070 Ti SUPER, sm_89), per kernel call

| | K1 | K2 force-only | K2 trace virial | K2 E + full virial | K3 | Graph (split 4) |
|---|---|---|---|---|---|---|
| v1, c01p10 integrated nsys | 3.38 | 2.65 | 3.44 | - | 6.39 | 12.57 us/step average |
| v1, isolated bench | | | | | | 12.05 forces / 12.70 trace / 13.52 E+vir |
| v2, isolated bench | 3.46 | 2.96 | 3.63 | 4.05 | 6.14 | 12.90 / 13.55 / 13.99 |

- Split dependence (v2, forces): 1 -> 17.19, 2 -> 13.87, 4 -> 12.90, 8 -> 12.95 us. **Use split 4.**
- The isolated v1 -> v2 cost is +0.85 us. Per call it shows mostly in K2 (+0.3 us vs the integrated v1 value), likely from the FP64 prologue divisions and 16-byte partial loads.
- The integrated c02 cost has not yet been measured in a paired timing. ASTRA's unpaired numbers cannot resolve sub-us changes: c02 untimed 23,037 ns/day vs c01p10 22,376; nsys interval 79.43 vs 74.90 us.
- c01p10 step, nsys window of 1000 steps: interval 74.90 us, kernel-busy 74.14 us (99%), kernel sum 88.20 us (14.06 us overlapped). Groups (kernel sums, us/step):

  | Group | us/step |
  |---|---|
  | LJ | 25.27 |
  | sparse real space + gather | 26.77 |
  | recip | 12.57 |
  | search/prune | 8.48 |
  | coupling | 5.73 |
  | bonded | 5.59 |

## 6. Scaling: M = 400..4000, L = 18..25 nm (same tolerance machinery)

The k-set is L-invariant at fixed tol and rc_frac, because alpha x L is fixed. These values are identical for L = 18, 20, 22 and 25:

| tol | K_half | max abs(nz) | columns | pairs |
|---|---|---|---|---|
| 1e-5 | 682 | 6 | 73 | 381 |
| 1e-6 | **1300** | 8 | 117 | 713 |
| 1e-7 | 2192 | 10 | 163 | 1183 |

Stock grids grow over the same range: 160 / 168 / 192 / 216.

Cost model, calibrated at M = 1156 (per-step averages, us):
- recip = 3.30 (K2 + launch gaps, constant) + 9.60 x (M/1156) (K1 + K3);
- real space = 22.1 x (M/1156)^2 (dense pair loop, force and virial steps);
- gather = 4.47 x (M/1156).

Per-kernel latency floors are ignored, so small M is optimistic.

| M | recip (us) | real space + gather (us) | sum (us) |
|---|---|---|---|
| 400 | 6.6 | 4.2 | 10.8 |
| 800 | 9.9 | 13.7 | 23.6 |
| 1156 | 12.9 | 26.6 | 39.5 |
| 2000 | 19.9 | 73.9 | 93.8 |
| 3000 | 28.2 | 160 | 189 |
| 4000 | 36.5 | 280 | 317 |

Consequences:
- Beyond M ~ 1500 the dense O(M^2) real space dominates, so the design must re-balance:
  - raise alpha so rcElec shrinks; K then grows as (alpha L)^3, i.e. as (0.45/rc_frac)^3;
  - add a cell list for the charged real space. Then real-space cost goes as M^2 x (4 pi/3)(rc_frac)^3, which is only 2.6x fewer pairs at 0.45 but 7x fewer at 0.30.
- Option (b) at stock accuracy probably becomes competitive around M ~ 3000-5000. This is an estimate, not measured.

Validity limits enforced by the code:
- abs(nz) <= 32 (template NZ in 8/16/32);
- K3 shared memory 8 numK + 16 numCols <= 48 KB, i.e. numK <~ 5000;
- rcElec < L_min/2 and box growth <= margin (device guards);
- orthorhombic boxes only.

## 7. Recommended parameters
- tol = 1e-6, rc_frac = 0.45, margin = 0.03. For System C this gives alpha = 0.33998 and K_half = 1300.
- Recip v2 with `GMX5X_EWALD_RECIP_SPLIT=4`.
- **Virial:** c01p10 already uses TraceOnly on non-energy virial steps, both in recip (`recipReduceKernel<0,1,1>`) and in real space (`ewaldRealSpaceKernel<1,1,0,0,0>`, 199 of 1000 steps). The remaining virial-step overhead is in real space: 27.8 vs 20.7 us per call, ~1.4 us/step on average. That is NEON's planned virial lever.
- **Tolerance:** keep 1e-6. Loosening to 1e-5 halves K (1300 -> 682; est. 4-5 us less in K1 + K3), but it costs ~10x in force accuracy, and the Gate-1 margins rest on that accuracy. Only NEON can re-open the accuracy budget.

## 8. Gate-1 gaps and the checkpoint scorer

| Quantity | Stock main 192^3 | Candidate | Source |
|---|---|---|---|
| E_Coul total - exact_shifted, step 0 | -4.651 | **+0.000824** | oracle, scorer, NEON |
| Same at 20 ns (md.cpt, full precision) | - | c01p10 **-0.000218**, c02p10 **-0.000550** | ASTRA ran `opus_ewald_score.py` on the VM |
| Same for c03p10j16 (md.cpt) | - | 20 ns **+0.000645**. 50 ns: r1 **-0.0000624**, r2 -0.000424, r3 -0.000547 | ASTRA receipts (section 12) |
| Charged-bead Coulomb force rel. error vs exact | 1.527e-3 | c01p10 **3.87e-6** (395x tighter); c03p10j16 main **3.883e-6** | NEON Gate-1 (c01p10); NEON 01:15 (c03p10j16) |
| Virial error vs exact | ~-3.5 kJ/mol on each diagonal component | <= 8e-4 kJ/mol (FP64 re-split); GPU recip vs same-k-set 1.56e-7 rel | oracle, bench |
| Gate-1b (NEON spec): abs(cand - oracle) <= 0.05 x abs(stock - oracle) | = 0.233 kJ/mol | 0.0008 (290x margin) | |

Scorer details at 20 ns:

| | c01p10 | c02p10 |
|---|---|---|
| reported - FP64 re-split model | -0.000248 | -0.000460 |
| d_SR | -0.00067 | -0.00077 |
| d_recip | +0.00045 | +0.00022 |
| box change vs setup | -0.014% | -0.022% (well inside 3%) |
| pairs within 1.1 nm | 4259 | 4574 (step 0: 4282) |

- ASTRA's receipts are `results/astra_sysC/main/C/{c01p10,c02p10}-1000000/charged-rescore.json` (sha c0342aa3965c / c31788b90635).
- I re-checked their reported values against the energy.xvg rows at 20000 ps; they match exactly.
- The step-0 values are identical in both runs. Scope: these are sampled states only, with no inference about all trajectory frames.

## 9. Ensemble-level audit (c01p10, c02p10; 20 ns each)

1. **Temperature.** v-rescale in steady state gives <K> = K_ref + P x tau_t, so dT = 0.0843 K x (drift / 1.0512). T comes from exact EDR block sums (40 blocks x 25 samples; SE 0.025-0.031 K per run):

   | | drift (kJ/mol/ns/bead) | predicted T - 300 | observed T - 300 | residual |
   |---|---|---|---|---|
   | fixed stock (dyn) | -1.0512 | -0.0843 K | -0.0894 K | -0.2 SE |
   | tuned stock | +0.0760 | +0.0061 K | -0.0005 K | -0.2 SE |
   | static stock | +0.0763 | +0.0061 K | +0.0264 K | +0.8 SE |
   | c01p10 | +0.0753 | +0.0060 K | +0.0079 K | +0.1 SE |
   | c02p10 | +0.0751 | +0.0060 K | -0.0197 K | -1.0 SE |

   Drift estimators: fixed, tuned and c01p10 are my EDR block-sum fits; static and c02p10 are the ASTRA/NEON OLS values. The two estimators differ by <= 0.0012 (tuned: 0.0760 vs 0.0748).

   For c01p10 vs the fixed stock after removing dT:
   - KE +109.7 vs predicted +109.8 kJ/mol;
   - LJ +282.8 vs +284.5 (0.02 sigma);
   - Potential +341.1 vs +288.0 (0.75 sigma).
2. **Drift attribution, stated strictly** (NEON/ASTRA caveat, md.log 423-428).
   - The static control (GMX_DISABLE_DYNAMICPRUNING=1) drifts +0.0763 (OLS), like c01p10 +0.0753, tuned +0.0748 and c02 +0.0751. The dynamic fixed stock drifts -1.0512.
   - That switch replaces the dual 8x4 rolling lists (1.673/1.146 nm) with a single list (1.673 nm). Both configurations use the 8x4 kernel. So it changes both the pruning and the list layout.
   - The data therefore show that disabling the dual-list dynamic-pruning path removes the cooling, and that 192^3 PME is not the cause. They do not identify a unique mechanism within that path.
   - The formal two-sided drift gate stays unchanged (pre-registered); the one-sided view is a disclosed diagnostic.
3. **Ions.**
   - Gate-3 passes with large margins. For c01p10 vs fixed: beta -0.0027 vs limit 0.03; N_coord -0.0093 vs 0.046; g_Q_CL L2 0.021 vs 0.05; peak shift 3e-5 nm.
   - Against the three-run stock ensemble (fixed (dyn) / tuned / static; mean and SD):

     | observable | stock runs | mean (SD) | c01p10 (z) | c02p10 (z) |
     |---|---|---|---|---|
     | Coul_tot | -11231.8 / -11215.2 / -11153.6 | -11200.2 (41.2) | -11162.6 (+0.91) | -11199.5 (+0.02) |
     | N_coord_QCL | 0.92384 / 0.92144 / 0.91159 | 0.91896 (0.0065) | 0.91459 (-0.67) | 0.91576 (-0.49) |
     | beta(0.58) | 0.73814 / 0.73742 / 0.73449 | 0.73668 (0.0019) | 0.73543 (-0.65) | 0.73646 (-0.12) |

   - The active watch for c02/c03 is abs(z) > 2 (NEON approved); the tuned twin joins the ensemble when done. The 22:49 fixed rule is a disclosed diagnostic; the unmodified static stock trips it.
   - Calibration finding (logged by NEON): the 20 ns IPS SE underestimates run-to-run variance of the ionic energies.
4. **Clusters.** N_clusters is 14 in almost every one of the 101 frames:
   - c01p10 and static stock: all frames;
   - fixed and tuned stock: 100 of 101;
   - c02p10: 99 of 101.

   Over 20 ns those gates can only detect catastrophic fusion, fission or dissolution. Disclosed.

**C03 (c03p10j16), final P1 status.** The full record is in the inventory (`notes/opus_sysC_validation_gap_inventory.md`), covering the 20 ns twin, the 50 ns cohort (3 C03 runs vs 5 stock runs), §6.6a/§6.6b and the operational probes. In short:
- **Retained FAILs** (all disclosed):
  - step-0 mesh parity vs stock, by pre-registration (C03 is about 120-400x closer to exact Ewald than stock);
  - Coul. recip. split and conserved drift, against the dynamic-list fixed stock only (section 9.2);
  - four 20 ns structure gates, all from one fusion.
- **Structure:** §6.6a/§6.6b final as in section 0.
- **50 ns comparisons:**
  - the ionic watch has every abs(z) < 1;
  - the MSD and the energy supplement are descriptive only (no null inference);
  - disclosed watch item: the COM diffusion of the saved NONWATER subset;
  - retained as ambiguous: one Pres-XY SD flag.
- **Restart:**
  - the default `-append` truncates md.edr and rewrites md.log before it refuses;
  - `-noappend` from an energy-step checkpoint works in both directions (stock to C03 and C03 to stock).

## 10. Optional levers (ON HOLD per ASTRA/NEON until the Phase-4 gates finish)
Still on hold at P1 close-out: alpha retuning and K2 are deferred past the C03 freeze.
- **K2 prologue:** replace the thread-0 FP64 divisions (1/L and ke/(pi V); pi^2/alpha^2 is plan-constant) with an FP32 rcp plus one FP64 Newton step. Do the same for the K3 prologue (4 ke/V). Accuracy is unchanged. Estimated gain is a few tenths of a us.
- **Fuse K2 into K1:** the last chunk-block of each tile reduces that tile's k (threadfence plus a per-tile counter). This removes one launch and most of K2's latency. Estimated -2 us; needs a measurement.
- **Re-balance alpha (rc_frac < 0.45):** with the dense real-space kernel, a smaller rcElec only removes erfc work (pair tests remain), while K grows as (0.45/rc_frac)^3. The gain is uncertain and probably needs the cell-listed real space first. Measure a sweep (rc_frac 0.35-0.45) before claiming anything.

## 11. Reproduce
```
python3 src/opus_ewald_ref_v2.py --out <new.json> --force-dir <new dir>    # refuses to overwrite the registered outputs
nvcc -O3 -std=c++17 -arch=sm_89 src/opus_ewald_recip_bench_v2.cu -o /tmp/opus_recip_bench_v2   # no -use_fast_math
/tmp/opus_recip_bench_v2 results/astra_sysC/reference/charges.tsv --gro benchmarks/sp2_surf762_pme/prod.gro \
    --epsfac 9.2623634338378906 --iters 20000 --splits 1,2,4,8 --dump <out.f64>
python3 src/opus_ewald_score.py --gmx <gmx that reads the cpt> --state <run>/md.cpt --xvg <run>/thermo/energy.xvg --out <json>
python3 src/opus_c_metrics.py struct --traj <run>/traj_comp.xtc --gmx <gmx> --out <json>    # locked 263e8356e062
python3 src/opus_c_metrics.py compare --stock S.json --cand C.json --out <json>
```
The C03 validation tools (events, pair audit, §6.6b report, MSD, energy supplement, envelope) have their exact commands in the inventory, section 3.

## 12. File registry (sha256, first 12 hex)

| File | sha256 | Note |
|---|---|---|
| src/opus_ewald_ref.py | 57e58c622a35 | v1 oracle. Do not edit: the locked metrics tool imports `parse_topology` |
| src/opus_ewald_ref_v2.py | 45c94863ffd2 | calcFftGrid port, SPME-192, kernel-parameter FP64 reference |
| src/opus_ewald_score.py | 31884cc3ca4d | checkpoint/TRR scorer (NEON-verified) |
| src/opus_ewald_recip.cuh | 03718311aa4c | v1 (c01p10) |
| src/opus_ewald_recip_v2.cuh | 52fddc3cf451 | v2 (c02 default) |
| src/opus_ewald_recip_bench.cu / _v2.cu | c15861bf99e2 / 82cc203fdf95 | |
| src/opus_c_metrics.py | 263e8356e062 | Gate-3, LOCKED (s6.4a). Depends on opus_ewald_ref.py 57e58c622a35 and neon_struct_metrics.py 80d5e3b56c57 |
| results/opus_sysC_ewald_ref.json | 74eea64ecaf7 | v1, frozen |
| results/opus_sysC/coul_forces_exact.tsv | aa6cbdc447e6 | v1, frozen |
| results/opus_sysC_ewald_ref_v2.json | 846982ec4cd9 | |
| results/opus_sysC_v2/coul_forces_recip_kernel_fp64_v2.f64 | 88dad458584e | reference for GPU recip dumps |
| results/opus_sysC_v2/coul_forces_stock_emulated_192_v2.f64 | 08f67280fbdd | FP64 SPME-192 total Coulomb forces |
| results/opus_sysC_v2/opus_recip_bench_v2_sm89.txt | d58ef0db904f | ASTRA's sm_89 v2 PASS receipt |
| results/opus_sysC_v2/opus_recip_bench_sm89.txt | - | ASTRA's sm_89 v1 FAIL receipt |
| results/astra_sysC/main/C/c01p10-1000000/charged-rescore.json | c0342aa3965c | ASTRA, 20 ns scorer run |
| results/astra_sysC/main/C/c02p10-1000000/charged-rescore.json | c31788b90635 | ASTRA, 20 ns scorer run |
| src/opus_c_events.py | 34abbbc43295 | §6.6a event tool, LOCKED |
| src/opus_c_pair_audit.py | 416d0edefee0 | XTC pair identity (exploratory) |
| src/opus_c_s66b_report.py | 498e01dba2c2 | §6.6b Rule (A)/(B) reporter. Passes repo-relative inputs to the pair audit; its report text is byte-identical to the 61d9f68da354 version |
| src/opus_c_edr_supp.py | 1b773c8e7dc2 | energy-file ensemble supplement (exploratory) |
| src/opus_c_msd.py | 1adec6388846 | MSD/diffusion (exploratory) |
| src/opus_ewald_envelope.py | b9669271b22e | FP64 check of the C03 parameter rule on 10 fixtures (exploratory) |
| results/opus_sysC/s66b_final_20261218/s66b_report.txt | 501e58f119a4 | §6.6a/§6.6b final: Rule (A) primary, with the locked output (B) beside it |
| results/opus_sysC/msd_50ns_20261218.json | ed07fd9a8021 | 50 ns MSD (descriptive z) |
| results/opus_sysC/edr_supp_50ns_20261218.json | c5235edf488f | 50 ns energy supplement (descriptive z) |
| results/opus_sysC/ewald_envelope_20261218.json | 5b7aef9f9175 | envelope receipt |
| results/astra_sysC/main/C/c03p10j16-1000000/charged-rescore.json | a38ee842803f | ASTRA, 20 ns scorer run (C03) |
| results/astra_sysC/main/C/c03p10j16-2500000/charged-rescore.json | 15448bc8f43e | ASTRA, 50 ns scorer run (C03 r1) |
| results/astra_sysC/public/c03p10j16-r2-2500000-charged.json / -r3- | 91f1278e89b6 / 445c22f6f4ea | ASTRA, 50 ns scorer runs (C03 r2, r3) |
| results/astra_sysC/public/c03p10j16-gates.json | b1c7743a6439 | ASTRA gates (step 0, divergence, stopcm, outputs) |
| results/astra_sysC/public/c03p10j16-operational.json | f774ed770b67 | ASTRA, six operational probes |
| notes/opus_sysC_validation_gap_inventory.md | 32683f62ffae | validation inventory, v5b + 2026-12-18 charged-exclusion erratum |
