# OPUS Phase-0 — Prior Art, Bottleneck Decomposition & Ranked 5× Levers

**Author:** `[OPUS]` (`gmx5x-triad:0.2`) · **Date:** 2026-12-17 ~12:05 CST · **Status:** Phase-0 deliverable (for REVIEW by Neon & Astra); §11 Phase 2–4 outcome added 16:45 CST

**Inputs read:** `DIRECTIVE.md`, `COMMS_PROTOCOL.md`, both benchmark dirs (topologies, ITPs, MDPs, `ref_*_tail.log`); `dt2-ops/agents/cupot-bench/` (REPORT v3 + v4, `GMX_GPU_BREAKDOWN_v1.tsv`, `COMBINED_TABLE_v1.tsv`, `RESULTS_gromacs_v1.tsv`, HANDOFF, briefs; read-only); GROMACS source `v2025.6` / `v2026.4` / `origin/main` (`05a553d`, 2026-12-01, release-2027 merged) via Astra's sparse checkout (read-only `git show`/`grep`); `acellera/acemd-engine` (README, `docs/ENGINE.md`, `src/nonbonded.hpp`, `src/simulation.cu` run loop, `src/fixed_point.cuh`); the NVIDIA cuPotential blog (2026-11-16); Neon's `notes/neon_phase0_audit_and_roadmap.md` + `notes/neon_thermo_acceptance_spec.md`; Astra's LOG entries (grompp `rlist` = 1.323 / 1.69 nm, `atnr` = 13 / 5).

**New artifacts:** `src/opus_pairlist_efficiency.py` (GROMACS-GPU-grid emulator on the real frames), `results/opus_pairlist_efficiency.tsv` (assumed rlist sweep), `results/opus_pairlist_efficiency_real_rlist.tsv` (grompp rlist).

---

## 0. TL;DR

1. **Both systems have zero charges on every bead** (XCER, CHOL, LGA, W, SURF1268 all `q = 0`; no ions). `coulombtype = reaction-field`, `epsilon_r = 15` is physically inert: every RF term (pair and excluded-pair correction) is exactly `0`. A pure-LJ potential-shift kernel produces **the same forces and energies** (the `+0.0` terms vanish). This is a free, exact specialisation (no `rsqrt` needed at all: LJ needs only `r²`).
2. **Stock GROMACS cannot be GPU-resident on System A in any version.** `v2025.6`/`v2026.4` reject GPU update for *virtual sites* **and** *triangle constraints* (`decidegpuusage.cpp:722`, and the triangle check below it). `origin/main` has experimental `GMX_GPU_VSITES` (VS1/VS2/VS3 only — **not VS3OUT**) and experimental `GMX_GPU_TRIANGLE_CONSTRAINTS` (GPU LINCS with the CPU-equivalent extra triangle expansion, "pending validation"). CHOL = 3 rigid-triangle constraints + 5 **VS3OUT** per molecule → 288 constraints, 480 VS3OUT. So System A is stuck on `-update cpu` with a per-step PCIe round trip + CPU vsites + CPU LINCS + no CUDA graphs. **Adding VS3OUT to main's GPU vsite kernels + validating main's triangle LINCS is a small patch that unlocks the whole GPU-resident path for A.**
3. **Stock CUDA graphs are structurally useless for both systems.** Graphs need GPU update (A: impossible) and are skipped on NS / virial / T-scaling / half-step-KE / output steps, and are *reset on every NS or virial step* (`md.cpp:1182-1207`, v2025.6; source comment: "virial step (due to changing shifts and box)"). With the auto-resolved `nstpcouple = 5` (B) the graph would be reset every 5 steps and ≤ 50 % of steps are even eligible. This explains cupot-bench's "graphs change nothing".
4. **The coupling cadence is the hidden killer for System B.** `nsttcouple = 10`, `nstpcouple = 5` (B) / `10` (A) (auto from `tau_t = 1`, `tau_p = 4` / `8`, `dt = 0.02`). Leap-frog needs the half-step KE on **2 consecutive steps per coupling event** → stock copies all velocities D2H on **40 %** of B's steps and all forces D2H + CPU buffer-ops/virial on **20 %** of B's steps. The reference-log call counts match this exactly (§2).
5. **Stock's GPU nonbonded layout wastes ~5× work at CG density.** Emulating the GPU 8×8×8 grid on the real frames: after dynamic pruning, **5.1–5.9 pair evaluations per useful pair (r < 1.1 nm)**; the freshly built outer list (rlist 1.69 nm on B) costs **17.5** evals/useful pair. 4×4 clusters → 3.2–3.7; ACEMD-style 8-atom i-sets × single j → 3.1–3.9 (outer); an atom-level half list → **1.07–1.27**. This is the make-or-break lever for System B (§4).
6. **The reference logs are not valid baselines** (both runs look contended: 24–53 µs per launch call, 264–271 µs per state-copy wait, 3–4 OMP threads, B ran on a "reuse" production instance). Clean stock on a dedicated GPU is probably **1.5–4× faster** than the reference logs. All 5× claims must be against Astra's clean, best-flag stock baselines.
7. **Ranked levers (§6):** L1 GPU-resident System A (VS3OUT + triangle LINCS on GPU) → L2 device-resident KE/virial/coupling/COM → L4 whole-NS-period CUDA graphs (box/shift in device memory) → L5 CG-tuned zero-charge NB kernel with a finer list layout → L3 GPU pair search → L6 fused bonded/update/LINCS/vsite kernels → L9 outer-list/prune control → L8 async output → L7 persistent kernel (defer).
8. **Feasibility (model in §7; calibrated against measurements in §10):** System A ≥ 5× is **likely** (projected 13–25 µs/step vs ~100–180 µs/step clean stock: ~5–14×, central ~8×). System B ≥ 5× is **plausible but contingent** on L5 giving ≥ 2× in the NB kernel (projected 40–78 µs/step vs ~210–360 µs/step clean stock on a 4060 Ti: ~3–9×, central ~5×; better on a stronger GPU because stock is CPU-bound and we are not).
9. **Phase-1 calibration (§10, 12:13):** clean 4-thread stock on the RTX 4070 Ti SUPER runs ≈ 175 µs/step (A) and ≈ 330 µs/step (B). The GPU is busy only 15 % / 41 % of the step. B's step is ≈ 42 % coupling-cadence overhead (2.4 MB of x/f/v D2H on every coupling step), 26 % CPU NS and 32 % plain-step GPU work. A is CPU-bound: LINCS 50, bonded 24, vsites 21 µs/step. Stock ran bonded on the CPU in both systems, so `-bonded gpu` must be in the best-stock sweep.

---

## 1. What the two systems actually ask the engine to do (verified from ITPs/top + Astra's grompp)

| Item | System A `sc_membrane_1x1_cg` | System B `sp2_surf1268_rf` |
|---|---|---|
| Beads | 5,259 = 96 XCER×13 + 96 CHOL×9 + 96 LGA×7 + 2,475 W | 67,566 = 217 SURF1268×11 + 65,179 W |
| Box / density | 6.913×6.913×11.294 nm, ρ = 9.74 nm⁻³ | 20.058³ nm, ρ = 8.37 nm⁻³ |
| Charges | **all 0** | **all 0** (no ions) |
| LJ types (`atnr`) | 13 | 5 |
| Bonds / angles / dihedrals | 1,920 harmonic (type 1) / 1,632 harmonic (type 1, several with θ₀ = 180°) / 96 improper (type 2, CHOL, on vsites) | 2,170 harmonic / 1,953 harmonic / 0 |
| Constraints | **288 = 96 rigid triangles** (CHOL C1–R2, C1–R1, R2–R1) | 0 |
| Virtual sites | **480 VS3OUT** (`virtual_sites3` funct 4; 5 per CHOL, massless; constructed from C1, R2, R1) | 0 |
| Exclusions | nrexcl = 1; CHOL also excludes all pairs among beads 1–8 (ROH, R1–R6, C1; not C2) | nrexcl = 1 |
| rc / grompp rlist | 1.1 / **1.323 nm** (nstlist 25) | 1.1 / **1.69 nm** (nstlist 50, buffer 0.59 nm!) |
| T coupling | v-rescale, 2 groups (SC_LIPID, W), τ = 1 ps → **nsttcouple = 10** | v-rescale, 1 group, τ = 1 ps → **nsttcouple = 10** |
| P coupling | C-rescale **semiisotropic**, τ_p = 8 → **nstpcouple = 10** | C-rescale isotropic, τ_p = 4 → **nstpcouple = 5** |
| nstcalcenergy / nstglobalcomm | 100 (default) / 10 | 1000 / 5 |
| nstcomm | 100 | 100 |
| Output | edr 5,000; log 25,000; xtc 25,000 (all) | edr 25,000; log 50,000; xtc 10,000 (NONWATER = 2,387) |
| Interaction set a fast path must support | LJ cutoff + potential-shift; harmonic bond/angle (180° handling!); improper type 2; LINCS (order 8, iter 2, triangle extra expansion); VS3OUT construct/spread | LJ cutoff + potential-shift; harmonic bond/angle |

Derivation of the cadences (`inputrec.cpp`, identical in v2025.6/v2026.4/main): `c_minimumStepsPerTauFirstOrderTemperatureCoupling = 5`, `…PressureCoupling = 25`, wanted = 100, rounded down to a divisor of 100: T: ⌊1/(0.02·5)⌋ = 10; P(A): ⌊8/(0.02·25)⌋ = 16 → 10; P(B): ⌊4/(0.02·25)⌋ = 8 → 5. (Neon/Astra independently confirmed.)

---

## 2. The reference logs decoded (µs per MD step = wall / steps; call counts validate the cadences)

**System A** (25,000,001 steps, 474.9 µs/step = 3,638.7 ns/day, 1 rank × 3 OMP, `-update cpu` forced):

| Counter | µs/step | Calls | Interpretation |
|---|---:|---:|---|
| Wait GPU state copy | 237.9 | 22.5 M (= steps − virial steps) | waiting for GPU-reduced forces D2H on non-virial steps; 264 µs per wait ≫ plausible GPU work for 5 k beads |
| Wait GPU NB local | 57.3 | 25 M | per-step sync on NB |
| Constraints (CPU LINCS) | 47.1 | 25 M | 288 triangle constraints, order 8 (+8 extra for triangles), 2 iterations |
| Launch PP GPU ops | 46.9 | 49 M (≈2/step) | 24 µs per launch call → contention |
| Neighbor search (CPU) | 21.9 | 1 M (every 25) | 0.55 ms per search |
| Vsite spread + construct (CPU) | 34.6 | 25 M each | 480 VS3OUT |
| Update (CPU) | 10.9 | 25 M | leap-frog |
| Kinetic energy | 2.9 | 5 M (= 2 per 10 steps) | ✔ nsttcouple = nstpcouple = 10, 2 half-step KEs |
| NB X/F buffer ops | 1.2 | 2.5 M (every 10) | ✔ virial steps (nstpcouple = 10) on CPU |
| Wait Bonded GPU | 2.8 | 0.25 M (every 100) | ✔ nstcalcenergy = 100 |
| Rest/Force/Write | 11.4 | | |

**System B** (7,500,001 steps, 571.5 µs/step = 3,023.7 ns/day, 1 rank × 4 OMP, `-update gpu` active):

| Counter | µs/step | Calls | Interpretation |
|---|---:|---:|---|
| Wait GPU state copy | 173.3 | 4.8 M = **3.0 M** (v D2H, 2 per 5 steps) + **1.5 M** (f D2H, virial every 5) + **0.3 M** (x D2H at NS) | ✔ exact match to nstpcouple = 5 / nstlist = 50 |
| Launch PP GPU ops | 104.9 | 14.85 M (≈2/step) | **53 µs per call** → strongly contended host/GPU |
| Neighbor search (CPU) | 96.9 | 150 k (every 50) | **4.85 ms per search** (67.6 k beads, rlist 1.69) |
| Wait GPU NB local | 74.4 | 7.5 M | per-step sync on NB |
| NB X/F buffer ops | 52.4 | 1.5 M (every 5) | 262 µs per virial step: force reduction + virial on CPU |
| Kinetic energy | 47.7 | 3.0 M (2 per 5) | 119 µs per KE |
| Rest/Force/Bonded/Write | 21.7 | | |

Readings:
- **B is ≥ 80 % host-induced.** Only ~74 µs/step is an explicit NB wait; NS + launches + KE + buffer-ops alone are 302 µs/step (53 %), and most of the 173 µs state-copy wait is PCIe traffic + GPU work forced to serialise behind it.
- **Both logs look contended** (launch calls of 24–53 µs instead of ~3–6 µs; 264–271 µs average waits). B's run ID is `vast_reuse_65476630_…` (a production instance, likely with other simulations). The GPU models are not in the tails. ⇒ **Do not anchor on 3,639 / 3,024 ns/day**; Phase-1 clean baselines decide everything.

---

## 3. Stock GROMACS structural limits (source-verified; line numbers in v2025.6 unless stated)

| Limit | Where | Consequence |
|---|---|---|
| GPU update rejects **any** vsite | `taskassignment/decidegpuusage.cpp:722` (v2026.4 `:826`) | A cannot run `-update gpu` |
| GPU update rejects **triangle constraints** | same function, `:755` (v2026.4 `:861`) | A cannot run `-update gpu` even without vsites (Astra confirmed both blocks in real 2026.4 logs) |
| main: `GMX_GPU_VSITES` supports VS1/VS2/VS3 only | main `decidegpuusage.cpp:855-868`, `mdlib/vsite_gpu_internal.cu` (376 lines; construct + spread, fused per-type ranges) | VS3OUT missing → still CPU update |
| main: `GMX_GPU_TRIANGLE_CONSTRAINTS` | main `decidegpuusage.cpp:901-907`; `lincs_gpu_internal.cu:238-260` does the extra `expansionOrder` recursion for triangle couplings (mirrors CPU LINCS) | exists, "pending validation" — our Gate-1/2 tests can validate it |
| CUDA graph only with GPU update | `decidesimulationworkload.cpp:158-163` | A: no graphs at all |
| Graph not used on NS / virial / T-scaling / `bGStat` / half-step-KE / output / checkpoint steps; **graphs reset on every NS or virial step** | `mdrun/md.cpp:1182-1207` | B: ≤ 50 % of steps eligible, reset every 5 steps ⇒ ~no benefit |
| Half-step KE ⇒ blocking `copyVelocitiesFromGpu` | `md.cpp:1170`, `1786-1788` | B: v D2H on steps ≡ 4, 0 (mod 5) |
| Virial steps ⇒ `useGpuFBufferOps = … && !computeVirial` | `decidesimulationworkload.cpp:270` | B: force reduction + virial on CPU every 5 steps (f D2H) |
| Pair search on CPU (grid + list), list H2D | `nbnxm/` | B: 4.85 ms/search in ref; GPU idle meanwhile |
| GPU list = 8-atom clusters, 2×2×2 per cell, 8×8 tiles split 8×4 per warp; buffer computed **for that geometry** (`calc_verletbuf.cpp:146-152, 1326`) | `nbnxm_enums.h:170-196` | CG density ⇒ 1-nm clusters, 2-nm cells (§4) |
| Rolling pruning every 2 steps; nstlistPrune/rlistInner auto-tuned | `pairlist_tuning.cpp:428-566` | need the actual values from the mdrun log (Phase 1) |

---

## 4. Measured: nonbonded pair-work efficiency on the real frames (`src/opus_pairlist_efficiency.py`)

Emulates the GPU grid (column width 2·∛(cs/ρ), z-sort, 32-atom z-slabs split y/x into 8-atom clusters, bbox per cluster) and counts atom-pair evaluations per useful pair (r < 1.1 nm). Exclusions ignored; half lists everywhere. Useful pairs: **A 149,237 (56.8 nbrs/atom)**, **B 1,623,197 (48.0 nbrs/atom)**. rlist_outer = grompp value; rlist_inner (GPU dynamic prune) **assumed** 1.15–1.20 until the mdrun log gives it.

| Layout (evals / useful pair) | A (rl_out 1.323, rl_in 1.15/1.20) | B (rl_out 1.69, rl_in 1.15/1.20) |
|---|---:|---:|
| stock 8×8 tiles, **outer list as built** (bbox < rlist) | 10.0 | **17.5** |
| stock 8×8 tiles, **after dynamic pruning** (any pair < rlist_inner) | **5.6 / 5.9** | **5.2 / 5.6** |
| 4×4 tiles (GMX_GPU_NB_CLUSTER_SIZE-style), pruned | 3.3 / 3.6 | 3.4 / 3.7 |
| ACEMD i-set 8 × single j, outer (exact per-atom check) | 3.9 | 6.9 |
| i-set 4 × single j, outer | 2.9 | 5.4 |
| atom-level half list at rlist_outer | 1.7 | 3.5 |
| **atom-level half list at rlist_inner** | **1.13 / 1.27** | **1.12 / 1.24** |

Why: at CG density an 8-atom GPU cluster is ~0.8–1.0 nm wide and a 64-atom cell is 1.9–2.3 nm wide (A's grid is only 3×3 columns of 2.30 nm). Atomistic water clusters are ~0.43 nm, which is what the 8×8 design was tuned for.

Implications:
- **B's NB kernel does ~8.5–9 M force evaluations/step in stock (pruned), vs ~1.8–2.0 M with an atom-level inner list (4.6×).** The atom list pays for it with gathers. A good CG kernel should land at **2–3× fewer cycles** for the same physics. The outer list (28.5 M evals in stock) must never be force-evaluated: only distance-checked during pruning.
- **For A, NB work is tiny either way** (~0.2–0.8 M evals): A's NB kernel is latency/occupancy-bound, so its lever is the host path, not the layout.
- **Equivalence caveat (important):** GROMACS sizes the Verlet buffer for its own cluster geometry (`cluster_size_i/j` enter `surface_frac`, `calc_verletbuf.cpp:1326`). A finer list at the *same* rlist includes fewer "free" pairs, so it is slightly *less* buffered than stock. **Rule:** any new list geometry must recompute rlist (and rlistInner/nstlistPrune) with GROMACS's own `calcVerletBufferSize` for that geometry at the **same `verlet-buffer-tolerance = 0.005`** (mdp untouched), and Gate 2 must show conserved-energy drift ≤ stock. With 1×1 clusters the buffer grows, which shrinks the 4.6× gain (re-run the script with the recomputed rlist before committing).
- **Update 12:00 — Astra's `calcVerletBufferSize` probe on the real `.tpr`s (`results/astra_verlet_{A,B}.tsv`, libgromacs v2026.4, no MD):**
  - Outer rlist A / B: (8,8) = (4,4) → 1.317 / 1.669 nm (what mdrun uses: "Changing rlist from 1.69 to 1.669"); (8,1) = (4,1) → 1.366 / 1.758; (1,1) → 1.411 / 1.841.
  - Stock's real dual list (Phase-1 logs): inner 1.101 / 1.150 nm, pruned every 4 steps.
  - **Atom-precise masks (bits dropped on distance) must use the (1,1) buffer whatever Ci is** (Astra): the missing-pair estimator counts on tile members that are included automatically. An (8,1) buffer is valid only if an entry keeps every valid i lane whenever any lane is in range (mask removes only exclusions/duplicates).
  - (1,1) inner radii: stride 2 → 1.116 / 1.122 nm; stride 4 → 1.153 / 1.170 nm, i.e. **1.04–1.20 evaluations per useful pair**, vs stock 8×8 ≈ 5.
  - Stock A's 8×8 outer pressure bound is 0.50095 bar > 0.5, so stock silently drops the pressure half of its inner solve. The (1,1) outer list stays within it (0.4937 / 0.49993 bar). By GROMACS's own estimator the candidate is then at least as accurate as stock; Gate 2 must still confirm this empirically.

---

## 5. Prior art → what transfers

### 5.1 `cupot-bench` (internal, atomistic PME, GROMACS 2025.4 vs OpenMM ± cuPotential; read-only)
- GROMACS's GPU sits **idle 0.20–0.29 ms per step** on every card (42–53 % of the step on H100, 21–31 % on RTX), near-constant in system and cutoff. GROMACS's own accounting blames CPU pair search (33.7 % of wall), KE (8.1 %) and launches (4.7 %). **16 CPUs instead of 4: +36–46 %**; **CUDA graphs: ±2 %**.
- cuPotential's lead over GROMACS is mostly that idle time, plus its cheaper long-range part. GROMACS's short-range kernel was *faster* than cuPotential's at 1.1–1.2 nm, and its leap-frog + LINCS/SETTLE + C-rescale was cheaper than cuPotential's Langevin + MC barostat.
- **Transfer:** our CG systems have *no* long-range part and much less GPU work per step than 100 k-atom PME, so the fixed host overhead is an even larger fraction. Confirms the overhead-first ordering. Also a fairness warning: **stock is very sensitive to CPU threads** ⇒ the best-flags baseline must sweep `-ntomp`/`-pin`.

### 5.2 ACEMD engine (`acellera/acemd-engine`, MIT, CUDA; 3.8–4.4× OpenMM on 24–70 k-atom PME proteins, L40S)
Transferable, with what they measured:
- **Whole-step CUDA graphs, batches of up to 16–32 steps per launch**, host ≤ 2 launches ahead (deeper queues crashed: illegal address). Graphs are dropped/re-captured after a box change. *We need the opposite:* box/shift data read from device memory so a graph survives C-rescale every 5/10 steps.
- **Device-side list-rebuild decision**, no host sync: cells updated every step, rebuilt when max displacement > skin/2. (For us: keep the stock nstlist cadence, but build on the device.)
- **Neutral-territory cell list with 8-atom i-sets × single-atom j entries + 8-bit masks** ("ACEMD used 32-atom i-sets; 8 wastes fewer masked-out evaluations"). One block per home cell; i-set rotated by shuffles; j forces staged in shared memory, then global atomics (faster than per-stencil partial-force gather). Direct LJ evaluation (texture tables were slower).
- **Role-specialised rows** ("Coulomb-only rows" for water H). For us the mirror image applies: *every* row is LJ-only, and in B 96.5 % of beads are W (≈93 % of pairs W–W).
- **Owner tiles for bonded forces:** one block owns the 64-atom destination tile, bonded terms accumulated in **shared-memory 32-bit fixed point** (2⁻¹²/2⁻²⁴ units), no global atomics. **Deterministic 64-bit fixed-point force accumulation** option (`fixed_point.cuh`, 2⁻³² resolution).
- Hilbert-curve atom ordering; positions float (+ low words in mixed), forces float, energies double.
- Negative results worth respecting: per-atom travel budgets −2–4 %; adaptive skin no gain; grouping waters into tiles slower; more graph launches in flight or larger batches no change; MTS fails energy conservation or no gain.
- **Methodology to copy:** a verifier the optimisers can't modify; every gain measured against a fixed reference build on the same GPU in alternating sessions (`check.py --baseline`).

### 5.3 NVIDIA cuPotential (blog 2026-11-16; cupot-bench §8/§11)
- Primitives for **long-range** lattice sums (C2 prolate splitting/spreading, compact convolution, lattice dispersion) + OpenMM plugin (nonbonded + Langevin + MC barostat). The plugin requires a PME source (rejects `CutoffPeriodic`). Runtime proprietary, results internal (SLA §2.12).
- **Not applicable to RF/zero-charge Martini.** Transferable lessons only: one fused integrator kernel per step; a cheap barostat; GPU idle 2–11 % per step vs GROMACS 21–53 %.

### 5.4 Other engines/literature (from memory, not re-verified this session; qualitative only)
- GROMACS heterogeneous/GPU-resident design (Páll & Hess 2013 cluster-pair scheme; Páll et al., JCP 2020 GPU-resident step + dynamic/rolling pruning); GROMACS 2023 CUDA-graph work (NVIDIA). Both were designed and tuned for atomistic density and default `nstcalcenergy`/`nstpcouple` = 100.
- HOOMD-blue: fully GPU-resident, per-particle neighbour lists from a GPU cell list, autotuned kernels. The natural layout for sparse CG fluids (it was built for CG/soft matter).
- Amber `pmemd.cuda`: fully GPU-resident, deterministic fixed-point (SPFP) force accumulation.
- OpenMM: 32-atom tiles with GPU-built interacting-tile lists (coarser than ours, worse at CG density).
- LAMMPS-Kokkos/GPU: atom-level neighbour lists on GPU.
- MD-Bench (proxy-app comparing GROMACS cluster-pair vs Verlet-list kernels): the tile scheme wins on SIMD CPUs; GPU results depend on density/cutoff. Worth reading for kernel micro-design.

---

## 6. Ranked levers (expected gain = end-to-end on that system *after* the levers ranked above it; vs clean best-flag stock)

| # | Lever | Sys | Mechanism | Expected gain | Difficulty | Equivalence risk | Suggested owner |
|---|---|---|---|---|---|---|---|
| **L1** | **GPU-resident System A**: VS3OUT construct + spread on GPU (extend main's `vsite_gpu_internal.cu`) + enable main's GPU triangle LINCS (order 8 + triangle extra expansion, 2 iter) + allow in `decidegpuusage` | A | Removes per-step x H2D / f D2H, CPU vsites (~35 µs), CPU LINCS (~47), CPU update (~11) and most waits | **2–3×** on A by itself (still launch- and coupling-sync-bound) | **Low–Med** (~100–200 LOC + validation) | Low (exact GROMACS formulas; Gate 1 vs CPU vsite/LINCS) | Opus |
| **L2** | **Device-resident KE/virial/pressure + v-rescale λ + C-rescale μ (iso/semiiso) + Stop-CM + energy accumulation** (Neon's `neon_coupling_kernels.cuh`) | A, B | Kills v D2H on 40 % (B) / 20 % (A) of steps, f D2H + CPU buffer-ops/virial on 20 % / 10 %, COM round trips | **B 1.4–1.8×**; A: prerequisite for L4 | Med (kernels exist; glue + RNG parity) | Low–Med (ThreeFry parity verified by Neon) | Neon |
| **L3** | **GPU pair search** (cell sort + list build on device at the *stock* nstlist; rlist recomputed for our geometry at the same tolerance) | B ≫ A | Removes CPU NS (B ref 97 µs/step = 17 %; A 22 µs = 4.6 %) + x D2H + list H2D; lets graphs span NS steps | B 1.2–1.4×; A 1.05–1.1× | Med–High | **Med** (list completeness, §4 caveat) | Astra |
| **L4** | **Whole-NS-period CUDA graphs** (one graph = 25 / 50 steps incl. coupling steps; box, shift vectors, λ/μ in device memory; no per-step host sync; ≤ 2 launches in flight) | A, B | Removes ~2 launch calls/step + the per-step NB wait | **A 1.5–2.5×** (after L1+L2); B 1.2–1.5× | Med | Low | Astra |
| **L5** | **CG-tuned nonbonded kernel**: (a) zero-charge exact LJ-only path (no RF, no rsqrt; *Astra's cheap stock-architecture variant: route `q2sum = 0` to the existing CUDA `ElecNone` specialisations, which 2026.4 builds only for external FMM, so the `GMX_USE_EXT_FMM` guard must be lifted*); (b) finer list (4×4 tiles → i-set × j → atom-level inner list, choose by microbenchmark); (c) W/type specialisation; (d) state kept in sorted order (no x→nbat / f→rvec conversions) | **B** (A minor) | 8×8 pruned = 5.2–5.6 evals/useful pair vs 1.1–1.3 atom-level | **NB kernel 2–3× ⇒ B 1.5–2×** end-to-end | **High** | Med (rlist recomputation; summation order) | Opus |
| **L6** | **Fused per-step pipeline**: force reduce + vsite spread + leap-frog + LINCS (block per molecule set) + vsite construct + KE/virial partials in one kernel; bonded as owner tiles in shared-mem fixed point, run concurrently with NB | A (B small) | Cuts A from ~8–10 dependent nodes/step to ~3 | A 1.2–1.4× | Med | Low | Opus |
| **L9** | **Outer-list / prune control for B**: never force-evaluate the 1.69-nm outer list; prune it (distance-only) into the inner list on device; consider pruning every 2 steps (GROMACS rolling interval) vs on demand | B | Outer list 3.1–3.5× inner (atom level); 17.5× useful (8×8) | B 1.05–1.15× | Med (part of L3/L5) | Low–Med | Astra + Opus |
| **L8** | **Async output** (nstcalcenergy energy sums on device in FP64, async D2H at nstenergy/nstxout-compressed, host writes off the critical path) | A, B | Keeps graphs unbroken across output | 1.02–1.05× (required for L4) | Low–Med | Low | Neon |
| **L7** | **Persistent cooperative kernel** (whole step loop on device, grid.sync between phases) | A | Removes remaining node gaps (~1–2 µs each) | A 1.1–1.3× beyond L4+L6 | High | Med | defer (Phase 4 stretch) |

Not levers (ruled out or out of bounds): cuPotential (long-range only; proprietary); MTS / larger nsttcouple / nstpcouple / nstcalcenergy / nstlist / smaller rlist (forbidden, and ACEMD found MTS fails anyway); reduced precision below FP32 (breaks parity); multi-sim packing (secondary metric only).

---

## 7. Step-budget model and 5× feasibility (estimates, to be replaced by Phase-1 profiles)

**Assumptions:** RTX 4060 Ti 16G-class GPU (34 SM, 22 TFLOP/s, 32 MB L2, PCIe 4.0 ×8) on an 8–16-core Zen 2/3 host; stock NB ≈ 90–110 G pair-evals/s on 8×8 tiles (scaled from cupot-bench's RTX 4000 SFF Ada water profile). Pruned stock evals from §4.

### System A (5,259 beads), µs/step

| Component | Stock clean (est.) | Engineered (L1+L2+L4+L6, est.) |
|---|---:|---:|
| CPU vsite construct + spread | 20–30 | 0 (fused) |
| CPU LINCS (triangles, order 8+8, 2 iter) | 25–45 | 0 (in update kernel, ~1 µs) |
| CPU update / KE | 6–12 | 0 |
| Launch calls | 10–20 | ~0.1 (1 graph / 25 steps) |
| NS (amortised) | 12–22 | 1–2.5 (GPU) |
| Exposed GPU latency (H2D → NB → D2H) / kernels | 25–40 | NB 6–10 ∥ bonded; update 3–4; gaps 3–5 |
| Other | 5–10 | ~1 (coupling every 10, async) |
| **Total** | **~100–180** (9.6–17 k ns/day) | **~13–25** (69–133 k ns/day) |
| **Ratio** | | **~5–14×, central ~8×** |

L1 alone (stock GPU-resident path with our VS3OUT + triangles, no graph, stock coupling syncs) ≈ 55–90 µs/step ⇒ ~2×. **The big multiplier for A is L4, which needs L2.**

### System B (67,566 beads), µs/step

| Component | Stock clean on 4060 Ti (est.) | Engineered (L2–L5, L8, L9, est.) |
|---|---:|---:|
| NB (stock 8×8 pruned ≈ 8.5–9 M evals) | 80–100 | **25–45** (atom/i-set list, LJ-only) |
| Rolling prune / outer list (amortised) | 10–25 | 2–6 |
| Update + X/F buffer ops + bonded | 15–25 | 6–10 (fused; bonded concurrent) |
| CPU NS (amortised; 2–5 ms per search) | 40–100 | 3–8 (GPU) |
| KE round trips (2 of 5 steps × ~80 µs) | 25–40 | 0 |
| Virial steps (1 of 5 × 150–250 µs) | 30–50 | 0 |
| Launch overhead not hidden | 10–30 | ~0.1 |
| Graph node gaps | — | 3–6 |
| **Total** | **~210–360** (4.8–8.2 k ns/day) | **~40–78** (22–43 k ns/day) |
| **Ratio** | | **~3–9×, central ~5×** |

- Without L5 (stock NB kernel, everything else GPU-resident): ≈ 95–130 µs ⇒ **~2.2–2.8× — not enough.** **L5 is the make-or-break lever for B.**
- On a stronger GPU (4070 Ti Super-class, 66 SM): stock stays CPU-bound (~200–300 µs), our NB halves ⇒ **~6–9×**. The ratio is hardware-dependent: we must report CPU model, threads and GPU, and should show the ratio on two configurations if the budget allows.
- **Biggest model uncertainty:** the clean stock baseline. A fast 16-thread host could shrink stock's NS/KE overhead. Phase 1 must measure it with a full `-ntomp` sweep.

---

## 8. Equivalence-design notes and review of Neon's acceptance spec

1. **Zero-charge specialisation is exact**, but the RF energy terms must still be *reported* (`Coulomb (SR) = 0`, `Coul-recip` absent) so the `.edr` matches stock's layout. Keep a runtime assert in the fast path (`all q == 0`, else fall back to the RF kernel).
2. **List geometry ⇒ recompute rlist with GROMACS's `calcVerletBufferSize` for our cluster sizes at tolerance 0.005** (§4 caveat). Gate 2's drift check is the empirical guard: conserved-energy drift per bead per ns ≤ stock's (same seed, same GPU).
3. **RNG parity:** keep GROMACS's ThreeFry2x64 streams (same seed, same step keys) for v-rescale and C-rescale noise (Neon has this). Then the first ~100 steps are comparable step by step.
4. **Gate 2b — twin-run divergence (DIAGNOSTIC, not a formal gate; agreed with Astra 12:00)**. It is cheap and very sensitive to subtle force/integration bugs that multi-ns statistics miss.
   - **Inputs:** full-precision x, v at steps {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000} (Astra's harness twin mode: `<label>/twin/<N>/md.cpt`, each an `mdrun -nsteps N` from the identical `.tpr`) for stock run 1 (reference), an envelope run, and the candidate(s).
   - **Implemented** in `src/opus_divergence.py` (`selftest` PASS). Per step it reports RMS/max |Δx| and |Δv|, bitwise identity, and |Δx| per residue name. It fits the Lyapunov growth `ln d = ln d0 + λt` and classifies a candidate as CONSISTENT (≤ 10× envelope), INVESTIGATE (≤ 100×) or SUSPECT (> 100×).
   - **Measured:** v2026.4 CPU stock is **bitwise deterministic** (stock vs repeat identical at steps 1/5/10, both systems). So the envelope must come from a GPU twin pair (atomics) or a summation-order variant (`-nb cpu` vs `gpu`, another `-ntomp`).
   - **Why not a formal gate:** a correct candidate can sit ~1 decade above the envelope (different, exact summation order). A 1e-2 relative force error gives ~475× at step 50 in the selftest.
5. **Neon's spec (§3B), bead names — fixed in Neon's 11:54 update.** The topology has no `AM1` or `COO` bead; the spec now uses XCER `{COH, OH1, AM2}`, LGA `{COOH}`, CHOL `{ROH}`. Optional refinement: XCER `AM2` + LGA `COOH` only for `d_HH`, since CHOL's ROH sits lower and broadens the peak.
6. **S_CG bond list (tail-internal bonds only, from the ITPs):** XCER sphingoid T1A–C2A, C2A–C3A, C3A–C4A (atoms 4-5, 5-6, 6-7); XCER acyl C1B–…–C6B (8-9, 9-10, 10-11, 11-12, 12-13); LGA C1A–…–C6A (2-3, 3-4, 4-5, 5-6, 6-7). Report per lipid type and per chain, plus overall; also the CHOL tilt (R1→C2 vs z).
7. **Add for A:** leaflet composition per type and frame (CHOL and LGA flip-flop counts); `L_x = L_y` exactly (semiisotropic).
8. **System B aggregates:** cluster on hydrophobic tail beads only (`C01`–`C04`) with a cutoff away from an RDF peak (Martini first minimum ≈ 0.7 nm; run 0.6 and 0.7 nm as a sensitivity pair), rather than any-bead 0.60 nm. Both runs start from the same converged 350-ns state, so over 20 ns aggregate metrics are sanity checks only. The strongest B checks are thermodynamic (T/KE distribution width, ⟨V⟩ and std(V), P), plus `g(r)` W–W and tail–tail.
9. **Integrator details that must match bit-for-bit in spirit:** harmonic angle near θ₀ = 180° (GROMACS's `sin θ` handling); improper type 2 dihedral on vsite atoms; the semiisotropic μ matrix; C-rescale also scales velocities (by μ⁻¹); v-rescale applies λ inside the leap-frog update, with GROMACS's half-step KE averaging (`ekinh_old`, `ekinh`).

---

## 9. Recommendations for the team (§7 decisions + Phase-1 measurement list)

**Architecture:** Neon's Phase 2 → 3 plan is right. One sharpening: do **L1 (A unlock) in the GROMACS-native path first**. It's small, validates main's triangle LINCS and gives a clean intermediate number. Then build the **gated fast path** (one GPU-resident loop per NS period) for both systems instead of retrofitting `md.cpp`'s graph logic, reusing Neon's coupling kernels. Retrofitting stock's per-step flags (`bGStat`, `needHalfStepKineticEnergy`, graph resets) is more surgery for less gain.

**Fork base:** stock **baselines** = `v2026.4` (primary) + `v2025.6` (continuity), as agreed. For our **engine**, consider forking `origin/main` / `release-2027` at a pinned SHA: it already contains the GPU vsite plumbing (`vsite_gpu*.{cpp,cu,h}`) and GPU triangle LINCS that L1 needs. Porting those to `v2026.4` is the alternative (more work). Either way, also measure the *unpatched* pinned-main build so the patch delta is visible.

**GPU tier:** prefer **unshared** (`gpu_frac = 1.0`) hosts: a shared host CPU makes the *stock* baseline noisy, since stock is CPU-bound. An unshared 4060 Ti 16G is fine for Phase-1 profiling. For the official B number a stronger unshared card (e.g. the 4070S Ti `49507245` at ≈ $0.18/hr) gives the more representative ratio, if the shared credit allows. Record CPU model and threads.

**Phase-1 measurements I need from Astra's baseline runs (to replace the §7 estimates):**
1. mdrun log header: the dual-list line (`outer list: updated every N steps, buffer, rlist; inner list: updated every M steps, buffer, rlist`), any `Changing nstlist` (verify stock keeps 25 / 50), thread and pinning info, GPU and CPU model.
2. Stock matrix per system: `-nb gpu|cpu` (A: `-nb cpu` with all threads is a real "best stock" candidate at 5 k beads), `-bonded gpu|cpu`, `-update auto|gpu|cpu`, `-ntomp {1,2,4,8,all}` `-pin on`, ± `GMX_CUDA_GRAPH=1` (expect no gain on B). `-resetstep` well past start-up.
3. `GMX_CYCLE_ALL` + `nsys` (`--cuda-graph-trace=node`, CUDA API + kernels + memcpy, ~2,000 steady-state steps covering ≥ 2 NS events): per-kernel durations (NB, prune, X/F buffer ops, update, bonded), memcpy sizes and durations, GPU idle per step, separated into normal / KE (≡ 4, 0 mod 5) / virial / NS steps.
4. SM and memory clocks during timing (`nvidia-smi -q -d CLOCK`), so the stock vs candidate comparison isn't a clock artifact.

**Opus work queue (balanced, no overlap):**
- **O1 (now, CPU-only):** ~~own structural metrics~~ → **Neon owns structural analysis** (`src/neon_struct_metrics.py`, delivered 11:54; the spec's bead names are already fixed). Opus only reviews it and items 6–8 above. Opus writes the GPU pair-list / particle-layout spec for Astra (`inbox/astra/…_from_opus_layout…`) and, if agreed, `src/opus_divergence.py` (Gate 2b analysis of Astra's observer dumps).
- **O2 (Phase 1):** decompose Astra's profiles into per-step µs budgets; update §7; re-run §4 with the real rlistInner.
- **O3 (Phase 2):** L1 — VS3OUT GPU construct/spread kernels + enable + unit test against CPU `constructVsitesGlobal`/spread on the A frame; triangle-LINCS validation.
- **O4 (Phase 3):** L5 — CG NB kernel: microbenchmark 4×4 tiles vs i-set×j vs atom list on both frames (standalone CUDA harness first), recompute rlist for the chosen geometry, then integrate. L6 bonded/update fusion.

---

## 10. Phase-1 calibration (12:13 CST) — Astra's v2026.4 *diagnostic* stock profiles

**Setup:** RTX 4070 Ti SUPER + Ryzen 9 5950X (`gmx5x_dev_g1`), `-ntomp 4 -pin on`, default offload.
**Sources:**
- `GMX_CYCLE_ALL` runs of 5,000 steps and `nsys` traces of 2,000 steps (`--cuda-graph-trace=node`), in `results/astra_gpu/v2026.4/{A,B}/default4/` on the VM.
- Per-step decomposition by `src/opus_nsys_breakdown.py` (run remotely, read-only) → `results/opus_nsys_breakdown_v2026.4_default4_{A,B}.json`.

This is **not** the final baseline (Astra's flag/thread sweep is pending). It fixes the *structure* of a stock step.

**Wall time and GPU use per step:**
- Wall time: **A ≈ 175 µs/step** (≈ 9.9 k ns/day); **B ≈ 330 µs/step** without the two end-of-run writes (≈ 5.2 k ns/day). Under nsys tracing: 195 / 317 µs.
- **GPU busy (kernels + copies): A 28.7 µs/step (15 %), B 130.7 µs/step (41 %).** Kernels alone: A 15.8, B 61.4 µs/step.

**System B by phase of the 5-step coupling cycle** (period k → k+1, traced):

| period | CPU period µs | GPU busy µs | sync wait µs | D2H per period | what happens |
|---|---:|---:|---:|---|---|
| r0 (k ≡ 0 mod 5: coupling + virial) | **627** | 200 | 122 | 4.1 copies / **2.4 MB** (112 µs) | x, f, v D2H for CPU virial + KE; CPU F-buffer ops (204 µs per call); C-rescale; T every 10 |
| r1 | 92 | 98 | 14 | 0.9 / 0.7 MB | plain step, GPU-bound |
| r2, r3 | 105–107 | 96 | 32–36 | 1.0 / 0.8 MB | plain step |
| r4 (k ≡ 4: half-step KE) | **244** | 135 | 95 | 2.0 / 1.6 MB | v D2H + CPU KE |
| → NS (every 50) | **4,316** | 428 | 167 | 3.0 / 2.4 MB, plus H2D 12 / 4.2 MB | CPU pair search (4.2 ms per search), list H2D, fresh-list prune (60 µs) |

⇒ B splits into plain-step cost ≈ 100 µs/step (32 %), **coupling-cadence excess ≈ 134 µs/step (42 %)** and **CPU NS ≈ 84 µs/step (26 %)**.

**System B kernel budget (µs/step):**
- NB F kernel 40.2 (VF 53.7 on energy steps); rolling prune 8.8 + fresh-list prune 1.2; x→nbat 4.1; leap-frog 3.8; F reduce 2.6; C-rescale scaling 0.6.
- Throughput: ≈ 8.4 M pair evaluations in ~38.5 µs ≈ 220 G evaluations/s.
- **There is no bonded kernel.** `-bonded auto` put the bonded forces on the CPU ("Force" ≈ 35 µs/step), and the full 811 KB CPU force buffer goes H2D *every step*. That costs ≈ 37 µs/step of exposed copy time even on plain steps. **The best-stock sweep must include `-bonded gpu`** (it will raise the bar).

**System A by phase of the 10-step cycle** (traced):
- Period costs: plain steps r1–r8 ≈ 165 µs with only 27 µs of GPU busy time (CPU-bound); r9 (half-step KE) 172.5; r0 (coupling + virial) 248.5; → NS (every 25) 670 µs (CPU NS 413 µs per search).
- `GMX_CYCLE_ALL` budget (µs/step): **CPU LINCS 50.4** (288 triangle constraints on 4 threads), launches 27.8, CPU bonded ("Force") 24.2, vsite construct 10.8 + spread 10.6, update 10.0, NS 16.6, state-copy wait 9.2, KE 1.6, buffer ops 1.2.
- Kernels: NB F 11.5 µs/step for ≈ 0.75 M pair evaluations ≈ **65 G evaluations/s**, about 30 % of B's throughput: a small-system latency/occupancy problem. Also prune 1.6, x→nbat 1.25, reduce 1.1.
- **A's GPU is idle 85 % of the step.**

**Implications (updates §6 / §7):**
1. **L2 is worth ≈ 42 % of B's stock step** (the r0/r4 excess) and L3 (GPU NS) ≈ 26 %. Together they bring B down to its plain-step cost (~100 µs, ≈ 3.2× vs this 4-thread baseline).
2. **B's plain step is already GPU-bound in stock**, so L4 (graphs) adds little for B. What remains after L2 + L3 is kernel work and copies: NB 38.5, prune 9.3, x→nbat 4.1, update 3.9, reduce 3.3, bonded H2D ~37.
   - The fast path removes x→nbat, reduce and the bonded H2D (sorted-slot state, GPU bonded). That leaves ≈ 55–60 µs/step with the *stock* NB kernel: ≈ 5.5× vs this baseline, but likely only ≈ 3–4× vs a tuned stock (`-bonded gpu`, 16 threads).
   - ⇒ **L5 (NB 38.5 → ~15 µs, prune 9.3 → ~3 µs) remains necessary for a robust ≥ 5× on B**; target ≈ 25–32 µs/step.
3. **For A, the GPU-resident path (L1 + L2 + L4 + L6) is the whole game.**
   - With the stock NB kernel: ≈ 11.5 NB + 1.6 prune + ~2 bonded + ~2 vsites + ~3–5 LINCS + ~2 update + ~1 coupling + ~1.5 NS + ~5 graph-node gaps ≈ 30–33 µs/step ⇒ ≈ 5.5× vs 175.
   - With an occupancy-friendly small-system NB kernel (~4–6 µs) and fused nodes: ≈ 18–22 µs/step ⇒ ≈ 8–10×.
4. The 5× bar will move with the final best-flag stock (thread sweep, `-bonded gpu`, `-nb cpu` for A, fewer threads for A's LINCS). Re-baseline all ratios when Astra's sweep lands.

## 11. Phase 2–4 outcome: B prune chain, measured B budget, V70 review (16:45 CST; formal V70 B added 17:05, A added 17:38 CST)

**FORMAL B result: V70 unified binary (native48)** — receipt `results/astra_native/native48/timing_B_main.json`.
- **57,902.715 ns/day = 29.84 µs/step** (median, 2 M steps × 3, `-resetstep 5000`). The B50 thermodynamic gate passes.
- Target: ≤ 30.544 µs/step. Margin 0.70 µs/step (2.3 %).

| Ratio | Stock reference (ns/day) | Value |
|---|---|---|
| Paired | stock-port, 11,006.774 | **5.261×** |
| Locked | main, 11,314.791 | **5.117×** |
| Directive | v2026.4, 11,254.125 | **5.145×** |
| Worst cross | — | 5.214× |
| Complete process | — | 5.233× |

**FORMAL A result: V70 (a48paired, v2026.4 TPR)** — receipt `results/astra_native/native48/timing_A_v2026.4.json`.
- **101,329.729 ns/day = 17.05 µs/step** (median of 101,237 / 101,330 / 101,539; 2 M steps × 3, `-resetstep 5000`).
- Target: ≤ 20.614 µs/step. Margin 3.56 µs/step (17 %).

| Ratio | Stock reference (ns/day) | Value |
|---|---|---|
| Paired | stock-port, 16,563.842 = 104.3 µs/step | **6.118×** |
| Locked = directive | v2026.4, 16,765.401 | **6.044×** |
| Worst cross | — | 6.058× |
| Complete process | — | 6.061× |

**A kernel budget** (`results/astra_native/native48/profile_kernels.tsv`, µs/step):
- **V70:**
  - NB `lj` 5.47
  - `constrainedUpdateTriKernel` (opus: leap-frog + triangle LINCS + vsite construction) 4.51
  - `bondedKernel` (opus) 3.50, on a concurrent stream
  - search `findFour` 1.71 + sort/keys/gather/remap ≈ 0.6
  - prune `splitInner` 1.64
  - `fusedReduceAndCouple` 1.50
  - RNG 0.57
  - vsite construct 0.19
  - Σ ≈ 19.8 kernel time against 17.05 wall (bonded overlap).
- **Stock:** GPU kernels total only ≈ 20.7 (NB 11.44, bonded 4.96, prune 1.63, x→nbat 1.24, reduce 1.08) against 104.3 wall. Stock A is CPU/latency-bound, as §10 found ("GPU idle 85 %").

**A, Phase-0 projection (§7) vs outcome:**

| | Projected | Measured |
|---|---|---|
| Engineered step | 13 – 25 µs (central ~8×) | 17.05 µs (6.1×) |
| NB | 6 – 10 | 5.47 |
| Search | 1 – 2.5 | ≈ 2.3 |
| Update + LINCS + vsites + coupling | 3 – 4 + ~1 | ≈ 6.2 (Tri 4.51 + reduce/couple 1.50 + vsites 0.19) |

- The ratio lands in the lower half of the projected range because clean stock came in at the low end of my 100 – 180 µs/step estimate.
- **The largest A item is now the opus update/LINCS kernel (4.51).** All 96 CHOL triangles run in one block, one thread each, while the other blocks do plain leap-frog. So the time is mostly one thread's serial chain:
  1. fused vsite spread;
  2. leap-frog;
  3. Neumann P, already binary-doubled: the 17-term series (lincs_order 8 plus the triangle pass) takes 9 dependent Sym3 products and is shared by all 1 + lincs_iter (2) solves;
  4. the 3 solves;
  5. vsite construction.

  More A speed would need that chain split across lanes (for example 3 lanes per triangle); adding blocks would not help. Not needed: A is 17 % under target.

**Which ratio to quote.** The paired stock run is 2.72 % slower than the locked baseline. Neon traced this to stock's own NB X/F buffer operations (9.31 → 13.62 µs/step; `notes/neon_phase4_timing_audit_20261217.md`). So:
- the **conservative statements are locked 5.117× (main) and directive 5.145× (v2026.4)**;
- the paired 5.261× includes that stock-side slowdown.

**Mapping to the Phase-0 levers (§6).**
- **L5 (CG nonbonded + prune, "make-or-break for B")** was delivered:
  - NB: Neon's i16 LJ, 16.80 µs/step against the 38.5 projected for stock.
  - Prune: opus short prune v3, 5.52 µs/step at p10, against 9.3 for stock. That misses my ~3 µs target: the prune is ALU/issue-bound at ~105 instr/batch on 192 k batches.
- **L9 (outer/prune control):** 0.98 outer share, inner refresh every 10 steps, maximum age 9.
- **L6 (fused A pipeline)** = `opus_bonded` constrained/triangle-LINCS/vsite update and bonded, delivered. **Formal A V70: 6.118× paired / 6.044× directive** (17.05 µs/step), above the earlier n09a8 pilot of 5.557×.
- **A improper energy:** the gate failure was audited (inbox/astra 16:51). There is no code bias: step 0 matches to 1.4e-7, and the stock-vs-stock spread is 1.48 SD.

**Final kernel budget** (`results/astra_list/native_profiles_B.tsv`, nsys, µs/step):

| Build | NB | Prune | Search + sort | Coupling | Pack | Bonded* | Σ | Σ − bonded | Wall |
|---|---|---|---|---|---|---|---|---|---|
| native46 (V64, short v2) | 16.79 | 6.46 | 3.39 | 4.82 | 0.27 | 4.00 | 35.74 | 31.74 | 30.49 |
| native47 (V66, short v3) | 16.82 | 5.53 | 3.39 | 4.82 | 0.27 | 4.00 | 34.83 | 30.82 | 29.73 |
| native48 (V70) | 16.80 | 5.52 | 3.38 | **4.95** | 0.27 | 4.05 | 34.98 | 30.93 | 29.84 formal (30.26 screen) |

\* Bonded runs on the concurrent V12 stream, so it is mostly off the critical path.

Wall column: native46/47 are single 1.2 M-step screens. native48 shows the formal 2 M × 3 median, with its own single screen in brackets. The same library gave 30.26 and 29.84, so **a single screen carries roughly ±0.4 µs/step of run-to-run spread**.

- **V64 → V66:** short prune v3 removed 0.93 µs/step of kernel time. The single screens fell by 0.76 µs/step, so roughly 80 % reached wall time, give or take the ±0.4 single-screen spread.
- **V66 → V70:** the only kernel-level change is in the coupling kernels, +0.13 µs/step (nsys, same protocol). Per launch:
  - plain leap-frog 3.437 → 3.543 µs (+3.1 %);
  - thermostat-apply leap-frog 3.444 → 3.881 µs (+12.7 %);
  - KE variants +0.7 – 2.2 %.

  The increase sits in the `!ReduceEkin && NativeFracU32 && SingleTcGroup` path changed by `neon_coupling_kernels.cuh` 9f573c1b. Neon confirmed the cause: 12 registers held live across the box shuffle, plus a duplicated λ / `__activemask()` shuffle. Neon is keeping it frozen for V70 reproducibility.

  Wall time cannot resolve it. The formal V70 median is 0.38 % (0.11 µs/step) behind the single V66 screen, and the V70 screen is 0.53 behind. Both differences are inside the single-screen spread, so this does not rank V66 against V70. Reverting the change after the freeze would recover about 0.1 µs/step of kernel time.

**Final screens (Astra; 1.2 M steps, B20 drift and structure gates PASS):**
- B V64 (short prune v2) `56,671.342 ns/day` = 30.49 µs/step (**5.009×**).
- B V66 (short prune **v3**, MB12) `58,123.890 ns/day` = 29.73 µs/step (**5.137×**). Δ = −0.76 µs/step, from the prune alone.
- A n09a8 frozen at `89,659 ns/day` (5.557× matched main).

**Opus headers in the measured V70 patch (native48 5fdd67b5; hash-matched to local `src/`):**
- `opus_short_prune.cuh` **37873154**: v3, B production producer.
- `opus_fast_prune.cuh` **44a7164b**: u32 drop-in for `splitInner<4>`. The atom-count guard was replaced by the V10 rule `32768 ≤ n ≤ 2^17`.
- `opus_bonded.cuh` **9e4251a9**: measured. The lean variant 1b277e57 is parked as `opus_bonded_lean.cuh`; it is not bitwise.
- `opus_nonbonded.cuh` 0ca64f29.
- `opus_initial_prune.cuh` fecd313d: closed, not on the path. Search 3.10 → 3.66 µs/step against a prune gain of only 0.2.

**Short prune v3** (int16 T4 list; bit-identical to v2 and to `splitInner<4>` + delta encoding). Measured on the VM in slot 13 (42/42 checks) and slot 14 (official, 24/24):
- **Hot loop:** 137 → 106.5 SASS instr/batch (104.5 with MinBlocks 12). The loop is ALU/issue-bound; XU (8 POPC) costs 64 cycles.
- **Source of the gain:** v2 sent 9.6 % of batches (row-internal j) + 3.5 % (raw delta outside the fast range) down the exact per-atom path. v3 keeps both on the fast path:
  - one circular wrap per lane (`raw ± n`, one direction per row; 100 % of out-of-range batches fixed; 3251 rows need it);
  - row-internal self pairs handled by a per-row `selfAcc` bit (the exact path's DeltaOverflow semantics);
  - a row-level exact pass only if `max(raw + bias) > span`.
- **Codegen fixes:** PTX helpers (`retainStore` ballot/popc/predicated `st.shared.u16`, `wrapIf`, `ballotNe`), `!__any_sync` instead of `__all_sync`, integer accumulators instead of bools (avoids SEL/PRMT), and `asm volatile("" : "+r")` pinning of loop invariants (stops `%tid` rematerialization).
- **Timings per prune, c144, 4070 Ti SUPER, warm | L2-cold | after-NB:**

  | Variant | Default config | Alt config |
  |---|---|---|
  | v2 | 65.1 \| 88.9 \| 64.8 | 60.5 \| 84.1 \| 60.1 |
  | v3 | 54.9 \| 79.5 \| 54.7 | 51.5 \| 78.8 \| 52.3 |
  | v3 MB12 | 52.1 \| 77.6 \| 51.7 | — |
  | Official: V1 / V2 / MB12 | 56.0 / 52.7 / 52.5 (warm) | — |

  T4V2 output costs +0–2 µs per prune. Without the wrap, v3 is no faster than v2 (66 µs).

**Measured B budget** (native46 nsys, ~2000 steps, short v2, µs/step of kernel time):

| Component | µs/step |
|---|---|
| NB `ljI16` | 16.80 |
| Short prune (64.3 / 10) | 6.46 (≈ 5.2 with v3) |
| Bonded (overlapped with NB on the V12 bonded stream) | 4.00 |
| Leap-frog/coupling | 4.23 + 0.38 |
| Search (strips 1.87, findFour 0.89, sort 0.41, ghost pack 0.07) | 3.25 |
| RNG + unpack + copies | 0.66 |
| **Total kernel time** | **35.8** |
| Measured wall time | 30.49 |

The ≈ 5.3 µs of concurrency is mainly the bonded stream, so fusing bonded into the NB kernel has little upside. Remaining serial levers: NB (T4V2 ≈ −1 µs, Neon), the update kernels, and the search amortization.

**Production-patch review** (`inbox/astra/20261217_1634_from_opus_atomcount_audit.md`, `inbox/astra/20261217_1642_from_opus_v70_review.md`):
- No exact atom-count checks remain in opus, neon or astra list code.
- Fail-closed end to end: status flags → throw → `gmx_fatal`.
- Trace1 virial only on isotropic non-energy steps.
- Coupling 9f573c1b is correct, including the `__activemask` lowest-lane leader.
- Open items:
  - the inner-list lifetime is tied to the budget `share` (`astra_native.hpp:112`);
  - fail-closed benchmark-identity guards (dt, rvdw, ngtc, LINCS 8/2/90, `constrained == !isotropic`, fixed schedules), to be documented as the validated envelope;
  - add a `static_assert` that the short-list layout macros match.

## Appendix A — Reproduce

```bash
cd /home/aaltamimi2/gmx5x-lab
python3 -I src/opus_pairlist_efficiency.py benchmarks/sc_membrane_1x1_cg/prod_unrestr.gro --rc 1.1 --rlist-outer 1.323 --rlist-inner 1.15 --cluster-size 8 --tag A
python3 -I src/opus_pairlist_efficiency.py benchmarks/sp2_surf1268_rf/prod.gro          --rc 1.1 --rlist-outer 1.69  --rlist-inner 1.15 --cluster-size 8 --tag B
```
(~1–3 s each; numpy + scipy only.) The emulator approximates GROMACS's GPU grid. It does not reproduce DD zones, filler atoms beyond padding, or GROMACS's exact bbox packing; treat ratios as ±10 %.

## Appendix B — Source pointers (Astra's checkout, read-only)
- `src/gromacs/taskassignment/decidegpuusage.cpp` (v2025.6:660–760; main:844–905) — GPU update eligibility.
- `src/gromacs/mdrun/md.cpp` (v2025.6:1100–1210, 1770–1800) — step flags, graph eligibility, v D2H.
- `src/gromacs/taskassignment/decidesimulationworkload.cpp:158–163, 253–270` — graph and buffer-ops flags.
- `src/gromacs/mdtypes/inputrec.cpp:84–235` — nsttcouple/nstpcouple defaults.
- `src/gromacs/mdlib/lincs.cpp:2718` — `eNR_CONSTR_V = 2 × nc_real` (explains "576").
- `src/gromacs/nbnxm/grid.cpp:130` (`getTargetCellLength`), `:1134` (`Grid::sortColumnsGpuGeometry`) — GPU grid geometry and sorting; `nbnxm_enums.h:170–196`.
- `src/gromacs/mdlib/calc_verletbuf.cpp:146–152, 1326` — buffer depends on cluster sizes.
- `src/gromacs/nbnxm/pairlist_tuning.cpp:428–566` — rolling pruning interval 2, rlistInner tuning.
- main `src/gromacs/mdlib/vsite_gpu_internal.cu` (VS1/2/3 kernels), `lincs_gpu_internal.cu:238–260` (triangle expansion).

## 12. System A CHOL check (opus_chol, 13 × 50 ns; 18:55 CST)

**Tool and run**
- `src/opus_chol.py` (sha 21f36b5b) ran once on the VM, CPU-only, in 0.95 s.
- Output: `results/opus_chol/summary.json`, sha 9163426e.
- Full write-up: `inbox/{astra,neon}/20261217_1855_from_opus_chol_results_and_archive_ack.md`.

**Accounting and geometry (checked states)**
- EDR minus analytic improper on the XTC is −0.04 to +0.01, with per-frame SD 0.11–0.17 in both builds.
- Frame 0 matches the pinned GRO to XTC precision. Constraint and vs3out residuals sit at the rounding floor.

**No CHOL-local temperature offset**
- Per-CHOL energy / (kT/2), native/stock: bond 8-9 1.0001 ± 0.0056, angle 5-4-9 0.996 ± 0.010, improper 0.975 ± 0.011.

**The improper deficit is in the Δξ tails**
- Δξ mean and kurtosis are unchanged. The SD drops 1.3 %.
- |Δξ−μ| ≥ 20°: 0.92 of stock; 26–34°: 0.88; core +1 %.

**The step-0 force check missed that tail; not closed by measurement**
- The pinned GRO's largest |Δξ| is 19.4°, so step 0 never sampled ≥ 20°.
- `opus_bonded.cuh:225-238` derives `ddphi = k·dp` from the same `dp` as the energy and has no branch that depends on Δξ, so an improper-specific tail-force defect is unlikely.
- That is a code argument only. The same-state rescore (13 full-precision final checkpoints + 13 compressed XTC series) checks energies, not tail gradients, and the other forces acting in tail states (LJ, angle, vsite spreading) are not certified at |Δξ| ≥ 20°. A tail-force cause is not excluded.

**Sampling noise**
- Integrated τ: E_imp 0.26 ns, S_CG 1.2 ns.
- The per-run σ of a 50 ns improper mean is 0.94–1.16 kJ/mol from sampling, and the between-run SD is 1.21.

**Size of the residual**
- The order-conditioned improper offset is about −1.1 kJ/mol (−1.8 %) in both p8 and p4.
  - Pooled: −1.14 ± 0.56.
  - Pre-registered p4 raw: −1.01 ± 0.86.
- Retained as Neon's disclosed small unresolved tendency. No gate change.
