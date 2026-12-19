# P3 `S3-1`: Architecture for a ≥ 10× RF speedup on Systems A and B (OPUS, 2026-12-18)

`PI-SPLIT-OPUS-01` Step 2 (Track 1). This note covers design and estimation only: no code, no runs, `$0`.

**Physics stays identical:**
- same `.mdp`/`.top`/`.itp`;
- same integrator, cut-off and RF semantics;
- same coupling cadences and Verlet-buffer criterion;
- any-point `-cpi` preemption/resume.

Every measured number cites its receipt. Every other number is an estimate with its derivation, labelled **(est)**.
Inferences about where time goes are labelled **(inferred)**.

---

## 0. Summary

| | A (5,259 beads) | B (67,566 beads) |
|---|---:|---:|
| V70 now (`results/public_v70/timing_*`) | 17.05 µs/step | 29.70–29.84 µs/step |
| Fastest stock release (paired receipts, 4070 Ti S) | v2026.4: 104.3 µs/step | v2026.4: 155.7 µs/step |
| **10× target vs the fastest release** | **≤ 10.43 µs/step** (165.6k ns/day) | **≤ 15.57 µs/step** (111.0k ns/day) |
| Speedup still needed over V70 | 1.63× | 1.91× |
| Projected with this plan, central (est) | **6.6 µs/step (15.8×)** | **13.7 µs/step (11.4×)** |
| Projected range (est) | 5.2–8.0 (13.0–20.1×) | 10.2–17.2 (9.1–15.3×) |
| Hard floor on the 4070 Ti S (est) | ≈ 3 µs/step (latency) | ≈ 7.5 µs/step (shared-memory gather + FMA + L2) |
| What decides it | latency rework of four kernels (§3); `ncu` profile L-A1 first | NB ≤ ~9 µs (lab L-B1) and prune ≤ ~20 µs/call (L-B2) |

**Which stock release sets B's target.** NEON's 12:40 dispatch quoted B's target as 15.7 µs/step, which is against
`main` (157.0). In the V70 receipts, v2026.4 is the faster stock for B (155.7; paired ratio 5.243 < 5.261), so the
binding B target is **15.57 µs/step**.

### Verdicts

**B: 10× is reachable in the central case but not guaranteed.**
- **Where the time goes.** The V70 NB kernel (`ljI16Kernel`, 16.80 µs/step) is bound by its loads. In NEON's lab,
  the list + position load-only probe takes 13.78 of the kernel's 15.15 µs (`results/neon_u32_i16_20261217.md`).
  That is 17.8 cycles per warp-gather from L1.
- **SHD.** Serving the j-gathers from a per-block shared-memory halo (§2.2) costs 4–10.4 wavefronts per warp-gather,
  depending on bank conflicts (simulated, §2.2). Together with an instruction diet (§2.3), that gives NB 5.5–9.0 µs
  (est).
- **Whole step.** With the update fused into the NB epilogue and a prune that needs no outer list, B comes to
  10.2–17.2 µs/step, central 13.7.
- **Where it can fail.** If NB, prune and the epilogue all land at their pessimistic ends, B misses: 17.2 µs, 9.1×.
- **Without SHD** (L1 gathers kept), B caps at **≈ 20–24 µs/step (6.6–7.8×)**, even with every other item done.

**A: 10× is feasible with margin, if the latency work lands.**
- **A is latency-bound everywhere.**
  - Its NB (`lj` 5.47 µs) costs 13.9 µs per M list entries. B's NB costs 3.3 µs per M, so A's NB time is mostly
    fixed latency.
  - The triangle-LINCS update (4.51 µs) runs all 96 CHOL triangles in **one** block.
  - Per-call costs are far too large for 5k atoms: `findFour` 42 µs per NS, `fusedReduceAndCouple` 7.5 µs per call.
- **What 10× needs.** It requires 56–73% of the projected savings to materialise.
- **Order of work.** A persistent per-epoch kernel is optional and last. Lab L-A3 measures grid-barrier cost before
  any port.

---

## 1. Inputs and hardware model

### Measured inputs
- **Kernel profiles.** `results/public_v70/profile_kernels.tsv`: V70 `native48` (B) and `a48paired` (A), 2,001-step
  nsys windows, with call counts.
- **Timing.** `results/public_v70/timing_{A,B}_{main,v2026.4,v2025.6}.json`.
- **NEON phase-4 audit** (`notes/neon_phase4_timing_audit_20261217.md`).
  - A: Σ kernels 19.831 µs/step, wall 17.053, 0.72 µs/step graph gap.
  - V70 lists: A r_in 1.224 / r_out 1.411 nm, prune 8, NS every 25 steps; B r_in 1.257 / r_out 1.843 nm, prune 10,
    NS every 50 steps.
- **NEON's B roofline and lab results** (sm_89):
  - `notes/neon_B_roofline_and_cell_list.md`;
  - `results/neon_u32_i16_20261217.md`;
  - `results/neon_i16_gx1_20261217.md`.
- **Astra, G4 4080 S** (inbox 12:41): A V70 runs 99,382 ns/day at prune 4 and 103,505 ns/day at prune 8.

### Physics settings (verified in the benchmark files)
- **B** (`sp2_surf1268_rf/prod.mdp`): dt 0.02, `nstlist 50`, RF ε_r 15, isotropic C-rescale (τ_p 4), V-rescale
  (τ_t 1). B has no constraints.
- **A** (`sc_membrane_1x1_cg/mdp/05_prod_unrestr.mdp`): dt 0.02, `nstlist 25`, RF ε_r 15 (V70 `q_all_zero = 1`),
  semiisotropic C-rescale, LINCS order 8 / iter 2.
- **Coupling cadence.** In B, PC runs every 5 steps and TC every 10, so 19.9% of steps need the virial (NEON roofline
  §2; profile: B `postCouple` 401 calls per 2,001 steps).

### Composition (from `system.top`)
- **B:** 217 × `1268` surfactants (2,387 bonded beads) and 65,179 W (**96.47% bondless**).
- **A:** 96 each of XCER, CHOL and LGA (2,784 lipid beads), and 2,475 W (47.1%).
  - CHOL: 3 triangle constraints and 5 `virtual_sites3` each, so 288 constraints and 480 VS3 in total.
  - Bonded terms in total: 3,936 bonds, angles and dihedrals.

### Hardware

RTX 4070 Ti SUPER: AD103, 66 SMs, observed 2.82 GHz, 48 MB L2, 672 GB/s. RTX 4080 SUPER: 80 SMs, 64 MB L2,
736 GB/s.

Per sm_89 SM:
- 128 FP32 lanes/clk (64 of them also do INT32), issuing 4 warp-instructions/clk;
- L1/shared at 128 B/clk;
- ≤ 100 KB shared per SM and ≤ 99 KB per block (measured opt-in 101,376 B);
- 1,536 threads, 64K registers, 24 blocks.

Totals:
- FP32: 23.8 M lane-ops/µs on the 4070 Ti S (NEON measured 23.82 M) and 28.7 M on the 4080 S.
- SFU: NEON measured 5.96 M/µs. At one `rcp` per pair, MUFU never binds.
- L2: ~4.5 TB/s for reads. NEON measured **~1.28 TB/s for L2 stores** (`results/neon_i16_gx1_20261217.md`).

Throughput-bound kernels scale about 1.2× on the 4080 S; A's latency-bound kernels do not. A's V70 at prune 8 runs
103.5k ns/day on the 4080 S vs 101.6k on the 4070 Ti S: +1.9% for +21% SMs.

### Pair counts

ρ_B = 8.372 nm⁻³ and ρ_A = 9.743 nm⁻³. "Uniform" means the estimate assumes uniform density.

| System | Radius (nm) | Directed entries | Note |
|---|---|---:|---|
| B | r_c = 1.1 | 3.154 M (half 1.577 M) | the useful pairs |
| B | r_in = 1.170 (prune 4) | 3.784 M | NEON lab, measured |
| B | r_in = 1.263 (prune 8) | 4.603 M | NEON lab, measured; i16 list 9.21 MB |
| B | r_out = 1.843 | ≈ 14.8 M (uniform) | 59 MB as u32: **spills the 48 MB L2** |
| A | r_c = 1.1 | ≈ 286 k (uniform) | |
| A | r_in = 1.224 | ≈ 394 k (uniform) | |
| A | r_out = 1.411 | ≈ 603 k (uniform) | |

---

## 2. System B: 29.84 → ≤ 15.57 µs/step

### 2.1 Budget (V70 measured → 10× design, est)

| Component (calls per 2,001 steps) | V70 µs/step | Design | 10× µs/step (est) |
|---|---:|---|---:|
| `ljI16Kernel` (2,001) | **16.80** | shared-memory-halo directed 1×1 (SHD) plus instruction diet, §2.2–2.3 | **5.5–9.0** |
| `fusedLeapFrogZeroFAndCouple` (2,001) | 4.35 | update of the 65,179 bondless atoms in the NB epilogue; no f buffer to zero, §2.4 | 0.8–1.5 |
| bonded-atom update K2 (new, 2,387 atoms) | – | tiny kernel after NB and bonded, §2.4 | 0.6 |
| `shortPruneKernel` (201; 55 µs per call) | 5.52 | halo prune with no outer list, §2.5 | 1.2–3.1 |
| `uniformStrips` + `findFour` + sort/gather/keys/remap (41) | 3.39 | counting sort into cells at NS; no 59 MB outer-list write | 0.3–0.5 |
| `bondedKernel` (2,001) | 4.05 (overlapped) | stays concurrent with NB | 0 (critical path) |
| bonded co-run interference | ≈ 1.3 (inferred¹) | same | 0.3–1.0 |
| `postCoupleScaleAndStopCm` (401) | 0.39 | unchanged; trace-only virial on non-energy PC steps (§2.6) | 0.3 |
| `advanceEpoch`, `unpackU32ToX`, `packU32Ghost`, `snapshot` | 0.59 | ghost writes in the epilogue; unpack only for output | 0.4 |
| graph gaps and launch | (in wall²) | 2 kernels per step, plus 1 on PC steps | 0.8 |
| **Wall** | **29.84** | | **10.2–17.2** (central 13.7) → 9.1–15.3× (central 11.4×) |

¹ The production NB averages 16.80 µs/step. NEON's standalone lab at s = 8 gives 0.8 × 15.15 (plain) + 0.2 × 16.83
(virial steps) = 15.49. The ≈ 1.3 µs/step gap is attributed to sharing SMs with the co-running `bondedKernel` and to
production overheads (inferred; not separately measured).

² The V70 kernels other than `bondedKernel` sum to 31.04 µs/step, more than the 29.84 wall, so another ≈ 1.2 µs of
overlap already exists in V70.

**What 10× requires.** NB ≤ 15.57 − (rest) = **7.4 / 9.1 / 10.9 µs** when the rest of the step lands at its
pessimistic / central / optimistic estimate.

### 2.2 Why NB is load-bound, and the shared-memory halo (SHD) design

**The V70 kernel** (NEON's I16 lab design):
- directed (full) 1×1 list;
- T = 4 lanes per i-atom, V = 2;
- circular `int16` j-deltas over ghost-padded U32 fractional positions;
- Anton-style `uint4` wrapped PBC;
- warp-uniform pure-W path (86.7% of warps);
- `rcp.approx.ftz.f32`.

**Where its time goes** (B, s = 8, 4.603 M entries):

| Probe | µs |
|---|---:|
| list loads only | 4.98 |
| list + position loads | **13.78** |
| full kernel | **15.15** |

- **Per warp.** The load-only probe works out to 4.603 M/32 warp-iterations over 66 SMs in 13.78 µs, i.e.
  **17.8 cycles per warp-iteration** of L1 gathers.
- **Compute is nearly hidden:** (15.15 − 13.78)/4.603 = 0.3 µs/M.
- **So cutting load wavefronts is what helps;** more FLOP efficiency alone cannot.
- **Prior lab:** NEON's 4×1 layout cut the load probe to 9.13 µs, but its 8.88 M unconditional evaluations cost
  +15.69 µs. That branch is closed.

**SHD (shared-memory-halo directed):**
- **Block assignment.** Each block owns a compact brick of 256–512 consecutive i-atoms in cell order. There are 132–264
  blocks: one wave at 2–4 blocks per SM.
- **Halo size.** The halo is the union of the brick's inner-list j-atoms. A brick expanded by r_in on every side gives
  an upper bound (est):

  | Brick | Halo atoms | Shared memory |
  |---|---:|---:|
  | 256 i-atoms | 1.37–1.51 k | 21–24 KB |
  | 512 i-atoms | 2.07–2.26 k | 32–35 KB |

  These hold at r_in = 1.17–1.263.
- **Halo loading.** Each step, the block loads its halo once into shared memory with `cp.async` (sm_80+), as
  cell-contiguous coalesced runs. That is 4.4–6.4 MB per step from L2 in total, ≈ 1.0–1.4 µs of L2 read time,
  overlapped across blocks.
- **List format.** The prune (§2.5) writes the list as **block-local 16-bit halo indices**, the same 2 B per entry as
  today's i16 deltas.
- **Bank-conflict cost** (simulated, 200k trials):
  - An `LDS.128` gather is served in 4 quarter-warp phases.
  - Within a phase, 8 lanes hit 8 16-byte super-banks:
    - random addresses average a max load of **2.60**, i.e. **10.4 wavefronts per warp**;
    - if each i-atom's 4 lanes read 4 consecutive halo slots, as cell-ordered runs often give, the average is
      **7.5 wavefronts**;
    - the hard minimum is **4**.
  - The prune can order each list so that the lanes of a phase hit distinct banks ("bank-aware order"). That should
    give about 5 wavefronts.
- **Gather floor** at s = 8 / s = 4:

  | Access pattern | Wavefronts per warp | s = 8 (µs) | s = 4 (µs) |
  |---|---:|---:|---:|
  | random | 10.4 | 8.1 | 6.7 |
  | runs of 4 | 7.5 | 5.8 | 4.8 |
  | bank-aware | 5 | 3.9 | 3.2 |
  | minimum | 4 | 3.1 | 2.5 |

  The current L1 path costs 17.8 cycles per warp-iteration.
- **Occupancy.** At 2–4 blocks of 256 threads per SM (limited by shared memory), there are 16–32 warps per SM, enough
  to cover ~30-cycle shared-memory latency. The gathers (MIO pipe) and the FMA work overlap.
- **Determinism.** No atomics: each i-atom's force is complete within its own lanes.

**Coordinates and accuracy.** When the halo is loaded, it is unwrapped into **brick-relative FP32 coordinates**: one
int32 wrapped difference and one convert per halo atom, not per pair. The inner loop's dx is then 3 `FADD`. This
replaces 3 `IADD` + 3 `I2F` + 3 `FMUL` per pair and is the core of §2.3's diet.

The cost is precision:
- **V70:** exact integer differences, then one FP32 rounding. relF is 8.1e-7 against the exact FP64 reference
  (`results/neon_u32_i16_20261217.md`).
- **SHD frame:** brick-relative values ≤ ±4 nm round to ≤ 1.2e-7 nm per coordinate.
- **Stock GROMACS:** absolute FP32 coordinates in B's 20 nm box round to ≤ 9.5e-7 nm. So the SHD frame is about 8×
  finer than stock's own coordinate resolution, but coarser than V70's.
- **Gate (L-B1):** relF against the FP64 reference ≤ 2e-6, a 5× margin to T1-F's 1e-5.
- **Fallbacks** if the gate fails:
  1. NEON's measured "RelOff" split: an exact integer cell-base delta plus small FP32 intra-cell offsets. It measured
     relF 7.8e-7 in the 4×1 lab.
  2. The per-pair int32 difference, at about +1 µs.

16-bit fixed point or FP16 coordinates are **rejected**: their 1.2e-4 nm resolution or worse gives per-pair relF of
~1e-3.

### 2.3 Instruction diet (compute floor)

Once gathers are cheap, NB is bounded by issue. Two estimates of the cost per entry:
- **Pessimistic, measured:** NEON's 4×1 lab gives 1.77 µs per M evaluated pairs, (24.82 − 9.13)/8.88 M, about
  42 lane-ops per pair. Over 4.6 M entries that is **8.1 µs**.
- **Optimistic, counted:** a minimal pure-W pair needs about **22 lane-ops**:

  | Step | Lane-ops |
  |---|---:|
  | list-load share | 0.5 |
  | shared-memory address | 1 |
  | dx (3 `FADD`) | 3 |
  | r² | 3 |
  | cut-off test and select | 2 |
  | `rcp` (MUFU) | 1 |
  | r⁻⁶ | 2 |
  | F/r | 3 |
  | accumulate | 3 |
  | loop overhead | 3.5 |
  | **Total** | **22** |

  At full issue that is **4.25 µs (s = 8) or 3.49 µs (s = 4)**; at about 75% issue efficiency, 5.7 / 4.7 µs.

**NB estimate.** NB ≈ max(gather, compute) × ~1.15 for overlap inefficiency, plus about 0.3 µs for virial steps. That
gives **5.5–9.0 µs (est)**, central ≈ 7.

**Levers, in order:**
1. brick-relative FP32 coordinates (−6 to −9 ops per pair);
2. template-specialised plain, trace-virial and energy variants;
3. `short2` list loads (V = 2);
4. no type lookup on pure-W warps (already the case);
5. unroll by 2 for ILP;
6. scan T ∈ {4, 8, 16} for register pressure vs warps per SM.

### 2.4 Fuse the update into the NB epilogue

**Bondless atoms.** With a directed list, f_i is complete as soon as its lanes reduce it. For the **65,179 bondless
atoms (96.47%)**, lane 0 then runs leap-frog with λ_TC (precomputed, as now) and writes:
- x(t+1) as packed U32 plus its ghost copies, into the **other** buffer of a ping-pong pair, so other blocks still
  read x(t);
- v(t+1);
- KE and virial partials on TC/PC steps, as block partials closed by a last-block-done reduction.

These atoms have no force buffer, so nothing needs zeroing.

**Store bandwidth is the constraint.**
- **The bound.** V70's `fusedLeapFrogZeroFAndCouple` (4.35 µs) is consistent with being bound by L2 store bandwidth.
  It writes v, x, pBase and the zeroed f: about 4.8 MB at ~1.28 TB/s. NEON's `WriteFracU32` measured +1.25 µs for
  pBase alone (1.605 MB).
- **Epilogue stores.** The epilogue writes v and the ghost-padded U32 x only, about 2.7 MB. That is about 2.1 µs of L2
  store time, spread under NB's 5.5–9 µs.
- **NB reads.** List, halo and v come to about 15–17 MB, about 3.5 µs.
- **Optimistic end.** There, the L2, gather and FMA limits roughly coincide (est). This is why the epilogue is budgeted
  at 0.8–1.5 µs, not 0.

**Bonded atoms.** The **2,387 bonded atoms** keep f_nb in a small buffer. `bondedKernel` runs concurrently from step
start; it needs only x(t). A tiny K2 (19 blocks of 128 threads) then updates those atoms with f_nb + f_bond.

**PC steps.** C-rescale needs the step's full pressure before scaling (μ comes from a grid-wide reduction), so scaling
and re-packing stay in the separate `postCouple` kernel on PC steps, as in V70.

### 2.5 Prune without an outer list

**The problem.**
- V70 prunes every 10 steps from an outer list of ≈ 14.8 M directed pairs at r_out = 1.843 nm (59 MB, larger than
  the 48 MB L2).
- At NS, `uniformStrips` writes that list (91 µs per call, ≈ DRAM write time for 59 MB).
- Each prune then gathers 14.8 M candidate positions through L1: 55 µs per call, 5.52 µs/step.

**Erratum (2026-12-18 16:31 CST; see `notes/opus_p3_lb2v2_design.md` §0–§1).**
- The "59 MB" figure assumed one u32 per directed pair. V10 4×1 outer entries are one u32 per (4-atom row, j) with a
  4-bit row mask: about 6.2 M entries, 23.6 MB live (103 MB padded span). That fits L2.
- The outer stream does not dominate the prune: fast-prune V2 had a 50.6 µs no-output floor and loads alone took
  21 µs. v3 issues about 24 M warp-instructions per call (about 35 µs at full issue) of its 55 µs; the other
  about 20 µs is non-issue time that probe P0 splits.
- `uniformStrips`' 91 µs is mostly candidate work. The non-overlapped share of its write is unmeasured.
- The −2.4 to −4.3 µs/step below is therefore not supported by the receipts. The L-B2-v2 assessment predicts at most
  about 1 µs/step for a cell-direct exact prune.

**Replacement: halo prune.**
- **Cells.** Counting-sort atoms into cells (side about r_in/2) at NS, or at every prune if drift requires it; cells
  that are stale since the last NS need their stencil reach grown by 2·d_max.
- **Prune pass.** Every s steps, each block takes its brick and loads its halo from the cell stencil into shared
  memory. It tests about 195 candidates per i-atom: ≈ 13.2 M checks per prune at 10 lane-ops each, ≈ 5.5 µs of
  issue, overlapped with 11–23 µs of shared-memory gathers (5–10.4 wavefronts per warp-gather, §2.2). A broadcast
  layout (the 32 lanes are i-atoms of neighbouring sub-cells walking one shared union stencil, 1 wavefront per
  32 checks) trades about 2.3× more checks for cheap gathers: ≈ 13 µs of issue. It then writes the block's halo index set and its local 16-bit inner
  lists, which are exactly SHD's input.
- **Estimate: 12–25 µs per prune, 1.2–3.1 µs/step at s = 8–10.**

**Alternative, decided in L-B2: a GROMACS-style prune fused into NB.** On prune steps, the NB kernel walks the
candidate stencil, evaluates the in-cut-off pairs and writes the next inner list. That saves one pass of gathers and
one graph node, but makes NB on prune steps about 2–3× slower. The amortized cost is similar.

**Choice of s.** A cheaper prune makes s a free variable again. s = 4 cuts NB entries by 17.8% (4.603 → 3.784 M),
about −1 to −1.6 µs of NB. It doubles the prune's per-step cost, though, so s = 8–10 is expected to stay optimal.
The choice is made from measured NB(s) + prune(s)/s.

**Physics guarantee.** The buffer criterion is unchanged: r_in(s) still satisfies V70's rule,
`p_loss + inner_loss ≤ 0.5 bar` at the same `verlet-buffer-tolerance`. An exhaustive prune within r_in is at least as
complete as one from a pre-filtered outer list.

### 2.6 Smaller B items

- **Trace-only virial.** Isotropic C-rescale needs only P = tr(Ξ)/3 on PC steps that write no energy: 1 FMA per pair
  and 1 shared slot instead of 6. NEON estimates **≈ −1.0 µs/step on the V70 kernel**; the saving is smaller after
  SHD. The full tensor stays on energy steps.
- **`9f573c1b` coupling hoist (+0.13 µs).** Re-measure it paired in the same lab session, and revert it if the cost is
  confirmed.
- **Half list with warp-aggregated shared-memory atomics** (Newton's third law: ≈ 2.3 M evaluations instead of 4.6 M).
  - It halves FMA work.
  - It costs about 6.9 M shared-memory float atomics per step.
  - It adds a halo force flush of about 0.8–1.2 M **global** float atomics; sm_89 has no `red.global.v4.f32`, which
    needs sm_90.
  - It makes forces nondeterministic.
  - **Second-line option:** only if SHD turns out compute-bound above about 8 µs.
- **Persistent multi-step kernel for B.** It would save K2 and one or two launches (≤ 1 µs/step). B's step is long
  enough that graph costs are small, so it is **low priority** (unlike A).

### 2.7 B feasibility bound

**Floor (4070 Ti S, est): ≈ 7.5 µs/step (≈ 21×).**

| Item | µs/step |
|---|---:|
| NB + epilogue, set by the larger of shared-memory gather (3.1–3.9 at s = 8), FMA issue (≥ 4.25 at s = 8) and L2 store time (≈ 2.1, overlapped) | ≈ 4.5–5 |
| prune (12 µs per call at s = 10) | ≈ 1.2 |
| sort, PC, misc and gaps | ≈ 1.5 |

**10× needs:**
- NB ≤ 7.4–10.9 µs (central 9.1; §2.1);
- prune ≤ ~20 µs per call;
- epilogue ≤ ~1.5 µs.

**Without SHD** (L1 gathers kept): NB stays at the measured 15.15–15.5 µs (s = 8, plain to virial-step average). B is
then 20–24 µs/step, **6.6–7.8×**. **SHD is the go/no-go for B's 10×** (lab L-B1).

**4080 S:** NB and prune scale about 1.2× (80 SMs), which adds about 1.5–2 µs of margin. The stock baseline must be
re-measured on that host (§6).

---

## 3. System A: 17.05 → ≤ 10.43 µs/step

**Composition.** 5,259 beads in 539.8 nm³ (96 XCER, 96 CHOL, 96 LGA, 2,475 W), with 288 triangle constraints,
480 VS3 and 3,936 bonded terms.

**What dominates.** **Latency and per-kernel fixed cost.** At 4 lanes per i-atom the step offers only about 660 warps
of NB work, about 10 per SM against a capacity of 48.

### 3.1 Budget (V70 measured → 10× design, est)

| Kernel (calls per 2,001) | V70 µs/step (per call) | 10× (est) |
|---|---:|---:|
| `lj` (2,001) | 5.47 | 1.8–2.5 |
| `bondedKernel` (2,001, concurrent) | 3.50 | ≤ 1.8–2.5, hidden under `lj` |
| `constrainedUpdateTriKernel` (2,001) | 4.51 | 1.2–1.8 |
| `findFour` (81, every NS) | 1.71 (42 µs) | 0.4–0.6 |
| `splitInner` (321) | 1.64 (10 µs) | 0.5–0.8 |
| `fusedReduceAndCoupleFloat4` (401) | 1.50 (7.5 µs) | 0.2–0.4 |
| `advanceEpochAndPrefetchRng` (82) | 0.57 (14 µs) | 0.1–0.2 |
| others (radix sort, `constructVs3Out`, `postCouple`, snapshot, …) | 0.94 | 0.5–0.7 |
| graph gaps (non-kernel) | 0.72 | 0.5–1.0 |
| **Wall** | **17.05** | **5.2–8.0** (central 6.6) → 13.0–20.1× |

**Why each kernel is slow (inferred; L-A1 confirms) and the design for it:**
- **`lj`.**
  - Why: it costs 13.9 µs per M entries. The FLOP floor is ≈ 0.4 µs, and the L1-gather floor at 17.8 cycles is
    ≈ 1.2 µs. With so few warps, the serial j-loops are latency-bound.
  - Design: T = 8 lanes per i-atom (42 k threads), plus brick halo staging with brick-relative FP32. An 80-atom brick
    per SM needs a ≈ 870-atom halo (14 KB) at r_in 1.224. Water (47%) is updated in the NB epilogue.
- **`bondedKernel`.**
  - Why: about 3.9 k terms, latency-bound.
  - Design: it must stay at or below `lj`, or it becomes the critical path once `lj` shrinks. Use a warp per term
    type, skip reductions on plain steps, and keep the f_bond buffer.
- **`constrainedUpdateTriKernel`.**
  - Why: all 96 triangles run in block 0, one thread each. The arithmetic chain of order 8 / iter 2 is about 1–2 k
    cycles ≈ 0.4–0.7 µs (est). The rest is dependent load chains (vsite spread, then x/v/f), the 13-value FP32
    shuffle reduction (5 dependent levels) and the FP64 tail.
  - Design: an `ncu` source profile first (L-A1). Then:
    - issue all 27 or more loads up front to collapse the round trips;
    - a reduction-free variant on plain steps;
    - VS3OUT construction stays fused (V71 already does this);
    - non-CHOL leap-frog moves to the NB epilogue.
- **`findFour`.**
  - Why: a multi-kernel NS chain for only 5 k atoms.
  - Design: one fused cell build (counting sort plus reorder).
- **`splitInner`.**
  - Why: the outer → inner prune.
  - Design: a halo prune as in §2.5; choose p = 4 vs 8 by measurement. On the G4 4080 S, V70 p8 is 4.1% faster than
    p4 (103,505 vs 99,382 ns/day).
- **`fusedReduceAndCoupleFloat4`.**
  - Why: a serial multi-pass reduction plus the coupling math.
  - Design: block partials inside the update kernel, with last-block-done coupling.
- **`advanceEpochAndPrefetchRng`.** Fold it into the NS kernel.

**10× threshold.** A needs ≤ 10.43 µs/step, i.e. 6.62 µs of the projected 9.05–11.85 µs savings (56–73%).

**Risk case.** If bonded does not shrink, the critical path becomes max(`lj`, bonded) = 3.5 µs, adding 1.0–1.7 µs.
The total is then ≈ 6.9–9.0 µs: still ≥ 11.6×.

### 3.2 Persistent per-epoch kernel (optional, last)

**Single-block whole step: rejected.** A's NB alone needs ≥ 394 k × 22 / (128 lanes × 2.82 GHz) ≈ **24 µs** on one
SM.

**Viable form: a cooperative grid of ≤ 66 blocks per NS epoch (25 steps).**
- **Structure.** 2 grid barriers per step: one after forces, one after the update. The coupling reduction rides the
  second barrier, closed by the last block to finish.
- **Gain.** It removes kernel ramp/drain and the 0.72 µs/step of graph gaps.
- **Cost.** Each custom barrier costs about 2 L2 round trips plus skew, est 0.5–1 µs on 66 SMs and less on fewer SMs.

**Net: −1 to +1 µs/step, unknown.** Lab L-A3 measures sm_89 grid-barrier latency on 8, 16, 33 and 66 SMs before any
port.

**Preemption.** One thread polls a mapped host flag each step and exits at the next NS boundary. This matches GROMACS
signal semantics (checkpoint at the next NS step). The host keeps the V71.2 async `cudaEventQuery` poll at
~0 µs/step.

### 3.3 A feasibility bound

**Floor (est): ≈ 3 µs/step (~35×).** The step's dependent chain is:
1. NB, ≈ 1.2–1.5 µs including ramp;
2. update/LINCS/VS3, ≈ 1–1.5 µs;
3. amortized coupling and NS, ≈ 0.3 µs.

**10× needs** about 6.6 µs of the ≈ 14 µs of above-floor time removed.

**Main levers:** `lj` (with bonded, which must shrink alongside it) and the triangle update, together ≈ 6 µs of the
savings.

---

## 4. Cross-cutting invariants (any design must keep them)

1. **Physics.**
   - Same terms: exact r_c = 1.1 potential-shift LJ and the same RF expressions (`q_all_zero` omissions as in V70).
   - Same integrator and λ_TC/μ_PC cadences.
   - Same constraint algorithm and parameters: A uses LINCS order 8 / iter 2, triangle path as in V70.
   - Inner/outer radii stay engine-internal, under V70's buffer rule.
   - Validation stays the locked §1 harness: T0-G1, Test C plus Option A, and T6 timing.
2. **Accuracy.** relF against the FP64 reference ≤ 2e-6 for any new coordinate frame (§2.2), well within T1-F's 1e-5.
3. **Determinism class.**
   - SHD and the epilogue update use no per-atom atomics.
   - Order-sensitive FP32 sums stay in the classes §1 has already characterised: bonded `addF` and the shared-memory
     LINCS reductions.
4. **Checkpoint/resume.**
   - Device state at every step boundary is complete: x, v, λ/μ history, RNG epoch and ghosts.
   - Ping-pong position buffers are resolved before any snapshot.
   - The epoch/NS structure is unchanged, so `-cpi` at any NS boundary and SIGTERM handling stay as in V70 + V71.2.
5. **No `.mdp`/`.top` change.** Nothing changes beyond `nsteps` on the CLI.

---

## 5. Lab plan

These are standalone sm_89 labs on the existing fixtures, ≤ 1 VM-minute each, ordered by value per cost.

| Lab | What | GO / NO-GO (4070 Ti S; scale ×1.2 for 4080 S) | Gain if GO |
|---|---|---|---:|
| **L-B1** | SHD NB on `build/list/B.cgl`. Variants: 256/512-atom bricks; T = 4/8/16; brick-relative FP32 vs U32 dx; pure-W path; random vs runs vs bank-aware list order; s = 4/8. Report relF vs FP64 and the `ncu` shared-memory wavefronts per request | plain ≤ 8.5 µs at s = 8: GO; 8.5–11: partial; > 11: B 10× is NO-GO on this path | −7.8 to −11.3 |
| **L-B2** | Halo prune writing SHD halo sets and local lists: per-lane vs broadcast layout, separate vs fused into NB; count parity with the exact r_in list | ≤ 20 µs per call | −2.4 to −4.3 |
| **L-A1** | `ncu` source-level profiles of A's `lj`, `constrainedUpdateTriKernel`, `bondedKernel`, `fusedReduceAndCouple` and `findFour` on the existing V70/V71.1 binary. **No code change** | – (locates the time) | enables §3.1 |
| **L-B3** | NB + epilogue update + K2 in one step graph, with ping-pong positions; compare one step to V70 in the bitwise class | B step ≤ 13.5 µs, given L-B1 GO | −2.3 to −3.0 |
| **L-A2** | A NB at T = 8 with brick-relative FP32 halo staging, plus the bondless epilogue update | `lj` ≤ 2.5 µs | −3.0 to −3.7 |
| **L-A4** | Triangle update rework (loads issued up front, reduction-free plain variant) and last-block-done coupling | update ≤ 1.8 µs; coupling ≤ 1.5 µs per call | −3.8 to −4.6 |
| **L-A3** | Grid-barrier latency on sm_89 (cooperative launch on 8/16/33/66 SMs) | barrier ≤ 0.5 µs at the chosen SM count | −1 to +1 (decides §3.2) |
| L-B4 | Trace-only virial on isotropic PC steps; paired re-measure of `9f573c1b` | pressure scalar from the same formula | −0.2 to −1 |

**Integration order:**
1. **L-A1 and L-B1 first.** Both are cheap, and both decide feasibility.
2. **B:** L-B2, then L-B3.
3. **A:** L-A2, then L-A4.
4. L-A3, only if A is still above about 9 µs/step.

Each integrated step re-runs the locked §1.1–§1.3 gates. §1.4 is now Track 2's.

---

## 6. Risks and open questions

- **SHD halo size.** Membrane and surfactant regions are less regular than water, so halos may run about 1.3× over the
  uniform estimate. Shared memory per block then rises to about 46 KB, and occupancy drops to 2 blocks per SM.
  Mitigation: 256-atom bricks, sized adaptively from cell counts.
- **Bank conflicts** are the widest NB uncertainty: 3.9 vs 8.1 µs at s = 8. L-B1 must report measured wavefronts per
  request.
- **Bonded on the critical path, and co-run interference.** Once NB shrinks, bonded must shrink too: A 3.50 µs and
  B 4.05 µs, both concurrent. For B, the ≈ 1.3 µs/step interference is inferred, not measured.
- **The 4.51 µs triangle update** is not explained by arithmetic. L-A1 may show the cost is elsewhere, for example in
  the leap-frog blocks' tail.
- **Per-host baselines.** Stock B looks partly host/launch-bound on the 4070 Ti S. Its GPU kernels sum to ≈ 63.5 µs/step
  (nbnxm F 38.81, prune 7.22, bonded 6.69, x_to_nbat 3.97, leapFrog 3.49, reduce 2.83, scale 0.53) against a
  157 µs/step wall. Stock speed therefore depends on the host CPU, so the 10× claim must be made per host and GPU, with
  stock re-measured paired on that host (for example the G4 Ryzen 9 5950X + 4080 S).
  - **First evidence: G4 live §1.3** (Astra inbox 13:05, preliminary trial 1).
    - A stock v2026.4 runs 15,039 ns/day at p4 and 14,761 at p8, slower than its 16,564 on the 4070 Ti S host.
    - V71.1/stock is therefore 6.43× (p4) and 6.89× (p8) there.
    - A 10× on that host would need ≈ 11.7 µs/step at p8, against v2026.4 only.
- **Questions for NEON:**
  1. Confirm the binding B target vs v2026.4 (15.57 µs/step).
  2. Should Astra run L-A1 (`ncu`, no code change) at the end of the current G4 lease, or on the next Track-1 lease?
