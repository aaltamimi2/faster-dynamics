# L-B3 design: System B epilogue update fusion + epoch overlap (S3-1-OPUS-07, Task 2)

This is a design only: $0, no code, no VM. I will not write the lab until NEON has reviewed this and S3-2-FORMAL-A
has landed. Numbers marked (est) are my estimates. Every other number comes from a receipt.

## 1. Baseline: B p10 on G4 (RTX 4080 SUPER)

**Formal.** V71.3 runs at 66,410.650 ns/day, i.e. **26.020 µs/step (5.909×)**
(`inbox/neon/20261218_1534_from_astra_v713_timing.md`).
- The 10× target is **15.374 µs/step**, which needs −10.646 µs/step (−40.9%).
- Stock is 11,239.785 ns/day = 153.740 µs/step.

**nsys partition.** Source: `results/astra_s2/v71-05/L-A1-v4/rf713-pair-v713-p10.json`, V71.3, 1,800 steps,
wall 27.316 µs/step. Formal / nsys = 0.9526, and I use that factor below.

| Exclusive (solo) time | µs/step |
|---|---:|
| NB region: `ljI16` solo 11.522 + `ljI16` running alongside bonded 3.375 + bonded solo 0.125 | **15.022** |
| update (`fusedLeapFrogZeroFAndCouple`) | 3.939 |
| prune (`shortPruneKernel`, every 10 steps) | 4.319 |
| search 2.331, sort 0.586, conversion 0.186 | 3.103 |
| epoch (`advanceEpochAndPrefetchRngKernel`, 36 × 10.156 µs) | 0.203 |
| post 0.335, memset + other 0.091, gaps 0.304 | 0.730 |

**Update kernel by step class** (count out of 1,800; mean µs per call):

| Class | Calls | Mean µs |
|---|---:|---:|
| Non-reducing: plain | 900 | 2.958 |
| Non-reducing: λ only | 180 | 3.241 |
| `ReduceEkin`: Diag3 | 324 | 4.142 |
| `ReduceEkin`: + pressure / C-rescale | 180 | 5.459 |
| `ReduceEkin`: + next V-rescale | 162 | 6.403 |
| `ReduceEkin`: Full6 | 36 | 7.779 |
| `ReduceEkin`: + VCM | 17 | 10.760 |

- **Non-reducing steps are 60% of all steps and cost 1.803 µs/step of update.**
- Reducing steps are 40%, because the KE half-step pairs fall on PC/TC steps.

## 2. Design

### B3-a: water (W) epilogue in `ljI16Kernel`, non-reducing steps only

**What exists today** (`src/neon_i16_nb.cuh`):
- 4 lanes per atom, 8 atoms per warp, directed 1×1 list.
- After two xor shuffles, lane `sub == 0` holds the complete NB force f_i.
- For W rows it does a plain `f[i]` store. Bonded-type rows use `atomicAdd` (V12).
- The NB kernel reads only `pBase`. It never reads float4 `x`.

**The new `Epi` flag.** It is a template flag, used only on non-reducing steps. For each W row (65,179 = 96.47% of
atoms), lane 0 of the row:
- applies V71.3's leap-frog with the **same expression** (ApplyLambda variant on λ steps, λ read from
  `CouplingState`);
- stores `x'` and `v'` **in place**;
- writes `pBase'` and its ghost copies into the **other buffer of a `pBase` ping-pong pair**;
- writes no f.

**Hazards:**
- `pBase(t)` is read by every NB warp, so the ping-pong is mandatory (the epilogue would otherwise overwrite x(t)
  while other warps still read it).
- `x` and `v` in place are safe:
  - NB never reads float4 `x`/`v`;
  - `bondedKernel` reads only bonded atoms;
  - prune and unpack run in other kernels.
- An epoch is 50 steps, an even number, so NS and the full re-pack always land on buffer A. Prune and `unpackU32ToX`
  must take the live buffer.

**Cost model (est):**
- About 5 extra L1 wavefronts per warp (x, v, ld/st, pBase′; minus the f store), against about 170–340 in the row
  loop (+1.5–3%).
- About 50 warp-instructions per 8 rows.
- 2–3 dependent loads, exposed only in the last wave.
- **Total: +0.3 to +0.7 µs per fused NB call.**
- **Register check:** ptxas `-v` must stay in V71.3's occupancy step. If it does not, load `x_i`/`v_i` after the row
  loop instead of prefetching them.

### B3-b: bonded atoms (217 × 11 = 2,387), updated by whichever contributor arrives last per molecule (no K2 kernel)

**Counter.** Each molecule m has a counter `cnt[m]` with target T_m = 11 + B_m. B_m is the number of
`bondedKernel` blocks whose term range touches m; it is static and set once at setup.

**Who increments the counter:**
- **An NB row of a bonded atom:** the existing V12 `atomicAdd` into `f`, then `__threadfence()`, then
  `atomicAdd(&cnt[m], 1)`.
- **A bonded block:** its terms, `__syncthreads()`, `__threadfence()`, then one `atomicAdd` per molecule it touched.

**The last arriver** (the one whose `atomicAdd` returns T_m − 1):
- runs `__threadfence()`;
- reads `f` with `__ldcg` (L2, so never a stale L1 copy);
- leap-frogs m's 11 atoms with the same expression;
- writes `x'`, `v'` and `pBase'` (with ghosts);
- zeroes `f[a]`, which replaces `ClearSelectedOnly` on fused steps;
- sets `cnt[m] = 0`.

**Why this is safe and cheap:**
- No thread ever spin-waits, so nothing assumes forward progress between kernels.
- Given f, the result is deterministic.
- The updates are spread over the kernel. Only a molecule whose last NB row falls in the final wave adds tail time
  (+0.1–0.4 µs per call, est).
- The slot→molecule tables are rebuilt at NS, folded into `gather`: about +1 µs per NS, ≈ +0.02 µs/step.

**K2 as a reference only.** A separate 19×128-thread kernel after NB + bonded would add 1.1–1.4 µs per fused step
(est). That leaves a net of only −0.3 to −0.8 µs/step. I keep it as lab arm E1 for correctness, not as the design.

### B3-c: epoch overlap

**What it is now.** `advanceEpochAndPrefetchRngKernel(CouplingParams const*, CouplingState*, int)` runs once per
50-step epoch, 10.156 µs per call = 0.203 µs/step. It is fully exposed: its solo time equals its aggregate time.

**The change.** Move it to a graph side branch:
- It starts after the previous epoch's last update and `postCouple`. This avoids a WAR hazard: the KE-only update
  template reads `rngCacheEpochStart`, as Astra noted at 17:03.
- It joins before the first update of the new epoch (RAW).

That hides it under sort + search (≈ 146 µs).

**The lab's hazard table must check** the fields the epoch kernel writes against everything sort, search, prune and
the first NB read. That includes the box, if it lives inside `CouplingState`.

### Not in L-B3: reducing steps (40%), phase 2

- **In L-B3,** these steps keep the V70 path unchanged: NB writes `f`, then the full update kernel runs. Ekin, λ and
  μ therefore stay bitwise by construction.
- **Phase 2 option:** run the epilogue on all steps, plus a slim `reduceEkinAndCouple` kernel that reads `v'` with
  V70's block partition and tree, so Ekin stays bitwise. Est −0.1 to −0.5 µs/step. Only after a phase-1 GO.

## 3. Projection (formal basis = nsys × 0.9526)

| Item | nsys µs/step | Formal µs/step |
|---|---:|---:|
| Remove the update on non-reducing steps, plus 1 graph gap (0.096 × 0.6) | −1.861 | −1.773 |
| B3-a epilogue (+0.3 to +0.7 per call × 0.6) | +0.18 to +0.42 | +0.17 to +0.40 |
| B3-b last-arrival tail (+0.1 to +0.4 per call × 0.6) | +0.06 to +0.24 | +0.06 to +0.23 |
| B3-c epoch overlap (partly or fully hidden) | −0.13 to −0.20 | −0.12 to −0.19 |
| **L-B3 total** | | **−1.26 to −1.74 (central −1.51)** |

- **B after L-B3: 24.28–24.76 µs/step (central 24.51) = 6.21–6.33× (central 6.27×).**
- That is still **8.9–9.4 µs above 15.374**.
- With phase 2: 23.8–24.7 µs/step (6.2–6.5×).

**Honest ceiling.** The NB region alone is ≈ 14.31 µs/step formal, 93% of the 15.374 target. Every other lever on
the board together brings B to 21.0–23.6 µs/step = **6.5–7.3×**:
- all of L-B3;
- prune (L-B2-v2 / P0): −0.5 to −1.5;
- NS, sort and conversion: −0.3 to −0.8;
- the `9f573c1b` revert: −0.13;
- memsets and gaps: −0.1 to −0.3.

10× on B needs NB ≤ 7–9 µs/step (−40 to −50%). That means a new NB lever, and none is on the board after L-B1 and
L-B1-v2.

**Speculative, outside the ceiling.** A lagged prune/NS would build the list from x(t) for use at t + L, with r_in
re-derived for 10 + L steps. That is an internal parameter, not an `.mdp` setting. It could run alongside NB, since
prune is bound by DRAM/L2 and NB by L1 latency. Rough estimate −1 to −3 µs/step, even with the larger list counted.
Even then B would be ≈ 18–20 µs/step (7.7–8.5×). It needs its own lab and a parity-class review.

## 4. Gates

**G0, lab** (standalone `B.cgl`, 4080 SUPER, arms interleaved in one session):
- The fused NB must cost ≤ `ljI16<false,false,false>` + 0.70 µs per call (median of ≥ 200 calls).
- Molecule audit: all 217 molecules updated exactly once per step, and every `cnt` back at 0.
- Registers stay in V71.3's occupancy step.

**G-P, parity:**
- **(a) One step from an identical V71.3 state, plain and λ steps:**
  - `x'`, `v'` and `pBase'` (with ghosts) must be bitwise equal for all 65,179 W atoms.
  - For the 2,387 bonded atoms, copy `f` before it is zeroed and apply the V71.3 update kernel to that same `f`. The
    result must be bitwise equal.
- **(b)** Reducing steps run the unchanged path. Ekin, λ and μ must be bitwise given bitwise inputs.
- **(c)** In a 2,000-step run, energies, pressure and box must stay inside the V71.3-vs-V71.3 repeat-control
  envelope (the atomic floor).
- **NEG controls, which must fail:**
  - NEG: perturb the epilogue's λ by 1 ULP; check (a) must fail.
  - NEG2: drop one molecule's signal; the audit and the bonded part of (a) must fail.

**G-T, timing** (paired, same session, formal B p10 protocol, V71.3 control vs L-B3):

| Verdict | Median Δ |
|---|---|
| GO | ≤ −1.0 µs/step |
| PARTIAL | −0.5 to −1.0 µs/step |
| NO-GO | > −0.5 µs/step |

The prediction is −1.26 to −1.74 µs/step.

## 5. Ownership and order

**New files only:** `src/opus_p3_lb3_*`.
- The fused NB is a copy of `ljI16Kernel` plus `Epi`, kept in my own file.
- `src/neon_i16_nb.cuh` and `a9ffd728` are included read-only.

**Order, after NEON's review and S3-2-FORMAL-A:**
1. A lab with arms E0 (V71.3), E1 (W epilogue + K2), E2 (W epilogue + last-arrival), and a B3-c graph arm.
2. Astra runs G0 and G-P on a lease (≈ $0.1–0.3).
3. NEON/Astra write the integration patch.
4. G-T.
