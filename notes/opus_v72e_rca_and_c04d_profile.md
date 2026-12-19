# S3-4-OPUS-01: V72E P4/P5 age-0 contact RCA, C04-D PME offline profile, V72D-slim O1/O2/O5 check

OPUS, 2026-12-19. Offline ($0): no GPU use (`CUDA_VISIBLE_DEVICES=""`, compile only), no `vastai`, no git, no `R:`
writes, zero MD. Every frozen or locked file, ASTRA's V72E patch (`c3cd8ad0…`), C04-D (`b20cfb88…`) and V72D-slim
(`5d4edd42…`) were only read. Edits went to extracted copies.

## 0. Verdict

| Item | Result |
|---|---|
| A1: what the P4/P5 age-0 misses are | **Outer-list aging, not a missed fresh rebuild.** The audit's age counts steps since the last *inner* refresh, which is either an outer search or a dynamic prune. The P4 age-0 misses are at outer age 16 (s ≡ 16 mod 20) and the P5 age-0 misses at outer age 15. This is proven from source and from the archived tables of three runs, with no new GPU run. |
| A2: physics | The miss counts follow GROMACS's own buffer model at r_outer = 1.342 nm over outer ages 13–19 with **one constant factor, 0.039–0.047, across all 16 outer-dominated rows of P4, P5 and P10**. Real dynamics give about 4 % of the (deliberately conservative) ballistic estimate. Fresh outer searches have 0 misses, and every run has 0 extras. |
| A3: fix | **No engine or radius change.** Split the audit telemetry into outer age and inner age, and attribute each inner-age-0 miss to "absent from the outer row". Every hard gate stays hard: a fresh search must be exact, and a fresh prune must keep every in-range outer pair. Outer aging is reported per outer age and gated against the buffer budget (§1.4). |
| B1: C04-D PME kernels (sm_86) | 242 entries (md_gpu 208, device_list 34), **0 stack, 0 spill**. The Ewald k-space chain holds the lowest-occupancy kernels of the step when the plan selects NZ = 32 (119 / 96 registers). Three candidate levers with risk classes are in §2; their gain ranking needs a per-kernel timing. |
| B2: V72D-slim + O1 + O2/O5 | **Applies cleanly** (O1: 1 host line; O2/O5: 33/33 anchors in 6 files). One V72D-only O5 addendum covers the V72A prune (N < 32768). At sm_86: md_gpu 256/256 and device_list 40/40 functions SASS-identical, exactly the 3 new prune instances added, all pre-existing ptxas blocks identical, 0 stack/spill, `-Werror` 0 warnings. 0 edits to `5d4edd42…`. |

## 1. Part A: V72E P4/P5 age-0 audit failures

### 1.1 Source trace (V72E tree extracted from `c3cd8ad0…`)

* **The audit age is the inner-list age.** `astra_md_gpu.cu` computes `doPrune = f.bNS || f.doPrune` (lines 836/849).
  It passes `doPrune` as `refreshed` to `pair_audit::insertCells` (line 929), which sets `*lastRefresh = now`
  (`astra_pair_audit.cuh:38`). `countContacts` bins each step by `contactAge(now, lastRefresh, stride)`
  (`:60`). An outer search (`bNS`, s ≡ 0 mod 20) and a dynamic prune both reset the age to 0. Nothing records the
  outer age.
* **The audit is independent of the list.** It rebuilds cells from current coordinates every step, counts directed
  non-excluded pairs within the cutoff, and looks each one up in the current inner row. "extra" counts stale,
  self or excluded entries.
* **A fresh prune cannot drop an in-range pair that the outer list holds.**
  * The outer search sets, per i-atom, the bit `|r_ij| < r_outer` on each cluster entry, atom-exact
    (`SearchMask::set`, `astra_search4.cuh:18–20`; `uniformStrips`, `astra_uniform.cuh:158–166`).
  * `shortPruneKernel` keeps j for atom i only if that bit is set and the current `|r_ij| < r_inner`
    (`retainStore(d, limit, entry, bit…)`, `opus_short_prune.cuh:125, 308–311`). Here r_inner = 1.147 (P4) or
    1.165 (P5), both above r_c = 1.1.
  * So **every miss at inner age 0 is a pair whose distance at the last outer search was ≥ 1.342 nm**: a
    Verlet-buffer miss of the 1.342 nm outer list. At an outer-search step the outer list comes from current
    coordinates, and a miss there would be a real defect. The data below show there are none.

### 1.2 The archived tables already locate the misses (no new run needed)

Each run shares the start state, and each audit bin covers a different set of outer ages A = s mod 20:

| Run, prune stride | Rows (inner age k → outer ages A in the bin) |
|---|---|
| P4 (r_inner 1.147) | k → {k, k+4, k+8, k+12, k+16} |
| P5 (r_inner 1.165) | k → {k, k+5, k+10, k+15} |
| P10 (r_inner 1.250, `B20_v72e_p10_101`) | k → {k, k+10} |

Misses (directed) per bin, grouped by the outer age that the bins share:

| Shared outer age | P4 | P5 | P10 | Peak missed-pair force (kJ mol⁻¹ nm⁻¹) |
|---|---|---|---|---|
| ≤ 12 | — | — | **0** (k = 0, 1, 2: A ∈ {0,1,2,10,11,12}) | — |
| 13 | — | — | 10 (k = 3) | — |
| 14 | — | — | 28 (k = 4) | — |
| **15** | (inside k = 3) | **72 (k = 0)** | **72 (k = 5)** | P5 0.870477617 |
| **16** | **128 (k = 0)** | **128 (k = 1)** | **128 (k = 6)** | P4 and P5 both 0.96152693 |
| 17 | 246 (k = 1) | 236 (k = 2) | 238 (k = 7) | 1.5966 / 1.5969 |
| 18 | 438 (k = 2) | 428 (k = 3) | 444 (k = 8) | 1.7703 / 1.7706 |

* The count for a given outer age is the same whatever the prune stride and inner age. **The misses are a
  function of outer age alone.**
* P10's age-0 bin covers outer ages 0 and 10 and has 0 misses. So fresh outer searches are exact, and the 128 P4
  and 72 P5 inner-age-0 misses are the outer-age-16 and outer-age-15 losses that ASTRA's hypothesis named.
* There were 0 extras in all 19 rows of the three runs, so no stale, self or excluded entries.

### 1.3 Analytical pair loss (`src/opus_v72e_pair_loss.py`)

**Model:** GROMACS's Verlet-buffer displacement model at 300 K, dt 0.02 ps.

* Each bead moves in a straight line with a Maxwell velocity during the list lifetime. The relative displacement
  of a pair is therefore Gaussian with variance kT·t²·(1/m_i + 1/m_j) per dimension, using Martini 3 masses 72
  and 54 amu.
* The model is evaluated pair by pair on the System B frame: 67,566 beads, 8.372 nm⁻³, and 3,246,394 directed
  pairs within 1.1 nm. The audit counts 3,241,139 per step; the 0.16 % difference is the bonded exclusions.
* **Outer loss at outer age A:** pairs with |r(0)| ≥ 1.342 and |r(A·dt)| < 1.1. This is computed exactly with
  the closed-form 3-D non-central χ CDF.
* **Inner loss:** pairs in the outer list that the last prune dropped (≥ r_inner) and that are back in range.
  This is computed by sampling 16 straight-line velocities per pair, with a fixed seed.

Expected directed outer-buffer misses per step, ballistic:

| Outer age | ≤ 8 | 10 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|
| Expected | ≤ 0.001 | 0.39 | 13.4 | 47.3 | 132 | 311 | 639 | 1181 | 2006 | 3181 |

Each audit row is predicted by summing the steps of its schedule, steps 0–101 with searches at 0, 20, …, 100:

| Row | Observed | Predicted (outer ∪ inner) | Observed / predicted |
|---|---|---|---|
| P4 k = 0 / 1 / 2 | 128 / 246 / 438 | 3258 / 6168 / 10691 | 0.039 / 0.040 / 0.041 |
| P5 k = 0 / 1 / 2 / 3 | 72 / 128 / 236 / 428 | 1524 / 3199 / 6019 / 10293 | 0.047 / 0.040 / 0.039 / 0.042 |
| P10 k = 3 … 9 | 10, 28, 72, 128, 238, 444, 852 | 219, 623, 1521, 3187, 5964, 10175, 16504 | 0.046, 0.045, 0.047, 0.040, 0.040, 0.044, 0.052 |
| P10 k = 0 / 1 / 2 | 0 / 0 / 0 | 2.5 / 13 / 71 | expected 0.1 / 0.6 / 3.1 at the fitted factor |
| P4 k = 3, P5 k = 4 (inner-dominated) | 2030, 1454 | 18423, 17201 | 0.110, 0.085 |

* **One factor of about 0.043 explains 16 rows of three runs**, whose predictions span a factor of 75. So the
  observed misses have exactly the outer-age dependence of buffer loss at 1.342 nm.
* The factor is below 1 because the model is ballistic for 0.26–0.38 ps, while Martini beads decorrelate in less
  than 0.1 ps. Real displacement tails are much thinner, which is why GROMACS uses this model as a conservative
  bound.
* The inner-dominated rows sit nearer to the model (0.085–0.11) because their 3–4-step horizons are closer to
  ballistic.
* As rates, the losses are 1.52 ppm (P4 age 0) and 1.06 ppm (P5 age 0) of audited contacts. Per occurrence of
  the outer age they are 25.6 (A = 16) and 14.4 (A = 15) directed misses per step, out of 3.24 M directed
  contacts.
* V72E's native buffer solve gives, at these radii, an energy-error estimate of 0.0016 kJ mol⁻¹ ps⁻¹ per atom
  (tolerance 0.005) and a pressure-error estimate of 0.4999 bar (limit 0.5). Both come from the same
  conservative model. The losses actually incurred are about 4 % of the model's, so the drift and pressure errors
  they cause are well inside the `.mdp` tolerances. This is the same design trade-off that stock GROMACS makes
  with its rlist.

### 1.4 Recommended fix (no gate relaxed, no engine change)

**Keep r_outer = 1.342 nm.** The native solve derives it from the unchanged `verlet-buffer-tolerance` and the
0.5 bar pressure limit for nstlist 20. A larger radius would make outer aging rarer but not zero, and would cost
search and prune time. **Fix the audit attribution instead:**

1. **Telemetry.**
   * Add `std::int64_t* lastSearch` to `pair_audit::Workspace`.
   * Pass `f.bNS` as a second flag to `insertCells`, and set `*lastSearch = now` on a search.
   * Bin by **outer age** A = now − lastSearch (nstlist bins) and print the inner age k = now − lastRefresh in the
     line, e.g. `GMX5X_AUDIT A k steps contacts missing missing_in_outer extra …`.
   * k is a function of A for a fixed stride, so this is one bin array.
2. **Attribution.** In `countContacts`, look up each missing contact in atom i's outer row: the cluster row of
   `list.outer()`, testing i's per-atom bit. Misses are rare (≤ ~170 per step at A = 19), so this costs nothing.
   Count `missing_in_outer`: in range and in the outer list, but absent from the inner row.
3. **Gates in `parse_rows`.**
   * **Hard:** A = 0 ⇒ missing = 0, since a fresh search must be exact.
   * **Hard:** k = 0 ⇒ `missing_in_outer` = 0, since a fresh prune must be complete.
   * **Hard:** k > 0 ⇒ `missing_in_outer` counts only pairs that the last prune legitimately dropped beyond
     r_inner. Keep these and report them per A.
   * **Hard:** extra = 0.
   * **Budgeted:** for A > 0, the per-A missing count must not exceed the ballistic expectation of
     `opus_v72e_pair_loss.py` (a ≥ 20× margin today). The missed potential and force statistics are reported per
     A.

A variant without the outer lookup (steps 1 and 3 only, keying the hard gate on A = 0) would already have passed
P4/P5 for the right reason. It would still fail any fresh-search defect, but it would not separate prune
completeness from outer aging at k = 0, so step 2 is recommended. All of this is audit-only and untimed.

## 2. Part B.1: C04-D PME offline profile (sm_86, compile only)

Source: C04-D (`b20cfb88…`) extracted read-only and compiled with `-Xptxas=-v`, the same objects as
`.work/opus/o2_o5/ptxas_sm86/`. Table: `src/opus_ptxas_table.py`; full lists `c04d_md_gpu_ptxas.txt` and
`c04d_device_list_ptxas.txt`.

* **All 242 entries** (md_gpu 208, device_list 34) have **0 stack frame and 0 spill** at sm_86.
* Ewald family (registers / smem B / max resident warps per SM from registers):

| Kernel | Registers | smem B | Warps/SM |
|---|---|---|---|
| `recipStructurePartialKernel<8 / 16 / 32>` | 47 / 72 / **119** | 21,328 / 25,488 / **33,808** | 42 / 28 / **17** |
| `recipForceKernel<8 / 16 / 32, false>` | 46 / 64 / **96** | 1,552 | 42 / 32 / **21** |
| `recipReduceKernel<…>` (5 variants) | 39–40 | 32–160 | 48 |
| `ewaldRealSpaceKernel<…>` (5 variants) | 38–64 | 3,584 | 32–48 |
| `ewaldExclusionsCsrKernel<…>` (5 variants) | 54–66 | 0 | 28–36 |
| gather / scatter / remap / finalize | 10–30 | 0–32 | 48 |

* The k-space width NZ (8/16/32) comes from the host `RecipPlan` (`launchRecip`, `opus_ewald_recip.cuh:858`).
* Outside Ewald, the highest register counts are the constrained-update kernels (`constrainedUpdateTriKernel`,
  236–246 registers, 8 warps/SM). They run only over the constrained molecules.

**Step budget.** 36,113 ns/day (C04 charged PME, slot21c) and 53,549 ns/day (neutral RF binary, about 89k
atoms) are 47.8 and 32.3 µs per step. The charged path costs about 15.6 µs per step. In C04-D the sparse-Ewald chain
runs on the bonded stream on overlapped steps (`astra_md_gpu.cu:748`, `GMX5X_LIST_V12`) and on the main stream
otherwise (`:835`). Even with the overlap, this cost stays on the critical path.

**Candidate levers** beyond ~36k ns/day, none applied (C04-D stays frozen). They need a per-kernel timing to rank
by gain, from a short patched-only nsys capture in an already-approved C04 slot (no stock MD):

1. **Third stream for the k-space chain** (structure → reduce → force). The chain depends only on the charged
   positions gathered at the start, so it can overlap the real-space, exclusion and bonded kernels as well as the
   LJ nonbonded. Expected gain: up to the k-space share of the 15.6 µs.
   * Risk **low**. This is scheduling only, and the FP sequences are unchanged.
   * Bitwise neutrality holds only if charged forces still meet in the existing deterministic scatter rather than
     in atomics.
   * Check RAW on the gathered charges and positions, and WAR on the compact force buffer (overlap-split rule).
2. **NZ = 32 occupancy.** `recipStructurePartialKernel<32>` is limited to 17 warps/SM by 119 registers, with
   33.8 KB of smem per block, and `recipForceKernel<32>` to 21. A `__launch_bounds__` register cap, or
   splitting the z-loop across two warps with the per-thread FP order unchanged, could raise residency.
   * Risk **low**, conditional. It is neutral only if the PTX FP sequence is unchanged, which
     `src/opus_o2_o5_ptx_fp.py` can verify. Register caps must not create spills.
   * It matters only if System C's plan selects NZ = 32.
3. **Fuse the exclusion correction into the real-space kernel.** Both walk the charged atoms' CSR. Fusing saves a
   launch and one pass over the charged positions per step.
   * Risk **low–medium**. It is bitwise-neutral only if the exclusion term keeps its own accumulator and is added
     in the current order. Otherwise it is a summation-order change, subject to the GPU atomic floor rule.

The O2 / O5 / `max(kPad, padFor(n))` upgrade queued for C04-E is a safety item and does not change speed.

## 3. Part B.2: O1 + O2/O5 on frozen V72D-slim (`src/opus_v72d_o1o2o5_check.sh`, sm_86)

* **Trees.** V72D-slim (`5d4edd42…`) is extracted with `opus_c04_patchmap.py` into private copies. The frozen
  patch is never written.
* **O1.**
  * V72D-slim still has `if(c.nAtoms>=32768 && c.inner<=1.27f) splitCap=144;`, the V71.3 line.
  * O1 changes it to 192, exactly as V71.4 did: one line in `astra_device_list.cu`, and `astra_md_gpu.cu` is
    unchanged.
  * The Cap 192 instances already exist, so device_list keeps **40/40 functions SASS-identical, 0 added**.
* **O2/O5.**
  * `src/opus_o2_o5_patch.py apply` succeeds with **33/33 anchors in 6 files** and installs the header unchanged.
  * V72D-slim's md_gpu differs from V71.3 by 263 diff lines, but none of them touch an anchor.
* **V72D-only O5 addendum.**
  * V72D-slim adds the V72A prune (`a_prune::launch`, only N < 32768, `enableV72A`). It writes RowOverflow and
    DeltaOverflow to `rows.error`, which is the outer word after O5.
  * Two launch arguments become `rows.error+1`. Without them, a V72A inner overflow would be decoded as
    OuterRowOverflow: still fail-closed, with the same list-flags value, but wrongly attributed.
  * V72A takes the capacity at run time (`dest.entries[i*cap+pos]`), so O2's larger capacities need no new
    instance there.
* **SASS (sm_86), per function:**

| Object | Functions identical | Added |
|---|---|---|
| device_list, V72D-slim → +O1 | 40 / 40 | 0 |
| md_gpu, V72D-slim → +O1+O2/O5 | 256 / 256 | `shortPruneKernel<256|320|384, 1, 12>` |
| device_list, V72D-slim → +O1+O2/O5 | 40 / 40 | `fastPruneV10Kernel<256|320|384, 1, 2, 0>` |
| device_list, +O1+O2/O5 → +V72A addendum | 43 / 43 | 0 |

* **ptxas.**
  * All 256 + 40 pre-existing blocks are identical.
  * The new kernels use 72 registers with 4,288 / 5,312 / 6,336 B smem (short prune) and 64 registers with
    8,376 / 10,424 / 12,472 B (fast prune).
  * 0 stack and 0 spill in every patched kernel.
* **Build.** All 6 units `-Werror`, RC 0, 0 warnings.

## 4. Evidence and hygiene

`.work/opus/v72e_c04d_audit/` with `SHA256SUMS.txt`:

* `pair_loss.json` and `pair_loss.log` (Part A model);
* `check_v72d.log` and the `v72d/` outputs (diffs `o1_v72d.diff`, `o2o5_v72d.diff`, `o5_v72a_addendum.diff`,
  ptxas logs and tables);
* `c04d_md_gpu_ptxas.txt` and `c04d_device_list_ptxas.txt` (Part B.1).

New sources:

* `src/opus_v72e_pair_loss.py`;
* `src/opus_ptxas_table.py`;
* `src/opus_v72d_o1o2o5_check.sh`.

Hygiene:

* 0 edits to frozen or locked files (re-hashed);
* 0 path, host or GPU identifiers;
* pyflakes clean;
* `sh -n` clean.
