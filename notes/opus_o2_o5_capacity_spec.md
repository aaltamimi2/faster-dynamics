# S3-3-OPUS-06: O2 split-row capacities with a setup demand probe, and O5 outer/inner RowOverflow attribution

OPUS, 2026-12-19. Offline ($0): no GPU use (`CUDA_VISIBLE_DEVICES=""`, compile only), no `vastai`, no git, no `R:`
writes, zero MD of any kind. ASTRA's V71.4 (`253249e9…`) and C04-D (`b20cfb88…`) patches and every frozen or locked
file were only read. Every edit is applied to extracted copies by `src/opus_o2_o5_patch.py`.

## 0. Verdict

| Item | Result |
|---|---|
| O2: Cap 256 / 320 / 384 instances (packed short-row prune, fast prune; also the inactive initial-mask prune) | **Done.** The V71.4 rule capacity still selects the list path. A host probe of the starting configuration can only raise the capacity, to `max(rule, smallest {192,256,320,384} ≥ ⌈1.5·demand⌉)`. |
| O2: setup demand probe | **Done.** Exact against the OPUS-05 demand tool on every atom of System B (max 114) and System C (max 124). Takes 37 / 46 ms once per mdrun start. |
| O2: contact audit | **Gated, not raised.** `GMX5X_LIST_AUDIT` keeps `rowCapacity <= 192`, because the audit hash has 256 slots. The refusal message now says why and how to run it. |
| O5: distinct OuterRowOverflow / InnerRowOverflow | **Done.** Inner producers write a second sticky word. The bits are 0x100 / 0x200 (host-decoded), checked by 5 static_asserts, each proven live by a negative compile. Failure messages decode the bits. |
| SASS identity of all existing functions, RF (V71.4) and GMX5X_EWALD (C04-D), at sm_86 and sm_80 | **100 %.** md_gpu 182 / 208 functions and device_list 34 / 34 are identical. The only added functions are the 3 new instances per object. |
| `-Werror`, 0 warnings, 0 spills in new kernels | **PASS.** 13 nvcc units per arch (base and patched V71.4 / C04-D, the V40 / V21 variants, the padmax variant), plus a strict g++ host-test build. New instances have 0 stack and 0 spill. Pre-existing stack/spill entries (sm_80 only) are unchanged; see §4.3. |
| padFor at n ≤ 75k PME | **Recommend `max(16384, padFor(n))` for the C04 formal release.** It changes one host line and no device code (SASS identical). Plain `padFor(n)` overflows 12288 for cubic boxes at 75k / ρ 14 and for flat boxes from 40–50k. |
| Offline check | `src/opus_o2_o5_check.sh`: **sm_86 83/83 PASS, sm_80 83/83 PASS**, 0 FAIL. This includes PTX proof that every new instance performs Cap 192's FP computation in program order. |

## 1. O2: capacity policy

### 1.1 Rule, probe, choice

V71.4 `DeviceList::init` (identical in C04-D) computes the **rule capacity** for split atom rows (full list, Ci ≠ 1,
AtomExact): 192 / 256 / 384 for inner ≤ 1.27 / ≤ 1.40 / above. It forces 192 for N ≥ 32768 with inner ≤ 1.27 (O1)
and for 1.27 < inner ≤ 1.36 (V18). O2 inserts three lines after the rule and before the existing int-overflow
guard:

```
ruleCap=splitCap;
splitChoice=o2::chooseSplitCap(ruleCap,splitPolicy);
splitCap=splitChoice.chosen;
```

`chooseSplitCap(rule, policy)` (header `opus_o2_o5_split_cap.hpp`, host-only, installed unchanged in both trees):

* rule 0 (no split rows): nothing changes, and `GMX5X_SPLIT_CAP` is ignored;
* `GMX5X_SPLIT_CAP=144|192|256|320|384`: that capacity (tests and bisection; 144 reproduces V71.3). Any other
  value is a setup error. The probe is skipped;
* otherwise `need = ⌈1.5 · probe_max⌉`, `probe cap` = the smallest of {192, 256, 320, 384} ≥ need, and
  **chosen = max(rule, probe cap)**. If need > 384 but probe_max ≤ 384, chosen = 384 and the setup line carries
  `WARNING=below_margin`. If probe_max > 384, setup fails with "demand … exceeds the largest compiled capacity
  384";
* `GMX5X_SPLIT_CAP_PROBE=0` (or no usable probe) keeps the rule: exactly V71.4.

The policy never lowers the rule capacity (unless forced) and never changes the path. The fast-prune gate in
`DeviceList::Impl::prune<4>` and the packed short-row gate in `astra_md_gpu.cu` now test the **rule** capacity
(`ruleCap ∈ {144, 192}`, as V71.4 tested `splitCap`) plus `o2::isCompiledCap(splitCap)`. A system that ran on the
packed / fast path in V71.4 therefore stays on it, using the Cap 256/320/384 instance when the probe raised the
capacity. A rule-256/384 system stays on `splitInner`, which takes any capacity at run time.

Setup line, printed to stderr only when split rows exist:
`GMX5X_SPLIT_CAP rule=192 chosen=256 source=probe probe_max=144 need=216 margin=1.50`

### 1.2 Expected choices (margin 1.5)

| Configuration | N | probe_max | need | chosen |
|---|---|---|---|---|
| System B `prod.gro` (RF, inner 1.257) | 67,566 | 114 | 171 | 192 |
| System C `prod.gro` (PME, inner 1.28) | 90,483 | 124 | 186 | 192 |
| Witness 1 at t = 0 (NEON probe) | 68,030 | 144 | 216 | **256** |
| Witness 2 at t = 0 | 68,144 | 109 | 164 | 192 |
| Witness 3 at t = 0 | 90,894 | 121 | 182 | 192 |
| NEON's two further probes (N ≈ 88.6–89.2k) | — | 79 / 108 | 119 / 162 | 192 |

The margin is set above the drift NEON measured from the starting demand: witness 2 went from 109 to 145 (×1.33) in
356.8 ns, and witness 3 from 121 to 145 (×1.20) in 53.4 ns. Margin 1.5 gives witness 1 room for 256 (×1.78 over its
start) and keeps B and C at 192 (×1.68 and ×1.55), so B and C run the V71.4 kernels unchanged. ASTRA's live slot21d row stream for
B (peaks 114/111/112 over 3 × 67,566 rows; rows identical at caps 144 and 192) agrees with the probe's 114.

If a long run later outgrows the chosen capacity, the inner producer sets RowOverflow in the inner word. The epoch
fails closed as before, now with an InnerRowOverflow message (§2.3). A restart from the last checkpoint re-probes
that configuration: if the demand has grown, it picks a larger capacity (grow-on-restart). Otherwise
`GMX5X_SPLIT_CAP` sets one of the larger compiled capacities, which the message names.

### 1.3 Why a larger capacity is bitwise neutral

Each producer stages and stores the retained entries k < Cap in retention order, and every consumer reads
`rowCapacity` at run time (`neon_i16_nb.cuh`, `astra_compact_nb.cuh`, `astra_md_gpu.cu`, `astra_pair_audit.cuh`).
So a capacity at or above the demand leaves every row's entries and their order unchanged, and each force term is
computed from the same pairs in the same order (OPUS-05). ASTRA's slot21d/21e confirmed this live for 144 vs 192:
the row stream `29be82d3` was identical and EDR matched 6/6. Forces sat at the GPU atomic floor: cross-run relative
L2 7.27e-9 vs 7.39e-9 between self-repeats. A restart that probes a different capacity therefore continues the same
trajectory, subject to the restart seam of OPUS-06 part 1, which is independent of the capacity. The compiled
256/320/384 instances perform 192's floating-point computation: identical PTX FP sequence, identical SASS FP opcode
multiset (§4.2).

### 1.4 The probe

`o2::probeInnerDemand` counts, for each atom i, the j ≠ i with minimum-image |r_ij|² < inner², minus the excluded
partners within inner. It works in FP64 on the HostSystem's FP32 positions, wrapped into the orthorhombic box. This is
the inner producers' retention test, so the probe count equals the stored row length. Pairs within ~1e-7 nm² of the
cutoff can differ by one, because the device compares in FP32 on U32 offsets; the margin covers this. The probe uses
a cell grid with cells at least `inner` wide (coarsened to ≤ max(4096, 4N) cells). With ≥ 3 cells per axis it uses a
half stencil: each unordered pair is visited once, using the periodic image of the cell offset. Smaller boxes visit
each distinct neighbour cell once per atom. It returns −1 (no probe) when N = 0 or a box edge is ≤ 2·inner.
`policyFor(h, cfg)` probes only where split rows exist (full list, Ci ≠ 1, AtomExact), when `h.size() == cfg.nAtoms`,
and when the exclusion table has N + 1 offsets.

* Exactness: the host test compares per-atom counts with an O(n²) reference on 9 synthetic systems. These cover
  2 and 3 cells per axis, anisotropic and slab boxes, dense cores, wrapped and out-of-box coordinates, exclusions and
  a coarsened 500 nm box. It also compares with `src/opus_row_overflow_demand.py` on the System B and C frames:
  **67,566/67,566 and 90,483/90,483 atoms equal**.
* Cost: **37 ms (B) and 46 ms (C)** single-threaded (g++ -O2), once per mdrun start. The first version (full
  stencil) took 180–243 ms. MdGpu is constructed after GROMACS starts its wall-time accounting, so this is inside
  the reported run time: about 0.05 s per start. `GMX5X_SPLIT_CAP_PROBE=0` removes it.

### 1.5 Kernel resources and memory of the new capacities (sm_86; sm_80 in §4.3)

| Kernel | 144 | 192 | 256 | 320 | 384 |
|---|---|---|---|---|---|
| `shortPruneKernel<Cap,1,12>`: smem B, 64-thread blocks/SM | 2496, 14 | 3264, 14 | 4288, 14 | 5312, 14 | 6336, 13 |
| `fastPruneV10Kernel<Cap,1,2,0>`: smem B, blocks/SM | 4792, 16 | 6328, 13 | 8376, 10 | 10424, 8 | 12472, 7 |
| `initialShortPruneKernel<Cap,16>` (V40 only): smem B, blocks/SM | 2480, 16 | 3248, 16 | 4272, 16 | 5296, 16 | 6320, 13 |

Registers are unchanged across capacities (72 / 64 / 47), with 0 stack and 0 spill. The fast prune is limited by
shared memory, so a system raised to 256 runs its NS-step prune at 10 instead of 13 resident blocks. Only systems
that need the larger capacity pay this; B and C stay at 192.

Inner-row memory (uint32 slots, `padded(N) · Cap · 4 B`):

| N | 192 | 256 | 320 | 384 |
|---|---|---|---|---|
| 67,566 (B) | 51.9 MB | 69.2 MB | 86.5 MB | 103.8 MB |
| 90,483 (C) | 69.5 MB | 92.7 MB | 115.8 MB | 139.0 MB |
| 131,072 (`kMaxListAtoms`, production `LIST_V9`) | 100.7 MB | 134.2 MB | 167.8 MB | 201.3 MB |

The int guard `n > INT_MAX / splitCap` is unchanged: at `kMaxListAtoms` = 2^17 and Cap 384 the slot count is
5.0e7 ≪ 2^31.

### 1.6 Contact audit and inactive variants

* `GMX5X_LIST_AUDIT=1` still requires `rowCapacity <= 192`, because the per-warp open-addressing hash of
  `countContacts` has 256 slots and longer rows would not terminate. The audit kernel is unchanged. The refusal now
  reads "Contact audit requires the B short-row path with rowCapacity <= 192 (256-slot hash); with
  GMX5X_LIST_AUDIT=1 force GMX5X_SPLIT_CAP=192".
* `GMX5X_LIST_V40/V41` (initial-mask prune) gets the same three cases in `launchInitialShortPrune`.
  `GMX5X_LIST_V21/V22` (rolling prune) gets them through `launchRollingPrune`. Both variants are inactive in V71.4
  and C04-D and were compile-verified base vs patched at both arches. Under ROLLING the spare bank is allocated only
  for splitCap ≤ 192, so a raised capacity gives `bankCapacity() == 0` and the existing non-rolling path
  (`k.rollCap` false).

## 2. O5: outer vs inner RowOverflow

### 2.1 Two sticky words

`Rows::error` becomes `allocate<int>(2)` and is zeroed once at init (`2*sizeof(int)`), as before.

| Word | Producers | Bits |
|---|---|---|
| `error[0]` outer (`DeviceList::error()`) | `makeKeys`; `findFour` / `uniformStrips` / `findNeighbors` / `findAtomRows` (`Rows::finish`) | BadBox 1, BadCoordinate 2, RowOverflow 4 |
| `error[1]` inner (`innerError()`) | `launchFastPrune`, the three `splitInner` launches, `roll()` (ROLLING), md_gpu `launchShortPrune` and `launchInitialShortPrune` (V40) | RowOverflow 4, DeltaOverflow 8 |

`filterInner` (non-split inner path) sets no bit. Only the pointer argument of each inner launch changes
(`rows.error+1`, `list.innerErrorBuffer()`), so no kernel changes. `collectStatus` is unchanged and still copies
the outer word into `Status`. The host downloads the inner word with one more 4-byte `cudaMemcpyAsync` into pinned
memory, on the same stream, before the existing `cudaStreamSynchronize` at a flush. `DeviceList::getError` returns
`outer | inner`.

### 2.2 Bits

| Name | Value | Where |
|---|---|---|
| `OuterRowOverflow` | 0x100 | `ListFailure` enum (from `o2::kOuterRowOverflow`), host decode only |
| `InnerRowOverflow` | 0x200 | `ListFailure` enum (from `o2::kInnerRowOverflow`), host decode only |

The bits in use, `kInUse = 0x7009f`, are list 0x1..0x8, force/LINCS 0x1|0x2|0x4|0x10|0x80 and C04
0x10000|0x20000|0x40000. Static asserts, each proven live by a negative compile in Q6:

1. header: both bits single, distinct, disjoint from `kInUse`. Q6 refuses outer = 0x80 (the pair-audit bit),
   inner = 0x100 (equal to outer) and inner = 0x600 (two bits);
2. `astra_device_list.cuh`: `BadBox..DeltaOverflow` equal the decoder's mirrors. Changing `o2::kDeltaOverflow` is
   refused by nvcc;
3. `astra_md_gpu.cu` under `GMX5X_EWALD`: O5 bits disjoint from `c04::kFailEwaldMask | kFailEngineOther |
   kFailNonFinite`. Adding 0x200 to the C04 mask is refused by nvcc.

### 2.3 Messages

The throw keeps every V71.4 / C04-D field. "list flags" prints `outer | inner`, the V71.4 value. A decoded detail is
appended only when a list word is set, so a force-only failure produces byte-identical text (host test). Examples
(host test T5; C04-D adds its `describeForceFailure` text after the force flags as before):

```
gmx5x unsafe epoch ending before 25000 list flags 4 force/LINCS flags 0 pressure warnings 0 RNG misses 0 | list detail 0x204 (outer word 0x0, inner word 0x4) InnerRowOverflow: a per-atom inner (split) row exceeded splitCap 256 (rule 192, setup probe max 144); a restart re-probes the configuration, or set GMX5X_SPLIT_CAP=320 or 384;
gmx5x unsafe epoch ending before 25000 list flags 4 force/LINCS flags 0 pressure warnings 0 RNG misses 0 | list detail 0x104 (outer word 0x4, inner word 0x0) OuterRowOverflow: an outer (cluster) row exceeded the outer capacity 1536;
gmx5x unsafe epoch ending before 25000 list flags 8 force/LINCS flags 0 pressure warnings 0 RNG misses 0 | list detail 0x8 (outer word 0x0, inner word 0x8) DeltaOverflow: an inner entry did not fit its encoding (short rows: slot delta beyond the ghost span 24576 or j == i; split rows: LJ type index >= 16);
```

At chosen 384 the remedy reads "no larger compiled capacity (more than 384 neighbours within the inner radius)".

## 3. The patch

`python3 -I src/opus_o2_o5_patch.py apply TREE` edits `TREE/src/gromacs/gmx5x` in place and installs the header.
Each of its 33 anchors must occur exactly once. `… diff BASE PATCHED` writes a path-clean unified diff
(`a/src/gromacs/gmx5x/…`). Both diffs are in the evidence. Across 6 files the diff is +89 / −28 lines, plus the
510-line header. The +/− lines are identical for V71.4 and C04-D: the five list files are byte-identical in both
trees, and the md_gpu anchors avoid the 13 lines where C04-D differs.

| File | Change |
|---|---|
| `astra_device_list.cuh` | include; `OuterRowOverflow`, `InnerRowOverflow`; mirror static_assert; ctor `DeviceList(cfg, rowCapacity, o2::Policy = {})`; `innerErrorBuffer()`, `innerError()`, `ruleSplitCapacity()`, `splitCapChoice()` |
| `astra_device_list.cu` | 2-word error; `ruleCap` / `splitChoice`; choice after the rule; fast-prune gate; 5 inner launches use `error+1`; `getError` ORs; accessors |
| `opus_short_prune.cuh`, `opus_fast_prune.cuh`, `opus_initial_prune.cuh` | `case 256/320/384`; default messages |
| `astra_md_gpu.cu` | `list(opt.list,opt.capacity,o2::policyFor(h,opt.list))`; setup line; pinned `listInnerHost`; packed gate; audit message; 2 prune launches use the inner word; inner-word download; throw condition and detail; EWALD static_assert |

## 4. Verification (`src/opus_o2_o5_check.sh OUT 86|80`)

Q1 pins and trees; Q2 compiles; Q3 SASS identity; Q4 FP opcodes (SASS and PTX); Q5 ptxas; Q6 static_assert negatives; Q7 host
tests; Q8 ghost span; Q9 memory. Logs: `.work/opus/o2_o5/check_sm86.log`, `check_sm80.log`.

### 4.1 Compiles and SASS identity

13 nvcc units per arch, `-std=c++17 -O3 -lineinfo -Werror -Xptxas=-v` with the gmx5x CMake defines. EWALD adds
`GMX5X_C04_HANDSHAKE GMX5X_EWALD`, and md_gpu adds `GMX5X_C04_BUILD_IMPL`. Every unit has RC 0 and 0 warnings at
both arches.

| Object (base → +O2/O5) | Functions identical | Added (exactly) |
|---|---|---|
| V71.4 md_gpu (RF) | 182 / 182 | `shortPruneKernel<Cap, 1, 12>`, Cap 256 / 320 / 384 |
| V71.4 device_list (RF) | 34 / 34 | `fastPruneV10Kernel<Cap, 1, 2, 0>`, Cap 256 / 320 / 384 |
| C04-D md_gpu (EWALD) | 208 / 208 | `shortPruneKernel<Cap, 1, 12>`, Cap 256 / 320 / 384 |
| C04-D device_list (EWALD) | 34 / 34 | `fastPruneV10Kernel<Cap, 1, 2, 0>`, Cap 256 / 320 / 384 |
| V71.4 + `LIST_V40` md_gpu | 184 / 184 | the 3 short prunes + `initialShortPruneKernel<Cap, 16>`, Cap 256 / 320 / 384 |
| V71.4 + `LIST_V21` device_list | 34 / 34 | `fastPruneV10Kernel<Cap, 1, 2, 0>`, Cap 256 / 320 / 384 |

sm_80 gives the same counts and the same added sets (`check_sm80.log`).

### 4.2 New instances vs Cap 192

* SASS: all 15 comparisons per arch keep the floating-point opcode multiset of the 192 instance, so no FP operation
  was added, dropped or contracted.
* 320 and 384 match 192 instruction for instruction up to immediates.
* 256, a power of two, replaces some integer multiplies by shifts: short prune 395 (sm_86) / 436 (sm_80) of 1560
  instructions differ, fast and initial prune 2.
* The FP order is identical in 15/15 comparisons at sm_86 and 13/15 at sm_80. The two exceptions are the sm_80 Cap
  256 short prune, RF and EWALD: same 433 FP ops, scheduled differently.
* PTX (`src/opus_o2_o5_ptx_fp.py`): for every new instance, and for Cap 144 as the control, the FP instruction
  sequence equals the 192 one in program order (opcode and modifiers, dataflow up to register renaming, FP
  immediates exact): short prune 195 and fast prune 110 FP instructions, 20/20 per arch. The initial prune has
  no FP arithmetic, because it keeps the search's exact masks (0 = 0 in PTX and SASS).
  NVVM therefore emits the same FP computation, and the sm_80 SASS order difference is ptxas instruction scheduling.
  ptxas does not reassociate IEEE operations (no fast-math).

### 4.3 ptxas

Every pre-existing ptxas block (registers, smem, stack, spill) is identical in the patched objects at both arches:
md_gpu 183 (RF) and 209 (EWALD) blocks, device_list 34. Each patched object adds 3 kernels, all 0 stack / 0 spill.

At sm_80 (164 KiB shared memory per SM) the new capacities cost less occupancy:

| Kernel | 192 | 256 | 320 | 384 |
|---|---|---|---|---|
| fast prune, 64-thread blocks/SM | 16 | 16 | 14 | 12 |
| short prune, 64-thread blocks/SM | 14 | 14 | 14 | 14 |
| initial prune, 64-thread blocks/SM | 21 | 21 | 21 | 21 |

Pre-existing stack/spill entries exist only at sm_80 and are byte-identical in base and patched objects. They are
reported, not introduced:

* `fusedLeapFrogZeroFAndCoupleFloat4Kernel<1, false, true, true, false, true, false, false, …>` (md_gpu, RF and
  EWALD): 8 B stack frame, 12 B spill stores, 0 B spill loads;
* `cub::DeviceRadixSortDownsweepKernel<…>` with the sm_80 radix-sort policy (device_list, RF and EWALD): 32 B
  stack frame, 32 B spill stores, 32 B spill loads.

At sm_86 no kernel in these objects has stack or spill.

### 4.4 Host tests

`g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror`: **2327/2327 checks**.

* T2: policy table (28 rows) plus an exhaustive check of demand 0..384 at rule 192 (monotone, compiled, margin held
  unless flagged).
* T3: environment parsing (`GMX5X_SPLIT_CAP` rejects 0, 128, 200, 512, −192, `256x`, `abc`, empty, leading
  space, overflow; `GMX5X_SPLIT_CAP_PROBE` accepts only 0 and 1).
* T4: setup lines.
* T5: decode over all 256 word pairs (legacy value kept, attribution exact, suffix only with a list failure),
  remedies and message texts.
* T6: probe vs the O(n²) reference.
* T7: real frames.
* T8: `policyFor` gating with a mock HostSystem / CgListConfig.

## 5. padFor at n ≤ 75k PME: keep `padFor(n)` or use `max(16384, padFor(n))`?

The ghost span bounds the stored short-row slot delta. A retained pair beyond it sets DeltaOverflow (8) and the run
stops. For any span that does not overflow, the inner lists and forces are bitwise identical (OPUS-05). C04-A/B used
`kPad` = 16384 under EWALD. C04-D uses `padFor(n)`: 12288 for n ≤ 75k, 24576 to 110k, 32760 above. So C04-D gives
PME systems of ≤ 75k atoms **less** headroom than C04-A/B did.

The scan (`opus_o2_o5_frames.py padscan`, C04 radii inner 1.28 / outer 1.849, V71.3 first-rebuild order, homogeneous
Poisson boxes Lx = Ly, seed 20261219) reproduces OPUS-05's cubic 75k / ρ 8.5 case exactly (10,441). Each cell shows
the maximum inner slot delta and its ratio to 12288 / 16384:

| Lz/Lx, n | ρ 8.5 | ρ 10 | ρ 12 | ρ 14 |
|---|---|---|---|---|
| 1 (cubic), 40k | 6732 (0.55/0.41) | 7153 (0.58/0.44) | 7540 (0.61/0.46) | 8025 (0.65/0.49) |
| 1, 60k | 9031 (0.73/0.55) | 9499 (0.77/0.58) | 9998 (0.81/0.61) | 10602 (0.86/0.65) |
| 1, 75k | 10441 (0.85/0.64) | 11035 (0.90/0.67) | 11859 (0.97/0.72) | **12497 (1.02/0.76)** |
| 0.5 (flat), 40k | 10971 (0.89/0.67) | 12013 (0.98/0.73) | 12002 (0.98/0.73) | **13336 (1.09/0.81)** |
| 0.5, 50k | **12505 (1.02/0.76)** | **13626 (1.11/0.83)** | **14945 (1.22/0.91)** | **14932 (1.22/0.91)** |
| 0.5, 60k | **13825 (1.13/0.84)** | **14970 (1.22/0.91)** | **16309 (1.33/1.00)** | **16302 (1.33/0.99)** |
| 0.5, 75k | **16072 (1.31/0.98)** | **17349 (1.41/1.06)** | **18782 (1.53/1.15)** | **20429 (1.66/1.25)** |
| 2 (tall), 75k | 6475 (0.53/0.40) | 6900 (0.56/0.42) | 7320 (0.60/0.45) | 7723 (0.63/0.47) |

Bold marks an overflow of 12288 (all 48 cases are in `padscan_c04.json`). Results:

* 12288 overflows 14 of 48 cases: 1 cubic (75k / ρ 14) and 13 of 16 flat (Lz = Lx/2).
* 16384 overflows 3 of 48, only flat 75k at ρ ≥ 10.
* Tall boxes are far from both.
* Over all 48 cases the maximum delta is **3.0–3.1 × n/nz**, where nz is the number of z cells of the list grid
  (the key is z-major, so a z-layer of cells holds n/nz atoms). Flat boxes are therefore the risk.
* Track-1 frames (OPUS-05): B (RF, 67.5k cubic) 9,933 = 0.81 of 12288; C (PME, 90.5k) 12,087 = 0.49 of 24576.

**Recommendation: switch the C04 formal release to `ghostSpan = std::max(kPad, padFor(n))`** (kPad = 16384 under
`GMX5X_EWALD`).

* It is monotone against C04-A/B (never less headroom) and gives ×1.33 more at n ≤ 75k. It is identical above 75k.
* Q8 shows a one-line host change. The EWALD translation unit differs only in
  `ghostSpan=padFor(n);` → `ghostSpan=std::max(kPad,padFor(n));`, and all 208 md_gpu functions are SASS-identical.
* RF is unaffected: there kPad = 12288 ≤ padFor(n).
* The packed-path gate `n >= 2*ghostSpan` becomes `n >= 32768`, which the gate already requires, so no path
  changes.
* Cost: +131 kB of ghost array and +8192 ghost atoms copied per NS step.
* ASTRA's F1–F3 check expectations of pad 12288 at n ≤ 75k under EWALD would move to 16384 and need re-pinning.
* Residual risk: flat PME boxes near 75k at ρ ≥ 10 still overflow 16384. They fail closed, and the new detail names
  the span. A geometry-aware span (≥ 3.2 · n/nz, with margin for NPT changes of nz) would close this; that is out of
  scope here.

## 6. Evidence and hygiene

`.work/opus/o2_o5/` with `SHA256SUMS.txt` contains:

* `check_sm86.log` and `check_sm80.log`;
* `o2o5_v714.diff` and `o2o5_c04d.diff`;
* `pp_ew_padmax.diff`;
* `padscan_c04.json`;
* `host_test.log`;
* `ptxas_sm86/` and `ptxas_sm80/` (the `-Xptxas=-v` logs of all 13 units per arch, base and patched).

Source files:

* `src/opus_o2_o5_split_cap.hpp`, `src/opus_o2_o5_patch.py`, `src/opus_o2_o5_frames.py`,
  `src/opus_o2_o5_ptx_fp.py`, `src/opus_o2_o5_host_test.cpp` (all pinned in the harness);
* `src/opus_o2_o5_check.sh`.

Hygiene checks:

* 0 edits to frozen or locked files (re-hashed);
* 0 path, host or GPU identifiers in deliverables;
* pyflakes clean;
* `sh -n` clean.

Live validation is not run here. It would need patched-only GPU time and zero stock MD. Suggested checks:

1. B with the probe on (chosen 192): row stream and EDR equal to V71.4;
2. B with `GMX5X_SPLIT_CAP=256`: row stream content and EDR equal to the 192 run;
3. a short forced `GMX5X_SPLIT_CAP=144` run on a fixture whose demand exceeds 144, to see the InnerRowOverflow text.
