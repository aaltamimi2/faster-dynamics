# S3-3-OPUS-05: V71.3 `list flags 4` (RowOverflow) root cause, bitwise-identical capacity fix, C04-B `padFor` spec

OPUS, 2026-12-19. Dispatch: `inbox/opus/20261219_0214_from_neon_opus04_accepted_and_opus05_row_overflow.md`.
Offline only: $0, no GPU use (compile-only, `CUDA_VISIBLE_DEVICES=""`), no `vastai`, no `git`, no `R:` access.
Frozen and locked files were only read: every prototype edit was made on extracted copies.
No stock GROMACS MD is used or proposed. The one timing check recommended here (§3.6) compares two patched builds.

Sources (extracted with `src/opus_c04_patchmap.py`; line numbers below are those of the extracted files):

| Input | sha256 |
|---|---|
| V71.3 `patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch` | `bcbe3416bb76c370…` |
| V72D-slim `patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch` | `5d4edd425261cd37…` |
| C04-A1 `.work/astra/s2a/c04/fixed/gromacs-05a553da8a-gmx5x-c04a-sparse-ewald.patch` | `c50eba6f9103b8b0…` |
| C04-B headers `src/opus_c04_{astra_ewald,sparse_ewald,ewald_recip,ewald_plan}.cuh`, `src/opus_c04_ewald_host.hpp` | `a95307e0`, `4dd2ced1`, `2e3b423d`, `1ecd2360`, `26423423` |
| System B / C frames `benchmarks/sp2_surf1268_rf/prod.gro`, `benchmarks/sp2_surf762_pme/prod.gro` | `da6b91b6…`, `7b88fc86…` (as in their `SHA256SUMS.txt`) |

Evidence: `.work/opus/row_overflow/` (`SHA256SUMS.txt`). Harness: `src/opus_row_overflow_check.sh OUTDIR [86|80]`.
It passes **61/61 checks at sm_86 and 61/61 at sm_80** (`check_sm86.log`, `check_sm80.log`).

---

## 0. Verdict

1. **Root cause.**
   - **Which list:** the witnesses overflowed the **inner per-atom split rows**, whose capacity is `splitCap = 144` for these systems (`astra_device_list.cu:931`).
   - **Where it is raised:** `shortPruneKernel<144>` (`opus_short_prune.cuh:440-442`), on the isotropic packed-row path.
   - **The 144 rule:** it applies to every list with N ≥ 32,768 and inner ≤ 1.27 nm.
   - **What it is not:**
     - The outer Ci = 4 cluster rows (cap 1536) did not overflow, and physically cannot at Martini densities.
     - There is no `kMaxRow` constant.
     - There is no 192 cap on this path.
   - **Threshold:** an atom overflows when it has ≥ 145 non-excluded neighbours within inner = 1.256 nm. That is a local number density ≥ 17.47 /nm³, or 2.03× the box mean of 8.59.
2. **Fix now (O1): one host line.** In `DeviceList::init`, change the compact rule `144` to `192` (`astra_device_list.cu:931`).
   - **SASS:** every function is byte-identical in V71.3, V72D-slim and C04-B, at sm_86 and sm_80, so the change is host-only.
   - **Forces:** bitwise identical on every epoch that does not overflow today.
   - **VRAM:** +13.1 MB at N = 68,144 and +25.2 MB at N = 131,072.
   - **Expected µs/step:** 0 for A and B in V71.3 and V72D-slim (§3.4); confirm with one patched-only paired timing.
   - **Effect:** the tolerated local density rises to 23.25 /nm³ (2.71× the mean).
3. **Before dense or T-rich phases, or the K = 150 binary-mixture campaign (O2):**
   - add `Cap = 256/320/384` instances of the two prune kernels and widen the two gates. These compile clean with 72/64 registers and 0 spill; all existing functions keep identical SASS.
   - select the cap from a host-side demand count at setup.
   - add an outer-vs-inner diagnostic bit (O5).
   - Grow-and-replay (O3) is the only scheme that cannot be outrun by a slow drift such as witness 2's 356.8 ns.
4. **C04 shares the identical cap.** `astra_device_list.cu/.cuh` and all prune, search and NB headers are byte-identical in V71.3, C04-A1 and C04-B, and the cap192 prototype is SASS-identical under `GMX5X_EWALD`. System C itself already runs at 192 (inner 1.280 > 1.27). A PME system with inner ≤ 1.27 gets 144 exactly like the witnesses.
5. **`padFor` (§4).** ASTRA's wiring (delta `d5f7adc3`, `src/astra_c04b_patch.py:164-168`) is the minimal change, and I verified it offline:
   - it is host-only;
   - the RF translation unit is byte-identical;
   - it is bitwise identical on every epoch that passes today;
   - it is needed for N ≳ 110k PME (cubic N = 131,072 at ρ = 12 exceeds today's 16,384 span).
   - Its only regression mode is PME at n ≤ 75,000 (span 16384 → 12288). A cubic ρ 8.5 system there runs at 0.85 of the new span.

---

## 1. Root cause

### 1.1 Flag path

- `ListFailure` (`astra_device_list.cuh:19-22`): `BadBox = 1`, `BadCoordinate = 2`, **`RowOverflow = 4`**, `DeltaOverflow = 8`. The flag word is sticky and OR-ed by every list producer.
- `collectStatus` copies the device word into `Status::listFailure` (`astra_md_gpu.cu:192-204`). At the end of the epoch the host throws `gmx5x unsafe epoch ending before <step> list flags <word> …` (`astra_md_gpu.cu:980-985`). That happens before any energy sample or frame of the epoch is consumed.
- `astra_md_entry.inc:174-176` turns the exception into `gmx_fatal("gmx5x native path failed: …")`.
- The abort is therefore fail-closed: no output from the overflowing epoch is written. This is consistent with witness 2's normal thermodynamics right up to step 17,800,000.
- `RowOverflow = 4` has three possible producers:

| List | Row | Capacity (V71.3) | Overflow test |
|---|---|---|---|
| outer | one Ci = 4 cluster: union of the 4 atoms' non-excluded j within `outer`; an entry is one j with a nonzero 4-bit AtomExact mask; full list | `astra_native.hpp` `optionsFor`: `cap = ci==1 ? 512 : (ci==4 ? 1536 : 2560)`, passed as `DeviceList(list, cap)` | `Rows::finish` `astra_device_list.cu:296-299` (`if (used > capacity) atomicOr(error, RowOverflow)`; `count[row] = row*capacity + min(used, capacity)`), used by `uniformStrips<4,2,2>` / `findFour<3,2,0>` (N ≥ 32768, cells 2) |
| inner, isotropic packed path | one atom: non-excluded j ≠ i of its outer row with `d² < inner²` (FP32), in outer-row order; full list | `splitCap` from `DeviceList::init` `astra_device_list.cu:927-934` | `shortPruneKernel<Cap>` `opus_short_prune.cuh:440-442` (`if (used > Cap) atomicOr(failure, RowOverflow)`), every `prune` = 10 steps and on every NS step |
| inner, other paths | same | same `splitCap` | `fastPruneV10Kernel<Cap>` `opus_fast_prune.cuh:251-253` (non-isotropic, N ≥ 32768); `splitInner` (N < 32768); V72D-slim's `a_prune` (N < 32768 A path only) |

There is no `kMaxRow`. The cap rule (`astra_device_list.cu:927-934`; V15/V16 and V18 are defined in V71.3, C04 and V72D-slim) is:

```
splitCap = inner<=1.27f ? 192 : (inner<=1.40f ? 256 : 384);
if(nAtoms>=32768 && inner<=1.27f) splitCap=144;                  // V15/V16 "compact capacities", line 931
if(nAtoms>=32768 && inner>1.27f && inner<=1.36f) splitCap=192;    // V18, line 934
```

The capacity-specific code paths:
- **Packed-row path** (`astra_md_gpu.cu:466-467`): `isotropic && Ci==4 && fullList && n>=32768 && n>=2*ghostSpan && rowCapacity ∈ {144,192}`.
- **Fast prune** (`astra_device_list.cu:1024`): `splitCap ∈ {144,192}`.
- **Kernel instances:** `launchShortPrune` instantiates only 144 and 192; `launchRollingPrune` instantiates 128, 144 and 192.
- **`GMX5X_LIST_AUDIT`:** the env-gated contact audit requires `rowCapacity ≤ 192`.
- **ROLLING and LIST_V5:** both are off in every build checked (RF and EWALD macro dumps). So there is no spare bank and no `uint16` list copy, and the inner list is exactly `paddedAtoms·splitCap` `uint32` slots plus `2n+1` row ends.

### 1.2 Caps in effect for the witnesses

- **Path:** the witness active line has `n=68,144 ci=4 cells=2 full=1 … inner=1.25600004 … pad=12288`. `pad=` prints `activeGhostSpan()`, which is non-zero only when `packedX` was allocated (`astra_md_gpu.cu:1030`). So the witnesses ran the isotropic packed path.
- **Cap:** that path requires `rowCapacity ∈ {144,192}`. With N ≥ 32768 and inner = 1.256 ≤ 1.27, the rule gives **144**.
- **Inner rows:** produced by `shortPruneKernel<144>` every 10 steps.
- **Outer rows:** capacity 1536 per 4-atom cluster.
- **Atom limit:** `kMaxListAtoms = 1<<17` bounds N at 131,072 for all of this.

### 1.3 Which list overflowed (quantitative)

At ρ = 8.588 /nm³:

| Witness radii | Sphere volume | Mean count | Capacity | Local density needed to overflow |
|---|---|---|---|---|
| inner 1.256 nm, per atom | 8.300 nm³ | **71.3** | 144 | (144+1)/8.300 = **17.47 /nm³ = 2.03×** the mean, over 8.3 nm³ |
| outer 1.843 nm, per atom | 26.22 nm³ | **225.2** (NEON's figure) | not a per-atom list | — |
| outer, per Ci = 4 cluster row (union of the 4 spheres) | 39.8 nm³ (measured on B: mean row 333.3 / ρ 8.372) | **≈ 342** | 1536 | 1537/39.8 = **38.6 /nm³ = 4.5×** the mean, averaged over 40 nm³ |

- **Outer:** no Martini phase is that dense. A pure tiny-bead liquid is ≈ 20.8 /nm³, and even a homogeneous ρ = 20.8 box reaches only 1080/1536 = 0.70 (§2.2).
- **Inner:** the threshold of 2.03× over 8.3 nm³ is within reach of aggregate cores of S and T beads. Measured maxima are 13.8 /nm³ in B's S cores and 14.2 /nm³ around C's T beads (§2.1).
- **Conclusion:** the inner 144 cap is the one that binds, by a wide margin. The outer list could only trip after the inner one had already overflowed many times.

### 1.4 The "225 neighbours > 192" premise

225 is the mean number of atoms inside one atom's **outer** sphere. Nothing in V71.3 stores that set per atom:
- The outer list is stored per 4-atom cluster: about 333-342 entries against a cap of 1536.
- The per-atom list is the inner one: mean 71 within 1.256 nm, against a cap of 144 (192 only for inner in (1.27, 1.36] or N < 32768).

The two lists are already capped separately, and the full list stores each pair in both rows. Per-atom demand is therefore the full neighbour count; a half list would halve it but would change the NB summation order, so it is not bitwise.

### 1.5 Consistency with the three runs

| Run | Radii / cap | Outcome | Reading |
|---|---|---|---|
| Witness 1 | outer ≈ 1.843, inner ≈ 1.256 (cap 144) | tripped at epoch 0 | Its start structure already contained an atom with ≥ 145 inner neighbours (local ≥ 17.5 /nm³) |
| Witness 2 | outer 1.84300005, inner 1.25600004, ρ 8.58824635 (cap 144) | ran 17.84 M steps (1.78 M prune passes × 68k atoms) before the first excursion | Its aggregate cores sit just under the threshold |
| Contrast system (8-bead) | outer 1.84200001, inner 1.26000000, ρ 8.5476 (also cap 144; mean inner count 71.6) | 37.5 M steps, zero flags | Same cap and global density as the witnesses |

- **Not radii or global density:** the contrast system has the same cap and global density yet never tripped.
- **Chemistry:** the difference is the local packing of the 9-bead molecules in their aggregates. That is why a cap rule driven by (outer, inner, ρ) alone cannot separate these systems (§3.3).

---

## 2. Demand: real frames and density scan

`src/opus_row_overflow_demand.py` measures per-atom inner demand and per-cluster outer demand. It uses non-excluded pairs, FP64 minimum image, `nrexcl` plus explicit exclusions, and V71.3's first-rebuild cluster order:
- `cellDimension`, with the key width that `planGrid` would choose;
- the COLUMN_SORT key for 14-bit grids, or the Morton key for 17-bit grids;
- a stable sort.

It also reports the circular slot delta |slot(j) − slot(i)| that the short prune stores as a 16-bit value.

Validation: B's emulated max retained delta is 9,933, against 9,925 measured on the GPU by OPUS slot 9 (LOG 2026-12-17 15:40).

JSON outputs are in `.work/opus/row_overflow/demand/` and are byte-identical across both harness runs.

### 2.1 Real Track-1 configurations (final frames)

| System | n | ρ (/nm³) | outer / inner (nm) | cap | inner mean / p99.99 / max (fraction of cap) | outer row mean / p99.99 / max (fraction of 1536) | densest class: local density mean / max |
|---|---|---|---|---|---|---|---|
| B (RF, 217 × 11-bead SURF1268) | 67,566 | 8.372 | 1.8430 / 1.2570 | 144 | 67.2 / 108 / **114 (0.79)** | 333.3 / 524 / 583 (0.38) | S beads (1,953): 10.88 / 13.82 |
| C (PME, 289 × 15-bead SURF762 + 578 CL) | 90,483 | 8.500 | 1.8490 / 1.2800 | 192 | 72.4 / 121 / **124 (0.65; 0.86 of 144)** | 342.4 / 520 / 522 (0.34) | T beads (867): 11.20 / 14.23 |

- B's S-bead cores reach 13.8 /nm³: 79% of the 17.47 /nm³ needed to overflow 144, and 59% of cap 192 by count.
- C's densest T-bead environment (14.2 /nm³) would sit at 0.86 of a 144 cap. C is protected only because its PME budget pushes inner past 1.27 (§3.5).
- Exclusions are negligible: 2,170 pairs in B (217 × 10 bonds, `nrexcl` 1, about 1.8 excluded slots per surfactant bead) and 4,335 in C.

### 2.2 Homogeneous (Poisson) scan

One frame per row, seed 20261219. Poisson tails are wider than liquid tails (B's inner-count σ is 5.7, against 8.4 for a Poisson gas at the same density), so the maxima below are conservative.

| ρ (/nm³) | N | inner (cap) | inner mean / p99.99 / max | atoms > 144 / > 192 | outer mean / max (fraction of 1536) | max retained |Δslot| (pairs > 12,288 / 16,384) | grid, key |
|---|---|---|---|---|---|---|---|
| 8.5 | 68,000 | 1.256 (144) | 70.6 / 105 / 112 | 0 / 0 | 328.2 / 483 (0.31) | 9,758 (0 / 0) | 21³, 14-bit |
| 10 | 68,000 | 1.256 (144) | 83.0 / 121 / 130 | 0 / 0 | 381.5 / 574 (0.37) | 10,254 (0 / 0) | 20³, 14 |
| 12 | 68,000 | 1.256 (144) | 99.6 / 141 / **149** | **2** / 0 | 452.8 / 645 (0.42) | 10,751 (0 / 0) | 19³, 14 |
| 14 | 68,000 | 1.256 (144) | 116.2 / 161 / 174 | **363** / 0 | 525.2 / 771 (0.50) | 11,322 (0 / 0) | 18³, 14 |
| 17.5 | 68,000 | 1.256 (144) | 145.2 / 195 / 200 | 35,637 / **15** | 648.7 / 961 (0.63) | 12,018 (0 / 0) | 17³, 14 |
| 20.8 | 68,000 | 1.256 (144) | 172.6 / 226 / 231 | 67,009 / 4,111 | 769.0 / 1,080 (0.70) | **12,802 (470 / 0)** | 16³, 14 |
| 20.8 | 68,000 | 1.36 (192) | 219.2 / 281 / 289 | 68,000 / **65,633 (96.5 %)** | 769.0 / 1,080 (0.70) | **12,950 (1,375 / 0)** | 16³, 14 |
| 8.5 | 115,000 | 1.256 (144) | 70.5 / 102 / 108 | 0 / 0 | 340.7 / 511 (0.33) | 13,785 (181 / 0) | 25³, 17 |
| 12 | 115,000 | 1.256 (144) | 99.5 / 137 / 141 | 0 / 0 | 450.8 / 645 (0.42) | 15,155 (424 / 0) | 23³, 14 |
| 8.5 | 75,000 | 1.28 (192), C radii | 74.6 / 111 / 113 | 0 / 0 | 330.1 / 521 (0.34) | 10,441 (0 / 0) | 22³, 14 |
| 8.5 | 115,000 | 1.28 (192), C radii | 74.6 / 107 / 112 | 0 / 0 | 343.7 / 514 (0.33) | 13,786 (255 / 0) | 25³, 17 |
| 8.5 | 131,072 | 1.28 (192), C radii | 74.6 / 107 / 114 | 0 / 0 | 343.8 / 503 (0.33) | **15,160 (267 / 0)** | 26³, 17 |
| 12 | 131,072 | 1.28 (192), C radii | 105.4 / 146 / 148 | 17 / 0 | 458.3 / 674 (0.44) | **17,271 (400 / 400)** | 23³, 14 |

- **ρ 20.8 at inner 1.36** reproduces the observation on dense single-bead CG liquids: 96.5% of atoms exceed 192 here, against 96.4% reported. Mean 219 neighbours.
- **Inner vs outer:** the inner cap binds first everywhere. The outer row never passes 0.70 of 1536.

### 2.3 What drives demand

- **Local number density of small beads is what matters, not beads per molecule.**
  - Per-atom demand is ρ_local · 4/3·π·inner³, minus excluded bonded partners (1-3 per bead with `nrexcl` = 1, under 2% of the cap).
  - Molecule size (11-19 beads) enters only through composition: S beads (σ 0.43 nm) and T beads (σ 0.34 nm) pack to higher number density than R beads. Measured densest environments: B S-cores 13.8, C T-beads 14.2 /nm³; pure tiny-bead liquid 20.8 /nm³.
  - For ρ_local = 8.5-12.0 with the witness radii: inner mean 70.6-99.6. Cap 144 is first exceeded at ρ_local ≈ 12 (2 of 68k atoms in one homogeneous frame); cap 192 holds to ρ_local ≈ 17.5 (15 atoms).
  - The cluster-pair (outer) demand is 328-453 mean and 483-645 max (0.31-0.42 of 1536).
- **N (≤ 115k, binary mixtures) barely matters.** Demand is intensive: N = 115k gives the same maxima as 68k within sampling noise (ρ 8.5: 108 vs 112; ρ 12: 141 vs 149). The number of prune passes in a run matters more than N, because each pass is another draw from the tail; witness 2 needed 1.78 M passes.
- **Required cap is set by the densest environment over the whole run.** Using the threshold local density (cap+1)/V_in at the witness inner radius:

| Cap | 144 | 192 | 256 | 320 | 384 |
|---|---|---|---|---|---|
| Local density (/nm³) | 17.47 | 23.25 | 30.97 | 38.68 | 46.39 |
| Multiple of 8.59 | 2.03× | 2.71× | 3.61× | 4.50× | 5.40× |

### 2.4 Slot deltas (the ghost span)

- **Scaling:** the max retained |Δslot| is (3.00-3.09) · n/nz in every case above: two z-layers of cells plus a periodic y-wrap in the cell-major order.
- **RF (`padFor` = 12,288 for n ≤ 75,000):** B runs at 0.81 of its span.
- **PME today (fixed 16,384):**
  - cubic ρ 8.5 boxes run at 0.74 (C) and 0.93 (131k);
  - a ρ 12 box at 131k exceeds 16,384 (400 pairs), i.e. DeltaOverflow 8.
- **Dense liquids at n ≤ 75,000 (ρ ≈ 20.8):** they exceed the RF span of 12,288 too (12,802 / 12,950). Lifting the row cap alone would expose `list flags 8` there (§3.3).

---

## 3. Capacity-fix design

### 3.1 Why any cap change is bitwise-identical on epochs that do not overflow

- **(a) Same list content and order.** The retained set and its order (outer-row order) do not depend on `Cap`. Retention is `(entry & bit) && d < inner²` with the same FP32 `dist4` in every instance; `Cap` only bounds the stored count and sets the row stride.
  - **144 vs 192** (both V71.3 instances): the SASS is one instruction sequence up to immediates (`shortPruneKernel` 1560 instructions, 82 differ only in immediates; `fastPruneV10Kernel` 768/776 instructions, 41 differ), with an identical floating-point opcode sequence of 433 and 119 ops. Check R4 lists every changed immediate pair (stride constants `0x90 → 0xc0`, shared offsets `0x9b0 → 0xcb0`, …).
  - **New 256/320/384 instances:** they keep the identical FP opcode multiset; 320 and 384 also keep the same sequence up to immediates.
    - **256:** being a power of two, it turns `IMAD ×0xc0` into shifts. The short-prune instance is then register-reallocated, and on sm_80 rescheduled with two fewer `HFMA2.MMA -RZ, RZ` constant moves.
    - **No arithmetic change:** without fast-math there is no re-association, and the multiset check excludes any FMA-contraction change.
- **(b) Consumers read the cap only to compute addresses.**
  - `neon_i16_nb.cuh:143` (`cap = s.rowCapacity`; `count = ends[i] − i·cap`; the loop `k < count` runs in a cap-independent order);
  - `astra_compact_nb.cuh:94`;
  - the audit `astra_pair_audit.cuh:66-72`, env-gated;
  - `astra_md_gpu.cu:106-108` (`compressRows`, compiled out under SHORT_PRUNE).
  - The prune write-out covers `[0, ceil(max stored/4)·32)` per stripe group, independent of `Cap`.
- **(c) Host-only change:** for O1 the cap is a host value. The check proves the GPU executes byte-identical code (R3: 100% identical SASS); the only runtime difference is which existing instance (`<192>` instead of `<144>`) the host launches and the row stride.

So O1, and O2 for any system that keeps 144/192, gives forces, energies and trajectories bitwise identical to V71.3 on every epoch with demand ≤ 144. Epochs above 144 abort today; with O1 they continue with the complete list.

### 3.2 Options compared

VRAM uses `paddedAtoms·cap·4 B` for the inner list and `⌈n/4⌉·cap·4 B` for the outer rows; MB = 10⁶ B. ΔVRAM is given at N = 68,144 / N = 131,072.

| Option | Change | Bitwise on non-overflow epochs | ΔVRAM | sm_86 / sm_80 regs, stack, spill | Expected µs/step (§3.4) | C04 |
|---|---|---|---|---|---|---|
| **O1 cap192** (recommended now) | `astra_device_list.cu:931` `splitCap=144` → `192` (host; V71.3, V72D-slim, C04 have the same line) | **Yes.** R3: SASS 100% identical: V71.3 182/182 md_gpu + 34/34 device_list; V72D-slim 256/256 + 40/40; C04-B (EWALD) 208/208 + 34/34; both arches | +13.08 / +25.17 MB | no device change; the `<192>` instances already run in production (C, and every N < 32768 system) | A: 0; B: ≈ 0 | identical line and effect |
| **O2 capset** 256/320/384 | O1 + `case 256/320/384` in `launchShortPrune` and `launchRollingPrune`, the packed-path gate (`astra_md_gpu.cu:466-467`) and the fast-prune gate (`astra_device_list.cu:1024`); extend the audit gate (≤ 192) if it is still wanted; host selection rule (§3.3) | Yes for every system that keeps 144/192 (R3: all existing functions identical, only the 3 + 3 new instances added); new instances keep the FP opcodes. Systems needing > 192 abort today, so there is no V71.3 baseline; their lists equal an uncapped list | vs 144: +30.53 / +58.72 (256), +47.97 / +92.27 (320), +65.42 / +125.83 (384) | short prune 72 regs, fast prune 64 regs, 0 stack, 0 spill, all caps, both arches | 0 for systems not selecting them; otherwise cost follows the actual counts (§3.4) | same |
| O3 grow-and-replay | host: epoch-start snapshot (x, v, coupling state; RNG is step-keyed); on `RowOverflow` rebuild `DeviceList` at the next cap, re-capture the CUDA graphs, replay the epoch | Yes (the replayed epoch equals an uncapped list) | as O2, only after a growth event | as O2 | one extra epoch per growth event (rare) | same |
| O4 outer 1536 → 2048 | `astra_native.hpp` `optionsFor` | Yes (runtime cap) | +34.89 / +67.11 MB | none | ≈ 0 | same |
| O5 diagnostic | distinct bit for outer overflow in `Rows::finish` (e.g. 16), and/or `atomicMax` of the demand inside the overflow branch | Yes (cold branch; changes immediates or adds instructions in the producers) | ≈ 0 | tiny | 0 | same |

- **O4 is not needed.** No configuration above passes 0.70 of 1536.
- **"Splitting outer vs inner caps" already exists** (1536 per cluster row vs `splitCap` per atom). What is missing is telling the two apart in the flag word, which is O5.
- **The outer list's flag is not the problem**, but O5 would have made this audit a one-line log read.

### 3.3 Choosing a cap per system (for O2)

- **Why (outer, inner, ρ) alone fails.**
  - The witnesses and the contrast system have the same radii, cap and global density, but only the witnesses overflow. A margin over ρ·V_in would therefore have to encode the chemistry: about ≥ 2.1× to cover the witnesses, which would also wastefully put dense homogeneous liquids at 384+.
  - Dense homogeneous liquids need only about 1.3× (their fluctuations are small) but a high base: 219 × 1.3 → 285, i.e. cap 320.
- **Proposed rule (host-only).**
  - At setup, count non-excluded neighbours within inner on the host with a cell list (FP64; the same computation as `src/opus_row_overflow_demand.py`, milliseconds in C++).
  - Set `splitCap` to the smallest of {144, 192, 256, 320, 384} that is ≥ max(V71.3 rule, ⌈1.33 × max count⌉), with O1's 192 as the floor for N ≥ 32768.
- **What the rule cannot handle, and the backstop.** No setup rule sees a slow drift like witness 2's (356.8 ns). Pair it with O5, so the log says which list and by how much, and preferably O3.
- **Ghost span (couples to O2).** Dense phases at n ≤ 75,000 also exceed the RF ghost span of 12,288 (§2.4). `padFor(n)` is size-only, while the demand is ≈ 3.1·n/nz. A grid-derived span, `min(32760, roundUp8(3.4·n/nz))` subject to the existing `n ≥ 2·pad`, is the robust follow-up for dense systems. It is not needed for B or C.
- **Pre-flight for the witnesses (CPU-only, in the owning lane).** Run `python3 -I src/opus_row_overflow_demand.py --gro <frame> --top <top> --outer 1.84300005 --inner 1.25600004 --label w --json w.json` on witness 1's start frame and witness 2's last checkpoint frame.
  - If the max inner count is ≤ about 170 (0.89 of 192), O1 suffices.
  - Otherwise that chemistry needs O2 (256).

### 3.4 Compile evidence and expected µs/step

ptxas results (`-Xptxas=-v`, `-Werror`, RC 0, 0 warnings for all 15 units per arch). Blocks/SM is resident 64-thread blocks per SM, from registers and shared memory with 1 KiB reserved per block; sm_86 has 100 KiB per SM (sm_89-class GPUs share this budget), sm_80 has 164 KiB.

| Kernel (regs, stack, spill) | smem/block (B) | blocks/SM sm_86 | blocks/SM sm_80 |
|---|---|---|---|
| `shortPruneKernel<144/192/256/320/384>` (72, 0, 0) | 2496 / 3264 / 4288 / 5312 / 6336 | 14 / 14 / 14 / 14 / 13 | 14 / 14 / 14 / 14 / 14 |
| `fastPruneV10Kernel<144/192/256/320/384>` (64, 0, 0) | 4792 / 6328 / 8376 / 10424 / 12472 | 16 / 13 / 10 / 8 / 7 | 16 / 16 / 16 / 14 / 12 |
| `ljI16Kernel` variants, pack and unpack kernels | unchanged (identical SASS) | — | — |

- **Pre-existing stack/spill, unchanged:** two kernels, identical in base and every variant: the sm_80 `fusedLeapFrogZeroFAndCoupleFloat4Kernel<…>` (8 B stack / 12 B spill stores) and the sm_80 CUB radix-sort downsweep (32 B). sm_86 has no stack or spill anywhere.
- **Expected µs/step.** These are offline expectations; only a GPU run can confirm them.
  - **A (5,259 atoms; V71.3 `splitInner`, V72D-slim V72A prune):** 0. N < 32768, so the cap is already 192 and the edited line is not reached. Code, data and launches are all unchanged.
  - **B (V71.3 and V72D-slim, packed path):** ≈ 0.
    - The same instruction stream runs: `<192>` equals `<144>` up to immediates.
    - Blocks/SM are unchanged at 14 (register-limited) on both arches.
    - Prune and NB work follow the actual counts, not the cap. The only change is a wider row stride (8·Cap shorts per stripe group), which leaves read volume unchanged.
  - **C (C04):** 0 (already 192).
  - **Non-isotropic systems with N ≥ 32768 and inner ≤ 1.27** (A-family scale-ups; not a locked benchmark): the fast prune goes from 144 to 192, so on sm_86/sm_89 its occupancy drops from 16 to 13 blocks/SM (shared-memory-limited); unchanged on sm_80. Measure if such a system is in scope.
- **O2's new instances** cost nothing unless selected. When selected, the short prune keeps 13-14 blocks/SM; the fast prune drops to 7-10 on sm_86 (12-16 on sm_80).

### 3.5 C04 PME and the cap

- **Identical code.** R1, byte-identical in V71.3, C04-A1 and C04-B:
  - `astra_device_list.cu` (91381a8c…) and `.cuh` (fa33b34a…), `astra_pairlist.cuh`, `astra_search4.cuh`, `astra_uniform.cuh`;
  - `opus_short_prune.cuh`, `opus_fast_prune.cuh`, `opus_initial_prune.cuh`;
  - `neon_i16_nb.cuh`, `astra_compact_nb.cuh`, `astra_ghost_span.hpp`, `astra_step.cuh`;
  - the outer-cap line, both splitCap rules, the `Rows` overflow lines and both gates (each exactly once per tree).
- **V72D-slim** also has the identical list code. It extends only `astra_device_list.cu/.cuh`, with its N < 32768 V72A path, count sort and slot map.
- **Why C runs at 192.** Under `GMX5X_EWALD`, `optionsFor` uses budget share 1 (no 0.98 split), so the inner radius comes out larger for the same chemistry: C's inner is 1.280 against B's 1.257 (RF). That puts C in the V18 band (1.27, 1.36] → 192.
- **K = 150 mixtures under C04, by inner radius at N ≥ 32768:**
  - inner ≤ 1.27 → 144: the witnesses' exposure. O1 removes it.
  - inner in (1.27, 1.36] → 192.
  - inner in (1.36, 1.40] → 256. This leaves the packed path (gate `{144,192}`) for the slower generic path, a performance cliff that O2's gates also remove.
- **Ghost span is the second cap.** Today's EWALD 16,384 runs at 0.74-0.93 of the max slot delta for cubic ρ 8.5 boxes at 90-131k atoms and is exceeded at ρ 12 / 131k, so ASTRA's `padFor` wiring (§4) is needed for the campaign.

### 3.6 Recommendation

1. **O1 now** in V71.3, V72D-slim and C04 (same one-line host edit, `prototype_edits.diff`).
   - One patched-only paired timing on B (V71.3 vs V71.3 + O1; zero stock arms) should show Δ ≈ 0.
   - Bitwise identity on B can be confirmed with the existing patched-vs-patched receipts: identical forces/energies at any step before the first > 144 event, i.e. all of B.
2. **Witness pre-flight** (§3.3) before relaunching witness 1/2 on O1.
3. **Before dense/T-rich systems or K = 150:** O2 with the host count rule, plus O5. Add O3 if long runs must never abort. Add the grid-derived ghost span if dense phases at n ≤ 75k are in scope.

---

## 4. C04-B `padFor` specification (≤ 15 lines)

1. **Change** (`astra_md_gpu.cu:463` in V71.3 / C04-A1 / C04-B; identical to ASTRA delta `d5f7adc3`, `src/astra_c04b_patch.py:164-168`): `-#if defined(GMX5X_SHORT_PRUNE) && !defined(GMX5X_EWALD)` → `+#if defined(GMX5X_SHORT_PRUNE)`.
2. **Unchanged:** the body `ghostSpan=padFor(n);`, the `#endif`, `kPad` (`:92-98`) and `int ghostSpan=kPad;` (`:279`); nothing else reads `kPad` under SHORT_PRUNE (`compressRows` is compiled out).
3. **Verified offline (sm_86 + sm_80, `-Werror`):** md_gpu SASS 208/208 functions identical to C04-B (host-only); RF translation unit byte-identical to V71.3; the EWALD unit gains exactly `ghostSpan=padFor(n);`.
4. **Effect under EWALD:** span = 12,288 (n ≤ 75,000) / 24,576 (≤ 110,000) / 32,760 (above), was 16,384 for all n. C: 16,384 → 24,576, `packedX` +0.26 MB, log `GMX5X_NATIVE active … pad=24576` (ASTRA's C04 driver already requires it for 90,483 / 88,603 / 89,194 atoms; `verify_equiv.py` checks `pad=` only for A/B).
5. **Bitwise:** list and forces identical on every epoch whose largest retained |Δslot| ≤ min(old, new span): the span only bounds the 16-bit deltas (DeltaOverflow 8, fail-closed) and picks the fast or exact prune pass, which store identical values; ghost copies are byte-identical replicas.
6. **Margins** (max retained |Δslot| ≈ 3.0-3.1·n/nz): C 12,087 (0.74 of 16,384 → 0.49 of 24,576); cubic ρ 8.5, n 131,072: 15,160 (0.93 → 0.46); ρ 12, n 131,072: 17,271 (overflows 16,384 today → 0.53).
7. **Only regression mode:** PME with n ≤ 75,000 drops to 12,288 (the RF production value); a cubic ρ 8.5 system at 75,000 sits at 10,441 (0.85), fail-closed (`list flags 8`) if exceeded.
8. **Monotone alternative**, if preferred: `#elif defined(GMX5X_SHORT_PRUNE)` + `ghostSpan=std::max(kPad,padFor(n));` (`c04b_padmax`, also verified host-only) keeps 16,384 for n ≤ 75,000; synthetic F1-3 would then need pad 16,384.
9. **Recommendation:** keep `d5f7adc3` as wired for slot22 / formal C04.

---

## 5. Evidence and reproduction

### `src/opus_row_overflow_check.sh OUTDIR [86|80]`

It is new, additive and offline. It pins every input by sha256, extracts the V71.3, V72D-slim and C04-A1 trees, assembles C04-B (A1 + the five headers), and builds the variants on copies under OUTDIR:

| Variant | Base | Edit |
|---|---|---|
| `v713_cap192` | V71.3 | O1 rule |
| `v713_capset` | V71.3 | O1 + O2 cases and gates |
| `v72d_cap192` | V72D-slim | O1 rule |
| `c04b_cap192` | C04-B | O1 rule |
| `c04b_padfor` | C04-B | ASTRA's exact `padFor` edit |
| `c04b_padmax` | C04-B | monotone `padFor` alternative |

Checks:
- **R1:** list-code identity across the trees, and capacity anchors.
- **R2:** 15 nvcc units, RF flags, plus EWALD flags as C04-A1's CMake.
- **R3:** SASS identity per function.
- **R4:** prune instances compared up to immediates, plus FP opcodes.
- **R5:** ptxas resources and occupancy.
- **R6:** preprocessed RF/EWALD translation units of the ghost-span variants.
- **R7:** the demand runs.
- **R8:** memory table.

Outcome: 61/61 PASS at sm_86 and 61/61 at sm_80 (about 4 min each on 24 cores); exit 0.

### Helper scripts

| Script | sha256 | Role |
|---|---|---|
| `src/opus_row_overflow_demand.py` | `376c21ec…` | demand, cluster order, slot deltas; CPU-only, NumPy/SciPy, pyflakes clean |
| `src/opus_row_overflow_sass.py` | `4c144b44…` | `same` / `immed [--fp]` / `ptxas`; parser resets at `Fatbin` headers; pyflakes clean |
| `src/opus_row_overflow_check.sh` | `7282bf66…` | `sh -n` clean |

### `.work/opus/row_overflow/` contents

| Item | Content |
|---|---|
| `check_sm86.log`, `check_sm80.log` | full harness logs |
| `demand/*.json` | 15 files: B, C and 13 homogeneous cases |
| `ptxas_sm86/`, `ptxas_sm80/` | the 15 per-unit compile logs |
| `trees/*.sha256` | file hashes of the 10 extracted or variant trees |
| `prototype_edits.diff` | every prototype edit as a unified diff with relative paths |
| `pp_ew_c04b_padfor.diff`, `pp_ew_c04b_padmax.diff` | the one-line EWALD translation-unit deltas |
| `SHA256SUMS.txt` | checksums |

Reproduce from the repo root with `sh src/opus_row_overflow_check.sh /path/to/new_dir 86` (or `80`). OUTDIR must not exist.

---

## 6. Constraints honoured

- **Edits to frozen or locked files:** 0. All 23 pinned files and the C04-A1 patch were re-hashed after the work.
- **New files:**
  - `src/opus_row_overflow_{check.sh,demand.py,sass.py}`;
  - this note;
  - `.work/opus/row_overflow/`;
  - inbox handoffs.
- **Prohibited calls:** 0 GPU, 0 `vastai`, 0 `git`, 0 `R:`.
- **Stock arms:** none proposed; the one timing check (§3.6) is patched vs patched.
- **Privacy:** committed text and evidence contain no machine paths, user names, instance IDs or other private identifiers (leak grep: 0 hits).
