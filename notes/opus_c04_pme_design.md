# D1 PME C04: design and gap audit against frozen C03 (S3-3-OPUS-03)

**Owner:** OPUS · **Date:** 2026-12-19 (CST) · **Scope:** `$0`, offline only. No GPU execution, no Vast.ai, no git, no R: writes. Nothing frozen or locked was modified (§9).

**PI standing rule (2026-12-19 00:31 CST):** no stock GROMACS MD runs anywhere unless the PI explicitly approves. Every default stage in this note uses only:
- patched/native C04 or C03 runs;
- FP64 and step-0 (`-nsteps 0`) oracles;
- synthetic charged-exclusion checks;
- the archived stock controls (`sysC_20261217`).

Any stock MD arm is optional and marked **PI-APPROVAL-REQUIRED (NO STOCK MD WITHOUT EXPLICIT PI SIGN-OFF)**.

**Frozen inputs read** (SHA-256, first 16 hex):

| Input | SHA-256 |
|---|---|
| C03, `patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch` | `3010ae2f02ffeb8d` |
| V71.3, `patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch` | `bcbe3416bb76c370` |
| V72D-slim, `patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch` | `5d4edd425261cd37` |
| V70, `patches/gromacs-05a553da8a-gmx5x-v70-rf.patch` | `5fdd67b58d269fec` |
| `src/neon_ewald_plan.cuh` | `368b99a657c9bb4b` |
| `src/opus_ewald_recip_v2.cuh` | `52fddc3cf45151f0` |
| `src/opus_ewald_ref.py` (FP64 oracle, imported read-only) | `57e58c622a35` |

**New offline tools** (OPUS lane; standard library, or NumPy/SciPy for the oracle check; all pyflakes-clean):

| File | Purpose | Self-test |
|---|---|---|
| `src/opus_c04_patchmap.py` | Parses git diffs, rebuilds the upstream context, runs 3-way merges that report conflicts and duplicated insertions, and lints build flags | 19/19 PASS |
| `src/opus_c04_envelope.py` | Ports C03's planner and refusals; computes the box-aspect envelope, cost model, M thresholds, watch-item bounds and sample sizes | 17/17 PASS |
| `src/opus_c04_exclsplit.py` | FP64 re-implementation of C03's six energy slots, checked against the oracle and the stock `Coulomb (SR)` definition | 10/10 PASS |
| `src/opus_c04_a0_check.sh` | Assembles the C04-A0 tree and compiles both CUDA units with and without `GMX5X_EWALD` | sm_86 PASS, sm_80 PASS |

**Evidence:** `.work/opus/c04/` (140 KB; no local paths).

---

## 0. Bottom line

1. **Base on V71.3 (route a).**
   - V71.3 already carries every `GMX5X_EWALD` hook of C03, byte-identical:
     - 10 conditionals in `astra_md_gpu.cu` and 4 in `astra_native.hpp`;
     - the PME branch of `astra_gmx_system.hpp`;
     - the reciprocal-energy replay in `neon_energy_replay.hpp`;
     - the `coulRecip` sample in `neon_coupling_kernels.cuh`.
   - **C04-A = V71.3 + C03's four Ewald headers + a CMake option.**
   - A mechanical 3-way merge (base V70) finds 8 conflict regions in 5 files. All 8 resolve to V71.3's side.
   - C03 has 6 regions V71.3 lacks: the four headers, one duplicated include block, and a force-define.
2. **One build hazard to design out.**
   - C03 reaches the host unit `md.cpp` only through an unconditional `#define GMX5X_EWALD` at the top of `astra_system.hpp`. V71.3 deliberately has no such define, and its CMake passes defines only to the two custom nvcc objects.
   - C04 must therefore define `GMX5X_EWALD` for `md.cpp` as well. It is the only host unit that includes EWALD-conditional headers.
   - Today both mismatch directions fail closed, but with misleading messages. Add a host/device build handshake (§1.5).
3. **The C04-A0 offline compile is clean.**
   - **sm_86:** RC 0, 0 warnings, 0 stack or spills in all 242 entries of the EWALD build (26 of them Ewald kernels).
   - **sm_80:** Ewald entries are also clean. Two non-Ewald entries spill a little at sm_80, in both builds:
     - CUB radix-sort downsweep, 32 B;
     - one leap-frog instantiation, 12 B of stores and 0 loads.
   - **RF identity:** with EWALD off, both units preprocess to byte-identical output with or without the Ewald headers.
4. **Latent C03 findings.** None affects the published System C results: SURF762 has 0 charged exclusions, its rcElec (9.90 nm) is far above rcStock (1.1 nm), and its runs used `-notunepme` with fixed tunables.

   | ID | Finding | Size and status | C04 fix |
   |---|---|---|---|
   | L1 | Slot [5] sums `erf(βr)/r` over **all** excluded charged pairs. Stock applies the exclusion correction only for `r < rcoulomb`. | For a charged excluded pair beyond 1.1 nm, C03's `Coulomb (SR)` differs from stock by exactly −kqq·erf(βr)/r: +7.41 kJ/mol in the FP64 fixture. For such a pair, stock's total keeps an erf(βr)/r ≈ 1/r interaction. Reproduced to 1e-9. | Refuse such pairs on the device. Add the `r < rcStock` test to slot [5]. |
   | L2 | The β split is nested in the `r < rcElec` loop. | rcElec < rcStock would silently drop the shell between them from the split. Small (~1e-5·kqq per pair) but systematic. Reproduced exactly. | Assert rcElec ≥ rcStock in the planner. |
   | L3 | The `r < rcStock` decision is float in real space and double in the exclusion kernel. | Within one ulp of rcStock, an excluded pair can be added without being subtracted: ≤ kqq·10⁻⁵ ≈ 1e-4 kJ/mol. | Use the same float test in both kernels. |
   | L4 | `kqq = (ke·q_i)·q_j` is exactly symmetric only when ke·q is exact. | Fractional charges give a 1-ulp pair asymmetry, i.e. rounding-level net force. | Document only. |
   | L5 | `-tunepme` is not refused. | It is inert in the native loop, but the contract (C03 ran `-notunepme`) is implicit. | Refuse it in preflight. |
   | L6 | The plan (α, rcElec, k-set, guard envelope) comes from the box at engine setup, which after `-cpi` is the checkpoint box. | Every restart re-plans. FP64: \|ΔE\| 7.3e-6 kJ/mol and max \|ΔF\| 7.9e-6 kJ/mol/nm for a 0.2 % box change. | Anchor the plan to the TPR box. |
   | L7 | Box growth and box shrink set the same failure bit, 0x10000, reported only as a number. | C03's compressed-box probe could not tell which guard tripped. | Use distinct bits and decode them by name. |

5. **V71.3's fixes carry over to the Ewald path unchanged** (§2):
   - the subcell clamp and cellDimension margin, in the LJ list (the published erratum: System C was clear of the exposed boxes; for C04 the fix matters because 25–32 nm boxes are exposed);
   - PendingOutputs, so a refused or first-epoch failure leaves `md.edr`/`md.log`/`md.xtc` byte-identical;
   - any-point `-cpi`. The Ewald path depends only on the topology and the live x and box. Its slot map is re-gathered on the first step after a resume;
   - the `Lamb-*` fix (`a9ffd728` + `d68febc3`);
   - the Ewald path itself has no subcell, ghost or 1-ulp seam hazard: the u32 wrap is FP64 with an explicit `s >= 1` correction.
6. **The watch items have no Ewald mechanism** (§4).
   - All charges are in the NONWATER subset (W is neutral), so the Ewald path can move the subset COM only through its net force, which is rounding-level:
     - the step-0 hard bound is |ΣΔF| ≤ 1.28 kJ/mol/nm;
     - a constant bias of 16.2 kJ/mol/nm, or white per-step noise σ ≈ 6.9×10³, would be needed;
     - white or ps-correlated noise would also raise the 0.2 ns MSD, which is identical across arms.
   - The Coulomb virial is symmetric by construction, and the step-0 pressure tensor agrees with FP64 to 8e-4 bar.
   - The flagged Pres-XY SD is one component in 2 of 3 runs, which have a common start and seed.
7. **Protocol** (pre-registered, §4.4):
   - **Default D1, patched only.** 10 independent starts (checkpoints 25 ns apart from one patched generator run) × 50 ns with the patched engine.
     - Compared with the archived stock controls by one-sample Wilcoxon tests (Holm) and fixed equivalence margins.
     - It asks whether the excess survives once the shared start is removed.
     - ≈ 1.2 GPU-h ≈ $0.35.
   - **D2, paired stock arms** (stock resumes the same starts): **PI-APPROVAL-REQUIRED**, ≈ +$1.0.
   - The `.mdp` stays byte-identical. Independence comes from the start microstates and the step-keyed RNG stream.
8. **Envelope** (§5): all from the cost model calibrated on the C03 trace for an N ≈ 90k system.
   - The 5× target holds up to M ≈ 1,640 charged sites.
   - The sparse kernels match stock PME's kernel time at M* ≈ 4,260.
   - The whole step reaches parity with stock at M ≈ 5,870.
   - Recommended policy cap: M_max = 4,096.
   - Any cubic box is accepted with numK = 1309. Aspect limits are 3.99 (long x), 3.86 (long z) and 2.00 (slab).
   - `kMaxListAtoms = 131,072` is confirmed by preprocessing.
9. **Roadmap** (§7):

   | Stage | Content | Cost |
   |---|---|---|
   | C04-A | Wiring, plus one short sm_89 smoke (patched only; timing against C03 on the same VM) | ≈ $0.20 |
   | C04-B | Kernel and planner fixes, exclusion fixtures, restart and guard suites (patched only) | ≈ $0.45 |
   | C04-C | Cohort D1 (patched only) | ≈ $0.35 |
   | sm_80 / sm_90 | Multi-architecture patched smoke | ≈ $1.1, PI budget |
   | Any stock MD: cohort D2, stock fixture or timing arms, C04 → stock resume, formal stock-alternating timing suite | **PI-APPROVAL-REQUIRED** | ≈ $1.0–2.5 |

   The default A + B + C ≈ $1.00 fits Track 1's remaining ≈ $3.41.

---

## 1. Base selection and patch architecture

### 1.1 Lineage and inventory

Every patch is an independent git diff against upstream GROMACS `05a553da8a`. V70 is the common ancestor of C03 and of the V71 line. Numbers below are from `src/opus_c04_patchmap.py inventory` (`.work/opus/c04/patchmap_inventory.txt`).

| Patch | Files | New | Upstream | Lines |
|---|---:|---:|---:|---|
| V70 | 34 | 28 | 6 | +13,395 / −3 |
| C03 | 38 | 32 | 6 | +15,898 / −3 (V70 + 4 Ewald headers) |
| V71.3 | 44 | 35 | 9 | +14,877 / −6 |
| V72D-slim | 52 | 43 | 9 | +19,298 / −6 |

- **Upstream edits are tiny.** V70's six are:
  - `CMakeLists.txt` (+19);
  - `mdlib/energyoutput.{cpp,h}`;
  - `mdlib/sim_util.cpp`;
  - `mdrun/md.cpp` (2 include lines);
  - `nbnxm/nbnxm_gpu_data_mgmt.cpp`.
- **V71.3 adds three more:**
  - `fileio/checkpoint.cpp` (+19/−1: a seam-dump diagnostic, no format change);
  - `fileio/gmxfio.cpp` (+20/−1);
  - `mdrunutility/handlerestart.cpp` (+38/−1).

  It also gives `md.cpp` a third include, `astra_md_preflight.inc`, before `init_mdoutf`.
- **V71.3-only new files:**
  - `astra_epoch_window.hpp`
  - `astra_ghost_span.hpp`
  - `astra_import_digest.hpp`
  - `astra_md_preflight.inc`
  - `astra_pending_output.hpp`
  - `astra_restart_guard.hpp`
  - `astra_restart_plan.hpp`
- **C03-only files:**
  - `astra_ewald.cuh` (23 lines)
  - `neon_ewald_plan.cuh` (329)
  - `neon_sparse_ewald.cuh` (1,048)
  - `opus_ewald_recip.cuh` (862)

### 1.2 Three-way merges against V70

`src/opus_c04_patchmap.py merge3` rebuilds each upstream file only as far as the hunk context allows, and checks that the patches agree on every shared base line. It then merges diff3-style. Touching edits count as conflicts, as in git. A one-sided insertion of two or more lines that the other side already added elsewhere is flagged as a duplicate.

| Merge (base V70) | Files | Conflict files | Conflict regions | Clean V71.3/V72D-only | Clean C03-only | Identical | Duplicate flags |
|---|---:|---:|---:|---:|---:|---:|---:|
| ours V71.3, theirs C03 | 48 | 5 | 8 | 94 | 6 | 43 | 2 (one location) |
| ours V72D-slim, theirs C03 | 56 | 6 | 11 | 150 | 6 | 40 | 1 |

**The 8 conflicts with V71.3 all resolve to V71.3:**

| File | Regions | V71.3 side | C03 side | Resolution |
|---|---:|---|---|---|
| `CMakeLists.txt` | 1 | Architecture list → `${_cg_cuda_flags}` | `-arch=sm_89 … -DGMX5X_EWALD` | V71.3, plus the EWALD option of §1.5 |
| `astra_md_entry.inc` | 3 | General restart: `nativeHistoryRestart`, the `alignmentSteps` lead-in, `GMX5X_ALIGN_PREFIX`/`GMX5X_HISTORY`, the nsteps-end argument | Narrow PME restart block: energy-boundary checkpoints only, `-noappend`, `hasReadEkinState` | V71.3 (superset) |
| `astra_native.hpp` | 2 | `ir.nsteps>=-1`; already holds the EWALD electrostatics lines and the `GMX5X_EWALD active` log | Older forms | V71.3 |
| `neon_coupling_kernels.cuh` | 1 | `RawEnergySample` with `float lambda[c_maxTcGroups]` plus `#ifdef GMX5X_EWALD double coulRecip` | Without the Lamb fix | V71.3 (`a9ffd728` = repo file) |
| `neon_energy_replay.hpp` | 1 | `t = init_t + step*delta_t` unconditionally | The same line, but only under EWALD | V71.3 (`d68febc3` = repo file) |

**The 6 C03-only clean regions:**
- The **four Ewald headers**. These are the payload.
- **A duplicated include block in `astra_md_gpu.cu`.**
  - The 4-line `#ifdef GMX5X_EWALD / #include "astra_ewald.cuh" / #include "neon_ewald_plan.cuh"` is already in V71.3 at another offset.
  - A naive merge would include it twice. The merge tool flags it; drop C03's copy.
- **The force-define at the top of C03's `astra_system.hpp`** (`#ifndef GMX5X_EWALD / #define GMX5X_EWALD / #endif`). Do not port it as written: it would turn every build into an EWALD build, including RF builds. Replace it with the CMake-scoped definition of §1.5.

### 1.3 Route comparison

| Route | Merge work | What gets ported | Restart and output machinery | Risk | Verdict |
|---|---|---|---|---|---|
| **(a) C03's EWALD modules onto V71.3** | 8 trivial regions | 4 headers + CMake option | V71.3's, already validated: 12 SIGTERM trials resumed with `-append`, 18/18 corrected checks, PendingOutputs (`notes/astra_v713_seam.md`) | Lowest. The RF path stays byte-identical (§1.7) | **Recommended** |
| (b) onto V72D-slim | 11 regions. 3 more fall in `astra_md_gpu.cu`, where V72D changes +358/−39 | Same 4 headers | V72D's (inherits V71.3) | V72D is experimental: `neon_coupling_kernels.cuh` +1,890 lines and one added approximate intrinsic (scan). EWALD × V72D is unvalidated | Later (a "C05"), after V72D is validated |
| (c) port fixes onto C03 | Same 8 regions, resolved the other way | ≈1,480 net added lines of V71.3 (restart, output, seam, Lamb, CMake) | Must be re-validated from scratch | Highest: repeats V71.3's validation | Rejected |

### 1.4 C04-A hunk inventory and the C04-B deltas

**C04-A: wiring only. No kernel or physics change relative to C03.**

| File | Action |
|---|---|
| Upstream `CMakeLists.txt` | V71.3 hunk, plus about 10 lines: `option(GMX5X_EWALD …)`, `-DGMX5X_EWALD` in the custom command, and the `md.cpp` source definition (§1.5) |
| Upstream `md.cpp`, `checkpoint.cpp`, `gmxfio.cpp`, `handlerestart.cpp`, `energyoutput.{cpp,h}`, `sim_util.cpp`, `nbnxm_gpu_data_mgmt.cpp` | V71.3, unchanged |
| 35 V71.3 new files | Unchanged, except the three rows below |
| `astra_md_preflight.inc` | Under `#ifdef GMX5X_EWALD`: refuse `-tunepme` (L5); add the build handshake; optionally a host-only dry plan, so plan refusals happen before `init_mdoutf` (§2.3) |
| `astra_md_gpu.{cu,hpp}` | Export `gmx5x::ewaldBuild()` for the handshake. Optional C04-A extra: decode the failure bits by name (L7) |
| + `astra_ewald.cuh` | From `src/astra_ewald.cuh` `1225d4b2` (= C03's copy) |
| + `neon_sparse_ewald.cuh` | From `src/neon_sparse_ewald.cuh` `c0cce01b` (= C03's copy) |
| + `neon_ewald_plan.cuh` | From `src/neon_ewald_plan.cuh` `368b99a6`. This is C03's `c56f6d3a` plus 56 lines of `GMX5X_PLAN_REFUSED reason=` stderr messages; nothing else changes |
| + `opus_ewald_recip.cuh` | From **`src/opus_ewald_recip_v2.cuh`** `52fddc3c` (= C03's copy). `src/opus_ewald_recip.cuh` (`03718311`) is v1 and must not be used |

**C04-B: kernel and planner fixes.** Each is small and gated in §3, §5 and §6.

| Fix | File | Change |
|---|---|---|
| L1 | `neon_sparse_ewald.cuh` | Add `r2 < rcStock²` to the slot-[5] accumulation (lines 833 and 936). In both exclusion kernels, set a new failure bit when an excluded charged pair has r ≥ rcStock |
| L3 | `neon_sparse_ewald.cuh` | Make the exclusion kernels' `rcStock` test the same float test as the real-space kernel (line 629) |
| L7 | `neon_sparse_ewald.cuh`, `astra_md_gpu.cu` | Use distinct failure bits for growth, shrink and the L1 refusal, and decode them by name |
| L2, policy cap | `neon_ewald_plan.cuh` | Refuse rcElec < rcStock and M > M_max with named reasons. Return the reason to the caller, not only to stderr |
| L6 | `astra_md_gpu.cu`, `astra_md_entry.inc` | Plan from the TPR box (§2.5) |
| Generality | `astra_md_gpu.cu` | Ghost span from `padFor(n)` under EWALD too (§2.2) |
| Testing | All of the above | `GMX5X_GUARD_TEST` hooks, compiled out of production builds (§6.2) |

### 1.5 CMake and the host-unit definition

Three facts make this necessary:
- V71.3's CMake hands `-D` flags only to the two custom nvcc objects (`astra_md_gpu`, `astra_device_list`).
- The host unit `md.cpp` includes `astra_native.hpp`, `astra_md_preflight.inc` and `astra_md_entry.inc`. Through them it reaches `astra_gmx_system.hpp`, `neon_energy_replay.hpp` and `neon_coupling_kernels.cuh`, and all of these have `GMX5X_EWALD` conditionals.
- No other host unit includes an EWALD-conditional header. `checkpoint.cpp`, `gmxfio.cpp` and `handlerestart.cpp` include only `astra_import_digest.hpp`, `astra_pending_output.hpp` and `astra_restart_guard.hpp`, none of which reaches an EWALD conditional.

In C03, only the force-define in `astra_system.hpp` made `md.cpp` agree with the device objects.

```cmake
option(GMX5X_EWALD "gmx5x native sparse Ewald for PME systems (off: V71.3 RF build)" OFF)
set(_cg_defs -DGMX5X_OPUS_NB -DGMX5X_OPUS_BONDED -DGMX5X_OPUS_LINCS)
if(GMX5X_EWALD)
    list(APPEND _cg_defs -DGMX5X_EWALD)
    # md.cpp is the only host unit that includes EWALD-conditional gmx5x headers.
    set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/mdrun/md.cpp" APPEND PROPERTY COMPILE_DEFINITIONS GMX5X_EWALD)
endif()
message(STATUS "gmx5x native defines: ${_cg_defs}")
# ... add_custom_command(... COMMAND "${CMAKE_CUDA_COMPILER}" -std=c++17 -O3 ${_cg_cuda_flags} -lineinfo
#         --expt-relaxed-constexpr -Xcompiler=-fPIC,-Wall,-Wextra ${_cg_defs} -c ...)
```

- **Scope of the source property.** Source-file properties are directory-scoped. This works because `libgromacs` is created in `src/gromacs/CMakeLists.txt`, the file that holds the gmx5x hunk. ASTRA should confirm in the compile database that `md.cpp`'s command line carries `-DGMX5X_EWALD`.
- **Architectures.** V71.3's `_cg_cuda_flags` already replaces the hard-coded `-arch=sm_89`. It takes `GMX_CUDA_ARCHITECTURES`, else `CMAKE_CUDA_ARCHITECTURES`, with `-real`/`-virtual` and `--compiler-bindir`.
- **No fast math.** `-use_fast_math` stays off on the custom units. The scan found no fast-math flag in any patch. Stock NBNxM targets keep their own flags, because the option touches only the custom command and `md.cpp`.
- **Handshake.** `astra_md_gpu.cu` exports `int ewaldBuild()`, returning 1 under EWALD. Preflight refuses before `init_mdoutf` if it differs from its own `#ifdef`, with the message: `GMX5X_START_REFUSED before init_mdoutf: host and device units disagree on GMX5X_EWALD`.
- **What a mismatch does today.** Both directions already fail closed, but late or with a misleading message:
  - host RF, device EWALD: `importSystem` throws "PME support not compiled";
  - host EWALD, device RF: `need(h.qAllZero, "Charged systems need an electrostatics build")` fires at engine construction, after `init_mdoutf`. PendingOutputs keeps the files intact.

### 1.6 V72B2 and V72D-slim compatibility

- **Coupling ABI under EWALD.** My L-B3 ABI probe (`src/opus_p3_lb3_abi.cu`) was compiled with `-DGMX5X_EWALD` against both coupling headers. `a9ffd728` and `neon_coupling_kernels_v72b2.cuh` report identical layouts (64/64 lines; `.work/opus/c04/abi_ewald_a9ffd728_eq_v72b2.txt`).
  - `RawEnergySample` is 1,112 B with EWALD (1,104 B without): `coulRecip` adds 8 B.
  - `lambda` sits at offset 1,072.
  - V72B2 can therefore be layered on C04 later without an ABI change.
- **V72D-slim** conflicts with C03 in `astra_md_gpu.cu` (3 extra regions) and adds an approximate intrinsic in its coupling header. It is a separate future merge (route b); C04 does not include it.

### 1.7 Offline compile evidence (C04-A0)

`src/opus_c04_a0_check.sh` does three things:
1. Extracts all 35 new files of V71.3 and adds the four headers, checking every input and installed file against its pinned SHA-256.
2. Compiles `astra_md_gpu.cu` and `astra_device_list.cu` exactly as V71.3's custom command does, adding `-Xcompiler -Werror -Xptxas=-v`.
3. Fails on any compile error, any warning, or any Ewald entry with stack or spills. Other entries with stack or spills are listed as INFO.

CUDA 11.4 locally, so sm_89 and sm_90 can be checked only on the VM.

| Arch | Unit | RF build | EWALD build |
|---|---|---|---|
| sm_86 | `astra_md_gpu` | 182 entries, 0 warnings, 0 stack/spill | 208 entries (26 Ewald), 0 warnings, 0 stack/spill |
| sm_86 | `astra_device_list` | 34, clean | 34, clean |
| sm_80 | `astra_md_gpu` | 182; INFO: one `fusedLeapFrogZeroFAndCoupleFloat4Kernel` instantiation 8 B stack, 12 B spill stores, 0 loads | 208 (26 Ewald, all clean); the same INFO |
| sm_80 | `astra_device_list` | 34; INFO: `cub::DeviceRadixSortDownsweepKernel<Policy800>` 32/32/32 B | the same |

The two sm_80 INFO entries are V71.3 or CUB code, identical in the RF and EWALD builds. ASTRA's sm_89 build on CUDA 12.8 for L-B3 likewise showed one frozen V71.3 update instantiation with 8 B stack and 8/8 B spills (`results/opus_p3/lb3_B_g4_nvcc.log`), so this is pre-existing V71.3 behaviour. Check it in the sm_80 timing run (§6.3).

**sm_86 Ewald kernel resources** (EWALD build; `.work/opus/c04/c04a0_ptxas_ewald_sm86.txt`):

| Kernel | Registers | Static smem (B) |
|---|---|---|
| `ewaldRealSpaceKernel` ×5 | 38–64 | 3,584 |
| `ewaldExclusionsCsrKernel` ×5 | 50–63 | 0 |
| `recipStructurePartialKernel<8/16/32>` | 47 / 72 / 119 | 21,328 / 25,488 / 33,808 |
| `recipForceKernel<8/16/32>` | 46 / 64 / 96 | 1,552 |
| `recipReduceKernel` | 39–40 | 32–160 |
| `finalizeSparseEwaldEnergyKernel` | 22 | 0 |
| `gatherChargedFromOrigSlotsKernel` | 28–30 | 32 |
| `scatterAndZeroChargedForcesKernel` | 14 | 0 |
| `remapChargedSlotsKernel` | 10 | 0 |

**RF identity (gate G-RF-ID).** With EWALD off, `nvcc -E -Xcompiler -P` gives byte-identical output for both units with and without the four headers: `astra_md_gpu` `3127896ff2a1274b…` (64,138 lines) and `astra_device_list` `8ab20375d4361fb3…` (76,188 lines). So C04 built without EWALD is V71.3 for both CUDA units. On the VM, ASTRA repeats this check on `md.cpp` with the full GROMACS tree, which needs the GROMACS headers I do not have locally.

---

## 2. Porting V71.3's boundary and operational fixes into the Ewald path

### 2.1 Subcell 1-ulp clamp and cellDimension margin

- **The defect and its fix.**
  - C03's `astra_device_list.cu` (`5889853c`, V70) keys subcells with `min(__float2int_rd((t − floorf(t))·32n), 32n − 1)`, so t = x·fl(1/L) = 1.0 lands in cell 0.
  - It also computes `cellDimension` without a margin.
  - V71.3 (`91381a8c`) chooses the image from the stored coordinate, clamps the key to the last cell, and reserves `max(1e-4 nm, L·2⁻¹⁹)`.
  - All other list sources are identical in C03 and V71.3 (`astra_uniform.cuh` `4eabb031`, `astra_search4.cuh` `1602d0bb`).
- **The fix applies to the LJ list, and C04 inherits it.**
  - The published erratum (`FINAL_REPORT_SYSC.md`) stands: only `uniformStrips` (N ≥ 32,768, two cells per rlist) with box edges in [6.2483, 8), [12.4966, 16) or [24.9933, 32) nm is exposed.
  - System C stayed between 21.986 and 22.014 nm.
  - **Why it matters for C04:** the largest admissible charged systems sit in the exposed band. N ≤ 131,072 at Martini density gives L ≈ 25 nm.
- **The Ewald path has no seam hazard of its own:**
  - it uses no spatial binning, only all pairs on the charged subset;
  - `coordToU32` (`neon_sparse_ewald.cuh:134`) wraps in FP64, has an explicit `if (s >= 1.0) s -= 1.0`, and casts through `uint64_t` with a 32-bit mask, so it cannot overflow;
  - minimum-image differences are exact int32 differences, so they are exactly antisymmetric.

  A coordinate at the edge maps to 0 or to 2³²−1, a continuous 1-ulp position difference with no discrete decision attached.

### 2.2 Ghost span at N = 90,483

- **Current state.**
  - Under EWALD, V71.3 keeps the fixed `kPad = 16384` (`astra_md_gpu.cu:92`), and dynamic sizing is skipped (`#if defined(GMX5X_SHORT_PRUNE) && !defined(GMX5X_EWALD) ghostSpan=padFor(n)`, line 463).
  - `padFor(90,483) = 24,576` would apply to an RF system of the same size.
  - C03 validated 16,384 on SURF762 with 0 list errors.
  - The span is a storage size for the i16 offset mirror, not an interaction range. Producers reject unrepresentable offsets, and the host aborts the epoch, so too small a span fails closed.
- **Recommendation (C04-B):** drop `&& !defined(GMX5X_EWALD)` from line 463. Larger charged systems (110k < N ≤ 131,072, span 32,760) then get the span V71.3 uses for RF.
- **Gate:** an SURF762 A/B run, span 16,384 vs 24,576, with:
  - 0 `DeltaOverflow` in both;
  - step-0 forces and 25k-step energies within the GPU-vs-GPU repeat floor (FP32 atomics make bitwise comparison impossible);
  - timing within noise.

### 2.3 Output safety, the zero-truncation guard and refusal reasons

V71.3 has two layers of protection:
- **Preflight** (`astra_md_preflight.inc`, before `init_mdoutf`) imports and checks the topology, the schedule, the bonded plan and the restart history. With EWALD it also runs `compactCharges`, which refuses |Σq| ≥ 1e-5 and the empty set. Every refusal reads `GMX5X_START_REFUSED before init_mdoutf: …`.
- **PendingOutputs** (`astra_pending_output.hpp`, `gmxfio.cpp`, `handlerestart.cpp`) stages log, EDR and XTC changes. Truncation and commit happen only in `acceptOutputs()`, after the first native epoch completes (`astra_md_entry.inc`).

So a plan refusal or a first-epoch guard trip leaves existing outputs byte-identical. That fixes C03's `-append` defect (`md.edr` truncated from 1,680 to 1,140 B, `md.log` rewritten, before the exit).

**Recommended C04 additions:**
- **Return plan reasons.** `createSparseEwaldPlan` returns `nullptr` and prints the 368b99a6 reason to stderr only; `need(electroPlan!=nullptr, "Failed to allocate sparse electrostatics plan")` hides the reason in `md.log`. Return a reason code and put it in the exception text.
- **Optional host dry plan.** `gmx5x::ewaldPreflight(host, box, &reason)`, exported from the CUDA unit, would run the host-side part of `chooseRecipParams`/`buildRecipKSet`. Static plan refusals would then be reported before `init_mdoutf` too.

  Only device-side failures would remain after `init_mdoutf`: `recip_plan_cuda_error`, `device_alloc_or_sync_failed`, and first-epoch guards.

### 2.4 Any-point `-cpi` resume: audit of the Ewald state

V71.3 resumes from any step with `-append` or `-noappend`:
- off-`nstenergy` `-maxh` stops;
- mid-`nstlist` checkpoints, via a lead-in that realigns to the list grid (`GMX5X_ALIGN_PREFIX`);
- signal polling once per epoch.

The Ewald path adds no host synchronization. Its failure bits travel in the same epoch status word, and it is list-independent: its sums run over compact charge indices in original atom order, so only the final force scatter depends on slots.

| Ewald state | Fresh start | After `-cpi` | Same? | Action |
|---|---|---|---|---|
| Charges q, compact order, `sumQ2` | TPR topology (`q_A ≠ 0`) | Same TPR | Yes | Log a digest in `GMX5X_EWALD active` |
| Charged-exclusion CSR | Topology exclusions between charged atoms (symmetry checked) | Same | Yes | Add `nExcl` and a digest to the log line |
| Charged slot map `dSlotOfCharged` | Re-gathered when `f.bNS \|\| f.isFirstStep \|\| !slotsPopulated`; never latched during graph capture | Re-gathered at the first step of the resumed run, including the lead-in | Derived | None |
| `epsfac`, β_stock, rcStock, shift | `fr->ic`, built from the TPR (ewald-rtol 1e-5, rcoulomb 1.1, PotShift) | Same; PME tuning never runs in the native loop | Yes | Refuse `-tunepme` (L5) |
| α, rcElec, mMax, integer k-set | `chooseRecipParams`/`buildRecipKSet` on `h.box` at engine setup | Checkpoint box | **No** (L6). The k-set is L-invariant for cubic boxes, but α and rcElec move with L | Anchor to the TPR box (§2.5) |
| Live k-vectors m = n/L | Live box, every step | Live box | Yes, by construction | None |
| Guard envelope: shrink 0.5·L_min ≤ rcElec; growth L > 1.03·L_setup | Setup box | Checkpoint box (re-centred) | **No** | Anchor to the TPR box |
| Box | Microstate | Checkpoint (exact float) | Yes | None; C03 measured a 1.8e-13 nm stock→C03 seam |
| Scratch energies [0..5], `coulRecip` | Zeroed at plan creation, then after each finalize | New plan | Yes | Keep the zero-on-create assert |
| Env tunables: `GMX5X_EWALD_SPLITJ` (default 4; C03 used 16), `_RECIP_SPLIT` (4), `_GATHER_BLOCK` (64), `_GATHER_REMAP_ALL` | Environment | Environment | Not enforced | Print them in `GMX5X_PLAN`. The restart harness asserts equality; they change only summation order |
| Energy-history sums for `Coul. recip.` | `enerd->term[CoulombReciprocalSpace] = coulRecip` in the replay | Stock checkpoint energy history | Yes | Gate: appended EDR continuity of `Coul. recip.` averages |

### 2.5 Plan anchoring (L6)

- **What happens now.** `createSparseEwaldPlan(electro, h.box.data(), stream)` uses the host system's box. After `-cpi`, that is the checkpoint box.
- **Effect: only reproducibility, not correctness.**
  - In the FP64 fixture (`opus_c04_exclsplit.py`), re-planning from a box 0.2 % larger changes the total by 7.3e-6 kJ/mol (|E| = 85.1) and forces by at most 7.9e-6 kJ/mol/nm. At 1 %, the changes are 4.2e-5 and 1.8e-4.
  - The C03 step-0 force limit is 0.010 kJ/mol/nm.
- **However, a segmented run then depends on where it was cut.** α changes at every restart, and the growth and shrink guards re-centre on the latest checkpoint box.
- **Recommendation:**
  - Read the TPR box once in the native entry (the `-s` file; `read_tpx` with null x and v) and plan from it in every segment.
  - Log `GMX5X_PLAN source=tpr` with α, rcElec and numK to 17 digits. The line is then identical in every segment.
- **Trade-off:**
  - A run whose box drifts more than +3 % or −10 % from the TPR box now trips the guard instead of following the box.
  - For equilibrated NPT this does not arise: System C stayed within ±0.07 %.
  - The refusal message tells the user to rebuild the TPR from the current state.
- **Fallback**, if ASTRA prefers no TPR read:
  - keep re-planning, log both plans;
  - let the restart harness require an identical integer k-set and |Δα|/α ≤ 1e-3.

### 2.6 `Lamb-*` reporting

C04 inherits the fix through V71.3's `neon_coupling_kernels.cuh` (`a9ffd728`) and `neon_energy_replay.hpp` (`d68febc3`), both identical to the repo files. EWALD adds only `coulRecip` to the replay.

**Gate (C04-A smoke):** at every energy frame, `Lamb-System` equals the λ actually applied. Reconstruct it from the replay, as in V71.3's RF gate.

### 2.7 `nstlist = 20` readiness

The Ewald path does not depend on `nstlist`. Its only per-list work is the slot re-gather, one M-thread kernel per list build: +1 launch every 20 steps instead of every 50. The preserve-20 pattern and the default of 50 are V71.3 schedule logic and apply unchanged.

System C's immutable `.mdp` has `nstlist = 50`, so this matters only for future PME fixtures.

### 2.8 `-tunepme` (L5)

- **Current behaviour.**
  - Preflight checks one PP rank, no domain decomposition, `!useGpuPme`, `!useGpuUpdate`, no MTS, `-confout`, and XTC. It does not check `mdrunOptions_.tunePme`.
  - In the native path, PME tuning never runs, because the stock loop is bypassed. The split therefore always uses the TPR's β and rc. A user who leaves the stock default `-tunepme` on would silently not get tuning.
- **Recommendation:** under EWALD, refuse in preflight: `checkNative(!usingPme(ir->coulombtype) || !mdrunOptions_.tunePme, "native sparse Ewald requires -notunepme")`. ASTRA should confirm the field name at `05a553da8a`. This matches the C03 contract (`-pme cpu -notunepme -update cpu`).
- **Reporting note.** Stock tuned runs report `Coulomb (SR)` and `Coul. recip.` at the tuned split (rc 1.575 nm, 128³ in the timed suite). Compare the split only against the FP64 stock-SR emulation or archived `-notunepme` stock energies; `Coul_tot` comparisons are unaffected.

---

## 3. Charged exclusions (`nrexcl ≥ 1`): end-to-end

### 3.1 Definitions

Notation: kqq = epsfac·q_i·q_j; sh = erfc(β·rcStock)/rcStock; self(γ) = epsfac·γ/√π·Σq².

**Stock** (CUDA nbnxm, as in the oracle docstring; re-checked against GROMACS's `nbnxm_cuda_kernel.cuh`). A pair is processed only if `r2 < rcoulomb_sq`:
- `E_el += qi·qj·(inv_r·(int_bit − erf(β r)) − int_bit·sh)`;
- the force term carries `int_bit·inv_r³` plus the Ewald correction.

This gives:
- **non-excluded pairs, r < rc:** kqq·(erfc(βr)/r − sh);
- **excluded pairs, r < rc:** −kqq·erf(βr)/r, with no shift;
- **excluded pairs, r ≥ rc:** nothing. The reciprocal sum still contains their erf(βr)/r, so stock treats them as nearly unexcluded;
- **self term:** −self(β), on the diagonal.

`Coul. recip.` is the mesh sum (plus the net-charge term, 0 here).

**C03** (`neon_sparse_ewald.cuh`): real space at lines 627–707, exclusion kernels at 828–838 and 931–941, finalize.

| Slot | Content |
|---|---|
| [0] | Σ over **all** pairs, excluded included, with r < rcElec: kqq·erfc(αr)/r |
| [1] | Σ over excluded pairs: kqq/r if r < rcElec, else kqq·erf(αr)/r |
| [2] | Pairs with r < rcElec **and** r < rcStock, minus excluded pairs with r < rcStock: kqq·erfc(βr)/r |
| [3] | Reciprocal sum (α) |
| [4] | The same pair sets as [2]: kqq·sh |
| [5] | Σ over **all** excluded pairs (no r test): kqq·erf(βr)/r |

The finalize step computes:
- eTot = [0] + [3] − self(α) − [1];
- `Coulomb (SR)` = [2] − [4] − (self(β) + [5]);
- `Coul. recip.` = eTot − ([2] − self(β) − [5]).

Hence SR + recip = eTot − [4].

**Forces and virial:**
- excluded pairs lose exactly 1/r (or erf(αr)/r beyond rcElec), in double;
- the real-space virial is −¼·d⊗F per ordered pair;
- the exclusion virial is +½·d·f_sub·d;
- both are symmetric by construction.

### 3.2 FP64 verification

`src/opus_c04_exclsplit.py` re-implements the six slots in FP64 and compares them with the locked oracle (`Sys.real_space`, `excl_erf`, `recip`, `total`) and with the stock SR definition.

**Fixture:**
- cubic box, L = 4.2 nm;
- six +1/−1 and three +1/+1 dimers (bond 0.47 nm; the nrexcl = 1 pairs);
- four +1/−1/+1 trimers (120°; nrexcl = 2 adds the 1-3 pair at 0.81 nm);
- ten −1 ions;
- M = 40, Σq = 0, 21 excluded pairs.

**Settings:** epsilon-r 15, β = 2.839466572 nm⁻¹ (float `calc_ewaldcoeff_q`, rc 1.1, rtol 1e-5), α = 1.780703 nm⁻¹, rcElec = 1.89 nm, K_half = 1300.

| Check | Result |
|---|---|
| C03 slot algebra total vs oracle exact-exclusion total | \|Δ\| = 2.8e-14 kJ/mol |
| `Coulomb (SR)` + `Coul. recip.` = eTot − [4] | 3.3e-14 |
| C03 `Coulomb (SR)` vs stock, all exclusions inside rcStock | 0.0 |
| **L1:** add one excluded +1/−1 pair at 1.25 nm. C03 SR − stock SR | **+7.409887 kJ/mol = −kqq·erf(βr)/r exactly** (error 1e-9) |
| L1 fix (r < rcStock in slot [5]) | Restores the stock SR exactly (0.0) |
| **L2:** rcElec = 1.0 < rcStock. SR error | +3.11e-4 kJ/mol = −Σ over the 12 pairs with 1.0 ≤ r < 1.1 of kqq·(erfc(βr)/r − sh), exact |
| L6: re-plan from a box 0.2 % larger | \|ΔE\| 7.3e-6 kJ/mol, max \|ΔF\| 7.9e-6 kJ/mol/nm |
| L6: re-plan from a box 1.0 % larger | \|ΔE\| 4.2e-5, max \|ΔF\| 1.8e-4 |

**Conclusion.** C03's total energy, forces and virial implement the exact-exclusion Ewald sum correctly for any nrexcl. Its reported SR/recip split equals stock's whenever every charged excluded pair lies inside rcStock.

### 3.3 Findings on the exclusion path

- **L1. Excluded charged pairs beyond rcStock.**
  - **Effect.**
    - The split differs from stock, as in §3.2.
    - The physics differs too: C03 removes the pair exactly, while stock keeps erf(βr)/r ≈ 1/r for it. That is a stock artifact; GROMACS's CUDA kernel simply never processes such a pair.
  - **When it can happen.**
    - In Martini 3, bonded 1-2 and 1-3 distances stay below about 0.95 nm, so only explicit `[ exclusions ]` or very stretched geometries reach it.
    - SURF762 has 0 charged exclusions.
  - **C04 policy: fail closed.** Fix slot [5], and set a dedicated failure bit when an excluded charged pair has r ≥ rcStock at any step. The exclusion kernels already compute r every step, so the check costs one compare. Stock's behaviour there is not physically meaningful, and C04 cannot match it without copying the artifact.
- **L2. rcElec < rcStock.**
  - The split silently drops the shell between the two radii. The total is unaffected, and forces are correct.
  - **When it can happen:** only if L_min < 2.44 nm (rcElec = 0.45·L_min), already near GROMACS's own minimum box for rc = 1.1.
  - **C04:** the planner refuses `rcElec_below_rcStock`. This is implemented in `opus_c04_envelope.py plan`, as a guard to port.
- **L3. Boundary consistency.** Use the float `r2 < rcS2` test in the exclusion kernels too, so a pair within one ulp of rcStock is added and subtracted consistently. Residual today ≤ 1e-4 kJ/mol.
- **L4. Fractional charges.**
  - `kqq = (ke·q_i)·q_j` is evaluated in float, so for fractional q the two ordered pairs (i, j) and (j, i) can differ by 1 ulp. The result is a rounding-level net force.
  - With System C's integer charges, ke·q is exact and the pair force is exactly antisymmetric.
  - No action; it is covered by the step-0 gate.

### 3.4 Fixtures (built by ASTRA with grompp from the same release; specified here)

All fixtures use SURF762's `prod.mdp` **byte-identical**, so they satisfy the native eligibility pins: dt 0.02, rc 1.1, epsilon-r 15, PME ewald-rtol 1e-5, C-rescale isotropic, one V-rescale group, no constraints.

Further rules:
- Use the SURF762 force-field files and only bead types already in SURF762, so there are at most 16 LJ types. Charges are set per atom in `[ atoms ]`, so existing types can carry +1 or −1.
- Charged beads must not be the water type.
- Bonded types: BONDS, ANGLES, IDIHS only.
- N ≥ 32,768, so the production packed-ghost path is used.
- Σq = 0, made neutral with SURF762's anion type.

| Fixture | nrexcl | Content (in CG water, about 16.5 nm cube, N ≈ 37k) | Charged exclusions | Purpose |
|---|---|---|---|---|
| F1 | 1 | 100 +1/−1 dimers + 50 +1/+1 dimers (bond 0.47 nm), plus 100 anions | 150 pairs at about 0.47 nm | 1-2 exclusions with like and unlike charges |
| F2 | 2 | 100 +1/−1/+1 trimers (bonds 0.47 nm, angle 120°, k 25), plus 100 anions | 300 pairs (1-2) + 100 (1-3, about 0.81 nm) | 1-3 exclusions and angle dynamics |
| F3 | 1 | F1 plus one molecule with an explicit `[ exclusions ]` charged pair held at about 1.25 nm by a stiff 1.25 nm bond | 1 pair beyond rcStock | L1 negative test: C04 must refuse at step 0 with the L1 bit. Also an FP64-only oracle check |

The oracle runs unchanged on each fixture: `python3 -I src/opus_ewald_ref.py --bench <fixture> --gro … --top … --mdp prod.mdp`. It derives nrexcl exclusions over the bond graph plus `[ exclusions ]` from the topology, and gives the exact-exclusion total, forces, virial and the stock-SR emulation.

### 3.5 Gates (pre-registered; limits fixed before any run)

- **G-X0, step 0, per fixture, against the FP64 oracle:**
  - charged-force max_component ≤ 0.010 kJ/mol/nm (C03's limit);
  - `Coulomb (SR)` vs stock-SR emulation within 1e-3 kJ/mol + 1e-6·Σ|terms|;
  - `Coul. recip.` + SR vs the exact total within the same tolerance;
  - pressure tensor vs oracle within 0.01 bar.

  F3 must instead refuse with the L1 reason and leave the files byte-identical.
- **G-X1, 25,000 steps, F1 and F2 (patched only):**
  - no failure bits;
  - **FP64 rescoring:** on the full-precision end configuration, the oracle's exact charged energy minus the stock shift term matches C04's last-frame `Coulomb (SR)` + `Coul. recip.` within the G-X0 tolerance. C03's 20 and 50 ns rescoring was done the same way;
  - conserved-energy drift per atom and ns at most 3× the archived SURF762 value (`sysC_20261217`);
  - `T` and `Pres` means within 3 batch SE of `ref-t` and `ref-p` (descriptive);
  - every excluded charged pair stays below rcStock (the L1 bit never fires);
  - a stock run on the same fixtures would be a stronger reference: **PI-APPROVAL-REQUIRED (NO STOCK MD WITHOUT EXPLICIT PI SIGN-OFF)**.
- **G-X2, restart, F2 and SURF762:**
  - SIGTERM at a random time, so the checkpoint lands off-`nstenergy` and mid-`nstlist`;
  - resume with `-append` and with `-noappend`;
  - V71.3's 18 output-continuity checks;
  - an identical `GMX5X_PLAN` line in every segment (with §2.5);
  - energies at the next 4 energy frames vs the uninterrupted run, within the GPU-vs-GPU repeat floor measured in the same session.
- **G-X3, refusals:** the §6 matrix rows for net charge, L1 and M_max.

---

## 4. The C03 50 ns watch items

### 4.1 Code audit: net force, momentum and virial symmetry

| Component | Net force | Virial |
|---|---|---|
| Real space (all M×M ordered pairs) | Each pair force is exactly antisymmetric: int32 minimum image, `fmaf` r² symmetric in i and j, the same erfcx polynomial, and kqq exact for integer charges (L4). The two halves accumulate in different float orders; the splitJ partials go through `atomicAdd` per i. Net force is pure rounding. | −¼·d⊗F per ordered pair, symmetric |
| Exclusion CSR | Double precision, one thread per pair, applied with equal and opposite sign | ½·d·f_sub·d, symmetric |
| Reciprocal sum | Σ_j F_j ∝ Σ_k G_k·m_k·Im(S*·S′), where S′ is the same structure factor summed in another order. Im(S*·S′) is about ε·\|S\|², so the net is rounding-level (C03 sums in float) | Σ_k E_k·(δ − 2(1/m² + π²/α²)·m⊗m), symmetric |
| Stop-CM | Removes the whole-system COM velocity every 100 steps: \|v_cm\| = 3.1e-9 nm/ps at step 100 | — |
| Energy and virial reductions | Double `atomicAdd` into scratch slots; order-dependent only at 1e-16 relative | Full 6 components on energy and pressure steps; trace-only on other virial steps (isotropic) |

Stock PME does not conserve momentum on the mesh, so its net-force noise is larger than C03's, but it decorrelates within a few steps.

### 4.2 NONWATER COM diffusion

**Observed:** collective D is 0.0218 / 0.0230 / 0.0231 nm²/ns for C03, against stock 0.0118 ± 0.0039 (range 0.0064–0.0174). The arms are disjoint in the first 20 ns, and identical at 0.2 ns lag (MSD 0.019–0.023 nm² in every run).

**What the Ewald path could contribute** (`src/opus_c04_envelope.py watch`):
- Every charged site is in NONWATER, since Martini W is neutral. The electrostatic force on NONWATER therefore equals the net electrostatic force, which §4.1 bounds at rounding level.
- The **step-0 hard bound** is 1,156 × 0.001103 = 1.28 kJ/mol/nm. It takes C03's per-atom max_component error and assumes every error is aligned; a random-sign estimate is about 0.04.
- With friction γ = kT/D_stock = 2.11×10⁵ kJ·mol⁻¹·ps·nm⁻², raising D by 0.0108 nm²/ns over the 1–10 ns fit would need any one of:
  - a **constant bias of 16.2 kJ/mol/nm** (drift 7.7e-5 nm/ps), 13× the hard bound;
  - **white per-step noise** with σ ≈ 6.9×10³ kJ/mol/nm per axis;
  - **1 ps-correlated noise** with σ ≈ 6.9×10² kJ/mol/nm.
- Any fast noise would also raise the 0.2 ns MSD, which is the same in both arms.

**Conclusion.**
- The Ewald path cannot produce the excess. An engine cause would have to sit in code shared with the RF engine (LJ, update, coupling, COM removal), which the RF cohorts can test separately.
- The likeliest explanation is correlated replicates: one start and one seed shared by every run, plus a slow collective mode. Only independent starts can decide it.

### 4.3 Pres-XY SD

**Observed:** the SD of Pres-XY is 7.99 / 7.94 bar in C03 r2 and r3, against stock 8.36 ± 0.10 (z_ens −3.5 / −3.9). It appears in one component only: XZ, YZ and C03 r1's XY are within the stock spread. One stock 20 ns run (tuned) also gave 7.99.

**Bounds:**
- **Sampling.** The SD is computed from 2,500 `nstcalcenergy` samples per 50 ns (exact EDR sums), so its standard error is 8.36/√5000 = 0.118 bar. That matches the stock spread, 0.10.
- **Step-0 tensor.** It matches FP64 to 8.2e-4 bar, about 10⁻⁴ of the SD.
- **Symmetry.**
  - C03's tensor is symmetric by construction: its restart-seam jumps in Vir-XY and Vir-YX are equal (0.000488 kJ/mol).
  - Stock's single-sum virial is slightly asymmetric: its seam jumps are −0.016 and 0.078 kJ/mol. A 0.094 kJ/mol difference converts to 2/V × 16.6 × 0.094 ≈ 3e-4 bar (V ≈ 10,650 nm³), far too small to move an 8.4 bar SD.

**Conclusion:** no mechanism in the code. Between-start configurational variance (micelle arrangement changes the shear response) is the likely cause, and correlated replicates underestimate it.

### 4.4 Pre-registered protocol

Fix this before any data are produced. No threshold is relaxed afterwards. Under the PI's standing rule, the default design D1 runs **no stock MD**. The stronger paired design D2 needs stock arms and is listed separately as **PI-APPROVAL-REQUIRED (NO STOCK MD WITHOUT EXPLICIT PI SIGN-OFF)**.

**Default design D1 (patched only).**
- **Question:** is the C03 excess tied to the one shared start (`prod.gro`, with the ld-seed 810456 stream starting at step 0), or does it survive independent starts?
- **Starts:** one patched generator run (C04-A, or frozen C03 if C04-A is not yet accepted) from `prod.gro` with the unchanged `.mdp`. Checkpoints at steps k·1,250,000 (k = 1…10), i.e. every 25 ns on the `nstenergy` grid. Frozen C03 can resume these with `-noappend`.
- **Runs:** each start is resumed for 50 ns with the same patched engine (`-nsteps` override only).
  - V-rescale's noise is a counter-based stream keyed on (seed, step), so different start steps give independent streams.
  - The `.mdp`, including the seed, stays byte-identical.
- **Reference:**
  - archived stock controls `sysC_20261217`: 5 × 50 ns from `prod.gro`; COM D 0.0118 ± 0.0039 (range 0.0064–0.0174); SD(Pres-XY) 8.36 ± 0.10 bar;
  - the archived shared-start C03 runs (3 × 50 ns).

**Primary endpoints, per run:**
- **P1:** collective NONWATER COM apparent D, from an MSD fit over 1–10 ns lags (the §1E code in the gap inventory, unchanged).
- **P2:** SD of Pres-XY from the exact EDR sums, the flagged statistic itself. A symmetrized (P_xy + P_yx)/2 SD would need the cross moment, which the EDR sums do not store; C03's tensor is symmetric anyway.

**Secondary endpoints** (descriptive):
- the mean SD over the six off-diagonal entries;
- the SDs of XZ and YZ;
- lab-frame and relative D for CL⁻ and surfactant COM;
- the subset-COM MSD at 0.2 ns;
- for comparison, the same endpoints for the 3 archived shared-start C03 runs.

**Tests.**
- **Difference:** the 10 values against the archived stock mean (0.0118 for P1, 8.36 bar for P2), by exact two-sided one-sample Wilcoxon signed-rank test (minimum p = 0.002 at n = 10), Holm across P1 and P2 at family α = 0.05. Report the Hodges–Lehmann estimate with its 95 % CI.
- **Equivalence:** the 90 % CI of the mean lies inside ±0.006 nm²/ns for P1 (50 % of the stock mean D) and ±0.25 bar for P2 (3 %).

The reference means carry their own uncertainty (SE 0.0017 and 0.045). The tests treat them as fixed, and the margins are set wide enough to absorb that.

**Decision rule:**
- Both equivalence tests pass → **start artefact**: no engine effect at these margins. The watch items close, descriptively, since the reference shares one start.
- Holm-significant on either endpoint → **excess persists from independent starts**. Escalate to the PI and request D2.
- Otherwise → **inconclusive**, reported as such.

There is no sequential extension unless an α-spending rule is fixed beforehand.

**Power** (one-sample, `opus_c04_envelope.n_paired` with a fixed reference; σ is the assumed SD between independent starts):

| Endpoint | n needed |
|---|---|
| P1, shift +0.0108, σ 0.006 | 6 |
| P1, half the shift | 15 |
| P1 equivalence, ±0.006 | 10 |
| P2, shift 0.27 bar, σ 0.12 | 5 (8 if σ = 0.20) |
| P2 equivalence, ±0.25 bar | 4 (7 if σ = 0.20) |

So **n = 10**.

**Cost (patched only):** generator 250 ns at 26,355 ns/day = 0.23 h; 10 × 50 ns = 0.46 h; startup ≈ 0.5 h. Total **≈ 1.2 GPU-h ≈ $0.35** at about $0.30/h (RTX 4070 Ti SUPER class).

**Optional design D2: paired stock arms. PI-APPROVAL-REQUIRED (NO STOCK MD WITHOUT EXPLICIT PI SIGN-OFF).**
- **What it adds:** stock resumes the same 10 D1 starts for 50 ns each (`-notunepme`, so the split is comparable). Stock reads C03 and C04 checkpoints, which was validated for C03.
  - Each start then has a stock arm and a patched arm sharing its microstate and RNG stream.
  - That removes the between-start variance from the comparison.
- **Tests:**
  - within-pair differences, by exact Wilcoxon signed-rank test, Holm across P1 and P2;
  - paired TOST with the same margins.
- **Pairs needed:** P1, 9 (6 if the within-pair correlation is 0.5); P2, 5–7; P2 TOST, 6 (13 if σ = 0.20).
- **Incremental cost:** 10 × 50 ns of stock = 2.9 h, **≈ $1.0**.

---

## 5. General charged PME Martini 3 envelope

### 5.1 Planner, limits and memory

`src/opus_c04_envelope.py` ports C03's planner (`plan`, `systemc`, `envelope`) and reproduces C03's System C plan exactly from the float32 TPR box (21.99803 nm stored as 21.9980297…):

| Plan quantity | Value |
|---|---|
| α | 0.339982823579 nm⁻¹ |
| rcElec | 9.899113 nm |
| mMax | 0.388981 nm⁻¹ |
| K_valid / numK | 1,300 / 1,309 |
| nzMax | 8 |
| Columns / pairs / tiles | 117 / 713 / 12 |
| K3 shared memory | 12,344 B |
| Shrink guard trips at | L_min < 19.798 nm (0.9 × L_setup) |
| Growth guard trips at | L > 1.03 × L_setup |

- **Box shape.**
  - At fixed tolerance and rc fraction, α·L is constant, so **every cubic box gets the same k-set** (numK 1,309 for L = 18, 20, 22, 25). The tolerance alone sets it: K_half = 682 / 1,300 / 2,192 at 1e-5 / 1e-6 / 1e-7.
  - Aspect limits at 1e-6, from bisection on the ported planner:

    | Shape | Limit | Refusal reason |
    |---|---|---|
    | x elongated | ≤ 3.988 × | `shared_memory_exceeds_48KiB`: numK about 5,260 at the limit |
    | z elongated | ≤ 3.857 × | `nz_exceeds_32_aspect_limit` |
    | Slab (x = y) | ≤ 2.000 × z | `shared_memory_exceeds_48KiB` |

- **Memory** is O(M + numK) on the device. Charges and positions take 16·M B, the slot map 4·M B, and the structure-factor partials scale with numK × reduction blocks. There is no O(M²) storage: real space streams pairs. **M is bounded by compute, not memory.**
- **`kMaxListAtoms` = 131,072** (1<<17), confirmed in the **preprocessed** C04-A0 `astra_md_gpu.cu` for both the RF and EWALD builds, and by a host probe. `GMX5X_LIST_V70` reaches the V9 branch.
- **Net charge.** `compactCharges` refuses |Σq| ≥ 1e-5 and the empty charge set. C04 keeps this exactly, with no relaxation for non-neutral systems.

### 5.2 Cost model and crossover M\*

Calibrated on the C03 Nsight trace (SURF762, splitJ 16). The sparse step costs t_E(M) = 4.20 + 14.07·x + 11.84·x² µs, with x = M/1156:
- reciprocal: 4.20 + 9.60·x;
- gather: 4.47·x;
- real space: 11.84·x².

This gives 30.11 µs at M = 1,156.

Step time T(M) = 65.566 + t_E(M) − t_E(1156) µs. For M > 1,156 this is conservative: the extra sparse work is assumed fully exposed, because at 1,156 the sparse work (30.1 µs) already exceeds the LJ kernel it overlaps (26.4 µs). For M < 1,156 it is optimistic, because the LJ-bound floor is ignored.

| M | Sparse (µs) | Step (µs) | Speed-up vs locked stock (416.584 µs) |
|---:|---:|---:|---:|
| 400 | 10.48 | 45.94 | ≤ 9.07× |
| 800 | 19.60 | 55.06 | ≤ 7.57× |
| 1,156 | 30.11 | 65.57 | 6.35× (measured) |
| 1,500 | 42.39 | 77.85 | 5.35× |
| 2,000 | 63.98 | 99.44 | 4.19× |
| 3,000 | 120.45 | 155.91 | 2.67× |
| 4,000 | 194.65 | 230.11 | 1.81× |
| 6,000 | 396.22 | 431.68 | 0.97× |

**Thresholds** (N ≈ 90k systems, this GPU class):

| Threshold | M |
|---|---|
| 5× vs locked stock | ≈ 1,637 |
| M\*: sparse kernels cost as much as stock's PME kernels (217.06 µs) | ≈ 4,262 |
| Whole-step parity with stock | ≈ 5,871 |

**Policy.**
- Refuse M > **M_max = 4,096**, with the reason `charged_sites_exceed_M_max_use_stock`. Above it the path is a slowdown risk, not a correctness risk.
- Raise M_max only after a patched timing gate on a fixture with M between 2,000 and 4,000, checked against this model. A stock comparison on that fixture is **PI-APPROVAL-REQUIRED**.
- Above about 1,500 charges, the lever is a charged-subset cell list. It cuts real-space pairs by 0.38 at rc fraction 0.45 (`notes/opus_sysC_ewald_design.md` §6). That is C05 scope.

### 5.3 What C04 accepts and refuses

**Accepted** (all existing pins kept):
- neutral Martini 3 systems, N ≤ 131,072, M ≤ 4,096;
- orthorhombic, isotropic C-rescale, one V-rescale group, dt 0.02;
- rvdw = rcoulomb = 1.1 with PotShift;
- PME with ewald-geometry 3d, epsilon-surface 0, pme-order 4, ewald-rtol 1e-5 (checked in `importSystem`);
- any epsilon-r;
- BONDS, ANGLES and IDIHS;
- at most 16 LJ types;
- charged types distinct from the water type.

**Refused** (fail-closed; the stage is in brackets):

| What | Stage and reason |
|---|---|
| \|Σq\| ≥ 1e-5 or no charges | Preflight `compactCharges` |
| PDIHS and any other bonded type outside BONDS/ANGLES/IDIHS | Preflight `bondedPlanRefusal` |
| LINCS or constraints, VSITEN and other virtual sites | Preflight: the isotropic schedule requires no constraints; virtual sites need the constrained schedule |
| Semiisotropic coupling | Preflight: `!a && PME` |
| Multiple temperature-coupling groups | Preflight: `ngtc == 1` |
| Triclinic boxes | `importSystem`: "Need a finite, orthorhombic periodic box" |
| `ntmpi > 1`, domain decomposition, multisim, `-pme gpu`, `-update gpu`, MTS | Preflight |
| `-tunepme` | Preflight, new (L5) |
| Free energy, pull, AWH, rotation, swap, simulated tempering, expanded ensemble, dispersion correction | Preflight |
| Intermolecular interactions | `importSystem` |
| Non-default PME conventions | `importSystem` |
| N > 131,072 | Preflight |
| M > 4,096 | Plan, new |
| rcElec < rcStock | Plan, new (L2) |
| nz > 32, K3 shared memory > 48 KiB, empty k-set | Plan (368b99a6 reasons) |
| An excluded charged pair with r ≥ rcStock | Device bit, new (L1) |
| Box growth > 3 % or shrink below 0.9 × L_setup | Device bits, split in C04 (L7) |
| Non-finite values | Device bit 2, plus the host `isfinite` check on `coulRecip` |

---

## 6. Negative-guard matrix and multi-architecture plan

### 6.1 Guard matrix

Each row is a single isolated trigger on SURF762 unless a fixture is named, with all other inputs unchanged.

"Stage" is where the refusal must happen:
- "pre" = preflight, before `init_mdoutf`;
- "E1" = during the first native epoch, before `acceptOutputs()`.

Every negative test sets `GMX5X_NATIVE=1` and must exit before the first MD step. No test may fall back to stock MD.

The **file check** applies to every row: on a fresh run no output file is created beyond stock's startup log. On a restart, the existing `md.edr`, `md.log` and `md.xtc` must keep their SHA-256 and size exactly.

| # | Trigger (isolated) | How | Stage | Expected message or bit |
|---|---|---|---|---|
| G1 | Box growth | `GMX5X_GUARD_TEST` build with `GMX5X_EWALD_TEST_MARGIN=1e-4` | E1 | `growth` bit (new) |
| G2 | Box shrink | Test build, `GMX5X_EWALD_TEST_RCFRAC=0.4999`, so rcElec ≈ 0.5·L and normal fluctuations trip it | E1 | `shrink` bit (new) |
| G3 | Non-finite | Fixture: two non-excluded charges at identical coordinates (r = 0) | E1 | Bit 2 / `Nonfinite reciprocal energy` |
| G4 | Non-zero net charge | SURF762 with one CL⁻ removed from `.gro`/`.top` (grompp `-maxwarn 1`) | pre | `compactCharges` net-charge refusal |
| G5 | M over the cap | Test build, `GMX5X_EWALD_TEST_MMAX=1000` (production cap 4,096) | pre (dry plan) or plan | `charged_sites_exceed_M_max` |
| G6 | Exclusion beyond rcStock | Fixture F3 | E1 | L1 bit (new) |
| G7 | `ntmpi > 1` | `-ntmpi 2 -update cpu -pme cpu -notunepme` | pre | "one CUDA PP rank, CPU update, …" |
| G8 | `-update gpu` | `-ntmpi 1 -update gpu` | pre | Same message, separate run |
| G9 | `-pme gpu` | `-pme gpu -update cpu` | pre | Same message |
| G10 | `-tunepme` | Contract flags with `-tunepme` | pre | New L5 message |
| G11 | Refused restart with `-append` | Restart with G10's flags and `-append` | pre | `GMX5X_START_REFUSED`; files byte-identical |
| G12 | Guard trip on the first epoch after `-append` | G1 test build, resumed with `-append` | E1 | Growth bit; files byte-identical (PendingOutputs) |
| G13 | `-cpi` names a missing checkpoint (stock would silently start fresh) | `-cpi absent.cpt` | pre | `GMX5X_RESTART_REFUSED missing -cpi input. Omit -cpi for a new run.` |
| G14 | Build mismatch | Test build with the host define removed | pre | New handshake message |
| P1 | Off-boundary `-cpi` (positive; was refused in C03) | SIGTERM mid-`nstlist`, off-`nstenergy`, then `-append` | — | Accepted; G-X2 continuity |
| P2 | Archived stock checkpoint → C04 (positive) | Resume an archived `sysC_20261217` stock checkpoint with C04 at its own step; no stock MD | — | Accepted; seam within the C03 envelope. The reverse, C04 → stock, needs a stock MD run: **PI-APPROVAL-REQUIRED** |

### 6.2 Test-only hooks

The test hooks are compiled only with `-DGMX5X_GUARD_TEST`. A production build ignores the variables and logs nothing about them:
- `GMX5X_EWALD_TEST_MARGIN`
- `GMX5X_EWALD_TEST_RCFRAC`
- `GMX5X_EWALD_TEST_MMAX`

The production build must contain no reference to them; the lint `strings libgromacs | grep GMX5X_EWALD_TEST` must find nothing. This is how G1, G2 and G5 isolate one guard each. C03's 0.932× compressed-box probe could not.

### 6.3 Multi-architecture build, fast-math lint and smoke/timing matrix

**Build.** One configure with `-DGMX_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;90-virtual"`, which V71.3's regex accepts. It needs CUDA ≥ 11.8, the first release with sm_89 and sm_90. Expect the device code to be about 4× larger.

**Lints:**
- `src/opus_c04_patchmap.py scan` on the C04 patch must show:
  - no hard-coded `-arch`;
  - no `-use_fast_math`, `--ftz=true`, `--prec-div=false` or `--prec-sqrt=false`;
  - no added approximate intrinsics beyond the audited ones (C03's `rsqrtf` ×2, `__frcp_rn`, `exp2f`).
- The flags actually used, from `compile_commands.json` or the Ninja log: the custom command contains no fast-math flag, and stock NBNxM keeps its own.
- `cuobjdump -sass` of each architecture: every Ewald kernel present and no Ewald local-memory spill (`STL`).

**Smoke and timing matrix** (patched only):

| Arch (example GPU) | Build + step-0 FP64 oracle gate (`-nsteps 0`) | 25k-step patched smoke vs the archived stock envelope | Timing: C04 vs C03 on the same VM, `-resetstep 20000` | Guard matrix | Cost |
|---|---|---|---|---|---|
| sm_89 (4070 Ti S, L4/L40S) | Yes | Yes | 3 + 3 | Full (§6.1) | in C04-A/B |
| sm_86 (3090/A40) | Yes | Yes | C04 only | G1, G3, G10 | ≈ $0.05 |
| sm_80 (A100) | Yes | Yes | C04 only (check the INFO spills of §1.7) | G1, G3 | ≈ $0.3 |
| sm_90 (H100) | Yes | Yes | 1 + 1 | G1, G3 | ≈ $0.8 |

- **Why "C04 only" on sm_80/sm_86:** C03's frozen CMake builds `-arch=sm_89` (sm_89 SASS plus compute_89 PTX). It therefore runs on sm_89 natively and on sm_90 through PTX JIT, but not on sm_80 or sm_86.
- **Speed-up against stock** is quoted only from the archived locked reference (416.584 µs/step), and only on the same GPU model.
- New stock timings on any architecture, and a formal stock-alternating timing suite, are **PI-APPROVAL-REQUIRED**.

---

## 7. Roadmap with go/no-go gates

All default stages are patched-only (PI standing rule).

| Stage | Work | Owner | Offline or GPU | Gate (go if all pass) | Estimate |
|---|---|---|---|---|---|
| **C04-A0** | Tree, merge maps, compile check, RF identity (this note) | OPUS | Offline, done | Compile clean at sm_86/sm_80; RF preprocessing identical | $0 |
| **C04-A1** | Patch: V71.3 + 4 headers + CMake option + `md.cpp` define + handshake + `-tunepme` refusal + plan-reason return. OPUS reviews the diff with `opus_c04_patchmap.py merge3`/`scan` | ASTRA (wiring), OPUS (review) | Offline | `scan` clean; G-RF-ID on the full tree (EWALD-off `libgromacs` objects for the gmx5x units, and `md.cpp` preprocessed, equal V71.3's) | $0 |
| **C04-A2** | One sm_89 VM session: build C04-A (and frozen C03 for timing), step-0 FP64 oracle gate (`-nsteps 0`), 25k smoke, Lamb check, one off-boundary `-append` restart, C04-A vs C03 timing | ASTRA | GPU (≈ 40 min) | Step-0 max_component ≤ 0.010; smoke inside the archived stock envelope (`sysC_20261217`) and FP64 rescoring passes; Lamb exact; restart continuity; C04-A/C03 ns/day ≥ 0.98, which implies ≥ 6.2× against the archived locked stock reference on that GPU model | ≈ $0.20 |
| **C04-B1** | L1, L2, L3 and L7 fixes; TPR-anchored plan; `padFor` under EWALD; M_max; `GMX5X_GUARD_TEST` hooks. OPUS supplies the FP64 expectations | ASTRA + OPUS | Offline | `opus_c04_exclsplit.py` expectations encoded as unit checks; compile clean; RF identity kept | $0 |
| **C04-B2** | Fixtures F1–F3 (grompp), G-X0–G-X3, the §6.1 guard matrix and the §2.2 A/B, on sm_89, patched only | ASTRA (runs), OPUS (scoring) | GPU (≈ 1.5 h) | Every gate in §3.5 and §6.1 passes; SURF762 unchanged vs C04-A within the repeat floor | ≈ $0.45 |
| **C04-C1** | Cohort D1 (§4.4): 10 independent starts × 50 ns, patched only | ASTRA (runs), OPUS (pre-registration, analysis) | GPU (≈ 1.2 h) | Pre-registered analysis completed and reported, whatever the outcome | ≈ $0.35 |
| **C04-C2** | Multi-architecture patched smoke (§6.3) | ASTRA | GPU | Per-architecture gates | sm_86 ≈ $0.05; sm_80 ≈ $0.3 and sm_90 ≈ $0.8 from the PI budget |
| *Optional* | Cohort D2 stock arms; stock fixture references; C04 → stock resume; stock timings per architecture; the formal stock-alternating 18-trial suite if C04 is to replace C03 as the published PME result | ASTRA | GPU | **PI-APPROVAL-REQUIRED (NO STOCK MD WITHOUT EXPLICIT PI SIGN-OFF)** | D2 ≈ $1.0; others ≈ $0.1–1.5 |

**Budget split.**
- **Track 1 remaining (≈ $3.41 of $5.00):** the default A2 + B2 + C1 ≈ $1.00.
- **PI budget:** sm_80 and sm_90 smoke (≈ $1.1).
- **PI approval:** every stock MD item, whatever its cost.

**Ownership:**
- **OPUS:** design (this note), exclusion/oracle/kernel verification, FP64 expectations, statistical pre-registration and analysis.
- **ASTRA:** patch wiring, mdrun integration, fixture building, VM execution, the smoke/restart/guard harness.
- **NEON:** acceptance, git, and escalation to the PI (budget and stock-run approvals).

**No-go conditions:**
- **A2 fails the oracle or Lamb gate:** stop, and diff the C04-A0 tree against C03 per header. The four headers are byte-identical to C03's, so the cause would be in the integration.
- **B2 fixture gates fail:** C04 ships with charged exclusions refused (nExcl > 0 refused), which keeps SURF762 support.
- **D1 says "persists":** do not release C04 as equivalent. Root-cause it in the shared LJ/update path using the RF cohorts, and ask the PI about D2.

---

## 8. Reproduce (repository root; no GPU)

```sh
python3 -I src/opus_c04_patchmap.py --self-test
python3 -I src/opus_c04_patchmap.py inventory V70=patches/gromacs-05a553da8a-gmx5x-v70-rf.patch \
    C03=patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch V71.3=patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch \
    V72D=patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch
python3 -I src/opus_c04_patchmap.py merge3 --base patches/gromacs-05a553da8a-gmx5x-v70-rf.patch \
    --ours patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch --theirs patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch \
    --out <new dir> --json <new file>
python3 -I src/opus_c04_patchmap.py scan C03=patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch \
    V71.3=patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch
sh src/opus_c04_a0_check.sh <new dir> 86          # and 80; about 10 min each
python3 -I src/opus_c04_envelope.py --self-test   # then: systemc | envelope | cost | watch | power | plan --box X Y Z
python3 -I src/opus_c04_exclsplit.py --report     # FP64 split check; uses src/opus_ewald_ref.py read-only
```

Evidence in `.work/opus/c04/`:
- `patchmap_inventory.txt`
- `merge3_V70_V71.3_C03.{txt,json}`, `merge3_V70_V72D_C03.{txt,json}`, `merge3_V70_C03_V71.3.json`
- `scan_build_flags.txt`
- `c04a0_check_sm86.txt` (with the tree digests) and `c04a0_check_sm80.txt`
- `c04a0_ptxas_ewald_sm86.txt`
- `rf_identity_preprocessed.txt`
- `abi_ewald_a9ffd728_eq_v72b2.txt`
- `envelope_reports.txt`, `exclsplit_report.txt`, `patchmap_selftest.txt`

## 9. File registry and frozen-file verification

SHA-256 values for the new files and evidence are listed in the inbox report that delivers this note, together with the frozen-file check done at delivery. All patches, `src/neon_*`, `src/astra_*`, the locked `src/opus_*` tools and the frozen headers were verified unchanged.
