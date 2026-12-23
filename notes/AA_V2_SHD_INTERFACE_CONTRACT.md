# `AA-V2` `uint32_t` SHD Water-Brick, Adaptive Skin & Force-Engine Interface Contract (v1.0.3)

- **Coordinator:** `NEON-SHD` (`:0.10`) | **Timestamp:** `2026-12-23 02:28 CST` | **Branch:** `aa-v2` (`/home/aaltamimi2/gmx5x-aa`)
- **Producers:** `ATLAS (:0.9)` (`src/aa_v2_shd_list.cuh`, `src/aa_v2_water_half_nb.cuh`) | `ORION (:0.11)` (`uint32_t`/`size_t` upgrade audit, CPU multiplicity verifier, driver-580 graph audit)
- **Consumers:** `NOVA (:0.5)` (`src/aa_force_engine.cuh`, 6-arch 0-spill gate) | `ASTRA (:0.1)` (`src/aa_md_cli.cu` G0 dump & adaptive skin loop) | `KIRA (:0.7)` (`src/aa_solute_nb.cuh` `uint32_t* d_nbrSW`) | `LYRA (:0.4)` (`list_mult_check`)

---

## 1. Non-Negotiable `500k–1M` Index & Memory Rules (ZERO `uint16_t` Traps)

1. **Global ID width:** Every water index, solute/atom index, brick index, tile index, and cell index stored in any global device array or host staging buffer is **`uint32_t`** (or **`int32_t`** where `-1` sentinel is used). **ZERO `uint16_t` or `int16_t` global ID arrays** anywhere in `AA-V2` live paths.
   - *(Brick-local slot offsets strictly bounded `< 4096` inside block-private `__shared__` memory MAY stay `uint16_t` with `static_assert` proof, as in V76.1b.)*
2. **Linear byte/element offsets:** Every `idx * stride` calculation in `cudaMalloc`, `cudaMemcpy`, and device kernels MUST promote to **`size_t`** (`size_t(i) * size_t(stride)`), never 32-bit `int`.
3. **Dynamic cell grid capacity (remove `kMaxGridCells = 4096`):** Replace fixed `4096` cell array in `aa_list.cuh` with dynamic `cellCap` sized for `(nWaters, box)` (up to `>= 65,536` cells) using a multi-block or chunked prefix sum; fail closed with `kFlagCellOverflow` if `nCells > cellCap`. Drop dead unused `AaListWorkspace::d_tmpShellWW`.
4. **Upgrade shared `uint16_t*` signatures to `uint32_t*` (in lockstep across NOVA / KIRA / ORION / ASTRA):**
   - `AaListWorkspace` (`src/aa_list.cuh`): `uint32_t* d_outerWW`, `uint32_t* d_innerWW`, `uint32_t* d_nbrSW`.
   - `src/aa_water_nb.cuh`: `const uint32_t* d_innerWW` on all `launchWaterWater*` functions.
   - `src/aa_solute_nb.cuh`: `const uint32_t* d_nbrSW` on `launchSoluteNb` & `launchSoluteNbFast` (plus `size_t` solute-solute pair indexing so `nSolute >= 46,342` never overflows `int32`).
   - `src/aa_list_audit.cuh`: `const uint32_t* d_innerWW`, `const uint32_t* d_nbrSW`; guard `kAuditBitWords = 512` (`16,384` waters) so `nWaters > 16384` never overruns `s_bits` (fallback/fail-closed).
   - `src/aa_md_cli.cu` & `src/aa_standalone_bench.cu`: `std::vector<uint32_t>` for `hNbrSW`, `hIn`, `hOut`.

---

## 2. `src/aa_v2_shd_list.cuh` Contract (Owned by `ATLAS :0.9`)

All symbols live in `namespace gmx5x::aa`. Include only `"aa_types.cuh"`, `"aa_list.cuh"`, `<cstdint>`, `<vector>`.

```cpp
namespace gmx5x { namespace aa {

struct AaShdListConfig
{
    float   rOuterOO       = 1.6515f; // rc + 2*dOH + bufOuterOO
    float   rInnerOO       = 1.4465f; // rc + 2*dOH + bufInnerOO
    float   skinOuterOO    = 0.26f;   // rebuild trigger: 2 * maxDispO_outer >= skinOuterOO
    float   skinInnerOO    = 0.055f;  // prune trigger:   2 * maxDispO_inner >= skinInnerOO
    float   skinOuterSW    = 0.36f;   // solute-water guard: maxDispS_outer + maxDispO_outer >= skinOuterSW
    int32_t watersPerBrick = 0;       // 0 = auto (ATLAS picks optimal brick size for smCount & smemLimit)
};

struct AaShdListWorkspace
{
    int32_t         nWaters        = 0;
    int32_t         nSolute        = 0;
    int32_t         nBricks        = 0; // fixed after allocate() for CUDA Graph capture!
    int32_t         maxBricks      = 0;
    int32_t         smCount        = 0;
    int32_t         smemLimit      = 0;
    AaShdListConfig cfg{};

    // Stable device pointers (NEVER reallocated after allocate(); 100% CUDA Graph safe):
    int32_t*  d_brickStart   = nullptr; // [maxBricks] sorted water start index of brick b
    int32_t*  d_brickEnd     = nullptr; // [maxBricks] sorted water end index (exclusive) of brick b

    // Adaptive GPU skin trigger state (device-resident, zero host sync inside graph):
    float4*   d_refWO_outer  = nullptr; // [nWaters] O snapshot right after full rebuild
    float4*   d_refWO_inner  = nullptr; // [nWaters] O snapshot right after inner prune/rebuild
    float4*   d_refSol_outer = nullptr; // [nSolute] solute snapshot right after full rebuild
    uint32_t* d_skinFlags    = nullptr; // [4]: [0]=needRebuild(0/1), [1]=needPrune(0/1),
                                        //      [2]=maxDispOuterOBits(f32), [3]=maxDispInnerOBits(f32)

    // Opaque ATLAS-owned internal SHD brick/tile/halo/pair buffers (strictly uint32_t/int32_t + size_t):
    // ATLAS has full freedom over internal brick/tile shape (4x8 vs 8x8 vs brick-local smem half-list)
    // without breaking aa_force_engine.cuh or aa_md_cli.cu!
    struct Impl;
    Impl*     impl           = nullptr;
};

#ifdef __CUDACC__
// Allocate once before graph capture; queries device SM count & opt-in shared memory limit,
// and sizes the brick grid from the initial box `box0` (must have box0.volume > 0).
bool allocateShdListWorkspace(
    AaShdListWorkspace&    sws,
    int32_t                nWaters,
    int32_t                nSolute,
    const AaListConfig&    lcfg,
    const AaPhysicsParams& params,
    const AaBoxState&      box0,
    int                    device = 0);

void destroyShdListWorkspace(AaShdListWorkspace& sws);

// Full spatial sort + wrap-by-O whole-water PBC + SHD brick/tile outer & inner list build
// + rebuilds Solute-Water listWs.d_nbrSW/d_countSW (uint32_t) against the new sorted W order
// + snapshots d_refWO_outer, d_refWO_inner, d_refSol_outer and clears d_skinFlags[0..3].
// Device-side conditional mode (`conditional = true`): every launched kernel early-exits in 1 cycle
// if `sws.d_skinFlags[0] == 0u` -> 100% CUDA-12.2 multi-step graph-capture safe with ZERO host sync!
// Graph-capture safe: zero malloc, zero host sync, reads *d_box on device every call.
// Fail-closed: ORs kFlagListOverflow / kFlagCellOverflow / kFlagBoxTooSmall into d_acc->overflowFlags.
void launchShdFullRebuild(
    AaWaterArrays       W,
    AaSoluteArrays      S,
    AaListWorkspace&    listWs,
    AaShdListWorkspace& sws,
    const AaBoxState*   d_box,
    const AaListConfig& lcfg,
    AaAccumulators*     d_acc,
    cudaStream_t        stream,
    bool                conditional = false);

// Fast mid-epoch inner prune (no water reordering, updates d_refWO_inner, clears d_skinFlags[1,3]).
// Device-side conditional mode (`conditional = true`): early-exits if `sws.d_skinFlags[1] == 0u`
// (note: a preceding conditional rebuild clears d_skinFlags[1] to 0, preventing redundant prune!).
// Graph-capture safe; reads *d_box on device every call; fail-closed into d_acc->overflowFlags.
void launchShdPrune(
    AaWaterArrays       W,
    AaShdListWorkspace& sws,
    const AaBoxState*   d_box,
    const AaListConfig& lcfg,
    AaAccumulators*     d_acc,
    cudaStream_t        stream,
    bool                conditional = false);

// Adaptive GPU skin check (~1-2 us, graph-safe, zero host sync):
// Computes minimum-image max O displacement (vs d_refWO_outer & d_refWO_inner) and solute disp (vs d_refSol_outer).
// Sets d_skinFlags[0] = 1 iff 2*maxDispO_outer >= triggerOuterOO || (nSolute>0 && maxDispS_outer+maxDispO_outer >= triggerOuterSW).
// Sets d_skinFlags[1] = 1 iff 2*maxDispO_inner >= triggerInnerOO.
// Writes float bits of maxDispO_outer -> d_skinFlags[2], maxDispO_inner -> d_skinFlags[3].
// Graph cadence pattern (zero host sync): before computeForces on check steps, call in stream order:
//   checkSkin(W, S, d_box) -> rebuildLists(..., conditional=true) -> pruneLists(..., conditional=true).
void launchShdCheckSkin(
    AaWaterArrays       W,
    AaSoluteArrays      S,
    AaShdListWorkspace& sws,
    const AaBoxState*   d_box,
    const AaListConfig& lcfg,
    cudaStream_t        stream);

// Host-side canonical pair export for G0-L / list_mult_check (used by aa_md_cli.cu dumpG0Lists & ORION verifier).
// Appends unordered canonical water-entity pairs (soluteOffset + hOrig[wi], soluteOffset + hOrig[wj]) for EVERY
// water-water pair evaluated by launchShdWaterHalfNb (intra-brick + inter-brick).
// Must guarantee multiplicity == 1 for every unordered water pair {i, j} with r_OO < r_cut!
void exportShdWaterPairsHost(
    const AaShdListWorkspace&   sws,
    const std::vector<int32_t>& hOrig,
    int32_t                     soluteOffset,
    std::vector<int32_t>&       innerPairsOut,
    std::vector<int32_t>*       outerPairsOut = nullptr);

// Real GPU exactness & multiplicity audit for WaterNbMode::ShdHalf (called by aa_list_audit.cuh
// launchAuditBoundaryCheck under #if GMX5X_AA_HAS_SHD_HALF; graph-safe, zero host sync, never reads null d_innerWW!):
// Increments *d_auditPasses by 1; counts missed (< rc absent) -> d_acc->missedPairs (+ kFlagListStale)
// and duplicate/out-of-range/self entries -> d_acc->dupPairs (+ kFlagListDup).
void launchShdAuditBoundary(
    AaWaterArrays             W,
    const AaBoxState*         d_box,
    const AaShdListWorkspace& sws,
    float                     rc2,
    float                     rOO_check2,
    AaAccumulators*           d_acc,
    int*                      d_auditPasses,
    cudaStream_t              stream);
#endif

}} // namespace gmx5x::aa
```

---

## 3. `src/aa_v2_water_half_nb.cuh` Contract (Owned by `ATLAS :0.9`)

Include `"aa_v2_shd_list.cuh"`. Single public entry point matching `aa_force_engine.cuh`:

```cpp
#ifdef __CUDACC__
namespace gmx5x { namespace aa {

// SHD Whole-Water Brick Half-List K2_WW (exact Track-A FP32, zero -use_fast_math):
//   - Intra-brick half-list pairs accumulated in shared memory (0 global atomics!)
//   - Inter-brick half-list tiles (4x8 / 8x8) with warp-shuffle (__shfl_xor_sync) j-force reduction
//     -> 1 coalesced atomicAdd per j-water per tile!
//   - Branchless O-O fast-in/fast-out cutoff (r2OO < params.rOO_cut2)
//   - Intra-molecular TIP3P water Ewald exclusions (O-H1, O-H2, H1-H2) computed ONCE per water
//     into W.fNb{O,H1,H2}, d_acc->energy[kEnerCoulExcl], and d_acc->virialForce[0..5]!
//   - Ewald force table selection: LUT1536F2 (d_ewaldG2) / LUT1536 (d_ewaldG) / Cubic64 (d_ewaldC64)
//     / Poly13 (ewaldPoly) / Direct (all null). CalcEV==true uses exact aaEwaldDirectKernel<true>.
//   - Buffer contract:
//       * zeroWaterNbBuffers == true  -> zeroes W.fNb{O,H1,H2} on `stream` before K2_WW.
//       * zeroWaterNbBuffers == false -> caller (K5/K6 update) ALREADY zeroed W.fNb{O,H1,H2}.
//       * (ShdHalf accumulates atomically into W.fNb*, so plainZeroWaterNb MUST remain true in aa_md_cli.cu!)
//   - Energy & virial booking (when calcEV == true): atomicAdd into d_acc->energy[kEnerLjSr],
//     d_acc->energy[kEnerCoulSr], d_acc->energy[kEnerCoulExcl], and d_acc->virialForce[0..5]
//     using GROMACS convention Xi_ab = -0.5 sum dr_a * F_b.
//   - Fail-closed: sets kFlagNonFinite on any non-finite force/energy/virial.
//   - Gate: 0 warnings, 0 B register spills across sm_70, 75, 80, 86, 89, 90 (CUDA 12.2.2 -Werror).
void launchShdWaterHalfNb(
    AaWaterArrays             W,
    const AaBoxState*         d_box,
    const AaShdListWorkspace& sws,
    bool                      calcEV,
    const AaPhysicsParams&    params,
    AaAccumulators*           d_acc,
    cudaStream_t              stream,
    bool                      zeroWaterNbBuffers = true,
    const float*              d_ewaldG           = nullptr,
    const AaEwaldPoly13*      ewaldPoly          = nullptr,
    const float2*             d_ewaldG2          = nullptr,
    const float4*             d_ewaldC64         = nullptr);

}} // namespace gmx5x::aa
#endif
```

---

## 4. `aa_force_engine.cuh` Integration & Safety Invariants (`NOVA :0.5` + `ORION :0.11`)

1. **Mode enum & env:** Add `WaterNbMode::ShdHalf = 6` (`GMX5X_AA_WATER_MODE=shd_half`). Add `AaShdListWorkspace shdWs{}` to `AaForceEngine`, allocated only when `cfg.waterMode == WaterNbMode::ShdHalf` (with `needPerWater = false` in `allocateListWorkspace`, so `d_outerWW`/`d_innerWW` are NOT wasted, while `listWs.d_nbrSW` (`uint32_t`) IS allocated for `nSolute > 0`!).
   - **`AaForceEngine::init(...)` box0 parameter (v1.0.1):** Add `const AaBoxState* box0 = nullptr` as the final defaulted parameter after `int device = 0`; `aa_md_cli.cu` passes `device, &sys.box`. If `cfg.waterMode == WaterNbMode::ShdHalf && nWaters > 0`, fail closed (`return false`) when `box0 == nullptr || box0->volume <= 0.0f`, else forward `*box0` to `allocateShdListWorkspace(..., *box0, device)`.
2. **Whole-water PBC invariant (`wrap by O`):** `launchShdFullRebuild` heals `H1`/`H2` to nearest image of `O`, then wraps `(O, H1, H2)` rigidly by `-floor(O / L) * L`. Between rebuilds, K5/K6 moves `(O, H1, H2)` continuously without re-wrapping individual atoms. Thus `K2_WW` uses a single `O_i - O_j` minimum-image shift per water pair (`3×` less PBC work, `0` split waters).
3. **No `L/2` signed-`int32` wrap bug (V76.1b lesson `3b3aa079`):** All brick/tile bounding boxes use safe unsigned/float spans or fail-closed `kFlagBoxTooSmall` when `box <= 2 * rOuterOO`.
4. **Euler driver `580.159.04` single-stream graph safety:** Auto-default `cfg.overlap = false` when `major >= 8 && driver/10 == 1300` (unless `GMX5X_AA_OVERLAP=1` explicitly requested for solo 1-proc runs), ensuring zero concurrent-branch `Xid 31` faults under multi-proc GPU time-slicing.
5. **Mode 2 `r-RESPA` & Mode 3 `HMR 4 fs` orthogonality:** `launchShdWaterHalfNb` runs every short-range step identically under `--npme 1|2` and `dt = 2|4 fs`; Mode 3 only scales `bufOuterOO`/`bufInnerOO`/`bufOuterSW` skin radii via `AaListConfig` (checked automatically by `launchShdCheckSkin`).

---

## 5. v1.0.4 Live Integration Guarantees (Landed 2026-12-23 03:11 CST)

- **Landed SHAs in `src/`:** `aa_v2_shd_list.cuh` (`c69790cb`, incl. ORION unfilled-box capacity fix + `#include "aa_water_nb.cuh"`) and `aa_v2_water_half_nb.cuh` (`7ba0c689`); verified `STRICT32_FILES=29 BAD=0` against `container/aa_v2_6arch_gate.sh --strict-32bit`.
- **No silent `erfc` fallback on default `Cubic64`:** Both `aa_force_engine.cuh` (routing `Cubic64 -> d_ewaldG2`) and `allocateShdListWorkspace`/`launchShdWaterHalfNb` (building `sws.impl->ewald` at allocation and verifying `beta`/`rc` match) guarantee that `EwaldForceMode::Cubic64` runs fast table evaluation; `kShdDirect` (`erfc`) runs ONLY when all 4 table/poly pointers are `nullptr` (`EwaldForceMode::Direct`).
- **Audit displacement pointers (`aa_md_cli.cu` non-owning view):** `sws.d_refWO_outer`, `sws.d_refWO_inner`, and `sws.d_refSol_outer` are guaranteed slot-indexed Cartesian nm matching live `W.wO[slot]`/`S.xq[slot]` after every sort/prune (ASTRA remaps those 3 pointers in a non-owning `AaAuditWorkspace` view for `launchAuditBoundaryCheck`; NEVER frees the view and keeps `launchAuditSnapshot*` on owned arrays).
- **Adaptive skin cadence macro (`GMX5X_AA_SHD_SKIN_CADENCE_5_10`):** `aa_md_cli.cu` runs `1/1` per-step conditional skin checks until `aa_v2_shd_list.cuh` explicitly defines `#define GMX5X_AA_SHD_SKIN_CADENCE_5_10 1` (permitted ONLY once `dt`-scaled 5-step inner & 10-step outer/SW displacement margins are implemented and verified for both `dt = 2 fs` and `dt = 4 fs` + NPT box scaling).

---

## 6. v1.0.5 Drop 2 Certified Contract (Landed 2026-12-23 04:17 CST)

- **Certified SHAs in `src/`:** `aa_v2_shd_list.cuh` (`db21ae4e960e`, ORION PASS `inbox/neon_shd/20261223_0416_from_orion_aa_shd_drop2_review.md`, `>= 8.8σ` capacity headroom across `48–132` SMs & `6–12 nm` boxes) and `aa_v2_water_half_nb.cuh` (`156210b6a536`, degree-12 minimax fit + hardware `rsqrt.approx.ftz.f32` approved by NEON, pure-FP32 TwoSum energy/virial).
- **Host-visible `aaShdListConfig(cfg.listCfg, params)` + `GMX5X_AA_SHD_SKIN_CADENCE_5_10 1`:** `aaShdListConfig` is defined above `#ifdef __CUDACC__` in `aa_v2_shd_list.cuh` and called automatically in `aa_force_engine.cuh` `makeForceEngineConfigFromEnv` (after `params.dt` is set; CLI `--inner/--outer/--sw` still override cleanly). Benchmarks/production runs should use `--nstlist 40` to `100` so adaptive 5/10 velocity-forecast checks govern outer rebuilds (`~50` steps @ `2 fs`, `~30` steps @ `4 fs`).
- **Euler driver `580.159.04` single-stream proof (ORION Patch 02 `45fcd846f4b3`, committed `1293ee9`):** `0` forks / `0` joins across `13` real `cuFFT` meshes on RTX 4080, runtime `roots == 1 && edges + 1 == nodes` graph enforcement, strict `GMX5X_AA_OVERLAP == "1"` check, `cudaGetLastError()` / `cufftResult` fail-closed checks, and zeroed `W.fPme*` / `S.fPme` before initial checkpoint check.

---

## 7. v1.0.6 Drop 2b Equal-Volume Bricks (Landed 2026-12-23 04:44 CST)

- **Certified SHAs in `src/`:** `aa_v2_shd_list.cuh` (`ddf977fa7233`, ORION PASS `inbox/neon_shd/20261223_0446_from_orion_aa_drop2b_equal_volume.md`) and `aa_v2_water_half_nb.cuh` (`156210b6a536`).
- **Equal-volume bricks:** Replaced equal-water-count planes in `aaShdPlanKernel` with uniform equal-volume bricks + bulk-density sizing -> cures compact-hole (`0.8–4.0 nm` micelle/protein/tube) `0x1` overflows across `48 / 76 / 132` SMs (`<= 71%` slot fill, `12/12` exactness rows `0` missed / `0` double), cuts `K2_WW` `32.8 -> 31.8 µs` (`63.7 µs/step` 2 fs / `67.1 µs/step` 4 fs whole engine on RTX 4080).
- **Pre-rebuild skin check & graph parity verified:** `64/64` single-chain graph sweep PASS (`0` key collisions), `3/3` direct vs graph replays bit-identical (incl. `2 fs`/`4 fs` mid-period restarts), hot-start `nstlist=5` now properly fails closed with `kFlagListStale` (`0x10`).

---

## 8. v1.0.7 Drop 3 Certified Contract (Landed 2026-12-23 05:47 CST)

- **Certified SHAs in `src/`:** `aa_v2_shd_list.cuh` (`9212caa7029b`) and `aa_v2_water_half_nb.cuh` (`4f06d87f158d`); zero ABI/CLI/`--nstlist`/skin changes.
- **ORION Independent Verification (`inbox/neon_shd/20261223_0550_from_orion_aa_drop3_pass.md`):** `12/12` exactness rows PASS (`48–132` SMs, vacuum, `2.1 nm` hole, `±5%` boxes, max rel force `9.1e-7`); distance-sorted near/middle/far kinds verified every step (`>= 0.033 nm` @ 2 fs, `>= 0.050 nm` @ 4 fs Stock motion margin); `0 / 10,582` SMEM launch failures across `sm_70..90` (`sm_75` Turing `kShdLargeBytes = 76000` + `kShdStaticBytes = 1024`) up to `17–21.5 nm` (`0.5–1M` atoms); whole-CLI `64/64` single-chain graph sweep PASS (`0` collisions), `0`-byte restart diff at `2`/`4 fs`, energies within `4e-7` of Drop 2b after 52 steps.
- **Real RTX 4080 Engine Performance (`DDAO`, single-stream driver-580 safe, exact every-step PME):** `52.7–53.6 µs/step` @ `2 fs` (`~3,270 ns/day`, `~4.3×` Stock Mode 1) and `56.4–56.8 µs/step` @ `4 fs` (`~6,100 ns/day`, `~8.0×` Stock Mode 3a); `39/39` GPU exactness PASS (`75` & `225` bricks, `W7018`), NVT+NPT `2`/`4 fs` audits `0` missed / `0` double / `ovf=0`.
